#include "cJSON.h"
#include "dl_model_base.hpp"
#include "driver/uart.h"
#include "esp_timer.h"
#include <cstdio>
#include <cmath>

struct Session {
    dl::Model model;
    std::map<std::string, dl::TensorBase *> inputs, outputs;

    explicit Session(const char *partition) : model(partition, fbs::MODEL_LOCATION_IN_FLASH_PARTITION) {
        for (const auto &[name, tensor] : model.get_inputs())
            inputs[name] = new dl::TensorBase(tensor->shape, nullptr, 0, dl::DATA_TYPE_FLOAT);
        for (const auto &[name, tensor] : model.get_outputs())
            outputs[name] = new dl::TensorBase(tensor->shape, nullptr, 0, dl::DATA_TYPE_FLOAT);
    }
};


static double east_hat = 0., north_hat = 0.;
static double last_x = 0., last_y = 0.;

static double rate(double e) {
    const double a=fabs(e);
    return copysign(.1*(1.+a)*sqrt(a),e)+(.1/sqrt(2.))*fmax(-.01/sqrt(2.), fmin(e,.01/sqrt(2.)));
}

static double track(double x) {
    return copysign((1.+1.18920712*fabs(x))*sqrt(fabs(x)),x);
}

static void guidance(double x, double y, double yaw, double &du, double &dyaw) {
    const double phi=yaw*3.141592653589793/180.;
    const double vx=rate(x*cos(phi)+y*sin(phi)-east_hat);
    const double vy=rate(-x*sin(phi)+y*cos(phi)-north_hat);
    east_hat+=vx;
    north_hat+=vy;
    const double theta=atan2(vy,vx);
    const double a=track(east_hat*cos(theta)+north_hat*sin(theta))+10.*hypot(vx,vy);
    const double b=track(-east_hat*sin(theta)+north_hat*cos(theta));
    du=a==0.?0.:.1*copysign(hypot(a,b),a);
    dyaw=theta+atan2(b,a);
}

static void evaluate(const cJSON *request) {
    static const char *names[]={"model5","model4"};
    static Session *sessions[2]={};
    auto field=[&](const char *name){return cJSON_GetObjectItemCaseSensitive(request,name);};
    const bool legacy=field("o")!=nullptr;
    const auto model=field("m"), seq=field("s"), values=field("x"), option=field("g");
    if(!legacy && (!cJSON_IsNumber(model)||!cJSON_IsNumber(seq)||!cJSON_IsArray(values))) return;
    const int id=legacy?1:model->valueint;
    if(id!=1 && id!=2) return;
    const int n=id==2?4:5;
    const int count=2+3*n;
    const bool echo=!legacy && cJSON_IsTrue(field("e"));
    const bool closed=legacy||cJSON_IsArray(option);
    double x[17]={},yaw=0.,gain=.1;
    bool reset=false;
    if(legacy) {
        const auto objects=field("o");
        if(cJSON_GetArraySize(objects)!=5||!cJSON_IsNumber(field("yaw")))return;
        x[0]=last_x;
        x[1]=last_y;
        yaw=field("yaw")->valuedouble;
        for(int i=0;i<5;++i)for(int j=0;j<3;++j){
            const auto v=cJSON_GetArrayItem(cJSON_GetArrayItem(objects,i),j);
            if(!cJSON_IsNumber(v))return;
            x[2+i*3+j]=v->valuedouble;
        }
    }else{
        if(cJSON_GetArraySize(values)!=count)return;
        const auto *v=values->child;
        for(int i=0;i<count;++i, v=v->next) {
            if(!cJSON_IsNumber(v))return;
            x[i]=v->valuedouble;
        }
        if(closed) {
            if(cJSON_GetArraySize(option)!=3)return;
            yaw=cJSON_GetArrayItem(option,0)->valuedouble;
            gain=cJSON_GetArrayItem(option,1)->valuedouble;
            reset=cJSON_GetArrayItem(option,2)->valueint!=0;
        }
    }
    if(!sessions[id-1])sessions[id-1]=new Session(names[id-1]);
    Session &session=*sessions[id-1];
    int index=0;
    for(const auto &[name,tensor]:session.inputs) {
        auto *dst=static_cast<float *>(tensor->data);
        const int size=tensor->get_size();
        if(index+size>count)return;
        for(int j=0;j<size;++j)dst[j]=static_cast<float>(x[index++]);
    }
    if(index!=count)return;
    int elapsed=0;
    double ax=0.,ay=0.;
    if(!echo){
        const int64_t start=esp_timer_get_time();
        session.model.run(session.inputs,dl::RUNTIME_MODE_SINGLE_CORE,session.outputs);
        elapsed=static_cast<int>(esp_timer_get_time()-start);
        auto *out=static_cast<float *>(session.outputs.begin()->second->data);
        ax=out[0]; ay=out[1];
    }
    char buf[240];
    int used;
    if(closed){
        if(reset){east_hat=0.;north_hat=0.;}
        const int64_t start=esp_timer_get_time();
        double sx=0.,sy=0.;
        for(int i=0;i<n;++i){sx+=x[3*i+2];sy+=x[3*i+3];}
        const double length=hypot(sx,sy);
        const double alpha=(length>1.e-12)?.2*gain/length:0.;
        const double mx=(1.-gain)*ax+alpha*sx;
        const double my=(1.-gain)*ay+alpha*sy;
        const double scale=fmax(1.,hypot(mx,my)/(.1*sqrt(2.)));
        last_x=mx/scale;last_y=my/scale;
        double du,dyaw;
        guidance(last_x,last_y,yaw,du,dyaw);
        const int guide=static_cast<int>(esp_timer_get_time()-start);
        if(legacy)used=snprintf(buf,sizeof(buf),"{\"1\":%.10f,\"2\":%.10f}\n",du,dyaw);
        else used=snprintf(buf,sizeof(buf),"F,%d,%d,%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f\n",seq->valueint,elapsed,guide,ax,ay,last_x,last_y,du,dyaw);
    }else used=snprintf(buf,sizeof(buf),"R,%d,%07d,%+.9f,%+.9f\n",seq->valueint,elapsed,ax,ay);
    if(used>0 && used<static_cast<int>(sizeof(buf)))uart_write_bytes(UART_NUM_0,buf,used);
}

extern "C" void app_main() {
    uart_config_t uart = {};
    uart.baud_rate = 115200;
    uart.data_bits = UART_DATA_8_BITS;
    uart.parity = UART_PARITY_DISABLE;
    uart.stop_bits = UART_STOP_BITS_1;
    uart.source_clk = UART_SCLK_DEFAULT;
    ESP_ERROR_CHECK(uart_param_config(UART_NUM_0, &uart));
    ESP_ERROR_CHECK(uart_set_pin(UART_NUM_0, 37, 38, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 2048, 1024, 0, nullptr, 0));
    uart_write_bytes(UART_NUM_0, "BENCH READY\n", 12);
    static char line[1024];
    size_t used = 0;
    for (;;) {
        uint8_t byte;
        if (uart_read_bytes(UART_NUM_0, &byte, 1, portMAX_DELAY) == 1) {
            if (byte == '\n') {
                line[used] = 0;
                cJSON *request = cJSON_Parse(line);
                if (request) {
                    evaluate(request);
                    cJSON_Delete(request);
                }
                used = 0;
            } else if (used + 1 < sizeof(line)) {
                line[used++] = byte;
            }
        }
    }
}
