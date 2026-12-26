"""Sequenced UART exchanges with the four ESP32-P4 actors, in ASV index order."""
import itertools
import json
import time

import numpy as np
import serial

class Board:
    def __init__(self,port):
        self.port=serial.Serial(port=None,baudrate=115200,timeout=1.,write_timeout=1.)
        self.port.dtr=self.port.rts=False
        self.port.port=port
        self.port.open()
        self.port.reset_input_buffer()
        self.ids=itertools.count(10000)

    def exchange(self, previous, objects, *, yaw=None, gain=.1, reset=False, echo=False):
        seq=next(self.ids)
        objects=np.asarray(objects,dtype=np.float32).reshape(-1,3)
        if not len(objects):
            objects=np.zeros((5,3),dtype=np.float32)
        model={5:1,4:2}[len(objects)]
        x=np.concatenate((previous,objects.ravel())).astype(np.float32)
        req=dict(s=seq,m=model,e=bool(echo),x=x.tolist())
        if yaw is not None:
            req['g']=[float(yaw),float(gain),int(reset)]
        message=(json.dumps(req,separators=(',',':'),allow_nan=False)+'\n').encode()
        start=time.perf_counter_ns()
        self.port.write(message)
        line=self.port.readline()
        while line.startswith((b'I (',b'W (',b'BENCH READY',b'\x1b[')) and time.perf_counter_ns()-start<1_000_000_000:
            line=self.port.readline()
        rtt=(time.perf_counter_ns()-start)/1.e6
        if not line.endswith(b'\n'):
            raise TimeoutError(f'UART read timeout at {self.port.port} sequence {seq}, bytes {len(line)}')
        tok=line.strip().split(b',')
        expected,num=(b'R',5) if yaw is None else (b'F',10)
        if len(tok)!=num or tok[0]!=expected or int(tok[1])!=seq:
            raise RuntimeError(f'Invalid reply on {self.port.port} sequence {seq}: {line[:100]!r}')
        res=dict(port=self.port.port,model=model,seq=seq,inference_us=int(tok[2]),rtt_ms=rtt,
                 input_bytes=len(message),reply_bytes=len(line))
        arr=np.asarray(tok[3 if yaw is None else 4:],dtype=np.float64)
        if not np.isfinite(arr).all() or abs(arr[:2]).max()>.101:
            raise ValueError(f'Invalid actor output {arr}')
        res['action']=arr[:2].tolist()
        if yaw is not None:
            res.update(guidance_us=int(tok[3]),move=arr[2:4].tolist(),du=float(arr[4]),dyaw=float(arr[5]))
        return res

    def close(self):
        self.port.close()


def open_boards(ports):
    if len(ports)!=4 or len(set(ports))!=4:
        raise ValueError("Specify four distinct serial ports in ASV order")
    boards=[]
    try:
        for port in ports:
            b=Board(port)
            boards.append(b)
            for n in [5,4]:
                b.exchange(np.zeros(2),np.zeros((n,3)))
    except BaseException:
        for b in boards:b.close()
        raise
    return boards
