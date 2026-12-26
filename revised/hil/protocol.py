"""Host-side 1 Hz HIL bridge for a connected UE5 instance. No flashing or editor launch."""
from pathlib import Path
import json
import sys
import threading
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from reference_env import geometry,observe,advance_reactive_targets
PLAN=json.loads((HERE/'paired_plan.json').read_text(encoding='utf8'))
TESTS={test['key']:test for test in PLAN['conditions']}
START=PLAN['onset']
END=START+PLAN['window']
N=PLAN['transitions']
assert PLAN['score_samples']==[START+1,END] and END<N
assert PLAN['period_s']==1.0 and PLAN['nominal_per_phase']==1


def sequence():
    tests=[]
    for j in range(len(PLAN['starting_phases_s'])):
        tests.append(('nominal',j))
        for i,key in enumerate(TESTS):
            order=('off','on') if (i+j)%2==0 else ('on','off')
            tests.extend((key+'_'+flag,j) for flag in order)
    return tests


def settings(case,k):
    group,_,switch=case.partition('_')
    if group in ('nominal','reactive'):
        assert case==group
    else:
        assert group in TESTS and switch in ('on','off')
    affected=START<=k<END
    mask=np.ones(4,dtype=bool)
    if group=='node' and k>=START:
        mask[PLAN['affected_asv']]=False
    blind=group=='blind' and affected
    delay=TESTS[group]['delay'] if affected and group in TESTS else 0
    gain=PLAN['lambda']
    if switch=='off' and (blind or not mask.all()):
        gain=0.
    xi=PLAN['xi'] if delay and switch=='on' else 0.
    return mask,blind,delay,xi,gain


def observations(case,k,p,q,previous,history,masks,prior=None):
    active,blind,delay,xi,gain=settings(case,k)
    rel,valid=geometry(p[None],q[None],np.arange(9,13),active[None])
    if blind:valid[0,PLAN['affected_asv']]=False
    history.append(rel[0]+p[:,None])
    masks.append(valid[0].copy())
    h=k-delay
    if delay and h<1:raise ValueError('The delay test requires a measured history')
    estimate=history[h]
    if delay and xi:
        estimate=estimate+xi*delay*(history[h]-history[h-1])*masks[h-1][...,None]
    relpos=estimate-p[:,None]
    visible=masks[h]&active[:,None]
    obs=observe(relpos[None],visible[None],previous[None])[0]
    return obs,visible,relpos,active,gain


def send(boards,obs,angle,velocity,active,gain,k,delta):
    commands={}
    moves=np.zeros((4,2))
    replies=[]
    for i,enabled in enumerate(active):
        u,heading=0.,float(angle[i])
        if enabled:
            tokens=obs[i,:-2].reshape(5,4)
            result=boards[i].exchange(obs[i,-2:],tokens[tokens[:,3]>0,:3],yaw=heading,gain=gain,reset=k==0)
            moves[i]=result['move']
            replies.append(result)
            psi=np.radians(heading)
            u=float(velocity[i]@[np.cos(psi),np.sin(psi)]+500*result['du'])
            heading+=float(np.degrees(result['dyaw']))
        suffix=str(i) if i else ''
        commands['Left Thruster'+(' '+suffix if i else '')]=0
        commands['Right Thruster'+(' '+suffix if i else '')]=0
        commands['u'+suffix]=u
        commands['yaw'+suffix]=heading
    for j in range(2):
        for dim,axis in enumerate('xy'):
            commands['Target '+axis+(' 1' if j else '')]=float(delta[j,dim])
    return commands,moves,replies


class World:
    def __init__(self,conn):
        self.conn=conn
        self.ready=threading.Event()
        self.done=threading.Event()
        self.last=None
        self.count=0
        self.worker=threading.Thread(target=self.receive,daemon=True)
        self.worker.start()

    def receive(self):
        buf=''
        decoder=json.JSONDecoder()
        try:
            while True:
                wire=self.conn.recv(65536)
                if not wire:break
                buf+=wire.decode()
                while buf:
                    buf=buf.lstrip('\0\r\n\t ')
                    if not buf:break
                    try:state,used=decoder.raw_decode(buf)
                    except json.JSONDecodeError:break
                    self.count+=1
                    self.last=(state,time.perf_counter())
                    self.ready.set()
                    buf=buf[used:]
        except OSError:pass
        finally:self.done.set()

    def wait_for(self,phase,guard):
        deadline=time.monotonic()+17.
        if not self.ready.wait(10):raise TimeoutError('No first state')
        if self.last[0]['Time']>=phase:raise RuntimeError('Level clock did not reset')
        while self.last[0]['Time']<phase:
            if self.done.is_set():raise ConnectionError('Level ended before start')
            if time.monotonic()>deadline:raise TimeoutError('World did not reach start phase')
            if guard is not None:guard.check()
            time.sleep(.003)


def vector(state,field,n,axes):
    return np.asarray([[state[field+('_'+str(i) if i else '')][dim] for dim in axes] for i in range(n)])


def capture(world,guard,boards,case,rep,ref,stage,session,level):
    phase=PLAN['starting_phases_s'][rep]
    previous=np.zeros((4,2))
    hist,masks=[],[]
    last_time=-1.
    world.wait_for(phase,guard)
    with stage.open('x',encoding='utf8',buffering=1) as f:
        start=time.perf_counter()
        for k in range(N+1):
            deadline=start+k
            time.sleep(max(0.,deadline-time.perf_counter()))
            if guard is not None:guard.check()
            if world.done.is_set():raise ConnectionError('Level ended before final sample')
            state,received=world.last
            stamp=time.perf_counter()
            if state['Time']<=last_time:raise RuntimeError('World clock did not advance')
            if k==0 and not phase<=state['Time']<phase+.5:raise RuntimeError('Missed start phase')
            last_time=state['Time']
            p=vector(state,'Location',4,'xy')/500
            q=vector(state,'Target_Location',2,'xy')/500
            yaw=vector(state,'Rotation',4,['yaw']).ravel()
            velocity=vector(state,'Velocity',4,'xy')
            obs,valid,measured,active,gain=observations(case,k,p,q,previous,hist,masks)
            if k==0 and max(abs(np.vstack((p,q))-ref['initial']).ravel())>.05:
                raise RuntimeError('Initial positions did not reset')
            row=dict(case=case,repeat=rep,phase=phase,k=k,session=session,level=level,frame=world.count,
                     ue_s=last_time,host_s=stamp-start,state_age_ms=(stamp-received)*1000,
                     boats=p.tolist(),targets=q.tolist(),active=active.tolist(),yaw=yaw.tolist(),
                     velocity=velocity.tolist(),attitude=vector(state,'Rotation',4,['roll','pitch']).tolist(),
                     boat_z=vector(state,'Location',4,['z']).ravel().tolist(),
                     target_z=vector(state,'Target_Location',2,['z']).ravel().tolist())
            if k<N:
                goal = (advance_reactive_targets(q[None],p[None])[0] if case=='reactive'
                        else ref['paths'][k+1])
                delta=500*(goal-q)
                cmd,move,out=send(boards,obs,yaw,velocity,active,gain,k,delta)
                computed=time.perf_counter()
                payload=json.dumps(cmd,allow_nan=False,separators=(',',':')).encode()
                time.sleep(max(0.,deadline+PLAN['actuation_offset_s']-time.perf_counter()))
                world.conn.sendall(payload)
                sent=time.perf_counter()
                if sent-deadline>=1.:raise TimeoutError('Missed control cycle')
                row.update(obs=obs.tolist(),gain=gain,move=move.tolist(),boards=out,command=cmd,
                           ready_s=computed-start,send_s=sent-start)
                previous=move
            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def trial(conn, boards, case, repeat, folder, *, origin=None, guard=None):
    """Collect a new 25-step record on a fresh level, given a connected TCP socket."""
    if case != 'reactive' and (case, repeat) not in sequence():
        raise ValueError("Unknown condition or repetition")
    if case == 'reactive' and repeat != 0:
        raise ValueError("Use repeat 0 for the reactive reference")
    if len(boards) != 4:
        raise ValueError("Four boards required")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    initial = PLAN['figure20_asvs' if case == 'reactive' else 'table4_asvs']
    offset = np.asarray(PLAN['origin'] if origin is None else origin)
    ref = {'initial': np.array(initial + PLAN['targets']) + offset}
    figure = folder / 'reactive.jsonl'
    if case != 'reactive':
        frames = [json.loads(line) for line in figure.read_text().splitlines()]
        if len(frames) != N + 1 or any(r['k'] != k for k, r in enumerate(frames)):
            raise ValueError("Incomplete reference trial")
        ref['paths'] = np.array([r['targets'] for r in frames])
        output = folder / f'{case}-{repeat}-p4.jsonl'
    else:
        output = figure
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix('.partial')
    world = World(conn)
    capture(world, guard, boards, case, repeat, ref, temp, 'hil', repeat)
    temp.rename(output)
    return output
