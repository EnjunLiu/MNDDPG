"""Replay the stored final policies on CPU, without fitting or accessing hardware."""
import numpy as np
import torch
from configuration import (PRIMARY,SINGLE,EP,SEEDS,CASES,GAINS,SIGMAS,FLEET,XI,A,loc,settings)
from runner import reference_eval, startup_velocities

def replay():
    torch.set_num_threads(1)
    count=0
    worst=0.
    for n,m in (*PRIMARY,*[(FLEET,v) for v in SINGLE]):
        folder=loc(n,m)
        startup=startup_velocities(folder,SEEDS,A['startup_window']) if n==FLEET and m=='MNDDPG' else None
        model=torch.load(folder/'actor_100.pt',weights_only=True,map_location='cpu')
        if not all(torch.isfinite(v).all() for v in model.values()):raise ValueError(f'{n} {m} nonfinite weights')
        def score(**kw):
            return reference_eval({EP[-1]:model},n,m,settings(m),SEEDS,[EP[-1]],CASES,startup=startup,**kw)[0]
        for d in ([0,A['joint_delay']] if n==FLEET and m not in SINGLE else [0]):
            z=score(delay=d,xi=XI if d and m=='MNDDPG' else 0.)
            with np.load(folder/('endpoint5.npz' if d else 'endpoint.npz')) as f:
                err=np.abs(f['scores'][0]-z)
                np.testing.assert_allclose(f['scores'][0],z,rtol=1e-7,atol=1e-6,err_msg=str((n,m,d)))
            count+=len(SEEDS)*len(CASES)
            worst=max(worst,float(err.max()))
        if n==FLEET and m in ('MNDDPG','norm_reward'):
            with np.load(folder/'noise.npz') as f:
                for i in (0,len(SIGMAS)-1):
                    z=score(sigma=SIGMAS[i],detail=True)
                    delta=np.abs(z-f['scores'][i])
                    print(n,m,'noise',SIGMAS[i],'mean abs.',delta.mean((0,1)),'max',delta.max(),flush=True)
                    if delta.mean((0,1)).max()>.0002:raise ValueError('Noise replay mismatch')
        if n==FLEET and m=='MNDDPG':
            with np.load(folder/'prediction.npz') as f:
                z=score(delay=A['delays'][-1],xi=GAINS[-1],detail=True)
                delta=np.abs(z-f['scores'][-1,-1])
                print('prediction mean abs.',delta.mean((0,1)),'max',delta.max(),flush=True)
                if delta.mean((0,1)).max()>.0002:raise ValueError('Delay replay mismatch')
        print(f'CPU replay OK   {n} {m}',flush=True)
    print('CPU endpoint pairs',count,'max absolute difference',worst,flush=True)

if __name__=='__main__':
    replay()
