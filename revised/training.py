"""The main comparison, all-off control and matched component ablations."""
from configuration import (A, PRIMARY, SINGLE, FLEET, SEEDS, CASES, EP, XI,
                           SIGMAS, DELAYS, GAINS, DATA, OUT, loc, settings)
from runner import init, reftrain, reference_eval, save_result, startup_velocities
from cuda_sim import gpu_score
from gradients import GradientProbe
from functools import partial
import tempfile
import gc
import numpy as np
import torch

def array(path):
    with np.load(path) as z:
        assert z['seeds'].tolist()==SEEDS and z['cases'].tolist()==CASES
        return z['scores']

def store_scores(folder, name, scores, **labels):
    save_result(folder/(name+'.npz'), scores, SEEDS, CASES, **labels)

def evaluate_components(snap,folder,method,startup):
    # Identical disturbance streams for both reward shapes. No exploration during evaluation.
    score=partial(gpu_score,snap,FLEET,method,settings(method),SEEDS,[EP[-1]],CASES,detail=True)
    noise=np.stack([score(sigma=s)[0] for s in SIGMAS])
    clean=array(folder/'scores.npz')[-1]
    np.testing.assert_allclose(noise[0,...,:3],clean,atol=2.e-5,rtol=0.)
    store_scores(folder,'noise',noise,sigmas=SIGMAS,epoch=EP[-1])
    if method=='MNDDPG':
        pred=np.stack([np.stack([score(delay=d,xi=g,startup=startup)[0] if d else noise[0] for d in DELAYS]) for g in GAINS])
        with np.load(folder/'delay5.npz') as z:
            np.testing.assert_allclose(pred[-1,DELAYS.index(5),...,:3],z['scores'][-1],rtol=0,atol=2e-5)
        store_scores(folder,'prediction',pred,gains=GAINS,delays=DELAYS,epoch=EP[-1])

def fit(n,m):
    dest=loc(n,m)
    if dest.exists():raise FileExistsError(dest)
    cfg=settings(m)
    print('Training',n,m,len(SEEDS),'seeds',flush=True)
    full=n==FLEET and m=='MNDDPG'
    probe=GradientProbe(cfg,SEEDS,n=n) if full else None
    with tempfile.TemporaryDirectory(prefix='.fit-',dir=OUT) as tmp:
        from pathlib import Path
        slot=Path(tmp)
        window=A['startup_window'] if full else None
        snap=reftrain(slot,n,m,cfg,SEEDS,EP,probe,keep=True,startup_window=window)
        startup=startup_velocities(slot,SEEDS,window) if full else None
        (slot/'config.json').rename(slot/'runtime.json')
        if probe:probe.save(slot)
        action=partial(gpu_score,snap,n,m,cfg,SEEDS,EP,CASES)
        for delay in ([0,A['joint_delay']] if n==FLEET and m not in SINGLE else [0]):
            key='delay5' if delay else 'scores'
            xi=XI if delay and full else 0.
            z=action(delay=delay,xi=xi,startup=startup)
            assert z.shape==(len(EP),len(SEEDS),len(CASES),3)
            store_scores(slot,key,z,epochs=EP,xi=xi,delay=delay)
            end=reference_eval(snap,n,m,cfg,SEEDS,[EP[-1]],CASES,delay=delay,xi=xi,startup=startup,
                               trajectory=slot/'first.npz' if delay==0 else None)
            store_scores(slot,'endpoint5' if delay else 'endpoint',end,epochs=[EP[-1]],xi=xi,delay=delay)
            print('  delay',delay,'mean',z[1:,...,0].mean(),'max CPU/GPU difference',abs(z[-1]-end[0]).max(),flush=True)
        if n==FLEET and m in ('MNDDPG','norm_reward'):
            evaluate_components(snap,slot,m,startup)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not slot.resolve().is_relative_to(OUT.resolve()) or not dest.resolve().is_relative_to(DATA.resolve()):
            raise ValueError('Cannot publish outside active data')
        slot.rename(dest)
    print('Complete',n,m,flush=True)
    del snap,action
    gc.collect()
    torch.cuda.empty_cache()

def train_all():
    init()
    if DATA.exists():raise RuntimeError('Training requires a fresh staging area')
    OUT.mkdir(parents=True,exist_ok=True)
    for n,m in (*PRIMARY,*[(FLEET,name) for name in SINGLE]):fit(n,m)
