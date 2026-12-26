"""Chapter 4 replay and training engine. Each fit retains one final actor and evaluates all episodes in memory."""
from configuration import TRAIN, PPO_METHODS, write
from contextlib import redirect_stdout
from unittest.mock import patch
import hashlib, json, os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import torch
import numpy as np
from tracks import generate_tracks
from train_reference import train
from reference_networks import Actor
from evaluate_reference import rollout
from reference_env import norm

def init():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(41)
    if not torch.cuda.is_available(): raise RuntimeError('Requires CUDA')


def options(n,cfg,tracks):
    values=dict(cfg)
    bias=values.pop('bias',0.)
    if bias:
        direction=tracks[1][:,0].mean((0,1))-tracks[0].mean(0)
        values['initial_command']=bias*direction/norm(direction)[:,None]
    return values

def reftrain(folder,n,method,cfg,seeds,epochs,probe=None,keep=False,*,device='cuda',startup_window=None):
    """Keep only required actor states in RAM. No change to CUDA rollout/update."""
    folder.mkdir(exist_ok=True,parents=True)
    tracks=generate_tracks(n,TRAIN)
    kwargs=options(n,cfg,tracks)
    snapshots={}
    def checkpoint(obj,file,*args,**kws):
        assert file.name.startswith('actor_')
        e=int(file.stem.split('_')[1])
        if e in epochs: snapshots[e]={k:v.detach().clone() for k,v in obj.items()}
    with (folder/'fit.log').open('w') as fp,redirect_stdout(fp),patch.object(torch,'save',checkpoint):
        train(n,method,torch.device(device),out=folder,seeds=seeds,tracks=tracks,
            reactive_targets=True,save_learning_curve=True,checkpoint_interval=1,gradient_probe=probe,
            startup_window=startup_window,**kwargs)
    assert list(snapshots)==list(epochs)
    if keep:
        if 0 in epochs:
            # Hash the deterministic part of the actor before the first transition.
            # Exploration-only heads are not read during deterministic evaluation.
            h=hashlib.sha256()
            keys=[]
            for k,v in sorted(snapshots[0].items()):
                if k=='log_std' or k.startswith('std_head.'):continue
                keys.append(k)
                h.update(json.dumps((k,list(v.shape),str(v.dtype))).encode('utf8'))
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            obs={k:cfg.get(k,v) for k,v in [('normalize_positions',False),('history_scale',1.),('centroid_gain',.1)]}
            write(folder/'initial.json',dict(sha256=h.hexdigest(),keys=keys,inputs=obs,seeds=seeds,n=n))
        torch.save({k:v.cpu() for k,v in snapshots[100].items()},folder/'actor_100.pt')
    return snapshots

def get_actor(states,n,method,s,index):
    a=Actor([torch.Generator() for i in range(n*s)],method in PPO_METHODS,state_std=method=='MASAC')
    a.load_state_dict({k:v.cpu() for k,v in states[index].items()})
    return a.eval()

def startup_velocities(folder, seeds, window):
    """Index e uses only valid training displacements from completed episodes 1 through e."""
    with np.load(folder/'startup.npz') as z:
        samples, valid = z['samples'], z['valid']
        np.testing.assert_array_equal(z['seeds'], seeds)
        np.testing.assert_array_equal(z['episodes'], np.arange(1,len(samples)+1))
        if int(z['window']) != window or samples.shape != valid.shape+(2,):
            raise ValueError('Mismatched startup samples')
    totals = np.where(valid[...,None], samples, 0.).cumsum(axis=0)
    counts = valid.cumsum(axis=0)[...,None]
    return np.concatenate((np.zeros_like(totals[:1]), totals / np.maximum(1, counts)), axis=0)

def reference_eval(states,n,method,cfg,seeds,epochs,cases,*,delay=0,xi=0.,sigma=0.,detail=False,trajectory=None,
                   startup=None):
    res=[]
    tracks=generate_tracks(n,cases)
    for e in epochs:
        actor=get_actor(states,n,method,len(seeds),e)
        d=rollout(actor,n,method,case_ids=cases,tracks=tracks,reactive_targets=True,
                  centroid_gain=cfg.get('centroid_gain',.1),delay=delay,xi=xi,sigma=sigma,
                  initial_velocity=startup[e] if startup is not None and delay and xi else None,
                  normalize_positions=cfg.get('normalize_positions',False),history_scale=cfg.get('history_scale',1.))
        boats=d['positions']
        targets=d['reference_positions']
        if trajectory is not None and e==100:
            np.savez_compressed(trajectory,boats=boats[0],targets=targets[0],seed=seeds[0],layout=cases[0],delay=delay,xi=xi,sigma=sigma)
        dist=norm(boats[:,1:,:,None]-targets[:,1:,None])
        values=[d['base'].sum((1,2))/n,dist.min(-1).mean((1,2)),dist.min(-2).mean((1,2))]
        if detail:
            r=d['reward'].sum(2)
            values+=[(r*.9**np.arange(30)).sum(1),r.sum(1)]
        res.append(np.stack(values,axis=-1).reshape(len(seeds),len(cases),-1))
    return np.stack(res)
def save_result(file,data,seeds,cases,**extra):
    if not np.isfinite(data).all(): raise ValueError(file)
    np.savez_compressed(file,scores=data,seeds=seeds,cases=cases,**extra)
