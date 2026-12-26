"""Extract a joint actor, startup priors and calibration inputs from the current Chapter 4 run."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configuration import A, CASES, EP, SEEDS, TRAIN, SETTINGS, loc, sha, write
from runner import get_actor, generate_tracks, rollout, startup_velocities
from reference_env import geometry, observe
from reference_networks import local_batch
from export_models import Policy


@torch.no_grad()
def prepare(out, seed):
    torch.set_num_threads(1)
    i = SEEDS.index(seed)
    folder = loc(4,'MNDDPG')
    assert not set(TRAIN) & set(CASES)
    assert json.loads((folder/'initial.json').read_text())['seeds'] == SEEDS
    weights = torch.load(folder/'actor_100.pt', weights_only=True, map_location='cpu')
    assert all(x.shape[0] == 4*len(SEEDS) for x in weights.values())
    one = {k:v[i*4:i*4+4].clone() for k,v in weights.items()}
    actor = get_actor({100:one},4,'MNDDPG',1,100)
    cfg = SETTINGS['MNDDPG']
    def simulate(layouts):
        return rollout(actor,4,'MNDDPG',case_ids=layouts,tracks=generate_tracks(4,layouts),
                       reactive_targets=True,centroid_gain=cfg['centroid_gain'])
    check = simulate(CASES)
    with np.load(folder/'endpoint.npz') as z:
        assert z['seeds'].tolist()==SEEDS and z['cases'].tolist()==CASES
        chk = check['base'].sum((1,2))/4
        np.testing.assert_allclose(chk,z['scores'][0,i,:,0],rtol=0,atol=1e-5)
        max_error=float(abs(chk-z['scores'][0,i,:,0]).max())
    prior = startup_velocities(folder,SEEDS,A['startup_window'])[EP[-1],i]
    assert prior.shape == (4,5,2) and np.all(np.isfinite(prior))
    training = simulate(TRAIN)
    idx = np.random.default_rng(seed).choice(len(TRAIN)*30,128,replace=False)
    ep, k = divmod(idx,30)
    boats = training['positions'][ep,k]
    targets = training['reference_positions'][ep,k]
    rel, valid = geometry(boats,targets,np.arange(9,13),np.ones((len(k),4),bool))
    if not valid.all():
        raise ValueError('Calibration requires complete observations')
    previous = boats-training['positions'][ep,np.maximum(0,k-1)]
    state = observe(rel,valid,previous)
    tokens = state[:,:,:-2].reshape(len(k),4,5,4)
    max_deviation=0.
    for mask in ('normal','removed','blank'):
        data=tokens.copy()
        if mask=='removed': data[:,:,0]=0
        if mask=='blank': data.fill(0)
        obs = np.concatenate([data.reshape(len(k),4,-1),previous.astype(np.float32)],-1)
        ref=(.1*actor(local_batch(torch.from_numpy(obs[None]))).tanh()).numpy()
        for a in range(4):
            compact=data[:,a,1:,:3] if mask=='removed' else data[:,a,:,:3]
            pred=Policy(one,a).eval()(torch.from_numpy(obs[:,a,-2:]),torch.from_numpy(compact)).numpy()
            np.testing.assert_allclose(ref[a],pred,atol=3.e-6,rtol=0)
            max_deviation=max(max_deviation,float(abs(ref[a]-pred).max()))
    out.mkdir(exist_ok=True,parents=True)
    torch.save(one,out/'actor_100.pt')
    np.save(out/'startup.npy',prior)
    np.savez_compressed(out/'calibration.npz',objects=tokens[:,:,:,:3],previous=state[:,:,-2:],
                        layouts=np.array(TRAIN)[ep],steps=k)
    meta = dict(method='MNDDPG',seed=seed,seed_index=i,boats=4,targets=2,episode=100,
                startup_window=A['startup_window'],start_gain=A['prediction_gain'],
                centroid_gain=cfg['centroid_gain'],calibration='128 steps sampled without replacement from final actor rollouts on the 100 training layouts',
                max_endpoint_error=max_error, max_export_fp32_error=max_deviation,
                chapter4={f:sha(folder/f) for f in ('actor_100.pt','startup.npz','runtime.json')},
                files={f:sha(out/f) for f in ('actor_100.pt','startup.npy','calibration.npz')})
    write(out/'capture_metadata.json',meta)
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',default=SEEDS[0],type=int)
    opt=parser.parse_args()
    prepare(opt.out,opt.seed)
