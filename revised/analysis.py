"""Tables from a single set of raw training runs. Episode 0 is a reference point only."""
import csv
import json
import numpy as np
from configuration import (TAB, DATA, OUT, C, CUT, A, SEEDS, CASES, EP, SIGMAS, DELAYS,
    GAINS, XI, METHODS, SIZES, SETTINGS, FLEET, read, digest, js, loc)
from metrics import (profile, panel, rank, metrics, SIGN, NAMES, paired, corrected, save_csv, gap)

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def aligned(path, fields):
    with np.load(path,allow_pickle=False) as z:
        for k,v in dict(seeds=SEEDS,cases=CASES,**fields).items():
            np.testing.assert_array_equal(z[k],v,err_msg=f'{path} / {k}')
        x=z['scores']
    if not np.isfinite(x).all():raise ValueError(path)
    return x

def load(n,m,delay=0):
    if delay not in (0,A['joint_delay']):raise ValueError(delay)
    f='delay5.npz' if delay else 'scores.npz'
    attrs=dict(epochs=EP)
    if delay:attrs.update(delay=delay,xi=XI if m=='MNDDPG' else 0.)
    x=aligned(loc(n,m)/f,attrs)
    if x.shape!=(len(EP),len(SEEDS),len(CASES),3):raise ValueError((n,m,x.shape))
    return x

def matrix(n,delay=0):return np.stack([load(n,m,delay) for m in METHODS])
def summary(n,x):
    h=profile(x,CUT[str(n)])
    curves=h[:,:,:,0].mean(2)
    byseed=h[:,1:].mean(1)
    means=byseed.mean(1)
    diff=curves[0]-curves[1:].max(0)
    alt=1+curves[1:,-1].argmax()
    enddiff=h[0,-1,:,0]-h[alt,-1,:,0]
    endpoints=paired(enddiff)
    order=rank(means*SIGN)
    base_opp=1+means[1:,0].argmax()
    return dict(boats=n,targets=n//2,leads=int((diff[1:]>0).sum()),ties=int((diff[1:]==0).sum()),
        last20_leads=int((diff[-20:]>0).sum()),final_rank=int(1+(curves[1:,-1]>curves[0,-1]).sum()),
        firsts=int(((means[0]*SIGN)>(means[1:]*SIGN).max(0)).sum()),
        mn_avg=means[0,0],mean_rival=METHODS[base_opp],rival_avg=means[base_opp,0],avg_margin=means[0,0]-means[base_opp,0],
        mn_end=curves[0,-1],best_opponent=METHODS[alt],opponent_end=curves[alt,-1],margin=diff[-1],
        final_seed_wins=endpoints['wins'],final_seed_losses=endpoints['losses'],final_seed_ties=endpoints['ties'],
        final_ci_low=endpoints['ci_low'],final_ci_high=endpoints['ci_high'],
        nonleading_episodes=' '.join(map(str,np.flatnonzero(diff[1:]<=0)+1)),
        nonleading_metrics=' '.join(key for i,key in enumerate(NAMES) if order[0,i]!=1 or (order[:,i]==1).sum()!=1),
        fixed_cutoff=CUT[str(n)])

def joint_outputs(clean, delayed, off, off5):
    table,per_seed,curves=[],[],[]
    for delay,mat,dis in ((0,clean,off),(A['joint_delay'],delayed,off5)):
        ref=mat[1:,...,0]
        pair=[]
        for label,x in (('Enabled',mat[0]),('Disabled',dis)):
            h=metrics(x,ref,CUT[str(FLEET)])
            block=h[1:].mean(0)
            pair.append(block)
            for seed,z in zip(SEEDS,block):
                per_seed.append(dict(delay=delay,variant=label,seed=seed,**dict(zip(NAMES,z))))
            for e,y in enumerate(h):
                curves.append(dict(delay=delay,variant=label,episode=e,**dict(zip(NAMES,y.mean(0))),
                    **{k+'_sd':v for k,v in zip(NAMES,y.std(0,ddof=1))}))
        for j,key in enumerate(NAMES):
            a,b=[h[:,j] for h in pair]
            table.append(dict(delay=delay,metric=key,enabled=a.mean(),enabled_sd=a.std(ddof=1),
                disabled=b.mean(),disabled_sd=b.std(ddof=1),**paired(SIGN[j]*(a-b))))
    save_csv(TAB/'joint.csv',corrected(table))
    save_csv(TAB/'joint_by_seed.csv',per_seed)
    save_csv(TAB/'joint_curves.csv',curves)

def individual():
    """The reward ratio uses the mean noiseless return of the corresponding reward model.
    Prediction compares each gain against zero on identical states at the start of a rollout.
    Gradient contrasts are measured on matched batches of the full MNDDPG trajectory.
    """
    results=[]
    def add(name,arm,grid,scores):
        assert scores.shape==(len(grid),len(SEEDS)) and np.isfinite(scores).all()
        for x,y in zip(grid,scores):
            results.append(dict(component=name,variant=arm,x=x,mean=y.mean(),sd=y.std(ddof=1)))
    main=loc(FLEET,'MNDDPG')
    for m,label in (('MNDDPG','flat'),('norm_reward','norm')):
        z=aligned(loc(FLEET,m)/'noise.npz',dict(epoch=EP[-1],sigmas=SIGMAS))
        assert z.shape==(len(SIGMAS),len(SEEDS),len(CASES),5)
        np.testing.assert_allclose(z[0,...,:3],load(FLEET,m)[-1],rtol=0,atol=2e-5)
        ret=z[...,3].mean(-1)
        if ret[0].mean()<=0:raise ValueError('Nonpositive reward ratio denominator')
        add('reward',label,SIGMAS,100*ret/ret[0].mean())
    with np.load(main/'probe.npz') as z:
        assert z['variant'].tolist()==['replay','replay_mael','current','current_mael']
        assert z['seeds'].tolist()==SEEDS and z['epochs'].tolist()==EP[1:]
        assert z['actual_clipped_gradient_max_error'].max()<1.e-4
        g=gap(z['gram'])
    for j,v in enumerate(['off','on']):add('gradient',v,EP[1:],g[...,j])
    pred=aligned(main/'prediction.npz',dict(epoch=EP[-1],gains=GAINS,delays=DELAYS))
    assert pred.shape==(len(GAINS),len(DELAYS),len(SEEDS),len(CASES),5)
    np.testing.assert_allclose(pred[-1,DELAYS.index(5),...,:3],load(FLEET,'MNDDPG',5)[-1],rtol=0,atol=2.e-5)
    for j,gain in enumerate(GAINS):
        add('prediction',f'{gain:g}',DELAYS,FLEET*(pred[j,...,0]-pred[0,...,0]).mean(-1))
    early=A['early_episodes']
    for m,v in [('MNDDPG','on'),('no_adjustment','off')]:
        add('centroid',v,EP[1:early+1],load(FLEET,m)[1:early+1,...,0].mean(-1))
    return results

def parameter_table():
    def render(v):return json.dumps(v,ensure_ascii=False) if v is not None else ''
    for field in dict.fromkeys(k for m in METHODS for k in SETTINGS[m]):
        yield dict(parameter=field,**{m:render(SETTINGS[m].get(field)) for m in METHODS})

def analyze():
    if js(OUT/'data_signature.json')['config_sha256']!=digest(C):
        raise ValueError('The settings differ from the data. Use project.py run.')
    TAB.mkdir(exist_ok=True,parents=True)
    mat={n:matrix(n) for n in SIZES}
    table,tests,curves,seeds=[],[],[],[]
    for n,x in mat.items():
        values,pairs,history,block=panel(x,CUT[str(n)],n)
        table.extend(values)
        tests.extend(pairs)
        curves.extend(history)
        for m,h in zip(METHODS,block):
            for seed,y in zip(SEEDS,h):
                seeds.append(dict(boats=n,method=m,seed=seed,**dict(zip(NAMES,y))))
    for key,items in [('table1',list(parameter_table())),('table2',table),('return_tests',corrected(tests)),
            ('by_seed',seeds),('curves',curves),('summary',[summary(n,x) for n,x in mat.items()])]:
        save_csv(TAB/(key+'.csv'),items)
    d=A['joint_delay']
    joint_outputs(mat[FLEET],matrix(FLEET,d),load(FLEET,'all_off'),load(FLEET,'all_off',d))
    save_csv(TAB/'individual.csv',individual())
