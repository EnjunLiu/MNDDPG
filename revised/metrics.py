"""Seed-level estimation and paired tests for Chapter 4. No layout treated as a replicate."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
NAMES=('base_return','nearest_target','lower_tail','paired_win_rate','attainment')
SIGN=np.array([1,-1,1,1,1])
from configuration import METHODS
def save_csv(path,rows):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def holm(ps):
    ps=np.asarray(ps,dtype=float)
    assert ps.ndim==1 and np.isfinite(ps).all() and np.all((ps>=0)&(ps<=1))
    order=np.argsort(ps,kind='stable')
    adj=np.empty_like(ps)
    adj[order]=np.minimum(1.,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    return adj
def corrected(rows,key='p'):
    for row,p in zip(rows,holm([r[key] for r in rows])):row['holm_p']=p
    return rows
def paired(delta,bootstrap=20000,seed=248500):
    delta=np.asarray(delta,dtype=np.float64)
    assert delta.ndim==1 and np.isfinite(delta).all() and len(delta)>1
    wins=int((delta>0.).sum())
    losses=int((delta<0.).sum())
    p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    idx=np.random.default_rng(seed).integers(len(delta),size=(bootstrap,len(delta)))
    lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
    return dict(difference=delta.mean(),ci_low=lo,ci_high=hi,wins=wins,losses=losses,ties=len(delta)-wins-losses,p=p)
def rank(x,axis=0):
    a=np.moveaxis(x,axis,0)
    return np.moveaxis(1+(a[:,None]<a[None,:]).sum(axis=1),0,axis)
def metrics(scores,opponents,threshold):
    """Input scores have axes [episode, training seed, layout, (return, nearest, tracking)].
    The opponents array has shape [other methods, episode, seed, layout] of base returns.
    Output shape is [episode, seed, metric]. Pass exactly the requested episodes in."""
    assert scores.shape[:3]==opponents.shape[1:] and opponents.shape[0]==len(METHODS)-1
    assert scores.ndim==4 and np.isfinite(scores).all() and np.isfinite(opponents).all()
    y=scores[...,0]
    k=max(1,round(.2*y.shape[-1]))
    mean=y.mean(-1)
    lower=np.partition(y,k-1,axis=-1)[...,:k].mean(-1)
    win=100*((y>opponents).mean((0,3))+.5*(y==opponents).mean((0,3)))
    return np.stack([mean,scores[...,1].mean(-1),lower,win,100.*(mean>=threshold)],axis=-1)
def profile(scores,threshold):
    """Method x episode x training seed x case x score. No initialization excluded here."""
    values=np.stack([metrics(y,np.delete(scores[...,0],i,axis=0),threshold) for i,y in enumerate(scores)])
    assert np.allclose(values[...,3].mean(0),50.)
    return values
def panel(scores,threshold,ns,m=METHODS):
    assert len(scores)==len(m) and scores.shape[1]==101
    hist=profile(scores,threshold)
    block=hist[:,1:].mean(1)
    result=[]
    h=block
    window="1-100"
    avg=h.mean(1)
    sd=h.std(1,ddof=1)
    ranks=rank(avg*SIGN)
    for i,name in enumerate(m):
        for j,key in enumerate(NAMES):
            result.append(dict(boats=ns,period=window,method=name,metric=key,mean=avg[i,j],sd=sd[i,j],
                               rank=int(ranks[i,j]),best_count=int((ranks[:,j]==1).sum())))
    tests=[dict(boats=ns,baseline=m[i],**paired(block[0,:,0]-block[i,:,0])) for i in range(1,len(m))]
    by_ep=hist[...,0].mean(2)
    ep_sd=hist[...,0].std(2,ddof=1)
    r=rank(by_ep)
    curves=[]
    for e in range(101):
        runner=1+np.argmax(by_ep[1:,e])
        row=dict(boats=ns,episode=e,rank=int(r[0,e]),leader_count=int((r[:,e]==1).sum()),
                 top_baseline=m[runner],margin=by_ep[0,e]-by_ep[runner,e])
        row.update({name:by_ep[i,e] for i,name in enumerate(m)})
        row.update({name+'_sd':ep_sd[i,e] for i,name in enumerate(m)})
        curves.append(row)
    return result,tests,curves,block

def gap(gram,cumulative=True):
    # Input [episode, seed, variant, variant], variants in GradientProbe.names order.
    g=gram.cumsum(axis=0) if cumulative else gram
    def diff(i,j):
        den=g[...,j,j]
        assert np.all(den>0.)
        return np.sqrt(np.maximum(0.,(g[...,i,i]+den-2*g[...,i,j])/den))
    return np.stack([diff(0,2),diff(1,3)],axis=-1)
