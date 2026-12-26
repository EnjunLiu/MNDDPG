"""Vectorized version of the reactive rollout, with double-precision geometry."""
from tracks import generate_tracks
from reference_networks import Actor, local_batch, unstack
import torch
import numpy as np
from contextlib import contextmanager
@contextmanager
def exact_matmul():
    old=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=old
def length(x,keep=False):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=keep)
def unit(x,eps):
    l=length(x,True)
    return x/torch.where(l>eps,l,torch.inf)
class Task:
    def __init__(self,n,device='cuda',cfg=None):
        self.n=n
        self.normalize=(cfg or {}).get('normalize_positions',False)
        self.history=(cfg or {}).get('history_scale',1.)
        self.slots=n+n//2-1
        self.radius=torch.arange(9,9+n,dtype=torch.float64,device=device)[:,None]
        self.neighbors=torch.as_tensor(np.where(~np.eye(n,dtype=bool))[1].reshape(n,n-1),device=device)
        self.type=(torch.arange(self.slots,device=device)>=n-1)
    def geometry(self,boats,targets):
        pos=torch.cat((boats[:,:,self.neighbors,:],targets[:,:,None,:,:].expand(-1,-1,self.n,-1,-1)),dim=-2)
        rel=pos-boats.unsqueeze(-2)
        return pos,rel,length(rel)<self.radius
    def observe(self,rel,mask,prev):
        if self.normalize: rel=rel/self.radius.unsqueeze(-1)
        if self.history!=1.:prev=self.history*prev
        x=torch.cat((rel.float().masked_fill(~mask[...,None],0),
                     (mask & self.type).unsqueeze(-1).float(),mask.unsqueeze(-1).float()),-1)
        return torch.cat((x.flatten(-2),prev.float()),-1)
    def execute(self,command,rel,mask,gain):
        center=rel.masked_fill(~mask[...,None],0).sum(-2)
        adj=(1-gain)*command+gain*.2*unit(center,1.e-12)
        return adj/torch.clamp(length(adj,True)/np.sqrt(.02),min=1.)
    def advance(self,targets,boats):
        count=targets.size(2)
        attr=(targets.sum(2,keepdim=True)-count*targets)/max(1,count-1)
        delta=targets.unsqueeze(-2)-boats.unsqueeze(-3)
        r=length(delta,True)
        rep=(delta/torch.where(r>1e-6,r**3,torch.inf)).sum(-2)
        f=unit(attr,1e-6)+3*unit(rep,1e-6)
        return targets+.1*f/(length(f,True)+1e-6)
    def reward(self,rel,mask,move,prev,flat=True,base=False):
        split=self.n-1
        near=rel[...,:split,:]
        desired=near-.2*self.radius.unsqueeze(-1)*unit(near,0.)
        q=torch.cat((desired,rel[...,split:,:]),dim=-2)
        def h(x):
            if not flat: return -length(x)
            u=x.square().sum(-1)
            return -u.square()/torch.sqrt(1.+u**3)
        diff=h(move.unsqueeze(-2)-q)
        if not base: diff=diff-h(q)
        diff=diff.masked_fill(~mask,0)
        def avg(x,m):
            return x.sum(-1)/m.sum(-1).clamp(min=1)
        team=avg(diff[...,:split],mask[...,:split])
        pursuit=avg(diff[...,split:],mask[...,split:])
        return .1*(h(move-prev)-h(prev))+(.1 if base else 1.)*(.8*pursuit+.1*team)

@torch.no_grad()
def collect_actor(snap,episodes,method):
    from configuration import PPO_METHODS
    actor=Actor([torch.Generator()],method in PPO_METHODS,state_std=method=='MASAC')
    for k,p in actor.named_parameters():
        states=[snap[e][k] for e in episodes]
        p.data=torch.cat(states,0).cuda() if len(states)>1 else states[0].cuda()
    return actor.eval()

@torch.no_grad()
def simulate(snap,n,method,cfg,seeds,episodes,cases,delay=0,xi=0.,sigma=0.,detail=False,startup=None):
    a,b=generate_tracks(n,cases)
    p=len(episodes)*len(seeds)
    actor=collect_actor(snap,episodes,method)
    t=Task(n,cfg=cfg)
    boats=torch.as_tensor(a,device='cuda').unsqueeze(0).expand(p,-1,-1,-1)
    targets=torch.as_tensor(b[:,0],device='cuda').unsqueeze(0).expand(p,-1,-1,-1)
    prev=torch.zeros_like(boats)
    gain=0 if method in ('no_adjustment','all_off') else cfg.get('centroid_gain',.1)
    flat=method not in ('norm_reward','all_off')
    if sigma:
        noise=np.stack([np.random.default_rng([case,3]).standard_normal((30,n,2)) for case in cases])
        noise=torch.tensor(noise,device='cuda')
    history=[]
    initial_velocity=None
    if startup is not None and delay and xi:
        initial_velocity=torch.as_tensor(startup[list(episodes)],device='cuda').flatten(0,1).unsqueeze(1)
    base=boats.new_zeros((p,len(cases)))
    nearest,tracking=base.clone(),base.clone()
    discounted,shaped=base.clone(),base.clone()
    for k in range(30):
        pos,rel,mask=t.geometry(boats,targets)
        measured,visible=rel,mask
        if delay:
            history.append((pos,mask))
            h=max(0,k-delay)
            current,visible=history[h]
            if h:
                past,prior_mask=history[h-1]
                measured=current+xi*(k-h)*(current-past)*prior_mask[...,None]-boats.unsqueeze(-2)
            else:
                measured=current-boats.unsqueeze(-2)
                if initial_velocity is not None:
                    measured=measured+xi*k*initial_velocity
        obs=t.observe(measured,visible,prev)
        command=unstack(.1*actor(local_batch(obs)).tanh(),n).double()
        if sigma: command=command+sigma*noise[:,k]
        move=t.execute(command,measured,visible,gain)
        base+=t.reward(rel,mask,move,prev,True,True).mean(-1)
        if detail:
            # Fixed gamma in the evaluation objective for all policies.
            rew=t.reward(rel,mask,move,prev,flat,False).sum(-1)
            discounted+=.9**k*rew
            shaped+=rew
        boats=boats+move
        targets=t.advance(targets,boats)
        distance=length(boats.unsqueeze(-2)-targets.unsqueeze(-3))
        nearest+=distance.amin(-1).mean(-1)/30
        tracking+=distance.amin(-2).mean(-1)/30
        prev=move
    values=[base,nearest,tracking]+([discounted,shaped] if detail else [])
    return torch.stack(values,-1).reshape(len(episodes),len(seeds),len(cases),len(values)).cpu().numpy()
def gpu_score(snap,n,method,cfg,seeds,epochs,cases,**kwargs):
    unit_cost=len(seeds)*len(cases)*n*(n+n//2-1)
    chunk=max(1,600000//unit_cost)
    with exact_matmul():
        return np.concatenate([simulate(snap,n,method,cfg,seeds,epochs[j:j+chunk],cases,**kwargs)
                               for j in range(0,len(epochs),chunk)],0)
