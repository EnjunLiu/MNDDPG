"""Matched actor gradient contrasts. Train each agent with the unaltered minibatch."""
import copy
from reference_networks import local_batch, unstack
import torch
import numpy as np
from train_reference import mael_adjustment
from reference_networks import joint_batch, advantage

class GradientProbe:
    def __init__(self,cfg,seeds,method='MNDDPG',n=4):
        self.cfg,self.seeds,self.n,self.method=cfg,seeds,n,method
        self.data=[]
        self.names=['replay','replay_mael','current','current_mael']
    def __call__(self,step,update,batch,ix,actor,optimizer,critic,target_actor,target_critic,own,
                 noise,disturbance,boats,targets):
        if step%30:
            update(batch)
            return
        n=self.n
        state,command,reward,nxt=[torch.as_tensor(x,device=own.device) for x in batch]
        local=local_batch(state)
        frozen=copy.deepcopy(actor)
        pi=joint_batch(unstack(.1*frozen(local).tanh(),n))
        replay=joint_batch(command)
        with torch.no_grad():
            eps=local_batch(torch.as_tensor(noise,device=own.device))
            now=(.1*actor(local).tanh()+eps).clamp(-.1,.1)
            alternative=torch.where(own,replay,joint_batch(unstack(now,n)))
            ref=joint_batch(unstack(.1*target_actor(local).tanh(),n))
            y=local_batch(reward[...,None]).squeeze(-1)+self.cfg['gamma']*target_critic(
                target_critic.features(joint_batch(nxt)))[...,0]
        update(batch)
        with torch.no_grad(): head=critic(critic.features(joint_batch(state)))
        mixed=torch.where(own,pi,ref)
        gradients=[]
        for u in (replay,alternative):
            perturb=mael_adjustment(head,u,mixed,own,critic,self.cfg['mael_gain'])
            for choice in (u,perturb):
                a=advantage(head,choice,mixed,own,critic.action_scale,critic.teammate_scale)
                g=torch.autograd.grad((head[...,0]+a-y).square().mean(1).sum(),
                                     tuple(frozen.parameters()),retain_graph=True)
                gradients.append(torch.cat([x.flatten(1) for x in g],1))
        g=torch.stack(gradients,1)
        actual=torch.cat([p.grad.flatten(1) for p in actor.parameters()],1)
        expected=g[:,int(self.method=='MNDDPG')]
        error=(actual-expected/(expected.norm(dim=1,keepdim=True)+1.e-6).clamp(min=1)).abs().amax(1)
        gram=torch.bmm(g.double(),g.double().transpose(1,2))
        self.data.append((step//30,ix.copy(),gram.unflatten(0,(-1,n)).sum(1).cpu().numpy(),
                          error.cpu().numpy()))
    def save(self,path):
        e,ix,gram,error=map(np.stack,zip(*self.data))
        assert np.array_equal(e,np.arange(1,101))
        assert np.isfinite(gram).all() and np.max(error)<.0001, np.max(error)
        np.savez_compressed(path/'probe.npz',gram=gram,seeds=self.seeds,variant=self.names,epochs=e,indices=ix,
                            actual_clipped_gradient_max_error=error)
