"""Checks for the sequential actor updates, including independent Adam histories.

Run from the project root with Python 3.13 and the training dependencies:
python -B revised/tests/test_happo.py
"""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import configuration  # Add the local training engine to the import path.
from train_reference import adam, log_density, models
from reference_networks import Actor, local_batch
from happo import SequentialUpdate, team_targets, team_value


class HAPPOTests(unittest.TestCase):
    def test_joint_targets(self):
        rewards = np.array([[[2., 0.], [3., 1.], [4., 2.]]])
        value = np.array([[.25, .5, .75, 1.]])
        target, weights = team_targets(rewards, value, .9, .95)
        delta = np.array([1+.9*.5-.25, 2+.9*.75-.5, 3+.9-.75])
        adv = np.array([sum((.9*.95)**j * x for j,x in enumerate(delta[i:]))
                        for i in range(3)])
        np.testing.assert_allclose(target[0], value[0,:3]+adv)
        np.testing.assert_allclose(weights[0], (adv-adv.mean())/(adv.std()+1.e-8))

    def test_cpu(self):
        self.compare(torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        self.compare(torch.device('cuda'))

    def compare(self, device):
        # Reference implementation has a separate Actor and optimizer for
        # every boat, without the batched parameter bank or captured graph.
        torch.set_num_threads(1)
        torch.manual_seed(336)
        seeds, n, t = [137, 174], 4, 8
        s = len(seeds)
        actor, critic = models(n, 'HAPPO', device, seeds)
        other, _ = models(n, 'MAPPO', device, seeds)
        for a,b in zip(actor.parameters(),other.parameters(),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        lr = torch.tensor(.0002,device=device)
        opt_q = adam(critic,.0005)
        learner = SequentialUpdate(actor,critic,opt_q,lr,seeds,n,2,2,.15,.01)
        nets, opts = [], []
        for i in range(s*n):
            net = Actor([torch.Generator()],gaussian=True).to(device)
            net.load_state_dict({k:v[i:i+1] for k,v in actor.state_dict().items()})
            nets.append(net)
            opts.append(adam(net,lr))
        rng = [np.random.default_rng([seed,2]) for seed in seeds]
        replay_rng = [np.random.default_rng([seed,2]) for seed in seeds]
        order_rng = [np.random.default_rng([seed,91]) for seed in seeds]
        for ep in range(3):
            lr.fill_(.0002/(ep+1))
            states = torch.randn(s,t,n,4*(n-1+n//2)+2,device=device)
            states[...,3:-2:4] = 1.
            with torch.no_grad():
                self.assertEqual(tuple(team_value(critic,states).shape),(s,t))
                mean = actor(local_batch(states))
                z = mean + actor.log_std.exp()*torch.randn_like(mean)
                old = log_density(z,mean,actor.log_std).reshape(s,n,t).transpose(1,2)
                z = z.reshape(s,n,t,2).transpose(1,2)
            weights = torch.randn(s,t,device=device)
            learner.update(states,z,old,torch.randn_like(weights),weights,rng)
            order, trace = learner.trace[-1]
            np.testing.assert_array_equal(order,np.stack([r.permutation(n) for r in order_rng]))
            self.assertEqual(learner.completed,(ep+1)*4)
            for k in range(s):
                batches = np.stack([replay_rng[k].permutation(t) for _ in range(2)]).reshape(4,-1)
                factor = torch.ones(t,device=device)
                for j,who in enumerate(order[k]):
                    idx = k*n+who
                    net, opt = nets[idx], opts[idx]
                    obs, x, before = states[k,:,who], z[k,:,who], old[k,:,who]
                    np.testing.assert_allclose(trace[0,k,j],factor.log().cpu().numpy(),rtol=1e-4,atol=1e-4)
                    def ratio(ids):
                        mean = net(obs[ids][None])[0]
                        dist = torch.distributions.Normal(mean, net.log_std[0].clamp(-4,1).exp())
                        return (dist.log_prob(x[ids]).sum(-1)-before[ids]).exp()
                    for ids in batches:
                        r = ratio(ids)
                        a = factor[ids]*weights[k,ids]
                        obj = torch.minimum(r*a,r.clamp(.85,1.15)*a)
                        loss = -obj.mean()-.01*net.log_std.clamp(-4,1).sum()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        opt.step()
                    with torch.no_grad():
                        factor *= ratio(slice(None))
                    for (name,p),q in zip(actor.named_parameters(),net.parameters(),strict=True):
                        if name == 'local.attention.qkv.b':
                            # A constant key bias shifts every key logit in a row
                            # equally and cancels under softmax. Near-zero
                            # gradients here are particularly sensitive to Adam's eps.
                            torch.testing.assert_close(p[idx,64:128],q[0,64:128],rtol=0,atol=6e-5)
                            for sl in (slice(64),slice(128,None)):
                                torch.testing.assert_close(p[idx,sl],q[0,sl],rtol=2e-4,atol=2e-5)
                        else:
                            torch.testing.assert_close(p[idx],q[0],rtol=2e-4,atol=2e-5)
            with torch.no_grad():
                policy = actor(local_batch(states))
                standalone = torch.stack([net(local_batch(states)[i:i+1])[0]
                                          for i,net in enumerate(nets)])
                torch.testing.assert_close(policy,standalone,rtol=1e-4,atol=2e-5)
            self.assertTrue(np.isfinite(trace).all())
            self.assertGreater(float(np.max(np.abs(trace[0,:,1:]))),1e-6)

if __name__=='__main__':
    unittest.main(verbosity=2)
