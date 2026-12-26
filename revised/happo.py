"""HAPPO, Kuba et al. (ICLR 2022), Sec. 4.2 and App. D.4.

One value function per training seed estimates the per-ASV team reward.
Actors have separate parameters and Adam moments. Only the seed axis is
vectorized during an actor update. Each seed draws its own order of ASVs.
"""
import numpy as np
import torch

from reference_networks import Actor, minimize
from train_reference import FixedBatch, adam, log_density


def team_value(critic, state):
    """Joint observation [seed, time, agent, input] -> [seed, time]."""
    return critic(critic.features(state))[..., 0]


def team_targets(rewards, values, gamma, gae_lambda):
    """Time-limit bootstrapped team GAE from the frozen pre-update critic."""
    team = rewards.mean(axis=-1)
    advantage = team + gamma * values[:, 1:] - values[:, :-1]
    for t in range(advantage.shape[1] - 2, -1, -1):
        advantage[:, t] += gamma * gae_lambda * advantage[:, t + 1]
    target = advantage + values[:, :-1]
    centered = advantage - advantage.mean(axis=1, keepdims=True)
    weights = centered / (advantage.std(axis=1, keepdims=True) + 1e-8)
    return target, weights


def policy_loss(actor, state, z, old_log, weighted_advantage, clip, entropy):
    # Both policies use a=0.1*tanh(z), so the change-of-variable terms cancel.
    std_log = actor.log_std.clamp(-4, 1)
    ratio = (log_density(z, actor(state), std_log) - old_log).exp()
    surrogate = torch.minimum(ratio * weighted_advantage,
                              ratio.clamp(1-clip, 1+clip) * weighted_advantage)
    return -surrogate - entropy * std_log.sum(-1)


class SequentialUpdate:
    """Perform all PPO epochs for one agent before moving to the next agent."""

    def __init__(self, actor, critic, opt_q, lr, seeds, n, epochs, minibatches, clip, entropy):
        self.device = next(actor.parameters()).device
        self.actor = actor
        self.critic = critic
        self.opt_q = opt_q
        self.seeds = list(seeds)
        self.n = n
        self.epochs = epochs
        self.minibatches = minibatches
        self.clip = clip
        self.entropy = entropy
        self.orders = [np.random.default_rng([seed, 91]) for seed in seeds]
        self.row = torch.arange(len(seeds), device=self.device)
        self.local = Actor([torch.Generator() for _ in seeds], gaussian=True).to(self.device)
        self.opt = adam(self.local, lr)
        self.pi_step = FixedBatch(self._policy_step, self.device)
        self.v_step = FixedBatch(self._value_step, self.device)
        self.completed = 0
        self.trace = []
        # A single scratch actor per seed is used for the active boat. Keep
        # inactive parameters AND optimizer state frozen (zeroing gradients
        # alone would let Adam momentum change an inactive policy).
        self.bank = []
        for p, slot in zip(actor.parameters(), self.local.parameters(), strict=True):
            assert p.shape == (len(seeds)*n, *slot.shape[1:])
            self.bank.append((p, slot, torch.zeros_like(p), torch.zeros_like(p)))

    @torch.no_grad()
    def _load(self, indices):
        for p, slot, first, second in self.bank:
            slot.copy_(p.index_select(0, indices))
            state = self.opt.state.get(slot)
            if state:
                # Every agent has taken the same number of steps at the
                # beginning of each episode, regardless of the order.
                state['step'].fill_(self.completed)
                state['exp_avg'].copy_(first.index_select(0, indices))
                state['exp_avg_sq'].copy_(second.index_select(0, indices))

    @torch.no_grad()
    def _store(self, indices):
        for p, slot, first, second in self.bank:
            state = self.opt.state[slot]
            p.index_copy_(0, indices, slot)
            first.index_copy_(0, indices, state['exp_avg'])
            second.index_copy_(0, indices, state['exp_avg_sq'])

    def _policy_step(self, batch):
        loss = policy_loss(self.local, *batch, self.clip, self.entropy)
        minimize(loss, self.local, self.opt, 1.)

    def _value_step(self, batch):
        state, target = batch
        loss = (team_value(self.critic, state) - target).square()
        minimize(loss, self.critic, self.opt_q, .5)

    def update(self, states, z, old_log, targets, advantages, batch_rng):
        seeds, length, n = old_log.shape
        assert n == self.n and seeds == len(self.seeds)
        assert length % self.minibatches == 0
        state, z, old_log, targets, advantages = [
            torch.as_tensor(x, device=self.device)
            for x in (states, z, old_log, targets, advantages)
        ]
        # Use the same rollout, frozen team advantages and minibatch IDs for
        # every actor, with the same minibatch budget as MAPPO.
        permutations = np.stack([[r.permutation(length) for r in batch_rng]
                                 for _ in range(self.epochs)])
        batches = torch.as_tensor(permutations, device=self.device).reshape(
            self.epochs, seeds, self.minibatches, -1).transpose(1, 2).flatten(0, 1)
        order = np.stack([r.permutation(n) for r in self.orders])
        perm = torch.as_tensor(order, device=self.device)
        log_factor = torch.zeros_like(advantages)
        prefix, updates = [], []
        rows = self.row[:, None]
        for j in range(n):
            who = perm[:, j]
            indices = self.row * n + who
            self._load(indices)
            obs = state[self.row, :, who]
            sample = z[self.row, :, who]
            old = old_log[self.row, :, who]
            # Eq. (11) clips just the active policy ratio. Earlier policies
            # contribute their full product of post/pre-update densities.
            prefix.append(log_factor)
            weighted = advantages * log_factor.exp()
            for ids in batches:
                self.pi_step([x[rows, ids] for x in (obs, sample, old, weighted)])
            with torch.no_grad():
                new = log_density(sample, self.local(obs), self.local.log_std.clamp(-4, 1))
                delta = new - old
                updates.append(delta)
                log_factor = log_factor + delta
            self._store(indices)
        for ids in batches:
            self.v_step([state[rows, ids], targets[rows, ids]])
        self.completed += len(batches)
        trace = torch.stack([torch.stack(prefix, 1), torch.stack(updates, 1)])
        if not torch.isfinite(trace).all() or not torch.isfinite(log_factor.exp()).all():
            raise FloatingPointError('Non-finite HAPPO policy ratios')
        self.trace.append((order, trace.cpu().numpy()))

    def save(self, folder):
        order, change = map(np.stack, zip(*self.trace))
        np.savez_compressed(folder/'sequence.npz', seeds=self.seeds, order=order,
                            log_prefix=change[:, 0], log_ratio=change[:, 1],
                            steps_per_actor=self.completed)
