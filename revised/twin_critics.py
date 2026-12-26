import math

import torch
from torch.nn import functional as F

from reference_networks import joint_batch, local_batch, minimize, unstack


def soft_action(actor, state, noise):
    mean, log_std = actor.distribution(state)
    z = mean + log_std.exp() * noise
    log_normal = -.5 * (noise.square() + math.log(2 * math.pi)) - log_std
    log_jacobian = 2 * (math.log(2) - z - F.softplus(-2 * z))
    return .1 * z.tanh(), (log_normal - log_jacobian).sum(-1)


def matd3_delay(method, policy_delay=None):
    """Number of critic updates per policy and target network update."""
    if policy_delay is None:
        return 2 if method == "MATD3" else 1
    if method != "MATD3" or type(policy_delay) is not int or policy_delay < 1:
        raise ValueError("policy_delay must be a positive integer specific to MATD3")
    return policy_delay


def matd3_smoothing(method, target_noise_std=None, target_noise_clip=None):
    for name, val in (("target_noise_std", target_noise_std), ("target_noise_clip", target_noise_clip)):
        if val is not None and (method != "MATD3" or not math.isfinite(val) or val < 0.):
            raise ValueError(f"{name} must be finite, nonnegative and specific to MATD3")
    return (.02 if target_noise_std is None else target_noise_std,
            .05 if target_noise_clip is None else target_noise_clip)


def update_critics(next_actor, critics, targets, optimizers, log_alpha, data, gamma=.9, *,
                   target_noise_std=.02, target_noise_clip=.05, smoothing_counts=None):
    state, command, reward, next_state, noise = data
    n = state.size(2)
    with torch.no_grad():
        obs = local_batch(next_state)
        eps = local_batch(noise)
        if log_alpha is None:
            smooth = (target_noise_std * eps).clamp(-target_noise_clip, target_noise_clip)
            target_command = .1 * next_actor(obs).tanh()
            action = (target_command + smooth).clamp(-.1, .1)
            if smoothing_counts is not None:
                # Before joint_batch duplicates actions for the different critics.
                # Count per training seed. No extra draws, gradients or host synchronization.
                def count(v):
                    return v.reshape(smoothing_counts.shape[0], -1).sum(1)
                smoothing_counts[:,0].add_(action.numel() // smoothing_counts.shape[0])
                smoothing_counts[:,1].add_(count(smooth.abs() >= target_noise_clip))
                smoothing_counts[:,2].add_(count(action.abs() >= .1))
                smoothing_counts[:,3].add_(count((action.abs() >= .1).all(-1)))
        else:
            action, log_prob = soft_action(next_actor, obs, eps)
        next_joint = joint_batch(next_state)
        next_actions = joint_batch(unstack(action, n))
        future = torch.minimum(*(q(q.features(next_joint), next_actions)[..., 0] for q in targets))
        if log_alpha is not None:
            future = future - log_alpha.exp() * log_prob
        target = local_batch(reward[..., None]).squeeze(-1) + gamma * future
    joint, sampled = joint_batch(state), joint_batch(command)
    for q, opt in zip(critics, optimizers):
        value = q(q.features(joint), sampled)[..., 0]
        minimize((value - target).square(), q, opt, .5)


def update_policy(actor, target_actor, critics, targets, optimizer, own, log_alpha, alpha_opt, data, tau=.01):
    state, replay, noise = data
    n = state.size(2)
    local, joint = local_batch(state), joint_batch(state)
    if log_alpha is None:
        action = joint_batch(unstack(.1 * actor(local).tanh(), n))
        mixed = torch.where(own, action, joint_batch(replay))
        q = critics[0]
        loss = -q(q.features(joint).detach(), mixed)[..., 0]
    else:
        action, log_prob = soft_action(actor, local, local_batch(noise))
        all_actions = joint_batch(unstack(action, n))
        mixed = torch.where(own, all_actions, all_actions.detach())
        values = [q(q.features(joint).detach(), mixed)[..., 0] for q in critics]
        loss = log_alpha.detach().exp() * log_prob - torch.minimum(*values)
        alpha_opt.zero_grad(set_to_none=True)
        alpha_loss = -(log_alpha * (log_prob.detach() - 2)).mean(dim=1).sum()
        alpha_loss.backward(inputs=(log_alpha,))
        alpha_opt.step()
    minimize(loss, actor, optimizer, 1.)
    with torch.no_grad():
        pairs = list(zip(targets, critics))
        if log_alpha is None:
            pairs.append((target_actor, actor))
        for target, online in pairs:
            torch._foreach_lerp_(list(target.parameters()), list(online.parameters()), tau)
