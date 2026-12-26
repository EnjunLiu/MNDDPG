import copy
import json
import math
import time
import numpy as np
import torch

from reference_env import advance_reactive_targets, executed, geometry, observe, score
from reference_networks import Actor, Critic, advantage, joint_batch, local_batch, minimize, unstack
from twin_critics import soft_action, update_critics, update_policy, matd3_smoothing, matd3_delay
from configuration import PPO_METHODS


def models(n, name, device, seeds, critic_action_scale=1., teammate_scale=1., focal_pool=0.):
    gaussian = name in PPO_METHODS
    kind = "v" if gaussian else "q" if name in ("MADDPG", "M3DDPG", "MATD3", "MASAC") else "nash"
    gens = [torch.Generator().manual_seed(1000*s+i) for s in seeds for i in range(n)]
    actor = Actor(gens, gaussian, state_std=name=="MASAC").to(device)
    value_gens = gens[::n] if name == "HAPPO" else gens
    critic = Critic(value_gens, n, kind, critic_action_scale, teammate_scale, focal_pool).to(device)
    return actor, critic


def adam(model, lr):
    cuda = next(model.parameters()).is_cuda
    return torch.optim.Adam(model.parameters(), lr=lr, fused=cuda, capturable=cuda)


@torch.no_grad()
def orthogonalize(model):
    for name, weight in model.named_parameters():
        if name.endswith(".w"):
            blocks = weight.chunk(3, dim=-1) if name.endswith("qkv.w") else (weight,)
            for block in blocks:
                original = block.cpu()
                u, _, vh = torch.linalg.svd(original, full_matrices=False)
                scale = torch.linalg.vector_norm(original, dim=(-2, -1), keepdim=True) / math.sqrt(min(block.shape[-2:]))
                block.copy_(scale * (u @ vh))


def teammate_perturbation(critic, features, actions, own, gain):
    with torch.enable_grad():
        sample = actions.detach().requires_grad_()
        g, = torch.autograd.grad(critic(features.detach(), sample).sum(), sample)
    return actions - gain * (~own) * g / (g.norm(dim=-1, keepdim=True) + 1e-8)


def mael_adjustment(head, sampled, mixed, own, critic, mael_gain):
    move = sampled.detach().requires_grad_()
    err = advantage(head, move, mixed.detach(), own, critic.action_scale, critic.teammate_scale)
    gradient, = torch.autograd.grad(err.square().sum(), move)
    size = gradient.flatten(1).norm(dim=-1).clamp(min=1)
    return sampled - mael_gain * ~own * gradient / size[:, None, None, None]


def off_policy_step(actor, critic, target_actor, target_critic, pi_opt, q_opt, own, name, data, mael_gain=.5, tau=.01, m3_gain=.5, gamma=.9):
    state, replay_action, reward, next_state = data
    n = state.size(2)
    local, joint = local_batch(state), joint_batch(state)
    sampled = joint_batch(replay_action)
    with torch.no_grad():
        target_next = target_critic.features(joint_batch(next_state))
        if critic.kind == "nash":
            ref = joint_batch(unstack(.1 * target_actor(local).tanh(), n))
        if critic.kind == "q":
            next_action = joint_batch(unstack(.1 * target_actor(local_batch(next_state)).tanh(), n))
            if name == "M3DDPG":
                next_action = teammate_perturbation(target_critic, target_next, next_action, own, m3_gain)
            future = target_critic(target_next, next_action)[..., 0]
        else:
            future = target_critic(target_next)[..., 0]
        y = local_batch(reward[..., None]).squeeze(-1) + gamma * future
    features = critic.features(joint)
    if critic.kind == "nash":
        head = critic(features)
        q = head[..., 0] + advantage(head, sampled, ref, own, critic.action_scale, critic.teammate_scale)
    else:
        q = critic(features, sampled)[..., 0]
    minimize((q - y).square(), critic, q_opt, .5)

    pi = joint_batch(unstack(.1 * actor(local).tanh(), n))
    if critic.kind == "nash":
        mixed = torch.where(own, pi, ref)
        with torch.no_grad():
            head = critic(critic.features(joint))
        adjusted = sampled
        if name not in ("no_mael", "all_off"):
            adjusted = mael_adjustment(head, sampled, mixed, own, critic, mael_gain)
        pi_loss = (head[..., 0] + advantage(head, adjusted, mixed, own, critic.action_scale, critic.teammate_scale) - y).square()
    else:
        with torch.no_grad():
            features = critic.features(joint)
        teammates = sampled
        if name == "M3DDPG":
            teammates = teammate_perturbation(critic, features, sampled, own, m3_gain)
        mixed = torch.where(own, pi, teammates)
        pi_loss = -critic(features,mixed)[...,0]
    minimize(pi_loss, actor, pi_opt, 1.)
    with torch.no_grad():
        for target, online in ((target_actor, actor), (target_critic, critic)):
            torch._foreach_lerp_(list(target.parameters()), list(online.parameters()), tau)


def log_density(z, mean, log_std):
    return (-.5*((z-mean) * (-log_std).exp()).square() - log_std - .5*math.log(2*math.pi)).sum(-1)


def ppo_step(actor, critic, pi_opt, q_opt, data, clip=.2, entropy=.01):
    state, z, old_log, returns, gae = data
    prediction = critic(critic.features(joint_batch(state)))[..., 0]
    minimize((prediction - local_batch(returns[..., None]).squeeze(-1)).square(), critic, q_opt, .5)
    log_std = actor.log_std.clamp(-4, 1)
    log_new = log_density(local_batch(z), actor(local_batch(state)), log_std)
    ratio = (log_new - local_batch(old_log[..., None]).squeeze(-1)).exp()
    weight = local_batch(gae[..., None]).squeeze(-1)
    surrogate = torch.minimum(ratio*weight, ratio.clamp(1-clip, 1+clip)*weight)
    minimize(-surrogate - entropy*log_std.sum(-1), actor, pi_opt, 1.)


class FixedBatch:
    def __init__(self, update, device):
        self.update, self.device, self.calls = update, device, 0

    def __call__(self, arrays):
        batch = [torch.as_tensor(a, device=self.device) for a in arrays]
        self.calls += 1
        if self.device.type == "cpu" or self.calls < 4:
            self.update(batch)
            return
        if self.calls == 4:
            self.static = [x.clone() for x in batch]
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.update(self.static)
        else:
            for target, value in zip(self.static, batch):
                target.copy_(value)
        self.graph.replay()


def actor_cosine_rates(initial, episodes, floor, *, lr_after_40=None,
                       actor_lr_after_80=None, actor_decay=None, actor_step=None):
    """Half cosine sampled at both endpoints. The floor is relative to the initial LR."""
    if floor is None:
        return None
    if any(x is not None for x in (lr_after_40, actor_lr_after_80, actor_decay, actor_step)):
        raise ValueError("Cosine and other actor schedules are mutually exclusive")
    if not 0 < floor < 1 or episodes < 2 or not math.isfinite(initial) or initial <= 0:
        raise ValueError("Cosine needs a positive initial rate, at least two episodes and 0 < floor < 1")
    return tuple(initial * (floor + (1 - floor) * (1 + math.cos(math.pi * i / (episodes - 1))) / 2)
                 for i in range(episodes))


def smooth_actor_rates(initial, episodes, *, actor_cosine_floor=None, actor_sigmoid=None, **other):
    """One shared episode clock for the reference trainer and CUDA development runs."""
    if actor_sigmoid is None:
        return actor_cosine_rates(initial, episodes, actor_cosine_floor, **other)
    if actor_cosine_floor is not None or any(v is not None for v in other.values()):
        raise ValueError("Choose only one actor schedule")
    midpoint, width, floor = actor_sigmoid
    if not (math.isfinite(initial) and initial > 0 and 1 < midpoint < episodes
            and math.isfinite(width) and width > 0 and 0 < floor < 1):
        raise ValueError("Invalid actor sigmoid: expected midpoint, width and relative floor")
    def level(episode):
        t = math.exp(-abs(episode-midpoint)/width)
        return (t if episode >= midpoint else 1.) / (1. + t)
    start, end = level(1), level(episodes)
    if start <= end:
        raise ValueError("Sigmoid is numerically constant")
    return tuple(initial * (floor + (1.-floor) * ((level(e)-end)/(start-end)))
                 for e in range(1, episodes+1))


def train(n, name, device, *, seeds, out, rates, tracks,
          mael_gain=.5, exploration_std=.01, target_tau=.01, actor_head_scale=1.,
          history_scale=1., initial_command=None, initialization_seeds=None, orthogonal_init=False,
          replay_interval=1, critic_initialization_seeds=None, head_decay_half_life=None,
          execution_noise=0., save_learning_curve=False, exploration_decay=None, ppo_log_std=-1.,
          sac_temperature=.05, critic_action_scale=1., ppo_gae_lambda=.95, replay_capacity=None,
          ppo_clip=.2, rotated_early_fraction=0., critic_value_init_scale=1.,
          teammate_scale=1., focal_pool=0., m3_gain=.5, ppo_entropy=.01, gamma=.9, ppo_epochs=5, ppo_minibatches=2,
          reactive_targets=False, centroid_gain=.1, checkpoint_interval=20, normalize_positions=False, reward_scale=1.,
          lr_after_40=None, actor_lr_after_80=None, gradient_probe=None, actor_decay=None, actor_step=None,
          target_noise_std=None, target_noise_clip=None, policy_delay=None, actor_cosine_floor=None,
          actor_sigmoid=None, startup_window=None):
    policy_delay = matd3_delay(name, policy_delay)
    target_noise_std, target_noise_clip = matd3_smoothing(name, target_noise_std, target_noise_clip)
    out.mkdir(parents=True, exist_ok=True)
    model_seeds = seeds if initialization_seeds is None else initialization_seeds
    actor, critic = models(n, name, device, model_seeds, critic_action_scale, teammate_scale, focal_pool)
    if critic_initialization_seeds is not None:
        critic = models(n, name, device, critic_initialization_seeds, critic_action_scale, teammate_scale, focal_pool)[1]
    if orthogonal_init:
        orthogonalize(actor)
        orthogonalize(critic)
    with torch.no_grad():
        actor.head.w.mul_(actor_head_scale)
        critic.head.w[..., 0].mul_(critic_value_init_scale)
    if initial_command is not None:
        bias = torch.as_tensor(np.arctanh(initial_command / .1), device=device, dtype=actor.head.b.dtype)
        with torch.no_grad():
            actor.head.b.copy_(bias.repeat(len(seeds), 1))
    is_ppo = name in PPO_METHODS
    sequential = name == "HAPPO"
    if is_ppo:
        with torch.no_grad():
            actor.log_std.fill_(ppo_log_std)
    twin = name in ("MATD3", "MASAC")
    lr_pi, lr_q = rates
    episodes = len(tracks[0])
    schedule = smooth_actor_rates(lr_pi, episodes, actor_cosine_floor=actor_cosine_floor,
                                  actor_sigmoid=actor_sigmoid, lr_after_40=lr_after_40,
                                  actor_lr_after_80=actor_lr_after_80, actor_decay=actor_decay, actor_step=actor_step)
    budget = 30 * episodes
    replay_batch = 16 * replay_interval
    config = dict(method=name, n=n, training_seeds=seeds, episodes=episodes, steps=30,
        environment="fixed prerecorded references", activation="ReLU", hidden=64, gamma=gamma, batch=30//ppo_minibatches if is_ppo else replay_batch,
        learning_rate_actor=lr_pi, learning_rate_critic=lr_q, alpha=(0 if name in ("no_mael", "all_off") else mael_gain) if critic.kind=="nash" else None,
        m3_gain=m3_gain if name=="M3DDPG" else None, centroid_gain=0 if name in ("no_adjustment","all_off") else centroid_gain,
        h="norm" if name in ("norm_reward","all_off") else "flat", weights=[.1,.8,.1], executed_norm_cap=.1*np.sqrt(2),
        torch=torch.__version__, device=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device), interaction_budget_per_seed=budget,
        replay_actions="pre-adjustment commands", observation_memory="last executed displacement",
        noise_std=None if is_ppo else exploration_std, target_tau=None if is_ppo else target_tau,
        critic_model={"q":"centralized nonlinear joint state-action Q, 130->64 ReLU->1","nash":"quadratic advantage","v":"centralized state value"}[critic.kind],
        ppo=dict(epochs=ppo_epochs, gae_lambda=ppo_gae_lambda, ratio_clip=ppo_clip, entropy=ppo_entropy, initial_log_std=ppo_log_std, action="0.1*tanh(normal sample)") if is_ppo else None)
    if name in ("MADDPG", "M3DDPG"):
        config["actor_teammate_source"] = "replay"
    if name == "M3DDPG":
        config.update(attack_direction="negative normalized gradient per teammate",
                      actor_attack_critic="online", td_attack_critic="target")
    if sequential:
        config.update(critic_model="centralized team state value", team_reward="mean of shaped ASV rewards",
                      actor_update="sequential PPO with prior-agent likelihood ratios",
                      order_stream=91, agent_order="independent permutation per seed and episode")
        config["ppo"]["minibatches"] = ppo_minibatches
    config["training_reward_scale"] = reward_scale
    if reward_scale != 1.:
        sac_temperature *= reward_scale
    if replay_capacity is None:
        replay_capacity = budget
    else:
        config["replay_capacity"] = replay_capacity
    if critic.kind != "v":
        config["critic_action_scale"] = critic_action_scale
    if critic_value_init_scale != 1.:
        config["critic_value_head_initial_scale"] = critic_value_init_scale
    if teammate_scale != 1.:
        config["critic_teammate_action_scale"] = teammate_scale
    if focal_pool:
        config["critic_focal_pool_weight"] = focal_pool
    if tracks is not None:
        config.update(environment="prerecorded tracks independent of ASV actions, new scenario each episode", targets=tracks[1].shape[-2],
                      command_bounds=[-.1,.1], time_limit_bootstrapped=True)
        if tracks[0].ndim == 4:
            config["environment"] = "prerecorded tracks independent of ASV actions, per-seed track order"
    if reactive_targets:
        config.update(environment="reactive potential-field targets", command_bounds=[-.1,.1])
    config["actor_head_scale"] = actor_head_scale
    if exploration_decay is not None:
        config["exploration_decay"] = dict(final_std=exploration_decay[0], final_episode=exploration_decay[1])
    if history_scale != 1.:
        config["history_scale"] = history_scale
    if normalize_positions:
        config["position_units"] = "nominal sensing radius per ASV"
    if rotated_early_fraction:
        config["frame_rotation"] = dict(fraction=rotated_early_fraction, through_episode=200,
                                        quarter_turns="training_frame_quarter_turns.npy")
    if initial_command is not None:
        config["initial_command_bias_before_inverse_tanh"] = initial_command.tolist()
    if initialization_seeds is not None:
        config["network_initialization_seeds"] = model_seeds
    if critic_initialization_seeds is not None:
        config["critic_initialization_seeds"] = critic_initialization_seeds
    if head_decay_half_life is not None:
        config["actor_head_decay_half_life_updates"] = head_decay_half_life
    if execution_noise:
        config["training_execution_noise"] = dict(sigma=execution_noise, step_probability=.5)
    if orthogonal_init:
        config["linear_initialization"] = "orthogonal, matched per-projection Frobenius norm"
    if replay_interval != 1 and not is_ppo:
        config["replay_update_interval"] = replay_interval
    if twin:
        config.update(critic_model="two independent centralized nonlinear Q functions", policy_delay=policy_delay)
        if name=="MASAC":
            config.update(noise_std=None, target_entropy=-2, entropy_coordinates="normalized tanh action",
                          initial_temperature=sac_temperature, temperature_lr=.0003, log_std_bounds=[-5,2])
        else:
            config.update(target_noise_std=target_noise_std, target_noise_clip=target_noise_clip)
    if lr_after_40 is not None:
        config["lr_multiplier_after_episode_40"] = lr_after_40
    if actor_lr_after_80 is not None:
        config["actor_lr_multiplier_after_episode_80"] = actor_lr_after_80
    if actor_decay is not None:
        if not 0 < actor_decay <= 1 or lr_after_40 is not None or actor_lr_after_80 is not None:
            raise ValueError("Choose a single actor learning-rate schedule")
        config["actor_rate_factor_per_episode"] = actor_decay
    if actor_step is not None:
        if any(v is not None for v in (lr_after_40, actor_lr_after_80, actor_decay)):
            raise ValueError("Choose a single actor learning-rate schedule")
        if not (1 <= actor_step[0] < 100 and 0 < actor_step[1] <= 1):
            raise ValueError("Invalid actor learning-rate step")
        config["actor_step"] = dict(after_episode=actor_step[0], multiplier=actor_step[1])
    if schedule is not None:
        config["actor_lr_by_episode"] = schedule
        if actor_sigmoid is not None:
            config["actor_sigmoid"] = actor_sigmoid
        else:
            config["actor_cosine_floor"] = actor_cosine_floor
    if schedule is not None or lr_after_40 is not None or actor_lr_after_80 is not None or actor_decay is not None or actor_step is not None:
        lr_pi = torch.tensor(lr_pi, device=device)
        lr_q = torch.tensor(lr_q, device=device)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    opt_q = adam(critic, lr_q)
    if sequential:
        from happo import SequentialUpdate, team_targets, team_value
        hap = SequentialUpdate(actor, critic, opt_q, lr_pi, seeds, n, ppo_epochs,
                               ppo_minibatches, ppo_clip, ppo_entropy)
    elif head_decay_half_life is None:
        opt_pi = adam(actor, lr_pi)
    else:
        decay = (1 - 2**(-1 / head_decay_half_life)) / lr_pi
        groups = [{"params": [actor.head.w], "weight_decay": decay},
                  {"params": [p for p in actor.parameters() if p is not actor.head.w], "weight_decay": 0.}]
        opt_pi = torch.optim.AdamW(groups, lr=lr_pi, fused=device.type=="cuda", capturable=device.type=="cuda")
    s = len(seeds)
    if is_ppo and not sequential:
        update = FixedBatch(lambda batch: ppo_step(actor, critic, opt_pi, opt_q, batch, ppo_clip, ppo_entropy), device)
    elif twin:
        critic_seeds = model_seeds if critic_initialization_seeds is None else critic_initialization_seeds
        gens = [torch.Generator().manual_seed(30_000_000+1000*seed+i) for seed in critic_seeds for i in range(n)]
        second = Critic(gens,n,"q",critic_action_scale,teammate_scale,focal_pool).to(device)
        if orthogonal_init:
            orthogonalize(second)
        with torch.no_grad():
            second.head.w[..., 0].mul_(critic_value_init_scale)
        critics = (critic,second)
        targets = tuple(copy.deepcopy(q) for q in critics)
        optimizers = (opt_q,adam(second,lr_q))
        target_actor = copy.deepcopy(actor) if name=="MATD3" else actor
        eye = torch.eye(n,dtype=torch.bool,device=device).repeat(s,1)[:,None,:,None]
        log_alpha = alpha_opt = None
        if name=="MASAC":
            log_alpha = torch.full((s*n,1),math.log(sac_temperature),device=device,requires_grad=True)
            alpha_opt = torch.optim.Adam([log_alpha],lr=.0003,fused=device.type=="cuda",capturable=device.type=="cuda")
        q_update = FixedBatch(lambda b: update_critics(target_actor,critics,targets,optimizers,log_alpha,b,gamma,
                                                       target_noise_std=target_noise_std, target_noise_clip=target_noise_clip),device)
        pi_update = FixedBatch(lambda b: update_policy(actor,target_actor,critics,targets,opt_pi,eye,log_alpha,alpha_opt,b,target_tau),device)
        rng_update = [np.random.default_rng([seed,3]) for seed in seeds]
    elif not sequential:
        target_actor, target_critic = copy.deepcopy(actor), copy.deepcopy(critic)
        eye = torch.eye(n, dtype=torch.bool, device=device).repeat(s,1)[:,None,:,None]
        update = FixedBatch(lambda batch: off_policy_step(actor, critic, target_actor, target_critic, opt_pi, opt_q, eye, name, batch, mael_gain, target_tau, m3_gain, gamma), device)
    if tracks[0].ndim == 4:
        start_cases, path_cases = tracks
    else:
        start_cases = np.broadcast_to(tracks[0][:,None],(episodes,s,*tracks[0].shape[1:]))
        path_cases = np.broadcast_to(tracks[1][:,None],(episodes,s,*tracks[1].shape[1:]))
    if rotated_early_fraction:
        turns = np.zeros((episodes, s), dtype=np.int8)
        for col, seed in enumerate(seeds):
            rng = np.random.default_rng([seed, 82])
            order = rng.permutation(200)
            chosen = order[:round(200 * rotated_early_fraction)]
            turns[chosen, col] = 1 + np.arange(len(chosen)) % 3
        rotations = np.array([[[1, 0], [0, 1]], [[0, 1], [-1, 0]],
                              [[-1, 0], [0, -1]], [[0, -1], [1, 0]]])[turns]
        start_cases = np.einsum("esni,esij->esnj", start_cases, rotations)
        path_cases = np.einsum("estmi,esij->estmj", path_cases, rotations)
        np.save(out / "training_frame_quarter_turns.npy", turns)
    radii = np.arange(9, 9+n)
    position_units = radii[None,:,None,None] if normalize_positions else 1.
    rng_noise = [np.random.default_rng([seed, 1]) for seed in seeds]
    if execution_noise:
        disturbance = []
        for seed in seeds:
            rng = np.random.default_rng([seed, 41])
            active_steps = rng.random(budget) < .5
            disturbance.append(execution_noise * active_steps[:,None,None] * rng.standard_normal((budget,n,2)))
        disturbance = np.stack(disturbance)
    elif gradient_probe is not None:
        # The paired probe also needs the realized perturbation in noise-free runs.
        disturbance = np.zeros((s, budget, n, 2), dtype=np.float64)
    rng_batch = [np.random.default_rng([seed, 2]) for seed in seeds]
    active = np.ones((s,n), bool)
    d = 4*(n-1+path_cases.shape[-2]) + 2
    states = np.empty((s,budget,n,d),np.float32)
    after = np.empty_like(states)
    actions = np.empty((s,budget,n,2),np.float32)
    if gradient_probe is not None:
        exploration = np.empty_like(actions)
        replay_targets = np.empty((s,budget,path_cases.shape[-2],2))
    match = np.empty((s,budget,n),np.float32)
    formation = np.empty_like(match)
    poses = np.empty((s,episodes,31,n,2),np.float32)
    if startup_window is not None:
        startup_samples, startup_valid = [], []
    zstore = np.empty((s,30,n,2),np.float32)
    logstore = np.empty((s,30,n),np.float32)
    value = np.empty((s,31) if sequential else (s,31,n),np.float32)
    si = np.arange(s)[:,None]
    snapshots = save_learning_curve
    if snapshots:
        torch.save(actor.state_dict(), out/"actor_000.pt")
    begin = time.monotonic()
    for episode in range(episodes):
        if schedule is not None:
            lr_pi.fill_(schedule[episode])
        if episode and actor_decay is not None:
            lr_pi.mul_(actor_decay)
        if actor_step is not None and episode == actor_step[0]:
            lr_pi.mul_(actor_step[1])
        if episode == 40 and lr_after_40 is not None:
            lr_pi.mul_(lr_after_40[0])
            lr_q.mul_(lr_after_40[1])
        if episode == 80 and actor_lr_after_80 is not None:
            lr_pi.mul_(actor_lr_after_80)
        sigma = exploration_std
        if exploration_decay is not None:
            end_std, end_episode = exploration_decay
            sigma += (end_std - exploration_std) * min(1., episode / (end_episode - 1))
        starts, paths = start_cases[episode], path_cases[episode]
        boats, prev = starts.copy(), np.zeros_like(starts)
        target_positions = paths[:,0]
        poses[:,episode,0] = boats
        for k in range(30):
            idx = 30*episode + k
            rel, mask = geometry(boats, target_positions, radii, active)
            if startup_window is not None and k == 0:
                start_positions, start_mask = rel + boats[:,:,None], mask
            state = observe(rel / position_units, mask, history_scale * prev)
            states[:,idx] = state
            gaussian = np.stack([r.standard_normal((n,2)) for r in rng_noise]).astype(np.float32)
            with torch.no_grad():
                inputs = torch.as_tensor(state[:,None], device=device)
                obs = local_batch(inputs)
                if name=="MASAC":
                    noise = torch.as_tensor(gaussian.reshape(s*n,1,2),device=device)
                    command = soft_action(actor,obs,noise)[0].reshape(s,n,2).cpu().numpy()
                elif is_ppo:
                    logits = actor(obs)
                    sd = actor.log_std.clamp(-4,1)
                    z = logits + sd.exp() * torch.as_tensor(gaussian.reshape(s*n,1,2),device=device)
                    zstore[:,k] = z.reshape(s,n,2).cpu().numpy()
                    logstore[:,k] = log_density(z,logits,sd).reshape(s,n).cpu().numpy()
                    if sequential:
                        value[:,k] = team_value(critic, inputs).reshape(s).cpu().numpy()
                    else:
                        value[:,k] = critic(critic.features(joint_batch(inputs))).reshape(s,n).cpu().numpy()
                    command = (.1*z.tanh()).reshape(s,n,2).cpu().numpy()
                else:
                    logits = actor(obs)
                    command = (.1*logits.tanh()).reshape(s,n,2).cpu().numpy() + sigma*gaussian
                    if tracks is not None or reactive_targets:
                        command = command.clip(-.1,.1)
            if gradient_probe is not None:
                exploration[:,idx] = sigma*gaussian
                replay_targets[:,idx] = target_positions
            applied = command + disturbance[:,idx] if execution_noise else command
            move = executed(applied, rel, mask, config["centroid_gain"], active)
            reward, _, formation[:,idx] = score(rel, mask, move, prev, radii, flat=config["h"]=="flat")
            boats = boats + move
            target_positions = advance_reactive_targets(target_positions, boats) if reactive_targets else paths[:,k+1]
            prev = move
            poses[:,episode,k+1] = boats
            actions[:,idx], match[:,idx] = command, reward
            nxt, visible = geometry(boats, target_positions, radii, active)
            if startup_window is not None and k + 1 == startup_window:
                valid = start_mask & visible
                displacement = nxt + boats[:,:,None] - start_positions
                startup_samples.append(np.where(valid[...,None], displacement / startup_window, 0.))
                startup_valid.append(valid)
            after[:,idx] = observe(nxt / position_units, visible, history_scale * prev)
            if not is_ppo and idx+1 >= replay_batch and (idx+1) % replay_interval == 0:
                first = max(0, idx+1-replay_capacity)
                ix = first + np.stack([r.choice(idx+1-first,replay_batch,replace=False) for r in rng_batch])
                batch = [a[si,ix] for a in (states,actions,match,after)]
                batch[2] *= reward_scale
                if twin:
                    noise = np.stack([r.standard_normal((replay_batch,n,2)) for r in rng_update]).astype(np.float32)
                    q_update([*batch,noise])
                    update_number = (idx+1-replay_batch)//replay_interval + 1
                    if update_number % policy_delay == 0:
                        if name=="MASAC":
                            noise = np.stack([r.standard_normal((replay_batch,n,2)) for r in rng_update]).astype(np.float32)
                        pi_update([batch[0],batch[1],noise])
                elif gradient_probe is not None:
                    gradient_probe(idx+1, update, batch, ix, actor, opt_pi, critic, target_actor, target_critic, eye,
                                   exploration[si,ix], disturbance[si,ix], poses[si,ix//30,ix%30], replay_targets[si,ix])
                else:
                    update(batch)
        if sequential:
            with torch.no_grad():
                final_state = torch.as_tensor(after[:,idx,None], device=device)
                value[:,30] = team_value(critic, final_state).reshape(s).cpu().numpy()
            steps = slice(30*episode,30*(episode+1))
            targets, weights = team_targets(reward_scale*match[:,steps], value, gamma, ppo_gae_lambda)
            hap.update(states[:,steps], zstore, logstore, targets, weights, rng_batch)
        elif is_ppo:
            with torch.no_grad():
                final_state = torch.as_tensor(after[:,idx,None], device=device)
                value[:,30] = critic(critic.features(joint_batch(final_state))).reshape(s,n).cpu().numpy()
            rewards = reward_scale * match[:,30*episode:30*(episode+1)]
            deltas = rewards + gamma*value[:,1:] - value[:,:-1]
            advantages = deltas.copy()
            for k in range(28,-1,-1):
                advantages[:,k] += gamma*ppo_gae_lambda*advantages[:,k+1]
            returns = value[:,:-1] + advantages
            weights = (advantages - advantages.mean(axis=1, keepdims=True)) / (advantages.std(axis=1,keepdims=True)+1e-8)
            for epoch in range(ppo_epochs):
                ids = np.stack([r.permutation(30) for r in rng_batch])
                for ix in np.split(ids,ppo_minibatches,axis=1):
                    update([states[si,30*episode+ix],zstore[si,ix],logstore[si,ix],returns[si,ix],weights[si,ix]])
        if snapshots and (episode+1)%checkpoint_interval==0 and episode+1!=episodes:
            torch.save(actor.state_dict(), out/f"actor_{episode+1:03d}.pt")
        if (episode+1)%20==0:
            print(f"{n} {name} {episode+1}/{episodes} {time.monotonic()-begin:.0f}s",flush=True)
    if startup_window is not None:
        np.savez_compressed(out/"startup.npz", seeds=seeds, episodes=np.arange(1,episodes+1),
                            window=startup_window, samples=np.stack(startup_samples), valid=np.stack(startup_valid))
    if sequential:
        hap.save(out)
    torch.save(actor.state_dict(), out/f"actor_{episodes:03d}.pt")
    if tracks is not None:
        np.savez_compressed(out/"learning.npz",seeds=seeds,reward=match.reshape(s,episodes,30,n).sum((2,3))/n)
        return
    torch.save(critic.state_dict(), out/"critic_100.pt")
    np.savez_compressed(out/"training.npz", seeds=seeds, positions=poses, commands=actions.reshape(s,100,30,n,2),
        reward=match.reshape(s,100,30,n), formation=formation.reshape(s,100,30,n))
