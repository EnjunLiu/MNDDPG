import numpy as np
import torch

from reference_env import advance_reactive_targets, executed, geometry, norm, observe, score
from reference_networks import Actor, local_batch, unstack


@torch.no_grad()
def predict(actor, state, n):
    policies = actor.head.w.shape[0] // n
    x = torch.from_numpy(state.reshape(policies,-1,n,state.shape[-1]))
    return unstack(.1*actor(local_batch(x)).tanh(), n).numpy().reshape(-1,n,2)


def rollout(actor, n, name, speed=1., radius=1., delay=0, xi=0., sigma=0., fault="",
            *, case_ids, tracks, history_scale=1., command_update=1.,
            reactive_targets=False, centroid_gain=.1, normalize_positions=False, initial_velocity=None):
    policies = actor.head.w.shape[0] // n
    cases = list(case_ids)*policies
    boats = np.tile(tracks[0],(policies,1,1))
    paths = np.tile(tracks[1],(policies,1,1,1))
    count = len(boats)
    radii = radius*np.arange(9,9+n)
    position_units = np.arange(9,9+n)[None,:,None,None] if normalize_positions else 1.
    gain = np.broadcast_to(0. if name in ("no_adjustment","all_off") else centroid_gain, (30,))
    flat = name not in ("all_off","norm_reward")
    history = [boats.copy()]
    valid_history, abs_history = [], []
    if initial_velocity is not None:
        initial_velocity = np.repeat(initial_velocity, len(case_ids), axis=0)
    prev = np.zeros_like(boats)
    noise = np.stack([np.random.default_rng([case,3]).standard_normal((30,n,2)) for case in cases])
    records = {k:[] for k in ("move","action_change","pair_error","reward","base","visible","active","distance","spacing_sum",
        "pairs","survivor_distance","survivor_spacing_sum","survivor_pairs","change_sum","change_count")}
    for k in range(30):
        active = np.ones((count,n),bool)
        if fault=="removal" and k>=10:
            active[:,0]=False
        rel, valid = geometry(boats, paths[:,k], radii, active)
        acquired = valid.copy()
        if fault=="dropout" and 10<=k<15:
            acquired[:,0]=False
        abs_history.append(rel+boats[:,:,None])
        valid_history.append(acquired)
        h = max(0,k-delay)
        visible = valid_history[h] & active[:,:,None]
        if h > 0:
            velocity = (abs_history[h]-abs_history[h-1])*valid_history[h-1][...,None]
        else:
            velocity = initial_velocity if initial_velocity is not None else 0.
        measured = abs_history[h] + xi*(k-h)*velocity - boats[:,:,None]
        obs = observe(measured / position_units,visible,history_scale * prev)
        policy_command = predict(actor,obs,n)
        if k and command_update != 1.:
            policy_command = previous_command + command_update * (policy_command - previous_command)
        previous_command = policy_command
        command = policy_command + sigma*noise[:,k]
        move = executed(command,measured,visible,gain[k],active)
        reward,base,_ = score(rel,valid,move,prev,radii,flat)
        if not flat:
            _,base,_ = score(rel,valid,move,prev,radii,True)
        diff = norm(move-prev)
        boats = boats+move
        if reactive_targets:
            paths[:,k+1] = advance_reactive_targets(paths[:,k], boats[:,active[0]], speed)
        history.append(boats.copy())
        post, post_valid = geometry(boats,paths[:,k+1],radii,active)
        distances = norm(boats[:,:,None]-paths[:,None,k+1])
        for key, cohort in (("",active),("survivor_",active & (np.arange(n)[None]!=0))):
            nearest = np.where(cohort[:,:,None],distances,np.inf).min(axis=1)
            group = post_valid[:,:,:n-1] if not key else geometry(boats,paths[:,k+1],radii,cohort)[1][:,:,:n-1]
            space = np.abs(norm(post[:,:,:n-1]) - .2*radii[None,:,None])
            records[key+"distance"].append(nearest)
            records[key+"spacing_sum"].append((space*group).sum((1,2)))
            records[key+"pairs"].append(group.sum((1,2)))
        pair_error = np.where(post_valid[:,:,:n-1],np.abs(norm(post[:,:,:n-1])-.2*radii[None,:,None]),np.nan)
        for key,val in (("move",move),("action_change",np.where(active & (k>0),diff,np.nan)),("pair_error",pair_error),
                        ("reward",reward*active),("base",base*active),("visible",visible),
                        ("active",active),("change_sum",(diff*active).sum(1)),("change_count",active.sum(1))):
            records[key].append(val)
        prev = move
    data = {key:np.stack(items,axis=1) for key,items in records.items()}
    data["positions"] = np.stack(history,axis=1)
    data["reference_positions"] = paths
    return data
