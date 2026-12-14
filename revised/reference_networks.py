import math

import torch
from torch import nn
from torch.nn import functional as F


class Linear(nn.Module):
    def __init__(self, gens, inputs, outputs, per_projection=None):
        super().__init__()
        limit = math.sqrt(6 / (inputs + (per_projection or outputs)))
        self.w = nn.Parameter(torch.stack([torch.empty(inputs, outputs).uniform_(-limit, limit, generator=g) for g in gens]))
        self.b = nn.Parameter(torch.zeros(len(gens), outputs))

    def forward(self, x):
        y = torch.bmm(x.reshape(x.size(0), -1, x.size(-1)), self.w) + self.b[:, None]
        return y.reshape(*x.shape[:-1], y.size(-1))


class Norm(nn.Module):
    def __init__(self, k, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(k, d))
        self.bias = nn.Parameter(torch.zeros(k, d))

    def forward(self, x):
        shape = (x.size(0),) + (1,) * (x.ndim - 2) + (x.size(-1),)
        return F.layer_norm(x, (x.size(-1),)) * self.scale.view(shape) + self.bias.view(shape)


class Attention(nn.Module):
    def __init__(self, gens, d):
        super().__init__()
        self.qkv = Linear(gens, d, 3*d, d)
        self.norm = Norm(len(gens), d)

    def forward(self, x, mask=None, pool_weights=None):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-2), -1e8)
        y = scores.softmax(dim=-1) @ v + x
        if mask is None:
            pooled = y.mean(dim=-2) if pool_weights is None else (y * pool_weights).sum(dim=-2)
            return self.norm(pooled)
        return self.norm((y * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1, keepdim=True))


class Local(nn.Module):
    def __init__(self, gens):
        super().__init__()
        self.first, self.second = Linear(gens, 3, 64), Linear(gens, 64, 64)
        self.norm = Norm(len(gens), 64)
        self.attention = Attention(gens, 64)

    def forward(self, state):
        obj = state[..., :-2].reshape(*state.shape[:-1], -1, 4)
        valid = obj[..., 3] > 0
        first = torch.arange(valid.size(-1), device=state.device) == 0
        mask = valid | ((~valid.any(dim=-1, keepdim=True)) & first)
        emb = self.norm(self.second(self.first(obj[..., :3]).relu()).relu())
        return torch.cat((self.attention(emb, mask), state[..., -2:]), dim=-1)


class Actor(nn.Module):
    def __init__(self, gens, gaussian=False, state_std=False):
        super().__init__()
        self.local = Local(gens)
        self.hidden, self.norm, self.head = Linear(gens, 66, 64), Norm(len(gens), 64), Linear(gens, 64, 2)
        if gaussian:
            self.log_std = nn.Parameter(torch.full((len(gens), 1, 2), -1.0))
        if state_std:
            self.std_head = Linear(gens, 64, 2)

    def features(self, state):
        return self.norm(self.hidden(self.local(state)).relu())

    def forward(self, state):
        return self.head(self.features(state))

    def distribution(self, state):
        features = self.features(state)
        return self.head(features), self.std_head(features).clamp(-5, 2)


class Critic(nn.Module):
    def __init__(self, gens, n, kind, action_scale=1., teammate_scale=1., focal_pool=0.):
        super().__init__()
        self.local, self.norm, self.team = Local(gens), Norm(len(gens), 66), Attention(gens, 66)
        self.kind, self.action_scale, self.teammate_scale = kind, action_scale, teammate_scale
        own = torch.eye(n).repeat(len(gens) // n, 1)[:, None, :, None]
        weights = (1 - focal_pool) / n + focal_pool * own if focal_pool else None
        self.register_buffer("pool_weights", weights, persistent=False)
        if kind == "q":
            self.action = Linear(gens, 2*n, 64)
            self.hidden = Linear(gens, 130, 64)
            self.head = Linear(gens, 64, 1)
            if teammate_scale != 1.:
                self.register_buffer("action_weights", teammate_scale + (1 - teammate_scale) * own, persistent=False)
        else:
            self.head = Linear(gens, 66, 14 if kind == "nash" else 1)

    def features(self, state):
        return self.team(self.norm(self.local(state)), pool_weights=self.pool_weights)

    def forward(self, features, action=None):
        if self.kind == "q":
            if self.teammate_scale != 1.:
                action = action * self.action_weights
            features = self.hidden(torch.cat((features, self.action(self.action_scale * action.flatten(-2))), dim=-1)).relu()
        return self.head(features)


def advantage(head, action, reference, own, action_scale=1., teammate_scale=1.):
    l, cross, quad, psi = (.1 * head[..., 1:].tanh()).split((3, 4, 4, 2), dim=-1)
    diff = action_scale * (action - reference)
    own_diff = (diff * own).sum(dim=-2)
    other = diff * ~own
    if teammate_scale != 1.:
        other = other * teammate_scale
    x, y = own_diff.unbind(-1)
    a, b, c = l.unbind(-1)
    result = -(F.softplus(a)*x + b*y).square() - (F.softplus(c)*y).square()
    cross = cross.unflatten(-1, (2, 2))
    quad = quad.unflatten(-1, (2, 2))
    linear = ((own_diff.unsqueeze(-2) @ cross).squeeze(-2) + psi) * other.sum(dim=-2)
    return result + linear.sum(dim=-1) + ((other @ quad) * other).sum(dim=(-1, -2))


def local_batch(state):
    return state.transpose(1, 2).flatten(0, 1)


def joint_batch(state):
    s, b, n, d = state.shape
    return state[:, None].expand(s, n, b, n, d).reshape(s*n, b, n, d)


def unstack(x, n):
    return x.unflatten(0, (-1, n)).transpose(1, 2)


def minimize(loss, net, optimizer, clip):
    optimizer.zero_grad(set_to_none=True)
    params = tuple(net.parameters())
    loss.mean(dim=1).sum().backward(inputs=params)
    with torch.no_grad():
        norm2 = torch.stack([p.grad.flatten(1).square().sum(1) for p in params]).sum(0)
        scale = (clip / (norm2.sqrt() + 1e-6)).clamp(max=1)
        for p in params:
            p.grad.mul_(scale.view(-1, *([1]*(p.ndim-1))))
    optimizer.step()
