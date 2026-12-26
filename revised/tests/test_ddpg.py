import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import configuration
from train_reference import off_policy_step


class Policy(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(offset, dtype=torch.float64))

    def forward(self, observations):
        return observations + self.offset


class ActionValue(torch.nn.Module):
    kind = "q"

    def __init__(self, direction):
        super().__init__()
        self.direction = torch.nn.Parameter(torch.tensor(direction, dtype=torch.float64))
        self.calls = []

    def features(self, states):
        return states

    def forward(self, features, commands):
        self.calls.append((features.detach().clone(), commands.detach().clone()))
        return (commands * (self.direction + features + commands)).sum((-1, -2)).unsqueeze(-1)


class ReplayPolicyTests(unittest.TestCase):
    def run_update(self, method):
        actor, target = Policy(.36), Policy(-.73)
        critic, target_critic = ActionValue([1.2, -.80]), ActionValue([-.65, 1.65])
        states = torch.linspace(-.4, .4, 48, dtype=torch.float64).reshape(2, 4, 3, 2)
        next_states = .8 - states
        actions = -.09 + .24 * states
        rewards = torch.arange(24, dtype=torch.float64).reshape(2, 4, 3)
        own = torch.eye(3, dtype=torch.bool).repeat(2, 1)[:, None, :, None]
        with patch("train_reference.minimize") as optimize:
            off_policy_step(actor, critic, target, target_critic, None, None, own,
                            method, (states, actions, rewards, next_states),
                            m3_gain=.01, tau=0., gamma=.9)
        self.assertEqual(optimize.call_count, 2)
        attacks = int(method == "M3DDPG")
        self.assertEqual(len(critic.calls), 2 + attacks)
        self.assertEqual(len(target_critic.calls), 1 + attacks)
        for seed in range(2):
            for i in range(3):
                row = seed * 3 + i
                current = actions[seed].clone()
                future = .1 * torch.tanh(next_states[seed] - .73)
                torch.testing.assert_close(critic.calls[0][1][row], actions[seed])
                torch.testing.assert_close(critic.calls[-1][0][row], states[seed])
                torch.testing.assert_close(target_critic.calls[-1][0][row], next_states[seed])
                if attacks:
                    torch.testing.assert_close(critic.calls[1][1][row], current)
                    torch.testing.assert_close(target_critic.calls[0][1][row], future)
                    for j in range(3):
                        if i == j:
                            continue
                        for net, obs, cmd in ((critic, states[seed], current),
                                              (target_critic, next_states[seed], future)):
                            g = net.direction.detach() + obs[:, j] + 2 * cmd[:, j]
                            cmd[:, j] -= .01 * g / (g.norm(dim=1, keepdim=True) + 1.e-8)
                current[:, i] = .1 * torch.tanh(states[seed, :, i] + .36)
                torch.testing.assert_close(critic.calls[-1][1][row], current)
                torch.testing.assert_close(target_critic.calls[-1][1][row], future)

    def test_maddpg_keeps_teammates_from_replay(self):
        self.run_update("MADDPG")

    def test_m3ddpg_uses_online_for_replay_and_target_for_next_actions(self):
        self.run_update("M3DDPG")


if __name__ == "__main__":
    unittest.main()
