import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt

def setup_interactive_plot(visualize = True):
    '''Setup for interactive plotting'''
    if not visualize:
        return None, None
    plt.ion()  # Turn on interactive mode
    fig, ax = plt.subplots(figsize = (8, 8))
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.grid(True, alpha = 0.3)
    ax.legend()
    return fig, ax

def plot_rewards(rewards):
    '''Function to plot reward line'''
    plt.figure(figsize = (10, 6))
    plt.rcParams['font.family'] = 'Arial'
    plt.plot(range(1, len(rewards)), rewards[1:], label = 'Total Reward', color = 'blue')
    plt.xlabel('Episode')
    plt.ylabel('Total eeward')
    plt.title('Total reward over episodes')
    plt.legend()
    plt.grid(True)
    plt.show()

import numpy as np
import torch
from collections import deque
import random
import time
from env import Env
from networks import PolicyNetwork, ValueNetwork

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

'''parameters setting'''
n_ASV = 4
n_evader = 2
hidden_dim = 64
a_dim = 2
o_dim = 3
learning_rate = 1e-5
γ = 0.9
batch_size = 16
max_episodes = 100
max_steps = 30
buffer_size = 10000
α = 0.5
seed = 41 # 41 42 43 44 45
noise_std = 0.01
disturbance = 0

def set_seed(seed = 41):
    """Set fixed random seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def update_policy(i, μs, qs_i, states_batch, actions_batch, next_states_batch, rewards_batch, α, optimizers_μ_i, target_μs, target_qs):
    """
    Function to update the i-th policy network

    Args:
        i : index of the i-th policy network 
        μs : list with all policy networks
        qs_i : the i-th value network
        states_batch : a n_ASV-length list,  with every entity a list with a batch of states
        actions_batch : a tensor with a batch of actions
        α : learning rate for equilibrium learning
        optimizers_μ_i : optimizer for the i-th policy network

    Returns:
        No return.
    """
    mixed_μs = []
    for j in range(len(μs)):
        if j == i:
            mixed_μs.append(μs[j])
        else:
            mixed_μs.append(target_μs[j])

    # require the gradient of actions_batch to compute ∂A^2/∂a
    actions_batch_grad = actions_batch.clone().requires_grad_(True)
    A_i = qs_i.compute_A(states_batch, actions_batch_grad, mixed_μs)
    A_squared_i = torch.mul(A_i, A_i)

    grad_A_squared_a_i = torch.autograd.grad(A_squared_i.sum(), actions_batch_grad)[0]
    
    # clip grad_A_squared_a_i norm
    grad_norm = torch.norm(grad_A_squared_a_i)
    if grad_norm > 1.0:
        grad_A_squared_a_i = grad_A_squared_a_i / grad_norm * 1.0
        print(f"Clipped grad_A_squared_a_i from {grad_norm.item():.3f} to 1.0")

    hat_a = actions_batch.clone()
    mask = torch.ones(len(states_batch), dtype = torch.bool, device = device)
    mask[i] = False
    hat_a[:, mask] = torch.add(hat_a[:, mask], - α * grad_A_squared_a_i[:, mask])

    V, _, _, _, _ = qs_i.forward(states_batch)
    next_V, _, _, _, _ = target_qs[i].forward(next_states_batch)

    hat_A_i = qs_i.compute_A(states_batch, hat_a, mixed_μs)

    y = rewards_batch[:, i] + γ * next_V.squeeze(-1)

    optimizers_μ_i.zero_grad()
    loss_policy = (V.squeeze(-1).detach() + hat_A_i - y.detach()).pow(2).mean()
    loss_policy.backward()

    param_norm = torch.nn.utils.clip_grad_norm_(μs[i].parameters(), 1.0)
    if param_norm > 1.0:
        print(f"Agent {i} grad norm {param_norm:.3f} >1, clipping")
    optimizers_μ_i.step()


def soft_update(target, source, tau=0.005):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )

def train(n_ASV = n_ASV, max_episodes = max_episodes, max_steps = max_steps, buffer_size = buffer_size, batch_size = batch_size, visualize = True):
    """
    Function for training

    Args:
        n_ASV : number of ASVs
        max_episodes : the max episode number
        max_steps : the max step number in each episode
        buffer_size : size of the replay buffer
        batch_size : size of a batch

    Returns:
        No return.
    """

    # Set fixed random seed for reproducibility
    
    set_seed(seed)

    μs = [PolicyNetwork(device = device, hidden_dim = hidden_dim).to(device) for _ in range(n_ASV)]
    qs = [ValueNetwork(device = device, agent_idx = i, hidden_dim = hidden_dim).to(device) for i in range(n_ASV)]


    target_μs = [PolicyNetwork(device=device, hidden_dim=hidden_dim).to(device) 
                for _ in range(n_ASV)]
    target_qs = [ValueNetwork(device=device, agent_idx=i, hidden_dim=hidden_dim).to(device) 
                for i in range(n_ASV)]

    for i in range(n_ASV):
        target_μs[i].load_state_dict(μs[i].state_dict())
        target_qs[i].load_state_dict(qs[i].state_dict())


    optimizers_μs = [torch.optim.Adam(μ.parameters(), lr = learning_rate) for μ in μs]
    optimizers_qs = [torch.optim.Adam(q.parameters(), lr = learning_rate) for q in qs]

    replay_buffer = deque(maxlen = buffer_size)
    env = Env(device, n_ASV = n_ASV, n_evader = n_evader)
    episode_rewards = []
    episode_trajectories = []  # List to store (total_reward, asv_traj, evader_traj) for each episode

    fig, ax = setup_interactive_plot(visualize)
    if visualize:
        asv_scatter = ax.scatter([], [], c = 'black', s = 50, label = 'ASV', marker = 'o')
        evader_scatter = ax.scatter([], [], c = 'red', s = 50, label = 'Evader', marker = 'x')
        ax.legend()
    
    for episode in range(max_episodes):
        
        total_rewards = torch.zeros(n_ASV, device = device)
        current_asv_traj = []  # List to store ASV positions per step
        current_evader_traj = []  # List to store Evader positions per step

        states = env.reset()
        
        for step in range(max_steps):
            
            # get actions
            actions = []
            for i, state in enumerate(states):    
                observed, last_actions = state[0].to(device), state[1].to(device)
                a_i = μs[i]([observed, last_actions])
                noise = torch.randn_like(a_i, device = device) * noise_std  # *max(0, 1-episode/(0.8 * max_episodes)) + torch.randn_like(a_i, device = device) * 0.01 * disturbance
                actions.append(torch.add(a_i, noise))
            actions = torch.cat(actions, dim = 0)
            
            # get states and rewards
            next_states, rewards = env.step(actions.detach())

            # store (s, a, r, s') in the replay buffer
            replay_buffer.append((states, actions, rewards, next_states))
            states = next_states
            total_rewards += rewards

            # Save trajectories
            current_asv_traj.append(env.p_ASV.cpu().numpy())
            current_evader_traj.append(env.p_evader.cpu().numpy())

            if visualize:
                asv_scatter.set_offsets(env.p_ASV.cpu())
                evader_scatter.set_offsets(env.p_evader.cpu())
                ax.set_title(f'Episode {episode + 1}/{max_episodes}, Step {step + 1}/{max_steps}')
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(0.01)  # Brief pause to update the display

            if len(replay_buffer) >= batch_size:
                # random sample
                batch = random.sample(replay_buffer, batch_size)
                
                # get data for traing
                states_batch = []
                for i in range(n_ASV):
                    observed_batch  = [x[0][i][0].squeeze(0).detach() for x in batch]
                    last_actions_batch = [x[0][i][1].squeeze(0).detach() for x in batch]
                    states_batch.append([observed_batch, torch.stack(last_actions_batch)])
                
                actions_batch = torch.stack([x[1].detach() for x in batch])
                
                rewards_batch = torch.stack([x[2].detach() for x in batch])
                
                next_states_batch = []
                for i in range(n_ASV):
                    next_observed_batch = [x[3][i][0].squeeze(0).detach() for x in batch]
                    next_last_actions_batch = [x[3][i][1].squeeze(0).detach() for x in batch]
                    next_states_batch.append([next_observed_batch, torch.stack(next_last_actions_batch)])

                # start training
                for i in range(n_ASV):                    

                    V, _, _, _, _ = qs[i].forward(states_batch)
                    next_V, _, _, _, _ = target_qs[i].forward(next_states_batch)

                    A = qs[i].compute_A(states_batch, actions_batch, μs).detach()

                    # TD target
                    y = rewards_batch[:, i] + γ * next_V.squeeze(-1).detach()
                    
                    optimizers_qs[i].zero_grad()
                    loss_critic = (V.squeeze(-1) + A - y).pow(2).mean()
                    loss_critic.backward()
                    torch.nn.utils.clip_grad_norm_(qs[i].parameters(), 0.5)
                    optimizers_qs[i].step()

                    update_policy(i, μs, qs[i], states_batch, actions_batch, next_states_batch, rewards_batch, α, optimizers_μs[i], target_μs, target_qs)

                tau = 0.01
                for k in range(n_ASV):
                    soft_update(target_μs[k], μs[k], tau)
                    soft_update(target_qs[k], qs[k], tau)

        episode_rewards.append(total_rewards.sum().item())
        episode_trajectories.append((total_rewards.sum().item(), np.array(current_asv_traj), np.array(current_evader_traj)))

        total_reward_sum = total_rewards.sum().item()
        total_reward_mean = total_rewards.mean().item()
        print(f"\nEpisode {episode + 1}/{max_episodes}, Total Reward: {total_reward_sum:.3f}, "
              f"Average Reward: {total_reward_mean:.3f}")

    np.save(f'rewards_MNDDPG_seed{seed}_d{disturbance}_e100.npy', np.array(episode_rewards))

    if visualize:
        plt.ioff()
        plt.show()
    plot_rewards(episode_rewards)

    save_dir = f"models_MNDDPG_seed{seed}_d{disturbance}"
    import os
    os.makedirs(save_dir, exist_ok=True)

    for i in range(n_ASV):
        torch.save(
            μs[i].state_dict(),
            os.path.join(save_dir, f"policy_agent_{i}.pth")
        )

    print(f"Training finished, save model to {save_dir}")

train(visualize = False)

