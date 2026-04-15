import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
import numpy as np
import time

o_dim = 3 
a_dim = 2

class Embedding(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64):
        super().__init__()
        self.MLP = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.MLP(x)

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, x, mask=None):
        q = self.query(x)  # [batch, seq_len, hidden_dim]
        k = self.key(x)
        v = self.value(x)
        attn_scores = q @ k.transpose(-2, -1) / np.sqrt(x.size(-1))  # [batch, seq_len, seq_len]
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        
        attn_weights = torch.softmax(attn_scores, dim=-1)
        output = attn_weights @ v
        output = output.mean(dim=1)
        return self.layer_norm(output + x.mean(dim=1))


class PolicyNetwork(nn.Module):
    def __init__(self, device, hidden_dim=64, a_dim=a_dim):
        super(PolicyNetwork, self).__init__()
        self.device = device
        self.embedding = Embedding(hidden_dim=hidden_dim)
        self.attention = SelfAttention(hidden_dim=hidden_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, a_dim),
            nn.Tanh()
        )
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, state):
        observations, last_actions = state
        
        padded_obs = rnn_utils.pad_sequence(observations, batch_first=True, padding_value=0)  # [batch, max_len, 3]

        seq_lengths = torch.tensor([o.size(0) for o in observations], device=self.device)
        max_len = padded_obs.size(1)
        mask = torch.arange(max_len, device=self.device).expand(len(observations), max_len) < seq_lengths.unsqueeze(1)  # [batch, max_len]
        
        embedded = self.embedding(padded_obs)  # [batch, max_len, hidden_dim]
        
        attention_output = self.attention(embedded, mask)  # [batch, hidden_dim]
        
        p = torch.cat([attention_output, last_actions], dim=-1)  # [batch, hidden_dim + 2]
        
        return 0.1 * self.fc(p)

class ValueNetwork(nn.Module):
    def __init__(self, device, agent_idx, hidden_dim = 64, a_dim = 2):
        super(ValueNetwork, self).__init__()
        self.device = device
        self.idx = agent_idx
        self.embedding = Embedding(hidden_dim = hidden_dim)
        self.attention = SelfAttention(hidden_dim = hidden_dim)
        self.global_attention = SelfAttention(hidden_dim = hidden_dim + 2)
        self.fc_norm = nn.LayerNorm(hidden_dim + 2)
        self.value_head = nn.Linear(hidden_dim + 2, 1)
        self.P11_head = nn.Linear(hidden_dim + 2, a_dim * (a_dim + 1) // 2)
        self.P12_head = nn.Linear(hidden_dim + 2, a_dim * a_dim)
        self.P22_head = nn.Linear(hidden_dim + 2, a_dim * a_dim)
        self.Ψ_head = nn.Linear(hidden_dim + 2, a_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, states):

        n_ASV = len(states)
        batch_size = len(states[0][0])

        all_obs = [obs for state in states for obs in state[0]]
        last_actions = [state[1] for state in states]

        padded_obs = rnn_utils.pad_sequence(all_obs, batch_first=True, padding_value=0)  # [batch * n_ASV, max_len, 3]
        seq_lengths = torch.tensor([obs.size(0) for obs in all_obs], device=self.device)  # [batch * n_ASV]
        max_len = padded_obs.size(1)

        mask = torch.arange(max_len, device=self.device).expand(len(all_obs), max_len) < seq_lengths.unsqueeze(1)  # [batch * n_ASV, max_len]
        
        embedded = self.embedding(padded_obs)  # [batch * n_ASV, max_len, hidden_dim]
        
        attention_output = self.attention(embedded, mask)  # [batch * n_ASV, hidden_dim]
        
        attention_output = attention_output.view(batch_size, n_ASV, -1)  # [batch, n_ASV, hidden_dim]
        
        last_actions = torch.stack(last_actions, dim=1)  # [batch, n_ASV, 2]

        p_tensor = torch.cat([attention_output, last_actions], dim=-1)  # [batch, n_ASV, hidden_dim + 2]
        p_tensor = self.fc_norm(p_tensor)

        g = self.global_attention(p_tensor)  # [batch, hidden_dim + 2]
        
        V = self.value_head(g)  # [batch, 1]
    
        L_params = torch.tanh(self.P11_head(g)) * 0.1
        batch_size = L_params.size(0)
        L = torch.zeros(batch_size, a_dim, a_dim, device=self.device)
        tril_indices = torch.tril_indices(row=a_dim, col=a_dim, offset=0, device=self.device)
        L[:, tril_indices[0], tril_indices[1]] = L_params
        diag_indices = torch.arange(a_dim, device=self.device)
        L[:, diag_indices, diag_indices] = torch.nn.functional.softplus(L[:, diag_indices, diag_indices])

        P11 = L @ L.transpose(-1, -2)  # [batch, a_dim, a_dim]
        
        P12 = torch.tanh(self.P12_head(g).view(-1, a_dim, a_dim)) * 0.1
        P22 = torch.tanh(self.P22_head(g).view(-1, a_dim, a_dim)) * 0.1

        Ψ = torch.tanh(self.Ψ_head(g)) * 0.1  # [batch, a_dim]
        
        return V, P11, P12, P22, Ψ
    
    def compute_A(self, states, actions, μs):
        
        μs_output = torch.stack([μs[i](state) for i, state in enumerate(states)], dim=1)  # [batch, n_ASV, a_dim]

        _, P11, P12, P22, Ψ = self.forward(states)

        A = torch.zeros(actions.size(0), device = self.device)  # [batch]

        a_diff_i = actions[:, self.idx] - μs_output[:, self.idx]  # [batch, a_dim]
        
        # P11
        A -= torch.einsum('bi,bij,bj->b', a_diff_i, P11, a_diff_i)  # [batch]
        
        mask = torch.ones(len(states), device = self.device, dtype=torch.bool)
        mask[self.idx] = False
        other_indices = torch.arange(len(states), device = self.device)[mask]  # [num_other_ASVs]

        a_diff_j = actions[:, other_indices] - μs_output[:, other_indices]  # [batch, num_other_ASVs, a_dim]
        
        # P12
        P12_a_diff_j = torch.einsum('bij,bjk->bik', P12, a_diff_j.transpose(-2, -1))  # [batch, a_dim, num_other_ASVs]
        P12_term = torch.einsum('bi,bik->bk', a_diff_i, P12_a_diff_j)  # [batch, num_other_ASVs]
        A += P12_term.sum(dim=-1)  # [batch]
        
        # P22
        P22_a_diff_j = torch.bmm(P22, a_diff_j.transpose(-2, -1))  # [batch, a_dim, num_other_ASVs]
        P22_term = torch.einsum('bij,bji->bj', a_diff_j, P22_a_diff_j)  # [batch, num_other_ASVs]
        A += P22_term.sum(dim=-1)  # [batch]
        
        # Ψ
        Ψ_term = torch.einsum('bjk,bk->bj', a_diff_j, Ψ)
        A += Ψ_term.sum(dim=-1)  # [batch]
        
        return A  # [batch]
    