import torch
import time

def H(x, y, z):
    '''H(·) with flat maximum'''
    return  - (torch.norm(x - y, dim = -1) ** 4) / (torch.norm(x - y, dim = -1) ** 6 + 1) ** 0.5 \
            + (torch.norm(z, dim = -1) ** 4) / (torch.norm(z, dim = -1) ** 6 + 1) ** 0.5

# def H(x, y, z):
#     return  - (torch.norm(x - y, dim = -1)) + (torch.norm(z, dim = -1))

class Env:
    '''RL env class'''
    def __init__(self, device, n_ASV = 4, n_evader = 2, radii = None):
        '''Initialize class'''
        self.device = device
        self.n_ASV = n_ASV
        self.n_evader = n_evader
        self.radii = torch.arange(9, 9 + n_ASV, device = device) if radii is None else torch.tensor(radii, device = device)
        self.p_ASV = torch.zeros(n_ASV, 2, device = device) # ASV position [n_ASV, 2]
        self.p_evader = torch.zeros(n_evader, 2, device = device) # evader position [n_evader, 2]
        self.last_actions = torch.zeros(n_ASV, 2, device = device) # ASV last action [n_ASV, 2]
        self.reset()
    
    def reset(self):
        '''Reset the env'''
        half_n = self.n_ASV // 2
        p_ASV_left = torch.tensor([[-1.0, float(i)] for i in range(half_n)], device = self.device)
        p_ASV_bottom = torch.tensor([[float(i), -1.0] for i in range(half_n)], device = self.device)
        self.p_ASV = torch.cat([p_ASV_left, p_ASV_bottom], dim = 0)
        
        half_m = self.n_evader // 2
        p_evader_up = torch.tensor([[0.0, 1.0 + float(i)] for i in range(half_m)], device = self.device)
        p_evader_right = torch.tensor([[1.0 + float(i), 0.0] for i in range(half_m)], device = self.device)
        self.p_evader = torch.cat([p_evader_up, p_evader_right], dim = 0)
        if self.n_evader % 2 == 1:
            extra = torch.tensor([[1.0, 1.0]], device = self.device)
            self.p_evader = torch.cat([self.p_evader, extra], dim = 0)
        
        self.last_actions = torch.zeros(self.n_ASV, 2, device = self.device)
        
        return self._compute_states()

    def _compute_relative_positions(self):
        '''Compute relative positions'''
        rp_ASV = self.p_ASV.unsqueeze(0) - self.p_ASV.unsqueeze(1)  # relative positons among ASVs [n_ASV, n_ASV, 2]
        mask_ASV = (torch.norm(rp_ASV, dim = 2) < self.radii.unsqueeze(1)) & (~torch.eye(self.n_ASV, dtype = torch.bool, device = self.device)) # mask for ASV [n_ASV, n_ASV]
        rp_evader = self.p_evader.unsqueeze(0) - self.p_ASV.unsqueeze(1)  # relative positions between ASVs and evaders [n_ASV, n_evader, 2]
        mask_evader = torch.norm(rp_evader, dim = 2) < self.radii.unsqueeze(1)  # mask for ASVs and evaders [n_ASV, n_evader]
        return rp_ASV, mask_ASV, rp_evader, mask_evader

    def _compute_states(self):
        '''Compute s'''
        rp_ASV, mask_ASV, rp_evader, mask_evader = self._compute_relative_positions()
        s = []
        for i in range(self.n_ASV):
            z_ASV = torch.cat([rp_ASV[i][mask_ASV[i]], torch.zeros((rp_ASV[i][mask_ASV[i]].shape[0], 1), device=self.device)], dim = 1) # z_{i,s} where Y_{i,s} = 0
            z_evader = torch.cat([rp_evader[i][mask_evader[i]], torch.ones((rp_evader[i][mask_evader[i]].shape[0], 1), device=self.device)], dim = 1) # z_{i,s} where Y_{i,s} = 1
            z = torch.cat([z_ASV, z_evader], dim = 0) if z_ASV.shape[0] > 0 or z_evader.shape[0] > 0 else torch.zeros((1, 3), device = self.device) # if |z|=0, add a zero vector
            o = [z.unsqueeze(0), self.last_actions[i].unsqueeze(0)]
            s.append(o)
        return s

    def _compute_evader_actions(self):
        '''Compute evader actions based on artificial potential method'''
        actions = torch.zeros_like(self.p_evader)
        if self.n_evader <= 1:
            return actions
        
        for i in range(self.n_evader):
            other_evaders = torch.cat([self.p_evader[ : i], self.p_evader[i + 1 : ]], dim = 0)
            centroid = torch.mean(other_evaders, dim = 0)
            attract_dir = centroid - self.p_evader[i]
            attract_norm = torch.norm(attract_dir)
            if attract_norm > 1e-6:
                actions[i] += attract_dir / attract_norm * 0.1
        
        rp_evader_to_ASV = self.p_evader.unsqueeze(1) - self.p_ASV.unsqueeze(0)  # [n_evader, n_ASV, 2]
        dists = torch.norm(rp_evader_to_ASV, dim = 2)  # [n_evader, n_ASV]
        for i in range(self.n_evader):
            reps = []
            for j in range(self.p_ASV.shape[0]):
                rep_dir = self.p_evader[i] - self.p_ASV[j]
                rep_dist = dists[i][j]
                if rep_dist > 1e-6:
                    rep_force = (rep_dir / rep_dist) / (rep_dist ** 2)
                    reps.append(rep_force)

            actions[i] += (sum(reps) / (torch.norm(sum(reps)) + 1e-6) ) * 0.3
        
        norms = torch.norm(actions, dim = 1, keepdim = True)
        actions = actions / (norms + 1e-6) * 0.1
        return actions

    def step(self, actions):
        '''Take a step'''
        internal_actions = torch.zeros_like(actions, device = self.device)
        rp_ASV, mask_ASV, rp_evader, mask_evader = self._compute_relative_positions()
        for i in range(self.n_ASV):
            P = torch.cat([rp_ASV[i][mask_ASV[i]], rp_evader[i][mask_evader[i]]], dim = 0) if rp_ASV[i][mask_ASV[i]].shape[0] > 0 or rp_evader[i][mask_evader[i]].shape[0] > 0 else torch.zeros((1, 2), device = self.device)
            if P.shape[0] == 1 and torch.all(P == 0):
                continue
            rp_centroid = torch.mean(P, dim = 0)
            if torch.norm(rp_centroid) > 1e-6:
                internal_actions[i] = (rp_centroid / torch.norm(rp_centroid)) * 0.2

        combined_actions = 0.9 * actions + 0.1 * internal_actions
        self.p_ASV.add_(combined_actions)
        
        evader_actions = self._compute_evader_actions()
        self.p_evader.add_(evader_actions)
        
        rewards = self._compute_rewards(combined_actions, rp_ASV, rp_evader)
        
        next_states = self._compute_states()
        self.last_actions = combined_actions

        return next_states, rewards

    def _compute_rewards(self, actions, rp_ASV, rp_evader):
        '''Compute r'''

        r1 = H(actions, torch.zeros(2, device = self.device), self.last_actions)

        def _compute_reward(desired_rp, actions):
            rewards = torch.zeros(self.n_ASV, device = self.device)
            for i in range(self.n_ASV):
                mask = torch.norm(desired_rp[i], dim = 1) > 1e-6 # exclude itself
                y = desired_rp[i][mask] # [n_other_entities, 2]
                x = actions[i]  # [2]
                rewards[i] = torch.mean(H(x, y, y))
            return rewards

        d_ASV = torch.norm(rp_ASV, dim = 2)
        valid = d_ASV > 1e-6
        E = rp_ASV * (1 - 0.2 * self.radii.unsqueeze(1) / d_ASV).unsqueeze(2)
        
        E[~valid.unsqueeze(2).repeat(1, 1, 2)] = 0.0

        r2 = _compute_reward(E, actions)

        r3 = _compute_reward(rp_evader, actions)

        return 0.1 * r1 + 0.1 * r2 + 0.8 * r3