"""Continuous-control Actor-Critic MLP for BattleBench Contraptions.
Exact 1:1 layer architecture with contraptions/src/rlnet.js so exported JSON weights run natively in the browser!
"""
import json
import math
import torch
import torch.nn as nn
from torch.distributions import Normal


class ContraptionPolicy(nn.Module):
    def __init__(self, obs_dim=148, act_dim=16, hidden=192):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        # Actor trunk (matches rlnet.js exactly: fc1 -> ln1 -> tanh -> fc2 -> ln2 -> tanh -> out -> tanh)
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.35))
        # Separate critic trunk (clean value estimation across solo + 7 combat arenas)
        self.v_net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Orthogonal init for stable PPO continuous control
        for m in [self.fc1, self.fc2, self.v_net[0], self.v_net[3]]:
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.out.weight, gain=0.05)
        nn.init.zeros_(self.out.bias)
        nn.init.orthogonal_(self.v_net[6].weight, gain=1.0)
        nn.init.zeros_(self.v_net[6].bias)

    def forward_mean(self, obs):
        h = torch.tanh(self.ln1(self.fc1(obs)))
        h = torch.tanh(self.ln2(self.fc2(h)))
        return torch.tanh(self.out(h))

    def get_value(self, obs):
        return self.v_net(obs).squeeze(-1)

    def get_action_and_value(self, obs, action=None, deterministic=False):
        mean = self.forward_mean(obs)
        std = torch.exp(self.log_std.clamp(-2.0, 0.4)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        action_clamped = action.clamp(-1.0, 1.0)
        # Mask out unused motor & clamp slots (exact 1.0/0.0 flags inside obs!) so gradients have zero phantom noise
        motor_mask = obs[..., 36:132:8]
        clamp_mask = obs[..., 132:148:4]
        mask = torch.cat([motor_mask, clamp_mask], dim=-1).clamp(0.0, 1.0)
        log_prob = (dist.log_prob(action) * mask).sum(-1)
        entropy = (dist.entropy() * mask).sum(-1)
        value = self.get_value(obs)
        return action_clamped, action, log_prob, entropy, value

    def export_json(self, path, meta=None):
        """Export lightweight JSON weights readable directly by contraptions/src/rlnet.js."""
        def flat(t):
            return [round(float(x), 5) for x in t.detach().cpu().reshape(-1).tolist()]
        payload = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "meta": meta or {},
            "fc1_w": flat(self.fc1.weight), "fc1_b": flat(self.fc1.bias),
            "ln1_w": flat(self.ln1.weight), "ln1_b": flat(self.ln1.bias),
            "fc2_w": flat(self.fc2.weight), "fc2_b": flat(self.fc2.bias),
            "ln2_w": flat(self.ln2.weight), "ln2_b": flat(self.ln2.bias),
            "out_w": flat(self.out.weight), "out_b": flat(self.out.bias),
        }
        with open(path, "w") as f:
            json.dump(payload, f)
        return payload
