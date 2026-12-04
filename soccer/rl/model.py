"""Recurrent GRU Actor-Critic policy for continuous articulated soccer bots (zero-dependency JS export)."""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class SoccerPolicy(nn.Module):
    def __init__(self, obs_dim=134, act_dim=12, hidden=96):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden

        # Separate actor & critic GRU trunks for rock-solid PPO stability
        self.a_fc = nn.Linear(obs_dim, hidden)
        self.a_gru = nn.GRU(hidden, hidden, batch_first=False)
        self.a_out = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.75))

        self.v_fc = nn.Linear(obs_dim, hidden)
        self.v_gru = nn.GRU(hidden, hidden, batch_first=False)
        self.v_out = nn.Linear(hidden, 1)

        for fc in (self.a_fc, self.v_fc):
            nn.init.orthogonal_(fc.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        nn.init.orthogonal_(self.a_out.weight, gain=0.05)
        nn.init.zeros_(self.a_out.bias)
        nn.init.orthogonal_(self.v_out.weight, gain=1.0)
        nn.init.zeros_(self.v_out.bias)

    def init_hidden(self, batch, device):
        return (
            torch.zeros(1, batch, self.hidden, device=device),
            torch.zeros(1, batch, self.hidden, device=device),
        )

    def _dist(self, mean, max_log_std=-0.50):
        ls = torch.clamp(self.log_std, -1.8, max_log_std)
        return Normal(mean, ls.exp())

    def step_single(self, obs, h, deterministic=False, max_log_std=-0.50):
        ha, hv = h
        xa = torch.tanh(self.a_fc(obs)).unsqueeze(0)
        ya, ha2 = self.a_gru(xa, ha)
        mean = self.a_out(ya.squeeze(0))

        xv = torch.tanh(self.v_fc(obs)).unsqueeze(0)
        yv, hv2 = self.v_gru(xv, hv)
        val = self.v_out(yv.squeeze(0)).squeeze(-1)

        dist = self._dist(mean, max_log_std=max_log_std)
        raw = mean if deterministic else dist.rsample()
        act = torch.tanh(raw)
        # Squashed-Gaussian log-prob
        lp = (dist.log_prob(raw) - torch.log(1.0 - act.pow(2) + 1e-6)).sum(-1)
        return act, raw, lp, val, (ha2, hv2)

    def eval_seq(self, obs_seq, raw_seq, done_seq, h0_a, h0_v, max_log_std=-0.50):
        T, B, _ = obs_seq.shape
        xa = torch.tanh(self.a_fc(obs_seq))
        xv = torch.tanh(self.v_fc(obs_seq))
        ha = h0_a.unsqueeze(0)
        hv = h0_v.unsqueeze(0)
        ya_list = []
        yv_list = []
        for t in range(T):
            ya_t, ha = self.a_gru(xa[t:t+1], ha)
            yv_t, hv = self.v_gru(xv[t:t+1], hv)
            ya_list.append(ya_t)
            yv_list.append(yv_t)
            mask = (1.0 - done_seq[t]).view(1, B, 1)
            ha = ha * mask
            hv = hv * mask
        ya = torch.cat(ya_list, dim=0)
        yv = torch.cat(yv_list, dim=0)
        mean = self.a_out(ya)
        val = self.v_out(yv).squeeze(-1)
        dist = self._dist(mean, max_log_std=max_log_std)
        act = torch.tanh(raw_seq)
        lp = (dist.log_prob(raw_seq) - torch.log(1.0 - act.pow(2) + 1e-6)).sum(-1)
        ent = dist.entropy().sum(-1)
        return lp, ent, val

    def export_json(self, path, meta=None):
        def arr(t):
            return np.round(t.detach().cpu().numpy().astype(np.float64), 4).tolist()
        payload = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "meta": meta or {},
            "w_fc": arr(self.a_fc.weight),
            "b_fc": arr(self.a_fc.bias),
            "w_ih": arr(self.a_gru.weight_ih_l0),
            "b_ih": arr(self.a_gru.bias_ih_l0),
            "w_hh": arr(self.a_gru.weight_hh_l0),
            "b_hh": arr(self.a_gru.bias_hh_l0),
            "w_out": arr(self.a_out.weight),
            "b_out": arr(self.a_out.bias),
        }
        with open(path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
