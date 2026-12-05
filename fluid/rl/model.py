"""Shared Local Neighbor-Signaling Segment Brain (Neural Cellular Control) for Many-Part Fluid Organisms.

Every active hinge segment (24–28 cilia/spine/fin segments per creature!) runs the EXACT SAME tiny local GRU cell:
  Input:  18 local proprioception + fluid drag + role + head-gradient floats
        +  4 wave message floats (2 from upstream neighbor, 2 from downstream neighbor)
  Output:  1 servo muscle command (u in [-1, 1]) + 2 wave message floats passed to neighbors on the next step!

Because all 24–28 segments share one tiny brain (~6,000 params, ~25 KB JSON!), traveling S-waves,
metachronal cilia waves, ribbon-fin ripples, and bell pulses emerge cleanly from scratch in minutes!
"""
import json
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


MSG_DIM = 2


class LocalFluidPolicy(nn.Module):
    def __init__(self, seg_obs_dim=18, head_obs_dim=14, seg_hidden=36, val_hidden=64):
        super().__init__()
        self.seg_obs_dim = seg_obs_dim
        self.head_obs_dim = head_obs_dim
        self.msg_dim = MSG_DIM
        self.seg_hidden = seg_hidden
        self.val_hidden = val_hidden

        # Shared local segment brain (runs identically on EVERY cilium / fin / spine segment!)
        in_dim = seg_obs_dim + 2 * MSG_DIM  # 18 + 4 = 22
        self.s_fc = nn.Linear(in_dim, seg_hidden)
        self.s_gru = nn.GRUCell(seg_hidden, seg_hidden)
        self.s_act = nn.Linear(seg_hidden, 1)
        self.s_msg = nn.Linear(seg_hidden, MSG_DIM)
        self.log_std = nn.Parameter(torch.tensor(-0.55))

        # Centralized permutation-invariant critic (training only — not needed in browser!)
        self.v_seg = nn.Linear(seg_obs_dim, 32)
        self.v_fc = nn.Linear(head_obs_dim + 64, val_hidden)
        self.v_gru = nn.GRUCell(val_hidden, val_hidden)
        self.v_out = nn.Linear(val_hidden, 1)

        nn.init.orthogonal_(self.s_fc.weight, gain=np.sqrt(2.0))
        nn.init.zeros_(self.s_fc.bias)
        nn.init.orthogonal_(self.s_act.weight, gain=0.12)
        nn.init.zeros_(self.s_act.bias)
        nn.init.orthogonal_(self.s_msg.weight, gain=0.5)
        nn.init.zeros_(self.s_msg.bias)
        for fc in (self.v_seg, self.v_fc):
            nn.init.orthogonal_(fc.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        nn.init.orthogonal_(self.v_out.weight, gain=1.0)
        nn.init.zeros_(self.v_out.bias)

    def init_state(self, batch, max_motors, device):
        return (
            torch.zeros(batch, max_motors, self.seg_hidden, device=device),  # h_seg
            torch.zeros(batch, max_motors, self.msg_dim, device=device),     # msg
            torch.zeros(batch, self.val_hidden, device=device),              # h_val
        )

    @staticmethod
    def _gather_neighbors(msg, up_idx, dn_idx):
        """Gather upstream & downstream 2-float wave messages for every segment in one vectorized op."""
        B, M, D = msg.shape
        up_valid = (up_idx >= 0).view(1, M, 1).to(msg.dtype)
        dn_valid = (dn_idx >= 0).view(1, M, 1).to(msg.dtype)
        up_safe = torch.clamp(up_idx, min=0)
        dn_safe = torch.clamp(dn_idx, min=0)
        m_up = msg[:, up_safe, :] * up_valid
        m_dn = msg[:, dn_safe, :] * dn_valid
        return m_up, m_dn

    def _step_core(self, seg_obs, head_obs, state, mask, up_idx, dn_idx):
        h_seg, msg, h_val = state
        B, M, _ = seg_obs.shape
        m_up, m_dn = self._gather_neighbors(msg, up_idx, dn_idx)
        x_in = torch.cat([seg_obs, m_up, m_dn], dim=-1)  # (B, M, 22)
        x_f = torch.tanh(self.s_fc(x_in))
        h_next = self.s_gru(x_f.reshape(B * M, -1), h_seg.reshape(B * M, -1)).view(B, M, -1)
        m_f = mask.view(1, M, 1)
        h_next = h_next * m_f
        mean = self.s_act(h_next).squeeze(-1)            # (B, M)
        msg_next = torch.tanh(self.s_msg(h_next)) * m_f  # (B, M, 2)

        # Centralized critic pools over active segments (mean + max) + head state
        vs = torch.tanh(self.v_seg(seg_obs)) * m_f
        cnt = mask.sum().clamp(min=1.0)
        v_mean = vs.sum(dim=1) / cnt
        v_max = (vs - (1.0 - m_f) * 1e4).max(dim=1).values
        v_in = torch.tanh(self.v_fc(torch.cat([head_obs, v_mean, v_max], dim=-1)))
        hv_next = self.v_gru(v_in, h_val)
        val = self.v_out(hv_next).squeeze(-1)
        return mean, val, (h_next, msg_next, hv_next)

    def step_single(self, seg_obs, head_obs, state, mask, up_idx, dn_idx, deterministic=False, max_log_std=-0.35):
        mean, val, next_state = self._step_core(seg_obs, head_obs, state, mask, up_idx, dn_idx)
        std = torch.clamp(self.log_std, -1.7, max_log_std).exp()
        dist = Normal(mean, std)
        raw = mean if deterministic else dist.rsample()
        act = torch.tanh(raw) * mask.view(1, -1)
        lp_elem = (dist.log_prob(raw) - torch.log(1.0 - torch.tanh(raw).pow(2) + 1e-6)) * mask.view(1, -1)
        lp = lp_elem.sum(dim=-1)
        return act, raw, lp, val, next_state

    def eval_seq(self, seg_seq, head_seq, raw_seq, done_seq, h0_seg, m0_msg, h0_val, mask, up_idx, dn_idx, max_log_std=-0.35):
        T, B, M, _ = seg_seq.shape
        state = (h0_seg, m0_msg, h0_val)
        means, vals = [], []
        for t in range(T):
            mean_t, val_t, state = self._step_core(seg_seq[t], head_seq[t], state, mask, up_idx, dn_idx)
            means.append(mean_t)
            vals.append(val_t)
            keep = (1.0 - done_seq[t])
            state = (
                state[0] * keep.view(B, 1, 1),
                state[1] * keep.view(B, 1, 1),
                state[2] * keep.view(B, 1),
            )
        mean_all = torch.stack(means, dim=0)  # (T, B, M)
        val_all = torch.stack(vals, dim=0)    # (T, B)
        std = torch.clamp(self.log_std, -1.7, max_log_std).exp()
        dist = Normal(mean_all, std)
        act_t = torch.tanh(raw_seq)
        m_mask = mask.view(1, 1, M)
        lp = ((dist.log_prob(raw_seq) - torch.log(1.0 - act_t.pow(2) + 1e-6)) * m_mask).sum(dim=-1)
        ent = (dist.entropy() * m_mask).sum(dim=-1)
        return lp, ent, val_all

    def export_json(self, path, meta=None):
        def arr(t):
            return np.round(t.detach().cpu().numpy().astype(np.float64), 4).tolist()
        payload = {
            "seg_obs_dim": self.seg_obs_dim,
            "msg_dim": self.msg_dim,
            "seg_hidden": self.seg_hidden,
            "meta": meta or {},
            "w_fc": arr(self.s_fc.weight),
            "b_fc": arr(self.s_fc.bias),
            "w_ih": arr(self.s_gru.weight_ih),
            "b_ih": arr(self.s_gru.bias_ih),
            "w_hh": arr(self.s_gru.weight_hh),
            "b_hh": arr(self.s_gru.bias_hh),
            "w_act": arr(self.s_act.weight),
            "b_act": arr(self.s_act.bias),
            "w_msg": arr(self.s_msg.weight),
            "b_msg": arr(self.s_msg.bias),
        }
        with open(path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
