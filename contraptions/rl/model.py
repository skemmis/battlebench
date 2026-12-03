"""Stateful Multi-Discrete Residual-GRU Actor-Critic for BattleBench Contraptions (v3).

Exact 1:1 architecture with contraptions/src/rlnet.js:
  obs (200) -> fc1 -> ln1 -> tanh -> (+ Residual GRU(H)) -> fc2 -> ln2 -> tanh -> out (68 logits)
Action parameterization (Tang & Agrawal 2020 — Multi-Discrete Categorical for bang-bang physics!):
  - 12 motor slots x 5 bins: [-1.0, -0.5, 0.0, +0.5, +1.0] (60 logits)
  - 4 clamp slots x 2 bins:  [-1.0 (OFF), +1.0 (ON)]       ( 8 logits)
  Total: 68 logits -> instant 100% full-power actuation, zero tanh saturation, zero det/stoch power gap!
Also supports loading legacy continuous (16-out) JSON actors seamlessly for mixed league evaluation.
"""
import base64
import json
import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

MOTOR_BINS = (-1.0, 0.0, 1.0)
CLAMP_BINS = (-1.0, 1.0)
N_MOTORS = 12
N_CLAMPS = 4
N_MBINS = len(MOTOR_BINS)
N_CBINS = len(CLAMP_BINS)
DISCRETE_OUT = N_MOTORS * N_MBINS + N_CLAMPS * N_CBINS  # 44


class ContraptionPolicy(nn.Module):
    def __init__(self, obs_dim=200, act_dim=16, hidden=64, discrete=True, mbins=MOTOR_BINS):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.discrete = discrete
        self.gru_res = True
        self.n_mbins = len(mbins)
        out_dim = (N_MOTORS * self.n_mbins + N_CLAMPS * N_CBINS) if discrete else act_dim

        # Actor trunk (1:1 match with rlnet.js!)
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=False)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)
        if not discrete:
            self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

        # Separate Recurrent Critic trunk
        self.v_fc1 = nn.Linear(obs_dim, hidden)
        self.v_ln1 = nn.LayerNorm(hidden)
        self.v_gru = nn.GRU(hidden, hidden, batch_first=False)
        self.v_fc2 = nn.Linear(hidden, hidden)
        self.v_ln2 = nn.LayerNorm(hidden)
        self.v_out = nn.Linear(hidden, 1)

        self.register_buffer("mbins", torch.tensor(mbins, dtype=torch.float32))
        self.register_buffer("cbins", torch.tensor(CLAMP_BINS, dtype=torch.float32))

        for m in [self.fc1, self.fc2, self.v_fc1, self.v_fc2]:
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.zeros_(m.bias)
        for g in [self.gru, self.v_gru]:
            for name, p in g.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p, gain=1.0)
                elif "bias" in name:
                    nn.init.zeros_(p)
        nn.init.orthogonal_(self.out.weight, gain=0.05)
        nn.init.zeros_(self.out.bias)
        nn.init.orthogonal_(self.v_out.weight, gain=1.0)
        nn.init.zeros_(self.v_out.bias)

    def init_hidden(self, batch_size, device):
        return (
            torch.zeros(1, batch_size, self.hidden, device=device),
            torch.zeros(1, batch_size, self.hidden, device=device),
        )

    @staticmethod
    def active_mask(obs):
        motor_mask = obs[..., 36:132:8]
        clamp_mask = obs[..., 132:148:4]
        return torch.cat([motor_mask, clamp_mask], dim=-1).clamp(0.0, 1.0)

    def _decode_discrete(self, logits, deterministic=False, given_idx=None):
        nb = self.n_mbins
        m_logits = logits[..., :N_MOTORS * nb].reshape(*logits.shape[:-1], N_MOTORS, nb)
        c_logits = logits[..., N_MOTORS * nb:].reshape(*logits.shape[:-1], N_CLAMPS, N_CBINS)
        m_dist = Categorical(logits=m_logits)
        c_dist = Categorical(logits=c_logits)
        if given_idx is not None:
            m_idx = given_idx[..., :N_MOTORS]
            c_idx = given_idx[..., N_MOTORS:]
        elif deterministic:
            m_idx = m_logits.argmax(dim=-1)
            c_idx = c_logits.argmax(dim=-1)
        else:
            m_idx = m_dist.sample()
            c_idx = c_dist.sample()
        m_act = self.mbins[m_idx]
        c_act = self.cbins[c_idx]
        act = torch.cat([m_act, c_act], dim=-1)
        idx = torch.cat([m_idx, c_idx], dim=-1)
        logp_s = torch.cat([m_dist.log_prob(m_idx), c_dist.log_prob(c_idx)], dim=-1)
        ent_s = torch.cat([m_dist.entropy(), c_dist.entropy()], dim=-1)
        return act, idx, logp_s, ent_s

    def step_single(self, obs, h_state, deterministic=False, max_log_std=-0.5):
        ha, hv = h_state
        x0 = torch.tanh(self.ln1(self.fc1(obs)))
        ga, next_ha = self.gru(x0.unsqueeze(0), ha)
        act_feat = ga.squeeze(0) + x0 if self.gru_res else ga.squeeze(0)
        logits = self.out(torch.tanh(self.ln2(self.fc2(act_feat))))

        vx0 = torch.tanh(self.v_ln1(self.v_fc1(obs)))
        gv, next_hv = self.v_gru(vx0.unsqueeze(0), hv)
        val_feat = gv.squeeze(0) + vx0 if self.gru_res else gv.squeeze(0)
        val = self.v_out(torch.tanh(self.v_ln2(self.v_fc2(val_feat)))).squeeze(-1)

        mask = self.active_mask(obs)
        if self.discrete:
            act, idx, logp_s, _ = self._decode_discrete(logits, deterministic=deterministic)
            logp = (logp_s * mask).sum(-1)
            return act, idx, logp, val, (next_ha, next_hv)

        std = torch.exp(self.log_std.clamp(-2.5, max_log_std)).expand_as(logits)
        dist = Normal(logits, std)
        z = logits if deterministic else dist.sample()
        act = torch.tanh(z)
        logp_z = dist.log_prob(z) - torch.log((1.0 - act * act).clamp(min=1e-6))
        logp = (logp_z * mask).sum(-1)
        return act, z, logp, val, (next_ha, next_hv)

    def eval_sequences(self, obs_seq, raw_seq, done_seq, h0, max_log_std=-0.5):
        T, B, _ = obs_seq.shape
        ha, hv = h0
        x_in = torch.tanh(self.ln1(self.fc1(obs_seq)))
        vx_in = torch.tanh(self.v_ln1(self.v_fc1(obs_seq)))

        any_done = (done_seq[:-1].sum(dim=1) > 0).nonzero(as_tuple=False).flatten().tolist()
        if not any_done:
            ga, _ = self.gru(x_in, ha)
            gv, _ = self.v_gru(vx_in, hv)
        else:
            ga_list, gv_list = [], []
            prev = 0
            for d_idx in any_done:
                end = d_idx + 1
                ga_seg, ha = self.gru(x_in[prev:end], ha)
                gv_seg, hv = self.v_gru(vx_in[prev:end], hv)
                ga_list.append(ga_seg)
                gv_list.append(gv_seg)
                keep = (1.0 - done_seq[d_idx]).view(1, B, 1)
                ha = ha * keep
                hv = hv * keep
                prev = end
            if prev < T:
                ga_seg, _ = self.gru(x_in[prev:T], ha)
                gv_seg, _ = self.v_gru(vx_in[prev:T], hv)
                ga_list.append(ga_seg)
                gv_list.append(gv_seg)
            ga = torch.cat(ga_list, dim=0)
            gv = torch.cat(gv_list, dim=0)

        if self.gru_res:
            ga = ga + x_in
            gv = gv + vx_in
        logits = self.out(torch.tanh(self.ln2(self.fc2(ga))))
        val = self.v_out(torch.tanh(self.v_ln2(self.v_fc2(gv)))).squeeze(-1)
        mask = self.active_mask(obs_seq)

        if self.discrete:
            _, _, logp_s, ent_s = self._decode_discrete(logits, given_idx=raw_seq.long())
            logp = (logp_s * mask).sum(-1)
            # Mean entropy per active slot so multi-DOF creatures aren't over-regularized!
            ent = (ent_s * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
            mu_reg = torch.tensor(0.0, device=obs_seq.device)
            return logp, ent, val, mu_reg

        std = torch.exp(self.log_std.clamp(-2.5, max_log_std)).expand_as(logits)
        dist = Normal(logits, std)
        act = torch.tanh(raw_seq)
        logp_z = dist.log_prob(raw_seq) - torch.log((1.0 - act * act).clamp(min=1e-6))
        logp = (logp_z * mask).sum(-1)
        ent = (dist.entropy() * mask).sum(-1)
        mu_reg = ((logits * logits) * mask).sum() / mask.sum().clamp(min=1.0)
        return logp, ent, val, mu_reg

    def export_json(self, path, meta=None):
        """Export lossless browser-ready Residual-GRU actor weights (Float32 base64 -> ~240 KB @ H=64)."""
        def pack(t):
            arr = t.detach().cpu().float().reshape(-1).numpy().astype("<f4")
            return {"f32": base64.b64encode(arr.tobytes()).decode("ascii")}

        payload = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "gru_res": bool(self.gru_res),
            "discrete": bool(self.discrete),
            "mbins": self.mbins.detach().cpu().tolist(),
            "meta": meta or {},
            "fc1_w": pack(self.fc1.weight), "fc1_b": pack(self.fc1.bias),
            "ln1_w": pack(self.ln1.weight), "ln1_b": pack(self.ln1.bias),
            "gru_w_ih": pack(self.gru.weight_ih_l0), "gru_b_ih": pack(self.gru.bias_ih_l0),
            "gru_w_hh": pack(self.gru.weight_hh_l0), "gru_b_hh": pack(self.gru.bias_hh_l0),
            "fc2_w": pack(self.fc2.weight), "fc2_b": pack(self.fc2.bias),
            "ln2_w": pack(self.ln2.weight), "ln2_b": pack(self.ln2.bias),
            "out_w": pack(self.out.weight), "out_b": pack(self.out.bias),
        }
        with open(path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        return payload

    def load_actor_json(self, path):
        w = json.load(open(path))
        self.gru_res = bool(w.get("gru_res", False))
        self.discrete = bool(w.get("discrete", False))
        mb = w.get("mbins", [-1.0, -0.5, 0.0, 0.5, 1.0])
        self.n_mbins = len(mb)
        self.mbins = torch.tensor(mb, dtype=torch.float32, device=self.fc1.weight.device)

        def unpack(v, shape):
            if isinstance(v, dict):
                if "f32" in v:
                    arr = np.frombuffer(base64.b64decode(v["f32"]), dtype="<f4").copy()
                    return torch.from_numpy(arr).reshape(shape)
                q = np.frombuffer(base64.b64decode(v["q"]), dtype="<i2").astype(np.float32) * float(v["s"])
                return torch.from_numpy(q).reshape(shape)
            return torch.tensor(v, dtype=torch.float32).reshape(shape)

        out_dim = (N_MOTORS * self.n_mbins + N_CLAMPS * N_CBINS) if self.discrete else self.act_dim
        if self.out.out_features != out_dim:
            self.out = nn.Linear(self.hidden, out_dim).to(self.fc1.weight.device)

        with torch.no_grad():
            self.fc1.weight.copy_(unpack(w["fc1_w"], self.fc1.weight.shape))
            self.fc1.bias.copy_(unpack(w["fc1_b"], self.fc1.bias.shape))
            self.ln1.weight.copy_(unpack(w["ln1_w"], self.ln1.weight.shape))
            self.ln1.bias.copy_(unpack(w["ln1_b"], self.ln1.bias.shape))
            self.gru.weight_ih_l0.copy_(unpack(w["gru_w_ih"], self.gru.weight_ih_l0.shape))
            self.gru.bias_ih_l0.copy_(unpack(w["gru_b_ih"], self.gru.bias_ih_l0.shape))
            self.gru.weight_hh_l0.copy_(unpack(w["gru_w_hh"], self.gru.weight_hh_l0.shape))
            self.gru.bias_hh_l0.copy_(unpack(w["gru_b_hh"], self.gru.bias_hh_l0.shape))
            self.fc2.weight.copy_(unpack(w["fc2_w"], self.fc2.weight.shape))
            self.fc2.bias.copy_(unpack(w["fc2_b"], self.fc2.bias.shape))
            self.ln2.weight.copy_(unpack(w["ln2_w"], self.ln2.weight.shape))
            self.ln2.bias.copy_(unpack(w["ln2_b"], self.ln2.bias.shape))
            self.out.weight.copy_(unpack(w["out_w"], self.out.weight.shape))
            self.out.bias.copy_(unpack(w["out_b"], self.out.bias.shape))
        return self
