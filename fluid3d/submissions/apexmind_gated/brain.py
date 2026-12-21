"""ApexMind-Gated: 3-Role Mixture-of-Experts (Striker / Sweeper / Boost-Refueler) Entity-Attention Brain.

Submitted by Neural Tactics Collective (R&D Season 1).
Addresses two core open problems from Vol. 1-2:
  1. Gradient interference between offensive striking, defensive rotation, and boost-pod refueling
     inside a monolithic policy head -> solved via a learned 3-Role Mixture-of-Experts router.
  2. High-burn predators ignoring boost pods -> the Boost-Refueler expert receives explicit
     pod-relative geometry + stamina urgency, letting high-burn species cycle boost cleanly.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        _ortho_init(self.fc1, gain=math.sqrt(2.0))
        _ortho_init(self.fc2, gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, 2 * d_model)
        self.ffn2 = nn.Linear(2 * d_model, d_model)
        _ortho_init(self.qkv, 1.0)
        _ortho_init(self.proj, 0.5)
        _ortho_init(self.ffn1, math.sqrt(2.0))
        _ortho_init(self.ffn2, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.d_head)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_tok, d)
        x = x + self.proj(out)
        x = x + self.ffn2(F.silu(self.ffn1(self.norm2(x))))
        return x


class ContestantBrain3D(nn.Module):
    """ApexMind-Gated: 3-Role Mixture-of-Experts Entity-Attention Actor-Critic (72D -> 6D)."""

    def __init__(
        self,
        obs_dim: int = 72,
        act_dim: int = 6,
        hidden_dim: int = 112,
        d_model: int = 44,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        # Entity tokenizers (8 semantic 3D tokens from canonical 72D observation)
        self.self_enc = nn.Sequential(nn.Linear(22, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.ball_enc = nn.Sequential(nn.Linear(10, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.goal_enc = nn.Sequential(nn.Linear(4, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.mate_enc = nn.Sequential(nn.Linear(10, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.opp_enc = nn.Sequential(nn.Linear(7, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.pod_enc = nn.Sequential(nn.Linear(6, d_model), nn.LayerNorm(d_model), nn.SiLU())

        self.type_emb = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        self.attn = SelfAttentionBlock(d_model, n_heads)
        self.tok_norm = nn.LayerNorm(d_model)

        # Dual-Query Cross-Attention (Actor & Critic)
        self.aq = nn.Linear(2 * d_model, d_model)
        self.cq = nn.Linear(2 * d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)

        fused_dim = 3 * d_model
        # Shared actor trunk
        self.actor_in = nn.Linear(fused_dim, hidden_dim)
        self.actor_res = ResidualBlock(hidden_dim)
        self.actor_norm = nn.LayerNorm(hidden_dim)

        # 3-Role Mixture-of-Experts Router: [Striker, Sweeper/Defender, Boost-Refueler]
        # Conditioned on [ball_dist, mate_dist, energy, limp, pod_dist, pod_avail, wall_prox, score_diff, time_left] + actor_h
        self.role_router = nn.Sequential(
            nn.Linear(hidden_dim + 9, 48),
            nn.SiLU(),
            nn.Linear(48, 3),
        )
        # 3 Specialized Locomotion Experts (each outputs 4D [fwd, yaw, pitch, effort])
        self.expert_strike = nn.Sequential(nn.Linear(hidden_dim + d_model, 64), nn.SiLU(), nn.Linear(64, 4))
        self.expert_defend = nn.Sequential(nn.Linear(hidden_dim + d_model, 64), nn.SiLU(), nn.Linear(64, 4))
        self.expert_boost = nn.Sequential(nn.Linear(hidden_dim + d_model, 64), nn.SiLU(), nn.Linear(64, 4))

        # Bioluminescent comms head (encodes active role weights directly into light signal!)
        self.comms_head = nn.Sequential(
            nn.Linear(hidden_dim + d_model + 3, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

        # Critic trunk
        self.critic_in = nn.Linear(fused_dim, hidden_dim)
        self.critic_res = ResidualBlock(hidden_dim)
        self.critic_norm = nn.LayerNorm(hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=math.sqrt(2.0))
        for head in (self.expert_strike[-1], self.expert_defend[-1], self.expert_boost[-1], self.comms_head[-1]):
            _ortho_init(head, gain=0.05)
        _ortho_init(self.value_head, gain=1.0)
        _ortho_init(self.role_router[-1], gain=0.1)

    def _tokenize(self, obs: torch.Tensor):
        # Canonical 72D layout:
        # 0..15: self kin/energy/limp, 15..22: ball, 22..28: goals, 28..38: mate, 38..52: opps, 52..58: pod, 58..68: match/prev, 68..72: wall/scenario
        if obs.shape[-1] < 72:
            obs = F.pad(obs, (0, 72 - obs.shape[-1]))
        self_feat = torch.cat([obs[:, 0:15], obs[:, 65:72]], dim=-1)   # 22D
        ball_feat = torch.cat([obs[:, 15:22], obs[:, 22:25]], dim=-1)  # 10D
        eg_feat = torch.cat([obs[:, 22:25], obs[:, 65:66]], dim=-1)    # 4D
        og_feat = torch.cat([obs[:, 25:28], obs[:, 65:66]], dim=-1)    # 4D
        mate_feat = obs[:, 28:38]                                      # 10D
        opp0_feat = obs[:, 38:45]                                      # 7D
        opp1_feat = obs[:, 45:52]                                      # 7D
        pod_feat = obs[:, 52:58]                                       # 6D

        t_self = self.self_enc(self_feat)
        t_ball = self.ball_enc(ball_feat)
        t_eg = self.goal_enc(eg_feat)
        t_og = self.goal_enc(og_feat)
        t_mate = self.mate_enc(mate_feat)
        t_o0 = self.opp_enc(opp0_feat)
        t_o1 = self.opp_enc(opp1_feat)
        t_pod = self.pod_enc(pod_feat)

        toks = torch.stack([t_self, t_ball, t_eg, t_og, t_mate, t_o0, t_o1, t_pod], dim=1) + self.type_emb
        toks = self.tok_norm(self.attn(toks))

        # Role-routing context (9D)
        role_ctx = torch.cat([
            obs[:, 18:19],  # ball dist
            obs[:, 31:32],  # mate dist
            obs[:, 13:14],  # energy
            obs[:, 14:15],  # limp
            obs[:, 55:56],  # pod dist
            obs[:, 56:57],  # pod active
            obs[:, 69:70],  # wall prox
            obs[:, 66:68],  # score_diff, time_left
        ], dim=-1)
        return toks, role_ctx

    def forward(self, obs: torch.Tensor):
        toks, role_ctx = self._tokenize(obs)
        bsz = toks.shape[0]
        t_self, t_ball, t_og, t_mate, t_pod = toks[:, 0], toks[:, 1], toks[:, 3], toks[:, 4], toks[:, 7]

        qa = self.aq(torch.cat([t_self, t_ball], dim=-1)).view(bsz, 1, self.n_heads, self.d_head).transpose(1, 2)
        qc = self.cq(torch.cat([t_self, t_mate], dim=-1)).view(bsz, 1, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv(toks).view(bsz, 8, 2, self.n_heads, self.d_head)
        k, v = [x.transpose(1, 2) for x in kv.unbind(dim=2)]

        ca = torch.matmul(F.softmax(torch.matmul(qa, k.transpose(-2, -1)) * self.scale, dim=-1), v).transpose(1, 2).reshape(bsz, self.d_model)
        cc = torch.matmul(F.softmax(torch.matmul(qc, k.transpose(-2, -1)) * self.scale, dim=-1), v).transpose(1, 2).reshape(bsz, self.d_model)

        a_in = torch.cat([t_self, t_ball, ca], dim=-1)
        c_in = torch.cat([t_self, t_ball, cc], dim=-1)

        ha = self.actor_norm(self.actor_res(F.silu(self.actor_in(a_in))))
        hc = self.critic_norm(self.critic_res(F.silu(self.critic_in(c_in))))

        # 3-Role Mixture-of-Experts locomotion blend
        role_w = F.softmax(self.role_router(torch.cat([ha, role_ctx], dim=-1)), dim=-1)  # (B, 3)
        out_s = self.expert_strike(torch.cat([ha, t_ball], dim=-1))
        out_d = self.expert_defend(torch.cat([ha, t_og], dim=-1))
        out_b = self.expert_boost(torch.cat([ha, t_pod], dim=-1))
        loco = (
            role_w[:, 0:1] * out_s
            + role_w[:, 1:2] * out_d
            + role_w[:, 2:3] * out_b
        )
        comms = self.comms_head(torch.cat([ha, t_mate, role_w], dim=-1))
        mean = torch.cat([loco, comms], dim=-1)
        val = self.value_head(hc).squeeze(-1)
        return mean, val
