"""ContestantBrain3D: FiLM-Conditioned 3D Entity-Attention Actor-Critic for BattleBench Fluid 3D."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    """Apply orthogonal initialization to linear layers for stable MAPPO training."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual block with SiLU activation."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        _ortho_init(self.fc1, gain=math.sqrt(2.0))
        _ortho_init(self.fc2, gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class EntityAttentionBlock(nn.Module):
    """Lightweight pre-LN multi-head self-attention + FFN over 8 tactical 3D tokens."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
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

        _ortho_init(self.qkv, gain=1.0)
        _ortho_init(self.proj, gain=0.5)
        _ortho_init(self.ffn1, gain=math.sqrt(2.0))
        _ortho_init(self.ffn2, gain=0.5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, D)
        bsz, n_tok, d_model = tokens.shape
        h = self.norm1(tokens)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, Dh)
        q = q.transpose(1, 2)        # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_tok, d_model)
        tokens = tokens + self.proj(out)

        h2 = F.silu(self.ffn1(self.norm2(tokens)))
        tokens = tokens + self.ffn2(h2)
        return tokens


class ContestantBrain3D(nn.Module):
    """
    Stage-2 2v2 3D Underwater Rocket-League Tactical Brain.

    Architecture highlights:
    1. Differentiable 3D Relational Geometry extractor (zero hardcoded cheats):
       derives 1st-man vs 2nd-man ball race distances, opponent threat distances,
       ball-to-goal shot/danger alignments, strike-point alignment, and pod detour geometry.
    2. Semantic 8-Token Entity Encoder with weight-shared, permutation-equivariant
       opponent and goal tokenizers.
    3. Multi-Head Entity Self-Attention + batched Dual-Query (Actor/Critic) Cross-Attention
       so policy control and global value estimation attend independently over 3D entities.
    4. Energy & Match-Urgency FiLM modulation adapting behavior dynamically to limp-home
       energy thresholds and Draws-as-Loss end-of-match pressure.
    5. Split Locomotion (`[fwd, yaw, pitch, effort]`) + Teammate-Aware Bioluminescent
       Signaling (`[light_0, light_1]`) policy heads.
    """

    def __init__(
        self,
        obs_dim: int = 72,
        act_dim: int = 6,
        hidden_dim: int = 128,
        d_model: int = 48,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.use_structured_68d = (obs_dim >= 68)

        if self.use_structured_68d:
            # Semantic entity tokenizers (all project to d_model)
            # self_enc: 27 canonical + 4 spatial/wall awareness [tank_z, wall_prox, touch_wall, scenario] = 31D
            self.self_enc = nn.Sequential(
                nn.Linear(31, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.ball_enc = nn.Sequential(
                nn.Linear(14, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            # Shared goal encoder (Enemy Goal & Own Goal)
            self.goal_enc = nn.Sequential(
                nn.Linear(6, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            # Teammate + bioluminescent comms encoder
            self.mate_enc = nn.Sequential(
                nn.Linear(12, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            # Permutation-equivariant shared opponent encoder (Opp0 & Opp1)
            self.opp_enc = nn.Sequential(
                nn.Linear(9, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            # Floating 3D Nutrient Boost Pod encoder
            self.pod_enc = nn.Sequential(
                nn.Linear(8, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

            self.token_type_emb = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)

            # Relational self-attention over all 8 3D tokens
            self.entity_attn = EntityAttentionBlock(d_model=d_model, n_heads=n_heads)
            self.token_out_norm = nn.LayerNorm(d_model)

            # Batched Dual-Query Cross-Attention (Actor Query + Critic Query)
            self.actor_q_proj = nn.Linear(2 * d_model, d_model)
            self.critic_q_proj = nn.Linear(2 * d_model, d_model)
            self.kv_proj = nn.Linear(d_model, 2 * d_model)
            self.cross_out_a = nn.Linear(d_model, d_model)
            self.cross_out_v = nn.Linear(d_model, d_model)

            # Energy, Wall-Proximity & Match-Urgency FiLM conditioner (10D -> gamma/beta for Actor & Critic)
            self.film_net = nn.Sequential(
                nn.Linear(10, 32),
                nn.SiLU(),
                nn.Linear(32, 4 * hidden_dim),
            )

            # Decoupled Actor & Critic Trunks
            fused_dim = 3 * d_model
            self.actor_in = nn.Linear(fused_dim, hidden_dim)
            self.actor_res = ResidualMLPBlock(hidden_dim)
            self.actor_norm = nn.LayerNorm(hidden_dim)

            self.critic_in = nn.Linear(fused_dim, hidden_dim)
            self.critic_res = ResidualMLPBlock(hidden_dim)
            self.critic_norm = nn.LayerNorm(hidden_dim)

            # Split Action Heads: Locomotion (4D) + Teammate-Aware Bioluminescence (2D)
            if act_dim == 6:
                self.loco_head = nn.Linear(hidden_dim, 4)
                self.comms_head = nn.Sequential(
                    nn.Linear(hidden_dim + d_model, 32),
                    nn.SiLU(),
                    nn.Linear(32, 2),
                )
            else:
                self.action_head = nn.Linear(hidden_dim, act_dim)

            self.value_head = nn.Linear(hidden_dim, 1)

            # Orthogonal initialization
            for mod in (
                self.self_enc,
                self.ball_enc,
                self.goal_enc,
                self.mate_enc,
                self.opp_enc,
                self.pod_enc,
                self.actor_q_proj,
                self.critic_q_proj,
                self.kv_proj,
                self.cross_out_a,
                self.cross_out_v,
                self.actor_in,
                self.critic_in,
            ):
                mod.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))

            # Initialize FiLM final layer to zero so modulation starts at identity (1 + 0, 0)
            _ortho_init(self.film_net[0], gain=math.sqrt(2.0))
            nn.init.zeros_(self.film_net[2].weight)
            nn.init.zeros_(self.film_net[2].bias)

            if act_dim == 6:
                _ortho_init(self.loco_head, gain=0.01)
                with torch.no_grad():
                    self.loco_head.bias[0] = 0.55
                    self.loco_head.bias[3] = 0.55
                _ortho_init(self.comms_head[0], gain=math.sqrt(2.0))
                _ortho_init(self.comms_head[2], gain=0.01)
            else:
                _ortho_init(self.action_head, gain=0.01)
            _ortho_init(self.value_head, gain=1.0)
        else:
            # Generic fallback if evaluated with non-68D observation dimension
            self.fallback_actor = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                ResidualMLPBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, act_dim),
            )
            self.fallback_critic = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                ResidualMLPBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1),
            )
            self.fallback_actor.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
            self.fallback_critic.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
            _ortho_init(self.fallback_actor[-1], gain=0.01)
            _ortho_init(self.fallback_critic[-1], gain=1.0)

        # Learnable exploration log_std in [-1.0, 0.0]
        if act_dim == 6:
            init_log_std = torch.tensor(
                [-0.55, -0.55, -0.55, -0.55, -0.60, -0.60], dtype=torch.float32
            )
        else:
            init_log_std = torch.full((act_dim,), -0.55, dtype=torch.float32)
        self.log_std = nn.Parameter(init_log_std)

    @staticmethod
    def _smooth_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Differentiable Euclidean distance safe at zero difference."""
        diff = a - b
        return torch.sqrt((diff * diff).sum(dim=-1, keepdim=True) + 1e-6)

    def _encode_tokens(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Slice canonical 68D ego-centric observation
        self_kin = obs[:, 0:15]         # v(3), w(3), up(3), fwd_xy(2), tank_xy(2), energy(1), limp(1)
        tank_xy = obs[:, 11:13]
        energy = obs[:, 13:14]
        limp = obs[:, 14:15]

        ball_raw = obs[:, 15:25]        # dir(3), dist/500(1), vel(3), strike_dir(3)
        ball_dir = obs[:, 15:18]
        ball_dist = obs[:, 18:19]
        ball_vel = obs[:, 19:22]
        strike_dir = obs[:, 22:25]

        enemy_goal = obs[:, 25:29]      # dir(3), dist/800(1)
        enemy_g_dir = obs[:, 25:28]
        own_goal = obs[:, 29:33]        # dir(3), dist/800(1)
        own_g_dir = obs[:, 29:32]

        mate_raw = obs[:, 33:43]        # dir(3), dist/600(1), vel(3), energy(1), lights(2)
        mate_dir = obs[:, 33:36]
        mate_dist = obs[:, 36:37]

        opp0_raw = obs[:, 43:51]        # dir(3), dist/600(1), vel_xy(2), energy(1), l0(1)
        opp1_raw = obs[:, 51:59]

        pod_raw = obs[:, 59:64]         # dir(3), dist/600(1), active(1)
        pod_dir = obs[:, 59:62]
        pod_dist = obs[:, 62:63]
        pod_active = obs[:, 63:64]

        match_raw = obs[:, 64:68]       # score_diff/3(1), time_rem(1), self_lights(2)
        score_time = obs[:, 64:66]

        # Differentiable 3D relational invariants (in 500px normalized units)
        p_ball = ball_dir * ball_dist
        p_mate = mate_dir * (mate_dist * 1.2)
        p_opp0 = opp0_raw[:, 0:3] * (opp0_raw[:, 3:4] * 1.2)
        p_opp1 = opp1_raw[:, 0:3] * (opp1_raw[:, 3:4] * 1.2)
        p_pod = pod_dir * (pod_dist * 1.2)

        mate_ball_dist = self._smooth_dist(p_ball, p_mate)
        opp0_ball_dist = self._smooth_dist(p_ball, p_opp0)
        opp1_ball_dist = self._smooth_dist(p_ball, p_opp1)
        pod_ball_dist = self._smooth_dist(p_ball, p_pod)

        first_man_adv = mate_ball_dist - ball_dist
        nearest_opp_ball = torch.minimum(opp0_ball_dist, opp1_ball_dist)
        ball_race_adv = nearest_opp_ball - ball_dist

        strike_align = (ball_dir * strike_dir).sum(dim=-1, keepdim=True)
        shot_align = (ball_dir * enemy_g_dir).sum(dim=-1, keepdim=True)
        danger_align = (ball_dir * own_g_dir).sum(dim=-1, keepdim=True)
        ball_closing = -(ball_vel * ball_dir).sum(dim=-1, keepdim=True)
        pod_need = (1.0 - energy) * pod_active
        pod_on_route = (pod_dir * ball_dir).sum(dim=-1, keepdim=True) * pod_active

        # Optional 4D wall & scenario awareness [tank_z, wall_prox, touch_wall, scenario]
        if obs.shape[1] >= 72:
            wall_extra = obs[:, 68:72]
        else:
            wall_extra = obs.new_zeros((obs.shape[0], 4))

        # Build the 8 semantic entity tokens
        self_feat = torch.cat(
            [
                self_kin,           # 15
                match_raw,          # 4
                first_man_adv,      # 1
                ball_race_adv,      # 1
                strike_align,       # 1
                shot_align,         # 1
                danger_align,       # 1
                ball_closing,       # 1
                pod_need,           # 1
                pod_on_route,       # 1
                wall_extra,         # 4 (tank_z, wall_prox, touch_wall, scenario)
            ],
            dim=-1,
        )  # (B, 31)
        tok_self = self.self_enc(self_feat)

        ball_feat = torch.cat(
            [ball_raw, strike_align, shot_align, danger_align, ball_closing],
            dim=-1,
        )  # (B, 14)
        tok_ball = self.ball_enc(ball_feat)

        # Batched shared goal encoding: (B, 2, 6)
        ones = torch.ones_like(shot_align)
        goal_enemy_in = torch.cat([enemy_goal, ones, shot_align], dim=-1)
        goal_own_in = torch.cat([own_goal, -ones, danger_align], dim=-1)
        tok_goals = self.goal_enc(torch.stack([goal_enemy_in, goal_own_in], dim=1))

        mate_feat = torch.cat([mate_raw, mate_ball_dist, first_man_adv], dim=-1)  # (B, 12)
        tok_mate = self.mate_enc(mate_feat)

        # Batched shared opponent encoding: (B, 2, 9)
        opp0_in = torch.cat([opp0_raw, opp0_ball_dist], dim=-1)
        opp1_in = torch.cat([opp1_raw, opp1_ball_dist], dim=-1)
        tok_opps = self.opp_enc(torch.stack([opp0_in, opp1_in], dim=1))

        pod_feat = torch.cat([pod_raw, energy, pod_need, pod_ball_dist], dim=-1)  # (B, 8)
        tok_pod = self.pod_enc(pod_feat)

        tokens = torch.cat(
            [
                tok_self.unsqueeze(1),
                tok_ball.unsqueeze(1),
                tok_goals,             # 2 tokens
                tok_mate.unsqueeze(1),
                tok_opps,              # 2 tokens
                tok_pod.unsqueeze(1),
            ],
            dim=1,
        )  # (B, 8, d_model)
        tokens = tokens + self.token_type_emb

        # 10D Physiology, Wall-Proximity & Match-Urgency vector for FiLM modulation
        film_cond = torch.cat([energy, limp, score_time, tank_xy, pod_need, wall_extra[:, 0:3]], dim=-1)
        return tokens, film_cond

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_batch = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            squeeze_batch = True

        if not self.use_structured_68d:
            action_mean = self.fallback_actor(obs)
            value = self.fallback_critic(obs).squeeze(-1)
            if squeeze_batch:
                return action_mean.squeeze(0), value.squeeze(0)
            return action_mean, value

        bsz = obs.shape[0]
        tokens, film_cond = self._encode_tokens(obs)

        # 1. Entity Self-Attention across all 8 3D tactical entities
        ctx_tokens = self.token_out_norm(self.entity_attn(tokens))  # (B, 8, D)
        tok_self = ctx_tokens[:, 0, :]
        tok_ball = ctx_tokens[:, 1, :]
        tok_mate = ctx_tokens[:, 4, :]
        tok_mean = ctx_tokens.mean(dim=1)

        # 2. Batched Dual-Query Cross-Attention (Actor Query + Critic Query in 1 matmul)
        q_actor = self.actor_q_proj(torch.cat([tok_self, tok_ball], dim=-1))
        q_critic = self.critic_q_proj(torch.cat([tok_self, tok_mean], dim=-1))
        q_dual = torch.stack([q_actor, q_critic], dim=1)  # (B, 2, D)
        q_dual = q_dual.view(bsz, 2, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, 2, Dh)

        kv = self.kv_proj(ctx_tokens).view(bsz, 8, 2, self.n_heads, self.d_head)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)  # (B, H, 8, Dh)
        v = v.transpose(1, 2)

        cross_attn = F.softmax(torch.matmul(q_dual, k.transpose(-2, -1)) * self.scale, dim=-1)
        cross_out = torch.matmul(cross_attn, v).transpose(1, 2).reshape(bsz, 2, self.d_model)
        actor_ctx = self.cross_out_a(cross_out[:, 0, :])
        critic_ctx = self.cross_out_v(cross_out[:, 1, :])

        # 3. Energy & Match-Urgency FiLM modulation
        film_params = self.film_net(film_cond)
        ga, ba, gv, bv = film_params.chunk(4, dim=-1)
        ga = 1.0 + torch.tanh(ga) * 0.5
        gv = 1.0 + torch.tanh(gv) * 0.5

        # 4. Decoupled Residual Actor & Critic Towers
        a_h = F.silu(self.actor_in(torch.cat([tok_self, tok_ball, actor_ctx], dim=-1)))
        a_h = a_h * ga + ba
        a_h = self.actor_norm(self.actor_res(a_h))

        v_h = F.silu(self.critic_in(torch.cat([tok_self, tok_ball, critic_ctx], dim=-1)))
        v_h = v_h * gv + bv
        v_h = self.critic_norm(self.critic_res(v_h))

        # 5. Policy & Value Heads
        if self.act_dim == 6:
            loco_mean = self.loco_head(a_h)
            comms_mean = self.comms_head(torch.cat([a_h, tok_mate], dim=-1))
            action_mean = torch.cat([loco_mean, comms_mean], dim=-1)
        else:
            action_mean = self.action_head(a_h)

        value = self.value_head(v_h).squeeze(-1)

        if squeeze_batch:
            return action_mean.squeeze(0), value.squeeze(0)
        return action_mean, value
