"""Entity-attention + 2D-arena-vision policy for BattleBench 2D.

One network pilots any build: every part of the bot, every enemy part, every loose object in the arena, and
8 coarse 2D terrain-region tokens (encoding dirt, metal, girders, and ice across the full arena) are mixed
by a transformer. A recurrent core carries memory, an asymmetric privileged critic estimates value during
training, and each own part gets its own valid-action-masked head with coupled (aim -> power) selection."""
import torch, torch.nn as nn, torch.nn.functional as F
from bb_env import PARTS

N_TYPES = len(PARTS) + 1  # 0 is padding
N_OBJ_KINDS = 18
AIMED = [0.0] + [1.0 if (p['aim'] or p['name'] in ('icer', 'girder')) else 0.0 for p in PARTS]
POWERED = [0.0] + [1.0 if p['name'] in ('lobber', 'grenade', 'icer') else 0.0 for p in PARTS]
GATED = [0.0] + [1.0 if p['mode'] else 0.0 for p in PARTS]
IS_GYRO = [0.0] + [1.0 if p['name'] == 'gyro' else 0.0 for p in PARTS]


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads; self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d); self.f1 = nn.Linear(d, 2 * d); self.f2 = nn.Linear(2 * d, d)

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Policy(nn.Module):
    def __init__(self, dims, d=128, layers=3, heads=4, core=256):
        super().__init__()
        self.dims, self.cfg = dict(dims), dict(d=d, layers=layers, heads=heads, core=core)
        self.core_size = core; self.aim_bins, self.pow_bins = dims['AIM_BINS'], dims['POW_BINS']
        self.type_emb = nn.Embedding(N_TYPES, d); self.obj_emb = nn.Embedding(N_OBJ_KINDS, d)
        self.own_in = nn.Linear(dims['OWN_F'] - 1, d); self.foe_in = nn.Linear(dims['FOE_F'] - 1, d); self.obj_in = nn.Linear(dims['OBJ_F'] - 1, d)
        self.glob_in = nn.Sequential(nn.Linear(dims['G'], d), nn.GELU(), nn.Linear(d, d))
        # Lightweight 2D CNN over [4, 18, 32] coarse arena terrain -> 8 spatial tokens
        self.map_c1 = nn.Conv2d(dims.get('MAP_C', 4), 16, 3, stride=2, padding=1)
        self.map_c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.map_proj = nn.Linear(32, d)
        self.map_pos = nn.Parameter(torch.zeros(8, d)); nn.init.normal_(self.map_pos, std=0.02)
        self.kind = nn.Parameter(torch.zeros(5, d)); nn.init.normal_(self.kind, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]); self.norm = nn.LayerNorm(d)
        self.pre = nn.Linear(2 * d, core); self.gru = nn.GRUCell(core, core)
        self.move = nn.Linear(core, 3 + 2 + 5)
        # Coupled per-part action head: (on/off, aim) + power conditioned on chosen aim
        self.part_in = nn.Linear(d + core, d)
        self.part_out = nn.Linear(d, 2 + self.aim_bins)
        self.aim_emb = nn.Embedding(self.aim_bins, d)
        self.pow_head = nn.Linear(d, self.pow_bins)
        # Asymmetric privileged critic (training only, dropped on JS export)
        priv_dim = dims.get('PRIV', 12)
        self.priv_in = nn.Sequential(nn.Linear(priv_dim, 64), nn.GELU())
        self.value = nn.Linear(core + 64, 1)
        for name, tab in (('aimed', AIMED), ('powered', POWERED), ('gated', GATED), ('is_gyro', IS_GYRO)):
            self.register_buffer(name, torch.tensor(tab))
        for m in (self.move, self.part_out, self.pow_head):
            nn.init.orthogonal_(m.weight, 0.01); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.value.weight, 1.0); nn.init.zeros_(self.value.bias)

    def encode_map(self, m):
        # m: [B, 4, 18, 32] -> c1: [B, 16, 9, 16] -> c2: [B, 32, 5, 8] -> fixed 2x4 mean-pool -> [B, 8, d]
        z = F.gelu(self.map_c2(F.gelu(self.map_c1(m))))
        rows = (z[:, :, 0:2, :].mean(2), z[:, :, 2:5, :].mean(2))  # each [B, 32, 8]
        toks = []
        for ry in rows:
            for c in range(4):
                toks.append(ry[:, :, c * 2:(c + 1) * 2].mean(-1))
        pooled = torch.stack(toks, 1)  # [B, 8, 32]
        return self.map_proj(pooled) + self.map_pos[None] + self.kind[4]

    def encode(self, o):
        """o: dict of [B, ...] tensors. Returns own tokens [B, P, d], type ids, own mask, ready mask, summary [B, core]."""
        own, om, foe, fm, obj, obm = o['own'], o['own_m'], o['foe'], o['foe_m'], o['obj'], o['obj_m']
        def used(m):
            n = int(m.any(0).nonzero().max().item()) + 1 if bool(m.any()) else 1
            return min(m.shape[1], -(-n // 4) * 4)
        P, Q, R = used(om), used(fm), used(obm)
        own, om, foe, fm, obj, obm = own[:, :P], om[:, :P], foe[:, :Q], fm[:, :Q], obj[:, :R], obm[:, :R]
        ty = own[..., 0].long()
        ready = own[..., 10]
        mtoks = self.encode_map(o['map'])
        x = torch.cat([
            (self.glob_in(o['glob']) + self.kind[0])[:, None],
            self.type_emb(ty) + self.own_in(own[..., 1:]) + self.kind[1],
            self.type_emb(foe[..., 0].long()) + self.foe_in(foe[..., 1:]) + self.kind[2],
            self.obj_emb(obj[..., 0].long()) + self.obj_in(obj[..., 1:]) + self.kind[3],
            mtoks], 1)
        B = x.shape[0]
        mask = torch.cat([torch.ones_like(om[:, :1]), om, fm, obm, torch.ones(B, 8, dtype=torch.bool, device=x.device)], 1)
        L, D = x.shape[1], x.shape[2]; cnt = mask.sum(1); rank = mask.long().cumsum(1) - 1
        n = min(L, -(-int(cnt.max().item()) // 8) * 8)
        dest = torch.where(mask, rank, torch.full_like(rank, n))
        packed = x.new_zeros(B, n + 1, D).scatter_(1, dest.unsqueeze(-1).expand(-1, -1, D), x)[:, :n]
        pmask = torch.arange(n, device=x.device)[None] < cnt[:, None]
        for b in self.blocks: packed = b(packed, pmask)
        packed = torch.cat([self.norm(packed), packed.new_zeros(B, 1, D)], 1)
        x = packed.gather(1, dest.unsqueeze(-1).expand(-1, -1, D)); tok = x[:, 1:1 + P]
        w = om.unsqueeze(-1).float(); pooled = (tok * w).sum(1) / w.sum(1).clamp(min=1.0)
        return tok, ty, om, ready, F.gelu(self.pre(torch.cat([x[:, 0], pooled], -1)))

    def heads(self, tok, c, priv=None):
        mv = self.move(c)
        ph = F.gelu(self.part_in(torch.cat([tok, c[:, None].expand(-1, tok.shape[1], -1)], -1)))
        pa = self.part_out(ph)
        if priv is None:
            priv = torch.zeros(c.shape[0], self.dims.get('PRIV', 12), device=c.device, dtype=c.dtype)
        v = self.value(torch.cat([c, self.priv_in(priv)], -1)).squeeze(-1)
        return mv, ph, pa, v

    def dist(self, mv, ph, pa, ty, om, ready, act=None):
        """Sample (or score) a factored action with valid-action masking and coupled (aim -> power)."""
        B, P = ty.shape
        alive = om.float()
        can_act = self.gated[ty] * alive * (ready > 0.5).float()
        aimed = self.aimed[ty] * can_act
        powered = self.powered[ty] * can_act
        gyro = ((self.is_gyro[ty] * alive).sum(1) > 0).float()

        lg_mv = [F.log_softmax(mv[:, :3], -1), F.log_softmax(mv[:, 3:5], -1), F.log_softmax(mv[:, 5:10], -1)]
        lg_on = F.log_softmax(pa[..., :2], -1)
        lg_aim = F.log_softmax(pa[..., 2:], -1)

        if act is None:
            s_mv = [torch.multinomial(l.exp(), 1).squeeze(-1) for l in lg_mv]
            s_on = torch.multinomial(lg_on.exp().reshape(-1, 2), 1).reshape(B, P) * can_act.long()
            s_aim = torch.multinomial(lg_aim.exp().reshape(-1, self.aim_bins), 1).reshape(B, P)
        else:
            per = act[:, 3:3 + P * 3].reshape(B, P, 3).long()
            s_mv = [act[:, 0].long(), act[:, 1].long(), act[:, 2].long()]
            s_on, s_aim = per[..., 0], per[..., 1]

        # Power conditioned on chosen aim bin
        lg_pow = F.log_softmax(self.pow_head(ph + self.aim_emb(s_aim)), -1)
        if act is None:
            s_pow = torch.multinomial(lg_pow.exp().reshape(-1, self.pow_bins), 1).reshape(B, P)
        else:
            s_pow = act[:, 3:3 + P * 3].reshape(B, P, 3).long()[..., 2]

        pick_mv = [l.gather(-1, a.unsqueeze(-1)).squeeze(-1) for l, a in zip(lg_mv, s_mv)]
        pick_on = lg_on.gather(-1, s_on.unsqueeze(-1)).squeeze(-1)
        pick_aim = lg_aim.gather(-1, s_aim.unsqueeze(-1)).squeeze(-1)
        pick_pow = lg_pow.gather(-1, s_pow.unsqueeze(-1)).squeeze(-1)

        ent_mv = [-(l.exp() * l).sum(-1) for l in lg_mv]
        ent_on = -(lg_on.exp() * lg_on).sum(-1)
        ent_aim = -(lg_aim.exp() * lg_aim).sum(-1)
        ent_pow = -(lg_pow.exp() * lg_pow).sum(-1)

        on = s_on.float()
        p_on = lg_on[..., 1].exp()
        # Note: jump (pick_mv[1]) is ALWAYS active for all bots (universal hop + core boosters)!
        logp = pick_mv[0] + pick_mv[1] + pick_mv[2] * gyro + (can_act * pick_on + aimed * on * pick_aim + powered * on * pick_pow).sum(1)
        entropy = ent_mv[0] + ent_mv[1] + ent_mv[2] * gyro + (can_act * ent_on + aimed * p_on * ent_aim + powered * p_on * ent_pow).sum(1)

        if act is None:
            full = torch.zeros(B, 3 + self.dims['MAXP'] * 3, dtype=torch.int8, device=ty.device)
            full[:, 0], full[:, 1], full[:, 2] = s_mv[0], s_mv[1], s_mv[2]
            full[:, 3:3 + P * 3] = torch.stack([s_on, s_aim, s_pow], -1).reshape(B, P * 3)
            act = full
        return act, logp, entropy

    @torch.no_grad()
    def act(self, o, h):
        tok, ty, om, ready, x = self.encode(o); h = self.gru(x, h)
        mv, ph, pa, v = self.heads(tok, h, o.get('priv'))
        a, logp, _ = self.dist(mv, ph, pa, ty, om, ready)
        return a, logp, v, h

    def evaluate(self, o, h0, first, act):
        """o: dict of [T, B, ...]; h0 [B, core]; first [T, B] is 1 where a new fight starts; act [T, B, ACT]."""
        T, B = first.shape
        flat_o = {k: v.flatten(0, 1) for k, v in o.items()}
        tok, ty, om, ready, x = self.encode(flat_o)
        x = x.view(T, B, -1); h = h0; hs = []
        for t in range(T): h = self.gru(x[t], h * (1.0 - first[t]).unsqueeze(-1)); hs.append(h)
        mv, ph, pa, v = self.heads(tok, torch.stack(hs).flatten(0, 1), flat_o.get('priv'))
        _, logp, ent = self.dist(mv, ph, pa, ty, om, ready, act.flatten(0, 1))
        return logp.view(T, B), ent.view(T, B), v.view(T, B)
