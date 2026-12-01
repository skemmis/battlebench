"""Self-play league + Exploiter + Build Co-Evolution training for BattleBench 2D (recurrent PPO).

  python train.py --name main --envs 512 --updates 3000

What runs inside one training loop:
  1. Main Agent: learns to pilot any build via self-play + Prioritised Fictitious Self-Play (PFSP)
     over past snapshots and frozen Exploiters.
  2. Main Exploiter (optional, on by default): trains exclusively against the current Main Agent
     to discover blind spots and counter-strategies; when it beats Main reliably, it freezes into
     the League Pool and resets to hunt for a new weakness.
  3. Closed-loop Build Co-Evolution (optional): periodically mutates diverse builds across weight
     and archetype niches, evaluates them with the live Main pilot in Rust, and feeds winning
     counter-builds back into the training distribution with prioritized sampling.
  4. Shaping rewards anneal cleanly to 0.0 (and pickups are zero-sum), so terminal wins dominate."""
import argparse, json, os, time
import numpy as np, torch
from bb_env import BBEnv, ROSTER, HERE
from builds import random_build, mutate_build, niche_of
from model import Policy

p = argparse.ArgumentParser()
p.add_argument('--name', default='main'); p.add_argument('--envs', type=int, default=256); p.add_argument('--steps', type=int, default=128)
p.add_argument('--updates', type=int, default=2000); p.add_argument('--epochs', type=int, default=3)
p.add_argument('--mb-seqs', type=int, default=32, help='fight-sides per gradient step; memory scales with this times --steps')
p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--gamma', type=float, default=0.997); p.add_argument('--lam', type=float, default=0.95)
p.add_argument('--clip', type=float, default=0.2); p.add_argument('--ent', type=float, default=0.01); p.add_argument('--vf', type=float, default=0.5)
p.add_argument('--random-builds', type=int, default=120); p.add_argument('--self-frac', type=float, default=0.45); p.add_argument('--opp-slots', type=int, default=4)
p.add_argument('--snap-every', type=int, default=25); p.add_argument('--pool-max', type=int, default=60); p.add_argument('--save-every', type=int, default=10)
p.add_argument('--w-dmg', type=float, default=0.4); p.add_argument('--w-pick', type=float, default=0.03); p.add_argument('--shape-until', type=float, default=0.5)
p.add_argument('--no-exploiter', action='store_true'); p.add_argument('--exp-frac', type=float, default=0.2); p.add_argument('--exp-reset', type=int, default=120)
p.add_argument('--co-evolve-every', type=int, default=100, help='0 disables periodic build co-evolution')
p.add_argument('--d', type=int, default=128); p.add_argument('--layers', type=int, default=3); p.add_argument('--core', type=int, default=256)
p.add_argument('--device', default=''); p.add_argument('--threads', type=int, default=0); p.add_argument('--resume', action='store_true'); p.add_argument('--seed', type=int, default=1)
a = p.parse_args()

dev = torch.device(a.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'))
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
run = os.path.join(HERE, 'runs', a.name); os.makedirs(run, exist_ok=True)
N, T, S = a.envs, a.steps, a.envs * 2
use_exp = (not a.no_exploiter) and N >= 16
N_EXP = max(4, int(round(N * a.exp_frac))) if use_exp else 0
N_MAIN = N - N_EXP

env = BBEnv(N, a.threads or None)
dims = {k: getattr(env, k) for k in ('G', 'MAXP', 'OWN_F', 'FOE_F', 'MAX_OBJ', 'OBJ_F', 'ACT', 'AIM_BINS', 'POW_BINS', 'MAP_C', 'MAP_H', 'MAP_W', 'PRIV')}
build_rng = np.random.default_rng(12345)
builds = [b['parts'] for b in ROSTER] + [random_build(build_rng) for _ in range(a.random_builds)]
ids = [env.add_build(b) for b in builds]; NR = len(ROSTER)
# Track per-build win/loss difficulty for prioritized replay & co-evolution archive
build_stats = [dict(n=1, w=0.5) for _ in builds]
qd_archive = {}  # niche -> {'parts', 'id', 'score'}
for i, b in enumerate(builds[:NR]):
    qd_archive[niche_of(b)] = dict(parts=b, id=ids[i], score=0.5)

net = Policy(dims, a.d, a.layers, 4, a.core).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
exp_net = Policy(dims, a.d, a.layers, 4, a.core).to(dev) if use_exp else None
exp_opt = torch.optim.Adam(exp_net.parameters(), lr=a.lr, eps=1e-5) if use_exp else None
opps = [Policy(dims, a.d, a.layers, 4, a.core).to(dev).eval() for _ in range(a.opp_slots)]
opp_ck = [-1] * a.opp_slots
opp_draining = [False] * a.opp_slots  # never swap weights mid-fight!

pool = []  # {'id', 'update', 'role', 'sd', 'p', 'n', 'elo'}
state = dict(update=0, frames=0, elo=1000.0, ret_mean=0.0, ret_var=1.0, exp_ret_mean=0.0, exp_ret_var=1.0,
             fights=0, next_id=0, exp_u=0, exp_n=0, exp_w=0.0, coevo_added=0)
ck_path = os.path.join(run, 'latest.pt')
if a.resume and os.path.exists(ck_path):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); pool = ck['pool']; state = ck['state']
    if use_exp and ck.get('exp_net'):
        exp_net.load_state_dict(ck['exp_net']); exp_opt.load_state_dict(ck['exp_opt'])
    for eb in ck.get('evolved_builds', []):
        bid = env.add_build(eb); builds.append(eb); ids.append(bid); build_stats.append(dict(n=1, w=0.5))
    print('resumed at update', state['update'], 'pool', len(pool), 'builds', len(builds), flush=True)


def pfsp_pick():
    w = np.array([(1.0 - q['p']) ** 2 + 0.05 for q in pool])
    return int(rng.choice(len(pool), p=w / w.sum()))


def load_slot(j):
    k = pfsp_pick()
    opps[j].load_state_dict(pool[k]['sd'])
    opp_ck[j] = k
    opp_draining[j] = False


def pick_build(prioritize=True):
    NB = len(ids)
    if rng.random() < 0.45:
        return int(rng.integers(NR))
    if not prioritize or NB <= NR:
        return int(NR + rng.integers(max(1, NB - NR)))
    # Oversample builds where performance is uncertain or hard (PLR-style regret proxy)
    ws = np.array([1.0 - abs(s['w'] - 0.5) + 0.35 + (0.4 if i >= NR + a.random_builds else 0.0) for i, s in enumerate(build_stats[NR:], start=NR)])
    return int(NR + rng.choice(NB - NR, p=ws / ws.sum()))


# Per fight i in [0..N_MAIN): main envs. slot_of[i] == 0 means self-play; 1..opp_slots means vs pool slot.
# Per fight i in [N_MAIN..N): exploiter envs. side_of[i] is Exploiter, 1-side_of[i] is frozen Main.
slot_of = np.zeros(N, np.int64); side_of = np.zeros(N, np.int64); build_of = np.zeros((N, 2), np.int64); ck_of = np.full(N, -1)
learn_main = np.zeros((N, 2), bool); learn_exp = np.zeros((N, 2), bool)
seed_counter = [a.seed * 1_000_003 + state['fights']]


def refresh_drained_slots():
    if not pool: return
    for j in range(a.opp_slots):
        if opp_ck[j] < 0:
            load_slot(j)
        elif opp_draining[j] and not np.any(slot_of[:N_MAIN] == j + 1):
            load_slot(j)


def new_fight(i):
    seed_counter[0] += 1
    learn_main[i] = False; learn_exp[i] = False
    if i >= N_MAIN:
        # Exploiter vs Main
        slot_of[i] = -1; ck_of[i] = -1; side_of[i] = int(rng.integers(2))
        learn_exp[i, side_of[i]] = True
    else:
        avail = [j for j in range(a.opp_slots) if opp_ck[j] >= 0 and not opp_draining[j]]
        use_pool = bool(avail) and rng.random() > a.self_frac
        if use_pool:
            j = avail[int(rng.integers(len(avail)))]
            slot_of[i] = j + 1; ck_of[i] = opp_ck[j]; side_of[i] = int(rng.integers(2))
            learn_main[i, side_of[i]] = True
        else:
            slot_of[i] = 0; ck_of[i] = -1; side_of[i] = 0
            learn_main[i] = True
    for s in range(2):
        build_of[i, s] = pick_build(prioritize=(i < N_MAIN))
    return [i, ids[build_of[i, 0]], ids[build_of[i, 1]], seed_counter[0] & 0x7FFFFFFF, -1, 0]


def obs_tensors(e_obj=None):
    e_obj = e_obj or env
    n_s = e_obj.n * 2
    g, o, om, f, fm, ob, obm, mp, pv = e_obj.observe()
    t = lambda x, b=False: (torch.from_numpy(x.reshape(n_s, *x.shape[2:]).copy()).to(dev)).bool() if b else torch.from_numpy(x.reshape(n_s, *x.shape[2:]).copy()).to(dev)
    return dict(glob=t(g), own=t(o), own_m=t(om, True), foe=t(f), foe_m=t(fm, True), obj=t(ob), obj_m=t(obm, True), map=t(mp), priv=t(pv))


def sel(o, idx): return {k: v[idx] for k, v in o.items()}


def ppo_update(policy, optimizer, obs_b, h0_b, firsts_b, acts_b, old_lp_b, vals_b, last_v, rews_b, dones_b, lmask_b, rm_key, rv_key, lr_now):
    if lmask_b.sum().item() < 1:
        return dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, clipfrac=0.0)
    sd = max(state[rv_key], 1e-4) ** 0.5
    vals = vals_b * sd + state[rm_key]; last = last_v * sd + state[rm_key]
    adv = torch.zeros_like(rews_b); g = torch.zeros(S, device=dev)
    for t in reversed(range(T)):
        nv = last if t == T - 1 else vals[t + 1]; nd = 1.0 - dones_b[t]
        delta = rews_b[t] + a.gamma * nv * nd - vals[t]; g = delta + a.gamma * a.lam * nd * g; adv[t] = g
    ret = adv + vals; m = lmask_b > 0
    rm, rv = ret[m].mean().item(), ret[m].var().item() if m.sum().item() > 1 else state[rv_key]
    state[rm_key] += 0.05 * (rm - state[rm_key]); state[rv_key] += 0.05 * (rv - state[rv_key])
    sd = max(state[rv_key], 1e-4) ** 0.5
    ret_n = (ret - state[rm_key]) / sd; adv_n = (adv - adv[m].mean()) / (adv[m].std() + 1e-8)
    cols = lmask_b.sum(0).nonzero().squeeze(-1)
    stats = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, clipfrac=0.0); k = 0
    for gq in optimizer.param_groups: gq['lr'] = lr_now
    policy.train()
    for _ in range(a.epochs):
        perm = cols[torch.randperm(len(cols), device=dev)]
        for mb in perm.split(a.mb_seqs):
            lp, en, v = policy.evaluate({kk: vv[:, mb] for kk, vv in obs_b.items()}, h0_b[mb], firsts_b[:, mb], acts_b[:, mb])
            w = lmask_b[:, mb]; wn = w.sum().clamp(min=1.0); ratio = (lp - old_lp_b[:, mb]).exp(); ad = adv_n[:, mb]
            pl = -(torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad) * w).sum() / wn
            vl = (((v - ret_n[:, mb]) ** 2) * w).sum() / wn; ent = (en * w).sum() / wn
            loss = pl + a.vf * vl - a.ent * ent
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); optimizer.step()
            with torch.no_grad():
                stats['pl'] += pl.item(); stats['vl'] += vl.item(); stats['ent'] += ent.item(); k += 1
                stats['kl'] += (((old_lp_b[:, mb] - lp) * w).sum() / wn).item()
                stats['clipfrac'] += ((((ratio - 1).abs() > a.clip).float() * w).sum() / wn).item()
    policy.eval()
    return {kk: round(vv / max(k, 1), 4) for kk, vv in stats.items()}


@torch.no_grad()
def co_evolve_step(n_cands=12, fights_per=6):
    """Mutate builds from the QD archive, evaluate them under the live RL pilot in Rust, and admit niche winners."""
    parents = [v['parts'] for v in qd_archive.values()] or builds[:NR]
    cands = [mutate_build(parents[int(rng.integers(len(parents)))], rng, steps=1 + int(rng.random() < 0.35)) for _ in range(n_cands)]
    ev = BBEnv(n_cands * fights_per, a.threads or None)
    r_ids = [ev.add_build(b) for b in builds[:NR]]
    c_ids = [ev.add_build(c) for c in cands]
    rows = []
    for ci in range(n_cands):
        for fi in range(fights_per):
            opp = r_ids[int(rng.integers(NR))]
            rows.append([ci * fights_per + fi, c_ids[ci], opp, int(rng.integers(1, 1_000_000)), -1, 0])
    ev.reset(rows)
    eh = torch.zeros(ev.n * 2, a.core, device=dev); done_all = np.zeros(ev.n, bool); wins = np.zeros(n_cands)
    for _ in range(360):
        if done_all.all(): break
        eo = obs_tensors(ev)
        ea, _, _, eh = net.act(eo, eh)
        _, ed, ei = ev.step(ea.view(ev.n, 2, -1).cpu().numpy())
        for idx in np.nonzero(ed & ~done_all)[0]:
            done_all[idx] = True; w = int(ei[idx, 0])
            wins[idx // fights_per] += 1.0 if w == 0 else 0.5 if w < 0 else 0.0
    added = 0
    for ci, cand in enumerate(cands):
        sc = wins[ci] / fights_per; ni = niche_of(cand); prev = qd_archive.get(ni)
        if sc >= 0.45 and (prev is None or sc > prev['score'] + 0.05):
            bid = env.add_build(cand); builds.append(cand); ids.append(bid); build_stats.append(dict(n=1, w=sc))
            qd_archive[ni] = dict(parts=cand, id=bid, score=sc); added += 1; state['coevo_added'] += 1
    return added


refresh_drained_slots()
env.reset([new_fight(i) for i in range(N)])
h = torch.zeros(S, a.core, device=dev); first = torch.ones(S, device=dev)
log = open(os.path.join(run, 'log.jsonl'), 'a'); t_start = time.time()
ep = dict(n=0, len=0.0, cause=np.zeros(4), self_n=0, pool_n=0, pool_w=0.0, exp_n=0, exp_w=0.0, dealt=0.0)

while state['update'] < a.updates:
    u = state['update']; frac = u / max(a.updates, 1)
    # Shaping rewards anneal cleanly to 0.0 so terminal win/loss dominates late training
    shape = max(0.0, 1.0 - frac / max(a.shape_until, 1e-6))
    t0 = time.time(); t_env = 0.0
    B = dict(obs=[], act=[], logp=[], val=[], rew=[], done=[], first=[], lm=[], le=[])
    h0 = h.clone()
    for t in range(T):
        o = obs_tensors()
        lm = torch.from_numpy(learn_main.reshape(S).copy()).to(dev)
        le = torch.from_numpy(learn_exp.reshape(S).copy()).to(dev)
        # Main agent plays on learn_main sides AND as the frozen opponent in exploiter envs
        exp_env_mask = torch.from_numpy(np.repeat(slot_of == -1, 2)).to(dev)
        main_play = lm | (exp_env_mask & ~le)
        act = torch.zeros(S, dims['ACT'], dtype=torch.int8, device=dev)
        logp = torch.zeros(S, device=dev); val = torch.zeros(S, device=dev)
        hm = h * (1.0 - first).unsqueeze(-1); hn = hm.clone()
        mi = main_play.nonzero().squeeze(-1)
        if len(mi): act[mi], logp[mi], val[mi], hn[mi] = net.act(sel(o, mi), hm[mi])
        if use_exp:
            ei = le.nonzero().squeeze(-1)
            if len(ei): act[ei], logp[ei], val[ei], hn[ei] = exp_net.act(sel(o, ei), hm[ei])
        slots = torch.from_numpy(np.repeat(slot_of, 2)).to(dev)
        for j in range(a.opp_slots):
            oi = ((slots == j + 1) & ~lm).nonzero().squeeze(-1)
            if len(oi): act[oi], _, _, hn[oi] = opps[j].act(sel(o, oi), hm[oi])
        B['obs'].append(o); B['act'].append(act); B['logp'].append(logp); B['val'].append(val)
        B['first'].append(first.clone()); B['lm'].append(lm); B['le'].append(le)
        te = time.time(); rew, done, info = env.step(act.view(N, 2, -1).cpu().numpy()); t_env += time.time() - te
        # Zero-sum pickup delta + zero-sum damage delta, annealed to 0.0
        pick_diff = rew[..., 3] - rew[:, ::-1, 3]
        r = rew[..., 0] + shape * (a.w_dmg * (rew[..., 1] - rew[..., 2]) + a.w_pick * pick_diff)
        B['rew'].append(torch.from_numpy(r.reshape(S).copy()).to(dev))
        d = np.repeat(done, 2).astype(np.float32); B['done'].append(torch.from_numpy(d).to(dev))
        h = hn; first = torch.from_numpy(d).to(dev); ep['dealt'] += float(rew[..., 1].sum())
        fin = np.nonzero(done)[0]
        if len(fin):
            for i in fin:
                w = int(info[i, 0]); ep['n'] += 1; ep['len'] += float(info[i, 2]) / 60.0; ep['cause'][int(info[i, 1])] += 1; state['fights'] += 1
                if slot_of[i] == -1:
                    sc = 0.5 if w < 0 else float(w == side_of[i])
                    ep['exp_n'] += 1; ep['exp_w'] += sc; state['exp_n'] += 1; state['exp_w'] += (sc - state['exp_w']) * max(0.02, 1.0 / state['exp_n'])
                elif slot_of[i] == 0:
                    ep['self_n'] += 1
                else:
                    sc = 0.5 if w < 0 else float(w == side_of[i]); ep['pool_n'] += 1; ep['pool_w'] += sc
                    if 0 <= ck_of[i] < len(pool):
                        q = pool[ck_of[i]]; q['n'] += 1; q['p'] += (sc - q['p']) * max(0.02, 1.0 / q['n'])
                        exp_sc = 1.0 / (1.0 + 10 ** ((q['elo'] - state['elo']) / 400.0)); state['elo'] += 8.0 * (sc - exp_sc)
                    bs = build_stats[build_of[i, side_of[i]]]
                    bs['n'] += 1; bs['w'] += (sc - bs['w']) * max(0.02, 1.0 / bs['n'])
            refresh_drained_slots()
            env.reset([new_fight(i) for i in fin])
    with torch.no_grad():
        o = obs_tensors()
        lm = torch.from_numpy(learn_main.reshape(S).copy()).to(dev)
        le = torch.from_numpy(learn_exp.reshape(S).copy()).to(dev)
        last_m = torch.zeros(S, device=dev); last_e = torch.zeros(S, device=dev)
        hm = h * (1.0 - first).unsqueeze(-1)
        mi = lm.nonzero().squeeze(-1)
        if len(mi): _, _, last_m[mi], _ = net.act(sel(o, mi), hm[mi])
        if use_exp:
            ei = le.nonzero().squeeze(-1)
            if len(ei): _, _, last_e[ei], _ = exp_net.act(sel(o, ei), hm[ei])
    t_roll = time.time() - t0
    obs_b = {k: torch.stack([o[k] for o in B['obs']]) for k in B['obs'][0]}
    acts_b = torch.stack(B['act']); old_lp_b = torch.stack(B['logp']); vals_b = torch.stack(B['val'])
    rews_b = torch.stack(B['rew']); dones_b = torch.stack(B['done']); firsts_b = torch.stack(B['first'])
    lm_b = torch.stack(B['lm']).float(); le_b = torch.stack(B['le']).float()
    lr_now = a.lr * (1.0 - 0.9 * frac)
    stats = ppo_update(net, opt, obs_b, h0, firsts_b, acts_b, old_lp_b, vals_b, last_m, rews_b, dones_b, lm_b, 'ret_mean', 'ret_var', lr_now)
    if use_exp:
        ppo_update(exp_net, exp_opt, obs_b, h0, firsts_b, acts_b, old_lp_b, vals_b, last_e, rews_b, dones_b, le_b, 'exp_ret_mean', 'exp_ret_var', a.lr)
        state['exp_u'] += 1
        # Promote strong Exploiter into the League Pool so Main must learn to counter it, then reset Exploiter
        if (state['exp_n'] >= 60 and state['exp_w'] >= 0.65) or state['exp_u'] >= a.exp_reset:
            if state['exp_w'] >= 0.52:
                pool.append(dict(id=state['next_id'], update=u + 1, role='exploiter',
                                 sd={kk: vv.detach().cpu().clone() for kk, vv in exp_net.state_dict().items()},
                                 p=max(0.1, 1.0 - state['exp_w']), n=10, elo=state['elo'] + 50.0))
                state['next_id'] += 1
            exp_net.load_state_dict(net.state_dict())  # warm-start next exploiter from Main with fresh optimizer
            exp_opt = torch.optim.Adam(exp_net.parameters(), lr=a.lr, eps=1e-5)
            state['exp_u'] = 0; state['exp_n'] = 0; state['exp_w'] = 0.0
    if dev.type == 'mps': torch.mps.empty_cache()
    state['update'] = u + 1; state['frames'] += int(lm_b.sum().item()); dt = time.time() - t0
    if (u + 1) % a.snap_every == 0:
        pool.append(dict(id=state['next_id'], update=u + 1, role='main',
                         sd={kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}, p=0.5, n=0, elo=state['elo']))
        state['next_id'] += 1
    while len(pool) > a.pool_max:
        drop = int(np.argmax([q['p'] for q in pool[:-5]]))
        pool.pop(drop)
        ck_of[ck_of == drop] = -1; ck_of[ck_of > drop] -= 1
        opp_ck = [(-1 if c == drop else c - (c > drop)) for c in opp_ck]
    if pool:
        # Mark one slot for clean draining every 5 updates (never swaps mid-fight!)
        for j in range(a.opp_slots):
            if opp_ck[j] < 0: load_slot(j)
            elif (u + 1) % 5 == j % 5: opp_draining[j] = True
        refresh_drained_slots()
    added_now = 0
    if a.co_evolve_every > 0 and (u + 1) % a.co_evolve_every == 0:
        added_now = co_evolve_step()
    row = dict(
        update=u + 1, frames=state['frames'], fights=state['fights'], sps=int(T * S / max(dt, 1e-3)),
        roll_s=round(t_roll, 1), update_s=round(dt - t_roll, 1), env_s=round(t_env, 1),
        elo=round(state['elo'], 1), pool=len(pool), shape=round(shape, 2),
        fight_len=round(ep['len'] / max(ep['n'], 1), 1),
        destroyed=int(ep['cause'][1]), ringout=int(ep['cause'][2]), timeup=int(ep['cause'][3]),
        vs_pool=round(ep['pool_w'] / max(ep['pool_n'], 1), 3),
        exp_wr=round(state['exp_w'], 3) if use_exp else 0.0,
        builds=len(builds), qd_niches=len(qd_archive), coevo_new=added_now,
        dmg_per_fight=round(150 * ep['dealt'] / max(ep['n'], 1), 1),
        **stats, minutes=round((time.time() - t_start) / 60, 1),
    )
    log.write(json.dumps(row) + '\n'); log.flush()
    if (u + 1) % 5 == 0 or u == 0: print(json.dumps(row), flush=True)
    ep = dict(n=0, len=0.0, cause=np.zeros(4), self_n=0, pool_n=0, pool_w=0.0, exp_n=0, exp_w=0.0, dealt=0.0)
    if (u + 1) % a.save_every == 0 or u + 1 == a.updates:
        evolved_builds = builds[NR + a.random_builds:]
        ck = dict(net=net.state_dict(), opt=opt.state_dict(), pool=pool, state=state, dims=dims, cfg=net.cfg, args=vars(a),
                  evolved_builds=evolved_builds,
                  exp_net=exp_net.state_dict() if use_exp else None,
                  exp_opt=exp_opt.state_dict() if use_exp else None)
        torch.save(ck, ck_path + '.tmp'); os.replace(ck_path + '.tmp', ck_path)
print('done', json.dumps(state))
