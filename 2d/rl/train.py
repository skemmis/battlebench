"""Self-play league training for BattleBench 2D (recurrent PPO).

  python train.py --name main --envs 512 --updates 2000

One learner pilots every build. Half its fights are against itself, half against past versions of itself drawn
from a growing pool, favouring the ones it still loses to (prioritised fictitious self-play). Bodies, maps and
hazards are randomised every fight. Checkpoints and a JSON-lines log go to rl/runs/<name>/; --resume continues."""
import argparse, json, os, time
import numpy as np, torch
from bb_env import BBEnv, ROSTER, HERE
from builds import random_build
from model import Policy

p = argparse.ArgumentParser()
p.add_argument('--name', default='main'); p.add_argument('--envs', type=int, default=256); p.add_argument('--steps', type=int, default=64)
p.add_argument('--updates', type=int, default=1000); p.add_argument('--epochs', type=int, default=3); p.add_argument('--mb-seqs', type=int, default=32, help='fights-sides per gradient step; memory use scales with this times --steps')
p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--gamma', type=float, default=0.997); p.add_argument('--lam', type=float, default=0.95)
p.add_argument('--clip', type=float, default=0.2); p.add_argument('--ent', type=float, default=0.01); p.add_argument('--vf', type=float, default=0.5)
p.add_argument('--random-builds', type=int, default=120); p.add_argument('--self-frac', type=float, default=0.5); p.add_argument('--opp-slots', type=int, default=3)
p.add_argument('--snap-every', type=int, default=20); p.add_argument('--pool-max', type=int, default=60); p.add_argument('--save-every', type=int, default=10)
p.add_argument('--w-dmg', type=float, default=0.5); p.add_argument('--w-pick', type=float, default=0.03); p.add_argument('--shape-until', type=float, default=0.7)
p.add_argument('--d', type=int, default=128); p.add_argument('--layers', type=int, default=3); p.add_argument('--core', type=int, default=256)
p.add_argument('--device', default=''); p.add_argument('--threads', type=int, default=0); p.add_argument('--resume', action='store_true'); p.add_argument('--seed', type=int, default=1)
a = p.parse_args()

dev = torch.device(a.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'))
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
run = os.path.join(HERE, 'runs', a.name); os.makedirs(run, exist_ok=True)
N, T, S = a.envs, a.steps, a.envs * 2
env = BBEnv(N, a.threads or None)
dims = {k: getattr(env, k) for k in ('G', 'MAXP', 'OWN_F', 'FOE_F', 'MAX_OBJ', 'OBJ_F', 'ACT', 'AIM_BINS', 'POW_BINS')}
build_rng = np.random.default_rng(12345)  # the same bodies every run, so checkpoints and resumes line up
builds = [b['parts'] for b in ROSTER] + [random_build(build_rng) for _ in range(a.random_builds)]
ids = [env.add_build(b) for b in builds]; NB = len(ids); NR = len(ROSTER)

net = Policy(dims, a.d, a.layers, 4, a.core).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
opps = [Policy(dims, a.d, a.layers, 4, a.core).to(dev).eval() for _ in range(a.opp_slots)]; opp_ck = [-1] * a.opp_slots
pool = []  # {'id', 'update', 'sd', 'p' (learner's win rate against it, running), 'n', 'elo'}
state = dict(update=0, frames=0, elo=1000.0, ret_mean=0.0, ret_var=1.0, fights=0, next_id=0)
ck_path = os.path.join(run, 'latest.pt')
if a.resume and os.path.exists(ck_path):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); pool = ck['pool']; state = ck['state']
    print('resumed at update', state['update'], 'with', len(pool), 'past versions in the pool', flush=True)


def pfsp_pick():
    w = np.array([(1.0 - q['p']) ** 2 + 0.05 for q in pool]); return int(rng.choice(len(pool), p=w / w.sum()))


def load_slot(j):
    k = pfsp_pick(); opps[j].load_state_dict(pool[k]['sd']); opp_ck[j] = k


# Per fight: which opponent slot (0 = the learner itself on both sides), and which side the learner is on.
slot_of = np.zeros(N, np.int64); side_of = np.zeros(N, np.int64); build_of = np.zeros((N, 2), np.int64); ck_of = np.full(N, -1)
learn = np.ones((N, 2), bool); seed_counter = [a.seed * 1_000_003 + state['fights']]


def new_fight(i):
    seed_counter[0] += 1
    use_pool = bool(pool) and rng.random() > a.self_frac
    slot_of[i] = 1 + rng.integers(a.opp_slots) if use_pool else 0; side_of[i] = rng.integers(2)
    ck_of[i] = opp_ck[slot_of[i] - 1] if use_pool else -1
    learn[i] = True
    if use_pool: learn[i, 1 - side_of[i]] = False
    # Roster bodies half the time, random bodies otherwise.
    for s in range(2): build_of[i, s] = rng.integers(NR) if rng.random() < 0.5 else NR + rng.integers(NB - NR)
    return [i, ids[build_of[i, 0]], ids[build_of[i, 1]], seed_counter[0] & 0x7FFFFFFF, -1, 0]


def obs_tensors():
    g, o, om, f, fm, ob, obm = env.observe()
    t = lambda x, b=False: (torch.from_numpy(x.reshape(S, *x.shape[2:]).copy()).to(dev)).bool() if b else torch.from_numpy(x.reshape(S, *x.shape[2:]).copy()).to(dev)
    return dict(glob=t(g), own=t(o), own_m=t(om, True), foe=t(f), foe_m=t(fm, True), obj=t(ob), obj_m=t(obm, True))


def sel(o, idx): return {k: v[idx] for k, v in o.items()}


for j in range(a.opp_slots):
    if pool: load_slot(j)
env.reset([new_fight(i) for i in range(N)])
h = torch.zeros(S, a.core, device=dev); first = torch.ones(S, device=dev)
buf = None; log = open(os.path.join(run, 'log.jsonl'), 'a'); t_start = time.time()
ep = dict(n=0, len=0.0, cause=np.zeros(4), self_n=0, pool_n=0, pool_w=0.0, roster_w=np.zeros(NR), roster_n=np.zeros(NR), dealt=0.0)

while state['update'] < a.updates:
    u = state['update']; frac = u / max(a.updates, 1)
    shape = max(0.0, 1.0 - frac / a.shape_until) * 0.8 + 0.2  # shaping rewards fade to a fifth of their starting weight
    t0 = time.time(); t_env = 0.0
    B = dict(obs=[], act=[], logp=[], val=[], rew=[], done=[], first=[], learn=[]); h0 = h.clone()
    for t in range(T):
        o = obs_tensors(); lm = torch.from_numpy(learn.reshape(S).copy()).to(dev)
        act = torch.zeros(S, dims['ACT'], dtype=torch.int8, device=dev); logp = torch.zeros(S, device=dev); val = torch.zeros(S, device=dev)
        hm = h * (1.0 - first).unsqueeze(-1); hn = hm.clone()
        li = lm.nonzero().squeeze(-1)
        act[li], logp[li], val[li], hn[li] = net.act(sel(o, li), hm[li])
        slots = torch.from_numpy(np.repeat(slot_of, 2)).to(dev)
        for j in range(a.opp_slots):
            oi = ((slots == j + 1) & ~lm).nonzero().squeeze(-1)
            if len(oi): act[oi], _, _, hn[oi] = opps[j].act(sel(o, oi), hm[oi])
        B['obs'].append(o); B['act'].append(act); B['logp'].append(logp); B['val'].append(val); B['first'].append(first.clone()); B['learn'].append(lm)
        te = time.time(); rew, done, info = env.step(act.view(N, 2, -1).cpu().numpy()); t_env += time.time() - te
        r = rew[..., 0] + shape * (a.w_dmg * (rew[..., 1] - rew[..., 2]) + a.w_pick * rew[..., 3])
        B['rew'].append(torch.from_numpy(r.reshape(S).copy()).to(dev)); d = np.repeat(done, 2).astype(np.float32); B['done'].append(torch.from_numpy(d).to(dev))
        h = hn; first = torch.from_numpy(d).to(dev); ep['dealt'] += float(rew[..., 1].sum())
        fin = np.nonzero(done)[0]
        if len(fin):
            for i in fin:
                w = int(info[i, 0]); ep['n'] += 1; ep['len'] += float(info[i, 2]) / 60.0; ep['cause'][int(info[i, 1])] += 1; state['fights'] += 1
                if slot_of[i] == 0: ep['self_n'] += 1
                else:
                    sc = 0.5 if w < 0 else float(w == side_of[i]); ep['pool_n'] += 1; ep['pool_w'] += sc
                    if 0 <= ck_of[i] < len(pool):
                        q = pool[ck_of[i]]; q['n'] += 1; q['p'] += (sc - q['p']) * max(0.02, 1.0 / q['n'])
                        exp = 1.0 / (1.0 + 10 ** ((q['elo'] - state['elo']) / 400.0)); state['elo'] += 8.0 * (sc - exp)
                    b = build_of[i, side_of[i]]
                    if b < NR: ep['roster_n'][b] += 1; ep['roster_w'][b] += sc
            env.reset([new_fight(i) for i in fin])
    with torch.no_grad():
        o = obs_tensors(); lm = torch.from_numpy(learn.reshape(S).copy()).to(dev); last = torch.zeros(S, device=dev); li = lm.nonzero().squeeze(-1)
        _, _, last[li], _ = net.act(sel(o, li), (h * (1.0 - first).unsqueeze(-1))[li])
    t_roll = time.time() - t0
    val = torch.stack(B['val']); rew = torch.stack(B['rew']); done = torch.stack(B['done']); lmask = torch.stack(B['learn']).float(); firsts = torch.stack(B['first'])
    sd = state['ret_var'] ** 0.5; vals = val * sd + state['ret_mean']; last = last * sd + state['ret_mean']  # the value head works in normalised returns
    adv = torch.zeros_like(rew); g = torch.zeros(S, device=dev)
    for t in reversed(range(T)):
        nv = last if t == T - 1 else vals[t + 1]; nd = 1.0 - done[t]
        delta = rew[t] + a.gamma * nv * nd - vals[t]; g = delta + a.gamma * a.lam * nd * g; adv[t] = g
    ret = adv + vals; m = lmask > 0
    rm, rv = ret[m].mean().item(), ret[m].var().item()
    state['ret_mean'] += 0.05 * (rm - state['ret_mean']); state['ret_var'] += 0.05 * (rv - state['ret_var']); sd = max(state['ret_var'], 1e-4) ** 0.5
    ret_n = (ret - state['ret_mean']) / sd; adv_n = (adv - adv[m].mean()) / (adv[m].std() + 1e-8)
    obs = {k: torch.stack([o[k] for o in B['obs']]) for k in B['obs'][0]}; acts = torch.stack(B['act']); old_logp = torch.stack(B['logp'])
    cols = lmask.sum(0).nonzero().squeeze(-1); stats = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, clipfrac=0.0); k = 0
    lr = a.lr * (1.0 - 0.9 * frac)
    for gq in opt.param_groups: gq['lr'] = lr
    net.train()
    for e in range(a.epochs):
        perm = cols[torch.randperm(len(cols), device=dev)]
        for mb in perm.split(a.mb_seqs):
            lp, en, v = net.evaluate({kk: vv[:, mb] for kk, vv in obs.items()}, h0[mb], firsts[:, mb], acts[:, mb])
            w = lmask[:, mb]; wn = w.sum().clamp(min=1.0); ratio = (lp - old_logp[:, mb]).exp(); ad = adv_n[:, mb]
            pl = -(torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad) * w).sum() / wn
            vl = (((v - ret_n[:, mb]) ** 2) * w).sum() / wn; ent = (en * w).sum() / wn
            loss = pl + a.vf * vl - a.ent * ent
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            with torch.no_grad():
                stats['pl'] += pl.item(); stats['vl'] += vl.item(); stats['ent'] += ent.item(); k += 1
                stats['kl'] += (((old_logp[:, mb] - lp) * w).sum() / wn).item(); stats['clipfrac'] += ((((ratio - 1).abs() > a.clip).float() * w).sum() / wn).item()
    net.eval()
    if dev.type == 'mps': torch.mps.empty_cache()
    state['update'] = u + 1; state['frames'] += int(lmask.sum().item()); dt = time.time() - t0
    if (u + 1) % a.snap_every == 0:
        pool.append(dict(id=state['next_id'], update=u + 1, sd={kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}, p=0.5, n=0, elo=state['elo'])); state['next_id'] += 1
        if len(pool) > a.pool_max:  # drop the past version the learner beats most easily, but never the newest ones
            drop = int(np.argmax([q['p'] for q in pool[:-5]])); pool.pop(drop); ck_of[ck_of == drop] = -1; ck_of[ck_of > drop] -= 1
            opp_ck = [(-1 if c == drop else c - (c > drop)) for c in opp_ck]
    if pool:
        for j in range(a.opp_slots):
            if opp_ck[j] < 0 or (u + 1) % 5 == j % 5: load_slot(j)
    row = dict(update=u + 1, frames=state['frames'], fights=state['fights'], sps=int(T * S / dt), roll_s=round(t_roll, 1), update_s=round(dt - t_roll, 1), env_s=round(t_env, 1), elo=round(state['elo'], 1), pool=len(pool), shape=round(shape, 2),
               fight_len=round(ep['len'] / max(ep['n'], 1), 1), destroyed=int(ep['cause'][1]), ringout=int(ep['cause'][2]), timeup=int(ep['cause'][3]),
               vs_pool=round(ep['pool_w'] / max(ep['pool_n'], 1), 3), dmg_per_fight=round(100 * ep['dealt'] / max(ep['n'], 1), 1),
               **{kk: round(vv / max(k, 1), 4) for kk, vv in stats.items()}, minutes=round((time.time() - t_start) / 60, 1))
    log.write(json.dumps(row) + '\n'); log.flush()
    if (u + 1) % 5 == 0 or u == 0: print(json.dumps(row), flush=True)
    ep = dict(n=0, len=0.0, cause=np.zeros(4), self_n=0, pool_n=0, pool_w=0.0, roster_w=np.zeros(NR), roster_n=np.zeros(NR), dealt=0.0)
    if (u + 1) % a.save_every == 0 or u + 1 == a.updates:
        ck = dict(net=net.state_dict(), opt=opt.state_dict(), pool=pool, state=state, dims=dims, cfg=net.cfg, args=vars(a))
        torch.save(ck, ck_path + '.tmp'); os.replace(ck_path + '.tmp', ck_path)
print('done', json.dumps(state))
