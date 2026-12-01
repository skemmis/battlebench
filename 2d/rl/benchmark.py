"""Model-Build Benchmark & Per-Bot RL Specialization Runner for BattleBench 2D.

Evaluates a folder of candidate bots (designed by different LLMs or humans) fairly:
  1. Loads a pre-trained generalist pilot checkpoint (`--pilot runs/main/latest.pt`).
  2. For each candidate bot JSON, validates its parts against the rules and optionally runs a
     fast per-bot RL specialization burst (`--finetune-updates 60`) against a frozen gauntlet
     so even weird, unconventional designs get a pilot that discovers their mechanics.
  3. Runs a held-out gauntlet evaluation + head-to-head round-robin among all submissions and
     prints a leaderboard + saves results and exported JS pilots.

Usage:
  python benchmark.py --pilot runs/main/latest.pt --bots submissions/ --finetune-updates 60
  python benchmark.py --pilot runs/main/latest.pt --roster  # benchmark the 9 built-in starters
"""
import argparse, base64, glob, json, os, time
import numpy as np, torch
from bb_env import BBEnv, ROSTER, HERE
from builds import normalize_build, valid
from model import Policy

p = argparse.ArgumentParser()
p.add_argument('--pilot', required=True, help='path to generalist checkpoint (latest.pt)')
p.add_argument('--bots', default='', help='directory of candidate bot JSON files ({name, model?, parts})')
p.add_argument('--roster', action='store_true', help='benchmark the built-in starter roster')
p.add_argument('--out', default='benchmark_out', help='output directory for leaderboard and exported pilots')
p.add_argument('--finetune-updates', type=int, default=60, help='RL specialization updates per bot (0 = zero-shot generalist)')
p.add_argument('--envs', type=int, default=64); p.add_argument('--steps', type=int, default=128)
p.add_argument('--lr', type=float, default=1.5e-4); p.add_argument('--eval-fights', type=int, default=14)
p.add_argument('--device', default=''); p.add_argument('--threads', type=int, default=0); p.add_argument('--seed', type=int, default=99)
a = p.parse_args()

dev = torch.device(a.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'))
ck = torch.load(a.pilot, map_location='cpu', weights_only=False)
cfg, dims = ck['cfg'], ck['dims']
os.makedirs(a.out, exist_ok=True)


def make_policy(sd=None):
    pol = Policy(dims, cfg['d'], cfg['layers'], cfg['heads'], cfg['core']).to(dev)
    pol.load_state_dict(sd or ck['net'])
    return pol.eval()


def load_candidates():
    cands = []
    if a.roster or not a.bots:
        for b in ROSTER:
            cands.append(dict(name=b['name'], model='starter', parts=normalize_build(b['parts'])))
    if a.bots:
        for path in sorted(glob.glob(os.path.join(a.bots, '*.json'))):
            raw = json.load(open(path))
            items = raw if isinstance(raw, list) else [raw]
            for item in items:
                parts = normalize_build(item['parts'])
                if not valid(parts):
                    print('SKIP invalid build:', item.get('name', path), flush=True); continue
                cands.append(dict(name=item.get('name', os.path.basename(path)), model=item.get('model', 'unknown'), parts=parts))
    return cands


def obs_tensors(env):
    S = env.n * 2
    g, o, om, f, fm, ob, obm, mp, pv = env.observe()
    t = lambda x, b=False: (torch.from_numpy(x.reshape(S, *x.shape[2:]).copy()).to(dev)).bool() if b else torch.from_numpy(x.reshape(S, *x.shape[2:]).copy()).to(dev)
    return dict(glob=t(g), own=t(o), own_m=t(om, True), foe=t(f), foe_m=t(fm, True), obj=t(ob), obj_m=t(obm, True), map=t(mp), priv=t(pv))


def sel(o, idx): return {k: v[idx] for k, v in o.items()}


def finetune_bot(cand, opp_net, gauntlet_builds, seed_base):
    """Specialize a copy of the generalist pilot on one specific bot against the frozen gauntlet."""
    pol = make_policy()
    if a.finetune_updates <= 0:
        return pol
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr, eps=1e-5)
    rng = np.random.default_rng(seed_base)
    N, T, S = a.envs, a.steps, a.envs * 2
    env = BBEnv(N, a.threads or None)
    my_id = env.add_build(cand['parts'])
    g_ids = [env.add_build(b) for b in gauntlet_builds]
    side_of = np.zeros(N, np.int64); learn = np.zeros((N, 2), bool); sc = [seed_base * 10000]

    def reset_row(i):
        sc[0] += 1; side_of[i] = int(rng.integers(2)); learn[i] = False; learn[i, side_of[i]] = True
        opp_b = g_ids[int(rng.integers(len(g_ids)))]
        b0, b1 = (my_id, opp_b) if side_of[i] == 0 else (opp_b, my_id)
        return [i, b0, b1, sc[0] & 0x7FFFFFFF, -1, 0]

    env.reset([reset_row(i) for i in range(N)])
    h = torch.zeros(S, cfg['core'], device=dev); first = torch.ones(S, device=dev)
    rm, rv = 0.0, 1.0
    for u in range(a.finetune_updates):
        shape = max(0.0, 1.0 - (u / max(a.finetune_updates, 1)) / 0.6) * 0.25
        B = dict(obs=[], act=[], logp=[], val=[], rew=[], done=[], first=[], lm=[])
        h0 = h.clone()
        for _ in range(T):
            o = obs_tensors(env); lm = torch.from_numpy(learn.reshape(S).copy()).to(dev)
            act = torch.zeros(S, dims['ACT'], dtype=torch.int8, device=dev); logp = torch.zeros(S, device=dev); val = torch.zeros(S, device=dev)
            hm = h * (1.0 - first).unsqueeze(-1); hn = hm.clone()
            li = lm.nonzero().squeeze(-1); oi = (~lm).nonzero().squeeze(-1)
            act[li], logp[li], val[li], hn[li] = pol.act(sel(o, li), hm[li])
            act[oi], _, _, hn[oi] = opp_net.act(sel(o, oi), hm[oi])
            B['obs'].append(o); B['act'].append(act); B['logp'].append(logp); B['val'].append(val); B['first'].append(first.clone()); B['lm'].append(lm)
            rew, done, _ = env.step(act.view(N, 2, -1).cpu().numpy())
            pick_diff = rew[..., 3] - rew[:, ::-1, 3]
            r = rew[..., 0] + shape * (0.3 * (rew[..., 1] - rew[..., 2]) + 0.02 * pick_diff)
            B['rew'].append(torch.from_numpy(r.reshape(S).copy()).to(dev))
            d = np.repeat(done, 2).astype(np.float32); B['done'].append(torch.from_numpy(d).to(dev))
            h = hn; first = torch.from_numpy(d).to(dev)
            fin = np.nonzero(done)[0]
            if len(fin): env.reset([reset_row(i) for i in fin])
        with torch.no_grad():
            o = obs_tensors(env); lm = torch.from_numpy(learn.reshape(S).copy()).to(dev); last = torch.zeros(S, device=dev)
            li = lm.nonzero().squeeze(-1); _, _, last[li], _ = pol.act(sel(o, li), (h * (1.0 - first).unsqueeze(-1))[li])
        vals = torch.stack(B['val']) * (rv ** 0.5) + rm; last = last * (rv ** 0.5) + rm
        rews = torch.stack(B['rew']); dones = torch.stack(B['done']); lmask = torch.stack(B['lm']).float(); firsts = torch.stack(B['first'])
        adv = torch.zeros_like(rews); g_ = torch.zeros(S, device=dev)
        for t in reversed(range(T)):
            nv = last if t == T - 1 else vals[t + 1]; nd = 1.0 - dones[t]
            delta = rews[t] + 0.997 * nv * nd - vals[t]; g_ = delta + 0.997 * 0.95 * nd * g_; adv[t] = g_
        ret = adv + vals; m = lmask > 0
        rm += 0.05 * (ret[m].mean().item() - rm); rv += 0.05 * (ret[m].var().item() - rv); sd = max(rv, 1e-4) ** 0.5
        ret_n = (ret - rm) / sd; adv_n = (adv - adv[m].mean()) / (adv[m].std() + 1e-8)
        obs = {k: torch.stack([o[k] for o in B['obs']]) for k in B['obs'][0]}; acts = torch.stack(B['act']); old_lp = torch.stack(B['logp'])
        cols = lmask.sum(0).nonzero().squeeze(-1)
        pol.train()
        for _ in range(3):
            perm = cols[torch.randperm(len(cols), device=dev)]
            for mb in perm.split(32):
                lp, en, v = pol.evaluate({kk: vv[:, mb] for kk, vv in obs.items()}, h0[mb], firsts[:, mb], acts[:, mb])
                w = lmask[:, mb]; wn = w.sum().clamp(min=1.0); ratio = (lp - old_lp[:, mb]).exp(); ad = adv_n[:, mb]
                loss = -(torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad) * w).sum() / wn + 0.5 * (((v - ret_n[:, mb]) ** 2) * w).sum() / wn - 0.008 * (en * w).sum() / wn
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        pol.eval()
    if dev.type == 'mps': torch.mps.empty_cache()
    return pol


@torch.no_grad()
def eval_matchup(pol_a, build_a, pol_b, build_b, n_fights, seed_base):
    """Run n_fights across all 7 maps (swapping sides evenly) and return A's score + breakdown."""
    ev = BBEnv(n_fights, a.threads or None)
    ia, ib = ev.add_build(build_a), ev.add_build(build_b)
    rows = []
    for i in range(n_fights):
        swap = i % 2 == 1
        rows.append([i, ib if swap else ia, ia if swap else ib, seed_base + i, i % 7, 0])
    ev.reset(rows)
    h = torch.zeros(n_fights * 2, cfg['core'], device=dev); done = np.zeros(n_fights, bool)
    side_a = np.array([1 if i % 2 == 1 else 0 for i in range(n_fights)], np.int64)
    is_a = torch.zeros(n_fights * 2, dtype=torch.bool, device=dev)
    for i in range(n_fights): is_a[i * 2 + side_a[i]] = True
    score = 0.0; by_cause = [0, 0, 0, 0]; total_t = 0.0
    for _ in range(560):
        if done.all(): break
        o = obs_tensors(ev); act = torch.zeros(n_fights * 2, dims['ACT'], dtype=torch.int8, device=dev); hn = h.clone()
        ai = is_a.nonzero().squeeze(-1); bi = (~is_a).nonzero().squeeze(-1)
        act[ai], _, _, hn[ai] = pol_a.act(sel(o, ai), h[ai])
        act[bi], _, _, hn[bi] = pol_b.act(sel(o, bi), h[bi])
        h = hn
        _, d, info = ev.step(act.view(n_fights, 2, -1).cpu().numpy())
        for i in np.nonzero(d & ~done)[0]:
            done[i] = True; w = int(info[i, 0]); total_t += float(info[i, 2]) / 60.0
            if w < 0: score += 0.5
            elif w == side_a[i]: score += 1.0; by_cause[int(info[i, 1])] += 1
    return score / n_fights, dict(destroyed=by_cause[1], ringout=by_cause[2], timeup=by_cause[3], avg_s=round(total_t / n_fights, 1))


def export_pilot(pol, path, name):
    sd = pol.state_dict(); out = {}
    ren = {'gru.weight_ih': 'gru_ih.weight', 'gru.bias_ih': 'gru_ih.bias', 'gru.weight_hh': 'gru_hh.weight', 'gru.bias_hh': 'gru_hh.bias'}
    skip = {'aimed', 'powered', 'gated', 'is_leg', 'is_gyro'}
    for k, v in sd.items():
        if k in skip or k.startswith('priv_in.') or k.startswith('value.'): continue
        out[ren.get(k, k)] = dict(shape=list(v.shape), b64=base64.b64encode(v.detach().cpu().float().numpy().tobytes()).decode())
    json.dump(dict(name=name, cfg=cfg, update=a.finetune_updates, frames=0, tensors=out), open(path, 'w'))


def main():
    t0 = time.time()
    cands = load_candidates()
    gauntlet_builds = [normalize_build(b['parts']) for b in ROSTER]
    base_pol = make_policy()
    print(f'Benchmarking {len(cands)} bots on {dev} (finetune_updates={a.finetune_updates}, eval_fights={a.eval_fights}/opponent)', flush=True)
    pilots = []
    rows = []
    for idx, c in enumerate(cands):
        tc = time.time()
        pol = finetune_bot(c, base_pol, gauntlet_builds, a.seed + idx * 31)
        pilots.append(pol)
        export_pilot(pol, os.path.join(a.out, f'{c["name"]}.pilot.json'), c['name'])
        scores = []; causes = dict(destroyed=0, ringout=0, timeup=0)
        for gi, gb in enumerate(gauntlet_builds):
            sc, br = eval_matchup(pol, c['parts'], base_pol, gb, a.eval_fights, 50000 + gi * 100)
            scores.append(sc)
            for k in causes: causes[k] += br[k]
        g_wr = float(np.mean(scores))
        rows.append(dict(name=c['name'], model=c['model'], gauntlet_wr=round(g_wr, 3), causes=causes, sec=round(time.time() - tc, 1)))
        print(f"  {c['name']:14s} ({c['model']:10s}) gauntlet={100*g_wr:5.1f}%  {causes}  ({time.time()-tc:.1f}s)", flush=True)

    # Head-to-head round-robin among all candidate bots
    h2h = np.zeros((len(cands), len(cands)))
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            sc, _ = eval_matchup(pilots[i], cands[i]['parts'], pilots[j], cands[j]['parts'], a.eval_fights, 80000 + i * 97 + j)
            h2h[i, j] = sc; h2h[j, i] = 1.0 - sc
    for i, r in enumerate(rows):
        r['h2h_wr'] = round(float(h2h[i].sum() / max(1, len(cands) - 1)), 3) if len(cands) > 1 else r['gauntlet_wr']
        r['combined'] = round(0.5 * (r['gauntlet_wr'] + r['h2h_wr']), 3)
    rows.sort(key=lambda r: r['combined'], reverse=True)
    json.dump(dict(leaderboard=rows, h2h=h2h.tolist(), elapsed_s=round(time.time() - t0, 1)), open(os.path.join(a.out, 'leaderboard.json'), 'w'), indent=2)
    print('\n=== LEADERBOARD ===')
    for rank, r in enumerate(rows, 1):
        print(f"{rank:2d}. {r['name']:14s} ({r['model']:10s}) combined={100*r['combined']:5.1f}% | gauntlet={100*r['gauntlet_wr']:5.1f}% | h2h={100*r['h2h_wr']:5.1f}%")


if __name__ == '__main__':
    main()
