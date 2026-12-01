"""Legal bot builds, mutations, and Quality-Diversity niche classification for BattleBench 2D.
Follows validateBuild in src/sim.js: 9 by 5 grid, multi-cell parts, 100 cost budget, max 10 specialty parts."""
import math
import numpy as np
from bb_env import PARTS

ID = {p['name']: p['id'] for p in PARTS}
NAME = {p['id']: p['name'] for p in PARTS}
COST = {p['id']: p['cost'] for p in PARTS}
MASS = {p['id']: p['mass'] for p in PARTS}
BUDGET, GX, GY, MAX_SPECIAL = 100, 4, 2, 10
STRUCTURE = ['frame', 'frame', 'armor', 'ballast']
WEAPONS = ['lobber', 'grenade', 'hook', 'flamer', 'glove', 'spike', 'drill']
UTILITY = ['thruster', 'balloon', 'gyro', 'scoop', 'girder', 'icer', 'plate', 'bubble', 'battery', 'battery']
ALL_NON_CORE = [p['name'] for p in PARTS if p['name'] != 'core']
DIRS = {
    'lobber': [-90, -60, -45, -30, -20, 90], 'grenade': [-90, -60, -45, -30, 90],
    'hook': [-30, -20, 0, 0, 180], 'thruster': [0, -90, -45, 180, -135, 90],
    'plate': [0, -45, -90, 180], 'flamer': [0, 0, 0, 180, -30, 30],
    'glove': [0, 0, 0, 180], 'spike': [0, 0, 180, -90],
    'drill': [0, 0, 30, 90, 180], 'scoop': [0, 0, 180], 'leg': [90],
}


def cells_of(t, d):
    """Cells a part fills, as offsets from where it is placed. Mirrors cellsOf in src/sim.js."""
    sh = PARTS[t]['shape']
    if not sh: return [(0, 0)]
    if sh == 'big': return [(0, 0), (1, 0), (0, -1), (1, -1)]
    if sh == 'down': return [(0, 0), (0, 1)]
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    ux, uy = ((1 if c >= 0 else -1), 0) if abs(c) >= abs(s) - 1e-9 else (0, (1 if s > 0 else -1))
    return [(0, 0), (ux, uy)] if sh == 'long' else [(0, 0), ((0, -1) if ux else (1, 0))]


def valid(parts):
    seen = {}
    for i, p in enumerate(parts):
        for ox, oy in cells_of(p[0], p[3]):
            c = (p[1] + ox, p[2] + oy)
            if c in seen or abs(c[0]) > GX or abs(c[1]) > GY: return False
            seen[c] = i
    if sum(p[0] == ID['core'] for p in parts) != 1 or sum(COST[p[0]] for p in parts) > BUDGET: return False
    if sum(1 for p in parts if PARTS[p[0]]['group'] not in ('core', 'structure')) > MAX_SPECIAL: return False
    core = next(p for p in parts if p[0] == ID['core']); reach = set(); stack = [(core[1], core[2])]
    while stack:
        c = stack.pop()
        if c in reach or c not in seen: continue
        reach.add(c); stack += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
    return len(reach) == len(seen)


def normalize_build(raw):
    """Accept either [[id, x, y, dir], ...] or [{'t': 'lobber', 'x': 0, 'y': -1, 'dir': -90}, ...]."""
    out = []
    for p in raw:
        if isinstance(p, dict):
            out.append([ID[p['t']], int(p['x']), int(p['y']), float(p.get('dir', 0))])
        else:
            out.append([int(p[0]), int(p[1]), int(p[2]), float(p[3])])
    return out


def niche_of(parts):
    """Quality-Diversity niche key: (weight class, primary archetype) so co-evolution keeps a diverse zoo."""
    m = sum(MASS[p[0]] for p in parts)
    w_bin = 0 if m < 18 else 1 if m < 30 else 2
    names = {NAME[p[0]] for p in parts}
    if 'balloon' in names: style = 'air'
    elif 'girder' in names or 'icer' in names: style = 'build'
    elif 'drill' in names: style = 'dig'
    elif 'hook' in names: style = 'hook'
    elif 'lobber' in names or 'grenade' in names: style = 'shoot'
    else: style = 'melee'
    return (w_bin, style)


def random_build(rng):
    """A core, movers under it most of the time, then parts grown outward until budget or size limit."""
    for _ in range(200):
        parts, used = [], {}
        def fits(t, x, y, d): return all(abs(x + ox) <= GX and abs(y + oy) <= GY and (x + ox, y + oy) not in used for ox, oy in cells_of(t, d))
        def put(name, x, y, d=0):
            t = ID[name]
            if not fits(t, x, y, d): return False
            for ox, oy in cells_of(t, d): used[(x + ox, y + oy)] = len(parts)
            parts.append([t, x, y, d]); return True
        cost = lambda: sum(COST[p[0]] for p in parts)
        special = lambda: sum(1 for p in parts if PARTS[p[0]]['group'] not in ('core', 'structure'))
        put('core', 0, 0)
        style = rng.random(); half = int(rng.integers(1, 4))
        for x in range(-half, half + 1):
            if x: put('frame' if rng.random() < 0.7 else 'armor', x, 0)
        if style < 0.55:
            for x in range(-half, half + 1):
                if abs(x) == half or rng.random() < 0.5: put('wheel', x, 1)
        elif style < 0.8:
            for x in (-half, half): put('leg', x, 1, 90)
        want = int(rng.integers(5, 16)); n_weap = 0; tries = 0
        while len(parts) < want + 2 * half and tries < 300:
            tries += 1
            keys = list(used.keys()); x, y = keys[int(rng.integers(len(keys)))]
            dx, dy = [(1, 0), (-1, 0), (0, -1), (0, -1), (0, 1)][int(rng.integers(5))]; nx, ny = x + dx, y + dy
            r = rng.random()
            pool = WEAPONS if r < (0.5 if n_weap < 2 else 0.2) else UTILITY if r < 0.8 else STRUCTURE
            name = pool[int(rng.integers(len(pool)))]; t = ID[name]
            if cost() + COST[t] > BUDGET or (pool is not STRUCTURE and special() >= MAX_SPECIAL): continue
            ds = DIRS.get(name, [0]); d = ds[int(rng.integers(len(ds)))]
            if put(name, nx, ny, d): n_weap += name in WEAPONS
        if n_weap and valid(parts): return parts
    raise RuntimeError('could not make a build')


def mutate_build(parts, rng, steps=1):
    """Propose a valid mutated build by adding, removing, swapping, rotating, or shifting parts."""
    cur = [list(p) for p in parts]
    for _ in range(steps):
        for _ in range(80):
            cand = [list(p) for p in cur]
            k = rng.random()
            if k < 0.25 and len(cand) > 4:
                i = int(rng.integers(len(cand)))
                if cand[i][0] != ID['core']: cand.pop(i)
            elif k < 0.60:
                name = ALL_NON_CORE[int(rng.integers(len(ALL_NON_CORE)))]
                t = ID[name]; ds = DIRS.get(name, [0]); d = ds[int(rng.integers(len(ds)))]
                x = int(rng.integers(-GX, GX + 1)); y = int(rng.integers(-GY, GY + 1))
                cand.append([t, x, y, d])
            elif k < 0.80:
                i = int(rng.integers(len(cand)))
                if cand[i][0] != ID['core']:
                    name = ALL_NON_CORE[int(rng.integers(len(ALL_NON_CORE)))]
                    ds = DIRS.get(name, [0]); cand[i][0] = ID[name]; cand[i][3] = ds[int(rng.integers(len(ds)))]
            elif k < 0.90:
                i = int(rng.integers(len(cand)))
                ds = DIRS.get(NAME[cand[i][0]], [0]); cand[i][3] = ds[int(rng.integers(len(ds)))]
            else:
                i = int(rng.integers(len(cand)))
                if cand[i][0] != ID['core']:
                    cand[i][1] += int(rng.integers(-1, 2)); cand[i][2] += int(rng.integers(-1, 2))
            if valid(cand):
                cur = cand; break
    return cur
