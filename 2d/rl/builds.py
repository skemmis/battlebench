"""Random legal builds, so the policy learns to pilot bodies it has never seen (and so later the builder can be searched)."""
import numpy as np
from bb_env import PARTS

ID = {p['name']: p['id'] for p in PARTS}; COST = {p['id']: p['cost'] for p in PARTS}
BUDGET, GX, GY = 100, 3, 2
WEAPONS = ['lobber', 'popcorn', 'grenade', 'glove', 'harpoon', 'toaster', 'miner', 'cutter', 'blower', 'flare', 'drill', 'spike', 'stomp']
UTILITY = ['armor', 'ballast', 'balloon', 'bumper', 'scoop', 'magnet', 'thruster', 'gyro', 'bubble', 'plate', 'anchor', 'blink', 'girder', 'patch', 'frame', 'frame']


def random_build(rng):
    """Movers along the bottom, a core above them, then parts grown outward until the budget or a size limit is reached."""
    for _ in range(100):
        by = int(rng.integers(1, 3)); half = int(rng.integers(1, 4)); mover = ID['wheel' if rng.random() < 0.65 else 'leg']
        cells = {}
        def put(x, y, t, d=0): cells[(x, y)] = [t, x, y, d]
        put(0, by - 1, ID['core'])
        for x in range(-half, half + 1):
            if x: put(x, by - 1, ID['frame'] if rng.random() < 0.7 else ID['armor'])
            if abs(x) == half or rng.random() < 0.5: put(x, by, mover)
        cost = lambda: sum(COST[c[0]] for c in cells.values())
        want = int(rng.integers(8, 22)); n_weap = 0; tries = 0
        while len(cells) < want and tries < 200:
            tries += 1
            keys = list(cells.keys()); x, y = keys[int(rng.integers(len(keys)))]
            if y >= by: continue
            dx, dy = [(1, 0), (-1, 0), (0, -1), (0, -1)][int(rng.integers(4))]; nx, ny = x + dx, y + dy
            if abs(nx) > GX or ny < -GY or ny >= by or (nx, ny) in cells: continue
            pool = WEAPONS if rng.random() < (0.6 if n_weap < 2 else 0.25) else UTILITY
            name = pool[int(rng.integers(len(pool)))]; t = ID[name]
            if cost() + COST[t] > BUDGET: continue
            part = PARTS[t]; d = 0
            if part['dir']:
                if name in ('lobber', 'popcorn', 'grenade', 'flare'): d = [-90, -60, -45, -30][int(rng.integers(4))]
                elif name == 'thruster': d = [0, -90, -45, 180, -135, 90][int(rng.integers(6))]
                elif name == 'plate': d = [0, -45, -90][int(rng.integers(3))]
                else: d = [0, 0, 0, -30, 30, 180][int(rng.integers(6))]
            put(nx, ny, t, d); n_weap += name in WEAPONS
        if n_weap and cost() <= BUDGET: return list(cells.values())
    raise RuntimeError('could not make a build')


def valid(parts):
    seen = {(p[1], p[2]) for p in parts}
    if len(seen) != len(parts) or sum(p[0] == ID['core'] for p in parts) != 1 or sum(COST[p[0]] for p in parts) > BUDGET: return False
    if any(abs(p[1]) > GX or abs(p[2]) > GY for p in parts): return False
    core = next(p for p in parts if p[0] == ID['core']); reach = set(); stack = [(core[1], core[2])]
    while stack:
        c = stack.pop()
        if c in reach or c not in seen: continue
        reach.add(c); stack += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
    return len(reach) == len(parts)
