"""Batched BattleBench 2D environment: a thin ctypes layer over the Rust core (core/target/release)."""
import ctypes as C, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ext = {'darwin': 'dylib', 'win32': 'dll'}.get(sys.platform, 'so')
LIB_PATH = os.path.join(HERE, '..', 'core', 'target', 'release', ('' if sys.platform == 'win32' else 'lib') + 'bb2d.' + _ext)
PARTS = json.load(open(os.path.join(HERE, 'parts.json')))
ROSTER = json.load(open(os.path.join(HERE, 'roster.json')))
MAPS = ['island', 'towers', 'cavern', 'ziggurat', 'islets', 'bridge', 'mountain']
REW_NAMES = ['terminal', 'dealt', 'taken', 'pickup']


def _ptr(a, t):
    return a.ctypes.data_as(C.POINTER(t))


class BBEnv:
    """N fights at once. Each fight has two agents; arrays are shaped [N, 2, ...] with side 0 first."""

    def __init__(self, n, threads=None):
        self.lib = lib = C.CDLL(LIB_PATH)
        lib.bb_new.restype = C.c_void_p
        lib.bb_add_build.restype = C.c_int
        for f in (lib.bb_free, lib.bb_reset, lib.bb_step, lib.bb_observe, lib.bb_state, lib.bb_terrain, lib.bb_dims, lib.bb_add_build):
            f.argtypes = None
        d = np.zeros(16, np.int32); lib.bb_dims(_ptr(d, C.c_int))
        (self.G, self.MAXP, self.OWN_F, self.FOE_F, self.MAX_OBJ, self.OBJ_F, self.ACT, self.AIM_BINS,
         self.POW_BINS, self.REW, self.N_PARTS, self.SKIP, self.MAP_C, self.MAP_H, self.MAP_W, self.PRIV) = map(int, d)
        self.n, self.threads = n, threads or os.cpu_count() or 1
        self.h = C.c_void_p(lib.bb_new(C.c_int(n)))
        self.glob = np.zeros((n, 2, self.G), np.float32)
        self.own = np.zeros((n, 2, self.MAXP, self.OWN_F), np.float32); self.own_m = np.zeros((n, 2, self.MAXP), np.uint8)
        self.foe = np.zeros((n, 2, self.MAXP, self.FOE_F), np.float32); self.foe_m = np.zeros((n, 2, self.MAXP), np.uint8)
        self.obj = np.zeros((n, 2, self.MAX_OBJ, self.OBJ_F), np.float32); self.obj_m = np.zeros((n, 2, self.MAX_OBJ), np.uint8)
        self.map = np.zeros((n, 2, self.MAP_C, self.MAP_H, self.MAP_W), np.float32)
        self.priv = np.zeros((n, 2, self.PRIV), np.float32)
        self.rew = np.zeros((n, 2, self.REW), np.float32); self.done = np.zeros(n, np.uint8); self.info = np.zeros((n, 4), np.float32)
        self.builds = []

    def __del__(self):
        if getattr(self, 'h', None): self.lib.bb_free(self.h); self.h = None

    def add_build(self, parts):
        """parts: list of [type id, x, y, direction in degrees]. Returns the build's id."""
        t = np.array([p[0] for p in parts], np.uint8); x = np.array([p[1] for p in parts], np.int8); y = np.array([p[2] for p in parts], np.int8)
        d = np.array([p[3] for p in parts], np.float32)
        self.builds.append([list(p) for p in parts])
        return self.lib.bb_add_build(self.h, _ptr(t, C.c_uint8), _ptr(x, C.c_int8), _ptr(y, C.c_int8), _ptr(d, C.c_float), C.c_int(len(parts)))

    def reset(self, rows):
        """rows: [[env, build A, build B, seed, map (-1 random), no hazards], ...]"""
        cfg = np.ascontiguousarray(np.array(rows, np.int64).reshape(-1, 6))
        self.lib.bb_reset(self.h, _ptr(cfg, C.c_int64), C.c_int(len(cfg)))

    def step(self, actions):
        a = np.ascontiguousarray(actions, np.int8); assert a.shape == (self.n, 2, self.ACT)
        self.lib.bb_step(self.h, _ptr(a, C.c_int8), _ptr(self.rew, C.c_float), _ptr(self.done, C.c_uint8), _ptr(self.info, C.c_float), C.c_int(self.threads))
        return self.rew, self.done, self.info

    def observe(self):
        self.lib.bb_observe(
            self.h, _ptr(self.glob, C.c_float), _ptr(self.own, C.c_float), _ptr(self.own_m, C.c_uint8),
            _ptr(self.foe, C.c_float), _ptr(self.foe_m, C.c_uint8), _ptr(self.obj, C.c_float), _ptr(self.obj_m, C.c_uint8),
            _ptr(self.map, C.c_float), _ptr(self.priv, C.c_float), C.c_int(self.threads),
        )
        return self.glob, self.own, self.own_m, self.foe, self.foe_m, self.obj, self.obj_m, self.map, self.priv

    def state(self, env):
        o = np.zeros(22, np.float64); self.lib.bb_state(self.h, C.c_int(env), _ptr(o, C.c_double)); return o

    def terrain(self, env):
        o = np.zeros(640 * 360, np.uint8); self.lib.bb_terrain(self.h, C.c_int(env), _ptr(o, C.c_uint8)); return o.reshape(360, 640)


def random_actions(rng, n, env):
    a = np.zeros((n, 2, env.ACT), np.int8)
    a[:, :, 0] = rng.integers(0, 3, (n, 2)); a[:, :, 1] = rng.integers(0, 2, (n, 2)); a[:, :, 2] = rng.integers(0, 5, (n, 2))
    per = a[:, :, 3:].reshape(n, 2, env.MAXP, 3)
    per[..., 0] = rng.integers(0, 2, (n, 2, env.MAXP)); per[..., 1] = rng.integers(0, env.AIM_BINS, (n, 2, env.MAXP)); per[..., 2] = rng.integers(0, env.POW_BINS, (n, 2, env.MAXP))
    return a
