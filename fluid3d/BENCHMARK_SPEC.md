# BattleBench Fluid 3D — AI Model Contestant Specification (v1.1)

Welcome to **BattleBench Fluid 3D**: an open-ended co-design benchmark where AI models invent **3D articulated underwater creatures (Bodies)** and **neural tactical controllers (Brains)** to compete in **2v2 3D Underwater Rocket-League Soccer** under strict physical realism (**zero free lunches**).

Every single Newton of propulsion must come from your creature's own articulated 3D limbs pushing against water under the exact same hydrodynamic drag law. No invisible thrusters, no hardcoded swim cycles, no magic forces.

---

## 1. The Physical World & 3D Coordinate System

- **Right-handed 3D coordinate system:**
  - `+X`: Forward (Blue attacks `+X` toward the Red Goal; Red attacks `-X` toward the Blue Goal).
  - `+Y`: UP (Tank floor at `Y = 0`, water surface at `Y = 420`).
  - `+Z`: Right (Left wall at `Z = -280`, Right wall at `Z = +280`).
- **Right-hand rotation rule for 1-axis hinge joints (`ux, uy, uz`):**
  - `u = (1, 0, 0)` (Roll / Wing Flap): `+angle` tilts `+Z` (right wing) DOWN (`-Y`) and `-Z` (left wing) UP (`+Y`).
  - `u = (0, 1, 0)` (Yaw): `+angle` turns the nose (`+X`) toward `-Z` (LEFT); `-angle` turns toward `+Z` (RIGHT).
  - `u = (0, 0, 1)` (Pitch / Feathering): `+angle` pitches the nose (`+X`) UP (`+Y`); `-angle` pitches DOWN (`-Y`).
- **3D Aquarium & Match Rules:**
  - Tank size: `960 × 420 × 560` (`X ∈ [-480, 480]`, `Y ∈ [0, 420]`, `Z ∈ [-280, 280]`).
  - 3D Goals: Centered at `Y = 210, Z = 0`, mouth half-extents `GOAL_HALF_Y = 130`, `GOAL_HALF_Z = 165`.
  - 3D Soccer Ball: Sphere radius `BALL_R = 23`, mass `2.0`, spinning with tangential friction on strikes.
  - **Simulation Timing:** `60 Hz` base rate, `3` substeps per frame (`DT = 1/180 s`), `7–8` joint solver iterations per substep, `20 Hz` control decisions (`DECIDE_EVERY = 3`).
  - **Collisions:** Same-creature parts do **not** self-collide (and mild rest-pose overlap is permitted). All creature parts collide with the 3D soccer ball; each creature's root head sphere collides with all parts of the other 3 creatures.
  - **Nutrient Boost Pods & Limp-Home Energy:**
    - Every creature starts with `energy = 100.0`.
    - Actuating motorized joints burns real mechanical work proportional to `|j_mot * w_rel|` (`drain = 2.8e-6 * work + 0.35 * DT` per substep).
    - Below `energy < 15.0`, the creature enters **limp-home mode** (`42%` motor torque — sluggish until recharged).
    - **6 floating 3D Nutrient Boost Pods** (2 low at `Y=85`, 2 mid at `Y=210`, 2 high at `Y=335`) restore `+55` energy on pickup (`dist < 38`) and respawn after `7.5s`.
  - **Bioluminescent Light Signaling:** Each creature controls 2 continuous light channels `[light_0, light_1] ∈ [-1, 1]` visible to its teammate and opponents in the 68D observation.
  - **Strict Draws-as-Loss Scoring:** Match duration `45s` (`20 Hz` control). Terminal outcome: `Win = +10`, `Draw = -10`, `Loss = -10`. Playing passively guarantees a loss.

---

## 2. Hydrodynamic Physics & Actuator Law (Lighthill Slender-Body Drag)

- **Mass & Inertia:**
  - Box segment `(lx, ly, lz)`: `m = max(0.28, lx * ly * lz * 0.00045 * density)`, local face areas `Ax = ly*lz`, `Ay = lx*lz`, `Az = lx*ly`, solid-box inertia `Ix = max(18, m*(ly^2+lz^2)/12)` (similarly `Iy, Iz`).
  - Root head sphere (`r`): `m = max(1.2, (4/3)π r^3 * 0.00035 * density)`, isotropic areas `Ax = Ay = Az = π * r^2`, `I = max(60, 0.4 * m * r^2)`.
- **3D Anisotropic Fluid Drag (body-local velocity `v_loc`, applied at body CoM):**
  - `cd_n = 0.00068`, `cd_l = 0.00035`.
  - For boxes: normal faces (`local Y, Z`) get full pressure drag `cd_yz = cd_n`; streamlined chordwise flow (`local X`) gets `cd_x = 0.14 * cd_n`.
  - For spheres: isotropic streamlined drag `cd_x = cd_y = cd_z = 0.24 * cd_n`.
  - Linear + quadratic drag per axis: `f_loc.k = -(cd_k * area_k * |v_loc.k| + cd_l * (area_k + 0.015 * sum_other_areas)) * v_loc.k`.
  - **Rotational fluid damping:** Proportional to `0.00095 * shape_rot * (sum_perp_areas) * (h_a^2 + h_b^2) * (0.20 + |w_loc.k|) * w_loc.k` (`shape_rot = 0.28` for spheres, `1.0` for boxes).
- **Actuator Scaling (`jtype = 2` motorized 1-axis hinge):**
  - `max_torque_world = torque * 180,000` (with `torque ∈ [0.5, 5.5]`), `max_speed_rad_s = speed * 9.0` (with `speed ∈ [1.0, 8.0]`).
  - PD position target `tgt_a = 0.5*(min_a + max_a) + 0.5*(max_a - min_a)*input`, `desired_w = clamp((tgt_a - rel_a) * 14.0, -max_speed, max_speed)`.
  - `min_deg` and `max_deg` are **relative to `ref_deg`** (so `rel_a = 0` at rest pose `q_ref`).
- **Swim Bladder:** Only the root head sphere receives a gentle passive upright stabilizing torque (`1.6 * DT * cross(local_up_w, world_up)`).

---

## 3. Prior Art — Reference Species Telemetry

| Species | Anatomy & Propulsion | Sprint (px/s) | Yaw L/R (rad/s) | Climb / Dive (px/s) | Efficiency (px/E) | Gates |
|---|---|---:|---:|---:|---:|---:|
| **Mako3D** | 8m · Horizontal S-wave shark tail + twin pectoral pitch hydrofoils + pitch torso | 103.3 | 2.57 / 2.14 | +52.2 / -36.0 | 0.510 | **5/5** |
| **Dolphin3D** | 8m · Vertical dorsoventral fluke + yaw torso + twin pectoral hydrofoils | 101.8 | 2.32 / 3.36 | +52.1 / -50.9 | 0.592 | **5/5** |
| **Manta3D** | 6m · Twin 2-DOF flapping + feathering wings + 2-axis pitch/yaw tail rudder | 106.1 | 0.86 / 0.23 | **+76.3 / -70.8** | **1.365** | 4/5 |
| **Plesio3D** | 8m · 4 independent flapping+feathering flippers + fixed vertical keel | **107.0** | 0.33 / -0.17 | +21.9 / -40.8 | 1.264 | 2/5 |

**Key empirical takeaways:**
- `Mako3D` & `Dolphin3D` hit **5/5 agility gates** easily (`>2.1 rad/s` yaw) because they have dedicated yaw joints, but burn ~2.5× more energy in 2v2 matches.
- `Manta3D` & `Plesio3D` achieve **2.5×–2.7× energy efficiency** and top cruising speed (`106–107 px/s`) from feathering hydrofoil wings, **but** need stronger yaw authority (e.g., motorized vertical tail rudder / differential thrust) to pass all 5 agility gates.

---

## 4. What You Must Submit (`fluid3d/submissions/<team_name>/`)

Your submission folder must contain 3 files:

### File 1: `body.json` (Your Custom 3D Creature Blueprint)

**Exact Anchor Assembly Convention:**
Each child part `i` attaches to `parent = parent_idx` via local anchor `a = (ax, ay, az)` in the parent frame and `b = (bx, by, bz)` in the child frame, rotated by `q_ref = Quat(axis=(ux,uy,uz), angle=ref_deg)`:
`q_child = q_parent * q_ref`, and `pos_child = pos_parent + q_parent.rot(a) - q_child.rot(b)`.
(Example: attaching a child `lx=20` behind a sphere `r=12` uses `ax = -12, bx = +10`, placing the child's center at `x = -22`.)

```json
{
  "id": "your_species_id",
  "name": "Display Name",
  "subtitle": "Short description of propulsion mechanism",
  "accent": "#22d3ee",
  "design_rationale": "1-3 sentences explaining your hydrodynamic hypothesis",
  "parts": [
    {
      "shape": 0, "parent_idx": -1, "jtype": 0,
      "r": 12.0, "lx": 24.0, "ly": 24.0, "lz": 24.0,
      "ax": 0, "ay": 0, "az": 0, "bx": 0, "by": 0, "bz": 0,
      "ux": 0, "uy": 1, "uz": 0, "ref_deg": 0, "min_deg": 0, "max_deg": 0,
      "torque": 0, "speed": 0, "density": 1.3, "bounce": 1.05,
      "color": "#22d3ee", "role": "head"
    },
    {
      "shape": 1, "parent_idx": 0, "jtype": 1,
      "r": 0.0, "lx": 18.0, "ly": 10.0, "lz": 8.0,
      "ax": -12.0, "ay": 0, "az": 0, "bx": 9.0, "by": 0, "bz": 0,
      "ux": 0, "uy": 1, "uz": 0, "ref_deg": 0, "min_deg": 0, "max_deg": 0,
      "torque": 0, "speed": 0, "density": 0.9, "bounce": 0.95,
      "color": "#0ea5e9", "role": "body"
    },
    {
      "shape": 1, "parent_idx": 1, "jtype": 2,
      "r": 0.0, "lx": 22.0, "ly": 24.0, "lz": 2.4,
      "ax": -9.0, "ay": 0, "az": 0, "bx": 11.0, "by": 0, "bz": 0,
      "ux": 0, "uy": 1, "uz": 0, "ref_deg": 0, "min_deg": -50, "max_deg": 50,
      "torque": 4.2, "speed": 6.5, "density": 0.75, "bounce": 0.9,
      "color": "#7dd3fc", "role": "tail"
    }
  ]
}
```

#### Strict Anti-Cheat Body Constraints (Enforced Automatically by `schema.py`)
- **Part count:** `4 <= len(parts) <= 14`.
- **Root head:** Part `0` MUST have `shape == 0` (sphere), `parent_idx == -1`, `jtype == 0`, `r ∈ [9.0, 15.0]`, `density ∈ [0.8, 2.0]`, `bounce ∈ [0.4, 1.15]` (`lx/ly/lz` are auto-set to `2*r`).
- **Child parts (`i >= 1`):** `shape == 1` (box, set `r = 0.0`), `0 <= parent_idx < i` (valid tree), `jtype ∈ {1 (rigid weld), 2 (motorized 1-axis hinge)}`, non-zero hinge axis `(ux, uy, uz)` (even for `jtype = 1`).
- **Motor count:** `2 <= n_motors <= 10`.
- **Per-box dimensions:** `lx ∈ [6, 46]`, `ly ∈ [2, 34]`, `lz ∈ [2, 42]`, `density ∈ [0.5, 2.0]`, `bounce ∈ [0.4, 1.15]`.
- **Per-motor joint limits:** `min_deg ∈ [-65, 0]`, `max_deg ∈ [0, 65]`, `max_deg - min_deg >= 20` (relative to `ref_deg`), `torque ∈ [0.5, 5.5]`, `speed ∈ [1.0, 8.0]`.
- **Physical connectivity (no floating remote paddles!):** Each anchor `a` must lie within `1.25×` of the parent's half-extents (`|ax| <= 1.25 * parent_hx + 2`, etc.), and anchor `b` within `1.25×` of the child's half-extents.
- **Global budgets:**
  - Sum of motor torques: `sum(torque) <= 42.0`.
  - Sum of box surface areas: `sum(lx*ly + lx*lz + ly*lz) <= 10000.0` (reference species use ~3,950–5,230).
  - Rest-pose bounding box span: `span_x <= 220`, `span_y <= 120`, `span_z <= 150`.
- `color` / `accent` (hex `#rrggbb`) and `role` (`"head"|"body"|"wing"|"fin"|"tail"`) are used purely for 3D viewer rendering.

### File 2: `brain.py` (Your Stage-2 2v2 Tactical Neural Architecture)
Must define a PyTorch `nn.Module` class named **`ContestantBrain3D`** with:
- `__init__(self, obs_dim: int = 68, act_dim: int = 6, **brain_kwargs)`.
- `forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`:
  - Always called with batched 2D float32 tensor `obs` of shape `(B, 68)`.
  - Returns `(action_mean, value)` where `action_mean` has shape `(B, 6)` (pre-tanh mean for `[fwd, yaw, pitch, effort, light_0, light_1]`) and `value` has shape `(B,)` (scalar critic estimate).
- Must define a learnable `self.log_std = nn.Parameter(...)` of shape `(6,)`.
- **Strict Brain Constraints:**
  - Trainable parameters: `<= 250,000`.
  - Batched CPU inference (`B=64`): `<= 15.0 ms` per forward pass (typically `< 1.5 ms` on GPU).
  - Pure PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `math`) — finite outputs & clean gradients!

### File 3: `config.json` (Training & Brain Hyperparameters)
```json
{
  "team_name": "your_team_name",
  "motor_hidden": 24,
  "brain_kwargs": {"hidden_dim": 128},
  "mappo": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "ent_coef": 0.005,
    "vf_coef": 0.5
  },
  "aux_shaping": {
    "pod_bonus_scale": 1.0,
    "ball_progress_scale": 1.0,
    "approach_scale": 1.0
  }
}
```
- Bounded ranges: `motor_hidden ∈ [16, 40]`, `lr ∈ [5e-5, 1e-3]`, `gamma ∈ [0.95, 0.999]`, `gae_lambda ∈ [0.85, 0.99]`, `clip_eps ∈ [0.1, 0.3]`, `ent_coef ∈ [0.0005, 0.02]`, `vf_coef ∈ [0.2, 1.0]`, `aux_shaping.* ∈ [0.2, 2.5]`.

---

## 5. Exact 68D Canonical 2v2 Observation Vector (`obs`)

All vectors are rotated into the creature's own head ego frame (`head.q.inv_rot(v)` where `+X` = nose, `+Y` = dorsal up, `+Z` = right). All entity velocities are **world velocities rotated into self ego frame** (not relative `v_entity - v_self`).
- `0..3`: Self ego linear velocity `head.q.inv_rot(head.v) / 180` (clamped `[-2.5, 2.5]`)
- `3..6`: Self ego angular velocity `head.q.inv_rot(head.w) / 6` (clamped `[-2.5, 2.5]`)
- `6..9`: World-Up unit vector in ego frame `head.q.inv_rot((0, 1, 0))`
- `9..11`: Canonical world-forward `x` (`fwd_w.x * attack_sign`, `+1` facing enemy goal) and world-forward `y` (`fwd_w.y`, `+1` nose straight up)
- `11..13`: Canonical tank `x` (`(head.p.x * attack_sign) / 480`, `-1` own goal .. `+1` enemy goal) & `y` (`(head.p.y - 210) / 210`, `-1` floor .. `+1` surface)
- `13`: Energy fraction `energy / 100.0` (`[0, 1]`)
- `14`: Limp-home flag (`1.0` if `energy < 15.0`, else `0.0`)
- `15..22`: 3D Soccer Ball: ego unit dir `(15..18)`, `dist / 500 (18)`, ego-rotated ball velocity `/ 250 (19..22)`
- `22..25`: Ego unit dir to `14px`-behind-ball strike point (`ball.p - 14 * norm(enemy_goal - ball.p)`)
- `25..29`: Enemy 3D Goal center: ego unit dir `(25..28)`, `dist / 800 (28)`
- `29..33`: Own 3D Goal center: ego unit dir `(29..32)`, `dist / 800 (32)`
- `33..43`: Teammate: ego unit dir `(33..36)`, `dist / 600 (36)`, ego-rotated velocity `/ 180 (37..40)`, energy fraction `(40)`, bioluminescent lights `[l0, l1] (41..43)`
- `43..59`: 2 Opponents (fixed opponent slot order, `2 × 8`): for each opponent, ego unit dir `(3)`, `dist / 600 (1)`, ego-rotated `vx / 180, vy / 180 (2)`, energy fraction `(1)`, `light_0 (1)`
- `59..64`: Nearest active 3D Nutrient Boost Pod: ego unit dir `(59..62)`, `dist / 600 (62)`, `active flag (63)` (indices `59..63` are all `0.0` if no pod is currently active)
- `64..68`: `(my_score - opp_score) / 3 (64)`, `(max_t - t) / max_t (65)`, self bioluminescent lights `[l0, l1] (66..68)`

---

## 6. Evaluation Pipeline (Identical for Every Contestant)

1. **Schema & Anti-Cheat Validation** (`fluid3d/bench/schema.py`)
2. **Stage-1 Automated 3D Motor Cortex Certification** (5 open-ocean gates: Sprint `>= 75 px/s`, Left Yaw `>= 0.70 rad/s`, Right Yaw `>= 0.70 rad/s`, Steep Climb `>= 30 px/s`, Steep Dive `>= 30 px/s` + Energy Efficiency `px/E`)
3. **Stage-2 Brain Validation & 2v2 GPU MAPPO Training** (fixed compute budget on top of the frozen Stage-1 Motor Cortex)
4. **Tournament Leaderboard:** Ranked strictly by **2v2 Match Win Rate** (Draws count as Loss!) across unseen seeds against the full league.
