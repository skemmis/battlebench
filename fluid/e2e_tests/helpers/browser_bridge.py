"""Subprocess bridges for Node ESM, Playwright Chromium, PIL, build_team.mjs, and team_strip.py.

Cleanly bridges the 3-way split Python/Node runtime without mutating any virtualenv
or leaking temporary files outside pytest's tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
E2E_DIR = THIS_DIR.parent
FLUID_DIR = E2E_DIR.parent
REPO_ROOT = FLUID_DIR.parent
NODE_BRIDGE_PATH = THIS_DIR / "node_bridge.mjs"

NODE_BIN = shutil.which("node") or "/opt/nvm/current/bin/node"
SYS_PYTHON = (
    "/opt/pyenv/shims/python3"
    if Path("/opt/pyenv/shims/python3").exists()
    else (shutil.which("python3") or sys.executable)
)


def run_node_bridge(payload: dict[str, Any], timeout: int = 45) -> dict[str, Any]:
    """Invoke helpers/node_bridge.mjs with JSON stdin and return parsed result dict."""
    proc = subprocess.run(
        [NODE_BIN, str(NODE_BRIDGE_PATH)],
        input=json.dumps(payload),
        cwd=str(FLUID_DIR),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        raise AssertionError(
            f"node_bridge produced no stdout (rc={proc.returncode}). stderr:\n{proc.stderr}"
        )
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"node_bridge returned invalid JSON (rc={proc.returncode}): {exc}\n"
            f"stdout={stdout[:600]}\nstderr={proc.stderr[:600]}"
        ) from exc
    if not parsed.get("ok"):
        raise AssertionError(
            f"node_bridge action '{payload.get('action')}' failed: {parsed.get('error')}\n"
            f"{parsed.get('stack', '')}"
        )
    return parsed["result"]


def run_node_esm(js_code: str, payload: Any = None, timeout: int = 30) -> Any:
    """Execute a small ESM snippet in fluid/ via `node --input-type=module`."""
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", js_code],
        input=json.dumps(payload) if payload is not None else "",
        cwd=str(FLUID_DIR),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node ESM snippet failed (rc={proc.returncode}).\n"
            f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        )
    out = proc.stdout.strip()
    return json.loads(out) if out else None


TRACKED_DIST_HTML = (FLUID_DIR / "dist" / "fluid_team.html").resolve()


def assert_build_team_supports_out() -> Path:
    """Fail fast if fluid/scripts/build_team.mjs does not yet parse --out (protects tracked dist/fluid_team.html)."""
    build_script = FLUID_DIR / "scripts" / "build_team.mjs"
    assert build_script.exists(), f"Missing bundler script: {build_script}"
    src = build_script.read_text(encoding="utf-8")
    assert "--out" in src and ("process.argv" in src or "parseArgs" in src), (
        "fluid/scripts/build_team.mjs does not support the --out CLI flag yet (F16); "
        "refusing to run it to prevent overwriting tracked fluid/dist/fluid_team.html"
    )
    return build_script


def _file_fingerprint(path: Path) -> tuple[bool, str | None]:
    if not path.exists():
        return (False, None)
    return (True, hashlib.sha256(path.read_bytes()).hexdigest())


def run_build_team(
    out_html: Path,
    brain: Path | None = None,
    baseline: Path | None = None,
    extra_args: list[str] | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run `node fluid/scripts/build_team.mjs` writing strictly to out_html (never mutates tracked dist/)."""
    build_script = assert_build_team_supports_out()
    out_resolved = Path(out_html).resolve()
    assert out_resolved != TRACKED_DIST_HTML, (
        f"E2E tests must never write directly to tracked {TRACKED_DIST_HTML}; pass a tmp_path out_html"
    )

    before_fp = _file_fingerprint(TRACKED_DIST_HTML)
    cmd = [NODE_BIN, str(build_script)]
    if brain is not None:
        cmd.extend(["--brain", str(brain)])
    if baseline is not None:
        cmd.extend(["--baseline", str(baseline)])
    cmd.extend(["--out", str(out_html)])
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(
        cmd,
        cwd=str(FLUID_DIR),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    after_fp = _file_fingerprint(TRACKED_DIST_HTML)
    assert after_fp == before_fp, (
        f"build_team.mjs mutated tracked {TRACKED_DIST_HTML} despite --out {out_html}!"
    )
    return proc


def run_team_strip(
    args: list[str],
    cwd: Path | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Run `fluid/scripts/team_strip.py` via system Python (which has Playwright + PIL)."""
    cmd = [SYS_PYTHON, str(FLUID_DIR / "scripts" / "team_strip.py"), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or FLUID_DIR),
        text=True,
        capture_output=True,
        timeout=timeout,
    )


_PLAYWRIGHT_DRIVER = r"""
import io, json, sys, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

req = json.loads(sys.stdin.read())
html_path = Path(req["html_path"]).resolve()
url = html_path.as_uri()
viewport = req.get("viewport", {"width": 1280, "height": 760})
steps = req.get("steps", [])

page_errors = []
console_errors = []
results = []

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport=viewport)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    page.goto(url, wait_until="load", timeout=20000)

    for step in steps:
        op = step["op"]
        if op == "restart":
            page.evaluate(
                "([sz, preset, seed]) => { if (typeof globalThis.__restartTeam !== 'function') throw new Error('__restartTeam missing'); globalThis.__restartTeam(sz, preset, seed); }",
                [step.get("size", 2), step.get("preset", "champ_vs_spec"), step.get("seed", 42)],
            )
            results.append({"op": op, "ok": True})
        elif op == "step_ticks":
            n = int(step["ticks"])
            t0 = time.perf_counter()
            page.evaluate(
                "(n) => { if (typeof globalThis.__stepTeamTick !== 'function') throw new Error('__stepTeamTick missing'); for (let i = 0; i < n; i++) globalThis.__stepTeamTick(); }",
                n,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append({"op": op, "ticks": n, "total_ms": dt_ms, "ms_per_tick": dt_ms / max(1, n)})
        elif op == "get_state":
            st = page.evaluate(
                "() => { if (typeof globalThis.__getTeamState !== 'function') throw new Error('__getTeamState missing'); return globalThis.__getTeamState(); }"
            )
            results.append({"op": op, "state": st})
        elif op == "eval":
            val = page.evaluate(step["expr"])
            results.append({"op": op, "value": val})
        elif op == "dom_text":
            txt = page.evaluate("() => document.body ? document.body.innerText : ''")
            results.append({"op": op, "text": txt})
        elif op == "canvas_check":
            cv = page.locator("#cv")
            raw = cv.screenshot(timeout=15000)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = img.size
            px = list(img.getdata())
            n_px = max(1, len(px))
            mr = sum(c[0] for c in px) / n_px
            mg = sum(c[1] for c in px) / n_px
            mb = sum(c[2] for c in px) / n_px
            vr = sum((c[0] - mr) ** 2 for c in px) / n_px
            vg = sum((c[1] - mg) ** 2 for c in px) / n_px
            vb = sum((c[2] - mb) ** 2 for c in px) / n_px
            std = ((vr + vg + vb) / 3.0) ** 0.5
            red_px = sum(1 for r, g, b in px if r > 200 and g < 90 and b < 90)
            out_png = step.get("save_png")
            if out_png:
                img.save(out_png)
            results.append({
                "op": op,
                "width": w,
                "height": h,
                "std": std,
                "red_pixels": red_px,
                "bytes": len(raw),
            })
        else:
            raise ValueError(f"Unknown browser probe op: {op}")

    browser.close()

print(json.dumps({
    "page_errors": page_errors,
    "console_errors": console_errors,
    "results": results,
}))
"""


def run_playwright_probe(
    html_path: Path,
    steps: list[dict[str, Any]],
    viewport: dict[str, int] | None = None,
    timeout: int = 55,
) -> dict[str, Any]:
    """Run declarative Playwright Chromium probe against a local HTML file."""
    payload = {
        "html_path": str(Path(html_path).resolve()),
        "steps": steps,
        "viewport": viewport or {"width": 1280, "height": 760},
    }
    proc = subprocess.run(
        [SYS_PYTHON, "-c", _PLAYWRIGHT_DRIVER],
        input=json.dumps(payload),
        cwd=str(FLUID_DIR),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Playwright probe failed (rc={proc.returncode}).\n"
            f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        )
    return json.loads(proc.stdout.strip())


_PIL_INSPECT_DRIVER = r"""
import json, sys
from PIL import Image

req = json.loads(sys.stdin.read())
img = Image.open(req["png_path"]).convert("RGB")
w, h = img.size
px = list(img.getdata())
n = max(1, len(px))
mr = sum(c[0] for c in px) / n
mg = sum(c[1] for c in px) / n
mb = sum(c[2] for c in px) / n
std_all = (((sum((c[0]-mr)**2 + (c[1]-mg)**2 + (c[2]-mb)**2 for c in px)) / (3.0 * n)) ** 0.5)
red_px = sum(1 for r, g, b in px if r > 200 and g < 90 and b < 90)

# 4x4 grid tile std inspection
tile_stds = []
tw, th = max(1, w // 4), max(1, h // 4)
for r_i in range(4):
    for c_i in range(4):
        crop = img.crop((c_i * tw, r_i * th, min(w, (c_i + 1) * tw), min(h, (r_i + 1) * th)))
        tpx = list(crop.getdata())
        tn = max(1, len(tpx))
        tmr = sum(c[0] for c in tpx) / tn
        tmg = sum(c[1] for c in tpx) / tn
        tmb = sum(c[2] for c in tpx) / tn
        tstd = (((sum((c[0]-tmr)**2 + (c[1]-tmg)**2 + (c[2]-tmb)**2 for c in tpx)) / (3.0 * tn)) ** 0.5)
        tile_stds.append(round(tstd, 3))

print(json.dumps({
    "width": w,
    "height": h,
    "mode": img.mode,
    "std_rgb": round(std_all, 3),
    "tile_stds_4x4": tile_stds,
    "red_highlight_pixels": red_px,
    "total_pixels": n,
}))
"""


def inspect_png_image(png_path: Path, timeout: int = 20) -> dict[str, Any]:
    """Inspect PNG dimensions, per-tile variance (4x4), and red-box pixels via PIL."""
    proc = subprocess.run(
        [SYS_PYTHON, "-c", _PIL_INSPECT_DRIVER],
        input=json.dumps({"png_path": str(Path(png_path).resolve())}),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"PIL PNG inspection failed for {png_path} (rc={proc.returncode}):\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip())


def create_synthetic_wall_stuck_html(
    out_path: Path,
    stuck_frac: float = 0.95,
    include_red_box: bool = False,
) -> Path:
    """Create a standalone synthetic HTML arena fixture where an agent stays wall-stuck.

    Used by both Tier 2 negative QA tests (proving `team_strip.py --assert-qa` genuinely fails
    on wall-stuck/degenerate matches and draws red highlight boxes) and the harness self-check.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    red_box_js = (
        "ctx.strokeStyle = '#ff1111'; ctx.lineWidth = 6; ctx.strokeRect(40, 40, 90, 90);"
        if include_red_box
        else ""
    )
    html = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Synthetic Wall-Stuck QA Fixture</title></head>
<body style="margin:0;background:#08101c;color:#fff;font-family:monospace;">
<canvas id="cv" width="1280" height="720"></canvas>
<div id="banner"></div>
<script>
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const state = {{
  score: [0, 0],
  t: 0,
  nPerTeam: 2,
  preset: 'champ_vs_spec',
  done: false,
  draw: false,
  wallStuckFrac: {stuck_frac},
  wall_stuck_b: {stuck_frac},
  wall_stuck_r: 0.0,
  ballDisplacement: 0.0,
  agents: [
    {{ id: 0, team: 0, slot: 0, x: 42, y: 42, vx: 0, vy: 0, fuel: 0.9, wallStuck: true, stuck: true, touchWall: 1, wallProx: 0.98 }},
    {{ id: 1, team: 0, slot: 1, x: 45, y: 50, vx: 0, vy: 0, fuel: 0.9, wallStuck: true, stuck: true, touchWall: 1, wallProx: 0.96 }},
    {{ id: 2, team: 1, slot: 0, x: 900, y: 360, vx: 0, vy: 0, fuel: 0.9, wallStuck: false, stuck: false, touchWall: 0, wallProx: 0.0 }},
    {{ id: 3, team: 1, slot: 1, x: 960, y: 420, vx: 0, vy: 0, fuel: 0.9, wallStuck: false, stuck: false, touchWall: 0, wallProx: 0.0 }}
  ],
  orb: {{ x: 640, y: 360, vx: 0, vy: 0 }}
}};

function draw() {{
  ctx.fillStyle = '#0c1b2a';
  ctx.fillRect(0, 0, 1280, 720);
  ctx.strokeStyle = '#335577';
  ctx.lineWidth = 4;
  ctx.strokeRect(30, 30, 1220, 660);
  // Draw ball & agents
  ctx.fillStyle = '#ffd166';
  ctx.beginPath(); ctx.arc(state.orb.x, state.orb.y, 20, 0, Math.PI * 2); ctx.fill();
  for (const ag of state.agents) {{
    ctx.fillStyle = ag.team === 0 ? '#4cc9f0' : '#f72585';
    ctx.beginPath(); ctx.arc(ag.x, ag.y, 16, 0, Math.PI * 2); ctx.fill();
  }}
  {red_box_js}
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '20px monospace';
  ctx.fillText('SYNTHETIC WALL-STUCK t=' + state.t.toFixed(2) + 's', 40, 700);
}}

globalThis.__TEAM_CORTEX = {{ version: 4, arch: 'attn_v4', obs_dim: 76, act_dim: 11, hidden: 96 }};
globalThis.__BASELINE_CORTEX = {{ v: 2, obs_dim: 48, act_dim: 8, hidden: 64 }};
globalThis.__restartTeam = (size, preset, seed) => {{
  state.nPerTeam = size || 2;
  state.preset = preset || 'champ_vs_spec';
  state.t = 0;
  state.done = false;
  state.draw = false;
  draw();
}};
globalThis.__stepTeamTick = () => {{
  state.t += 1.0 / 60.0;
  if (state.t >= 45.0) {{
    state.done = true;
    state.draw = true;
    document.getElementById('banner').textContent = 'DRAW — BOTH LOSE';
  }}
  draw();
}};
globalThis.__getTeamState = () => ({{
  score: [...state.score],
  t: state.t,
  nPerTeam: state.nPerTeam,
  preset: state.preset,
  done: state.done,
  draw: state.draw,
  wall_stuck_b: state.wall_stuck_b,
  wall_stuck_r: state.wall_stuck_r,
  wallStuckFrac: state.wallStuckFrac,
  ballDisplacement: state.ballDisplacement,
  orb: {{ ...state.orb }},
  agents: state.agents.map(a => ({{ ...a }}))
}});
draw();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
