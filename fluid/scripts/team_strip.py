#!/usr/bin/env python3
"""Render a 16-frame (4x4) Visual QA strip from a bundled BattleBench Fluid 2v2 HTML arena.

Examples:
  python3 fluid/scripts/team_strip.py --html fluid/dist/fluid_team.html --mode full --assert-qa
  python3 fluid/scripts/team_strip.py --html fluid/dist/fluid_team.html --mode micro --out fluid/docs/qa/qa_strip_micro.png
  python3 fluid/scripts/team_strip.py --html fluid/dist/fluid_team.html --mode drill --assert-qa --out fluid/docs/qa/qa_strip_drill.png
  python3 fluid/scripts/team_strip.py 2 champ_vs_spec 7 fluid/docs/qa/legacy_compat.png
"""

import argparse
import json
import math
import os
import sys
from io import BytesIO

try:
    from PIL import Image, ImageDraw, ImageFont
    from playwright.sync_api import sync_playwright
except ImportError as exc:
    sys.stderr.write(
        f"ERROR: Missing required dependency ({exc}). "
        "Run with system Python that has Playwright + Pillow installed "
        "(e.g. /opt/pyenv/shims/python3).\n"
    )
    sys.exit(1)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FLUID_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_HTML = os.path.join(FLUID_DIR, "dist", "fluid_team.html")
DEFAULT_QA_DIR = os.path.join(FLUID_DIR, "docs", "qa")

COLS = 4
ROWS = 4
TILE_W = 416
TILE_H = 234
GAP = 8
PAD_X = 12
PAD_TOP = 4
PAD_BOT = 8
HEADER_H = 40
FOOTER_H = 44
SHEET_W = PAD_X * 2 + COLS * TILE_W + (COLS - 1) * GAP  # 1712
SHEET_H = HEADER_H + PAD_TOP + ROWS * TILE_H + (ROWS - 1) * GAP + PAD_BOT + FOOTER_H  # 1056

DRILL_SLICES = (
    (0, "D1:Behind"),
    (1, "D2:WallPin"),
    (2, "D3:Corner"),
    (3, "D4:Moving"),
)
DRILL_TIMES = (0.25, 2.00, 5.50, 14.50)

JS_STEP_TO_TARGET = """([targetT, maxTicks, tracker]) => {
  let ticksRun = 0;
  let stalledTicks = 0;
  let st = globalThis.__getTeamState();
  if (!st || typeof st !== 'object') return { error: 'invalid_state' };
  let lastT = Number(st.t || 0);

  if (tracker.prevOrbX === null && st.orb && typeof st.orb.x === 'number' && typeof st.orb.y === 'number') {
    tracker.prevOrbX = st.orb.x;
    tracker.prevOrbY = st.orb.y;
    tracker.prevScoreSum = (st.score && st.score.length >= 2) ? (Number(st.score[0] || 0) + Number(st.score[1] || 0)) : 0;
  }

  while (ticksRun < maxTicks) {
    if (st.result) break;
    if (Number(st.t || 0) >= targetT - 1e-4) break;
    globalThis.__stepTeamTick();
    ticksRun++;
    tracker.stepCount++;

    if (ticksRun % 3 === 0) {
      st = globalThis.__getTeamState();
      if (!st || typeof st !== 'object') return { error: 'invalid_state' };
      const curT = Number(st.t || 0);
      if (Math.abs(curT - lastT) < 1e-6) {
        stalledTicks += 3;
      } else {
        stalledTicks = 0;
        lastT = curT;
      }

      const scoreSum = (st.score && st.score.length >= 2) ? (Number(st.score[0] || 0) + Number(st.score[1] || 0)) : 0;
      if (st.orb && typeof st.orb.x === 'number' && typeof st.orb.y === 'number') {
        if (tracker.prevOrbX !== null && scoreSum === tracker.prevScoreSum) {
          const d = Math.hypot(st.orb.x - tracker.prevOrbX, st.orb.y - tracker.prevOrbY);
          if (Number.isFinite(d) && d < 250.0) tracker.orbTravel += d;
        }
        tracker.prevOrbX = st.orb.x;
        tracker.prevOrbY = st.orb.y;
        tracker.prevScoreSum = scoreSum;
      }

      const ags = Array.isArray(st.agents) ? st.agents : [];
      if (!st.result && ags.length > 0) {
        for (const ag of ags) {
          tracker.sampleCount++;
          if (typeof ag.fuel === 'number' && ag.fuel < 0.15) tracker.limpCount++;
        }
      }

      if (stalledTicks >= 120) break;
    }
  }

  st = globalThis.__getTeamState();
  if (!st || typeof st !== 'object') return { error: 'invalid_state' };
  const stalled = stalledTicks >= 120;
  return { state: st, tracker, ticksRun, stalled };
}"""


def load_font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def nearest_wall_bevel_dist(
    x: float,
    y: float,
    world_w: float = 1280.0,
    world_h: float = 720.0,
    margin: float = 30.0,
    bevel: float = 110.0,
) -> float:
    inv_sq2 = 1.0 / math.sqrt(2.0)
    return min(
        x - margin,
        (world_w - margin) - x,
        y - margin,
        (world_h - margin) - y,
        ((x - margin) + (y - margin) - bevel) * inv_sq2,
        ((world_w - margin - x) + (y - margin) - bevel) * inv_sq2,
        ((x - margin) + (world_h - margin - y) - bevel) * inv_sq2,
        ((world_w - margin - x) + (world_h - margin - y) - bevel) * inv_sq2,
    )


def is_agent_explicit_wall_stuck(ag: dict) -> bool:
    try:
        vx = float(ag.get("vx", 0.0))
        vy = float(ag.get("vy", 0.0))
        touch_wall = float(ag.get("touchWall", 0.0))
        stuck_consec = float(ag.get("stuckConsec", 0.0))
    except (TypeError, ValueError):
        return False
    spd = math.hypot(vx, vy)
    return (touch_wall > 0.5 and spd < 30.0) or stuck_consec > 0.0


def is_agent_wall_stuck(ag: dict, world_w: float, world_h: float) -> bool:
    if is_agent_explicit_wall_stuck(ag):
        return True
    try:
        x = float(ag.get("x", 0.0))
        y = float(ag.get("y", 0.0))
        vx = float(ag.get("vx", 0.0))
        vy = float(ag.get("vy", 0.0))
    except (TypeError, ValueError):
        return False
    spd = math.hypot(vx, vy)
    if spd < 30.0 and nearest_wall_bevel_dist(x, y, world_w, world_h) < 48.0:
        return True
    return False


def new_tracker() -> dict:
    return {
        "prevOrbX": None,
        "prevOrbY": None,
        "prevScoreSum": 0,
        "orbTravel": 0.0,
        "limpCount": 0,
        "sampleCount": 0,
        "stepCount": 0,
    }


def compute_group_wall_stuck_pct(
    agents: list,
    decision_steps: int,
    frame_stuck: int,
    frame_total: int,
    override_pct: float = 0.0,
    explicit_frame_stuck: int = 0,
) -> float:
    pct_frames = (100.0 * frame_stuck / frame_total) if frame_total > 0 else 0.0
    pct_explicit_frames = (100.0 * explicit_frame_stuck / frame_total) if frame_total > 0 else 0.0
    if not agents:
        return max(pct_frames, override_pct)

    has_stuck_ticks = any("stuckTicks" in ag for ag in agents)
    if has_stuck_ticks:
        total_stuck_ticks = sum(max(0.0, float(ag.get("stuckTicks", 0.0))) for ag in agents)
        denom = max(1, len(agents) * max(1, decision_steps))
        pct_ticks = min(100.0, 100.0 * total_stuck_ticks / denom)
        if total_stuck_ticks == 0.0 and (pct_explicit_frames > 0.0 or pct_frames >= 50.0):
            base = max(pct_explicit_frames, pct_frames if pct_frames >= 50.0 else 0.0)
        else:
            base = pct_ticks
    else:
        base = pct_frames
    return min(100.0, max(base, override_pct))


def extract_override_wall_stuck(st: dict) -> float:
    for key in ("wallStuckPct", "wall_stuck_pct"):
        val = st.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val):
            return max(0.0, float(val))
    return 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render a 16-frame (4x4) Visual QA strip and run telemetry QA checks."
    )
    p.add_argument(
        "--html",
        default=DEFAULT_HTML,
        help="Path to bundled fluid_team.html (default: fluid/dist/fluid_team.html)",
    )
    p.add_argument(
        "--mode",
        choices=("full", "micro", "drill"),
        default="full",
        help="Capture mode: full (45s match, default), micro (7.7s dt=0.5s), drill (4x 1v0 slices)",
    )
    p.add_argument(
        "--out",
        default="",
        help="Output PNG path (default: fluid/docs/qa/team_qa_{mode}_{preset}_s{seed}.png)",
    )
    p.add_argument(
        "--preset",
        default="champ_vs_spec",
        help="Viewer squad/brain preset (default: champ_vs_spec)",
    )
    p.add_argument("--seed", type=int, default=7, help="Deterministic match seed (default: 7)")
    p.add_argument(
        "--size",
        "--n-per-team",
        dest="size",
        type=int,
        default=2,
        help="Agents per team for full/micro modes (default: 2; drill forces 1v0)",
    )
    p.add_argument(
        "--assert-qa",
        action="store_true",
        help="Exit non-zero if wall-stuck, orb-hits, orb-travel, or pageerror checks fail",
    )
    p.add_argument(
        "--max-wall-stuck",
        type=float,
        default=5.0,
        help="Maximum allowed QA agent wall-stuck percentage (default: 5.0)",
    )
    p.add_argument(
        "--min-orb-hits",
        type=int,
        default=1,
        help="Minimum required total orb hits (default: 1)",
    )
    p.add_argument(
        "--min-blue-orb-hits",
        type=int,
        default=1,
        help="Minimum required Blue/QA-team orb hits (default: 1)",
    )
    p.add_argument(
        "--min-orb-travel",
        type=float,
        default=150.0,
        help="Minimum required cumulative orb travel in pixels (default: 150.0)",
    )
    p.add_argument(
        "--json-out",
        default="",
        help="Optional path to dump structured QA telemetry JSON",
    )
    return p


def parse_cli(argv: list):
    parser = build_arg_parser()
    legacy_dt = None

    if argv and not argv[0].startswith("-"):
        # Backward-compatible legacy positional invocation:
        #   team_strip.py <n_per_team> <preset> <seed> <out.png> [dt]
        if any(a.startswith("-") for a in argv):
            parser.error("Cannot mix legacy positional arguments with flag arguments.")
        if len(argv) > 5:
            parser.error("Too many positional arguments. Expected: <n_per_team> <preset> <seed> <out.png> [dt]")
        try:
            n_per_team = int(argv[0])
        except ValueError:
            parser.error(f"Invalid positional argument {argv[0]!r}. Use --help for flag syntax.")
        preset = argv[1] if len(argv) > 1 else "champ_vs_spec"
        try:
            seed = int(argv[2]) if len(argv) > 2 else 7
        except ValueError:
            parser.error(f"Invalid positional seed {argv[2]!r}.")
        out_path = argv[3] if len(argv) > 3 else ""
        if len(argv) > 4:
            try:
                legacy_dt = float(argv[4])
            except ValueError:
                parser.error(f"Invalid positional dt {argv[4]!r}.")
            if not math.isfinite(legacy_dt) or legacy_dt <= 0.0:
                parser.error("Positional dt must be a positive finite number.")

        args = parser.parse_args([])
        args.size = n_per_team
        args.preset = preset
        args.seed = seed
        args.out = out_path
        args.mode = "micro" if legacy_dt is not None else "full"
    else:
        args = parser.parse_args(argv)

    if args.size < 1:
        parser.error("--size must be >= 1")
    if not math.isfinite(args.max_wall_stuck) or args.max_wall_stuck < 0.0:
        parser.error("--max-wall-stuck must be >= 0")
    if args.min_orb_hits < 0:
        parser.error("--min-orb-hits must be >= 0")
    if args.min_blue_orb_hits < 0:
        parser.error("--min-blue-orb-hits must be >= 0")
    if not math.isfinite(args.min_orb_travel) or args.min_orb_travel < 0.0:
        parser.error("--min-orb-travel must be >= 0")

    if not args.out:
        safe_preset = "".join(c if (c.isalnum() or c in "_-") else "_" for c in args.preset)
        args.out = os.path.join(DEFAULT_QA_DIR, f"team_qa_{args.mode}_{safe_preset}_s{args.seed}.png")

    return args, legacy_dt


def validate_html_file(html_path: str) -> str:
    abs_html = os.path.abspath(html_path)
    if not os.path.isfile(abs_html):
        sys.stderr.write(f"ERROR: HTML file not found: {abs_html}\n")
        sys.exit(1)
    try:
        size = os.path.getsize(abs_html)
        if size == 0:
            sys.stderr.write(f"ERROR: HTML file is empty or corrupt: {abs_html}\n")
            sys.exit(1)
        with open(abs_html, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(4096)
        if not head.strip():
            sys.stderr.write(f"ERROR: HTML file is empty or corrupt: {abs_html}\n")
            sys.exit(1)
    except OSError as exc:
        sys.stderr.write(f"ERROR: Unable to read HTML file {abs_html}: {exc}\n")
        sys.exit(1)
    return abs_html


def step_to_target(page, target_t: float, max_ticks: int, tracker: dict):
    res = page.evaluate(JS_STEP_TO_TARGET, [float(target_t), int(max_ticks), tracker])
    if not isinstance(res, dict) or "error" in res or not isinstance(res.get("state"), dict):
        raise RuntimeError(f"Invalid __getTeamState() output while stepping to t={target_t:.2f}s")
    return res["state"], res["tracker"], bool(res.get("stalled", False))


def capture_strip(abs_html: str, args, legacy_dt):
    page_errors = []
    frames = []
    world_w = 1280.0
    world_h = 720.0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 820})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            try:
                page.goto("file://" + abs_html, wait_until="load", timeout=10000)
                page.wait_for_selector("#cv", timeout=5000)
            except Exception as exc:
                raise RuntimeError(f"Failed to load HTML or find #cv canvas: {exc}") from exc

            hook_info = page.evaluate(
                """() => {
                  const cv = document.getElementById('cv');
                  return {
                    hasRestart: typeof globalThis.__restartTeam === 'function',
                    hasStep: typeof globalThis.__stepTeamTick === 'function',
                    hasState: typeof globalThis.__getTeamState === 'function',
                    w: cv ? Number(cv.width || 1280) : 0,
                    h: cv ? Number(cv.height || 720) : 0,
                  };
                }"""
            )
            if not (hook_info.get("hasRestart") and hook_info.get("hasStep") and hook_info.get("hasState")):
                err_hint = f"; pageerrors={page_errors[:2]}" if page_errors else ""
                raise RuntimeError(
                    "Missing required browser QA hooks (__restartTeam/__stepTeamTick/__getTeamState)" + err_hint
                )
            world_w = float(hook_info.get("w") or 1280.0)
            world_h = float(hook_info.get("h") or 720.0)
            cv = page.locator("#cv")

            if args.mode == "drill":
                slice_finals = []
                agg_orb_travel = 0.0
                agg_limp_count = 0
                agg_sample_count = 0
                agg_qa_frame_stuck = 0
                agg_qa_explicit_stuck = 0
                agg_qa_frame_total = 0
                agg_blue_frame_stuck = 0
                agg_blue_explicit_stuck = 0
                agg_blue_frame_total = 0
                clock_stalled = False

                for slice_id, slice_label in DRILL_SLICES:
                    page.evaluate(
                        "([preset, seed, sid]) => globalThis.__restartTeam(1, preset, seed, { mode: 1, scenarioId: sid })",
                        [args.preset, int(args.seed + slice_id), int(slice_id)],
                    )
                    tracker = new_tracker()
                    st = None
                    slice_stalled = False
                    for ts in DRILL_TIMES:
                        st, tracker, stalled = step_to_target(
                            page, ts, 0 if (clock_stalled or slice_stalled) else 1400, tracker
                        )
                        if stalled:
                            slice_stalled = True
                            clock_stalled = True
                        im = Image.open(BytesIO(cv.screenshot())).convert("RGB")
                        agents = st.get("agents") if isinstance(st.get("agents"), list) else []
                        stuck_agents = [ag for ag in agents if is_agent_wall_stuck(ag, world_w, world_h)]
                        qa_ags = [ag for ag in agents if not ag.get("isBaseline")] or agents
                        agg_qa_frame_total += len(qa_ags)
                        agg_qa_frame_stuck += sum(1 for ag in qa_ags if is_agent_wall_stuck(ag, world_w, world_h))
                        agg_qa_explicit_stuck += sum(1 for ag in qa_ags if is_agent_explicit_wall_stuck(ag))
                        blue_ags = [ag for ag in agents if int(ag.get("team", 0)) == 0]
                        agg_blue_frame_total += len(blue_ags)
                        agg_blue_frame_stuck += sum(1 for ag in blue_ags if is_agent_wall_stuck(ag, world_w, world_h))
                        agg_blue_explicit_stuck += sum(1 for ag in blue_ags if is_agent_explicit_wall_stuck(ag))
                        scored_here = bool(st.get("result")) and (st.get("score") or [0, 0])[0] > 0
                        badge = f"{slice_label} t={float(st.get('t', ts)):.1f}s" + (" GOAL" if scored_here else "")
                        frames.append(
                            {
                                "badge": badge,
                                "image": im,
                                "stuck_agents": stuck_agents,
                            }
                        )
                    # Finish slice up to 15.0s or goal completion
                    max_t = float(st.get("maxT", 15.0)) if isinstance(st, dict) else 15.0
                    if clock_stalled or slice_stalled:
                        st_final = st
                    else:
                        st_final, tracker, stalled = step_to_target(page, max_t + 0.15, 160, tracker)
                        if stalled:
                            slice_stalled = True
                            clock_stalled = True
                    agg_orb_travel += float(tracker["orbTravel"])
                    agg_limp_count += int(tracker["limpCount"])
                    agg_sample_count += int(tracker["sampleCount"])
                    slice_finals.append((st_final, tracker))

                goals = 0
                orb_hits = 0
                orb_hits_blue = 0
                orb_hits_red = 0
                shots_b = 0
                blue_stuck_ticks = 0.0
                blue_decision_denom = 0
                qa_stuck_ticks = 0.0
                qa_decision_denom = 0
                qa_has_ticks = False
                override_ws = 0.0
                max_final_t = 0.0

                for st_f, trk in slice_finals:
                    sc = st_f.get("score") or [0, 0]
                    goals += int(sc[0] or 0)
                    sh = st_f.get("shotsOnTarget") or [0, 0]
                    shots_b += int(sh[0] or 0)
                    override_ws = max(override_ws, extract_override_wall_stuck(st_f))
                    ags = st_f.get("agents") if isinstance(st_f.get("agents"), list) else []
                    orb_hits += sum(int(ag.get("orbHits", 0) or 0) for ag in ags)
                    orb_hits_blue += sum(int(ag.get("orbHits", 0) or 0) for ag in ags if int(ag.get("team", 0)) == 0)
                    orb_hits_red += sum(int(ag.get("orbHits", 0) or 0) for ag in ags if int(ag.get("team", 0)) == 1)
                    ft = float(st_f.get("t", 0.0))
                    max_final_t = max(max_final_t, ft)
                    dec_steps = max(1, int(round(ft * 20.0))) if ft > 0.0 else max(1, int(trk["stepCount"]) // 3)
                    blue_ags = [ag for ag in ags if int(ag.get("team", 0)) == 0]
                    qa_ags = [ag for ag in ags if not ag.get("isBaseline")] or ags
                    if any("stuckTicks" in ag for ag in qa_ags):
                        qa_has_ticks = True
                    blue_stuck_ticks += sum(max(0.0, float(ag.get("stuckTicks", 0.0))) for ag in blue_ags)
                    blue_decision_denom += max(1, len(blue_ags)) * dec_steps
                    qa_stuck_ticks += sum(max(0.0, float(ag.get("stuckTicks", 0.0))) for ag in qa_ags)
                    qa_decision_denom += max(1, len(qa_ags)) * dec_steps

                blue_frame_pct = (100.0 * agg_blue_frame_stuck / agg_blue_frame_total) if agg_blue_frame_total else 0.0
                blue_explicit_pct = (100.0 * agg_blue_explicit_stuck / agg_blue_frame_total) if agg_blue_frame_total else 0.0
                qa_frame_pct = (100.0 * agg_qa_frame_stuck / agg_qa_frame_total) if agg_qa_frame_total else 0.0
                qa_explicit_pct = (100.0 * agg_qa_explicit_stuck / agg_qa_frame_total) if agg_qa_frame_total else 0.0
                if qa_has_ticks:
                    ws_b = min(100.0, 100.0 * blue_stuck_ticks / max(1, blue_decision_denom))
                    ws_qa = min(100.0, 100.0 * qa_stuck_ticks / max(1, qa_decision_denom))
                    if blue_stuck_ticks == 0.0 and (blue_explicit_pct > 0.0 or blue_frame_pct >= 50.0):
                        ws_b = max(blue_explicit_pct, blue_frame_pct if blue_frame_pct >= 50.0 else 0.0)
                    if qa_stuck_ticks == 0.0 and (qa_explicit_pct > 0.0 or qa_frame_pct >= 50.0):
                        ws_qa = max(qa_explicit_pct, qa_frame_pct if qa_frame_pct >= 50.0 else 0.0)
                else:
                    ws_b = blue_frame_pct
                    ws_qa = qa_frame_pct
                ws_b = max(ws_b, override_ws)
                ws_qa = max(ws_qa, override_ws)

                telemetry = {
                    "mode": "drill",
                    "preset": args.preset,
                    "seed": args.seed,
                    "size": 1,
                    "result_label": f"DRILL {goals}/4 GOALS",
                    "result_is_draw": False,
                    "score": [goals, 0],
                    "final_t": round(max_final_t, 2),
                    "clock_stalled": bool(clock_stalled),
                    "wall_stuck_blue_pct": round(ws_b, 2),
                    "wall_stuck_red_pct": None,
                    "qa_wall_stuck_pct": round(ws_qa, 2),
                    "orb_hits": int(orb_hits),
                    "orb_hits_blue": int(orb_hits_blue),
                    "orb_hits_red": int(orb_hits_red),
                    "orb_total_travel": round(agg_orb_travel, 1),
                    "spacing_px": None,
                    "shots": [int(shots_b), 0],
                    "limp_pct": round(100.0 * agg_limp_count / max(1, agg_sample_count), 2),
                    "page_errors": page_errors,
                }
            else:
                if legacy_dt is not None:
                    sample_times = [round(0.30 + i * legacy_dt, 2) for i in range(16)]
                elif args.mode == "micro":
                    sample_times = [round(0.20 + i * 0.50, 2) for i in range(16)]
                else:
                    sample_times = [round((0.5 + i * 44.0 / 15.0) * 20.0) / 20.0 for i in range(16)]

                page.evaluate(
                    "([sz, preset, seed]) => globalThis.__restartTeam(sz, preset, seed, {})",
                    [int(args.size), args.preset, int(args.seed)],
                )
                tracker = new_tracker()
                blue_frame_stuck = 0
                blue_explicit_stuck = 0
                blue_frame_total = 0
                red_frame_stuck = 0
                red_explicit_stuck = 0
                red_frame_total = 0
                qa_frame_stuck = 0
                qa_explicit_stuck = 0
                qa_frame_total = 0
                clock_stalled = False

                st = None
                for ts in sample_times:
                    st, tracker, stalled = step_to_target(page, ts, 0 if clock_stalled else 1200, tracker)
                    if stalled:
                        clock_stalled = True
                    im = Image.open(BytesIO(cv.screenshot())).convert("RGB")
                    agents = st.get("agents") if isinstance(st.get("agents"), list) else []
                    stuck_agents = [ag for ag in agents if is_agent_wall_stuck(ag, world_w, world_h)]

                    blue_ags = [ag for ag in agents if int(ag.get("team", 0)) == 0]
                    red_ags = [ag for ag in agents if int(ag.get("team", 0)) == 1]
                    qa_ags = [ag for ag in agents if not ag.get("isBaseline")] or agents

                    blue_frame_total += len(blue_ags)
                    blue_frame_stuck += sum(1 for ag in blue_ags if is_agent_wall_stuck(ag, world_w, world_h))
                    blue_explicit_stuck += sum(1 for ag in blue_ags if is_agent_explicit_wall_stuck(ag))
                    red_frame_total += len(red_ags)
                    red_frame_stuck += sum(1 for ag in red_ags if is_agent_wall_stuck(ag, world_w, world_h))
                    red_explicit_stuck += sum(1 for ag in red_ags if is_agent_explicit_wall_stuck(ag))
                    qa_frame_total += len(qa_ags)
                    qa_frame_stuck += sum(1 for ag in qa_ags if is_agent_wall_stuck(ag, world_w, world_h))
                    qa_explicit_stuck += sum(1 for ag in qa_ags if is_agent_explicit_wall_stuck(ag))

                    shown_t = float(st.get("t", ts))
                    frames.append(
                        {
                            "badge": f"t={shown_t:.1f}s",
                            "image": im,
                            "stuck_agents": stuck_agents,
                        }
                    )

                if args.mode == "full" and legacy_dt is None and not clock_stalled:
                    max_t = float(st.get("maxT", 45.0)) if isinstance(st, dict) else 45.0
                    st, tracker, stalled = step_to_target(page, max_t + 0.15, 400, tracker)
                    if stalled:
                        clock_stalled = True

                sc = st.get("score") or [0, 0]
                sb, sr = int(sc[0] or 0), int(sc[1] or 0)
                final_t = float(st.get("t", 0.0))
                res_obj = st.get("result")
                result_is_draw = False
                if isinstance(res_obj, dict) and "winner" in res_obj:
                    winner = int(res_obj["winner"])
                    if winner == 0:
                        result_label = f"BLUE WIN ({sb}-{sr})"
                    elif winner == 1:
                        result_label = f"RED WIN ({sb}-{sr})"
                    else:
                        result_label = f"DRAW (BOTH LOSE) ({sb}-{sr})"
                        result_is_draw = True
                else:
                    result_label = f"IN PROGRESS ({sb}-{sr} @ {final_t:.1f}s)"

                agents = st.get("agents") if isinstance(st.get("agents"), list) else []
                blue_ags = [ag for ag in agents if int(ag.get("team", 0)) == 0]
                red_ags = [ag for ag in agents if int(ag.get("team", 0)) == 1]
                qa_ags = [ag for ag in agents if not ag.get("isBaseline")] or agents
                dec_steps = max(1, int(round(final_t * 20.0))) if final_t > 0.0 else max(1, int(tracker["stepCount"]) // 3)
                override_ws = extract_override_wall_stuck(st)

                ws_b = compute_group_wall_stuck_pct(
                    blue_ags, dec_steps, blue_frame_stuck, blue_frame_total, override_ws, blue_explicit_stuck
                )
                ws_r = (
                    compute_group_wall_stuck_pct(
                        red_ags, dec_steps, red_frame_stuck, red_frame_total, override_ws, red_explicit_stuck
                    )
                    if red_ags
                    else None
                )
                ws_qa = compute_group_wall_stuck_pct(
                    qa_ags, dec_steps, qa_frame_stuck, qa_frame_total, override_ws, qa_explicit_stuck
                )

                orb_hits = sum(int(ag.get("orbHits", 0) or 0) for ag in agents)
                orb_hits_blue = sum(int(ag.get("orbHits", 0) or 0) for ag in blue_ags)
                orb_hits_red = sum(int(ag.get("orbHits", 0) or 0) for ag in red_ags)
                orb_hits_qa = sum(int(ag.get("orbHits", 0) or 0) for ag in qa_ags)
                sh = st.get("shotsOnTarget") or [0, 0]
                spacing_val = st.get("teammateSpacing")
                spacing_px = round(float(spacing_val), 1) if isinstance(spacing_val, (int, float)) and math.isfinite(spacing_val) else None

                telemetry = {
                    "mode": args.mode,
                    "preset": args.preset,
                    "seed": args.seed,
                    "size": int(args.size),
                    "result_label": result_label,
                    "result_is_draw": result_is_draw,
                    "score": [sb, sr],
                    "final_t": round(final_t, 2),
                    "clock_stalled": bool(clock_stalled),
                    "wall_stuck_blue_pct": round(ws_b, 2),
                    "wall_stuck_red_pct": round(ws_r, 2) if ws_r is not None else None,
                    "qa_wall_stuck_pct": round(ws_qa, 2),
                    "orb_hits": int(orb_hits),
                    "orb_hits_blue": int(orb_hits_blue),
                    "orb_hits_red": int(orb_hits_red),
                    "orb_hits_qa": int(orb_hits_qa),
                    "orb_total_travel": round(float(tracker["orbTravel"]), 1),
                    "spacing_px": spacing_px,
                    "shots": [int(sh[0] or 0), int(sh[1] or 0)],
                    "limp_pct": round(100.0 * int(tracker["limpCount"]) / max(1, int(tracker["sampleCount"])), 2),
                    "page_errors": page_errors,
                }
        finally:
            browser.close()

    return frames, telemetry, world_w, world_h


def evaluate_qa_gate(telemetry: dict, args) -> list:
    reasons = []
    final_t = float(telemetry.get("final_t", 0.0))
    if telemetry.get("clock_stalled") or final_t <= 0.0:
        reasons.append(f"clock_stalled at t={final_t:.2f}s")
    if telemetry["qa_wall_stuck_pct"] > args.max_wall_stuck:
        reasons.append(
            f"wall_stuck_pct={telemetry['qa_wall_stuck_pct']:.2f}% > {args.max_wall_stuck:.2f}%"
        )
    if telemetry["orb_hits"] < args.min_orb_hits:
        reasons.append(
            f"orb_hits={telemetry['orb_hits']} < {args.min_orb_hits}"
        )
    if telemetry.get("orb_hits_blue", 0) < args.min_blue_orb_hits:
        reasons.append(
            f"orb_hits_blue={telemetry.get('orb_hits_blue', 0)} < {args.min_blue_orb_hits} (passive Blue)"
        )
    if telemetry["orb_total_travel"] < args.min_orb_travel:
        reasons.append(
            f"orb_total_travel={telemetry['orb_total_travel']:.1f}px < {args.min_orb_travel:.1f}px"
        )
    if telemetry["page_errors"]:
        reasons.append(f"page_errors={len(telemetry['page_errors'])} ({telemetry['page_errors'][0][:120]})")
    return reasons


def render_sheet(frames: list, telemetry: dict, qa_reasons: list, world_w: float, world_h: float) -> Image.Image:
    sheet = Image.new("RGB", (SHEET_W, SHEET_H), (4, 10, 18))
    draw = ImageDraw.Draw(sheet)

    font_header = load_font(16)
    font_badge = load_font(12)
    font_pill = load_font(10)
    font_footer = load_font(13)

    mode_tag = telemetry["mode"].upper()
    if telemetry["mode"] == "drill":
        title = (
            f"FLUID 1v0 DRILL QA ({telemetry['preset']}) | seed {telemetry['seed']} "
            f"| {telemetry['result_label']}"
        )
    else:
        sz = telemetry["size"]
        title = (
            f"FLUID {sz}v{sz} {mode_tag} QA ({telemetry['preset']}) | seed {telemetry['seed']} "
            f"| {telemetry['result_label']}"
        )
    draw.text((PAD_X, 11), title, fill=(56, 189, 248), font=font_header)

    for idx, frame in enumerate(frames[:16]):
        r, c = divmod(idx, COLS)
        x0 = PAD_X + c * (TILE_W + GAP)
        y0 = HEADER_H + PAD_TOP + r * (TILE_H + GAP)
        tile = frame["image"].resize((TILE_W, TILE_H), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + TILE_W - 1, y0 + TILE_H - 1], outline=(24, 48, 76), width=1)

        stuck_agents = frame["stuck_agents"]
        for ag in stuck_agents:
            wx = float(ag.get("x", 0.0))
            wy = float(ag.get("y", 0.0))
            cx = x0 + (wx / max(1.0, world_w)) * TILE_W
            cy = y0 + (wy / max(1.0, world_h)) * TILE_H
            hx = max(7.0, (46.0 / max(1.0, world_w)) * TILE_W)
            hy = max(7.0, (46.0 / max(1.0, world_h)) * TILE_H)

            bx0 = int(round(max(x0 + 2, min(x0 + TILE_W - 17, cx - hx))))
            by0 = int(round(max(y0 + 2, min(y0 + TILE_H - 17, cy - hy))))
            bx1 = int(round(max(bx0 + 14, min(x0 + TILE_W - 3, cx + hx))))
            by1 = int(round(max(by0 + 14, min(y0 + TILE_H - 3, cy + hy))))

            draw.rectangle([bx0, by0, bx1, by1], outline=(255, 24, 24), width=3)

            pill_w, pill_h = 44, 14
            px0 = max(x0 + 2, min(x0 + TILE_W - pill_w - 2, bx0))
            py0 = by0 - pill_h - 1 if (by0 - pill_h - 1 >= y0 + 2) else min(y0 + TILE_H - pill_h - 2, by1 + 2)
            draw.rectangle([px0, py0, px0 + pill_w, py0 + pill_h], fill=(220, 20, 20))
            draw.text((px0 + 4, py0 + 1), "STUCK", fill=(255, 255, 255), font=font_pill)

        badge_text = frame["badge"]
        if stuck_agents:
            badge_text += " !STUCK"
        bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        bw = (bbox[2] - bbox[0]) + 12
        bh = (bbox[3] - bbox[1]) + 6
        by_badge = y0 + TILE_H - bh - 4
        draw.rectangle([x0 + 4, by_badge, x0 + 4 + bw, by_badge + bh], fill=(4, 10, 18))
        badge_color = (255, 72, 72) if stuck_agents else (224, 242, 254)
        draw.text((x0 + 10, by_badge + 2), badge_text, fill=badge_color, font=font_badge)

    # Bottom telemetry bar
    fy0 = SHEET_H - FOOTER_H
    qa_pass = len(qa_reasons) == 0
    draw.rectangle([0, fy0, SHEET_W, SHEET_H], fill=(8, 18, 32))
    border_col = (30, 58, 95) if qa_pass else (255, 48, 48)
    draw.rectangle([0, fy0, SHEET_W, fy0 + 2], fill=border_col)

    ws_b = telemetry["wall_stuck_blue_pct"]
    ws_r = telemetry["wall_stuck_red_pct"]
    ws_str = f"{ws_b:.1f}% / {ws_r:.1f}%" if ws_r is not None else f"{ws_b:.1f}% / N/A"
    spacing_str = f"{telemetry['spacing_px']:.0f}px" if telemetry["spacing_px"] is not None else "N/A"
    shots = telemetry["shots"]
    qa_tag = "PASS" if qa_pass else "FAIL"

    segments = [
        ("Result: ", (148, 163, 184)),
        (
            telemetry["result_label"],
            (251, 146, 60) if telemetry["result_is_draw"] else (226, 232, 240),
        ),
        (
            f"  |  Wall-Stuck B/R: {ws_str}"
            f"  |  Orb Hits: {telemetry['orb_hits']} ({telemetry['orb_hits_blue']}B/{telemetry['orb_hits_red']}R)"
            f"  |  Orb Travel: {telemetry['orb_total_travel']:.0f}px"
            f"  |  Spacing: {spacing_str}"
            f"  |  Shots: {shots[0]}-{shots[1]}"
            f"  |  Limp: {telemetry['limp_pct']:.1f}%"
            f"  |  QA: ",
            (203, 213, 225),
        ),
        (qa_tag, (74, 222, 128) if qa_pass else (255, 64, 64)),
    ]

    cur_x = PAD_X
    cur_y = fy0 + 14
    for text, color in segments:
        draw.text((cur_x, cur_y), text, fill=color, font=font_footer)
        seg_box = draw.textbbox((0, 0), text, font=font_footer)
        cur_x += seg_box[2] - seg_box[0]

    return sheet


def main(argv=None) -> int:
    args, legacy_dt = parse_cli(sys.argv[1:] if argv is None else argv)
    abs_html = validate_html_file(args.html)

    try:
        frames, telemetry, world_w, world_h = capture_strip(abs_html, args, legacy_dt)
    except Exception as exc:
        sys.stderr.write(f"ERROR: Corrupt or incompatible HTML bundle ({exc})\n")
        return 1

    qa_reasons = evaluate_qa_gate(telemetry, args)
    telemetry["qa_passed"] = len(qa_reasons) == 0
    telemetry["qa_reasons"] = qa_reasons

    try:
        sheet = render_sheet(frames, telemetry, qa_reasons, world_w, world_h)

        out_path = os.path.abspath(args.out)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        sheet.save(out_path)

        if args.json_out:
            json_path = os.path.abspath(args.json_out)
            json_dir = os.path.dirname(json_path)
            if json_dir:
                os.makedirs(json_dir, exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(telemetry, f, indent=2)
    except Exception as exc:
        sys.stderr.write(f"ERROR: Failed to render or write QA output ({exc})\n")
        return 1

    ws_r_str = f"{telemetry['wall_stuck_red_pct']:.1f}%" if telemetry["wall_stuck_red_pct"] is not None else "N/A"
    print(
        f"Saved QA strip: {out_path} {sheet.size} | mode={telemetry['mode']} "
        f"| {telemetry['result_label']} | wall_stuck(B/R/QA)="
        f"{telemetry['wall_stuck_blue_pct']:.2f}%/{ws_r_str}/{telemetry['qa_wall_stuck_pct']:.2f}% "
        f"| orb_hits={telemetry['orb_hits']}({telemetry['orb_hits_blue']}B/{telemetry['orb_hits_red']}R) "
        f"| orb_travel={telemetry['orb_total_travel']:.1f}px "
        f"| limp={telemetry['limp_pct']:.1f}% | qa={'PASS' if telemetry['qa_passed'] else 'FAIL'}"
    )

    if args.assert_qa and not telemetry["qa_passed"]:
        sys.stderr.write(f"QA GATE FAILED: {'; '.join(qa_reasons)}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
