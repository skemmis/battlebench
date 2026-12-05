#!/usr/bin/env python3
"""Render a dense 16-frame (4x4) visual QA strip from dist/fluid_team.html.
Usage: python3 scripts/team_strip.py <n_per_team> <preset> <seed> <out.png> [dt=0.85]
"""
import sys, os
from io import BytesIO
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

n_per_team = int(sys.argv[1]) if len(sys.argv) > 1 else 3
preset = sys.argv[2] if len(sys.argv) > 2 else "mixed"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
out_path = sys.argv[4] if len(sys.argv) > 4 else "/tmp/team_qa.png"
dt_step = float(sys.argv[5]) if len(sys.argv) > 5 else 0.85

html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dist", "fluid_team.html"))
sample_times = [round(0.3 + i * dt_step, 2) for i in range(16)]

frames = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 760})
    page.goto("file://" + html_path)
    page.wait_for_selector("#cv")
    page.evaluate(f"() => globalThis.__restartTeam({n_per_team}, '{preset}', {seed})")

    cv = page.locator("#cv")
    cur_tick = 0
    for ts in sample_times:
        target_tick = int(round(ts * 60))
        page.evaluate(f"() => {{ for (let t = {cur_tick}; t < {target_tick}; t++) globalThis.__stepTeamTick(); }}")
        cur_tick = target_tick
        im = Image.open(BytesIO(cv.screenshot())).convert("RGB")
        frames.append((ts, im))
    st = page.evaluate("() => globalThis.__getTeamState()")
    browser.close()

cols, rows = 4, 4
tw, th = 420, 236
sheet = Image.new("RGB", (cols * tw + 20, rows * th + 44), (4, 10, 18))
draw = ImageDraw.Draw(sheet)
draw.text((12, 10), f"FLUID {n_per_team}v{n_per_team} FUEL & LIGHTS QA ({preset}) | seed {seed} | final {st['score'][0]}-{st['score'][1]}", fill=(56, 189, 248))
for idx, (ts, im) in enumerate(frames):
    r, c = divmod(idx, cols)
    tile = im.resize((tw - 6, th - 6), Image.Resampling.LANCZOS)
    x0, y0 = 10 + c * tw, 36 + r * th
    sheet.paste(tile, (x0, y0))
    draw.rectangle([x0 + 4, y0 + 4, x0 + 62, y0 + 22], fill=(4, 10, 18))
    draw.text((x0 + 8, y0 + 6), f"t={ts:.1f}s", fill=(224, 242, 254))

sheet.save(out_path)
print("Saved Team QA strip:", out_path, sheet.size, "score:", st["score"])
