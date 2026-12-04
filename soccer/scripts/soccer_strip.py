#!/usr/bin/env python3
"""Render a dense 16-frame (4x4) visual QA strip from dist/soccer.html.
Usage: python3 scripts/soccer_strip.py <bot_a> <bot_b> <pitch> <seed> <out.png> [dt=0.5] [mode=match]
"""
import sys, os
from io import BytesIO
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

bot_a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
bot_b = int(sys.argv[2]) if len(sys.argv) > 2 else 2
pitch = int(sys.argv[3]) if len(sys.argv) > 3 else 0
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
out_path = sys.argv[5] if len(sys.argv) > 5 else "/tmp/soccer_qa.png"
dt_step = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
mode = sys.argv[7] if len(sys.argv) > 7 else "match"

html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dist", "soccer.html"))
sample_times = [round(0.2 + i * dt_step, 2) for i in range(16)]

frames = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 960, "height": 640})
    page.goto("file://" + html_path)
    page.wait_for_selector("#cv")

    info = page.evaluate(f"""() => {{
        document.getElementById('solo').value = {bot_a};
        document.getElementById('a').value = {bot_a};
        document.getElementById('b').value = {bot_b};
        document.getElementById('pitch').value = {pitch};
        document.getElementById('seed').value = {seed};
        paused = true;
        setMode('{mode}');
        draw(0);
        return {{
            name: m.bots.length > 1 ? (m.bots[0].name + ' vs ' + m.bots[1].name) : m.bots[0].name,
            pitch: PITCHES[m.pitch].name
        }};
    }}""")

    cv = page.locator("#cv")
    cur_tick = 0
    for ts in sample_times:
        target_tick = int(round(ts * 60))
        page.evaluate(f"""() => {{
            for (let t = {cur_tick}; t < {target_tick}; t++) {{
                if (!m.result) {{
                    if (m.tick % DECIDE_EVERY === 0 && m.goalPause <= 0) {{
                        const a0 = rlActs[0] ? rlActs[0](buildObs(m, 0)) : null;
                        const a1 = (m.mode === 0 && rlActs[1]) ? rlActs[1](buildObs(m, 1)) : null;
                        applyActions(m, a0, a1);
                    }}
                    stepMatch(m);
                    eatEvents(m.events);
                }}
                draw(1/60);
            }}
        }}""")
        cur_tick = target_tick
        im = Image.open(BytesIO(cv.screenshot())).convert("RGB")
        frames.append((ts, im))
    browser.close()

cols, rows = 4, 4
tw, th = 420, 236
sheet = Image.new("RGB", (cols * tw + 20, rows * th + 44), (20, 24, 30))
draw = ImageDraw.Draw(sheet)
draw.text((12, 10), f"{mode.upper()} QA: {info['name']}  |  {info['pitch']}  |  seed {seed}  (every {dt_step}s)", fill=(74, 222, 128))
for idx, (ts, im) in enumerate(frames):
    r, c = divmod(idx, cols)
    tile = im.resize((tw - 6, th - 6), Image.Resampling.LANCZOS)
    x0, y0 = 10 + c * tw, 36 + r * th
    sheet.paste(tile, (x0, y0))
    draw.rectangle([x0 + 4, y0 + 4, x0 + 62, y0 + 22], fill=(16, 20, 26))
    draw.text((x0 + 8, y0 + 6), f"t={ts:.1f}s", fill=(255, 245, 200))

sheet.save(out_path)
print("Saved Soccer QA strip:", out_path, sheet.size)
