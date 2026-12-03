#!/usr/bin/env python3
"""Render a dense 16-frame (4x4, every 0.4s) Stage 1 Coin-Course gait strip for visual locomotion QA!
Usage: python3 scripts/gait_strip.py <walker_idx> <tier> <seed> <out.png> [dt_step=0.4]
"""
import sys, os
from io import BytesIO
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

walker_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
tier = int(sys.argv[2]) if len(sys.argv) > 2 else 2
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
out_path = sys.argv[4] if len(sys.argv) > 4 else "/tmp/gait.png"
dt_step = float(sys.argv[5]) if len(sys.argv) > 5 else 0.4
mode = sys.argv[6] if len(sys.argv) > 6 else "coins"
bot_b = int(sys.argv[7]) if len(sys.argv) > 7 else 2

html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dist", "contraptions.html"))
sample_times = [round(0.2 + i * dt_step, 2) for i in range(16)]

frames = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 960, "height": 640})
    page.goto("file://" + html_path)
    page.wait_for_selector("#cv")

    info = page.evaluate(f"""() => {{
        document.getElementById('walker').value = {walker_idx};
        document.getElementById('a').value = {walker_idx};
        document.getElementById('b').value = {bot_b};
        document.getElementById('tier').value = {tier};
        document.getElementById('seed').value = {seed};
        document.getElementById('zoom').checked = false;
        paused = true;
        setMode('{mode}');
        draw(0);
        return {{
            name: bots.length > 1 ? (bots[0].name + ' vs ' + bots[1].name) : bots[0].name,
            tier: STAGE_TIERS[f.tier].name
        }};
    }}""")

    cv = page.locator("#cv")
    cur_tick = 0
    for ts in sample_times:
        target_tick = int(round(ts * 60))
        page.evaluate(f"""() => {{
            for (let t = {cur_tick}; t < {target_tick}; t++) {{
                if (!f.result) {{
                    if (f.tick % DECIDE_EVERY === 0) {{
                        decide(f, bots);
                        if (rlActs[0]) f.bots[0].act = rlActs[0](f, 0);
                        if (rlActs[1]) f.bots[1].act = rlActs[1](f, 1);
                    }}
                    step(f); eatEvents(f.events);
                    if ((f.coinMode || f.crateMode) && f.bots[0].alive) {{
                        totTicks++;
                        if (Math.abs(f.bots[0].core.a) < 0.65) upTicks++;
                    }}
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
sheet = Image.new("RGB", (cols * tw + 20, rows * th + 44), (24, 20, 17))
draw = ImageDraw.Draw(sheet)
draw.text((12, 10), f"{mode.upper()} QA: {info['name']}  |  {info['tier']}  |  seed {seed}  (every {dt_step}s)", fill=(255, 220, 110))
for idx, (ts, im) in enumerate(frames):
    r, c = divmod(idx, cols)
    tile = im.resize((tw - 6, th - 6), Image.Resampling.LANCZOS)
    x0, y0 = 10 + c * tw, 36 + r * th
    sheet.paste(tile, (x0, y0))
    draw.rectangle([x0 + 4, y0 + 4, x0 + 62, y0 + 22], fill=(20, 16, 12))
    draw.text((x0 + 8, y0 + 6), f"t={ts:.1f}s", fill=(255, 240, 190))

sheet.save(out_path)
print("Saved QA strip:", out_path, sheet.size)
