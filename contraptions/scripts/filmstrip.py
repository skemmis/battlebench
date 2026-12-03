#!/usr/bin/env python3
"""Render a visual filmstrip storyboard of a BattleBench Contraptions fight using headless Chrome + PIL.
Lets us visually inspect real physics, impacts, joint stress glows, and breakage frame-by-frame!
Usage: python3 scripts/filmstrip.py <botA_idx> <botB_idx> <tier> <seed> <out.png>
"""
import sys, os, math
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

bot_a = int(sys.argv[1]) if len(sys.argv) > 1 else 0
bot_b = int(sys.argv[2]) if len(sys.argv) > 2 else 2
tier = int(sys.argv[3]) if len(sys.argv) > 3 else 0
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
out_path = sys.argv[5] if len(sys.argv) > 5 else "/tmp/filmstrip.png"

html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dist", "contraptions.html"))
sample_times = [0.2, 1.0, 1.8, 2.6, 3.4, 4.2, 5.2, 6.4, 8.0]

frames = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 960, "height": 640})
    page.goto("file://" + html_path)
    page.wait_for_selector("#cv")

    # Configure matchup and pause rAF stepping so we step deterministically tick-by-tick!
    info = page.evaluate(f"""() => {{
        document.getElementById('a').value = {bot_a};
        document.getElementById('b').value = {bot_b};
        document.getElementById('tier').value = {tier};
        document.getElementById('seed').value = {seed};
        document.getElementById('zoom').checked = true;
        paused = true;
        start();
        draw(0);
        return {{ a: bots[0].name, b: bots[1].name, tier: STAGE_TIERS[f.tier].name }};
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
                        if (typeof rlActs !== 'undefined') {{
                            if (rlActs[0]) f.bots[0].act = rlActs[0](f, 0);
                            if (rlActs[1]) f.bots[1].act = rlActs[1](f, 1);
                        }}
                    }}
                    step(f); eatEvents(f.events);
                }}
                draw(1/60);
            }}
        }}""")
        cur_tick = target_tick
        png_bytes = cv.screenshot()
        from io import BytesIO
        im = Image.open(BytesIO(png_bytes)).convert("RGB")
        frames.append((ts, im))

    browser.close()

# Stitch into a 3x3 contact sheet
cols, rows = 3, 3
tw, th = 480, 270
sheet = Image.new("RGB", (cols * tw + 20, rows * th + 44), (24, 20, 17))
draw = ImageDraw.Draw(sheet)
draw.text((12, 10), f"{info['a']} vs {info['b']}  |  {info['tier']}  |  seed {seed}", fill=(255, 215, 130))
for idx, (ts, im) in enumerate(frames):
    r, c = divmod(idx, cols)
    tile = im.resize((tw - 6, th - 6), Image.Resampling.LANCZOS)
    x0, y0 = 10 + c * tw, 36 + r * th
    sheet.paste(tile, (x0, y0))
    draw.rectangle([x0 + 4, y0 + 4, x0 + 62, y0 + 22], fill=(20, 16, 12))
    draw.text((x0 + 8, y0 + 6), f"t={ts:.1f}s", fill=(255, 240, 190))

sheet.save(out_path)
print("Saved filmstrip:", out_path, sheet.size)
