"""Renders 4 high-res QA screenshots + a crisp 1280x720 MP4 highlight reel of the 2v2 3D Underwater
Soccer Arena (4 simultaneous articulated 3D species, 6 floating 3D Nutrient Boost pods,
bioluminescent light signals, rotating 3D soccer ball, and 3D goals!)."""
import base64
import io
import os
import subprocess
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(ROOT, "battlebench_fluid_3d_2v2.html")
OUT_DIR = os.path.join(ROOT, "docs", "videos")
QA_DIR = os.path.join(ROOT, "qa")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)
OUT_MP4 = os.path.join(OUT_DIR, "fluid3d_2v2_arena.mp4")


def _font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_card(title: str, subtitle: str, badge: str, accent=(56, 189, 248)):
    img = Image.new("RGB", (1280, 720), (4, 15, 30))
    d = ImageDraw.Draw(img)
    for y in range(0, 720, 4):
        frac = y / 720.0
        d.rectangle([0, y, 1280, y + 4], fill=(int(8*(1-frac)+2*frac), int(28*(1-frac)+8*frac), int(52*(1-frac)+18*frac)))
    fb = _font(22, True)
    bw = d.textlength(badge, font=fb) + 38
    d.rounded_rectangle([640 - bw/2, 225, 640 + bw/2, 267], radius=21, fill=accent)
    d.text((640, 246), badge, font=fb, fill=(3, 10, 20), anchor="mm")
    d.text((640, 340), title, font=_font(50, True), fill=(248, 250, 252), anchor="mm")
    d.text((640, 412), subtitle, font=_font(25, False), fill=(148, 163, 184), anchor="mm")
    d.line([430, 468, 850, 468], fill=accent, width=3)
    d.text((640, 505), "BattleBench Fluid 3D · 4 Certified 3D Species · Boost Pods · Bioluminescent Lights", font=_font(19, False), fill=(100, 116, 139), anchor="mm")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main():
    if not os.path.exists(HTML_PATH):
        print("Missing 2v2 HTML viewer:", HTML_PATH)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmp:
        frame_idx = 0

        def write_jpeg(raw_bytes, repeat=1):
            nonlocal frame_idx
            for _ in range(repeat):
                with open(os.path.join(tmp, f"f_{frame_idx:05d}.jpg"), "wb") as f:
                    f.write(raw_bytes)
                frame_idx += 1

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1340, "height": 900})
            page.goto(f"file://{HTML_PATH}", wait_until="load")
            page.evaluate("window.__T3D.pause()")
            info = page.evaluate("window.__T3D.info()")
            print("Loaded 2v2 3D matches:", info)

            # QA Screenshots
            m0 = info[0]
            page.evaluate("window.__T3D.setMatch(0); window.__T3D.setCam('broadcast', -0.46, 0.35, 1310);")
            for f in range(min(45, m0["n"])):
                page.evaluate(f"window.__T3D.stepTo({f})")
            page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_2v2_broadcast.png"))

            page.evaluate("window.__T3D.setCam('ball', -0.36, 0.28, 760);")
            page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_2v2_ballcam.png"))

            page.evaluate("window.__T3D.setCam('side', 0.0, 0.05, 1280);")
            page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_2v2_side.png"))
            print("Saved 2v2 3D QA screenshots to", QA_DIR)

            # Render Highlight Video (~30s crisp 24fps reel)
            write_jpeg(make_card(
                "2v2 3D Underwater Soccer Arena",
                "Blue (Mako3D + Dolphin3D) vs Red (Manta3D + Plesio3D) · Boosts & Lights",
                "BATTLEBENCH FLUID 3D · 2v2",
                (56, 189, 248),
            ), repeat=36)

            for mi, m in enumerate(info[:2]):
                n_total = min(380, m["n"])
                page.evaluate(f"window.__T3D.setMatch({mi})")
                # Slow cinematic orbit on Match 0, Ball-Cam + Broadcast mix on Match 1
                cam_mode = "broadcast" if mi == 0 else "ball"
                dist = 1300 if mi == 0 else 780
                for start in range(0, n_total, 25):
                    end = min(n_total, start + 25)
                    urls = page.evaluate(
                        """([start, end, nTotal, camMode, dist]) => {
                            const out = [];
                            for (let f = start; f < end; f++) {
                                const frac = f / Math.max(1, nTotal - 1);
                                const yaw = -0.58 + 0.34 * Math.sin(frac * Math.PI);
                                window.__T3D.setCam(camMode, yaw, camMode==='ball' ? 0.28 : 0.35, dist);
                                window.__T3D.stepTo(f);
                                out.push(window.__T3D.captureJpeg(0.89));
                            }
                            return out;
                        }""",
                        [start, end, n_total, cam_mode, dist],
                    )
                    for u in urls:
                        write_jpeg(base64.b64decode(u.split(",", 1)[1]), repeat=1)

            browser.close()

        cmd = [
            "ffmpeg", "-y", "-framerate", "24",
            "-i", os.path.join(tmp, "f_%05d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "22", "-preset", "fast",
            "-movflags", "+faststart",
            OUT_MP4,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
        print(f"Rendered 2v2 3D video -> {OUT_MP4} ({mb:.2f} MB, {frame_idx/24.0:.1f}s)")


if __name__ == "__main__":
    main()
