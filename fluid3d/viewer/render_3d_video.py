"""Renders QA screenshots + a crisp 1280x720 MP4 highlight video of the 3D Fluid prototype
using Playwright + fast in-page canvas.toDataURL() + ffmpeg."""
import base64
import io
import os
import subprocess
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(ROOT, "battlebench_fluid_3d.html")
OUT_DIR = os.path.join(ROOT, "docs", "videos")
QA_DIR = os.path.join(ROOT, "qa")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)
OUT_MP4 = os.path.join(OUT_DIR, "fluid3d_prototype.mp4")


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
    # Subtle gradient bands
    for y in range(0, 720, 4):
        frac = y / 720.0
        r = int(8 * (1 - frac) + 2 * frac)
        g = int(28 * (1 - frac) + 8 * frac)
        b = int(52 * (1 - frac) + 18 * frac)
        d.rectangle([0, y, 1280, y + 4], fill=(r, g, b))
    # Badge pill
    f_badge = _font(22, True)
    bw = d.textlength(badge, font=f_badge) + 38
    bx0 = 640 - bw / 2
    d.rounded_rectangle([bx0, 225, bx0 + bw, 267], radius=21, fill=accent)
    d.text((640, 246), badge, font=f_badge, fill=(3, 10, 20), anchor="mm")

    f_title = _font(52, True)
    f_sub = _font(26, False)
    d.text((640, 340), title, font=f_title, fill=(248, 250, 252), anchor="mm")
    d.text((640, 412), subtitle, font=f_sub, fill=(148, 163, 184), anchor="mm")
    d.line([440, 468, 840, 468], fill=accent, width=3)
    f_foot = _font(20, False)
    d.text((640, 505), "BattleBench Fluid 3D · Zero Free Lunches · True 3D Hydrodynamics", font=f_foot, fill=(100, 116, 139), anchor="mm")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main():
    if not os.path.exists(HTML_PATH):
        print("Missing HTML viewer:", HTML_PATH)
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
            page = browser.new_page(viewport={"width": 1320, "height": 860})
            page.goto(f"file://{HTML_PATH}", wait_until="load")
            page.evaluate("window.__B3D.pause()")
            info = page.evaluate("window.__B3D.info()")
            print("Loaded 3D scenes:", info)

            by_key = {s["key"]: s for s in info}

            def capture_clip(key, ep_i, cam_mode, yaw0, yaw1, pitch, dist, max_frames, overlay_label=None):
                if key not in by_key:
                    return
                sc = by_key[key]
                if ep_i >= len(sc["eps"]):
                    return
                n_total = min(max_frames, sc["eps"][ep_i]["n"])
                page.evaluate(f"window.__B3D.setScene({sc['idx']}, {ep_i})")
                # Batch render & grab JPEGs in chunks of 25 frames for blazing speed!
                for start in range(0, n_total, 25):
                    end = min(n_total, start + 25)
                    urls = page.evaluate(
                        """([start, end, nTotal, camMode, yaw0, yaw1, pitch, dist]) => {
                            const out = [];
                            for (let f = start; f < end; f++) {
                                const frac = f / Math.max(1, nTotal - 1);
                                const yaw = yaw0 + (yaw1 - yaw0) * frac;
                                window.__B3D.setCam(camMode, yaw, pitch, dist);
                                window.__B3D.stepTo(f);
                                out.push(window.__B3D.captureJpeg(0.89));
                            }
                            return out;
                        }""",
                        [start, end, n_total, cam_mode, yaw0, yaw1, pitch, dist],
                    )
                    for u in urls:
                        raw = base64.b64decode(u.split(",", 1)[1])
                        write_jpeg(raw, repeat=1)

            # --- QA Screenshots first ---
            if "mako3d_drill3d" in by_key:
                sc = by_key["mako3d_drill3d"]
                n0 = sc["eps"][0]["n"]
                page.evaluate(f"window.__B3D.setScene({sc['idx']}, 0); window.__B3D.setCam('broadcast', -0.50, 0.34, 1230);")
                for f in range(min(55, n0)):
                    page.evaluate(f"window.__B3D.stepTo({f})")
                page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_mako_soccer.png"))
                page.evaluate("window.__B3D.setCam('side', 0.0, 0.05, 1220)")
                page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_side_depth.png"))
                page.evaluate(f"window.__B3D.setCam('broadcast', -0.45, 0.32, 1200);")
                for f in range(max(0, n0 - 30), max(1, n0 - 6)):
                    page.evaluate(f"window.__B3D.stepTo({f})")
                page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_goal_moment.png"))

            if "manta3d_swim3d" in by_key:
                sc = by_key["manta3d_swim3d"]
                page.evaluate(f"window.__B3D.setScene({sc['idx']}, 0); window.__B3D.setCam('broadcast', -0.46, 0.34, 1180);")
                for f in range(min(70, sc["eps"][0]["n"])):
                    page.evaluate(f"window.__B3D.stepTo({f})")
                page.locator("#cv").screenshot(path=os.path.join(QA_DIR, "qa_3d_manta_flight.png"))

            print("Saved QA screenshots to", QA_DIR)

            # --- Build Highlight Video (24 fps: recorded 20Hz physics plays at crisp 1.2x pace!) ---
            write_jpeg(make_card(
                "3D Underwater Hydrodynamics Prototype",
                "Two 3D marine species trained from scratch — zero hardcoded strokes",
                "BATTLEBENCH FLUID 3D",
                (56, 189, 248),
            ), repeat=38)

            if "mako3d_swim3d" in by_key:
                write_jpeg(make_card(
                    "Mako3D · 3D Open-Water Target Hunt",
                    "Emergent S-wave caudal propulsion + pectoral hydrofoil climbs & dives",
                    "PHASE 1 · 3D SWIMMING",
                    (56, 189, 248),
                ), repeat=30)
                capture_clip("mako3d_swim3d", 0, "broadcast", -0.62, -0.26, 0.34, 1220, 155)

            if "manta3d_swim3d" in by_key:
                write_jpeg(make_card(
                    "Manta3D · Underwater Wing Flight",
                    "Emergent flapping + feathering hydrofoil wings & 2-axis tail rudder",
                    "PHASE 1 · 3D FLIGHT",
                    (192, 132, 252),
                ), repeat=30)
                capture_clip("manta3d_swim3d", 0, "broadcast", -0.64, -0.24, 0.36, 1200, 155)

            if "mako3d_drill3d" in by_key:
                write_jpeg(make_card(
                    "Mako3D · 3D Underwater Soccer Goals",
                    "Climbing & diving to slam the rotating 3D soccer ball into the net",
                    "PHASE 2 · 3D STRIKER",
                    (52, 211, 153),
                ), repeat=30)
                n_eps = min(3, len(by_key["mako3d_drill3d"]["eps"]))
                for ei in range(n_eps):
                    yaw_a = -0.58 if ei % 2 == 0 else -0.34
                    yaw_b = -0.36 if ei % 2 == 0 else -0.60
                    capture_clip("mako3d_drill3d", ei, "broadcast", yaw_a, yaw_b, 0.34, 1220, 290)

            if "manta3d_drill3d" in by_key and len(by_key["manta3d_drill3d"]["eps"]) > 0:
                write_jpeg(make_card(
                    "Manta3D · Flying-Wing 3D Soccer",
                    "Full 3D wing-flapping interception & strikes toward the glowing goal",
                    "PHASE 2 · 3D STRIKER",
                    (192, 132, 252),
                ), repeat=30)
                n_eps = min(2, len(by_key["manta3d_drill3d"]["eps"]))
                for ei in range(n_eps):
                    capture_clip("manta3d_drill3d", ei, "broadcast", -0.56, -0.32, 0.35, 1210, 240)

            browser.close()

        print(f"Encoding {frame_idx} frames into {OUT_MP4}...")
        cmd = [
            "ffmpeg", "-y",
            "-framerate", "24",
            "-i", os.path.join(tmp, "f_%05d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "22", "-preset", "fast",
            "-movflags", "+faststart",
            OUT_MP4,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
        print(f"Rendered highlight video -> {OUT_MP4} ({mb:.2f} MB, {frame_idx/24.0:.1f}s)")


if __name__ == "__main__":
    main()
