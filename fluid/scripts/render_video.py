#!/usr/bin/env python3
"""Composite a crisp 1280x720 30 FPS H.264 MP4 video from dist/evolution.html using Playwright + ffmpeg."""
import base64
import os
import subprocess
import sys
import time
from playwright.sync_api import sync_playwright

html_path = os.path.abspath(sys.argv[1])
out_mp4 = os.path.abspath(sys.argv[2])
os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

t0 = time.perf_counter()
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 760})
    page.goto("file://" + html_path)
    page.wait_for_selector("#cv")

    info = page.evaluate("() => globalThis.__MOVIE_INFO")
    total_frames = int(info["totalFrames"])
    fps = int(info["fps"])
    print(f"Rendering {total_frames} frames ({total_frames/fps:.1f}s @ {fps} FPS) -> {out_mp4}", flush=True)

    cmd = [
        "ffmpeg", "-y",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "18",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    for fi in range(total_frames):
        data_url = page.evaluate(f"() => globalThis.__renderMovieFrame({fi})")
        jpg_bytes = base64.b64decode(data_url.split(",", 1)[1])
        proc.stdin.write(jpg_bytes)
        if (fi + 1) % 180 == 0 or fi + 1 == total_frames:
            print(f"  Frame {fi+1:4d}/{total_frames} ({time.perf_counter()-t0:4.1f}s)", flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait()
    browser.close()
    if rc != 0:
        print("ffmpeg error:", err[-800:], file=sys.stderr)
        sys.exit(rc)

sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
print(f"Saved crisp HD video: {out_mp4} ({sz_mb:.2f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
