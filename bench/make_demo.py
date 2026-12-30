"""Records docs/demo.gif and docs/share.png from the demo on the landing page.

    pip install playwright pillow      # and ffmpeg, plus Edge or Chrome
    python bench/make_demo.py

The page draws any moment of the demo on request, so the race in the GIF lasts exactly as long as
the measured times.
"""

import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"

with sync_playwright() as p, tempfile.TemporaryDirectory() as folder:
    browser = p.chromium.launch(channel="msedge")
    page = browser.new_page(viewport={"width": 1200, "height": 630})
    page.goto((DOCS / "index.html").as_uri(), wait_until="networkidle")
    page.add_style_tag(content="nav{display:none!important}.hero{min-height:630px;display:grid;align-items:center}figcaption,.btn,#slow{display:none!important}")
    page.evaluate("demo.at(3.6)")
    page.screenshot(path=DOCS / "share.png")

    page.add_style_tag(content="#stage{position:fixed;inset:0 auto auto 0;width:760px;z-index:9;border-radius:0}")
    frames, t, end = [], 0.0, page.evaluate("demo.END")
    while t < end - 3:
        step = 0.07 if t < 7 else 0.1  # GIF times are whole hundredths of a second
        page.evaluate(f"demo.at({t})")
        page.screenshot(path=f"{folder}/{len(frames)}.png", clip={"x": 0, "y": 0, "width": 760, "height": 440})
        frames.append(step)
        t = round(t + step, 2)
    page.evaluate("demo.at(demo.END)")
    page.screenshot(path=f"{folder}/{len(frames)}.png", clip={"x": 0, "y": 0, "width": 760, "height": 440})
    frames.append(3.2)
    browser.close()

    lines = [f"file '{i}.png'\nduration {step}" for i, step in enumerate(frames)] + [f"file '{len(frames) - 1}.png'"]
    Path(folder, "list.txt").write_text("\n".join(lines))
    colours = "split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", f"{folder}/list.txt", "-fps_mode", "vfr", "-vf", colours, "-loop", "0", DOCS / "demo.gif"]
    subprocess.run(command, check=True)
