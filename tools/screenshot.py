"""Save screenshots of every view at desktop and phone width.

    python tools/screenshot.py [output-folder]     (needs Playwright and Chrome)
"""
import shutil
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "shots")
out.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    chrome = shutil.which("google-chrome")
    browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
    for scheme in ("light", "dark"):
        for name, width, height in (("desktop", 1280, 900), ("phone", 390, 844)):
            page = browser.new_page(viewport={"width": width, "height": height}, color_scheme=scheme)
            for tab in ("pictures", "filters", "attention", "boundaries", "numbers"):
                if scheme == "dark" and tab not in ("pictures", "attention"):
                    continue
                page.goto((ROOT / "web" / "index.html").as_uri() + "#" + tab)
                page.reload()
                page.wait_for_timeout(900)
                page.screenshot(path=out / f"{tab}-{name}-{scheme}.png", full_page=True)
            page.close()
    browser.close()
print(f"screenshots in {out}")
