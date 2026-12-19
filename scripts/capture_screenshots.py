"""Capture README screenshots of the Streamlit app and insert them into README.md.

pip install playwright && playwright install chromium
streamlit run app/streamlit_app.py --server.headless true      # in another terminal
python scripts/capture_screenshots.py                          # → docs/screenshots/*.png
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
README = ROOT / "README.md"
START, END = "<!-- SCREENSHOTS:START -->", "<!-- SCREENSHOTS:END -->"

SHOTS = [
    ("01-diagnose.png", "Diagnose", "Prediction, confidence and Grad-CAM for an unseen test patient"),
    ("02-comparison.png", "Model comparison", "ResNet50 vs. Random Forest vs. SVM with CIs and significance tests"),
    ("03-dataset.png", "Dataset", "BreakHis 40X overview and the patient-level split"),
    ("04-how-it-works.png", "How it works", "Method summary"),
]


async def capture(url: str, chrome: str | None, sample_index: int) -> None:
    from playwright.async_api import async_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        kw = {"args": ["--no-sandbox"]}
        if chrome:
            kw["executable_path"] = chrome
        browser = await p.chromium.launch(**kw)
        page = await browser.new_page(viewport={"width": 1440, "height": 1500}, device_scale_factor=1)
        await page.goto(url)
        await page.get_by_role("tab", name="Diagnose").wait_for(timeout=60000)
        await page.wait_for_timeout(1500)

        # Diagnose: pick a test-set sample
        await page.get_by_text("Choose a test-set sample").click()
        await page.wait_for_timeout(800)
        if sample_index:
            await page.locator('[data-testid="stSelectbox"]').first.click()
            await page.get_by_role("option").nth(sample_index).click()
        await page.get_by_text("ResNet50 prediction").wait_for(timeout=60000)
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(OUT / SHOTS[0][0]))

        for fname, tab, _ in SHOTS[1:]:
            await page.get_by_role("tab", name=tab).click()
            await page.wait_for_timeout(2000)
            await page.screenshot(path=str(OUT / fname))
        await browser.close()


def update_readme() -> None:
    cells = [
        f'<td width="50%"><img src="docs/screenshots/{f}" alt="{t}"/><br/><sub><b>{t}</b> — {c}</sub></td>'
        for f, t, c in SHOTS
    ]
    rows = ["<tr>" + "".join(cells[i : i + 2]) + "</tr>" for i in range(0, len(cells), 2)]
    block = "<table>\n" + "\n".join(rows) + "\n</table>"
    text = README.read_text(encoding="utf-8")
    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    README.write_text(f"{pre}{START}\n{block}\n{END}{post}", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome-path", default=None)
    ap.add_argument("--sample-index", type=int, default=0, help="which test image to show on the Diagnose tab")
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()
    asyncio.run(capture(args.url, args.chrome_path, args.sample_index))
    if not args.no_readme:
        update_readme()
    print(f"Screenshots saved to {OUT.relative_to(ROOT)}" + ("" if args.no_readme else " and README.md updated"))
