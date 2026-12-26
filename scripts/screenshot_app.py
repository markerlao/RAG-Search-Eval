import argparse
import os
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import TimeoutError, sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--question", default="which record label signed IShowSpeed")
    parser.add_argument("--out", default=str(ROOT / "docs" / "img" / "app.png"))
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 2200})
        page.goto(f"{args.url}/?q={quote(args.question)}")
        # long timeout because the first visit loads the models
        page.get_by_text("Before and after reranking").first.wait_for(
            state="visible", timeout=180000
        )
        if os.environ.get("GEMINI_API_KEY"):
            try:
                page.get_by_text("Sources").first.wait_for(state="visible", timeout=60000)
            except TimeoutError:
                print("no sources showed up, taking the screenshot anyway")
        page.wait_for_timeout(5000)
        page.screenshot(path=args.out)
        browser.close()


if __name__ == "__main__":
    main()
