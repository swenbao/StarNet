"""Live and static-only demo integration checks using Playwright Chromium."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(page, live_url, screenshots):
    page.goto(live_url)
    expect(page.locator("#prediction-source")).to_have_text("即時推論", timeout=25000)
    expect(page.locator("#predictions li")).to_have_count(5)
    if screenshots:
        page.screenshot(path=screenshots / "desktop.png")

    page.locator("#operator [data-value=add]").click()
    expect(page.locator("#projection-out")).to_have_text("3.50")
    page.locator("#x1").press("ArrowRight")
    expect(page.locator("#projection-out")).to_have_text("3.80")
    page.locator("#operator [data-value=mul]").click()
    expect(page.locator("#projection-out")).to_have_text("3.57")

    expect(page.locator("#moon-grid canvas")).to_have_count(2)
    page.locator("#boundary-mode [data-value=difference]").click()
    expect(page.locator("#moon-grid canvas")).to_have_count(1)
    page.locator("#boundary-points").uncheck()
    page.locator("#moon-grid canvas").hover(position={"x": 75, "y": 80})
    expect(page.locator("#moon-probe")).to_contain_text("乘法 → 類別")
    page.locator("#moon-grid canvas").press("ArrowRight")
    page.locator("#boundary-mode [data-value=compare]").click()
    expect(page.locator("#moon-grid canvas")).to_have_count(2)
    page.locator("#boundary details summary").click()
    expect(page.locator(".official-plots img").first).to_be_visible()

    page.locator("#architecture-variant [data-value=s2]").click()
    page.locator("#stage-flow [data-value=stage3]").click()
    expect(page.locator("#stage-detail")).to_contain_text("128 × 14 × 14")
    page.locator("#channel").select_option(index=1)
    expect(page.locator("#feature-maps canvas")).to_have_count(3)
    expect(page.locator("#benchmark-body tr")).to_have_count(3)

    page.locator("#metric [data-value=val_loss]").click()
    page.locator("#run-seed").select_option("42")
    page.locator("#epoch").press("Home")
    expect(page.locator("#epoch-detail")).to_contain_text("Epoch 1")
    expect(page.locator("#test-summary")).to_contain_text("78.20%")
    page.locator("#ablation details summary").click()
    expect(page.locator("#cifar-table a")).to_have_count(3)

    page.locator("#inference-variant").select_option("s2")
    page.locator("#samples [data-value=coffee]").click()
    expect(page.locator("#inference-status")).to_contain_text("StarNet-S2")
    expect(page.locator("#predictions li")).to_have_count(5)
    page.locator("#image-file").set_input_files(ROOT / "frontend" / "samples" / "astronaut.png")
    expect(page.locator("#prediction-source")).to_have_text("即時推論")
    expect(page.locator("#preview")).to_have_attribute("alt", "astronaut.png")
    expect(page.locator("#predictions li")).to_have_count(5)
    if screenshots:
        page.locator("#inference").screenshot(path=screenshots / "inference.png")
    page.locator("#image-file").set_input_files({"name": "broken.png", "mimeType": "image/png", "buffer": b"broken"})
    expect(page.locator("#inference-status")).to_contain_text("無法解碼")
    expect(page.locator("#predictions li")).to_have_count(0)


def main(args):
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 810})
        page.on("pageerror", lambda error: errors.append(str(error)))
        check(page, args.live, args.screenshots)
        if args.screenshots:
            page.goto(args.live)
            page.evaluate("document.fonts.ready")
            page.screenshot(path=args.screenshots / "full.png", full_page=True)
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile.on("pageerror", lambda error: errors.append(str(error)))
        mobile.goto(args.offline)
        expect(mobile.locator("#prediction-source")).to_have_text("離線實測備份")
        expect(mobile.locator("#predictions li")).to_have_count(5)
        expect(mobile.locator("#benchmark-body tr")).to_have_count(3)
        expect(mobile.locator("#cifar-table a")).to_have_count(3)
        widths = mobile.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
        assert widths[0] <= widths[1], f"Mobile page overflows: {widths}"
        mobile.locator("#samples [data-value=astronaut]").tap()
        expect(mobile.locator("#preview")).to_have_attribute("alt", "太空人")
        expect(mobile.locator("#prediction-source")).to_have_text("離線實測備份")
        if args.screenshots:
            mobile.screenshot(path=args.screenshots / "mobile.png")
        assert not errors, errors
        browser.close()
    print("Chromium 1440×810 live and 390×844 offline demo passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", default="http://127.0.0.1:8765/")
    parser.add_argument("--offline", default="http://127.0.0.1:8766/")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    main(args)
