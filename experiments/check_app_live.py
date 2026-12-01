"""Select each model in the running Streamlit app (default http://localhost:8501) and report errors shown on the page."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501/"
OUT = Path(__file__).resolve().parent.parent / "logs"
names = ["Ensemble", "EfficientNetB0", "MobileNetV2", "EfficientNetB0 + CBAM", "MobileNet", "AlexNet"]
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    page = b.new_page(viewport={"width": 1440, "height": 1000})
    page.goto(URL, wait_until="networkidle")
    try:
        page.get_by_text("Use a test image").wait_for(timeout=120000)   # first load imports TensorFlow
    except Exception:
        pass
    body = page.inner_text("body")
    if "Use a test image" not in body:
        print("PAGE TEXT:", body[:1500]); b.close(); sys.exit()
    page.get_by_text("Use a test image").click()
    page.wait_for_timeout(3000)
    for i, n in enumerate(names):
        page.get_by_role("combobox", name="Model").click()
        page.get_by_role("option").nth(i).click()
        try:
            page.get_by_text("Predicted class").first.wait_for(timeout=120000)
        except Exception:
            pass
        page.wait_for_timeout(5000)
        text = page.inner_text("body")
        err = [l for l in text.splitlines() if any(k in l for k in ("Error", "error", "Traceback", "could not", "Exception"))]
        pred = [l for l in text.splitlines() if "Predicted class" in l]
        print(f"{i + 1}. {n}: {pred[:1]} errors: {err[:4]}")
        page.screenshot(path=str(OUT / f"app_model_{i + 1}.png"))
    b.close()
