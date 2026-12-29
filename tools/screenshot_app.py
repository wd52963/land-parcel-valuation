"""Browser test + report screenshots of every app tab (uses your installed Chrome).
1) pip install playwright          (dev only, not needed on Streamlit Cloud)
2) streamlit run app/streamlit_app.py --server.port 8599 --server.headless true --server.address localhost
3) python tools/screenshot_app.py   -> outputs/figures/app_*.png, then  python report/build_report.py
"""
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"
URL = "http://localhost:8599"
errors = []

for _ in range(60):  # wait for the server
    try:
        urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2)
        break
    except Exception:
        time.sleep(2)

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 1100})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL, timeout=120000)
    pg.wait_for_selector("text=Clicked location", timeout=180000)
    time.sleep(10)  # online basemap tiles
    pg.screenshot(path=str(OUT / "app_1_map.png"))
    fr = pg.frame_locator("iframe[title='streamlit_folium.st_folium']").first
    fr.locator(".leaflet-container").click(position={"x": 420, "y": 300})
    pg.wait_for_selector("text=Predicted value", timeout=60000)
    print("map click -> predicted:", pg.locator("[data-testid='stMetric']", has_text="Predicted value")
          .locator("[data-testid='stMetricValue']").first.inner_text())
    tabs = {"Fair-price check": "app_2_fair_price", "Best-value search": "app_3_best_value",
            "Scenarios": "app_4_scenarios", "Upload & retrain": "app_5_upload",
            "Download": "app_6_download", "Model & methods": "app_7_model"}
    for t, stem in tabs.items():
        pg.get_by_role("tab", name=t).click()
        time.sleep(8)
        print(f"tab {t:20s} exceptions={pg.locator('[data-testid=stException]').count()}")
        pg.screenshot(path=str(OUT / f"{stem}.png"))
    print("names + supervisor + disclaimer visible:",
          pg.locator("text=Supervisor").count() > 0 and pg.locator("text=not an official appraisal").count() > 0)
    b.close()
print("JS page errors:", errors[:5] or "none")
