"""Drive the Streamlit app: load images, run pipeline, take screenshots."""
import time
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

BASE = "http://localhost:8501"
SHOTS = Path("c:/Users/bened/Downloads/GRADO/screenshots")
SHOTS.mkdir(exist_ok=True)

def shot(page, name):
    p = SHOTS / f"{name}.png"
    page.screenshot(path=str(p), full_page=False)
    print(f"  screenshot: {p.name}")

def nav(page, text):
    page.locator("[data-testid='stSidebarNav'] a").filter(has_text=text).first.click()
    time.sleep(3)

def wait_spinner(page, timeout=180000):
    """Wait until Streamlit stops the running indicator."""
    try:
        page.wait_for_selector("[data-testid='stStatusWidget']", timeout=5000)
        page.wait_for_selector("[data-testid='stStatusWidget']",
                               state="hidden", timeout=timeout)
    except Exception:
        pass

with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(30000)

    # ── 1. Home ──────────────────────────────────────────────────────────────
    print("1. Home")
    page.goto(BASE, wait_until="networkidle", timeout=30000)
    wait_spinner(page)
    shot(page, "01_home")

    # ── 2. Carga de imagenes ─────────────────────────────────────────────────
    print("2. Carga de imagenes - cargar 102 fotos")
    nav(page, "Carga")
    wait_spinner(page)

    # Click tab "Fotos del proyecto"
    page.locator("[data-baseweb='tab']").filter(has_text="Fotos").first.click()
    time.sleep(1)
    shot(page, "02_fotos_tab")

    # Click "Cargar TODAS"
    page.locator("button").filter(has_text="TODAS").first.click()
    wait_spinner(page, timeout=30000)
    time.sleep(2)
    shot(page, "03_fotos_cargadas")
    print("  fotos cargadas")

    # ── 3. Pipeline Profundo ─────────────────────────────────────────────────
    print("3. Pipeline Profundo")
    nav(page, "Pipeline")
    wait_spinner(page)
    time.sleep(2)

    # Scroll down to see full config and buttons
    page.evaluate("window.scrollTo(0, 600)")
    time.sleep(1)
    shot(page, "04_pipeline_config_scroll")

    # Scroll to bottom to find run button
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(1.5)
    shot(page, "05_pipeline_bottom")

    # Find and click "Procesar esta imagen"
    try:
        btn = page.locator("button").filter(has_text="Procesar esta imagen")
        btn.wait_for(state="visible", timeout=10000)
        btn.click()
        print("  ejecutando pipeline en 1 imagen (YOLO + SAM2 + SigLIP2)...")
        # Esperar barra de progreso y luego que desaparezca
        try:
            page.wait_for_selector("[data-testid='stProgress']", timeout=15000)
        except Exception:
            pass
        wait_spinner(page, timeout=300000)
        time.sleep(3)
        page.evaluate("window.scrollTo(0, 0)")
        shot(page, "06_pipeline_resultado")
        print("  pipeline completado!")
    except Exception as e:
        print(f"  no se pudo ejecutar pipeline: {e}")
        page.evaluate("window.scrollTo(0, 0)")
        shot(page, "06_pipeline_no_btn")

    # ── 4. Deteccion ─────────────────────────────────────────────────────────
    print("4. Deteccion")
    nav(page, "Deteccion")
    wait_spinner(page)
    shot(page, "07_deteccion")

    # ── 5. Analisis Estadistico ──────────────────────────────────────────────
    print("5. Analisis Estadistico")
    nav(page, "Analisis")
    wait_spinner(page)
    shot(page, "08_estadistico")

    browser.close()

print(f"\nScreenshots:")
for f in sorted(SHOTS.glob("0*.png")):
    print(f"  {f.name}")
