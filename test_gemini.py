import os
from src.gemini_detector import GeminiDetector
from config import CACHE_DIR
import glob, re, cv2
from pathlib import Path

KEY = os.environ.get("GEMINI_API_KEY", "")
if not KEY:
    raise RuntimeError("Definí GEMINI_API_KEY en las variables de entorno antes de ejecutar este script.")

fotos = glob.glob("data/input/*.jpg") + glob.glob("data/input/*.jpeg")
if not fotos:
    fotos = glob.glob("Fotos/Fotos/*.jpeg")
path = fotos[0]

# Limpiar cache
safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(path).stem)
for cache in CACHE_DIR.glob(f"gemini_{safe}*"):
    cache.unlink()

print(f"Imagen: {path}")

for model in ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-2.5-flash"]:
    print(f"\nProbando {model}...")
    try:
        det = GeminiDetector(api_key=KEY, model=model)
        r = det.detect(path)
        n = r["num_detections"]
        print(f"Productos detectados: {n}")
        if n > 0:
            for d in r["detections"][:5]:
                print(f"  - {d['class_name']}: bbox={[int(v) for v in d['bbox']]}")
            img_bgr = cv2.imread(path)
            drawn = det.draw(img_bgr, r["detections"])
            out = f"screenshots/gemini_{model.replace('/','_')}.jpg"
            cv2.imwrite(out, drawn)
            print(f"Imagen guardada: {out}")
            break
        else:
            print(f"  Raw response: {r['raw_response'][:300]}")
    except Exception as e:
        print(f"  Error: {e}")
        # limpiar cache del intento fallido
        for cache in CACHE_DIR.glob(f"gemini_{safe}*"):
            cache.unlink()
