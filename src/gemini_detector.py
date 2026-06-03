"""
Detector de productos usando Google Gemini (nuevo SDK google-genai).
Gemini devuelve bounding boxes normalizados [y_min, x_min, y_max, x_max] en rango 0-1000.
"""

import cv2
import json
import re
import numpy as np
from pathlib import Path
from config import CACHE_DIR

AVAILABLE_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]

PROMPT = """Estás mirando una SECCIÓN PEQUEÑA de una góndola de ferretería.
Detectá y ubicá CADA producto individual visible con coordenadas MUY PRECISAS.

REGLAS CRÍTICAS:
1. Cada producto tiene su PROPIO box ajustado a su contorno real
2. Si hay 3 tubos de silicona en fila → 3 boxes distintos, uno por tubo
3. Ajustá el box al producto, no a la fila completa
4. Coordenadas normalizadas 0-1000: [y_min, x_min, y_max, x_max]
5. No repitas coordenadas idénticas
6. Solo productos, no estantes, fondo ni piso

JSON sin markdown:
{"productos":[{"label":"nombre","box":[y_min,x_min,y_max,x_max]}...],"total":N}"""


class GeminiDetector:

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_name = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def detect_tiled(self, image_path: str | Path,
                     rows: int = 3, cols: int = 3,
                     overlap: float = 0.1) -> dict:
        """
        Divide la imagen en tiles (rows x cols), corre Gemini en cada uno
        y recompone los bounding boxes en coordenadas de la imagen completa.
        Mucho más preciso que analizar la imagen completa.
        """
        image_path = Path(image_path)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", image_path.stem)
        cache_file = CACHE_DIR / f"gemini_tiled_{safe}_{rows}x{cols}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        img_bgr = cv2.imread(str(image_path))
        ih, iw = img_bgr.shape[:2]

        tile_h = ih // rows
        tile_w = iw // cols
        pad_h = int(tile_h * overlap)
        pad_w = int(tile_w * overlap)

        all_detections = []
        client = self._get_client()

        from google.genai import types
        from PIL import Image as PILImage

        tile_num = 0
        for r in range(rows):
            for c in range(cols):
                # Coordenadas del tile con overlap
                y1 = max(0, r * tile_h - pad_h)
                y2 = min(ih, (r + 1) * tile_h + pad_h)
                x1 = max(0, c * tile_w - pad_w)
                x2 = min(iw, (c + 1) * tile_w + pad_w)

                tile_bgr = img_bgr[y1:y2, x1:x2]
                th, tw = tile_bgr.shape[:2]

                # Convertir a PIL
                tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
                tile_pil = PILImage.fromarray(tile_rgb)

                tile_num += 1
                try:
                    response = client.models.generate_content(
                        model=self.model_name,
                        contents=[tile_pil, PROMPT],
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            max_output_tokens=65536,
                            thinking_config=types.ThinkingConfig(thinking_budget=0),
                        ),
                    )
                    raw = response.text.strip()
                    # Parsear en coordenadas del tile
                    tile_dets = self._parse(raw, tw, th)
                    # Re-proyectar al espacio de la imagen completa
                    for d in tile_dets:
                        bx1, by1, bx2, by2 = d["bbox"]
                        d["bbox"] = [
                            float(bx1 + x1), float(by1 + y1),
                            float(bx2 + x1), float(by2 + y1),
                        ]
                        d["area_px"] = int((bx2 - bx1) * (by2 - by1))
                        all_detections.append(d)
                except Exception:
                    pass  # tile fallido → continuar con el siguiente

        # Deduplicar boxes muy similares entre tiles solapados
        all_detections = self._deduplicate(all_detections)
        all_detections = self._nms_merge(all_detections, iou_thr=0.40)

        output = {
            "image": str(image_path),
            "num_detections": len(all_detections),
            "detections": all_detections,
            "mode": f"Gemini-Tiled/{self.model_name} ({rows}×{cols})",
            "raw_response": f"Tiled {rows}x{cols} — {len(all_detections)} productos",
        }
        cache_file.write_text(json.dumps(output, indent=2, ensure_ascii=False),
                              encoding="utf-8")
        return output

    def _nms_merge(self, detections: list[dict], iou_thr: float = 0.40) -> list[dict]:
        """NMS simple para eliminar boxes muy solapados entre tiles."""
        if not detections:
            return []
        boxes = [d["bbox"] for d in detections]
        scores = [d.get("area_px", 1) for d in detections]
        order = sorted(range(len(boxes)), key=lambda i: -scores[i])
        kept = []
        suppressed = set()
        for i in order:
            if i in suppressed:
                continue
            kept.append(detections[i])
            ax1, ay1, ax2, ay2 = boxes[i]
            for j in order:
                if j <= i or j in suppressed:
                    continue
                bx1, by1, bx2, by2 = boxes[j]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)
                if union > 0 and inter / union > iou_thr:
                    suppressed.add(j)
        return kept

    def detect(self, image_path: str | Path) -> dict:
        image_path = Path(image_path)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", image_path.stem)
        cache_file = CACHE_DIR / f"gemini_{safe}.json"

        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        from PIL import Image as PILImage
        from google.genai import types

        img_pil = PILImage.open(image_path).convert("RGB")
        img_bgr = cv2.imread(str(image_path))
        ih, iw = img_bgr.shape[:2]

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=[img_pil, PROMPT],
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=65536,
                # Deshabilitar thinking para maximizar tokens de salida JSON
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )

        raw = response.text.strip()
        detections = self._parse(raw, iw, ih)
        detections = self._deduplicate(detections)

        output = {
            "image": str(image_path),
            "num_detections": len(detections),
            "detections": detections,
            "mode": f"Gemini/{self.model_name}",
            "raw_response": raw,
        }
        cache_file.write_text(json.dumps(output, indent=2, ensure_ascii=False),
                              encoding="utf-8")
        return output

    def _parse(self, raw: str, img_w: int, img_h: int) -> list[dict]:
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()

        # Intentar JSON completo primero
        data = None
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Intentar reparar JSON truncado: cerrar brackets abiertos
            for close in [']}', ']\n}', ']}']:
                try:
                    data = json.loads(cleaned + close)
                    break
                except json.JSONDecodeError:
                    pass

        if data:
            items = data.get("productos", data.get("products", []))
        else:
            # Parser de respaldo: extraer objetos individuales con regex
            items = []
            pattern = r'"label"\s*:\s*"([^"]+)"[^}]*?"box(?:_2d)?"\s*:\s*\[([^\]]+)\]'
            for m in re.finditer(pattern, cleaned):
                try:
                    coords = [float(x.strip()) for x in m.group(2).split(',')]
                    if len(coords) >= 4:
                        items.append({"label": m.group(1), "box": coords})
                except ValueError:
                    continue
        out = []
        for p in items:
            box = p.get("box", p.get("box_2d", []))
            if len(box) < 4:
                continue
            # Gemini puede devolver 4 o 8 valores; tomamos los primeros 4
            # Formato: [y_min, x_min, y_max, x_max] normalizado a 0-1000
            coords = [float(v) for v in box[:4]]
            y1n, x1n, y2n, x2n = coords
            x1 = int(x1n / 1000 * img_w)
            y1 = int(y1n / 1000 * img_h)
            x2 = int(x2n / 1000 * img_w)
            y2 = int(y2n / 1000 * img_h)
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            out.append({
                "class_id": 0,
                "class_name": p.get("label", "producto"),
                "confidence": 1.0,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "bbox_norm": [x1n/1000, y1n/1000, x2n/1000, y2n/1000],
                "area_px": (x2 - x1) * (y2 - y1),
            })
        return out

    def _deduplicate(self, detections: list[dict]) -> list[dict]:
        """Elimina detecciones con bounding boxes idénticos (mismo label + mismas coords)."""
        seen = set()
        unique = []
        for d in detections:
            key = (d["class_name"],
                   round(d["bbox"][0]), round(d["bbox"][1]),
                   round(d["bbox"][2]), round(d["bbox"][3]))
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique

    def save_results(self, results: dict, output_path: str) -> str:
        """Guarda todos los resultados en un Excel con múltiples hojas."""
        import pandas as pd
        rows_detail, rows_summary = [], []

        for path, r in results.items():
            img_name = Path(path).name
            for d in r["detections"]:
                rows_detail.append({
                    "imagen": img_name,
                    "producto": d["class_name"],
                    "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                    "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3]),
                    "area_px": d.get("area_px", 0),
                })
            from collections import Counter
            for prod, cnt in Counter(d["class_name"] for d in r["detections"]).items():
                rows_summary.append({
                    "imagen": img_name,
                    "producto": prod,
                    "cantidad": cnt,
                    "total_imagen": r["num_detections"],
                })

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            pd.DataFrame(rows_summary).sort_values(
                ["imagen", "cantidad"], ascending=[True, False]
            ).to_excel(writer, sheet_name="Resumen", index=False)

            pd.DataFrame(rows_detail).to_excel(
                writer, sheet_name="Detalle_bbox", index=False)

            totals = pd.DataFrame([
                {"imagen": Path(p).name, "total_productos": r["num_detections"],
                 "modelo": r.get("mode", "Gemini")}
                for p, r in results.items()
            ])
            totals.to_excel(writer, sheet_name="Totales_por_imagen", index=False)

        return output_path

    def draw(self, img_bgr: np.ndarray, detections: list[dict],
             color=(180, 0, 220), thickness=2) -> np.ndarray:
        out = img_bgr.copy()
        for i, d in enumerate(detections):
            x1, y1, x2, y2 = map(int, d["bbox"])
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            lbl = str(i + 1)
            cv2.putText(out, lbl, (x1+2, y1+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            cv2.putText(out, lbl, (x1+2, y1+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        h, w = out.shape[:2]
        txt = f"Total: {len(detections)} productos"
        cv2.rectangle(out, (w-260, h-42), (w, h), (0,0,0), -1)
        cv2.putText(out, txt, (w-255, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return out
