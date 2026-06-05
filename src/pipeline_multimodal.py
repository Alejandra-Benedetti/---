"""
Pipeline multimodal completo para análisis profundo de imágenes de productos.

Etapas:
  1. Preprocesamiento  — CLAHE, denoising, corrección de orientación
  2. Detección ×3      — YOLOv11 + SAHI + SAM2 en paralelo
  3. Embeddings        — SigLIP2 por crop detectado
  4. Clasificación     — zero-shot sobre categorías configurables
  5. Razonamiento LLM  — Qwen2.5-VL vía Ollama (con fallback)
  6. Fusión            — validación cruzada entre detectores (IoU ≥ umbral)
  7. Conteo final      — consenso ponderado entre modelos
"""

import cv2
import numpy as np
import time
import hashlib
import json as _json
from pathlib import Path
from config import CACHE_DIR


# ── Utilidades de bounding-box ────────────────────────────────────────────────

def _iou(a: list, b: list) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return float(inter / (union + 1e-9))


def _nms(boxes_scores: list, iou_thr: float = 0.45) -> list:
    if not boxes_scores:
        return []
    ranked = sorted(boxes_scores, key=lambda x: -x[1])
    kept = []
    for cand in ranked:
        if all(_iou(cand[0], k[0]) < iou_thr for k in kept):
            kept.append(cand)
    return kept


def draw_boxes(img_bgr: np.ndarray, boxes: list,
               color=(0, 200, 80), thickness=2) -> np.ndarray:
    out = img_bgr.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(out, str(i + 1), (x1 + 2, y1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


# ── Pipeline principal ────────────────────────────────────────────────────────

class MultimodalPipeline:

    # Categorías por defecto para clasificación zero-shot
    DEFAULT_CATEGORIES = [
        "producto en estantería de ferretería",
        "lata o envase de pintura",
        "herramienta manual",
        "producto de limpieza o químico",
        "material de construcción o fijación",
        "fondo, pared o estante vacío",
    ]

    def __init__(self):
        self._yolo = None
        self._sam = None
        self._embedder = None

    # ── Lazy model loaders ────────────────────────────────────────────────────

    @property
    def yolo(self):
        if self._yolo is None:
            from src.detector import ObjectDetector
            self._yolo = ObjectDetector(conf=0.08, iou=0.40)
        return self._yolo

    @property
    def sam(self):
        if self._sam is None:
            from ultralytics import SAM
            self._sam = SAM("sam2.1_t.pt")
        return self._sam

    @property
    def embedder(self):
        if self._embedder is None:
            from src.embedder import VisualEmbedder
            self._embedder = VisualEmbedder()
        return self._embedder

    # ── Etapa 1: Preprocesamiento ─────────────────────────────────────────────

    def _preprocess(self, image_path: str, cfg: dict) -> tuple[np.ndarray, str]:
        from src.preprocessor import ImagePreprocessor
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"No se pudo leer: {image_path}")
        preprocessed = ImagePreprocessor().preprocess(
            img,
            use_clahe=cfg.get("clahe", True),
            use_denoise=cfg.get("denoise", True),
            use_rotation=cfg.get("rotation", False),
        )
        # Sanitizar nombre: espacios y caracteres especiales causan errno 22 en Windows
        safe = "".join(c if c.isalnum() or c in "-_." else "_"
                       for c in Path(image_path).stem)
        # Incluir hash del config de preprocesamiento para evitar colisiones de caché
        # al cambiar CLAHE/bilateral/rotación entre ejecuciones
        cfg_hash = hashlib.md5(_json.dumps(
            {k: cfg.get(k) for k in ("clahe", "denoise", "rotation")},
            sort_keys=True,
        ).encode()).hexdigest()[:6]
        out = CACHE_DIR / f"mp_{safe}_{cfg_hash}.jpg"
        cv2.imwrite(str(out), preprocessed)
        return preprocessed, str(out)

    # ── Etapa 2: Detección (3 modelos) ───────────────────────────────────────

    def _detect_yolo(self, prep_path: str) -> list[list[float]]:
        result = self.yolo.detect(prep_path)
        return [d["bbox"] for d in result.get("detections", [])]

    def _detect_sahi(self, prep_path: str, cfg: dict) -> list[list[float]]:
        from src.precise_detector import SahiDetector
        det = SahiDetector(
            conf=cfg.get("conf", 0.08),
            slice_size=cfg.get("slice_size", 512),
            overlap=0.2,
        ).detect(prep_path)
        return [d["bbox"] for d in det.get("detections", [])]

    def _detect_sam2(self, prep_path: str, img_bgr: np.ndarray,
                     cfg: dict) -> list[list[float]]:
        from src.precise_detector import filter_sam_masks
        results = self.sam(prep_path, verbose=False)
        ih, iw = img_bgr.shape[:2]
        raw = []
        for r in results:
            if r.masks is not None:
                for m in r.masks.data:
                    arr = m.cpu().numpy().astype(bool)
                    raw.append({"mask": arr, "area": int(arr.sum())})
        filtered = filter_sam_masks(
            raw, (ih, iw),
            min_area_ratio=cfg.get("sam_min_area", 0.0008),
            max_area_ratio=cfg.get("sam_max_area", 0.18),
            min_solidity=cfg.get("sam_solidity", 0.30),
        )
        boxes = []
        for md in filtered:
            ys, xs = np.where(md["mask"])
            boxes.append([float(xs.min()), float(ys.min()),
                          float(xs.max()), float(ys.max())])
        return boxes

    # ── Etapa 3: Crops y embeddings ───────────────────────────────────────────

    def _extract_crops(self, img_bgr: np.ndarray,
                       boxes: list, size: int = 224) -> list[np.ndarray]:
        h, w = img_bgr.shape[:2]
        crops = []
        for box in boxes:
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
            if x2 > x1 and y2 > y1:
                crops.append(cv2.resize(img_bgr[y1:y2, x1:x2], (size, size)))
        return crops

    def _embed_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 768))
        vecs = [self.embedder.embed_array(c) for c in crops]
        return np.stack(vecs)

    # ── Etapa 4: Clasificación zero-shot ──────────────────────────────────────

    def _classify(self, crop_embs: np.ndarray,
                  categories: list[str]) -> list[str]:
        if len(crop_embs) == 0:
            return []
        text_embs = self.embedder.embed_texts(categories)  # (C, D)
        sims = crop_embs @ text_embs.T                     # (N, C)
        return [categories[int(np.argmax(row))] for row in sims]

    # ── Etapa 5: Razonamiento LLM ─────────────────────────────────────────────

    def _reason(self, image_path: str) -> dict:
        try:
            from src.describer import ImageDescriber
            desc = ImageDescriber().describe(image_path, stats={})
        except Exception:
            desc = ""
        # Extraer primer número entero plausible como hint de conteo
        count_hint = 0
        for token in desc.split():
            try:
                n = int(token.strip(".,;:()"))
                if 1 <= n <= 500:
                    count_hint = n
                    break
            except ValueError:
                continue
        return {"description": desc, "count_hint": count_hint}

    # ── Etapa 6: Fusión cross-model ───────────────────────────────────────────

    def _fuse(self, yolo: list, sahi: list, sam: list,
              iou_thr: float = 0.30) -> list[dict]:
        """
        Validación cruzada: una detección es confiable si ≥2 modelos coinciden.
        SAM2 individual también se mantiene (mejor segmentador).
        """
        sources = [("yolo", yolo, 1.0), ("sahi", sahi, 1.2), ("sam2", sam, 1.5)]
        candidates = []
        for src, boxes, w in sources:
            for box in boxes:
                candidates.append({
                    "bbox": box, "source": src,
                    "weight": w, "votes": 1, "confirmed_by": [src],
                })

        # Cruzar modelos: acumular votos por overlap
        n = len(candidates)
        for i in range(n):
            for j in range(i + 1, n):
                ca, cb = candidates[i], candidates[j]
                if ca["source"] == cb["source"]:
                    continue
                if _iou(ca["bbox"], cb["bbox"]) >= iou_thr:
                    ca["votes"] += 1
                    cb["votes"] += 1
                    if cb["source"] not in ca["confirmed_by"]:
                        ca["confirmed_by"].append(cb["source"])
                    if ca["source"] not in cb["confirmed_by"]:
                        cb["confirmed_by"].append(ca["source"])

        # Filtrar: ≥2 votos O fuente SAM2 (mayor precisión de máscara)
        valid = [c for c in candidates
                 if c["votes"] >= 2 or c["source"] == "sam2"]

        # NMS final entre fusionadas
        scored = [(c["bbox"], c["weight"] * c["votes"], c) for c in valid]
        kept = _nms(scored, iou_thr=iou_thr)
        return [meta for _, _, meta in kept]

    # ── Etapa 7: Conteo final con consenso ───────────────────────────────────

    def _final_count(self, fused: list, llm_hint: int,
                     yn: int, sn: int, mn: int) -> dict:
        counts = [c for c in [yn, sn, mn] if c > 0]
        median_det = int(np.median(counts)) if counts else 0
        fused_n = len(fused)

        # Consenso: detecciones fusionadas son las más fiables
        final = fused_n if fused_n > 0 else median_det

        # Nivel de confianza basado en acuerdo entre modelos
        active = sum([yn > 0, sn > 0, mn > 0])
        if active >= 3:
            confidence = "alta"
        elif active == 2:
            confidence = "media"
        else:
            confidence = "baja"

        return {
            "final_count": final,
            "fused_count": fused_n,
            "median_detectors": median_det,
            "confidence": confidence,
            "breakdown": {
                "yolo": yn, "sahi": sn, "sam2": mn,
                "llm_hint": llm_hint, "fused": fused_n,
            },
        }

    # ── run() ─────────────────────────────────────────────────────────────────

    def run(self, image_path: str, cfg: dict,
            progress_cb=None) -> dict:
        """
        Ejecuta el pipeline completo sobre una imagen.
        progress_cb(mensaje: str, fraccion: float)
        """

        def step(msg, pct):
            if progress_cb:
                progress_cb(msg, pct)

        t0 = time.time()

        step("1/7 · Preprocesando imagen...", 0.05)
        img_bgr, prep_path = self._preprocess(image_path, cfg)

        yolo_boxes, sahi_boxes, sam_boxes = [], [], []

        if cfg.get("use_yolo", True):
            step("2/7 · Detección YOLOv11...", 0.18)
            yolo_boxes = self._detect_yolo(prep_path)

        if cfg.get("use_sahi", True):
            step("2/7 · Detección SAHI...", 0.32)
            sahi_boxes = self._detect_sahi(prep_path, cfg)

        if cfg.get("use_sam2", True):
            step("2/7 · Segmentación SAM2...", 0.50)
            sam_boxes = self._detect_sam2(prep_path, img_bgr, cfg)

        step("3/7 · Extrayendo crops y embeddings...", 0.60)
        fused_preview = self._fuse(yolo_boxes, sahi_boxes, sam_boxes,
                                   iou_thr=cfg.get("iou_thr", 0.30))
        ref_boxes = ([d["bbox"] for d in fused_preview]
                     or sam_boxes or sahi_boxes or yolo_boxes)
        crops = self._extract_crops(img_bgr, ref_boxes)
        crop_embs = self._embed_crops(crops)

        step("4/7 · Clasificando productos (zero-shot)...", 0.70)
        categories = cfg.get("categories", self.DEFAULT_CATEGORIES)
        labels = self._classify(crop_embs, categories)

        step("5/7 · Razonamiento multimodal (LLM)...", 0.80)
        reasoning = (self._reason(image_path) if cfg.get("use_llm", True)
                     else {"description": "", "count_hint": 0})

        step("6/7 · Fusionando resultados...", 0.90)
        fused = self._fuse(yolo_boxes, sahi_boxes, sam_boxes,
                           iou_thr=cfg.get("iou_thr", 0.30))

        step("7/7 · Calculando conteo final...", 0.96)
        count_result = self._final_count(
            fused, reasoning["count_hint"],
            len(yolo_boxes), len(sahi_boxes), len(sam_boxes),
        )

        step("✅ Completado", 1.0)

        return {
            "image_path": image_path,
            "prep_path": prep_path,
            "img_bgr": img_bgr,
            "yolo_boxes": yolo_boxes,
            "sahi_boxes": sahi_boxes,
            "sam_boxes": sam_boxes,
            "fused_detections": fused,
            "crops": crops,
            "crop_embs": crop_embs,
            "classifications": labels,
            "reasoning": reasoning,
            "count": count_result,
            "elapsed_s": round(time.time() - t0, 1),
        }
