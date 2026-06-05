import streamlit as st
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from collections import Counter
import re, json, hashlib

st.set_page_config(page_title="Gemini Vision", layout="wide")
from src.ui import apply_styles, sidebar_brand, page_header
apply_styles(); sidebar_brand()
page_header("Detección Híbrida — YOLO + SAM2 + Gemini",
            "Preprocesamiento → YOLO localiza · SAM2 refina contornos · Gemini identifica cada producto", "✨")

for _k, _v in [("images", []), ("gemini_results", {}), ("detections", {})]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

if not st.session_state["images"]:
    st.warning("⚠️ Ve a **Carga de Imágenes** primero.")
    st.stop()

images = st.session_state["images"]

# ── Config ────────────────────────────────────────────────────────────────────
with st.expander("⚙️ Configuración", expanded=True):
    import os
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        api_key = st.text_input("Gemini API Key", value=os.environ.get("GEMINI_API_KEY",""), type="password")
        st.caption("[🔑 Obtené tu API key en Google AI Studio →](https://aistudio.google.com/api-keys?project=gen-lang-client-0597473435)")
    model   = c2.selectbox("Modelo Gemini", ["gemini-2.5-flash","gemini-2.5-pro","gemini-2.0-flash"])
    min_area = c3.slider("Área mín. producto (%)", 0.01, 1.0, 0.08, 0.01)
    max_area = c4.slider("Área máx. (%)", 2.0, 25.0, 18.0, 1.0)

    st.markdown("**Preprocesamiento**")
    p1, p2, p3 = st.columns(3)
    use_clahe    = p1.checkbox("CLAHE (iluminación)", value=True)
    use_denoise  = p2.checkbox("Filtro bilateral (ruido)", value=True)
    use_rotation = p3.checkbox("Corrección de orientación (Hough)", value=False)

    st.markdown("**Detección**")
    d1, d2, d3, d4, d5 = st.columns(5)
    use_yolo   = d1.checkbox("YOLOv11", value=True, help="Detecta objetos con clase COCO. Se fusiona con SAM2.")
    yolo_conf  = d2.slider("Confianza YOLO", 0.05, 0.40, 0.10, 0.01)
    min_solid  = d3.slider("Solidez mín. SAM2", 0.1, 0.9, 0.30, 0.05)
    fusion_iou = d4.slider("IoU fusión YOLO+SAM2", 0.15, 0.60, 0.35, 0.05)
    d5.metric("Imágenes", len(images))

    label_mode = st.radio(
        "Etiquetado Gemini",
        ["Por imagen completa (rápido)", "Por crop individual (preciso, lento)"],
        horizontal=True,
    )

    if not api_key:
        st.info("Ingresá la API key de Gemini. [Obtené una gratis en Google AI Studio →](https://aistudio.google.com/api-keys?project=gen-lang-client-0597473435)")
        st.stop()

def preprocess_img(path: str, use_clahe: bool, use_denoise: bool, use_rotation: bool):
    """Aplica preprocesamiento; retorna (img_bgr_preprocesada, prep_path).
    El hash del config evita colisiones de caché al cambiar parámetros."""
    from src.preprocessor import ImagePreprocessor
    from config import CACHE_DIR
    img = cv2.imread(path)
    processed = ImagePreprocessor().preprocess(
        img, use_clahe=use_clahe, use_denoise=use_denoise, use_rotation=use_rotation
    )
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(path).stem)
    cfg_hash = hashlib.md5(f"{use_clahe}{use_denoise}{use_rotation}".encode()).hexdigest()[:6]
    out = CACHE_DIR / f"pre_{safe}_{cfg_hash}.jpg"
    cv2.imwrite(str(out), processed)
    return processed, str(out)


# ── Vista previa del preprocesamiento ────────────────────────────────────────
with st.expander("🔬 Vista previa del preprocesamiento (antes / después)", expanded=False):
    st.caption("Verificá el efecto de CLAHE, filtro bilateral y corrección de orientación antes de analizar.")
    prev_sel = st.selectbox("Imagen a previsualizar", images,
                            format_func=lambda x: Path(x).name, key="prev_gem")
    if st.button("Aplicar preprocesamiento y comparar", key="btn_prev_gem"):
        img_orig = cv2.imread(prev_sel)
        img_proc, _ = preprocess_img(prev_sel, use_clahe, use_denoise, use_rotation)
        pa, pb = st.columns(2)
        pa.image(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB),
                 caption="🔴 Original", width="stretch")
        pb.image(cv2.cvtColor(img_proc, cv2.COLOR_BGR2RGB),
                 caption="🟢 Preprocesada (CLAHE + bilateral" + (" + Hough" if use_rotation else "") + ")",
                 width="stretch")

# ── Botones ───────────────────────────────────────────────────────────────────
col_a, col_b = st.columns([2, 1])
with col_a:
    run_all = st.button("🚀 Analizar TODAS", type="primary", width="stretch")
with col_b:
    sel_img = st.selectbox("O solo esta", images,
                           format_func=lambda x: Path(x).name,
                           label_visibility="collapsed")
    run_one = st.button("▶ Analizar esta imagen", width="stretch")

targets = images if run_all else ([sel_img] if run_one else [])

# ── Prompts Gemini ─────────────────────────────────────────────────────────────
PROMPT_FULL = """Mirá esta imagen de una góndola de ferretería.
Listá TODOS los tipos de productos que ves, con marca y nombre exacto.
Indicá cuántas unidades hay de cada tipo y en qué zona están.
JSON sin markdown:
{"productos":[{"marca":"...","nombre":"...","cantidad":N,"zona":"arriba|medio|abajo"}],"total":N}"""

PROMPT_CROP = """¿Qué producto es este? Indicá marca y nombre exacto.
Respondé solo con JSON: {"marca":"...","nombre":"..."}"""

# ── Helpers ────────────────────────────────────────────────────────────────────
def _iou(a, b):
    ax1,ay1,ax2,ay2 = a;  bx1,by1,bx2,by2 = b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / (union + 1e-9)


@st.cache_resource
def _load_yolo():
    from ultralytics import YOLO
    from config import YOLO_MODEL
    return YOLO(YOLO_MODEL)


@st.cache_resource
def _load_sam():
    from ultralytics import SAM
    return SAM("sam2.1_t.pt")


def run_yolo_detection(prep_path: str, conf: float) -> list:
    yolo = _load_yolo()
    results = yolo(prep_path, conf=conf, iou=0.40, verbose=False)
    boxes = []
    for r in results:
        for box in r.boxes:
            boxes.append({
                "bbox": [float(v) for v in box.xyxy[0].tolist()],
                "class_name": yolo.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "source": "yolo",
                "area_px": 0,
            })
    return boxes


def run_sam2_detection(prep_path: str, img_bgr: np.ndarray, min_a, max_a, min_s) -> list:
    from src.precise_detector import filter_sam_masks
    sam = _load_sam()
    results = sam(prep_path, verbose=False)
    ih, iw = img_bgr.shape[:2]

    raw_masks = []
    for r in results:
        if r.masks is not None:
            for m in r.masks.data:
                arr = m.cpu().numpy().astype(bool)
                raw_masks.append({"mask": arr, "area": int(arr.sum())})

    filtered = filter_sam_masks(
        raw_masks, (ih, iw),
        min_area_ratio=min_a / 100,
        max_area_ratio=max_a / 100,
        min_solidity=min_s,
    )

    boxes = []
    for md in filtered:
        ys, xs = np.where(md["mask"])
        boxes.append({
            "bbox": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
            "area_px": md["area"],
            "class_name": "producto",
            "confidence": 1.0,
            "source": "sam2",
        })
    return boxes


def fuse_yolo_sam2(yolo_boxes: list, sam2_boxes: list, iou_thr: float) -> list:
    """YOLO+SAM2 coinciden → usa bbox SAM2 (más precisa) con clase YOLO.
    Sin match → mantiene cada detección. NMS final elimina solapamientos."""
    matched_sam = set()
    fused = []

    for yb in yolo_boxes:
        best_iou, best_j = 0.0, -1
        for j, sb in enumerate(sam2_boxes):
            v = _iou(yb["bbox"], sb["bbox"])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thr and best_j >= 0:
            sb = sam2_boxes[best_j]
            fused.append({
                "bbox": sb["bbox"],
                "class_name": yb["class_name"],
                "confidence": yb["confidence"],
                "source": "yolo+sam2",
                "area_px": sb["area_px"],
            })
            matched_sam.add(best_j)
        else:
            fused.append(dict(yb))

    for j, sb in enumerate(sam2_boxes):
        if j not in matched_sam:
            fused.append(dict(sb))

    # NMS para eliminar solapamientos residuales
    if not fused:
        return []
    ranked = sorted(fused, key=lambda x: -x["confidence"])
    kept = []
    for cand in ranked:
        if all(_iou(cand["bbox"], k["bbox"]) < iou_thr for k in kept):
            kept.append(cand)
    return kept


def resize_for_gemini(img_pil, max_side: int = 1024):
    w, h = img_pil.size
    if max(w, h) <= max_side:
        return img_pil
    scale = max_side / max(w, h)
    return img_pil.resize((int(w * scale), int(h * scale)))


def gemini_call(client, model_name, contents, max_tokens=4096, retries=3):
    import time, re as _re
    from google.genai import types
    last_exc = None
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return resp.text.strip()
        except Exception as e:
            last_exc = e
            err_str = str(e)
            if "429" in err_str and "PerDay" in err_str:
                raise
            if "429" in err_str:
                match = _re.search(r'retryDelay.*?(\d+)s', err_str)
                wait = int(match.group(1)) + 2 if match else 60
                time.sleep(min(wait, 120))
            else:
                time.sleep(2 ** attempt)
    raise last_exc


def gemini_label_full(img_pil, client, model_name):
    img_small = resize_for_gemini(img_pil, max_side=1024)
    raw = gemini_call(client, model_name, [img_small, PROMPT_FULL], max_tokens=4096)
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    try:
        data = json.loads(cleaned)
    except Exception:
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        data = json.loads(m.group()) if m else {}
    return data.get("productos", []), raw


def gemini_label_crop(crop_bgr: np.ndarray, client, model_name) -> str:
    from PIL import Image as PILImage
    pil = PILImage.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    pil = resize_for_gemini(pil, max_side=512)
    try:
        raw = gemini_call(client, model_name, [pil, PROMPT_CROP], max_tokens=256)
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
        data = json.loads(cleaned)
        return f"{data.get('marca','')} {data.get('nombre','')}".strip() or "producto"
    except Exception:
        return "producto"


# ── Pipeline de ejecución ─────────────────────────────────────────────────────
if targets:
    from google import genai
    from PIL import Image as PILImage
    from config import CACHE_DIR

    client = genai.Client(api_key=api_key)
    bar    = st.progress(0.0)
    status = st.empty()

    for idx, path in enumerate(targets):
        name = Path(path).name
        status.info(f"[{idx+1}/{len(targets)}] Preprocesando: **{name}**")

        try:
            # Paso 1 — Preprocesamiento
            img_bgr, prep_path = preprocess_img(path, use_clahe, use_denoise, use_rotation)
            ih, iw = img_bgr.shape[:2]

            # Paso 2 — YOLO
            yolo_boxes = []
            if use_yolo:
                status.info(f"[{idx+1}/{len(targets)}] YOLO detectando: **{name}**")
                yolo_boxes = run_yolo_detection(prep_path, yolo_conf)

            # Paso 3 — SAM2
            status.info(f"[{idx+1}/{len(targets)}] SAM2 segmentando: **{name}**")
            sam2_boxes = run_sam2_detection(prep_path, img_bgr, min_area, max_area, min_solid)

            # Paso 4 — Fusión
            boxes = fuse_yolo_sam2(yolo_boxes, sam2_boxes, fusion_iou) if use_yolo else sam2_boxes

            # Paso 5 — Gemini etiqueta
            img_pil = PILImage.open(prep_path).convert("RGB")

            if "imagen completa" in label_mode:
                status.info(f"[{idx+1}/{len(targets)}] Gemini identificando: **{name}**")
                prods_gemini, raw_resp = gemini_label_full(img_pil, client, model)

                for box in boxes:
                    if box["source"] in ("yolo", "yolo+sam2"):
                        continue  # YOLO ya provee la clase
                    x1, y1, x2, y2 = box["bbox"]
                    cy = (y1 + y2) / 2 / ih
                    zona_box = "arriba" if cy < 0.33 else ("abajo" if cy > 0.66 else "medio")
                    match = next(
                        (p for p in prods_gemini if p.get("zona","") == zona_box),
                        prods_gemini[0] if prods_gemini else None,
                    )
                    if match:
                        box["class_name"] = f"{match.get('marca','')} {match.get('nombre','')}".strip()
            else:
                raw_resp = "crop mode"
                prods_gemini = []
                total = len(boxes)
                for bi, box in enumerate(boxes):
                    if box["source"] in ("yolo", "yolo+sam2"):
                        continue
                    if bi % 5 == 0:
                        status.info(f"[{idx+1}/{len(targets)}] Gemini crop {bi+1}/{total}: **{name}**")
                    x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        box["class_name"] = gemini_label_crop(crop, client, model)

            st.session_state["gemini_results"][path] = {
                "image":            path,
                "prep_path":        prep_path,
                "num_detections":   len(boxes),
                "detections":       boxes,
                "productos_unicos": prods_gemini,
                "mode":             f"YOLO+SAM2+Gemini/{model}" if use_yolo else f"SAM2+Gemini/{model}",
                "raw_response":     raw_resp,
                "yolo_count":       sum(1 for b in boxes if "yolo" in b["source"]),
                "sam2_only_count":  sum(1 for b in boxes if b["source"] == "sam2"),
            }

        except Exception as e:
            st.error(f"Error en {name}: {e}")
            st.exception(e)

        bar.progress((idx + 1) / len(targets))

    bar.progress(1.0)
    status.success(f"✅ Listo — {len(targets)} imágenes procesadas")

# ── Resultados ────────────────────────────────────────────────────────────────
results = st.session_state["gemini_results"]
if not results:
    st.info("Ejecutá el análisis para ver los resultados.")
    st.stop()

st.divider()

# ── Guardar ───────────────────────────────────────────────────────────────────
col_s1, col_s2 = st.columns(2)
with col_s1:
    if st.button("💾 Guardar Excel", width="stretch"):
        from config import EXPORTS_DIR
        rows = []
        for path, res in results.items():
            img_name = Path(path).name
            for i, d in enumerate(res["detections"]):
                rows.append({
                    "imagen":   img_name, "#": i+1,
                    "producto": d["class_name"],
                    "fuente":   d.get("source",""),
                    "confianza":round(d.get("confidence",1.0),3),
                    "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                    "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3]),
                    "area_px":  d.get("area_px", 0),
                })
        out = str(EXPORTS_DIR / "yolo_sam2_gemini_resultados.xlsx")
        pd.DataFrame(rows).to_excel(out, index=False)
        st.success(f"✅ `{out}`")
with col_s2:
    rows_csv = []
    for path, res in results.items():
        for d in res["detections"]:
            rows_csv.append({
                "imagen":   Path(path).name,
                "producto": d["class_name"],
                "fuente":   d.get("source",""),
                "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3]),
            })
    if rows_csv:
        st.download_button("📥 Descargar CSV", pd.DataFrame(rows_csv).to_csv(index=False).encode(),
                           "resultados.csv", "text/csv", use_container_width=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────
counts = [r["num_detections"] for r in results.values()]
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Imágenes",      len(results))
k2.metric("Total prods",   sum(counts))
k3.metric("Promedio",      f"{np.mean(counts):.0f}" if counts else "—")
k4.metric("Máximo",        int(max(counts)) if counts else 0)
k5.metric("YOLO/fusionado", sum(r.get("yolo_count", 0) for r in results.values()))
k6.metric("Solo SAM2",     sum(r.get("sam2_only_count", 0) for r in results.values()))

# ── Inspector ─────────────────────────────────────────────────────────────────
st.subheader("🔍 Inspector")
sel = st.selectbox(
    "Imagen", list(results.keys()),
    format_func=lambda x: f"{Path(x).name}  →  {results[x]['num_detections']} prods",
)

SOURCE_COLORS = {
    "yolo+sam2": (0,  200,  80),
    "yolo":      (33, 150, 243),
    "sam2":      (255,152,   0),
}
LABEL_COLORS = [(180,0,220),(0,150,255),(0,200,80),(255,120,0),(220,20,60),(0,180,180),(255,200,0)]

if sel:
    r    = results[sel]
    dets = r["detections"]
    # Mostrar imagen preprocesada en el inspector; caer al original si no está disponible
    prep_path_disp = r.get("prep_path", sel)
    img_bgr  = cv2.imread(prep_path_disp)
    if img_bgr is None:
        img_bgr = cv2.imread(sel)
    img_orig = cv2.imread(sel)

    tab_img, tab_fuente, tab_pre, tab_tabla, tab_json = st.tabs([
        "🖼️ Imagen anotada", "🔵 Por fuente", "🔬 Preprocesamiento", "📋 Tabla", "🔧 JSON",
    ])

    with tab_img:
        drawn = img_bgr.copy()
        unique_labels = list(dict.fromkeys(d["class_name"] for d in dets))
        lbl_color = {l: LABEL_COLORS[i % len(LABEL_COLORS)] for i, l in enumerate(unique_labels)}

        for i, d in enumerate(dets):
            x1,y1,x2,y2 = map(int, d["bbox"])
            color = lbl_color.get(d["class_name"], (180,0,220))
            cv2.rectangle(drawn, (x1,y1), (x2,y2), color, 2)
            num = str(i+1)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        h, w = drawn.shape[:2]
        cv2.rectangle(drawn, (w-270,h-44),(w,h),(0,0,0),-1)
        cv2.putText(drawn, f"Total: {len(dets)} productos", (w-265,h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180,0,220), 2)

        col_i, col_l = st.columns([3,1])
        with col_i:
            st.image(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB),
                     caption=f"{Path(sel).name} — {len(dets)} productos — Modo: {r['mode']}",
                     width="stretch")
        with col_l:
            st.markdown("**Leyenda**")
            for lbl, clr in lbl_color.items():
                cnt = sum(1 for d in dets if d["class_name"] == lbl)
                hex_c = f"#{clr[2]:02x}{clr[1]:02x}{clr[0]:02x}"
                st.markdown(
                    f'<span style="background:{hex_c};padding:2px 8px;border-radius:3px;'
                    f'color:white;font-size:12px">■</span> {lbl} <b>({cnt})</b>',
                    unsafe_allow_html=True,
                )

    with tab_fuente:
        drawn_src = img_bgr.copy()
        for i, d in enumerate(dets):
            x1,y1,x2,y2 = map(int, d["bbox"])
            src = d.get("source","sam2")
            color = SOURCE_COLORS.get(src, (200,200,200))
            cv2.rectangle(drawn_src, (x1,y1), (x2,y2), color, 2)
            cv2.putText(drawn_src, str(i+1), (x1+2,y1+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        col_si, col_sl = st.columns([3,1])
        with col_si:
            st.image(cv2.cvtColor(drawn_src, cv2.COLOR_BGR2RGB),
                     caption="Verde=YOLO+SAM2 · Azul=YOLO solo · Naranja=SAM2 solo",
                     width="stretch")
        with col_sl:
            st.markdown("**Fuentes**")
            for src, clr in SOURCE_COLORS.items():
                cnt = sum(1 for d in dets if d.get("source","sam2") == src)
                hex_c = f"#{clr[2]:02x}{clr[1]:02x}{clr[0]:02x}"
                st.markdown(
                    f'<span style="background:{hex_c};padding:2px 8px;border-radius:3px;'
                    f'color:white;font-size:12px">■</span> {src} <b>({cnt})</b>',
                    unsafe_allow_html=True,
                )

    with tab_pre:
        st.caption("Imagen que recibieron los detectores (preprocesada) vs. original.")
        if img_orig is not None and img_bgr is not None:
            cp1, cp2 = st.columns(2)
            cp1.image(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB),
                      caption="🔴 Original", width="stretch")
            cp2.image(cv2.cvtColor(img_bgr,  cv2.COLOR_BGR2RGB),
                      caption="🟢 Preprocesada (enviada a YOLO / SAM2)", width="stretch")
        else:
            st.info("Volvé a correr el análisis para ver la imagen preprocesada.")

    with tab_tabla:
        c1, c2 = st.columns(2)
        with c1:
            df_det = pd.DataFrame([{
                "#": i+1,
                "Producto":   d["class_name"],
                "Fuente":     d.get("source",""),
                "Confianza":  round(d.get("confidence",1.0),3),
                "X1": int(d["bbox"][0]), "Y1": int(d["bbox"][1]),
                "X2": int(d["bbox"][2]), "Y2": int(d["bbox"][3]),
            } for i, d in enumerate(dets)])
            st.dataframe(df_det, width="stretch", height=450)
            st.download_button("📥 CSV detalle", df_det.to_csv(index=False).encode(),
                               f"detalle_{Path(sel).stem}.csv", "text/csv")
        with c2:
            df_sum = pd.DataFrame(
                Counter(d["class_name"] for d in dets).items(),
                columns=["Producto","Cantidad"],
            ).sort_values("Cantidad", ascending=False)
            df_sum["% total"] = (df_sum["Cantidad"] / len(dets) * 100).round(1)
            st.dataframe(df_sum, width="stretch", height=300)
            fig = px.pie(df_sum, names="Producto", values="Cantidad",
                         title="Composición", color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, width="stretch")

    with tab_json:
        st.code(r.get("raw_response",""), language="json")
