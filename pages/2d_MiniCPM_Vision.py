import streamlit as st
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from collections import Counter
import base64, json, hashlib, requests

st.set_page_config(page_title="MiniCPM-V Vision", layout="wide")
from src.ui import apply_styles, sidebar_brand, page_header
apply_styles(); sidebar_brand()
page_header("Detección Híbrida — YOLO + SAM2 + MiniCPM-V 2.5",
            "Preprocesamiento → YOLO localiza · SAM2 refina · MiniCPM-V 2.5 (local, Ollama) identifica", "🤖")

for _k, _v in [("images", []), ("minicpm_results", {}), ("detections", {})]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

if not st.session_state["images"]:
    st.warning("⚠️ Ve a **Carga de Imágenes** primero.")
    st.stop()

images = st.session_state["images"]

# ── Config ────────────────────────────────────────────────────────────────────
with st.expander("⚙️ Configuración", expanded=True):
    from config import OLLAMA_URL

    c1, c2, c3 = st.columns(3)
    ollama_url   = c1.text_input("URL Ollama", value=OLLAMA_URL)
    minicpm_model = c2.text_input("Modelo MiniCPM-V", value="minicpm-v",
                                  help="Nombre exacto en Ollama. Ej: minicpm-v, minicpm-v:2.5")
    c3.metric("Imágenes", len(images))

    st.markdown("**Preprocesamiento**")
    p1, p2, p3 = st.columns(3)
    use_clahe    = p1.checkbox("CLAHE (iluminación)", value=True)
    use_denoise  = p2.checkbox("Filtro bilateral (ruido)", value=True)
    use_rotation = p3.checkbox("Corrección de orientación (Hough)", value=False)

    st.markdown("**Detección**")
    d1, d2, d3, d4 = st.columns(4)
    use_yolo   = d1.checkbox("YOLOv11", value=True, help="Detecta objetos con clase COCO")
    yolo_conf  = d2.slider("Confianza YOLO", 0.05, 0.40, 0.10, 0.01)
    min_solid  = d3.slider("Solidez mín. SAM2", 0.1, 0.9, 0.30, 0.05)
    fusion_iou = d4.slider("IoU fusión YOLO+SAM2", 0.15, 0.60, 0.35, 0.05)

    a1, a2, a3 = st.columns(3)
    min_area = a1.slider("Área mín. producto (%)", 0.01, 1.0, 0.08, 0.01)
    max_area = a2.slider("Área máx. (%)", 2.0, 25.0, 18.0, 1.0)

    st.markdown("**Etiquetado MiniCPM-V**")
    label_mode = st.radio(
        "Modo de etiquetado",
        ["Por crop individual (preciso)", "Por imagen completa (resumen rápido)"],
        horizontal=True,
    )
    timeout_s = st.slider("Timeout por llamada (s)", 30, 300, 90, 10)

    # Verificar que Ollama esté disponible con el modelo
    if st.button("🔍 Verificar Ollama + MiniCPM-V"):
        try:
            r = requests.get(f"{ollama_url}/api/tags", timeout=5)
            models = [m["name"] for m in r.json().get("models", [])]
            base = minicpm_model.split(":")[0]
            if any(base in m for m in models):
                st.success(f"✅ `{minicpm_model}` disponible en Ollama.")
            else:
                if models:
                    st.warning(f"⚠️ `{minicpm_model}` no encontrado en Ollama.")
                    st.caption(f"Modelos instalados: {', '.join(models[:10])}")
                else:
                    st.warning(f"⚠️ `{minicpm_model}` no encontrado. Ollama no tiene ningún modelo instalado aún.")
                st.code(f"ollama pull {minicpm_model}", language="bash")
        except Exception as e:
            st.error(f"No se pudo conectar a Ollama en `{ollama_url}`: {e}")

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

# ── Vista previa del preprocesamiento ────────────────────────────────────────
with st.expander("🔬 Vista previa del preprocesamiento (antes / después)", expanded=False):
    st.caption("Verificá el efecto de CLAHE, filtro bilateral y corrección de orientación antes de analizar.")
    prev_sel = st.selectbox("Imagen a previsualizar", images,
                            format_func=lambda x: Path(x).name, key="prev_mcp")
    if st.button("Aplicar preprocesamiento y comparar", key="btn_prev_mcp"):
        from src.preprocessor import ImagePreprocessor
        from config import CACHE_DIR
        import hashlib as _hs
        _orig = cv2.imread(prev_sel)
        _proc = ImagePreprocessor().preprocess(
            _orig, use_clahe=use_clahe, use_denoise=use_denoise, use_rotation=use_rotation
        )
        _pa, _pb = st.columns(2)
        _pa.image(cv2.cvtColor(_orig, cv2.COLOR_BGR2RGB),
                  caption="🔴 Original", width="stretch")
        _pb.image(cv2.cvtColor(_proc, cv2.COLOR_BGR2RGB),
                  caption="🟢 Preprocesada (CLAHE + bilateral" + (" + Hough" if use_rotation else "") + ")",
                  width="stretch")

# ── Helpers ───────────────────────────────────────────────────────────────────
def _iou(a, b):
    ax1,ay1,ax2,ay2 = a;  bx1,by1,bx2,by2 = b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / (union + 1e-9)


def preprocess_img(path: str, use_clahe: bool, use_denoise: bool, use_rotation: bool):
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
                "bbox":       [float(v) for v in box.xyxy[0].tolist()],
                "class_name": yolo.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "source":     "yolo",
                "area_px":    0,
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
            "bbox":       [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
            "area_px":    md["area"],
            "class_name": "producto",
            "confidence": 1.0,
            "source":     "sam2",
        })
    return boxes


def fuse_yolo_sam2(yolo_boxes: list, sam2_boxes: list, iou_thr: float) -> list:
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
                "bbox":       sb["bbox"],
                "class_name": yb["class_name"],
                "confidence": yb["confidence"],
                "source":     "yolo+sam2",
                "area_px":    sb["area_px"],
            })
            matched_sam.add(best_j)
        else:
            fused.append(dict(yb))

    for j, sb in enumerate(sam2_boxes):
        if j not in matched_sam:
            fused.append(dict(sb))

    if not fused:
        return []
    ranked = sorted(fused, key=lambda x: -x["confidence"])
    kept = []
    for cand in ranked:
        if all(_iou(cand["bbox"], k["bbox"]) < iou_thr for k in kept):
            kept.append(cand)
    return kept


def _bgr_to_b64(img_bgr: np.ndarray, max_side: int = 512) -> str:
    """Redimensiona y codifica un recorte BGR a base64 JPEG para Ollama."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


def minicpm_label_crop(crop_bgr: np.ndarray, url: str, model: str, timeout: int) -> str:
    """Pregunta a MiniCPM-V qué producto es un recorte."""
    img_b64 = _bgr_to_b64(crop_bgr, max_side=512)
    prompt = (
        "¿Qué producto de ferretería es este? "
        "Indicá marca y nombre exacto. "
        "Responde solo con: Marca - Nombre del producto"
    )
    try:
        r = requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "images": [img_b64], "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        resp = r.json().get("response", "producto").strip()
        # Tomar primera línea no vacía y truncar
        for line in resp.splitlines():
            line = line.strip()
            if line:
                return line[:100]
        return "producto"
    except Exception:
        return "producto"


def minicpm_label_full(img_bgr: np.ndarray, url: str, model: str, timeout: int) -> str:
    """Pide a MiniCPM-V un resumen de todos los productos en la imagen."""
    img_b64 = _bgr_to_b64(img_bgr, max_side=1024)
    prompt = (
        "Mirá esta imagen de una góndola de ferretería. "
        "Listá TODOS los tipos de productos que ves, con marca y nombre exacto. "
        "Indicá cuántas unidades hay de cada tipo y en qué zona están (arriba, medio, abajo). "
        "Formato: una línea por tipo → 'Marca - Nombre: N unidades (zona)'"
    )
    try:
        r = requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "images": [img_b64], "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"[Error MiniCPM-V: {e}]"


def parse_full_response(raw: str) -> list:
    """Convierte el texto libre de MiniCPM-V en lista de dicts para tabla."""
    prods = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-•*·").strip()
        if not line:
            continue
        # Heurística: detectar "Marca - Nombre: N unidades (zona)"
        zona = "medio"
        for z in ("arriba", "medio", "abajo"):
            if z in line.lower():
                zona = z
                break
        prods.append({"texto": line, "zona": zona})
    return prods


# ── Pipeline de ejecución ─────────────────────────────────────────────────────
if targets:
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

            # Paso 5 — MiniCPM-V etiqueta
            raw_resp = ""
            prods_list = []

            if "imagen completa" in label_mode:
                status.info(f"[{idx+1}/{len(targets)}] MiniCPM-V (imagen completa): **{name}**")
                raw_resp  = minicpm_label_full(img_bgr, ollama_url, minicpm_model, timeout_s)
                prods_list = parse_full_response(raw_resp)

                # Asignar etiquetas a boxes SAM2-only por zona
                for box in boxes:
                    if box["source"] in ("yolo", "yolo+sam2"):
                        continue
                    x1, y1, x2, y2 = box["bbox"]
                    cy = (y1 + y2) / 2 / ih
                    zona_box = "arriba" if cy < 0.33 else ("abajo" if cy > 0.66 else "medio")
                    match = next(
                        (p for p in prods_list if p["zona"] == zona_box),
                        prods_list[0] if prods_list else None,
                    )
                    if match:
                        box["class_name"] = match["texto"][:80]

            else:
                # Crop a crop para SAM2-only
                total = len(boxes)
                for bi, box in enumerate(boxes):
                    if box["source"] in ("yolo", "yolo+sam2"):
                        continue
                    if bi % 3 == 0:
                        status.info(
                            f"[{idx+1}/{len(targets)}] MiniCPM-V crop {bi+1}/{total}: **{name}**"
                        )
                    x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        box["class_name"] = minicpm_label_crop(
                            crop, ollama_url, minicpm_model, timeout_s
                        )
                raw_resp = f"crop mode — {sum(1 for b in boxes if b['source']=='sam2')} crops enviados"

            st.session_state["minicpm_results"][path] = {
                "image":            path,
                "prep_path":        prep_path,
                "num_detections":   len(boxes),
                "detections":       boxes,
                "prods_list":       prods_list,
                "mode":             f"YOLO+SAM2+MiniCPM-V/{minicpm_model}" if use_yolo else f"SAM2+MiniCPM-V/{minicpm_model}",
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
results = st.session_state["minicpm_results"]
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
            for i, d in enumerate(res["detections"]):
                rows.append({
                    "imagen":    Path(path).name, "#": i+1,
                    "producto":  d["class_name"],
                    "fuente":    d.get("source",""),
                    "confianza": round(d.get("confidence",1.0),3),
                    "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                    "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3]),
                    "area_px":   d.get("area_px",0),
                })
        out = str(EXPORTS_DIR / "yolo_sam2_minicpm_resultados.xlsx")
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
                           "resultados_minicpm.csv", "text/csv", use_container_width=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────
counts = [r["num_detections"] for r in results.values()]
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Imágenes",       len(results))
k2.metric("Total prods",    sum(counts))
k3.metric("Promedio",       f"{np.mean(counts):.0f}" if counts else "—")
k4.metric("Máximo",         int(max(counts)) if counts else 0)
k5.metric("YOLO/fusionado", sum(r.get("yolo_count",0) for r in results.values()))
k6.metric("Solo SAM2",      sum(r.get("sam2_only_count",0) for r in results.values()))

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
    prep_path_disp = r.get("prep_path", sel)
    img_bgr  = cv2.imread(prep_path_disp)
    if img_bgr is None:
        img_bgr = cv2.imread(sel)
    img_orig = cv2.imread(sel)

    tab_img, tab_fuente, tab_pre, tab_tabla, tab_llm = st.tabs([
        "🖼️ Imagen anotada", "🔵 Por fuente", "🔬 Preprocesamiento", "📋 Tabla", "🧠 Respuesta MiniCPM-V",
    ])

    with tab_img:
        drawn = img_bgr.copy()
        unique_labels = list(dict.fromkeys(d["class_name"] for d in dets))
        lbl_color = {l: LABEL_COLORS[i % len(LABEL_COLORS)] for i,l in enumerate(unique_labels)}

        for i, d in enumerate(dets):
            x1,y1,x2,y2 = map(int, d["bbox"])
            color = lbl_color.get(d["class_name"], (180,0,220))
            cv2.rectangle(drawn, (x1,y1), (x2,y2), color, 2)
            num = str(i+1)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        h, w = drawn.shape[:2]
        cv2.rectangle(drawn, (w-310,h-44),(w,h),(0,0,0),-1)
        cv2.putText(drawn, f"Total: {len(dets)} productos", (w-305,h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,80), 2)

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
            color = SOURCE_COLORS.get(d.get("source","sam2"), (200,200,200))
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
                "#":         i+1,
                "Producto":  d["class_name"],
                "Fuente":    d.get("source",""),
                "Confianza": round(d.get("confidence",1.0),3),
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

    with tab_llm:
        st.subheader("Respuesta completa de MiniCPM-V")
        raw = r.get("raw_response","")
        if raw:
            st.text_area("Texto generado", value=raw, height=300, disabled=True)
            prods = r.get("prods_list", [])
            if prods:
                st.markdown("**Productos identificados en imagen completa**")
                st.dataframe(pd.DataFrame(prods), width="stretch")
        else:
            st.info("Sin respuesta de imagen completa (modo crop o sin ejecución).")
