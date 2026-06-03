import streamlit as st
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from collections import Counter
import re, json

st.set_page_config(page_title="Gemini Vision", layout="wide")
st.title("✨ Detección Híbrida — SAM2 + Gemini")
st.caption("SAM2 detecta y ubica cada producto · Gemini identifica el nombre de cada uno")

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

    c5, c6, c7 = st.columns(3)
    min_solid  = c5.slider("Solidez mín. SAM2", 0.1, 0.9, 0.30, 0.05)
    label_mode = c6.radio("Etiquetado Gemini",
                          ["Por imagen completa (rápido)", "Por crop individual (preciso, lento)"])
    c7.metric("Imágenes", len(images))

    if not api_key:
        st.info("Ingresá la API key de Gemini. [Obtené una gratis en Google AI Studio →](https://aistudio.google.com/api-keys?project=gen-lang-client-0597473435)")
        st.stop()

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

# ── Prompt Gemini para identificar desde imagen completa ──────────────────────
PROMPT_FULL = """Mirá esta imagen de una góndola de ferretería.
Listá TODOS los tipos de productos que ves, con marca y nombre exacto.
Indicá cuántas unidades hay de cada tipo y en qué zona están.
JSON sin markdown:
{"productos":[{"marca":"...","nombre":"...","cantidad":N,"zona":"arriba|medio|abajo"}],"total":N}"""

PROMPT_CROP = """¿Qué producto es este? Indicá marca y nombre exacto.
Respondé solo con JSON: {"marca":"...","nombre":"..."}"""

def run_sam2_detection(path, min_a, max_a, min_s):
    """Corre SAM2 + filtros geométricos sobre la imagen y devuelve boxes."""
    from ultralytics import SAM
    from src.precise_detector import filter_sam_masks

    @st.cache_resource
    def load_sam():
        return SAM("sam2.1_t.pt")

    sam = load_sam()
    results = sam(path, verbose=False)
    img_bgr = cv2.imread(path)
    ih, iw = img_bgr.shape[:2]

    raw_masks = []
    for r in results:
        if r.masks is not None:
            for m in r.masks.data:
                arr = m.cpu().numpy().astype(bool)
                raw_masks.append({"mask": arr, "area": int(arr.sum())})

    filtered = filter_sam_masks(
        raw_masks, (ih, iw),
        min_area_ratio=min_a/100,
        max_area_ratio=max_a/100,
        min_solidity=min_s,
    )

    boxes = []
    for md in filtered:
        ys, xs = np.where(md["mask"])
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()), int(ys.max())
        boxes.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "area_px": md["area"],
            "class_name": "producto",
            "confidence": 1.0,
        })
    return boxes, img_bgr

def resize_for_gemini(img_pil, max_side: int = 1024):
    """Redimensiona la imagen al tamaño máximo aceptado por la API sin distorsión."""
    w, h = img_pil.size
    if max(w, h) <= max_side:
        return img_pil
    scale = max_side / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return img_pil.resize((new_w, new_h))

def gemini_call(client, model_name, contents, max_tokens=4096, retries=3):
    """Llamada a Gemini con retry. Maneja 429 esperando el tiempo sugerido."""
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
            # 429 quota diaria — no tiene sentido reintentar
            if "429" in err_str and "PerDay" in err_str:
                raise
            # 429 por minuto — esperar el tiempo sugerido por la API
            if "429" in err_str:
                match = _re.search(r'retryDelay.*?(\d+)s', err_str)
                wait = int(match.group(1)) + 2 if match else 60
                time.sleep(min(wait, 120))
            else:
                time.sleep(2 ** attempt)
    raise last_exc

def gemini_label_full(img_pil, client, model_name):
    """Pide a Gemini que identifique todos los productos en la imagen completa."""
    img_small = resize_for_gemini(img_pil, max_side=1024)
    raw = gemini_call(client, model_name, [img_small, PROMPT_FULL], max_tokens=4096)
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    try:
        data = json.loads(cleaned)
    except Exception:
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        data = json.loads(m.group()) if m else {}
    return data.get("productos", []), raw

def gemini_label_crop(crop_bgr, client, model_name):
    """Pide a Gemini que identifique UN producto desde su crop."""
    from PIL import Image as PILImage
    pil = PILImage.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    pil = resize_for_gemini(pil, max_side=512)
    try:
        raw = gemini_call(client, model_name, [pil, PROMPT_CROP], max_tokens=256)
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
        data = json.loads(cleaned)
        return f"{data.get('marca','')} {data.get('nombre','')}".strip()
    except Exception:
        return "producto"

if targets:
    from google import genai
    from PIL import Image as PILImage
    from config import CACHE_DIR

    client = genai.Client(api_key=api_key)
    bar = st.progress(0.0)
    status = st.empty()

    for idx, path in enumerate(targets):
        name = Path(path).name
        status.info(f"[{idx+1}/{len(targets)}] SAM2 detectando: **{name}**")

        try:
            # ── Paso 1: SAM2 detecta todos los productos ──────────────────────
            boxes, img_bgr = run_sam2_detection(path, min_area, max_area, min_solid)
            ih, iw = img_bgr.shape[:2]

            # ── Paso 2: Gemini identifica los productos ───────────────────────
            img_pil = PILImage.open(path).convert("RGB")

            if "imagen completa" in label_mode:
                status.info(f"[{idx+1}/{len(targets)}] Gemini identificando productos: **{name}**")
                prods_gemini, raw_resp = gemini_label_full(img_pil, client, model)

                # Asignar etiquetas a boxes por zona (arriba/medio/abajo)
                for box in boxes:
                    x1,y1,x2,y2 = box["bbox"]
                    cy = (y1+y2)/2 / ih
                    zona_box = "arriba" if cy < 0.33 else ("abajo" if cy > 0.66 else "medio")
                    # Buscar producto Gemini de la misma zona
                    match = next(
                        (p for p in prods_gemini if p.get("zona","") == zona_box),
                        prods_gemini[0] if prods_gemini else None
                    )
                    if match:
                        box["class_name"] = f"{match.get('marca','')} {match.get('nombre','')}".strip()
            else:
                # Por crop: más lento pero más preciso
                raw_resp = "crop mode"
                prods_gemini = []
                total = len(boxes)
                for bi, box in enumerate(boxes):
                    if bi % 5 == 0:
                        status.info(f"[{idx+1}/{len(targets)}] Gemini crop {bi+1}/{total}: **{name}**")
                    x1,y1,x2,y2 = [int(v) for v in box["bbox"]]
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        box["class_name"] = gemini_label_crop(crop, client, model)

            # ── Guardar resultado ─────────────────────────────────────────────
            st.session_state["gemini_results"][path] = {
                "image": path,
                "num_detections": len(boxes),
                "detections": boxes,
                "productos_unicos": prods_gemini,
                "mode": f"SAM2+Gemini/{model}",
                "raw_response": raw_resp,
            }

        except Exception as e:
            st.error(f"Error en {name}: {e}")
            st.exception(e)

        bar.progress((idx+1)/len(targets))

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
                    "imagen": img_name, "#": i+1,
                    "producto": d["class_name"],
                    "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                    "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3]),
                    "area_px": d.get("area_px",0),
                })
        out = str(EXPORTS_DIR / "sam2_gemini_resultados.xlsx")
        pd.DataFrame(rows).to_excel(out, index=False)
        st.success(f"✅ `{out}`")
with col_s2:
    rows_csv = []
    for path, res in results.items():
        for d in res["detections"]:
            rows_csv.append({"imagen": Path(path).name, "producto": d["class_name"],
                             "x1": int(d["bbox"][0]), "y1": int(d["bbox"][1]),
                             "x2": int(d["bbox"][2]), "y2": int(d["bbox"][3])})
    if rows_csv:
        st.download_button("📥 Descargar CSV", pd.DataFrame(rows_csv).to_csv(index=False).encode(),
                           "resultados.csv", "text/csv", use_container_width=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────
counts = [r["num_detections"] for r in results.values()]
k1,k2,k3,k4 = st.columns(4)
k1.metric("Imágenes",   len(results))
k2.metric("Total prods", sum(counts))
k3.metric("Promedio",   f"{np.mean(counts):.0f}" if counts else "—")
k4.metric("Máximo",     int(max(counts)) if counts else 0)

# ── Inspector ─────────────────────────────────────────────────────────────────
st.subheader("🔍 Inspector")
sel = st.selectbox("Imagen", list(results.keys()),
                   format_func=lambda x: f"{Path(x).name}  →  {results[x]['num_detections']} prods")

if sel:
    r      = results[sel]
    dets   = r["detections"]
    img_bgr = cv2.imread(sel)

    tab_img, tab_tabla, tab_json = st.tabs(["🖼️ Imagen anotada","📋 Tabla","🔧 JSON"])

    with tab_img:
        drawn = img_bgr.copy()
        COLORS = [(180,0,220),(0,150,255),(0,200,80),(255,120,0),(220,20,60),(0,180,180),(255,200,0)]
        unique_labels = list(dict.fromkeys(d["class_name"] for d in dets))
        lbl_color = {l: COLORS[i%len(COLORS)] for i,l in enumerate(unique_labels)}

        for i, d in enumerate(dets):
            x1,y1,x2,y2 = map(int, d["bbox"])
            color = lbl_color.get(d["class_name"], (180,0,220))
            cv2.rectangle(drawn, (x1,y1),(x2,y2), color, 2)
            num = str(i+1)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            cv2.putText(drawn, num, (x1+2,y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        h,w = drawn.shape[:2]
        cv2.rectangle(drawn,(w-270,h-44),(w,h),(0,0,0),-1)
        cv2.putText(drawn,f"Total: {len(dets)} productos",(w-265,h-14),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,(180,0,220),2)

        col_i, col_l = st.columns([3,1])
        with col_i:
            st.image(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB),
                     caption=f"{Path(sel).name} — {len(dets)} productos — Modo: {r['mode']}",
                     width="stretch")
        with col_l:
            st.markdown("**Leyenda**")
            for lbl, clr in lbl_color.items():
                cnt = sum(1 for d in dets if d["class_name"]==lbl)
                hex_c = f"#{clr[2]:02x}{clr[1]:02x}{clr[0]:02x}"
                st.markdown(
                    f'<span style="background:{hex_c};padding:2px 8px;border-radius:3px;'
                    f'color:white;font-size:12px">■</span> {lbl} <b>({cnt})</b>',
                    unsafe_allow_html=True)

    with tab_tabla:
        c1,c2 = st.columns(2)
        with c1:
            df_det = pd.DataFrame([{"#":i+1,"Producto":d["class_name"],
                                    "X1":int(d["bbox"][0]),"Y1":int(d["bbox"][1]),
                                    "X2":int(d["bbox"][2]),"Y2":int(d["bbox"][3])}
                                   for i,d in enumerate(dets)])
            st.dataframe(df_det, width="stretch", height=450)
            st.download_button("📥 CSV detalle", df_det.to_csv(index=False).encode(),
                               f"detalle_{Path(sel).stem}.csv", "text/csv")
        with c2:
            df_sum = pd.DataFrame(Counter(d["class_name"] for d in dets).items(),
                                  columns=["Producto","Cantidad"]).sort_values("Cantidad",ascending=False)
            df_sum["% total"] = (df_sum["Cantidad"]/len(dets)*100).round(1)
            st.dataframe(df_sum, width="stretch", height=300)
            fig = px.pie(df_sum, names="Producto", values="Cantidad",
                         title="Composición", color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, width="stretch")

    with tab_json:
        st.code(r.get("raw_response",""), language="json")
