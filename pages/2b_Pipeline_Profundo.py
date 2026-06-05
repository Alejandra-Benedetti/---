import streamlit as st
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from src.pipeline_multimodal import draw_boxes

st.set_page_config(page_title="Pipeline Multimodal", layout="wide")
from src.ui import apply_styles, sidebar_brand, page_header
apply_styles(); sidebar_brand()
page_header("Pipeline Multimodal Profundo",
            "Preprocesamiento → Detección ×3 → Embeddings → Clasificación → Fusión → Conteo final", "🔬")

for _k, _v in [("images", []), ("pipeline_results", {})]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

if not st.session_state["images"]:
    st.warning("⚠️ Ve a **Carga de Imágenes** primero.")
    st.stop()

images = st.session_state["images"]

# ── Configuración ─────────────────────────────────────────────────────────────
with st.expander("⚙️ Configuración del pipeline", expanded=True):
    st.markdown("**Etapa 1 — Preprocesamiento**")
    c1, c2, c3 = st.columns(3)
    use_clahe    = c1.checkbox("CLAHE (iluminación)", value=True)
    use_denoise  = c2.checkbox("Filtro bilateral (ruido)", value=True)
    use_rotation = c3.checkbox("Corrección de orientación", value=False)

    st.markdown("**Etapa 2 — Detectores activos**")
    d1, d2, d3 = st.columns(3)
    use_yolo = d1.checkbox("YOLOv11", value=True,
                           help="Detección por clases COCO. Rápido y general.")
    use_sahi = d2.checkbox("SAHI Alta Precisión", value=True,
                           help="Tiling 512px. Mejor para productos pequeños/densos.")
    use_sam2 = d3.checkbox("SAM2 (segmentación)", value=True,
                           help="Segmentación clase-agnóstica. Mejor precision de contorno.")

    st.markdown("**Etapa 2 — Umbrales de detección**")
    t1, t2, t3, t4 = st.columns(4)
    conf_thr  = t1.slider("Confianza YOLO/SAHI", 0.05, 0.40, 0.08, 0.01)
    iou_thr   = t2.slider("IoU fusión cross-model", 0.15, 0.60, 0.30, 0.05)
    slice_sz  = t3.select_slider("Tile SAHI (px)", [320, 512, 640], 512)
    sam_solid = t4.slider("Solidez mín. SAM2", 0.10, 0.80, 0.30, 0.05)

    st.markdown("**Etapa 5 — Razonamiento LLM**")
    use_llm = st.checkbox("Activar Qwen2.5-VL (requiere Ollama corriendo)", value=False)

    st.markdown("**Etapa 4 — Categorías para clasificación zero-shot**")
    cats_raw = st.text_area(
        "Una categoría por línea",
        value="\n".join([
            "producto en estantería de ferretería",
            "lata o envase de pintura",
            "herramienta manual",
            "producto de limpieza o químico",
            "material de construcción o fijación",
            "fondo, pared o estante vacío",
        ]),
        height=130,
    )
    categories = [c.strip() for c in cats_raw.strip().splitlines() if c.strip()]

    st.metric("Imágenes en cola", len(images))

cfg = dict(
    clahe=use_clahe, denoise=use_denoise, rotation=use_rotation,
    use_yolo=use_yolo, use_sahi=use_sahi, use_sam2=use_sam2,
    use_llm=use_llm, conf=conf_thr, iou_thr=iou_thr,
    slice_size=slice_sz, sam_solidity=sam_solid,
    categories=categories,
)

# ── Botón de ejecución ────────────────────────────────────────────────────────
col_run1, col_run2 = st.columns([2, 1])
with col_run1:
    run_all = st.button("🚀 Ejecutar Pipeline Completo (todas las imágenes)",
                        type="primary", width="stretch")
with col_run2:
    selected_img = st.selectbox("O procesa solo esta imagen",
                                images,
                                format_func=lambda x: Path(x).name,
                                label_visibility="collapsed")
    run_one = st.button("▶ Procesar esta imagen", width="stretch")

run_targets = images if run_all else ([selected_img] if run_one else [])

@st.cache_resource
def get_pipeline():
    from src.pipeline_multimodal import MultimodalPipeline
    return MultimodalPipeline()

if run_targets:
    pipeline = get_pipeline()
    overall_bar = st.progress(0.0)
    stage_status = st.empty()
    stage_bar    = st.empty()

    for img_idx, img_path in enumerate(run_targets):
        overall_bar.progress((img_idx) / len(run_targets),
                             text=f"Imagen {img_idx+1}/{len(run_targets)}: {Path(img_path).name}")

        def _cb(msg, pct, _path=img_path):
            stage_status.info(f"**{Path(_path).name}** — {msg}")
            stage_bar.progress(pct)

        try:
            result = pipeline.run(img_path, cfg, progress_cb=_cb)
            st.session_state["pipeline_results"][img_path] = result
        except Exception as e:
            st.error(f"Error en {Path(img_path).name}: {e}")
            st.exception(e)

    overall_bar.progress(1.0, text="✅ Pipeline completado")
    stage_status.empty()
    stage_bar.empty()

# ── Resultados ────────────────────────────────────────────────────────────────
results = st.session_state["pipeline_results"]

if not results:
    st.info("Ejecutá el pipeline para ver los resultados.")
    st.stop()

st.divider()

# ── KPIs globales ─────────────────────────────────────────────────────────────
counts = [r["count"]["final_count"] for r in results.values()]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Imágenes procesadas", len(results))
k2.metric("Objetos totales (fusionado)", sum(counts))
k3.metric("Promedio/imagen", f"{np.mean(counts):.1f}" if counts else "—")
k4.metric("Máximo", int(max(counts)) if counts else 0)
k5.metric("Confianza alta", sum(1 for r in results.values() if r["count"]["confidence"] == "alta"))

# ── Tabla resumen ─────────────────────────────────────────────────────────────
summary_rows = []
for path, r in results.items():
    bd = r["count"]["breakdown"]
    summary_rows.append({
        "Imagen": Path(path).name,
        "YOLO": bd["yolo"],
        "SAHI": bd["sahi"],
        "SAM2": bd["sam2"],
        "LLM hint": bd["llm_hint"],
        "Fusionado": bd["fused"],
        "**Final**": r["count"]["final_count"],
        "Confianza": r["count"]["confidence"],
        "Tiempo (s)": r["elapsed_s"],
    })

summary_df = pd.DataFrame(summary_rows)
st.subheader("📋 Resumen de conteos por imagen")
st.dataframe(
    summary_df.sort_values("**Final**", ascending=False).reset_index(drop=True),
    width="stretch",
)

csv = summary_df.to_csv(index=False).encode("utf-8")
st.download_button("📥 Descargar CSV", csv, "pipeline_resultados.csv", "text/csv")

# ── Gráfico de distribución ───────────────────────────────────────────────────
col_g1, col_g2 = st.columns(2)
with col_g1:
    fig = px.bar(
        summary_df.sort_values("**Final**", ascending=False).head(30),
        x="Imagen", y="**Final**",
        title="Conteo final por imagen (top 30)",
        color="Confianza",
        color_discrete_map={"alta": "#4CAF50", "media": "#FF9800", "baja": "#F44336"},
    )
    fig.update_xaxes(tickangle=45, tickfont_size=8)
    st.plotly_chart(fig, width="stretch")
with col_g2:
    # Comparar conteos por modelo
    melted = summary_df[["Imagen", "YOLO", "SAHI", "SAM2", "Fusionado"]].head(20).melt(
        id_vars="Imagen", var_name="Modelo", value_name="Conteo"
    )
    fig2 = px.bar(melted, x="Imagen", y="Conteo", color="Modelo", barmode="group",
                  title="Comparación de detectores (top 20)",
                  color_discrete_map={
                      "YOLO": "#2196F3", "SAHI": "#9C27B0",
                      "SAM2": "#FF9800", "Fusionado": "#4CAF50",
                  })
    fig2.update_xaxes(tickangle=45, tickfont_size=8)
    st.plotly_chart(fig2, width="stretch")

# ── Inspector por imagen ──────────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Inspector por imagen")

inspect_path = st.selectbox(
    "Seleccionar imagen",
    list(results.keys()),
    format_func=lambda x: f"{Path(x).name}  →  {results[x]['count']['final_count']} productos",
)

if inspect_path:
    r = results[inspect_path]
    img_bgr = r["img_bgr"]
    h_img, w_img = img_bgr.shape[:2]

    tab_pre, tab_det, tab_fused, tab_clf, tab_llm = st.tabs([
        "🔬 Preprocesamiento",
        "🎯 Detecciones por modelo",
        "🔗 Fusión cross-model",
        "🏷️ Clasificación de crops",
        "🧠 Razonamiento LLM",
    ])

    # ── Tab 0: Preprocesamiento ───────────────────────────────────────────────
    with tab_pre:
        st.caption("Imagen enviada a los detectores (preprocesada) vs. original.")
        img_orig_pre = cv2.imread(r["image_path"])
        if img_orig_pre is not None:
            cp1, cp2 = st.columns(2)
            cp1.image(cv2.cvtColor(img_orig_pre, cv2.COLOR_BGR2RGB),
                      caption="🔴 Original", width="stretch")
            cp2.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                      caption="🟢 Preprocesada (enviada a YOLO / SAHI / SAM2)", width="stretch")
        else:
            st.info("No se pudo cargar la imagen original.")

    # ── Tab 1: Detecciones por modelo ─────────────────────────────────────────
    with tab_det:
        col_a, col_b, col_c = st.columns(3)
        panels = [
            ("YOLOv11", r["yolo_boxes"], (33, 150, 243)),
            ("SAHI",    r["sahi_boxes"], (156, 39, 176)),
            ("SAM2",    r["sam_boxes"],  (255, 152, 0)),
        ]
        for col, (title, boxes, color) in zip([col_a, col_b, col_c], panels):
            vis = draw_boxes(img_bgr, boxes, color=color)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            col.image(vis_rgb, caption=f"{title}: {len(boxes)} productos",
                      width="stretch")

    # ── Tab 2: Fusión ─────────────────────────────────────────────────────────
    with tab_fused:
        fused_dets = r["fused_detections"]
        fused_boxes = [d["bbox"] for d in fused_dets]
        vis_fused = draw_boxes(img_bgr, fused_boxes, color=(0, 200, 80), thickness=3)

        # Color por fuente de confirmación
        vis_multi = img_bgr.copy()
        for det in fused_dets:
            x1, y1, x2, y2 = map(int, det["bbox"])
            n_conf = len(det.get("confirmed_by", [det["source"]]))
            clr = (0, 200, 80) if n_conf >= 3 else (255, 165, 0) if n_conf == 2 else (0, 120, 255)
            cv2.rectangle(vis_multi, (x1, y1), (x2, y2), clr, 2)
            cv2.putText(vis_multi, f"×{n_conf}", (x1+2, y1+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, clr, 1)

        col_f1, col_f2 = st.columns(2)
        col_f1.image(cv2.cvtColor(vis_fused, cv2.COLOR_BGR2RGB),
                     caption=f"Fusionado: {len(fused_boxes)} productos", width="stretch")
        col_f2.image(cv2.cvtColor(vis_multi, cv2.COLOR_BGR2RGB),
                     caption="Verde=3 modelos · Naranja=2 · Azul=1", width="stretch")

        bd = r["count"]["breakdown"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("YOLO", bd["yolo"])
        m2.metric("SAHI", bd["sahi"])
        m3.metric("SAM2", bd["sam2"])
        m4.metric("Fusionado", bd["fused"])
        conf_color = {"alta": "✅", "media": "⚠️", "baja": "❌"}
        m5.metric("Confianza", f"{conf_color.get(r['count']['confidence'], '')} {r['count']['confidence']}")

    # ── Tab 3: Clasificación zero-shot ────────────────────────────────────────
    with tab_clf:
        labels = r.get("classifications", [])
        crops  = r.get("crops", [])
        if labels and crops:
            from collections import Counter
            label_counts = Counter(labels)
            st.subheader(f"Distribución de categorías — {len(labels)} productos")
            df_cats = pd.DataFrame(label_counts.items(),
                                   columns=["Categoría", "Conteo"]).sort_values("Conteo", ascending=False)
            col_pie, col_tbl = st.columns([1, 1])
            with col_pie:
                fig_pie = px.pie(df_cats, names="Categoría", values="Conteo",
                                 title="Distribución por categoría",
                                 color_discrete_sequence=px.colors.qualitative.Set2)
                st.plotly_chart(fig_pie, width="stretch")
            with col_tbl:
                st.dataframe(df_cats.reset_index(drop=True), width="stretch")

            # Mostrar grid de crops con etiqueta
            st.markdown("**Crops clasificados (primeros 24)**")
            cols_per_row = 6
            for row_i in range(0, min(len(crops), 24), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for ci, (col, idx) in enumerate(zip(row_cols, range(row_i, min(row_i + cols_per_row, len(crops))))):
                    if idx < len(crops):
                        crop_rgb = cv2.cvtColor(crops[idx], cv2.COLOR_BGR2RGB)
                        short_lbl = labels[idx].split()[0] if idx < len(labels) else "?"
                        col.image(crop_rgb, caption=short_lbl, width="content")
        else:
            st.info("No hay clasificaciones disponibles para esta imagen.")

    # ── Tab 4: LLM Reasoning ─────────────────────────────────────────────────
    with tab_llm:
        reasoning = r.get("reasoning", {})
        desc = reasoning.get("description", "")
        hint = reasoning.get("count_hint", 0)
        if desc:
            st.subheader("Descripción generada por Qwen2.5-VL")
            st.write(desc)
            if hint:
                st.metric("Estimación de conteo (LLM)", hint)
        else:
            st.info("LLM no activo o Ollama no disponible. Activá la opción en configuración.")
