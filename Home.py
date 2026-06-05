import warnings, logging
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)

import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="GRADO — Universidad Santo Tomás",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui import apply_styles, sidebar_brand, UST_BLUE, UST_GOLD
apply_styles()
sidebar_brand()

# ── Session state ─────────────────────────────────────────────────────────────
defaults = {
    "images": [], "detections": {}, "segmentations": {},
    "embeddings": None, "cluster_labels": None, "indexer": None,
    "tracks": {}, "stats_df": None, "descriptions": {}, "predictor": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

from config import INPUT_DIR
if not st.session_state["images"]:
    existing = (sorted(INPUT_DIR.glob("*.jpg")) +
                sorted(INPUT_DIR.glob("*.jpeg")) +
                sorted(INPUT_DIR.glob("*.png")))
    if existing:
        st.session_state["images"] = [str(p) for p in existing]

# ── Hero ──────────────────────────────────────────────────────────────────────
logo_path = Path("assets/logo_ust.png")
col_logo, col_hero = st.columns([1, 5])
with col_logo:
    if logo_path.exists():
        st.image(str(logo_path), width=110)
    else:
        st.markdown("<div style='font-size:4rem;text-align:center'>🎓</div>",
                    unsafe_allow_html=True)
with col_hero:
    st.markdown(
        f"""
        <div style="padding: 0.4rem 0">
          <p style="margin:0;font-size:0.85rem;font-weight:600;
                    color:{UST_GOLD};letter-spacing:1.5px;text-transform:uppercase">
            Universidad Santo Tomás · Proyecto de Grado 2026
          </p>
          <h1 style="margin:4px 0 6px;font-size:2.1rem;color:{UST_BLUE};font-weight:800;
                     line-height:1.2">
            Sistema de Análisis Estadístico<br>de Imágenes de Góndolas
          </h1>
          <p style="color:#4A5568;font-size:1rem;margin:0;max-width:680px">
            Pipeline multimodal de visión computacional para el análisis automatizado
            de productos en estanterías de ferretería, combinando detección, segmentación,
            embeddings visuales y modelos predictivos.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

# ── Pipeline visual ───────────────────────────────────────────────────────────
st.markdown(
    f"<h2 style='margin-bottom:1rem'>Pipeline de Inteligencia Artificial</h2>",
    unsafe_allow_html=True,
)

pipeline_steps = [
    ("🎯", "YOLOv11",      "Detección de objetos",          UST_BLUE,  "#E8EFFE"),
    ("✂️", "SAM2",          "Segmentación de máscaras",       UST_BLUE,  "#E8EFFE"),
    ("✨", "Gemini 2.5",    "Identificación multimodal",      "#6B21A8", "#F3E8FF"),
    ("🤖", "MiniCPM-V 2.5","Análisis local (Ollama)",        "#065F46", "#D1FAE5"),
    ("🔮", "SigLIP2",       "Embeddings visuales",            "#0F766E", "#CCFBF1"),
    ("🔍", "FAISS",         "Similitud y clustering",         "#0369A1", "#E0F2FE"),
    ("📈", "XGBoost",       "Modelo predictivo",              "#92400E", "#FEF3C7"),
    ("🧩", "SHAP",          "Explicabilidad del modelo",      "#7C3AED", "#EDE9FE"),
    ("📝", "Qwen2.5-VL",    "Generación de reportes",         "#BE185D", "#FCE7F3"),
]

cols = st.columns(len(pipeline_steps))
for col, (icon, name, desc, color, bg) in zip(cols, pipeline_steps):
    col.markdown(
        f"""
        <div style="
            background:{bg};
            border-radius:14px;
            padding:1rem 0.6rem;
            text-align:center;
            border-top:3px solid {color};
            height:130px;
            display:flex;flex-direction:column;
            align-items:center;justify-content:center;
            box-shadow:0 2px 8px rgba(0,0,0,0.06);
            transition: transform 0.2s;
        ">
          <div style="font-size:1.6rem;margin-bottom:0.3rem">{icon}</div>
          <div style="font-weight:700;font-size:0.82rem;color:{color};
                      line-height:1.2;margin-bottom:0.25rem">{name}</div>
          <div style="font-size:0.68rem;color:#6B7280;line-height:1.3">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

# ── KPIs de estado ────────────────────────────────────────────────────────────
st.markdown(f"<h2>Estado del Sistema</h2>", unsafe_allow_html=True)

n_imgs   = len(st.session_state["images"])
n_dets   = len(st.session_state["detections"])
n_segs   = len(st.session_state["segmentations"])
has_emb  = st.session_state["embeddings"] is not None
has_stat = st.session_state["stats_df"] is not None
has_mod  = st.session_state["predictor"] is not None

k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("📷 Imágenes",     n_imgs,  delta="cargadas"   if n_imgs  else None)
k2.metric("🎯 Detectadas",   n_dets,  delta="procesadas" if n_dets  else None)
k3.metric("✂️ Segmentadas",  n_segs,  delta="listas"     if n_segs  else None)
k4.metric("🔮 Embeddings",   "✅ Sí"  if has_emb  else "⏳ Pendiente")
k5.metric("📊 Estadísticas", "✅ Sí"  if has_stat else "⏳ Pendiente")
k6.metric("🌲 Modelo",       "✅ Sí"  if has_mod  else "⏳ Pendiente")

st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

# ── Guía de flujo de trabajo ──────────────────────────────────────────────────
st.markdown(f"<h2>Flujo de Trabajo</h2>", unsafe_allow_html=True)

workflow = [
    ("1", "📁", "Carga de Imágenes",        "Subí las fotos de las góndolas (JPG / PNG)",               "pages/1_Carga_de_Imagenes.py"),
    ("2", "🎯", "Detección básica",          "Detectá productos con YOLOv11, SAHI o SAM2",               "pages/2_Deteccion.py"),
    ("3", "🔬", "Pipeline Multimodal",       "Pipeline completo: 3 detectores + fusión + LLM",           "pages/2b_Pipeline_Profundo.py"),
    ("4", "✨", "YOLO + SAM2 + Gemini",      "Detección precisa con Gemini API (requiere clave)",        "pages/2c_Gemini_Vision.py"),
    ("5", "🤖", "YOLO + SAM2 + MiniCPM-V",  "Detección local 100% gratuita vía Ollama",                "pages/2d_MiniCPM_Vision.py"),
    ("6", "📊", "Análisis Estadístico",      "Histogramas, distribuciones y métricas visuales",          "pages/5_Analisis_Estadistico.py"),
    ("7", "🌲", "Modelo Predictivo",         "XGBoost + SHAP para predicción de conteo",                 "pages/6_Modelo_Predictivo.py"),
    ("8", "📝", "Reporte Final",             "Exportá resultados en Excel y genera descripciones IA",    "pages/7_Reporte.py"),
]

cols_wf = st.columns(2)
for i, (num, icon, name, desc, _) in enumerate(workflow):
    col = cols_wf[i % 2]
    col.markdown(
        f"""
        <div class="ust-card {"ust-card-gold" if int(num) in (4,5) else ""}">
          <div style="display:flex;align-items:flex-start;gap:0.9rem">
            <div style="
                background:{"rgba(196,154,34,0.15)" if int(num) in (4,5) else "rgba(0,48,135,0.08)"};
                border-radius:10px;
                width:38px;height:38px;
                display:flex;align-items:center;justify-content:center;
                font-size:1.3rem;flex-shrink:0
            ">{icon}</div>
            <div>
              <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:2px">
                <span style="
                    background:{"rgba(196,154,34,0.2)" if int(num) in (4,5) else "rgba(0,48,135,0.1)"};
                    color:{"#8B6800" if int(num) in (4,5) else "{UST_BLUE}"};
                    border-radius:20px;padding:1px 8px;
                    font-size:0.7rem;font-weight:700
                ">Paso {num}</span>
                <span style="font-weight:700;color:#1a2744;font-size:0.95rem">{name}</span>
              </div>
              <p style="margin:0;font-size:0.82rem;color:#6B7280">{desc}</p>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# ── Banner de inicio / estado ─────────────────────────────────────────────────
if n_imgs > 0:
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #003087 0%, #0050c8 100%);
            border-radius: 14px; padding: 1.2rem 1.8rem;
            display: flex; align-items: center; gap: 1rem;
            box-shadow: 0 4px 16px rgba(0,48,135,0.2);
        ">
          <span style="font-size:2rem">✅</span>
          <div>
            <p style="color:white;font-weight:700;font-size:1.05rem;margin:0">
              {n_imgs} imágenes cargadas y listas para procesar
            </p>
            <p style="color:rgba(255,255,255,0.75);font-size:0.85rem;margin:4px 0 0">
              Navegá por el menú lateral para continuar el pipeline.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div style="
            background: white;
            border: 2px dashed {UST_GOLD};
            border-radius: 14px; padding: 1.2rem 1.8rem;
            display: flex; align-items: center; gap: 1rem;
        ">
          <span style="font-size:2rem">👈</span>
          <div>
            <p style="color:{UST_BLUE};font-weight:700;font-size:1.05rem;margin:0">
              Comenzá en <strong>Carga de Imágenes</strong>
            </p>
            <p style="color:#6B7280;font-size:0.85rem;margin:4px 0 0">
              Subí las fotos de las góndolas de ferretería para iniciar el análisis.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style="
        text-align:center;
        padding: 1rem;
        border-top: 1px solid rgba(0,48,135,0.12);
        color: #9CA3AF;
        font-size: 0.78rem;
    ">
      Universidad Santo Tomás · Proyecto de Grado 2026 ·
      Sistema de Análisis Estadístico de Imágenes Digitales
    </div>
    """,
    unsafe_allow_html=True,
)
