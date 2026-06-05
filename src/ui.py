"""
Estilos y componentes compartidos — Universidad Santo Tomás
Paleta institucional: Azul #003087 · Dorado #C49A22
"""
import streamlit as st
from pathlib import Path

# ── Paleta ────────────────────────────────────────────────────────────────────
UST_BLUE   = "#003087"
UST_GOLD   = "#C49A22"
UST_DARK   = "#001d5e"
UST_LIGHT  = "#EEF2F7"
UST_WHITE  = "#FFFFFF"
TEXT_DARK  = "#1a2744"
TEXT_GRAY  = "#6B7280"

LOGO_PATH  = Path(__file__).parent.parent / "assets" / "logo_ust.png"


CSS = f"""
<style>
/* ── Fuente ────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif !important;
}}

/* ── Ocultar branding Streamlit ───────────────────────────────────── */
#MainMenu {{visibility: hidden;}}
footer    {{visibility: hidden;}}

/* ── Fondo principal ──────────────────────────────────────────────── */
.stApp {{
    background: {UST_LIGHT};
}}
.main .block-container {{
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1280px;
}}

/* ── Sidebar ──────────────────────────────────────────────────────── */
[data-testid="stSidebar"] > div:first-child {{
    background: linear-gradient(175deg, {UST_BLUE} 0%, {UST_DARK} 100%);
}}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] .stMarkdown p {{
    color: rgba(255,255,255,0.88) !important;
}}
[data-testid="stSidebarNavItems"] a {{
    color: rgba(255,255,255,0.82) !important;
    border-radius: 8px !important;
    transition: background 0.2s !important;
}}
[data-testid="stSidebarNavItems"] a:hover {{
    background: rgba(196,154,34,0.25) !important;
    color: white !important;
}}
[data-testid="stSidebarNavItems"] a[aria-current="page"] {{
    background: rgba(196,154,34,0.45) !important;
    color: white !important;
    font-weight: 600 !important;
    border-left: 3px solid {UST_GOLD} !important;
}}

/* ── Encabezados ──────────────────────────────────────────────────── */
h1 {{
    color: {UST_BLUE} !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
}}
h2 {{
    color: {UST_BLUE} !important;
    font-weight: 700 !important;
}}
h3 {{
    color: {UST_BLUE} !important;
    font-weight: 600 !important;
}}

/* ── Métricas ─────────────────────────────────────────────────────── */
[data-testid="metric-container"] {{
    background: white !important;
    border-radius: 14px !important;
    padding: 1rem 1.2rem !important;
    box-shadow: 0 2px 12px rgba(0,48,135,0.07) !important;
    border-top: 3px solid {UST_GOLD} !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
}}
[data-testid="metric-container"]:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0,48,135,0.12) !important;
}}
[data-testid="stMetricValue"] {{
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    color: {UST_BLUE} !important;
}}
[data-testid="stMetricLabel"] {{
    font-weight: 500 !important;
    color: {TEXT_GRAY} !important;
}}

/* ── Botones ──────────────────────────────────────────────────────── */
[data-testid="baseButton-primary"] {{
    background: linear-gradient(135deg, {UST_BLUE} 0%, #0050c8 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}}
[data-testid="baseButton-primary"]:hover {{
    background: linear-gradient(135deg, #002570 0%, #003db0 100%) !important;
    box-shadow: 0 6px 16px rgba(0,48,135,0.35) !important;
    transform: translateY(-1px) !important;
}}
[data-testid="baseButton-secondary"] {{
    background: white !important;
    color: {UST_BLUE} !important;
    border: 2px solid {UST_BLUE} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}}
[data-testid="baseButton-secondary"]:hover {{
    background: {UST_LIGHT} !important;
}}

/* ── Tabs ─────────────────────────────────────────────────────────── */
button[data-baseweb="tab"] {{
    font-weight: 500 !important;
    color: {TEXT_GRAY} !important;
    border-radius: 8px 8px 0 0 !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {UST_BLUE} !important;
    font-weight: 700 !important;
    border-bottom: 3px solid {UST_GOLD} !important;
}}

/* ── Expanders ────────────────────────────────────────────────────── */
[data-testid="stExpander"] {{
    border: 1px solid #DCE4F0 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 1px 6px rgba(0,48,135,0.05) !important;
}}
[data-testid="stExpander"] summary {{
    background: #F4F7FC !important;
    font-weight: 600 !important;
    color: {UST_BLUE} !important;
    padding: 0.75rem 1rem !important;
}}

/* ── Inputs / Sliders ─────────────────────────────────────────────── */
[data-testid="stSlider"] [role="slider"] {{
    background: {UST_BLUE} !important;
}}
[data-testid="stSelectbox"] > div > div {{
    border-radius: 8px !important;
    border-color: #C5D2E8 !important;
}}

/* ── Progress bar ─────────────────────────────────────────────────── */
[data-testid="stProgressBar"] > div > div {{
    background: linear-gradient(90deg, {UST_BLUE}, {UST_GOLD}) !important;
    border-radius: 4px !important;
}}

/* ── Dataframes ───────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05) !important;
}}

/* ── Alertas ──────────────────────────────────────────────────────── */
[data-testid="stAlert"] {{
    border-radius: 10px !important;
}}

/* ── Divider ──────────────────────────────────────────────────────── */
hr {{
    border-color: rgba(0,48,135,0.12) !important;
}}

/* ── Imagen anotada: fondo blanco ─────────────────────────────────── */
[data-testid="stImage"] {{
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08) !important;
}}

/* ── Clase de tarjeta reutilizable ────────────────────────────────── */
.ust-card {{
    background: white;
    border-radius: 14px;
    padding: 1.4rem;
    box-shadow: 0 2px 14px rgba(0,48,135,0.08);
    border-left: 4px solid {UST_BLUE};
    margin-bottom: 1rem;
    transition: transform 0.2s, box-shadow 0.2s;
}}
.ust-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0,48,135,0.14);
}}
.ust-card-gold {{
    border-left-color: {UST_GOLD};
}}

/* ── Badge de fuente ──────────────────────────────────────────────── */
.badge {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}}
.badge-blue  {{ background: #E8EFFE; color: {UST_BLUE}; }}
.badge-gold  {{ background: #FDF4DC; color: #8B6800; }}
.badge-green {{ background: #E6F9F0; color: #1a7a4a; }}
</style>
"""


def apply_styles() -> None:
    """Inyecta el CSS institucional. Llamar después de set_page_config()."""
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Agrega logo y marca institucional al sidebar."""
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=140)
        else:
            st.markdown(
                f"<div style='text-align:center;padding:0.5rem 0'>"
                f"<span style='font-size:2.5rem'>🎓</span></div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"""
            <div style="text-align:center;padding:0.2rem 0 0.8rem">
              <p style="font-size:0.85rem;font-weight:700;letter-spacing:0.5px;
                        color:white;margin:0">UNIVERSIDAD SANTO TOMÁS</p>
              <p style="font-size:0.7rem;color:rgba(255,255,255,0.65);margin:2px 0 0">
                Proyecto de Grado · 2026</p>
            </div>
            <hr style="border-color:rgba(196,154,34,0.4);margin:0 0 0.5rem">
            """,
            unsafe_allow_html=True,
        )


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    """Encabezado consistente para todas las páginas."""
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {UST_BLUE} 0%, #0050c8 100%);
            border-radius: 16px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 20px rgba(0,48,135,0.2);
        ">
          <div style="display:flex;align-items:center;gap:1rem">
            {"<span style='font-size:2.2rem'>" + icon + "</span>" if icon else ""}
            <div>
              <h1 style="color:white!important;margin:0;font-size:1.7rem;font-weight:800">
                {title}
              </h1>
              {"<p style='color:rgba(255,255,255,0.8);margin:4px 0 0;font-size:0.95rem'>" + subtitle + "</p>" if subtitle else ""}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
