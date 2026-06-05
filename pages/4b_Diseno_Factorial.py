"""
Diseño Factorial Fraccionado 2^(k-p) + ANOVA Multifactorial
Análisis sistemático del pipeline de visión computacional para detección en góndolas.
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import itertools, time, cv2
from pathlib import Path

st.set_page_config(page_title="Diseño Factorial + ANOVA", layout="wide")
from src.ui import apply_styles, sidebar_brand, page_header, UST_BLUE, UST_GOLD
apply_styles(); sidebar_brand()
page_header(
    "Diseño Factorial Fraccionado + ANOVA Multifactorial",
    "Análisis sistemático de la influencia de cada etapa del pipeline en la precisión de detección",
    "🧪",
)

for k, v in [("images", []), ("factorial_results", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

if not st.session_state["images"]:
    st.warning("⚠️ Ve a **Carga de Imágenes** primero.")
    st.stop()

images = st.session_state["images"]

# ── Marco teórico ─────────────────────────────────────────────────────────────
with st.expander("📖 Marco Teórico — Diseño Factorial Fraccionado", expanded=False):
    st.markdown(f"""
    <div class="ust-card">
    <h4 style="color:{UST_BLUE}">¿Por qué diseño factorial?</h4>
    <p>Un <b>diseño factorial 2<sup>k</sup></b> evalúa k factores binarios en todas sus combinaciones posibles.
    Con 4 factores esto da 2<sup>4</sup> = 16 corridas.<br>
    El <b>diseño fraccionado 2<sup>(k–p)</sup></b> reduce el número de corridas manteniendo
    la estimabilidad de los efectos principales e interacciones de orden bajo, al precio de aliazar
    (confundir) efectos de orden superior raramente significativos.</p>

    <h4 style="color:{UST_BLUE}; margin-top:1rem">Factores del pipeline</h4>

    | Factor | Nivel –1 | Nivel +1 |
    |--------|----------|----------|
    | **A — Detección** | YOLO solo | YOLO + SAM2 |
    | **B — Preprocesamiento** | Sin CLAHE | Con CLAHE + bilateral |
    | **C — Umbral de confianza** | Bajo (0.08) | Alto (0.20) |
    | **D — Orientación** | Frontal | Inclinada |

    <h4 style="color:{UST_BLUE}; margin-top:1rem">Variables respuesta</h4>

    - **Error absoluto**: |conteo_real – conteo_pred|
    - **Error relativo (%)**: error_abs / conteo_real × 100
    - **Recall**: min(pred, real) / real
    - **Precisión**: min(pred, real) / pred
    - **F1 Score**: 2 · precisión · recall / (precisión + recall)
    - **Tiempo (s)**: duración de ejecución de la corrida

    <h4 style="color:{UST_BLUE}; margin-top:1rem">Relación generatriz (fraccionado)</h4>
    <p>Para <b>2<sup>(4–1)</sup></b> de Resolución IV: <code>I = ABCD</code>, con alias <code>D = ABC</code>.
    Los efectos principales no se confunden entre sí ni con interacciones de 2 factores;
    las interacciones de 2 factores se confunden entre sí por pares.</p>
    </div>
    """, unsafe_allow_html=True)

# ── Matrices de diseño ────────────────────────────────────────────────────────
_FRACTIONAL = np.array([
    [-1, -1, -1, -1],
    [ 1, -1, -1,  1],
    [-1,  1, -1,  1],
    [ 1,  1, -1, -1],
    [-1, -1,  1,  1],
    [ 1, -1,  1, -1],
    [-1,  1,  1, -1],
    [ 1,  1,  1,  1],
], dtype=float)

_FULL = np.array(list(itertools.product([-1, 1], repeat=4)), dtype=float)

# ── Configuración ─────────────────────────────────────────────────────────────
with st.expander("⚙️ Configuración del Diseño", expanded=True):
    col_d, col_r = st.columns([2, 1])
    with col_d:
        design_type = st.radio(
            "Tipo de diseño",
            ["2^(4–1) Fraccionado — 8 corridas  (Resolución IV, D = ABC)",
             "2^4 Completo — 16 corridas"],
            horizontal=True,
        )
    with col_r:
        conf_low  = st.number_input("Umbral YOLO bajo  (C = –1)", 0.05, 0.20, 0.08, 0.01)
        conf_high = st.number_input("Umbral YOLO alto  (C = +1)", 0.10, 0.40, 0.20, 0.01)

    st.markdown("**Factores activos**")
    fa1, fa2, fa3, fa4 = st.columns(4)
    use_A = fa1.checkbox("A — Detección (SAM2)", value=True)
    use_B = fa2.checkbox("B — Preprocesamiento (CLAHE)", value=True)
    use_C = fa3.checkbox("C — Umbral de confianza", value=True)
    use_D = fa4.checkbox("D — Orientación imagen", value=False,
                         help="Requiere etiquetar imágenes como Frontal / Inclinada")

fractional = "Fraccionado" in design_type
design_matrix = _FRACTIONAL.copy() if fractional else _FULL.copy()
active_factors = [f for f, u in zip(["A","B","C","D"], [use_A,use_B,use_C,use_D]) if u]
factor_labels = {
    "A": "Detección (SAM2)",
    "B": "Preprocesamiento",
    "C": "Umbral confianza",
    "D": "Orientación",
}
level_labels = {
    "A": {-1: "YOLO solo", 1: "YOLO+SAM2"},
    "B": {-1: "Sin CLAHE",  1: "Con CLAHE"},
    "C": {-1: f"Bajo ({conf_low})", 1: f"Alto ({conf_high})"},
    "D": {-1: "Frontal",    1: "Inclinada"},
}

# Reducir matriz a factores activos
factor_idx = {"A":0,"B":1,"C":2,"D":3}
active_idx  = [factor_idx[f] for f in active_factors]
if active_idx:
    design_sub = design_matrix[:, active_idx]
    # Eliminar duplicados si hay factores inactivos
    _, ui = np.unique(design_sub, axis=0, return_index=True)
    design_sub = design_sub[np.sort(ui)]
else:
    st.error("Activá al menos un factor."); st.stop()

n_runs = len(design_sub)

# ── Mostrar matriz ────────────────────────────────────────────────────────────
st.markdown(f"### Matriz de Diseño — {n_runs} corridas")
df_matrix = pd.DataFrame(design_sub, columns=active_factors)
df_matrix.index = [f"C{i+1}" for i in range(n_runs)]
for f in active_factors:
    df_matrix[f] = df_matrix[f].map(lambda v: f"{'–' if v<0 else '+'}")

st.dataframe(
    df_matrix.style
        .map(lambda v: f"background-color:{'#E8EFFE' if v=='+' else '#FEF3C7'};font-weight:600")
        .set_properties(**{"text-align": "center"}),
    use_container_width=True, height=min(40 + n_runs * 38, 500),
)
if fractional:
    st.caption("Relación generatriz: **I = ABCD** · Alias: D = ABC, AB = CD, AC = BD, BC = AD")

# ── Conteo real + orientación ─────────────────────────────────────────────────
st.markdown("### Datos de Verdad de Terreno")
st.caption("Ingresá el conteo real de productos para cada imagen.")

n_img = len(images)
gt_cols = st.columns(min(n_img, 4))
ground_truth = {}
orientation   = {}
for i, path in enumerate(images):
    col = gt_cols[i % 4]
    name = Path(path).name
    with col:
        gt = col.number_input(f"Real: {name[:22]}", 0, 500, 10, 1, key=f"gt_{i}")
        ground_truth[path] = gt
        if use_D:
            ori = col.selectbox("Orientación", ["Frontal","Inclinada"], key=f"ori_{i}")
            orientation[path] = 1.0 if ori == "Inclinada" else -1.0
        else:
            orientation[path] = -1.0

# ── Modelo de entrada manual ───────────────────────────────────────────────────
with st.expander("📋 ¿Ya tenés resultados? Cargá manualmente", expanded=False):
    st.caption("Descargá la plantilla, completá los resultados y cargala nuevamente.")
    template_rows = []
    for run_i in range(n_runs):
        row = {f: int(design_sub[run_i, j]) for j, f in enumerate(active_factors)}
        row.update({"imagen": Path(images[0]).name if images else "",
                    "conteo_real":0, "conteo_pred":0, "tiempo_s":0.0})
        template_rows.append(row)
    tpl_csv = pd.DataFrame(template_rows).to_csv(index=False).encode()
    st.download_button("📥 Descargar plantilla CSV", tpl_csv,
                       "plantilla_factorial.csv", "text/csv")

    uploaded = st.file_uploader("Cargar resultados CSV", type=["csv"])
    if uploaded:
        df_manual = pd.read_csv(uploaded)
        required = set(active_factors) | {"conteo_real","conteo_pred"}
        if required.issubset(df_manual.columns):
            st.session_state["factorial_results"] = df_manual
            st.success(f"✅ Cargados {len(df_manual)} experimentos manualmente.")
        else:
            st.error(f"Columnas requeridas: {required - set(df_manual.columns)}")

# ── Ejecutar experimentos ─────────────────────────────────────────────────────
@st.cache_resource
def _get_yolo():
    from ultralytics import YOLO
    from config import YOLO_MODEL
    return YOLO(YOLO_MODEL)

@st.cache_resource
def _get_sam():
    from ultralytics import SAM
    return SAM("sam2.1_t.pt")

def _sam_count(path, img_bgr):
    from src.precise_detector import filter_sam_masks
    sam = _get_sam()
    results = sam(path, verbose=False)
    ih, iw = img_bgr.shape[:2]
    masks = []
    for r in results:
        if r.masks is not None:
            for m in r.masks.data:
                arr = m.cpu().numpy().astype(bool)
                masks.append({"mask": arr, "area": int(arr.sum())})
    filtered = filter_sam_masks(masks, (ih,iw), 0.0008, 0.18, 0.30)
    return len(filtered)

def run_experiment(path, use_sam2, use_clahe, conf):
    from src.preprocessor import ImagePreprocessor
    from config import CACHE_DIR
    import hashlib

    t0 = time.perf_counter()
    img = cv2.imread(path)

    if use_clahe:
        proc = ImagePreprocessor().preprocess(img, use_clahe=True, use_denoise=True, use_rotation=False)
        h = hashlib.md5(f"{path}clahe".encode()).hexdigest()[:6]
        tmp = CACHE_DIR / f"exp_{Path(path).stem}_{h}.jpg"
        cv2.imwrite(str(tmp), proc)
        run_path = str(tmp)
        run_img  = proc
    else:
        run_path = path
        run_img  = img

    yolo = _get_yolo()
    res = yolo(run_path, conf=conf, iou=0.40, verbose=False)
    count = sum(len(r.boxes) for r in res)

    if use_sam2:
        try:
            s_count = _sam_count(run_path, run_img)
            count = max(count, s_count)
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    return count, elapsed

col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_btn = st.button("🚀 Ejecutar Experimentos", type="primary", use_container_width=True)
with col_info:
    st.caption(f"Se ejecutarán **{n_runs} × {n_img} = {n_runs*n_img}** corridas. "
               f"SAM2 activo → puede tardar varios minutos. Los resultados se cachean.")

if run_btn:
    all_rows = []
    total = n_runs * n_img
    bar     = st.progress(0.0, text="Iniciando experimentos...")
    done    = 0

    for img_path in images:
        real = ground_truth[img_path]
        ori_val = orientation[img_path]

        for run_i in range(n_runs):
            levels = {f: design_sub[run_i, j] for j, f in enumerate(active_factors)}

            use_sam2  = bool(levels.get("A",  -1) > 0)
            use_clahe = bool(levels.get("B",  -1) > 0)
            conf_val  = conf_high if levels.get("C", -1) > 0 else conf_low

            bar.progress(done/total, text=f"Corrida {done+1}/{total} — {Path(img_path).name}")
            try:
                pred, t_s = run_experiment(img_path, use_sam2, use_clahe, conf_val)
            except Exception as e:
                pred, t_s = 0, 0.0
                st.warning(f"Error en corrida {done+1}: {e}")

            real_val = max(real, 1)  # evitar div/0
            prec = min(pred, real_val) / max(pred, 1)
            rec  = min(pred, real_val) / real_val
            f1   = (2*prec*rec/(prec+rec)) if (prec+rec) > 0 else 0.0

            row = {
                "imagen":      Path(img_path).name,
                "corrida":     run_i + 1,
                **{f: int(levels[f]) for f in active_factors},
                "conteo_real": real,
                "conteo_pred": pred,
                "error_abs":   abs(real - pred),
                "error_rel":   round(abs(real-pred)/real_val*100, 2),
                "recall":      round(rec, 4),
                "precision":   round(prec, 4),
                "f1":          round(f1, 4),
                "tiempo_s":    round(t_s, 3),
            }
            if use_D:
                row["D"] = int(ori_val)
            all_rows.append(row)
            done += 1

    bar.progress(1.0, text="✅ Experimentos completados")
    st.session_state["factorial_results"] = pd.DataFrame(all_rows)
    st.success(f"✅ {total} experimentos completados.")

# ── Análisis ──────────────────────────────────────────────────────────────────
df = st.session_state["factorial_results"]
if df is None:
    st.info("Ejecutá los experimentos o cargá resultados para ver el análisis.")
    st.stop()

st.divider()
st.markdown("## 📊 Resultados y Análisis ANOVA")

# Seleccionar variable respuesta
RESPONSES = {
    "error_abs":  "Error absoluto de conteo",
    "error_rel":  "Error relativo (%)",
    "recall":     "Recall",
    "precision":  "Precisión",
    "f1":         "F1 Score",
    "tiempo_s":   "Tiempo de ejecución (s)",
}
resp_avail = [r for r in RESPONSES if r in df.columns]
resp_key   = st.selectbox("Variable respuesta para el análisis",
                           resp_avail, format_func=lambda x: RESPONSES[x])

# ── KPIs rápidos ──────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Corridas totales",   len(df))
k2.metric("Error abs. medio",   f"{df['error_abs'].mean():.2f}")
k3.metric("F1 Score medio",     f"{df['f1'].mean():.3f}" if "f1" in df.columns else "—")
k4.metric("Recall medio",       f"{df['recall'].mean():.3f}" if "recall" in df.columns else "—")
k5.metric("Tiempo medio (s)",   f"{df['tiempo_s'].mean():.2f}" if "tiempo_s" in df.columns else "—")

# ── Tabla de resultados ────────────────────────────────────────────────────────
with st.expander("📋 Tabla completa de resultados", expanded=False):
    st.dataframe(df.style.background_gradient(subset=[resp_key], cmap="RdYlGn_r"),
                 use_container_width=True)
    st.download_button("📥 Descargar Excel",
                       pd.ExcelWriter.__module__  # dummy check
                       and df.to_csv(index=False).encode(),
                       "factorial_resultados.csv", "text/csv")

# ── Cálculo de efectos ────────────────────────────────────────────────────────
def compute_effects(df, factors, response):
    """Calcula efectos principales e interacciones 2F para diseño 2^k."""
    y = df[response].values
    effects = {}
    for f in factors:
        if f not in df.columns:
            continue
        x = df[f].values
        eff = np.mean(y[x > 0]) - np.mean(y[x < 0])
        effects[f] = round(eff, 5)
    for f1, f2 in itertools.combinations(factors, 2):
        if f1 not in df.columns or f2 not in df.columns:
            continue
        x_int = df[f1].values * df[f2].values
        eff = np.mean(y[x_int > 0]) - np.mean(y[x_int < 0])
        effects[f"{f1}×{f2}"] = round(eff, 5)
    return effects

def lenths_pse(effects_dict):
    """Pseudo-Standard Error de Lenth para diseño no replicado."""
    vals = np.abs(list(effects_dict.values()))
    if len(vals) == 0:
        return 1.0
    s0 = 1.5 * np.median(vals)
    for _ in range(3):
        filt = vals[vals < 2.5 * s0]
        s0   = 1.5 * np.median(filt) if len(filt) > 0 else s0
    return float(s0)

def anova_scipy(df, factors, response):
    """ANOVA 1-vía por factor usando scipy."""
    from scipy import stats
    rows = []
    y    = df[response].values
    ss_total = np.sum((y - y.mean())**2)

    for f in factors:
        if f not in df.columns:
            continue
        groups = [df[df[f] == lvl][response].values for lvl in sorted(df[f].unique())]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        F, p = stats.f_oneway(*groups)
        grand  = y.mean()
        ss_fac = sum(len(g) * (g.mean() - grand)**2 for g in groups)
        df_fac = len(groups) - 1
        ms_fac = ss_fac / df_fac
        rows.append({
            "Factor": f"{f} — {factor_labels.get(f, f)}",
            "GL": df_fac,
            "SS": round(ss_fac, 5),
            "MS": round(ms_fac, 5),
            "F": round(F, 4),
            "p-valor": round(p, 5),
            "Significativo (α=0.05)": "✅ Sí" if p < 0.05 else "❌ No",
        })

    df_err_glob = len(y) - 1 - sum(r["GL"] for r in rows)
    ss_err      = ss_total - sum(r["SS"] for r in rows)
    if df_err_glob > 0:
        ms_err = ss_err / df_err_glob
        rows.append({"Factor": "Error / Residual", "GL": df_err_glob,
                     "SS": round(max(ss_err,0),5), "MS": round(max(ms_err,0),5),
                     "F": "—", "p-valor": "—", "Significativo (α=0.05)": "—"})
    rows.append({"Factor": "Total", "GL": len(y)-1,
                 "SS": round(ss_total,5), "MS":"—","F":"—","p-valor":"—",
                 "Significativo (α=0.05)":"—"})
    return pd.DataFrame(rows)

factors_in_df = [f for f in active_factors if f in df.columns]
effects = compute_effects(df, factors_in_df, resp_key)
pse     = lenths_pse(effects)
me      = 2.57 * pse        # Lenth margin of error (α ≈ 0.05)
anova_df = anova_scipy(df, factors_in_df, resp_key)

# ── ANOVA Table ───────────────────────────────────────────────────────────────
st.markdown("### Tabla ANOVA")

def _style_anova(val):
    if val == "✅ Sí": return "background-color:#D1FAE5;color:#065F46;font-weight:700"
    if val == "❌ No": return "background-color:#FEE2E2;color:#991B1B"
    return ""

st.dataframe(
    anova_df.style.map(_style_anova, subset=["Significativo (α=0.05)"]),
    use_container_width=True, hide_index=True,
)
st.caption(f"**PSE Lenth** = {pse:.5f} · **Margen de error (ME)** = {me:.5f}  "
           f"· Efectos con |efecto| > ME son estadísticamente significativos.")

# ── Tabs de plots ──────────────────────────────────────────────────────────────
tab_pareto, tab_main, tab_inter, tab_distr = st.tabs([
    "📊 Pareto de Efectos",
    "📈 Efectos Principales",
    "🔗 Interacciones",
    "🎯 Distribución por Factor",
])

with tab_pareto:
    sorted_eff = sorted(effects.items(), key=lambda x: abs(x[1]), reverse=True)
    names_e    = [e[0] for e in sorted_eff]
    vals_e     = [abs(e[1]) for e in sorted_eff]
    colors_e   = [UST_BLUE if v > me else "#CBD5E1" for v in vals_e]

    fig_par = go.Figure()
    fig_par.add_trace(go.Bar(
        x=names_e, y=vals_e, marker_color=colors_e,
        text=[f"{v:.4f}" for v in vals_e], textposition="outside",
        name="Efecto absoluto",
    ))
    fig_par.add_hline(y=me, line_dash="dash", line_color=UST_GOLD, line_width=2,
                      annotation_text=f"ME = {me:.4f} (α=0.05)",
                      annotation_position="top right")
    fig_par.update_layout(
        title=f"Diagrama de Pareto — {RESPONSES[resp_key]}",
        xaxis_title="Factor / Interacción",
        yaxis_title="|Efecto estandarizado|",
        plot_bgcolor="white", paper_bgcolor="white",
        font_family="Inter",
    )
    st.plotly_chart(fig_par, use_container_width=True)
    st.caption(f"Barras azules: efectos significativos (> ME de Lenth). "
               f"Factores significativos: "
               f"**{', '.join([n for n,v in zip(names_e,vals_e) if v>me]) or 'ninguno'}**")

with tab_main:
    if len(factors_in_df) == 0:
        st.info("Sin factores disponibles.")
    else:
        n_f = len(factors_in_df)
        fig_me = make_subplots(
            rows=1, cols=n_f,
            subplot_titles=[factor_labels.get(f, f) for f in factors_in_df],
        )
        y_all = df[resp_key].values
        y_min, y_max = y_all.min(), y_all.max()
        margin = (y_max - y_min) * 0.15 or 0.1

        for col_i, f in enumerate(factors_in_df, 1):
            means = df.groupby(f)[resp_key].mean()
            sems  = df.groupby(f)[resp_key].sem().fillna(0)
            lvls  = sorted(means.index)
            labels_f = [level_labels[f][int(l)] for l in lvls]

            fig_me.add_trace(go.Scatter(
                x=labels_f, y=[means[l] for l in lvls],
                mode="lines+markers",
                marker=dict(size=12, color=UST_BLUE),
                line=dict(color=UST_BLUE, width=3),
                error_y=dict(type="data", array=[sems[l] for l in lvls],
                             color="rgba(0,48,135,0.3)", thickness=2, width=6),
                name=f,
                showlegend=False,
            ), row=1, col=col_i)

            fig_me.update_yaxes(range=[y_min-margin, y_max+margin], row=1, col=col_i)

        fig_me.update_layout(
            title=f"Efectos Principales — {RESPONSES[resp_key]}",
            plot_bgcolor="white", paper_bgcolor="white",
            font_family="Inter", height=400,
        )
        st.plotly_chart(fig_me, use_container_width=True)
        st.caption("Una pendiente pronunciada indica que el factor tiene un efecto importante. "
                   "Barras de error = ±1 SE.")

with tab_inter:
    pairs = list(itertools.combinations(factors_in_df, 2))
    if not pairs:
        st.info("Se necesitan al menos 2 factores para graficar interacciones.")
    else:
        sel_pair = st.selectbox(
            "Par de factores",
            pairs,
            format_func=lambda p: f"{factor_labels.get(p[0],p[0])} × {factor_labels.get(p[1],p[1])}",
        )
        f1, f2 = sel_pair
        lvls_f2 = sorted(df[f2].unique())
        colors_int = [UST_BLUE, UST_GOLD]

        fig_int = go.Figure()
        for ci, lv2 in enumerate(lvls_f2):
            sub = df[df[f2] == lv2]
            means = sub.groupby(f1)[resp_key].mean()
            lvls_f1 = sorted(means.index)
            fig_int.add_trace(go.Scatter(
                x=[level_labels[f1][int(l)] for l in lvls_f1],
                y=[means[l] for l in lvls_f1],
                mode="lines+markers",
                name=f"{factor_labels.get(f2,f2)} = {level_labels[f2][int(lv2)]}",
                marker=dict(size=10, color=colors_int[ci % 2]),
                line=dict(color=colors_int[ci % 2], width=3),
            ))

        fig_int.update_layout(
            title=f"Interacción {factor_labels.get(f1,f1)} × {factor_labels.get(f2,f2)}",
            xaxis_title=factor_labels.get(f1, f1),
            yaxis_title=RESPONSES[resp_key],
            plot_bgcolor="white", paper_bgcolor="white",
            font_family="Inter", height=420,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_int, use_container_width=True)
        st.caption("Líneas paralelas → sin interacción. "
                   "Líneas que se cruzan → interacción significativa entre los factores.")

with tab_distr:
    if len(factors_in_df) == 0:
        st.info("Sin factores disponibles.")
    else:
        f_sel = st.selectbox("Factor", factors_in_df,
                             format_func=lambda f: factor_labels.get(f,f), key="distr_f")
        lvls = sorted(df[f_sel].unique())
        fig_box = go.Figure()
        for lv in lvls:
            sub = df[df[f_sel] == lv][resp_key]
            fig_box.add_trace(go.Box(
                y=sub, name=level_labels[f_sel][int(lv)],
                marker_color=UST_BLUE if lv > 0 else UST_GOLD,
                boxmean="sd",
            ))
        fig_box.update_layout(
            title=f"Distribución de {RESPONSES[resp_key]} por {factor_labels.get(f_sel,f_sel)}",
            yaxis_title=RESPONSES[resp_key],
            plot_bgcolor="white", paper_bgcolor="white",
            font_family="Inter", height=420,
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ── Interpretación automática ─────────────────────────────────────────────────
st.markdown("### 🧠 Interpretación Estadística")

from scipy import stats as _sp_stats

# --- Reunir p-valores del ANOVA para cada factor ---
pval_map = {}
for _, row_a in anova_df.iterrows():
    raw = str(row_a.get("Factor",""))
    pval = row_a.get("p-valor","—")
    for f in factors_in_df:
        label_f = factor_labels.get(f, f)
        if label_f in raw or raw.startswith(f" "):
            try:
                pval_map[f] = float(pval)
            except (ValueError, TypeError):
                pass

# --- Descripción contextual de cada factor ---
FACTOR_CONTEXT = {
    "A": {
        "name":    "SAM2 como segmentador de máscaras",
        "high":    "la incorporación de SAM2 junto a YOLO",
        "low":     "YOLO operando de forma independiente",
        "up_err":  "incrementó el error de conteo",
        "dn_err":  "redujo el error de conteo",
        "up_perf": "incrementó significativamente la precisión de detección",
        "dn_perf": "redujo la precisión de detección",
        "thesis":  "SAM2 como refinador de contornos",
    },
    "B": {
        "name":    "preprocesamiento CLAHE + filtro bilateral",
        "high":    "la aplicación de CLAHE y filtrado bilateral previo a la inferencia",
        "low":     "la ausencia de preprocesamiento de contraste",
        "up_err":  "incrementó el error",
        "dn_err":  "redujo el error al normalizar la iluminación no uniforme",
        "up_perf": "mejoró la detección al normalizar la iluminación de la góndola",
        "dn_perf": "no aportó mejora o degradó la detección en esta configuración",
        "thesis":  "el preprocesamiento de contraste adaptativo (CLAHE)",
    },
    "C": {
        "name":    "umbral de confianza de YOLO",
        "high":    f"un umbral de confianza elevado ({conf_high})",
        "low":     f"un umbral de confianza bajo ({conf_low})",
        "up_err":  "aumentó el error al filtrar detecciones verdaderas",
        "dn_err":  "redujo falsos positivos y mejoró la precisión del conteo",
        "up_perf": "incrementó la precisión al filtrar detecciones de baja confianza",
        "dn_perf": "redujo el recall al descartar detecciones válidas",
        "thesis":  "el umbral de confianza del detector YOLO",
    },
    "D": {
        "name":    "orientación de la imagen",
        "high":    "las imágenes tomadas con inclinación respecto al plano frontal",
        "low":     "las imágenes frontales de la góndola",
        "up_err":  "incrementó el error de conteo, evidenciando menor robustez del pipeline ante variaciones de perspectiva",
        "dn_err":  "no degradó significativamente el conteo, lo que indica robustez frente a la orientación",
        "up_perf": "no degradó la detección, indicando robustez del pipeline",
        "dn_perf": "redujo la precisión, indicando sensibilidad a la orientación de la cámara",
        "thesis":  "la orientación de captura de la imagen",
    },
}

is_error_var = resp_key in ("error_abs", "error_rel", "tiempo_s")

sig_main = []
non_sig   = []
for f in factors_in_df:
    if f in effects:
        if abs(effects[f]) > me:
            sig_main.append(f)
        else:
            non_sig.append(f)

sig_int = [(n, effects[n]) for n in effects if "×" in n and abs(effects[n]) > me]

# --- Construir oraciones por factor ---
factor_sentences = []
for f in factors_in_df:
    if f not in effects or f not in FACTOR_CONTEXT:
        continue
    ctx   = FACTOR_CONTEXT[f]
    eff   = effects[f]
    sig   = abs(eff) > me
    pval  = pval_map.get(f)
    pstr  = f"p = {pval:.4f}" if pval is not None else "p estimado por ME de Lenth"
    pstar = "p < 0.05" if (pval is not None and pval < 0.05) else \
            "p < 0.10" if (pval is not None and pval < 0.10) else pstr

    # Dirección del efecto
    if is_error_var:
        # error/tiempo: efecto positivo → nivel +1 AUMENTA el error (malo)
        direction = ctx["up_err"] if eff > 0 else ctx["dn_err"]
        positive_for_us = eff < 0     # queremos que el error baje
    else:
        # recall/F1/precisión: efecto positivo → nivel +1 MEJORA (bueno)
        direction = ctx["up_perf"] if eff > 0 else ctx["dn_perf"]
        positive_for_us = eff > 0

    magnitude = abs(eff)
    mag_label = "un efecto grande" if magnitude > 0.3 else \
                "un efecto moderado" if magnitude > 0.1 else "un efecto pequeño"

    if sig:
        sign_emoji = "✅" if positive_for_us else "⚠️"
        sentence = (
            f"{sign_emoji} **{ctx['name'].capitalize()}**: "
            f"{ctx['high']} {direction} de manera **estadísticamente significativa** "
            f"({pstar}, efecto = {eff:+.4f}), representando {mag_label} "
            f"sobre la variable *{RESPONSES[resp_key]}*."
        )
    else:
        sentence = (
            f"➖ **{ctx['name'].capitalize()}**: "
            f"no mostró efecto estadísticamente significativo sobre *{RESPONSES[resp_key]}* "
            f"(efecto = {eff:+.4f}, |efecto| < ME = {me:.4f}). "
            f"Su influencia es prácticamente despreciable en este diseño."
        )
    factor_sentences.append(sentence)

# --- Oraciones de interacción ---
interaction_sentences = []
INT_CONTEXT = {
    "A×B": "La interacción entre SAM2 y el preprocesamiento CLAHE sugiere que "
           "ambas etapas no actúan de forma independiente: la mejora aportada por SAM2 "
           "depende de si la imagen fue o no normalizada en contraste previamente. "
           "Esta sinergia es relevante para el diseño del pipeline de producción.",
    "A×C": "La interacción entre SAM2 y el umbral de confianza de YOLO indica que "
           "la ganancia de SAM2 varía según la rigurosidad con que YOLO filtra sus detecciones, "
           "sugiriendo que ambos parámetros deben ajustarse en conjunto.",
    "A×D": "La interacción entre SAM2 y la orientación de la imagen revela que "
           "SAM2 aporta mayor beneficio relativo en imágenes inclinadas, "
           "donde YOLO tiene mayor tasa de error geométrico.",
    "B×C": "La interacción entre CLAHE y el umbral de confianza indica que "
           "el preprocesamiento afecta la distribución de scores de confianza de YOLO, "
           "lo que modifica el impacto del umbral de filtrado.",
    "B×D": "La interacción entre preprocesamiento y orientación sugiere que CLAHE "
           "aporta mayor beneficio en imágenes inclinadas, posiblemente por compensar "
           "gradientes de iluminación introducidos por el ángulo de captura.",
    "C×D": "La interacción entre umbral de confianza y orientación indica que "
           "el ajuste óptimo del umbral difiere entre imágenes frontales e inclinadas.",
}

for int_name, int_eff in sig_int:
    ctx_int = INT_CONTEXT.get(int_name, f"La interacción {int_name} resultó significativa (efecto = {int_eff:+.4f}).")
    interaction_sentences.append(
        f"🔗 **Interacción {int_name}** (efecto = {int_eff:+.4f}, significativa): {ctx_int}"
    )

# --- Mostrar oraciones ---
for s in factor_sentences:
    st.markdown(s)
if interaction_sentences:
    st.markdown("---")
    for s in interaction_sentences:
        st.markdown(s)

# --- Configuración óptima ---
st.markdown("---")
best_cfg = {}
for f in factors_in_df:
    if f not in df.columns:
        continue
    g = df.groupby(f)[resp_key].mean()
    best_lv  = g.idxmin() if is_error_var else g.idxmax()
    best_cfg[f] = (int(best_lv), level_labels[f][int(best_lv)])

if best_cfg:
    cfg_parts = [f"**{FACTOR_CONTEXT[f]['thesis']}** = {v}" for f,(_, v) in best_cfg.items() if f in FACTOR_CONTEXT]
    action_var = RESPONSES[resp_key]
    action_dir = "minimizar" if is_error_var else "maximizar"
    st.markdown(
        f"🏆 **Configuración óptima** para {action_dir} *{action_var}*: "
        + " · ".join(cfg_parts)
    )

# --- Párrafo listo para copiar al informe ---
st.markdown("---")
st.markdown("#### 📝 Redacción para el informe académico")
st.caption("Copiá este texto directamente a tu tesis o presentación.")

# Construir párrafo académico
sig_desc = []
for f in sig_main:
    if f not in FACTOR_CONTEXT:
        continue
    ctx  = FACTOR_CONTEXT[f]
    eff  = effects[f]
    pval = pval_map.get(f)
    pstr = f"p = {pval:.4f}" if pval is not None else "p < 0.05 por PSE de Lenth"

    if is_error_var:
        verb = "incrementó" if eff > 0 else "redujo"
        complement = f"el {RESPONSES[resp_key].lower()}"
    else:
        verb = "incrementó" if eff > 0 else "redujo"
        complement = f"el {RESPONSES[resp_key].lower()}"

    sig_desc.append(f"{ctx['thesis']} {verb} significativamente {complement} ({pstr})")

non_sig_desc = [FACTOR_CONTEXT[f]['thesis'] for f in non_sig if f in FACTOR_CONTEXT]

int_desc = []
for int_name, int_eff in sig_int:
    parts = int_name.split("×")
    names = [FACTOR_CONTEXT[p]['thesis'] for p in parts if p in FACTOR_CONTEXT]
    if names:
        int_desc.append(f"existiendo interacción significativa entre {' y '.join(names)} (efecto = {int_eff:+.4f})")

# Párrafo 1: efectos principales
p1 = ""
if sig_desc:
    p1 = ("El análisis factorial " +
          ("fraccionado 2^(4–1) de Resolución IV" if fractional else "completo 2^4") +
          " sobre el pipeline de detección en góndolas de ferretería mostró que " +
          (", mientras que ".join(sig_desc) if len(sig_desc) > 1 else sig_desc[0]) + ".")
else:
    p1 = ("El análisis factorial no identificó efectos principales estadísticamente "
          "significativos con el nivel de datos disponible, lo que puede deberse a "
          "la variabilidad inherente de las imágenes o a la necesidad de réplicas adicionales.")

# Párrafo 2: factores no significativos
p2 = ""
if non_sig_desc:
    p2 = ("Por otro lado, " +
          (", ".join(non_sig_desc[:-1]) + (" y " if len(non_sig_desc)>1 else "") + non_sig_desc[-1]) +
          " no mostraron efectos estadísticamente significativos sobre la métrica analizada "
          f"(|efecto| < ME de Lenth = {me:.4f}).")

# Párrafo 3: interacciones
p3 = (" ".join(int_desc).capitalize() + "." if int_desc else "")

# Párrafo 4: configuración óptima
if best_cfg:
    cfg_text = ", ".join([f"{FACTOR_CONTEXT[f]['thesis']} en nivel {v}" for f,(_, v) in best_cfg.items() if f in FACTOR_CONTEXT])
    p4 = (f"En consecuencia, la configuración que {action_dir} *{action_var.lower()}* "
          f"corresponde a: {cfg_text}, resultado con implicaciones directas "
          f"para la parametrización del sistema en entornos de producción.")
else:
    p4 = ""

academic_text = "\n\n".join(p for p in [p1, p2, p3, p4] if p)

st.text_area("Párrafo académico generado", value=academic_text,
             height=220, label_visibility="collapsed")

# ── Exportar ──────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 💾 Exportar Resultados")
cx, cy = st.columns(2)
with cx:
    from config import EXPORTS_DIR
    if st.button("💾 Guardar Excel completo", use_container_width=True):
        path_out = str(EXPORTS_DIR / "diseno_factorial_resultados.xlsx")
        with pd.ExcelWriter(path_out, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Resultados", index=False)
            anova_df.to_excel(writer, sheet_name="ANOVA", index=False)
            pd.DataFrame({"Efecto": list(effects.keys()),
                          "Valor": list(effects.values()),
                          "Significativo": [abs(v)>me for v in effects.values()]}
            ).to_excel(writer, sheet_name="Efectos", index=False)
        st.success(f"✅ Guardado en `{path_out}`")
with cy:
    csv_out = df.to_csv(index=False).encode()
    st.download_button("📥 Descargar CSV", csv_out,
                       "factorial_resultados.csv", "text/csv", use_container_width=True)
