"""
Análisis Estadístico Completo del Pipeline de Visión Computacional
Estructura: EDA → Estadística Descriptiva → Comparaciones → Métricas Pipeline
"""
import streamlit as st
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sp_stats

st.set_page_config(page_title="Análisis Estadístico", layout="wide")
from src.ui import apply_styles, sidebar_brand, page_header, UST_BLUE, UST_GOLD
apply_styles(); sidebar_brand()
page_header(
    "Análisis Estadístico del Pipeline",
    "EDA · Estadística Descriptiva · Comparaciones · Métricas de Precisión",
    "📊",
)

for k, v in [("images",[]), ("stats_df",None), ("cluster_labels",None)]:
    if k not in st.session_state:
        st.session_state[k] = v

if not st.session_state.get("images"):
    st.warning("⚠️ Ve a **Carga de Imágenes** primero.")
    st.stop()

images = st.session_state["images"]

# ── Extracción de variables ───────────────────────────────────────────────────
with st.expander("⚙️ Extracción de Variables + Data Augmentation", expanded=False):
    use_aug = st.checkbox("Activar augmentación (×9 variantes por imagen)", value=False)
    if use_aug:
        st.info(f"Se generarán **{len(images)*9} filas** ({len(images)} imágenes × 9 variantes)")
    if st.button("🚀 Extraer variables estadísticas", type="primary"):
        from src.stats_extractor import StatisticalExtractor
        extractor = StatisticalExtractor()
        bar = st.progress(0)
        status = st.empty()
        if not use_aug:
            def _cb(cur, tot):
                bar.progress(cur/tot)
                status.text(f"Analizando {cur}/{tot}: {Path(images[cur-1]).name}")
            df_new = extractor.extract_batch(images, progress_cb=_cb)
        else:
            from src.preprocessor import DataAugmentor
            aug = DataAugmentor()
            rows, step = [], 0
            total_steps = len(images)*9
            for img_path in images:
                img_bgr = cv2.imread(img_path)
                if img_bgr is None: continue
                stem = Path(img_path).stem
                for aug_name, aug_img in aug.augment(img_bgr):
                    feat = extractor.extract_from_array(aug_img, name=f"{stem}__{aug_name}")
                    feat["aug_variant"] = aug_name
                    rows.append(feat); step += 1
                    bar.progress(step/total_steps)
            df_new = pd.DataFrame(rows)

        # Enriquecer con métricas de detección si están disponibles
        dets = st.session_state.get("detections", {})
        if dets:
            det_rows = {}
            for path, d in dets.items():
                det_list = d.get("detections", [])
                det_rows[Path(path).name] = {
                    "num_detecciones": len(det_list),
                    "confianza_media": round(np.mean([x.get("confidence",0) for x in det_list]),4) if det_list else 0,
                    "area_bbox_media": round(np.mean([(x["bbox"][2]-x["bbox"][0])*(x["bbox"][3]-x["bbox"][1]) for x in det_list]),1) if det_list else 0,
                }
            if "image_name" in df_new.columns:
                for col in ["num_detecciones","confianza_media","area_bbox_media"]:
                    df_new[col] = df_new["image_name"].map(lambda n: det_rows.get(n,{}).get(col, np.nan))

        st.session_state["stats_df"] = df_new
        status.success(f"✅ {len(df_new)} filas × {len(df_new.columns)} variables extraídas")

df = st.session_state.get("stats_df")
if df is None:
    st.info("Expandí la sección de arriba y hacé click en 'Extraer variables estadísticas'.")
    st.stop()

num_df = df.select_dtypes(include=[np.number])
NUM_COLS = [c for c in num_df.columns]
DISPLAY_NAMES = {
    "mean_intensity": "Intensidad media", "std_intensity": "Desv. intensidad",
    "median_intensity": "Intensidad mediana", "entropy": "Entropía visual",
    "edge_density": "Densidad de bordes", "mean_saturation": "Saturación media",
    "colorfulness": "Colorfulness", "texture_contrast": "Contraste textura",
    "texture_homogeneity": "Homogeneidad textura", "cv_intensity": "CV intensidad",
    "spatial_variance": "Varianza espacial", "mean_hue": "Tono medio (hue)",
    "num_detecciones": "N° de detecciones", "confianza_media": "Confianza YOLO media",
    "area_bbox_media": "Área bbox media (px²)",
}
def dn(c): return DISPLAY_NAMES.get(c, c)

# ── KPIs globales ─────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Imágenes analizadas",  len(df))
k2.metric("Variables extraídas",  len(NUM_COLS))
k3.metric("Intensidad media",     f"{df['mean_intensity'].mean():.1f}"    if "mean_intensity"  in df.columns else "—")
k4.metric("Entropía media",       f"{df['entropy'].mean():.3f}"            if "entropy"         in df.columns else "—")
k5.metric("Detecciones promedio", f"{df['num_detecciones'].mean():.1f}"   if "num_detecciones" in df.columns else "—")

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
tab_dist, tab_out, tab_corr, tab_multi, tab_desc, tab_comp, tab_pipe = st.tabs([
    "📈 EDA — Distribuciones",
    "🔍 EDA — Outliers",
    "🔗 EDA — Correlaciones",
    "🌐 EDA — Multivariable",
    "📋 Estadística Descriptiva",
    "⚖️ Comparaciones",
    "🎯 Métricas del Pipeline",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA: DISTRIBUCIONES
# ═══════════════════════════════════════════════════════════════════════════════
with tab_dist:
    st.markdown("### Distribución de Variables")
    st.caption("Histograma, KDE y violin permiten detectar asimetría, multimodalidad y concentraciones.")

    col_sel = st.selectbox("Variable", NUM_COLS, format_func=dn, key="dist_col")
    series  = df[col_sel].dropna()

    # Normalidad (Shapiro-Wilk)
    if 3 <= len(series) <= 5000:
        _, p_norm = sp_stats.shapiro(series)
        norm_str  = f"Shapiro-Wilk p = {p_norm:.4f} → {'✅ Normal' if p_norm>0.05 else '⚠️ No normal'}"
    else:
        norm_str = "Muestra > 5000: usar Kolmogorov-Smirnov"

    ca, cb = st.columns(2)
    with ca:
        fig_h = go.Figure()
        fig_h.add_trace(go.Histogram(
            x=series, nbinsx=25, histnorm="probability density",
            marker_color=UST_BLUE, opacity=0.7, name="Histograma",
        ))
        # KDE overlay
        kde_x = np.linspace(series.min(), series.max(), 300)
        kde   = sp_stats.gaussian_kde(series)
        fig_h.add_trace(go.Scatter(
            x=kde_x, y=kde(kde_x), mode="lines", name="KDE",
            line=dict(color=UST_GOLD, width=3),
        ))
        fig_h.update_layout(title=f"Histograma + KDE — {dn(col_sel)}",
                             plot_bgcolor="white", paper_bgcolor="white",
                             font_family="Inter", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_h, use_container_width=True)

    with cb:
        fig_v = go.Figure()
        fig_v.add_trace(go.Violin(
            y=series, box_visible=True, meanline_visible=True,
            fillcolor=f"rgba(0,48,135,0.2)", line_color=UST_BLUE,
            marker=dict(color=UST_BLUE, size=4), name=dn(col_sel),
        ))
        fig_v.update_layout(title=f"Violin — {dn(col_sel)}",
                             plot_bgcolor="white", paper_bgcolor="white",
                             font_family="Inter")
        st.plotly_chart(fig_v, use_container_width=True)

    # Stats rápidos
    s1,s2,s3,s4,s5,s6,s7 = st.columns(7)
    s1.metric("Media",      f"{series.mean():.3f}")
    s2.metric("Mediana",    f"{series.median():.3f}")
    s3.metric("Desv. Est.", f"{series.std():.3f}")
    s4.metric("CV (%)",     f"{series.std()/(series.mean()+1e-9)*100:.1f}")
    s5.metric("Asimetría",  f"{sp_stats.skew(series):.3f}")
    s6.metric("Curtosis",   f"{sp_stats.kurtosis(series):.3f}")
    s7.metric(norm_str.split("→")[0].strip(), norm_str.split("→")[1].strip())

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA: OUTLIERS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_out:
    st.markdown("### Detección de Valores Atípicos")
    st.caption("IQR = puntos fuera de [Q1–1.5·IQR, Q3+1.5·IQR] · Z-score = |z| > 3 (99.7% de confianza)")

    oc1, oc2 = st.columns(2)
    out_col   = oc1.selectbox("Variable a analizar", NUM_COLS, format_func=dn, key="out_col")
    out_meth  = oc2.radio("Método de detección", ["IQR (Tukey)", "Z-score", "Ambos"], horizontal=True)

    s = df[out_col].dropna()
    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR_v   = Q3 - Q1
    lower_iqr, upper_iqr = Q1 - 1.5*IQR_v, Q3 + 1.5*IQR_v
    mask_iqr = (s < lower_iqr) | (s > upper_iqr)

    z_scores  = np.abs(sp_stats.zscore(s))
    mask_z    = z_scores > 3

    if out_meth == "IQR (Tukey)":  mask_final = mask_iqr
    elif out_meth == "Z-score":    mask_final = mask_z
    else:                          mask_final = mask_iqr | mask_z

    # Boxplot marcando outliers
    img_names = df.get("image_name", pd.Series([f"img_{i}" for i in range(len(df))])).values
    fig_bx = go.Figure()
    fig_bx.add_trace(go.Box(
        y=s, name=dn(out_col), boxpoints="outliers",
        marker_color=UST_BLUE, line_color=UST_BLUE,
        marker=dict(color=UST_GOLD, size=8, symbol="circle-open"),
    ))
    fig_bx.add_hline(y=upper_iqr, line_dash="dash", line_color="#EF4444",
                     annotation_text=f"Límite superior IQR = {upper_iqr:.3f}")
    fig_bx.add_hline(y=lower_iqr, line_dash="dash", line_color="#EF4444",
                     annotation_text=f"Límite inferior IQR = {lower_iqr:.3f}")
    fig_bx.update_layout(title=f"Boxplot con Outliers — {dn(out_col)}",
                          plot_bgcolor="white", paper_bgcolor="white", font_family="Inter")
    st.plotly_chart(fig_bx, use_container_width=True)

    n_out = int(mask_final.sum())
    ob1, ob2, ob3, ob4 = st.columns(4)
    ob1.metric("Outliers detectados", n_out)
    ob2.metric("% del dataset",       f"{n_out/len(s)*100:.1f}%")
    ob3.metric("Lím. inferior (IQR)", f"{lower_iqr:.3f}")
    ob4.metric("Lím. superior (IQR)", f"{upper_iqr:.3f}")

    if n_out > 0:
        out_df = df[mask_final.values].copy() if "image_name" in df.columns else df.iloc[mask_final.values]
        out_df = out_df[["image_name", out_col]].rename(columns={"image_name":"Imagen", out_col: dn(out_col)}) \
                 if "image_name" in df.columns else pd.DataFrame({dn(out_col): s[mask_final]})
        out_df["Diagnóstico probable"] = out_df[dn(out_col)].apply(
            lambda v: "📈 Valor extremo alto (posible imagen compleja/sobreexpuesta)"
                      if v > upper_iqr else
                      "📉 Valor extremo bajo (posible imagen oscura/ocluida)"
        )
        st.markdown(f"**Imágenes atípicas ({n_out} encontradas):**")
        st.dataframe(out_df, use_container_width=True)
    else:
        st.success("✅ No se detectaron outliers con el método seleccionado.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — EDA: CORRELACIONES
# ═══════════════════════════════════════════════════════════════════════════════
with tab_corr:
    st.markdown("### Análisis de Correlaciones")
    st.caption("**Pearson**: relaciones lineales · **Spearman**: relaciones monótonas (datos no normales o no lineales)")

    cc1, cc2 = st.columns([2,1])
    corr_method = cc1.radio("Método", ["Pearson", "Spearman"], horizontal=True)
    corr_vars   = cc2.multiselect(
        "Variables",
        NUM_COLS,
        default=[c for c in ["mean_intensity","entropy","edge_density",
                              "colorfulness","num_detecciones","confianza_media",
                              "texture_contrast","cv_intensity"] if c in NUM_COLS][:8],
        format_func=dn, key="corr_vars",
    )
    if len(corr_vars) < 2:
        st.warning("Seleccioná al menos 2 variables."); st.stop()

    corr_df = df[corr_vars].dropna()
    corr_mat = corr_df.corr(method=corr_method.lower())

    fig_corr = px.imshow(
        corr_mat,
        title=f"Matriz de Correlación de {corr_method}",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
        labels=dict(color="r"),
        x=[dn(c) for c in corr_vars],
        y=[dn(c) for c in corr_vars],
    )
    fig_corr.update_layout(height=520, font_family="Inter",
                           plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_corr, use_container_width=True)

    # Top pares más correlacionados
    pairs = []
    for i in range(len(corr_vars)):
        for j in range(i+1, len(corr_vars)):
            r = corr_mat.iloc[i,j]
            pairs.append({"Variable 1": dn(corr_vars[i]), "Variable 2": dn(corr_vars[j]),
                          f"r ({corr_method})": round(r,4), "|r|": round(abs(r),4),
                          "Interpretación": "Fuerte" if abs(r)>=0.7 else
                                            "Moderada" if abs(r)>=0.4 else "Débil"})
    pairs_df = pd.DataFrame(pairs).sort_values("|r|", ascending=False)

    st.markdown("**Pares más correlacionados:**")

    def _color_corr(val):
        if isinstance(val, str):
            if val=="Fuerte":   return "background-color:#D1FAE5;color:#065F46;font-weight:700"
            if val=="Moderada": return "background-color:#FEF3C7;color:#92400E"
        return ""

    st.dataframe(
        pairs_df.drop(columns=["|r|"]).style.map(_color_corr, subset=["Interpretación"]),
        use_container_width=True, height=300,
    )
    st.caption("Correlación fuerte: |r| ≥ 0.7 · Moderada: 0.4–0.7 · Débil: < 0.4")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EDA: MULTIVARIABLE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_multi:
    st.markdown("### Relaciones Multivariables")

    sub_scatter, sub_pair = st.tabs(["🔵 Scatter Plot", "🌐 Pair Plot (matriz)"])

    with sub_scatter:
        sc1,sc2,sc3 = st.columns(3)
        x_col  = sc1.selectbox("Eje X", NUM_COLS, format_func=dn, key="sc_x")
        y_col  = sc2.selectbox("Eje Y", NUM_COLS,
                               index=min(1,len(NUM_COLS)-1), format_func=dn, key="sc_y")
        c_col  = sc3.selectbox("Color (opcional)", ["— ninguno —"] + NUM_COLS,
                               format_func=lambda v: "— ninguno —" if v=="— ninguno —" else dn(v), key="sc_c")

        img_col = "image_name" if "image_name" in df.columns else None
        plot_df = df[[x_col, y_col] + ([c_col] if c_col!="— ninguno —" else []) +
                     ([img_col] if img_col else [])].dropna()

        fig_sc = px.scatter(
            plot_df, x=x_col, y=y_col,
            color=c_col if c_col!="— ninguno —" else None,
            hover_name=img_col,
            trendline="ols",
            labels={x_col: dn(x_col), y_col: dn(y_col)},
            title=f"{dn(x_col)} vs {dn(y_col)}",
            color_continuous_scale="Viridis",
        )
        fig_sc.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_family="Inter")
        st.plotly_chart(fig_sc, use_container_width=True)

        if len(plot_df) >= 3:
            r, p = sp_stats.pearsonr(plot_df[x_col], plot_df[y_col])
            rs, ps = sp_stats.spearmanr(plot_df[x_col], plot_df[y_col])
            pa, pb = st.columns(2)
            pa.info(f"**Pearson r = {r:.4f}** (p = {p:.4f}) — "
                    f"{'Correlación significativa' if p<0.05 else 'No significativa'}")
            pb.info(f"**Spearman ρ = {rs:.4f}** (p = {ps:.4f}) — "
                    f"{'Significativa' if ps<0.05 else 'No significativa'}")

    with sub_pair:
        pair_vars = st.multiselect(
            "Variables para pair plot (máx. 6)",
            NUM_COLS,
            default=[c for c in ["mean_intensity","entropy","edge_density",
                                  "colorfulness","num_detecciones"] if c in NUM_COLS][:5],
            format_func=dn, key="pair_vars",
        )
        if len(pair_vars) >= 2:
            fig_pair = px.scatter_matrix(
                df[pair_vars].dropna().rename(columns=dn),
                dimensions=[dn(c) for c in pair_vars],
                title="Pair Plot — Relaciones multivariables",
                color_discrete_sequence=[UST_BLUE],
            )
            fig_pair.update_traces(diagonal_visible=True, showupperhalf=False,
                                   marker=dict(size=4, opacity=0.6, color=UST_BLUE))
            fig_pair.update_layout(height=600, font_family="Inter",
                                   plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig_pair, use_container_width=True)
        else:
            st.info("Seleccioná al menos 2 variables.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ESTADÍSTICA DESCRIPTIVA
# ═══════════════════════════════════════════════════════════════════════════════
with tab_desc:
    st.markdown("### Estadística Descriptiva Completa")
    st.caption("Tendencia central · Dispersión · Percentiles · Forma de la distribución")

    desc_vars = st.multiselect(
        "Variables a incluir",
        NUM_COLS,
        default=NUM_COLS[:min(10, len(NUM_COLS))],
        format_func=dn, key="desc_vars",
    )

    if not desc_vars:
        st.info("Seleccioná al menos una variable.")
    else:
        rows_desc = []
        for col in desc_vars:
            s = df[col].dropna()
            if len(s) < 2:
                continue
            mode_val = s.mode()
            rows_desc.append({
                "Variable":      dn(col),
                "N":             len(s),
                "Media":         round(s.mean(), 4),
                "Mediana":       round(s.median(), 4),
                "Moda":          round(float(mode_val[0]), 4) if len(mode_val) else "—",
                "Desv. Est.":    round(s.std(), 4),
                "Varianza":      round(s.var(), 4),
                "Mínimo":        round(s.min(), 4),
                "Máximo":        round(s.max(), 4),
                "Rango":         round(s.max()-s.min(), 4),
                "IQR":           round(float(s.quantile(0.75)-s.quantile(0.25)), 4),
                "CV (%)":        round(s.std()/(s.mean()+1e-9)*100, 2),
                "P10":           round(float(s.quantile(0.10)), 4),
                "P25":           round(float(s.quantile(0.25)), 4),
                "P50":           round(float(s.quantile(0.50)), 4),
                "P75":           round(float(s.quantile(0.75)), 4),
                "P90":           round(float(s.quantile(0.90)), 4),
                "Asimetría":     round(float(sp_stats.skew(s)), 4),
                "Curtosis":      round(float(sp_stats.kurtosis(s)), 4),
            })

        desc_full = pd.DataFrame(rows_desc)
        st.dataframe(
            desc_full.set_index("Variable").style
                .background_gradient(subset=["CV (%)"], cmap="Oranges")
                .background_gradient(subset=["Asimetría"], cmap="RdBu_r"),
            use_container_width=True, height=450,
        )

        # Exportar
        col_x1, col_x2 = st.columns(2)
        with col_x1:
            from config import EXPORTS_DIR
            if st.button("💾 Guardar Excel descriptivo"):
                out = str(EXPORTS_DIR / "estadistica_descriptiva.xlsx")
                desc_full.to_excel(out, index=False)
                st.success(f"✅ `{out}`")
        with col_x2:
            st.download_button("📥 CSV descriptivo", desc_full.to_csv(index=False).encode(),
                               "estadistica_descriptiva.csv", "text/csv", use_container_width=True)

        # Interpretación automática
        st.markdown("**Interpretaciones destacadas:**")
        for _, row in desc_full.iterrows():
            notes = []
            cv = row.get("CV (%)", 0)
            sk = row.get("Asimetría", 0)
            ku = row.get("Curtosis", 0)
            if isinstance(cv, (int,float)) and cv > 30:
                notes.append(f"⚠️ Alta variabilidad (CV={cv:.1f}%) — el sistema no es estable en esta variable")
            if isinstance(sk, float) and abs(sk) > 1:
                notes.append(f"↗️ Distribución {'sesgada a la derecha' if sk>0 else 'sesgada a la izquierda'} "
                             f"(skewness={sk:.2f}) — errores grandes aparecen {'con frecuencia' if sk>1 else 'raramente'}")
            if isinstance(ku, float) and ku > 3:
                notes.append(f"🔺 Distribución leptocúrtica (curtosis={ku:.2f}) — existen valores extremos frecuentes")
            for n in notes:
                st.markdown(f"  - **{row['Variable']}**: {n}")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — COMPARACIONES
# ═══════════════════════════════════════════════════════════════════════════════
with tab_comp:
    st.markdown("### Comparaciones entre Grupos")
    st.caption("Comparar imágenes frontales vs inclinadas, o por cualquier variable categórica.")

    # Etiquetado de grupos
    with st.expander("🏷️ Etiquetar imágenes por orientación", expanded=False):
        n_img = len(images)
        tag_cols = st.columns(min(n_img, 4))
        orientation_tags = {}
        for i, path in enumerate(images):
            col = tag_cols[i % 4]
            ori = col.selectbox(Path(path).name[:20], ["Frontal","Inclinada"],
                                key=f"ori_comp_{i}")
            orientation_tags[Path(path).name] = ori
        if "image_name" in df.columns:
            df["orientacion"] = df["image_name"].map(
                lambda n: orientation_tags.get(n, "Frontal")
            )

    # Variable + grupo
    cp1, cp2 = st.columns(2)
    comp_var  = cp1.selectbox("Variable a comparar", NUM_COLS, format_func=dn, key="comp_var")
    grp_col   = cp2.selectbox(
        "Agrupar por",
        (["orientacion"] if "orientacion" in df.columns else []) +
        (["aug_variant"] if "aug_variant" in df.columns else []) +
        (["cluster"] if "cluster" in df.columns else []),
        key="grp_col",
    ) if any(c in df.columns for c in ["orientacion","aug_variant","cluster"]) else None

    if grp_col and grp_col in df.columns:
        groups     = df[grp_col].unique()
        group_data = {g: df[df[grp_col]==g][comp_var].dropna().values for g in groups}

        # Boxplots agrupados
        fig_grp = go.Figure()
        colors_grp = [UST_BLUE, UST_GOLD, "#10B981","#EF4444","#8B5CF6"]
        for i,(g, data) in enumerate(group_data.items()):
            fig_grp.add_trace(go.Box(
                y=data, name=str(g),
                marker_color=colors_grp[i%len(colors_grp)],
                boxmean="sd",
            ))
        fig_grp.update_layout(
            title=f"{dn(comp_var)} por {grp_col}",
            yaxis_title=dn(comp_var), plot_bgcolor="white",
            paper_bgcolor="white", font_family="Inter",
        )
        st.plotly_chart(fig_grp, use_container_width=True)

        # Intervalos de confianza
        ci_rows = []
        for g, data in group_data.items():
            if len(data) < 2: continue
            sem = sp_stats.sem(data)
            ci  = sp_stats.t.interval(0.95, len(data)-1, loc=data.mean(), scale=sem)
            ci_rows.append({"Grupo": g, "N": len(data),
                            "Media": round(data.mean(),4),
                            "IC 95% Inf.": round(ci[0],4),
                            "IC 95% Sup.": round(ci[1],4),
                            "Desv. Est.":  round(data.std(),4)})
        ci_df = pd.DataFrame(ci_rows)
        if not ci_df.empty:
            fig_ci = go.Figure()
            for i, row_ci in ci_df.iterrows():
                fig_ci.add_trace(go.Scatter(
                    x=[row_ci["Grupo"]], y=[row_ci["Media"]],
                    error_y=dict(type="data", symmetric=False,
                                 array=[row_ci["IC 95% Sup."]-row_ci["Media"]],
                                 arrayminus=[row_ci["Media"]-row_ci["IC 95% Inf."]]),
                    mode="markers", marker=dict(size=14, color=colors_grp[i%len(colors_grp)]),
                    name=str(row_ci["Grupo"]),
                ))
            fig_ci.update_layout(title=f"Intervalos de Confianza 95% — {dn(comp_var)}",
                                  plot_bgcolor="white", paper_bgcolor="white",
                                  font_family="Inter")
            st.plotly_chart(fig_ci, use_container_width=True)
            st.dataframe(ci_df, use_container_width=True, hide_index=True)

        # Test estadístico
        if len(group_data) == 2:
            g_names = list(group_data.keys())
            d1, d2  = group_data[g_names[0]], group_data[g_names[1]]
            if len(d1) >= 3 and len(d2) >= 3:
                _, p1 = sp_stats.shapiro(d1) if len(d1)<=5000 else (0, 0)
                _, p2 = sp_stats.shapiro(d2) if len(d2)<=5000 else (0, 0)
                if p1 > 0.05 and p2 > 0.05:
                    stat, p_val = sp_stats.ttest_ind(d1, d2)
                    test_name = "t de Student"
                else:
                    stat, p_val = sp_stats.mannwhitneyu(d1, d2, alternative="two-sided")
                    test_name = "Mann-Whitney U"
                sig = p_val < 0.05
                st.markdown(
                    f"**Test {test_name}**: estadístico = {stat:.4f}, **p = {p_val:.4f}** → "
                    f"{'✅ Diferencia **estadísticamente significativa** (α=0.05)' if sig else '❌ Diferencia **no significativa** (α=0.05)'}"
                )
        elif len(group_data) > 2:
            arrs = list(group_data.values())
            f_stat, p_val = sp_stats.f_oneway(*arrs)
            sig = p_val < 0.05
            st.markdown(
                f"**ANOVA de una vía**: F = {f_stat:.4f}, **p = {p_val:.4f}** → "
                f"{'✅ Diferencias **significativas** entre grupos (α=0.05)' if sig else '❌ Sin diferencias significativas (α=0.05)'}"
            )
    else:
        st.info("Etiquetá las imágenes por orientación en la sección de arriba para activar las comparaciones.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — MÉTRICAS DEL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_pipe:
    st.markdown("### Métricas de Precisión del Pipeline")
    st.caption("Error de conteo · Precisión · Recall · F1 · Robustez por condición")

    # Reusar ground truth del diseño factorial si existe
    fact_df = st.session_state.get("factorial_results")
    if fact_df is not None and "conteo_real" in fact_df.columns:
        st.success("✅ Ground truth disponible desde el Diseño Factorial. Usando esos valores.")
        pipe_df = (fact_df[["imagen","conteo_real","conteo_pred","error_abs",
                             "error_rel","recall","precision","f1","tiempo_s"]]
                   .groupby("imagen").mean().reset_index())
    else:
        st.info("Ingresá el conteo real por imagen para calcular las métricas de precisión.")

        dets = st.session_state.get("detections", {})
        pipe_rows = []
        pm_cols = st.columns(min(len(images), 4))
        for i, path in enumerate(images):
            col = pm_cols[i % 4]
            name = Path(path).name
            det  = dets.get(path, {})
            pred = det.get("num_detections", 0) if det else 0
            real = col.number_input(f"Real: {name[:20]}", 0, 500, max(pred,1), 1, key=f"pipe_gt_{i}")
            cond = col.selectbox("Condición", ["Normal","Frontal","Inclinada","Oscura","Ocluida"],
                                 key=f"pipe_cond_{i}")
            real_v = max(real, 1)
            prec = min(pred,real_v)/max(pred,1)
            rec  = min(pred,real_v)/real_v
            f1   = 2*prec*rec/(prec+rec+1e-9)
            pipe_rows.append({
                "imagen":      name,
                "conteo_real": real,
                "conteo_pred": pred,
                "error_abs":   abs(real-pred),
                "error_rel":   round(abs(real-pred)/real_v*100, 2),
                "precision":   round(prec, 4),
                "recall":      round(rec,  4),
                "f1":          round(f1,   4),
                "condicion":   cond,
            })
        pipe_df = pd.DataFrame(pipe_rows)

    if not pipe_df.empty:
        # KPIs
        pk1,pk2,pk3,pk4,pk5 = st.columns(5)
        pk1.metric("Error abs. medio",  f"{pipe_df['error_abs'].mean():.2f}")
        pk2.metric("Error rel. medio",  f"{pipe_df['error_rel'].mean():.1f}%")
        pk3.metric("Recall medio",      f"{pipe_df['recall'].mean():.3f}"    if "recall"    in pipe_df.columns else "—")
        pk4.metric("Precisión media",   f"{pipe_df['precision'].mean():.3f}" if "precision" in pipe_df.columns else "—")
        pk5.metric("F1 Score medio",    f"{pipe_df['f1'].mean():.3f}"        if "f1"        in pipe_df.columns else "—")

        # Tabla de métricas
        st.dataframe(
            pipe_df.style.background_gradient(subset=["error_rel"], cmap="Reds")
                         .background_gradient(subset=["f1"], cmap="Greens"),
            use_container_width=True,
        )

        # Error por imagen
        fig_err = go.Figure()
        fig_err.add_trace(go.Bar(
            x=pipe_df["imagen"], y=pipe_df["error_abs"],
            name="Error absoluto", marker_color=UST_BLUE,
        ))
        fig_err.add_hline(y=pipe_df["error_abs"].mean(), line_dash="dash",
                          line_color=UST_GOLD,
                          annotation_text=f"Media = {pipe_df['error_abs'].mean():.2f}")
        fig_err.update_layout(title="Error Absoluto de Conteo por Imagen",
                              xaxis_title="Imagen", yaxis_title="|real − predicho|",
                              plot_bgcolor="white", paper_bgcolor="white",
                              font_family="Inter")
        st.plotly_chart(fig_err, use_container_width=True)

        # Precision / Recall / F1 radar o barras agrupadas
        if "precision" in pipe_df.columns:
            fig_prf = go.Figure()
            for metric, color in [("precision", UST_BLUE),("recall","#10B981"),("f1", UST_GOLD)]:
                if metric in pipe_df.columns:
                    fig_prf.add_trace(go.Bar(
                        x=pipe_df["imagen"], y=pipe_df[metric],
                        name=metric.capitalize(), marker_color=color,
                    ))
            fig_prf.update_layout(
                barmode="group", title="Precisión · Recall · F1 por imagen",
                yaxis=dict(range=[0,1.1]), plot_bgcolor="white",
                paper_bgcolor="white", font_family="Inter",
            )
            st.plotly_chart(fig_prf, use_container_width=True)

        # Robustez por condición (si existe columna)
        if "condicion" in pipe_df.columns and pipe_df["condicion"].nunique() > 1:
            st.markdown("**Robustez por condición de captura:**")
            rob_df = pipe_df.groupby("condicion")[["error_abs","recall","f1"]].mean().round(4).reset_index()
            rob_df.columns = ["Condición","Error abs. medio","Recall medio","F1 medio"]

            def _rob_color(val):
                if isinstance(val, float):
                    if val > 0.7: return "background-color:#D1FAE5;color:#065F46"
                    if val < 0.4: return "background-color:#FEE2E2;color:#991B1B"
                return ""

            st.dataframe(
                rob_df.set_index("Condición").style.map(_rob_color, subset=["Recall medio","F1 medio"]),
                use_container_width=True,
            )
            st.caption("Verde = buena robustez (F1 > 0.7) · Rojo = requiere atención (F1 < 0.4)")

        # Exportar
        from config import EXPORTS_DIR
        if st.button("💾 Guardar métricas Excel"):
            out = str(EXPORTS_DIR / "metricas_pipeline.xlsx")
            pipe_df.to_excel(out, index=False)
            st.success(f"✅ `{out}`")

# ── Cluster coloring (si existe) ──────────────────────────────────────────────
if st.session_state.get("cluster_labels") is not None:
    labels = st.session_state["cluster_labels"]
    if len(labels) == len(df):
        st.divider()
        st.subheader("Variables por Cluster (SigLIP2 + FAISS)")
        df_c = df.copy(); df_c["cluster"] = labels.astype(str)
        vc1, vc2 = st.columns([2,1])
        var_cl = vc1.selectbox("Variable", NUM_COLS, format_func=dn, key="cl_var")
        fig_cl = px.box(df_c, x="cluster", y=var_cl, color="cluster",
                        title=f"{dn(var_cl)} por cluster de similaridad visual",
                        color_discrete_sequence=px.colors.qualitative.Set2)
        fig_cl.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_family="Inter")
        st.plotly_chart(fig_cl, use_container_width=True)
