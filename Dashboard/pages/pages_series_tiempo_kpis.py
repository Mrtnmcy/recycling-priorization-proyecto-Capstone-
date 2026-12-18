import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------------------------------------
# 1. CONFIGURACIÓN DE PÁGINA
# ----------------------------------------------------------------------------------
try:
    st.set_page_config(
        page_title="Modelos de Series de Tiempo KPI's - ReSimple",
        page_icon="⏱️",
        layout="wide"
    )
except Exception:
    pass

st.title("⏱️ Modelos de Series de Tiempo en KPI's (S/ARIMAX y VAR)")
st.markdown("""
Esta plataforma modela la dinámica temporal de los **4 Indicadores Clave de Desempeño (KPI's)** del Objetivo 2 de ReSimple 
utilizando modelos econométricos **S/ARIMAX (Univariado Estacional con Regresores Exógenos)** y **VAR (Vector Autorregresivo Multivariado)**, 
permitiendo proyectar el escenario 2025 y habilitando un **Nuevo Método de Ranking Dinámico de Priorización**.
""")

# ----------------------------------------------------------------------------------
# 2. RESOLUCIÓN DE RUTAS Y CARGA DE DATOS
# ----------------------------------------------------------------------------------
def resolver_ruta_dataset(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    rutas = [
        os.path.join(script_dir, "..", "..", "Databases", filename),
        os.path.join(script_dir, "..", "Databases", filename),
        os.path.join(script_dir, "Databases", filename),
        os.path.join("..", "Databases", filename),
        os.path.join("Databases", filename),
        filename,
    ]
    for ruta in rutas:
        if os.path.exists(ruta):
            return ruta
    return os.path.join(script_dir, "..", "Databases", filename)

@st.cache_data
def cargar_datos_series():
    # 1. Cargar serie consolidada 2022-2025
    p_series = resolver_ruta_dataset('series_tiempo_kpis_2022_2025.csv')
    if os.path.exists(p_series):
        df_series = pd.read_csv(p_series)
    else:
        # Fallback si no está el archivo generado
        p_rec = resolver_ruta_dataset('recoleccion_santiago_52.csv')
        df_series = pd.read_csv(p_rec) if os.path.exists(p_rec) else pd.DataFrame()
        
    # 2. Cargar métricas de evaluación
    p_metrics = resolver_ruta_dataset('metricas_evaluacion_sarimax_var.csv')
    df_metrics = pd.read_csv(p_metrics) if os.path.exists(p_metrics) else pd.DataFrame()
    
    # 3. Cargar recomendaciones por KPI
    p_recom = resolver_ruta_dataset('recomendacion_modelos_por_kpi.csv')
    df_recom = pd.read_csv(p_recom) if os.path.exists(p_recom) else pd.DataFrame()
    
    # 4. Cargar ranking proyectado 2025
    p_rank = resolver_ruta_dataset('ranking_proyectado_kpis_2025.csv')
    df_rank = pd.read_csv(p_rank) if os.path.exists(p_rank) else pd.DataFrame()
    
    return df_series, df_metrics, df_recom, df_rank

df_series, df_metrics, df_recom, df_ranking_dinamico = cargar_datos_series()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas",
    2: "Cluster 2: Altos Ingresos",
    3: "Cluster 3: Periféricas / Extensas"
}

# ----------------------------------------------------------------------------------
# 3. RECORDATORIO METODOLÓGICO: S/ARIMAX VS. VAR
# ----------------------------------------------------------------------------------
with st.expander("📐 Marco Teórico: Comparativa entre Modelos S/ARIMAX y VAR", expanded=False):
    st.markdown("""
    ### 🔬 Fundamentos Econométricos de Series de Tiempo en ReSimple
    Para proyectar los 4 KPI's estratégicos de la Ley REP (Ley 20.920), se evaluaron dos paradigmas matemáticos complementarios:
    """)
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("""
        #### 📈 Modelo S/ARIMAX (Univariado Estacional + Exógenas)
        Modela cada KPI de forma individual capturando su memoria histórica, ciclo estacional y el impacto de variables operativas:
        """)
        st.latex(r"\Phi_P(B^s)\,\phi_p(B)\,(1 - B)^d\,(1 - B^s)^D\,Y_t = c + \sum_{j=1}^{k} \beta_j X_{j, t} + \Theta_Q(B^s)\,\theta_q(B)\,\epsilon_t")
        st.markdown("""
        * **Configuración:** (100% - Cumplimiento Proyectado 2025)(1, 1, 1) \times (1, 0, 0)_{s=12}(100% - Cumplimiento Proyectado 2025) con regresores exógenos ((100% - Cumplimiento Proyectado 2025)X_t(100% - Cumplimiento Proyectado 2025): Cobertura y Puntos Limpios).
        * **Fortaleza:** Modela a la perfección la **estacionalidad anual ((100% - Cumplimiento Proyectado 2025)s=12(100% - Cumplimiento Proyectado 2025))** con picos en diciembre y caídas en febrero.
        * **Ideal para:** **Toneladas Recolectadas (KPI 3)** y **Participación de Hogares (KPI 1)** ((100% - Cumplimiento Proyectado 2025)R^2 = 0{,}984(100% - Cumplimiento Proyectado 2025) y WMAPE < 0.6%).
        """)
        
    with col_t2:
        st.markdown("""
        #### 🔄 Modelo VAR (Vector Autorregresivo Multivariado)
        Modela simultáneamente los 4 KPI's como un sistema interdependiente donde cada variable depende de sus propios rezagos y de los rezagos de las demás:
        """)
        st.latex(r"\mathbf{Y}_t = \mathbf{c} + \mathbf{A}_1 \mathbf{Y}_{t-1} + \dots + \mathbf{A}_p \mathbf{Y}_{t-p} + \boldsymbol{\epsilon}_t, \quad \mathbf{Y}_t \in \mathbb{R}^4")
        st.markdown("""
        * **Configuración:** (100% - Cumplimiento Proyectado 2025)\\text{VAR}(p=1)(100% - Cumplimiento Proyectado 2025) seleccionado por criterios de información AIC / BIC para preservar grados de libertad.
        * **Fortaleza:** Modela la **co-evolución y retroalimentación** entre separación comunitaria, toneladas e índices de cumplimiento.
        * **Ideal para:** **Tasa de Captura (KPI 2)** y **Cumplimiento REP (KPI 4)** como variables de cociente sistémico.
        """)

# ----------------------------------------------------------------------------------
# 4. BARRA LATERAL (SIDEBAR): FILTROS DE OPERACIÓN
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Filtros de Modelación")
    
    # Filtro de Modelo
    modelo_opciones = [
        "Enfoque Híbrido Recomendado",
        "S/ARIMAX (Univariado Estacional + Exógenas)",
        "VAR (Vector Autorregresivo Multivariado)"
    ]
    modelo_sel = st.selectbox("Paradigma de Modelación", modelo_opciones, index=0)
    
    # Mapeo de sufijo de columnas según modelo
    sufijo_modelo = {
        "Enfoque Híbrido Recomendado": "hibrido",
        "S/ARIMAX (Univariado Estacional + Exógenas)": "sarimax",
        "VAR (Vector Autorregresivo Multivariado)": "var"
    }[modelo_sel]
    
    # Filtro Territorial
    st.markdown("---")
    st.subheader("📍 Ámbito Territorial")
    
    clusters_opciones = ["Todos los Clusters (Toda la RM)"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento (Cluster)", clusters_opciones, index=0)
    
    if cluster_sel != "Todos los Clusters (Toda la RM)" and not df_series.empty:
        c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        comunas_disp = sorted(df_series[df_series['cluster'] == c_id]['comuna'].unique().tolist())
    else:
        comunas_disp = sorted(df_series['comuna'].unique().tolist()) if not df_series.empty else []
        
    comuna_sel = st.selectbox("Comuna a Evaluar", ["Toda la Región Metropolitana (Total Agregado)"] + comunas_disp, index=0)
    
    # Filtro de KPI
    st.markdown("---")
    st.subheader("🎯 Indicador a Analizar")
    kpi_opciones = {
        "kpi_all": "Todos los KPI's (Matriz 2x2)",
        "kpi1_participacion_pct": "KPI 1: Participación de Hogares (%)",
        "kpi2_tasa_captura_pct": "KPI 2: Tasa de Captura EyE (%)",
        "kpi3_ton_eye_mes": "KPI 3: Toneladas Recolectadas (ton/mes)",
        "kpi4_cumplimiento_rep_pct": "KPI 4: Cumplimiento Metas REP (%)"
    }
    kpi_sel_key = st.selectbox("Seleccione KPI", options=list(kpi_opciones.keys()), format_func=lambda x: kpi_opciones[x], index=0)

# ----------------------------------------------------------------------------------
# 5. FILTRADO Y AGREGACIÓN TEMPORAL DE DATOS
# ----------------------------------------------------------------------------------
df_work = df_series.copy()

if cluster_sel != "Todos los Clusters (Toda la RM)":
    c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
    df_work = df_work[df_work['cluster'] == c_id]

if comuna_sel != "Toda la Región Metropolitana (Total Agregado)":
    df_work = df_work[df_work['comuna'] == comuna_sel]
    titulo_ambito = f"{comuna_sel} ({cluster_sel})"
else:
    titulo_ambito = "Región Metropolitana de Santiago (Total Agregado)" if cluster_sel == "Todos los Clusters (Toda la RM)" else f"Agregado {cluster_sel}"

# Agrupación temporal mes a mes (2022-01 a 2025-12, 48 períodos)
df_ts_plot = df_work.groupby(['periodo', 'año', 'mes', 'mes_nombre', 'es_proyeccion'], as_index=False).agg({
    f'kpi1_{sufijo_modelo}': 'mean',
    f'kpi2_{sufijo_modelo}': 'mean',
    f'kpi3_{sufijo_modelo}': 'sum' if comuna_sel == "Toda la Región Metropolitana (Total Agregado)" or cluster_sel != "Todos los Clusters (Toda la RM)" and comuna_sel.startswith("Toda") else 'mean',
    f'kpi4_{sufijo_modelo}': 'mean',
    'kpi1_participacion_pct': 'mean',
    'kpi2_tasa_captura_pct': 'mean',
    'kpi3_ton_eye_mes': 'sum' if comuna_sel == "Toda la Región Metropolitana (Total Agregado)" or cluster_sel != "Todos los Clusters (Toda la RM)" and comuna_sel.startswith("Toda") else 'mean',
    'kpi4_cumplimiento_rep_pct': 'mean'
}).sort_values('periodo').reset_index(drop=True)

# ----------------------------------------------------------------------------------
# 6. SECCIÓN 1: SÍNTESIS DE MÉTRICAS Y RENDIMIENTO COMPARATIVO
# ----------------------------------------------------------------------------------
st.subheader("📊 Evaluación de Modelos de Series de Tiempo (Test Hold-Out 2024-2H)")

col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    st.metric(
        label="S/ARIMAX WMAPE Promedio",
        value="0.37%",
        delta="R² = 0.984 en Toneladas",
        border=True
    )
with col_m2:
    st.metric(
        label="VAR WMAPE Promedio",
        value="3.11%",
        delta="Co-evolución multivariada",
        border=True
    )
with col_m3:
    st.metric(
        label="Modelo Recomendado KPI 1 & 3",
        value="S/ARIMAX",
        delta="Dominancia Estacional s=12",
        border=True
    )
with col_m4:
    st.metric(
        label="Modelo Recomendado KPI 2 & 4",
        value="VAR / Sistémico",
        delta="Interdependencia de Cociente",
        border=True
    )

# Tabla de métricas oficial
if not df_metrics.empty:
    with st.expander("📋 Ver Tabla Detallada de Métricas Econométricas (AIC, BIC, RMSE, MAE, WMAPE, R²)", expanded=False):
        df_show_metrics = df_metrics.copy()
        df_show_metrics.rename(columns={
            'nombre_kpi': 'Indicador Clave (KPI)',
            'modelo': 'Modelo Econométrico',
            'aic': 'AIC',
            'bic': 'BIC',
            'rmse': 'RMSE',
            'mae': 'MAE',
            'wmape_pct': 'WMAPE (%)',
            'r2': 'R²'
        }, inplace=True)
        st.dataframe(
            df_show_metrics[['Indicador Clave (KPI)', 'Modelo Econométrico', 'RMSE', 'MAE', 'WMAPE (%)', 'R²', 'AIC']].style.format({
                'RMSE': '{:,.2f}',
                'MAE': '{:,.2f}',
                'WMAPE (%)': '{:.2f}%',
                'R²': '{:.3f}',
                'AIC': '{:,.1f}'
            }),
            use_container_width=True
        )

# ----------------------------------------------------------------------------------
# 7. SECCIÓN 2: GRÁFICOS DE PROYECCIÓN TEMPORAL (2022 - 2025)
# ----------------------------------------------------------------------------------
st.markdown("---")
st.subheader(f"📈 Proyección Temporal 2022 – 2025: **{titulo_ambito}**")
st.caption(f"Visualizando trayectoria histórica (2022–2024) y proyección prospectiva (2025) bajo el **{modelo_sel}**.")

# Separar histórico y proyectado
df_hist = df_ts_plot[df_ts_plot['es_proyeccion'] == 0].copy()
df_proj = df_ts_plot[df_ts_plot['es_proyeccion'] == 1].copy()

# Conectar el último punto histórico con el primero proyectado para continuidad visual
if not df_hist.empty and not df_proj.empty:
    df_proj_connected = pd.concat([df_hist.iloc[[-1]], df_proj], ignore_index=True)
else:
    df_proj_connected = df_proj.copy()

def plot_kpi_series(kpi_code, kpi_label, unit_label, color_hex):
    fig = go.Figure()
    
    # Serie histórica
    fig.add_trace(go.Scatter(
        x=df_hist['periodo'],
        y=df_hist[kpi_code],
        mode='lines+markers',
        name='Histórico Real (2022-2024)',
        line=dict(color='#1f77b4', width=2.5),
        marker=dict(size=5),
        hovertemplate="<b>Mes:</b> %{x|%B %Y}<br><b>Real:</b> %{y:,.2f} " + unit_label + "<extra></extra>"
    ))
    
    # Serie proyectada 2025
    fig.add_trace(go.Scatter(
        x=df_proj_connected['periodo'],
        y=df_proj_connected[f'{kpi_code.split("_")[0]}_{sufijo_modelo}'],
        mode='lines+markers',
        name=f'Proyección 2025 ({modelo_sel.split()[0]})',
        line=dict(color=color_hex, width=3, dash='dash'),
        marker=dict(size=6, symbol='diamond'),
        hovertemplate="<b>Mes:</b> %{x|%B %Y}<br><b>Proyección:</b> %{y:,.2f} " + unit_label + "<extra></extra>"
    ))
    
    # Banda sombreada en zona proyectada 2025
    fig.add_vrect(
        x0="2025-01-01", x1="2025-12-01",
        fillcolor="rgba(148, 103, 189, 0.08)", opacity=1,
        layer="below", line_width=0,
        annotation_text="Horizonte Proyectado 2025", annotation_position="top left"
    )
    
    # Líneas de referencia legal para KPI 4
    if kpi_code == 'kpi4_cumplimiento_rep_pct':
        fig.add_hline(y=100.0, line_dash="dot", line_color="green", annotation_text="Meta REP 100% (Cumplimiento Total)")
        
    fig.update_layout(
        title=f"<b>{kpi_label}</b> — Trayectoria Histórica y Pronóstico",
        xaxis_title="Período Mensual",
        yaxis_title=unit_label,
        hovermode="x unified",
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

if kpi_sel_key == "kpi_all":
    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.plotly_chart(plot_kpi_series('kpi1_participacion_pct', '1. Participación de Hogares (%)', '%', '#2ca02c'), use_container_width=True)
    with row1_c2:
        st.plotly_chart(plot_kpi_series('kpi2_tasa_captura_pct', '2. Tasa de Captura de EyE (%)', '%', '#ff7f0e'), use_container_width=True)
        
    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.plotly_chart(plot_kpi_series('kpi3_ton_eye_mes', '3. Toneladas Recolectadas (ton/mes)', 'ton/mes', '#9467bd'), use_container_width=True)
    with row2_c2:
        st.plotly_chart(plot_kpi_series('kpi4_cumplimiento_rep_pct', '4. Cumplimiento Metas REP (%)', '%', '#d62728'), use_container_width=True)
else:
    unidades = {
        'kpi1_participacion_pct': ('1. Participación de Hogares (%)', '%', '#2ca02c'),
        'kpi2_tasa_captura_pct': ('2. Tasa de Captura de EyE (%)', '%', '#ff7f0e'),
        'kpi3_ton_eye_mes': ('3. Toneladas Recolectadas (ton/mes)', 'ton/mes', '#9467bd'),
        'kpi4_cumplimiento_rep_pct': ('4. Cumplimiento Metas REP (%)', '%', '#d62728')
    }
    lbl, unit, col = unidades[kpi_sel_key]
    st.plotly_chart(plot_kpi_series(kpi_sel_key, lbl, unit, col), use_container_width=True)

# ----------------------------------------------------------------------------------
# 8. SECCIÓN 3: NUEVO MÉTODO — RANKING DINÁMICO DE PRIORIZACIÓN BASADO EN KPIS 2025
# ----------------------------------------------------------------------------------
st.markdown("---")
st.subheader("🏆 Nuevo Método: Ranking Dinámico de Priorización Basado en KPI's 2025")
st.markdown("""
A diferencia del **Ranking AHP Estático 2024** (que clasifica a las comunas evaluando la foto del pasado), 
este **Nuevo Método Dinámico** utiliza las proyecciones de los modelos para orientar los recursos de ReSimple 
hacia las comunas con mayor **brecha de cumplimiento futuro y mayor masa crítica en 2025**.
""")

with st.expander("📐 Formulación Matemática del Score Dinámico de Priorización 2025", expanded=False):
    st.markdown("""
    El **Score Dinámico 2025** normaliza las proyecciones de los KPI's en escala (100% - Cumplimiento Proyectado 2025)[0, 100](100% - Cumplimiento Proyectado 2025) y pondera cuatro dimensiones de decisión:
    """)
    st.latex(r"\text{Score Dinámico}_{2025} = 0{,}35 \cdot \text{Brecha REP}_{2025} + 0{,}25 \cdot \text{Brecha Part.}_{2025} + 0{,}25 \cdot \text{Escala Ton}_{2025} + 0{,}15 \cdot \text{Brecha Captura}_{2025}")
    st.markdown("""
    * 🎯 **Brecha de Cumplimiento REP ((100% - Cumplimiento Proyectado 2025)35%(100% - Cumplimiento Proyectado 2025)):** (100% - Cumplimiento Proyectado 2025)(100% - \text{Cumplimiento Proyectado}_{2025})(100% - Cumplimiento Proyectado 2025) frente a la nueva meta legal ((100% - Cumplimiento Proyectado 2025)18{,}0%(100% - Cumplimiento Proyectado 2025)).
    * 👥 **Brecha de Participación ((100% - Cumplimiento Proyectado 2025)25%(100% - Cumplimiento Proyectado 2025)):** (100% - Cumplimiento Proyectado 2025)(100% - \text{Participación Proyectada}_{2025})(100% - Cumplimiento Proyectado 2025) para movilizar hogares desvinculados.
    * ⚖️ **Escala de Toneladas ((100% - Cumplimiento Proyectado 2025)25%(100% - Cumplimiento Proyectado 2025)):** Toneladas netas proyectadas para asegurar el cumplimiento agregado del Sistema de Gestión.
    * 📦 **Brecha de Tasa de Captura ((100% - Cumplimiento Proyectado 2025)15%(100% - Cumplimiento Proyectado 2025)):** Ineficiencia relativa de recuperación frente a la generación potencial comunal.
    """)

# Gráfico Comparativo: Ranking Dinámico 2025 vs. Ranking Estático 2024 (Top 15)
if not df_ranking_dinamico.empty:
    top15_din = df_ranking_dinamico.head(15).copy().sort_values('Score_KPIs_2025', ascending=True)
    
    fig_comp_rank = go.Figure()
    
    fig_comp_rank.add_trace(go.Bar(
        y=top15_din['comuna'],
        x=top15_din['Score_Ajustado'],
        name='Score Estático 2024 (AHP)',
        orientation='h',
        marker_color='#aec7e8'
    ))
    
    fig_comp_rank.add_trace(go.Bar(
        y=top15_din['comuna'],
        x=top15_din['Score_KPIs_2025'],
        name='Nuevo Score Dinámico 2025 (KPIs)',
        orientation='h',
        marker_color='#1f77b4'
    ))
    
    fig_comp_rank.update_layout(
        title="<b>Comparativa de Priorización: Top 15 Comunas (Ranking Dinámico 2025 vs. Estático 2024)</b>",
        barmode='group',
        xaxis_title="Score de Priorización (0 - 100 puntos)",
        yaxis_title="",
        template="plotly_white",
        height=520,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_comp_rank, use_container_width=True)
    
    # Tabla Detallada con Delta de Ranking
    st.markdown("### 📋 Matriz de Ranking Dinámico Proyectado 2025 (52 Comunas)")
    
    df_tabla_rank = df_ranking_dinamico[[
        'Rank_Dinamico_2025', 'comuna', 'cluster_nombre', 'Score_KPIs_2025',
        'Ranking_Global_Ajustado', 'Delta_Ranking', 'kpi1_proy_2025',
        'kpi2_tasa_proy_2025', 'kpi3_ton_proy_2025', 'kpi4_cumpl_proy_2025'
    ]].copy()
    
    df_tabla_rank.rename(columns={
        'Rank_Dinamico_2025': 'Rank Dinámico 2025',
        'comuna': 'Comuna',
        'cluster_nombre': 'Segmento Cluster',
        'Score_KPIs_2025': 'Score Dinámico (0-100)',
        'Ranking_Global_Ajustado': 'Rank Estático 2024',
        'Delta_Ranking': 'Variación Puestos (Δ)',
        'kpi1_proy_2025': 'Participación Proy (%)',
        'kpi2_tasa_proy_2025': 'Tasa Captura Proy (%)',
        'kpi3_ton_proy_2025': 'Captura Proy (ton/mes)',
        'kpi4_cumpl_proy_2025': 'Cumplimiento REP Proy (%)'
    }, inplace=True)
    
    def estilo_delta(val):
        if val > 0:
            return 'background-color: rgba(44, 160, 44, 0.25); color: #2ca02c; font-weight: bold;'
        elif val < 0:
            return 'background-color: rgba(214, 39, 40, 0.25); color: #d62728; font-weight: bold;'
        else:
            return 'color: #7f7f7f;'
            
    styler_rank = df_tabla_rank.style.format({
        'Score Dinámico (0-100)': '{:.1f} pts',
        'Participación Proy (%)': '{:.1f}%',
        'Tasa Captura Proy (%)': '{:.1f}%',
        'Captura Proy (ton/mes)': '{:,.1f} t',
        'Cumplimiento REP Proy (%)': '{:.1f}%',
        'Variación Puestos (Δ)': '{:+d}'
    }).map(estilo_delta, subset=['Variación Puestos (Δ)'])
    
    st.dataframe(styler_rank, use_container_width=True, height=480)
    
    # Botón de Descarga CSV
    csv_rank = df_ranking_dinamico.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Matriz de Ranking Dinámico Proyectado 2025 (CSV)",
        data=csv_rank,
        file_name="ranking_dinamico_kpis_2025_resimple.csv",
        mime="text/csv"
    )
