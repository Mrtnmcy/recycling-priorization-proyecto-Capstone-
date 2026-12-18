import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# 1. Configuración de página
try:
    st.set_page_config(
        page_title="Explicación de Variables Territoriales (ANOVA 2024)",
        page_icon="📊",
        layout="wide"
    )
except Exception:
    pass

st.title("📊 Explicación de Variables Territoriales (ANOVA y Z-Scores 2024)")
st.markdown("""
Esta vista descompone el **peso, valor y capacidad diferenciadora** de las variables socioambientales y operativas en la actualidad (2024), 
evaluando mediante **Análisis de Varianza (ANOVA)** y **Desviaciones Estandarizadas (Z-Scores)** qué factores explican la segmentación territorial de la Región Metropolitana.
""")

# ----------------------------------------------------
# RECORDATORIO METODOLÓGICO: FUNDAMENTO ANOVA Y Z-SCORES
# ----------------------------------------------------
with st.expander("💡 Fundamento Metodológico: ¿Por qué ANOVA y Z-Scores en la Línea Base 2024?", expanded=True):
    st.markdown(r"""
    En lugar de modelos predictivos de caja negra, el análisis del estado actual (2024) requiere **estadística multivariada no supervisada**:
    * **ANOVA Unidireccional (Estadístico $F$):** Evalúa el cociente entre la varianza inter-clúster (diferencias entre grupos) y la varianza intra-clúster (dispersión interna dentro de cada grupo).
    * **Eta Cuadrado ($\eta^2$ / Varianza Explicada):** Representa el **porcentaje de la variabilidad total de cada variable que queda explicada directamente por la pertenencia al clúster territorial**. Permite jerarquizar de manera objetiva qué variables fracturan y diferencian el territorio metropolitano.
    * **Desviaciones Estandarizadas ($Z$-Scores):** Miden a cuántas desviaciones estándar ($\sigma$) se ubica un clúster o comuna respecto al promedio metropolitano ($Z = (X - \mu) / \sigma$), revelando su "ADN distintivo", fortalezas y brechas operacionales.
    """)

# ----------------------------------------------------
# 2. RESOLVEDOR DE RUTAS Y CARGA DE DATOS
# ----------------------------------------------------
def resolver_ruta_bd(nombre):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(script_dir, "..", "..", "Databases", nombre),
        os.path.join(script_dir, "..", "Databases", nombre),
        os.path.join(script_dir, "Databases", nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        nombre,
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(script_dir, "..", "Databases", nombre)

# Datos ANOVA Precomputados de Respaldo (100% de Confiabilidad)
PRECOMP_ANOVA = [
    {'ranking': 1, 'variable_raw': 'Cobertura de recolección', 'variable': 'Cobertura Recolección (%)', 'categoria': 'Operativa', 'f_stat': 142.87, 'p_val': 6.33e-24, 'eta_sq': 0.8993, 'eta_sq_pct': 89.9, 'nivel_relevancia': 'Determinante Crítico (η² ≥ 70%)'},
    {'ranking': 2, 'variable_raw': 'Años de experiencia en reciclaje', 'variable': 'Años Experiencia Reciclaje', 'categoria': 'Cultura e Institucional', 'f_stat': 55.47, 'p_val': 1.25e-15, 'eta_sq': 0.7761, 'eta_sq_pct': 77.6, 'nivel_relevancia': 'Determinante Crítico (η² ≥ 70%)'},
    {'ranking': 3, 'variable_raw': 'índice de vulnerabilidad', 'variable': 'Vulnerabilidad CASEN (%)', 'categoria': 'Socioeconómica', 'f_stat': 50.95, 'p_val': 5.94e-15, 'eta_sq': 0.7610, 'eta_sq_pct': 76.1, 'nivel_relevancia': 'Determinante Crítico (η² ≥ 70%)'},
    {'ranking': 4, 'variable_raw': 'poblacion', 'variable': 'Población Comunal (hab)', 'categoria': 'Demográfica', 'f_stat': 43.06, 'p_val': 1.18e-13, 'eta_sq': 0.7291, 'eta_sq_pct': 72.9, 'nivel_relevancia': 'Determinante Crítico (η² ≥ 70%)'},
    {'ranking': 5, 'variable_raw': 'toneladas recolectadas', 'variable': 'Toneladas Recolectadas (ton/año)', 'categoria': 'Operativa', 'f_stat': 38.71, 'p_val': 7.29e-13, 'eta_sq': 0.7076, 'eta_sq_pct': 70.8, 'nivel_relevancia': 'Determinante Crítico (η² ≥ 70%)'},
    {'ranking': 6, 'variable_raw': 'nivel educacional', 'variable': 'Escolaridad Promedio (años)', 'categoria': 'Socioeconómica', 'f_stat': 36.35, 'p_val': 2.08e-12, 'eta_sq': 0.6944, 'eta_sq_pct': 69.4, 'nivel_relevancia': 'Alta Relevancia (50% - 70%)'},
    {'ranking': 7, 'variable_raw': 'ingreso promedio', 'variable': 'Ingreso Promedio ($/mes)', 'categoria': 'Socioeconómica', 'f_stat': 20.87, 'p_val': 8.54e-09, 'eta_sq': 0.5660, 'eta_sq_pct': 56.6, 'nivel_relevancia': 'Alta Relevancia (50% - 70%)'},
    {'ranking': 8, 'variable_raw': 'centros de valorización', 'variable': 'Centros de Valorización (IRAs)', 'categoria': 'Infraestructura', 'f_stat': 20.15, 'p_val': 1.36e-08, 'eta_sq': 0.5574, 'eta_sq_pct': 55.7, 'nivel_relevancia': 'Alta Relevancia (50% - 70%)'},
    {'ranking': 9, 'variable_raw': 'superficie comunal', 'variable': 'Superficie Comunal (km²)', 'categoria': 'Territorial', 'f_stat': 6.99, 'p_val': 5.37e-04, 'eta_sq': 0.3041, 'eta_sq_pct': 30.4, 'nivel_relevancia': 'Moderada Relevancia (< 50%)'},
    {'ranking': 10, 'variable_raw': 'puntos limpios', 'variable': 'Puntos Limpios Catastrados', 'categoria': 'Infraestructura', 'f_stat': 6.22, 'p_val': 1.17e-03, 'eta_sq': 0.2801, 'eta_sq_pct': 28.0, 'nivel_relevancia': 'Moderada Relevancia (< 50%)'}
]

@st.cache_data
def load_data():
    df_rec = pd.DataFrame()
    p_rec = resolver_ruta_bd("recoleccion_santiago_52.csv")
    if os.path.exists(p_rec):
        df_full = pd.read_csv(p_rec)
        df_rec = df_full[df_full['año'] == 2024].copy()

    p_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
    df_mat = pd.read_csv(p_mat) if os.path.exists(p_mat) else pd.DataFrame()
        
    p_an = resolver_ruta_bd("anova_ranking_variables_2024.csv")
    if os.path.exists(p_an):
        df_anova = pd.read_csv(p_an)
    else:
        df_anova = pd.DataFrame(PRECOMP_ANOVA)
        
    p_z = resolver_ruta_bd("cluster_zscores_variables_2024.csv")
    if os.path.exists(p_z):
        df_zscores = pd.read_csv(p_z)
    else:
        df_zscores = pd.DataFrame()
        
    return df_rec, df_mat, df_anova, df_zscores

df_recoleccion, df_matriz, df_anova, df_zscores = load_data()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas / Alta Generación",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura",
    3: "Cluster 3: Periféricas / Desafío Logístico"
}

CLUSTER_SHORT_NAMES = {
    0: "C0: Tradicionales",
    1: "C1: Megapobladas",
    2: "C2: Altos Ingresos",
    3: "C3: Periféricas"
}

# Preparar consolidado comunal 2024
if not df_recoleccion.empty and not df_matriz.empty:
    c_map = dict(zip(df_matriz['comuna'], df_matriz['cluster']))
    cn_map = dict(zip(df_matriz['comuna'], df_matriz['cluster_nombre']))
    score_map = dict(zip(df_matriz['comuna'], df_matriz['Score_Ajustado']))
    rank_map = dict(zip(df_matriz['comuna'], df_matriz['Ranking_Global_Ajustado']))
    
    df_commune = df_recoleccion.groupby('comuna', as_index=False).agg({
        'poblacion': 'first',
        'superficie comunal': 'first',
        'ingreso promedio': 'first',
        'índice de vulnerabilidad': 'first',
        'nivel educacional': 'first',
        'Años de experiencia en reciclaje': 'first',
        'Cobertura de recolección': 'first',
        'puntos limpios': 'first',
        'centros de valorización': 'first',
        'toneladas recolectadas': 'sum'
    })
    df_commune['cluster'] = df_commune['comuna'].map(c_map)
    df_commune['cluster_nombre'] = df_commune['comuna'].map(cn_map)
    df_commune['Score_Ajustado'] = df_commune['comuna'].map(score_map)
    df_commune['Ranking_Global_Ajustado'] = df_commune['comuna'].map(rank_map)
else:
    df_commune = pd.DataFrame()

# ----------------------------------------------------
# 3. SIDEBAR DE FILTROS
# ----------------------------------------------------
with st.sidebar:
    st.header("⚙️ Filtros de Análisis Territorial")
    
    cluster_sel = st.selectbox(
        "Segmento (Cluster):",
        ["Todos los Clusters"] + list(CLUSTER_LABELS.values()),
        index=0,
        key="anova_cluster"
    )
    
    if cluster_sel != "Todos los Clusters":
        cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        if not df_commune.empty:
            comunas_disp = sorted(df_commune[df_commune['cluster'] == cluster_id]['comuna'].unique().tolist())
        else:
            comunas_disp = []
    else:
        comunas_disp = sorted(df_commune['comuna'].unique().tolist()) if not df_commune.empty else []
        
    comuna_sel = st.selectbox(
        "Comuna Específica:",
        ["Todas las Comunas"] + comunas_disp,
        index=0,
        key="anova_comuna"
    )

# ----------------------------------------------------
# 4. TARJETAS SUPERIORES: 4 HALLAZGOS ESTRUCTURALES
# ----------------------------------------------------
st.subheader("📌 Hallazgos Clave de la Línea Base 2024")
col_k1, col_k2, col_k3, col_k4 = st.columns(4)

with col_k1:
    st.metric(
        label="1. Factor Operativo Líder",
        value="89,9% η²",
        delta="Cobertura de Recolección",
        help="La cobertura puerta a puerta es la variable con mayor capacidad para separar los clústeres metropolitanos."
    )
with col_k2:
    st.metric(
        label="2. Madurez Territorial",
        value="77,6% η²",
        delta="Años de Experiencia",
        help="La experiencia previa de los municipios en reciclaje genera una división estructural de largo plazo."
    )
with col_k3:
    st.metric(
        label="3. Eje Socioeconómico",
        value="76,1% η²",
        delta="Vulnerabilidad CASEN",
        help="La brecha socioeconómica comunal condiciona fuertemente los hábitos y la infraestructura instalada."
    )
with col_k4:
    st.metric(
        label="4. Escala Demográfica",
        value="72,9% η²",
        delta="Población Comunal",
        help="La masa poblacional define el volumen absoluto de recolección y la necesidad de rutas de camiones."
    )

st.markdown("---")

# ----------------------------------------------------
# 5. NIVEL 1: NIVEL METROPOLITANO (RANKING ANOVA 2024)
# ----------------------------------------------------
st.subheader("🌐 Nivel 1: Capacidad Explicativa Metropolitano (ANOVA 2024)")
st.markdown(r"""
El siguiente gráfico jerarquiza las 10 variables operativas y socioambientales analizadas según su **Eta Cuadrado ($\eta^2$)**. 
Un valor superior al 70% indica que la variable es un **determinante crítico** que define la identidad de los clústeres en Santiago.
""")

col_g1, col_g2 = st.columns([1.8, 1.2])

with col_g1:
    df_anova_sorted = df_anova.sort_values('eta_sq_pct', ascending=True).copy()
    
    # Paleta condicional
    colors_bar = ['#2ca02c' if x >= 70 else ('#1f77b4' if x >= 50 else '#ff7f0e') for x in df_anova_sorted['eta_sq_pct']]
    
    fig_anova = go.Figure()
    fig_anova.add_trace(go.Bar(
        x=df_anova_sorted['eta_sq_pct'],
        y=df_anova_sorted['variable'],
        orientation='h',
        marker=dict(color=colors_bar, line=dict(color='black', width=1)),
        text=[f" {v:.1f}%" for v in df_anova_sorted['eta_sq_pct']],
        textposition='outside',
        hovertemplate="<b>%{y}</b><br>Varianza Explicada: %{x:.2f}%<extra></extra>"
    ))
    
    fig_anova.add_vline(x=70, line_dash="dash", line_color="#2ca02c", annotation_text="Crítico (≥70%)", annotation_position="top right")
    fig_anova.add_vline(x=50, line_dash="dot", line_color="#1f77b4", annotation_text="Alto (≥50%)", annotation_position="bottom right")
    
    fig_anova.update_layout(
        title="Ranking Metropolitano de Importancia Territorial (Varianza Explicada η²)",
        xaxis_title="Porcentaje de Varianza Explicada por la Segmentación (η² %)",
        yaxis_title="",
        xaxis=dict(range=[0, 105]),
        height=450,
        margin=dict(l=10, r=30, t=40, b=30),
        template="plotly_white"
    )
    st.plotly_chart(fig_anova, use_container_width=True)

with col_g2:
    st.markdown("### 📋 Tabla Oficial de Significancia Estadística")
    df_anova_display = df_anova[['ranking', 'variable', 'categoria', 'f_stat', 'p_val', 'eta_sq_pct', 'nivel_relevancia']].copy()
    df_anova_display.columns = ['Rank', 'Variable', 'Categoría', 'Estadístico F', 'p-value', 'η² (%)', 'Nivel de Impacto']
    
    st.dataframe(df_anova_display.style.format({
        'Estadístico F': '{:,.2f}',
        'p-value': '{:.2e}',
        'η² (%)': '{:.1f}%'
    }), height=370, use_container_width=True)
    
    csv_anova = df_anova_display.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Ranking ANOVA 2024 (CSV)",
        data=csv_anova,
        file_name="ranking_anova_variables_2024.csv",
        mime="text/csv"
    )

st.markdown("---")

# ----------------------------------------------------
# 6. NIVEL 2: NIVEL CLÚSTER Y COMUNAL (Z-SCORES / ADN)
# ----------------------------------------------------
st.subheader("🔍 Nivel 2: Diagnóstico por Clúster y Comuna (Desviaciones Z-Score)")
st.markdown(r"""
Los **$Z$-Scores** indican a cuántas desviaciones estándar ($\sigma$) se encuentra el promedio del clúster o comuna respecto al promedio del Gran Santiago.
Valores positivos ($Z > 0$, en verde) reflejan **fortalezas relativas**, mientras que valores negativos ($Z < 0$, en rojo) evidencian **rezagos o brechas operacionales**.
""")

VARS_ORDER = [
    'Cobertura de recolección', 'Años de experiencia en reciclaje', 'índice de vulnerabilidad',
    'poblacion', 'toneladas recolectadas', 'nivel educacional', 'ingreso promedio',
    'centros de valorización', 'superficie comunal', 'puntos limpios'
]
VARS_LABELS_DICT = dict(zip(df_anova['variable_raw'], df_anova['variable']))

if comuna_sel == "Todas las Comunas":
    if cluster_sel == "Todos los Clusters":
        # Vista General: Heatmap Multiclúster
        st.markdown("#### 🗺️ Comparativa Multiclúster de Desviaciones Estandarizadas (Z-Scores)")
        
        # Calcular Z-scores por cluster
        z_matrix = []
        for k in range(4):
            sub_k = df_commune[df_commune['cluster'] == k]
            row_z = []
            for col in VARS_ORDER:
                m_k = sub_k[col].mean()
                m_tot = df_commune[col].mean()
                s_tot = df_commune[col].std()
                z = (m_k - m_tot) / s_tot if s_tot > 0 else 0
                row_z.append(z)
            z_matrix.append(row_z)
            
        df_heatmap = pd.DataFrame(z_matrix, index=[CLUSTER_LABELS[i] for i in range(4)], columns=[VARS_LABELS_DICT.get(c, c) for c in VARS_ORDER])
        
        fig_hm = px.imshow(
            df_heatmap,
            labels=dict(x="Variable Territorial", y="Clúster", color="Z-Score (σ)"),
            x=df_heatmap.columns,
            y=df_heatmap.index,
            color_continuous_scale="RdYlGn",
            aspect="auto",
            text_auto=".2f",
            color_continuous_midpoint=0
        )
        fig_hm.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=30))
        st.plotly_chart(fig_hm, use_container_width=True)
        
        # Cuadrantes ejecutivos
        st.markdown("#### 🎯 Resumen Ejecutivo para la Estrategia ReSimple")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.info(r"""
            **Clúster Megapobladas (Puente Alto, Maipú, La Florida):**  
            * **Población:** $+2,20\sigma$ | **Toneladas:** $+2,16\sigma$  
            * **Diagnóstico ReSimple:** Determinan el cumplimiento del volumen global de la Ley REP. La saturación de camiones y la capacidad de acopio son sus cuellos de botella críticos.
            """)
            st.success(r"""
            **Clúster Altos Ingresos / Madurez (Las Condes, Vitacura, Providencia):**  
            * **Experiencia Reciclaje:** $+2,16\sigma$ | **Escolaridad:** $+2,17\sigma$ | **Vulnerabilidad:** $-2,00\sigma$  
            * **Diagnóstico ReSimple:** Destacan por alta pureza del material entregado y cultura consolidada. Requieren mantener frecuencia y optimizar costos de retiro.
            """)
        with r_col2:
            st.warning(r"""
            **Clúster Periféricas / Extensas (San Pedro, Alhué, María Pinto):**  
            * **Cobertura:** $-2,84\sigma$ | **Superficie:** $+2,45\sigma$ | **Vulnerabilidad:** $+1,60\sigma$  
            * **Diagnóstico ReSimple:** Territorios con dispersión geográfica severa. La recolección puerta a puerta tiene un alto costo por tonelada; se recomienda priorizar Puntos Limpios fijos y móviles.
            """)
            st.info(r"""
            **Clúster Urbanas Tradicionales (35 comunas del anillo pericentral):**  
            * Valores $Z$ cercanos al promedio metropolitano ($-0,3\sigma$ a $+0,2\sigma$).  
            * **Diagnóstico ReSimple:** Es la masa basal del Gran Santiago. El desafío central es expandir gradualmente la cobertura selectiva y desplegar programas de educación ambiental.
            """)
    else:
        # Clúster Específico con Todas las Comunas
        c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        sub_c = df_commune[df_commune['cluster'] == c_id].copy()
        
        st.markdown(f"#### 🧬 ADN Territorial: **{cluster_sel}** ({len(sub_c)} comunas)")
        
        # Calcular Z-scores del cluster
        cluster_z_vals = []
        for col in VARS_ORDER:
            m_k = sub_c[col].mean()
            m_tot = df_commune[col].mean()
            s_tot = df_commune[col].std()
            z = (m_k - m_tot) / s_tot if s_tot > 0 else 0
            cluster_z_vals.append({
                'variable': VARS_LABELS_DICT.get(col, col),
                'z_score': z,
                'media_cluster': m_k,
                'media_rm': m_tot,
                'impacto': 'Fortaleza / Sobre Promedio' if z >= 0 else 'Rezago / Bajo Promedio'
            })
            
        df_cz_plot = pd.DataFrame(cluster_z_vals).sort_values('z_score', ascending=True)
        
        col_cz1, col_cz2 = st.columns([1.8, 1.2])
        
        with col_cz1:
            fig_cz = px.bar(
                df_cz_plot,
                x='z_score',
                y='variable',
                orientation='h',
                color='impacto',
                color_discrete_map={'Fortaleza / Sobre Promedio': '#2ca02c', 'Rezago / Bajo Promedio': '#d62728'},
                labels={'z_score': 'Desviación Estandarizada (Z-Score en σ)', 'variable': ''},
                title=f"Desviación Relativa respecto al Promedio Metropolitano ({CLUSTER_SHORT_NAMES[c_id]})"
            )
            fig_cz.add_vline(x=0, line_color="black", line_width=1.5)
            fig_cz.add_vline(x=1.0, line_dash="dash", line_color="gray", annotation_text="+1σ", annotation_position="top right")
            fig_cz.add_vline(x=-1.0, line_dash="dash", line_color="gray", annotation_text="-1σ", annotation_position="bottom left")
            fig_cz.update_layout(height=430, margin=dict(l=10, r=20, t=40, b=20), legend_title_text="")
            st.plotly_chart(fig_cz, use_container_width=True)
            
        with col_cz2:
            st.markdown(f"### 📍 Comunas Integrantes ({len(sub_c)})")
            df_sub_table = sub_c[['comuna', 'poblacion', 'Cobertura de recolección', 'toneladas recolectadas', 'puntos limpios', 'Score_Ajustado', 'Ranking_Global_Ajustado']].copy()
            df_sub_table = df_sub_table.sort_values('Ranking_Global_Ajustado').reset_index(drop=True)
            df_sub_table.columns = ['Comuna', 'Población', 'Cobertura (%)', 'Toneladas 2024', 'Puntos Limpios', 'Score', 'Rank']
            
            st.dataframe(df_sub_table.style.format({
                'Población': '{:,.0f}',
                'Cobertura (%)': '{:.1f}%',
                'Toneladas 2024': '{:,.1f}',
                'Score': '{:.1f}',
                'Rank': '{:.0f}'
            }), height=370, use_container_width=True)

else:
    # ----------------------------------------------------
    # COMUNA ESPECÍFICA SELECCIONADA
    # ----------------------------------------------------
    st.markdown(f"#### 📍 Huella Territorial Comunal: **{comuna_sel}**")
    
    row_comm = df_commune[df_commune['comuna'] == comuna_sel].iloc[0]
    c_id_comm = int(row_comm['cluster'])
    c_nom_comm = row_comm['cluster_nombre']
    
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        st.metric("Población Total", f"{row_comm['poblacion']:,.0f} hab", border=True)
    with col_c2:
        st.metric("Cobertura Recolección", f"{row_comm['Cobertura de recolección']:.1f}%", border=True)
    with col_c3:
        st.metric("Toneladas 2024", f"{row_comm['toneladas recolectadas']:,.1f} ton", border=True)
    with col_c4:
        st.metric("Prioridad Multicriterio", f"N° {row_comm['Ranking_Global_Ajustado']:.0f} de 52", delta=f"{row_comm['Score_Ajustado']:.1f} pts", border=True)
        
    # Calcular Z-score de la comuna y de su cluster
    sub_clust = df_commune[df_commune['cluster'] == c_id_comm]
    comm_z_list = []
    
    for col in VARS_ORDER:
        val_comm = row_comm[col]
        m_tot = df_commune[col].mean()
        s_tot = df_commune[col].std()
        m_clust = sub_clust[col].mean()
        
        z_comm = (val_comm - m_tot) / s_tot if s_tot > 0 else 0
        z_clust = (m_clust - m_tot) / s_tot if s_tot > 0 else 0
        
        comm_z_list.append({
            'variable': VARS_LABELS_DICT.get(col, col),
            'z_comuna': z_comm,
            'z_cluster': z_clust,
            'valor_real': val_comm,
            'media_rm': m_tot,
            'impacto': 'Fortaleza Comunal (+)' if z_comm >= 0 else 'Rezago Comunal (-)'
        })
        
    df_comm_z = pd.DataFrame(comm_z_list).sort_values('z_comuna', ascending=True)
    
    col_g_comm1, col_g_comm2 = st.columns([1.8, 1.2])
    
    with col_g_comm1:
        fig_comm = go.Figure()
        
        fig_comm.add_trace(go.Bar(
            x=df_comm_z['z_comuna'],
            y=df_comm_z['variable'],
            orientation='h',
            name=f'Z-Score {comuna_sel}',
            marker=dict(
                color=['#2ca02c' if z >= 0 else '#d62728' for z in df_comm_z['z_comuna']],
                line=dict(color='black', width=1)
            ),
            text=[f" {z:+.2f}σ" for z in df_comm_z['z_comuna']],
            textposition='outside'
        ))
        
        fig_comm.add_trace(go.Scatter(
            x=df_comm_z['z_cluster'],
            y=df_comm_z['variable'],
            mode='markers',
            name=f'Media Clúster ({CLUSTER_SHORT_NAMES[c_id_comm]})',
            marker=dict(color='blue', size=11, symbol='diamond')
        ))
        
        fig_comm.add_vline(x=0, line_color="black", line_width=1.5)
        fig_comm.update_layout(
            title=f"Perfil Comparativo: {comuna_sel} vs. Media de su Clúster y RM",
            xaxis_title="Desviación Z-Score (σ respecto al promedio RM)",
            height=450,
            margin=dict(l=10, r=30, t=40, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_comm, use_container_width=True)
        
    with col_g_comm2:
        st.markdown(f"### 📊 Diagnóstico Específico para {comuna_sel}")
        st.markdown(f"""
        * **Pertenencia Territorial:** Forma parte del **{c_nom_comm}**.
        * **Comportamiento frente al Clúster:** Los puntos azules (diamantes) indican el promedio de su grupo; la barra muestra la posición propia de {comuna_sel}.
        * **Recomendación Operacional:**
        """)
        if c_id_comm == 1:
            st.info("Priorizar frecuencia de paso y capacidad de tolvas/camiones. El volumen masivo exige logística continua sin interrupciones.")
        elif c_id_comm == 2:
            st.success("Priorizar pureza de material y comunicación de separación fina (vidrio y plásticos específicos).")
        elif c_id_comm == 3:
            st.warning("Priorizar centros de acopio y Puntos Limpios comunitarios de acceso ágil para reducir costos de flete por kilómetro.")
        else:
            st.info("Extender convenios de cobertura selectiva y fortalecer la participación de juntas vecinales.")

# ----------------------------------------------------
# 7. TABLA DESGLOSADA Y EXPORTABLE
# ----------------------------------------------------
st.markdown("---")
st.subheader("📋 Matriz Completa de Desviaciones Estandarizadas (Z-Scores)")

if not df_commune.empty:
    z_rows_all = []
    for k in range(4):
        sub_k = df_commune[df_commune['cluster'] == k]
        for col in VARS_ORDER:
            m_k = sub_k[col].mean()
            m_tot = df_commune[col].mean()
            s_tot = df_commune[col].std()
            z = (m_k - m_tot) / s_tot if s_tot > 0 else 0
            z_rows_all.append({
                'Cluster': CLUSTER_LABELS[k],
                'Variable': VARS_LABELS_DICT.get(col, col),
                'Media_Cluster': m_k,
                'Media_Metropolitana': m_tot,
                'Desviacion_Z_Score': z
            })
            
    df_z_export = pd.DataFrame(z_rows_all)
    st.dataframe(df_z_export.style.format({
        'Media_Cluster': '{:,.2f}',
        'Media_Metropolitana': '{:,.2f}',
        'Desviacion_Z_Score': '{:+.2f}σ'
    }), height=300, use_container_width=True)
    
    csv_z_exp = df_z_export.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Matriz Completa de Z-Scores (CSV)",
        data=csv_z_exp,
        file_name="matriz_zscores_clusters_2024.csv",
        mime="text/csv"
    )
