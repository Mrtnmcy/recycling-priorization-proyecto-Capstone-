import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# 1. Configuración de página
st.set_page_config(
    page_title="Performance de Recolección ReSimple",
    page_icon="📈",
    layout="wide"
)

# Función para resolver rutas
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
def load_data():
    path_rec52 = resolver_ruta_dataset('recoleccion_santiago_52.csv')
    path_rec24 = resolver_ruta_dataset('recoleccion_santiago_2024.csv')
    path_mat = resolver_ruta_dataset('matriz_priorizacion_global_ajustada.csv')
    if not os.path.exists(path_mat):
        path_mat = resolver_ruta_dataset('matriz_priorizacion_santiago_v2.csv')
        
    src_rec = path_rec52 if os.path.exists(path_rec52) else path_rec24
    df_rec = pd.read_csv(src_rec)
    df_mat = pd.read_csv(path_mat) if os.path.exists(path_mat) else pd.DataFrame()
    return df_rec, df_mat

df_recoleccion, df_matriz = load_data()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas / Alta Generación",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura",
    3: "Cluster 3: Periféricas / Extensa Superficie"
}

if not df_matriz.empty and 'cluster' in df_matriz.columns:
    df_matriz['cluster_nombre'] = df_matriz['cluster'].map(CLUSTER_LABELS)
    cols_mat = ['comuna', 'cluster', 'cluster_nombre']
    if 'Score_Ajustado' in df_matriz.columns:
        cols_mat.append('Score_Ajustado')
    elif 'Score_Prioridad' in df_matriz.columns:
        cols_mat.append('Score_Prioridad')
    
    if 'cluster' not in df_recoleccion.columns or 'cluster_nombre' not in df_recoleccion.columns:
        df_recoleccion = pd.merge(df_recoleccion, df_matriz[cols_mat], on='comuna', how='left')

MESES_NOMBRES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}
df_recoleccion['mes_nombre'] = df_recoleccion['mes'].map(MESES_NOMBRES)

# Colores distintivos por año
COLOR_AÑOS = {
    2022: '#2ca02c',  # Verde esmeralda
    2023: '#ff7f0e',  # Naranja vibrante
    2024: '#1f77b4'   # Azul corporativo
}

# ----------------------------------------------------------------------------------
# ENCABEZADO
# ----------------------------------------------------------------------------------
st.title("📈 Performance y Tendencias de Recolección Comunal")
st.markdown("""
Analiza la evolución temporal de la recolección de residuos, compara el volumen entre comunas 
y evalúa el desempeño operativo a lo largo de los meses y años calendarios.
""")

# ----------------------------------------------------------------------------------
# SIDEBAR DE FILTROS
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Filtros de Análisis")
    
    # 1. Filtro de Año
    anios_disponibles = sorted(df_recoleccion['año'].unique().tolist()) if 'año' in df_recoleccion.columns else [2024]
    opciones_anio = ["Todos los Años (Serie 2022-2024)"] + [str(a) for a in anios_disponibles]
    anio_sel_str = st.selectbox("Año Calendario", opciones_anio, index=0, key="plots_anio")
    
    # 2. Filtro de Clúster
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento (Cluster)", clusters_opciones, index=0, key="plots_cluster")
    
    # 3. Filtro de Comuna
    if cluster_sel != "Todos los Clusters" and 'cluster' in df_recoleccion.columns:
        cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        comunas_disponibles = sorted(df_recoleccion[df_recoleccion['cluster'] == cluster_id]['comuna'].unique().tolist())
    else:
        comunas_disponibles = sorted(df_recoleccion['comuna'].unique().tolist())
        
    comunas_opciones = ["Todas las Comunas"] + comunas_disponibles
    comuna_sel = st.selectbox("Comuna Específica", comunas_opciones, index=0, key="plots_comuna")
    
    # 4. Filtro de Mes
    mes_sel = st.selectbox("Mes para Comparativa de Barras", options=list(MESES_NOMBRES.keys()), format_func=lambda x: MESES_NOMBRES[x], index=11, key="plots_mes")

# Filtrado del dataset
df_filtered = df_recoleccion.copy()

if anio_sel_str != "Todos los Años (Serie 2022-2024)" and 'año' in df_filtered.columns:
    df_filtered = df_filtered[df_filtered['año'] == int(anio_sel_str)]

if cluster_sel != "Todos los Clusters" and 'cluster' in df_filtered.columns:
    cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
    df_filtered = df_filtered[df_filtered['cluster'] == cluster_id]

if comuna_sel != "Todas las Comunas":
    df_filtered = df_filtered[df_filtered['comuna'] == comuna_sel]

# ----------------------------------------------------------------------------------
# LAYOUT PRINCIPAL: GRÁFICOS Y MÉTRICAS
# ----------------------------------------------------------------------------------
maincol1, maincol2 = st.columns([3.2, 1.0])

with maincol1:
    # A. Serie de Tiempo
    st.subheader("📅 Evolución Temporal de Recolección")
    
    es_multianio = (anio_sel_str == "Todos los Años (Serie 2022-2024)" and 'año' in df_filtered.columns and df_filtered['año'].nunique() > 1)
    
    if es_multianio:
        modo_vista = st.radio(
            "Modo de Visualización Temporal:",
            ["↔️ Línea Continua Multianual (36 Meses)", "📊 Comparativa Interanual (Superpuesta por Mes)"],
            horizontal=True,
            key="plots_modo_vista"
        )
        
        if modo_vista == "↔️ Línea Continua Multianual (36 Meses)":
            df_ts_multi = df_filtered.groupby(['año', 'mes'], as_index=False)['toneladas recolectadas'].sum()
            df_ts_multi = df_ts_multi.sort_values(['año', 'mes']).reset_index(drop=True)
            df_ts_multi['Periodo'] = df_ts_multi['año'].astype(str) + '-' + df_ts_multi['mes'].astype(str).str.zfill(2)
            
            fig_ts = go.Figure()
            # Trazar línea continua tenue
            fig_ts.add_trace(go.Scatter(
                x=df_ts_multi['Periodo'],
                y=df_ts_multi['toneladas recolectadas'],
                mode='lines',
                line=dict(color='rgba(150, 150, 150, 0.4)', width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
            # Trazar cada año con su color distintivo
            for anio in sorted(df_ts_multi['año'].unique()):
                sub_y = df_ts_multi[df_ts_multi['año'] == anio]
                fig_ts.add_trace(go.Scatter(
                    x=sub_y['Periodo'],
                    y=sub_y['toneladas recolectadas'],
                    mode='lines+markers',
                    name=f"Año {anio}",
                    line=dict(color=COLOR_AÑOS.get(anio, '#1f77b4'), width=3),
                    marker=dict(size=7)
                ))
            fig_ts.update_layout(
                title=f"Tendencia Continua 2022–2024 — {comuna_sel} ({cluster_sel})",
                xaxis_title="Período (Año-Mes)",
                yaxis_title="Toneladas Recolectadas (ton)",
                hovermode="x unified",
                template="plotly_white",
                height=350,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_ts, use_container_width=True)
        else:
            # Comparativa Interanual superpuesta Enero a Diciembre
            df_ts_comp = df_filtered.groupby(['año', 'mes', 'mes_nombre'], as_index=False)['toneladas recolectadas'].sum()
            df_ts_comp = df_ts_comp.sort_values(['año', 'mes'])
            
            fig_ts = go.Figure()
            for anio in sorted(df_ts_comp['año'].unique()):
                sub_y = df_ts_comp[df_ts_comp['año'] == anio]
                fig_ts.add_trace(go.Scatter(
                    x=sub_y['mes_nombre'],
                    y=sub_y['toneladas recolectadas'],
                    mode='lines+markers',
                    name=f"Año {anio}",
                    line=dict(color=COLOR_AÑOS.get(anio, '#1f77b4'), width=3),
                    marker=dict(size=8)
                ))
            fig_ts.update_layout(
                title=f"Comparativa Interanual Mes a Mes — {comuna_sel} ({cluster_sel})",
                xaxis_title="Mes",
                yaxis_title="Toneladas Recolectadas (ton)",
                hovermode="x unified",
                template="plotly_white",
                height=350,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_ts, use_container_width=True)
    else:
        # Año individual
        df_ts = df_filtered.groupby(['mes', 'mes_nombre'], as_index=False)['toneladas recolectadas'].sum()
        df_ts = df_ts.sort_values('mes')
        
        anio_int = int(anio_sel_str) if anio_sel_str != "Todos los Años (Serie 2022-2024)" else 2024
        color_linea = COLOR_AÑOS.get(anio_int, '#1f77b4')
        
        fig_ts = px.line(
            df_ts,
            x='mes_nombre',
            y='toneladas recolectadas',
            markers=True,
            labels={'mes_nombre': 'Mes', 'toneladas recolectadas': 'Toneladas Recolectadas'},
            title=f"Tendencia de Captura {anio_sel_str} — {comuna_sel} ({cluster_sel})"
        )
        fig_ts.update_traces(line_color=color_linea, line_width=3, marker_size=8)
        fig_ts.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20), template="plotly_white")
        st.plotly_chart(fig_ts, use_container_width=True)
    
    # B. Gráfico Comparativo de Barras por Comuna para el Mes Seleccionado
    st.subheader(f"📊 Comparativa de Volumen por Comuna ({MESES_NOMBRES[mes_sel]})")
    
    df_bar_month = df_filtered[df_filtered['mes'] == mes_sel].groupby('comuna', as_index=False)['toneladas recolectadas'].sum()
    df_bar_month = df_bar_month.sort_values('toneladas recolectadas', ascending=False)
    
    fig_bar = px.bar(
        df_bar_month.head(15),
        x='comuna',
        y='toneladas recolectadas',
        color='toneladas recolectadas',
        color_continuous_scale='Viridis',
        labels={'comuna': 'Comuna', 'toneladas recolectadas': 'Toneladas (ton)'},
        title=f"Top Comunas en Captura de Residuos — {MESES_NOMBRES[mes_sel]}"
    )
    fig_bar.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20), coloraxis_showscale=False, template="plotly_white")
    st.plotly_chart(fig_bar, use_container_width=True)

with maincol2:
    st.subheader("📌 Métricas Operacionales")
    
    tot_cap = df_filtered['toneladas recolectadas'].sum()
    n_meses = df_filtered['mes'].nunique() if len(df_filtered) > 0 else 1
    avg_mensual = tot_cap / n_meses if n_meses > 0 else 0
    
    top_comm_row = df_filtered.groupby('comuna')['toneladas recolectadas'].sum().reset_index().sort_values('toneladas recolectadas', ascending=False)
    top_comm_name = top_comm_row.iloc[0]['comuna'] if len(top_comm_row) > 0 else "N/A"
    top_comm_val = top_comm_row.iloc[0]['toneladas recolectadas'] if len(top_comm_row) > 0 else 0
    
    avg_cob = df_filtered['Cobertura de recolección'].mean() if len(df_filtered) > 0 else 0
    
    st.metric(label="Captura Total Filtrada", value=f"{tot_cap:,.0f} Ton", delta=f"{anio_sel_str}", border=True)
    st.metric(label="Promedio Mensual", value=f"{avg_mensual:,.1f} Ton/mes", border=True)
    st.metric(label="Comuna Líder", value=top_comm_name, delta=f"{top_comm_val:,.0f} Ton", border=True)
    st.metric(label="Cobertura Promedio", value=f"{avg_cob:.1f}%", delta="Meta REP 100%", border=True)

# ----------------------------------------------------------------------------------
# TABLA DETALLADA SEGÚN LOS 4 FILTROS ELEGIDOS (EXPORTABLE A CSV)
# ----------------------------------------------------------------------------------
st.markdown("---")
st.subheader("📋 Información Comunal Detallada y Exportable")
st.markdown("Tabla dinámica que reacciona a los **4 filtros seleccionados** (Año, Clúster, Comuna y Mes):")

alcance_mes = st.radio(
    "Alcance de la Tabla:",
    [f"Solo Mes Seleccionado ({MESES_NOMBRES[mes_sel]})", "Todos los Meses del Período"],
    horizontal=True,
    key="plots_alcance_tabla"
)

df_tabla = df_filtered.copy()
if alcance_mes.startswith("Solo Mes Seleccionado"):
    df_tabla = df_tabla[df_tabla['mes'] == mes_sel]

# Preparar columnas
cols_mostrar = ['comuna']
if 'cluster_nombre' in df_tabla.columns:
    cols_mostrar.append('cluster_nombre')
if 'año' in df_tabla.columns:
    cols_mostrar.append('año')
if 'mes_nombre' in df_tabla.columns:
    cols_mostrar.append('mes_nombre')
cols_mostrar += ['toneladas recolectadas', 'Cobertura de recolección', 'puntos limpios', 'centros de valorización']
if 'poblacion' in df_tabla.columns:
    cols_mostrar.append('poblacion')

df_tabla_view = df_tabla[cols_mostrar].copy()
renombres = {
    'comuna': 'Comuna',
    'cluster_nombre': 'Segmento (Cluster)',
    'año': 'Año',
    'mes_nombre': 'Mes',
    'toneladas recolectadas': 'Toneladas (ton)',
    'Cobertura de recolección': 'Cobertura (%)',
    'puntos limpios': 'Puntos Limpios',
    'centros de valorización': 'Centros Valoriz.',
    'poblacion': 'Población'
}
df_tabla_view.rename(columns=renombres, inplace=True)
df_tabla_view = df_tabla_view.sort_values('Toneladas (ton)', ascending=False).reset_index(drop=True)

st.dataframe(
    df_tabla_view.style.format({
        'Toneladas (ton)': '{:,.1f}',
        'Cobertura (%)': '{:.1f}%',
        'Puntos Limpios': '{:.0f}',
        'Centros Valoriz.': '{:.0f}',
        'Población': '{:,.0f}'
    }, na_rep='-'),
    use_container_width=True,
    height=400
)

csv_plots = df_tabla_view.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Exportar Datos Filtrados a CSV",
    data=csv_plots,
    file_name=f"reporte_performance_{comuna_sel.replace(' ', '_')}_{mes_sel}.csv",
    mime="text/csv"
)
