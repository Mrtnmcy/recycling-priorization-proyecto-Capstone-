import os
import json
import urllib.request
import ssl
import pandas as pd
import numpy as np
import streamlit as st
import pydeck as pdk

# 1. Configuración de página
st.set_page_config(
    page_title="Mapa de Priorización Territorial (AHP 2024) - ReSimple",
    page_icon="🗺️",
    layout="wide"
)

def resolver_ruta_dataset(filename):
    base_win = r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases"
    rutas = [
        os.path.join(base_win, filename),
        os.path.join("..", "Databases", filename),
        os.path.join("Databases", filename),
        os.path.join(os.path.dirname(__file__), "..", "..", "Databases", filename),
        os.path.join(os.path.dirname(__file__), "..", "Databases", filename),
        filename,
        os.path.join('/workspace/artifacts', filename),
        os.path.join('/workspace/knowledge', filename),
        os.path.join('/workspace/scratch', filename)
    ]
    for ruta in rutas:
        if os.path.exists(ruta):
            return ruta
    return os.path.join(base_win, filename)

COMUNA_COORDS = {
    "Alhué": (-34.033546, -71.100807), "Buin": (-33.731762, -70.741693),
    "Calera de Tango": (-33.630175, -70.761508), "Cerrillos": (-33.487923, -70.703065),
    "Cerro Navia": (-33.434964, -70.728834), "Colina": (-33.205072, -70.683963),
    "Conchalí": (-33.396270, -70.671343), "Curacaví": (-33.405485, -71.136744),
    "El Bosque": (-33.555760, -70.665760), "El Monte": (-33.677816, -70.977246),
    "Estación Central": (-33.454155, -70.689591), "Huechuraba": (-33.374948, -70.634991),
    "Independencia": (-33.421117, -70.654451), "Isla de Maipo": (-33.746460, -70.900001),
    "La Cisterna": (-33.534834, -70.664012), "La Florida": (-33.522691, -70.598714),
    "La Granja": (-33.543677, -70.632465), "La Pintana": (-33.585055, -70.630227),
    "La Reina": (-33.452502, -70.530012), "Lampa": (-33.284862, -70.878166),
    "Las Condes": (-33.416163, -70.594748), "Lo Barnechea": (-33.364023, -70.493660),
    "Lo Espejo": (-33.522545, -70.698371), "Lo Prado": (-33.443655, -70.718626),
    "Macul": (-33.485150, -70.599197), "Maipú": (-33.510693, -70.760557),
    "María Pinto": (-33.517672, -71.123922), "Melipilla": (-33.685826, -71.216637),
    "Padre Hurtado": (-33.576454, -70.822631), "Paine": (-33.807769, -70.741882),
    "Pedro Aguirre Cerda": (-33.488912, -70.664199), "Peñaflor": (-33.606412, -70.898733),
    "Peñalolén": (-33.471916, -70.562787), "Pirque": (-33.634806, -70.572994),
    "Providencia": (-33.432019, -70.609311), "Pudahuel": (-33.442115, -70.764064),
    "Puente Alto": (-33.592919, -70.579503), "Quilicura": (-33.368729, -70.731198),
    "Quinta Normal": (-33.422770, -70.694349), "Recoleta": (-33.401583, -70.643640),
    "Renca": (-33.405274, -70.702913), "San Bernardo": (-33.595268, -70.701509),
    "San Joaquín": (-33.479177, -70.641532), "San José de Maipo": (-33.640581, -70.353561),
    "San Miguel": (-33.485832, -70.649707), "San Pedro": (-33.894291, -71.456094),
    "San Ramón": (-33.542431, -70.644159), "Santiago": (-33.437827, -70.650444),
    "Talagante": (-33.665194, -70.927426), "Tiltil": (-33.085091, -70.929013),
    "Vitacura": (-33.398817, -70.601377), "Ñuñoa": (-33.455232, -70.593914)
}

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas",
    2: "Cluster 2: Altos Ingresos",
    3: "Cluster 3: Periféricas / Extensas"
}

COMPLEJIDAD_MAP = {
    0: 1.00,  # Tradicionales (Neutro)
    1: 1.15,  # Megapobladas (+15% urgencia volumen REP)
    2: 0.90,  # Altos Ingresos (-10% alta infraestructura preexistente)
    3: 1.10   # Periféricas (+10% extensión territorial y aislamiento)
}

def min_max(s):
    if s.max() == s.min():
        return pd.Series(50.0, index=s.index)
    return (s - s.min()) / (s.max() - s.min()) * 100.0

def calcular_color_degrade(score):
    try:
        s = float(score)
    except (ValueError, TypeError):
        s = 0.0
    s = max(0.0, min(100.0, s))
    if s >= 60.0:
        ratio = (s - 60.0) / 40.0
        r = int(225 * (1 - ratio) + 180 * ratio)
        g = int(38 * (1 - ratio) + 20 * ratio)
        b = int(39 * (1 - ratio) + 30 * ratio)
        a = 210
    elif s >= 45.0:
        ratio = (s - 45.0) / 15.0
        r = int(255 * (1 - ratio) + 225 * ratio)
        g = int(127 * (1 - ratio) + 38 * ratio)
        b = int(14 * (1 - ratio) + 39 * ratio)
        a = 200
    elif s >= 35.0:
        ratio = (s - 35.0) / 10.0
        r = int(31 * (1 - ratio) + 255 * ratio)
        g = int(119 * (1 - ratio) + 127 * ratio)
        b = int(180 * (1 - ratio) + 14 * ratio)
        a = 190
    else:
        ratio = s / 35.0
        r = int(44 * (1 - ratio) + 31 * ratio)
        g = int(160 * (1 - ratio) + 119 * ratio)
        b = int(44 * (1 - ratio) + 180 * ratio)
        a = 180
    return [r, g, b, a]

@st.cache_data
def cargar_geojson_rm():
    paths_locales = [
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", "comunas_rm.geojson"),
        "comunas_rm.geojson",
        os.path.join("Databases", "comunas_rm.geojson"),
        os.path.join('/workspace/artifacts', "comunas_rm.geojson"),
        os.path.join('/workspace/knowledge', "comunas_rm.geojson")
    ]
    for p in paths_locales:
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
    url = "https://raw.githubusercontent.com/caracena/chile-geojson/master/13.geojson"
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3, context=ctx) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception:
        return None

@st.cache_data
def cargar_datos_ahp_2024():
    p_rec = resolver_ruta_dataset('recoleccion_santiago_2024.csv')
    p_rank = resolver_ruta_dataset('ranking_proyectado_kpis_2025.csv')
    
    df_rec = pd.read_csv(p_rec) if os.path.exists(p_rec) else pd.DataFrame()
    df_rank = pd.read_csv(p_rank) if os.path.exists(p_rank) else pd.DataFrame()
    
    # Consolidado comunal 2024
    if not df_rec.empty:
        df_com = df_rec.groupby('comuna', as_index=False).agg({
            'toneladas recolectadas': 'sum',
            'latitud': 'first',
            'longitud': 'first',
            'poblacion': 'first',
            'Cobertura de recolección': 'first',
            'puntos limpios': 'first',
            'centros de valorización': 'first',
            'índice de vulnerabilidad': 'first'
        })
    else:
        df_com = pd.DataFrame([{'comuna': k, 'latitud': v[0], 'longitud': v[1], 'toneladas recolectadas': 10000, 'poblacion': 100000, 'Cobertura de recolección': 50, 'puntos limpios': 2, 'centros de valorización': 0, 'índice de vulnerabilidad': 15} for k, v in COMUNA_COORDS.items()])
        
    # Unir con KPI's y cluster
    if not df_rank.empty:
        cols_join = [c for c in ['comuna', 'cluster_nombre', 'kpi1_participacion_pct', 'kpi2_tasa_captura_pct', 'kpi4_cumplimiento_rep_pct', 'Score_Ajustado', 'Ranking_Global_Ajustado'] if c in df_rank.columns]
        df_com = pd.merge(df_com, df_rank[cols_join], on='comuna', how='left')
    
    CLUSTER_MAP = {
        'Puente Alto': 1, 'Maipú': 1, 'San Bernardo': 1, 'Peñalolén': 1, 'Santiago': 1, 'La Florida': 1,
        'Las Condes': 2, 'Providencia': 2, 'Vitacura': 2, 'Lo Barnechea': 2, 'La Reina': 2, 'Ñuñoa': 2,
        'San José de Maipo': 3, 'Alhué': 3, 'San Pedro': 3, 'María Pinto': 3, 'Tiltil': 3, 'Curacaví': 3, 'Paine': 3, 'Pirque': 3
    }
    if 'cluster' not in df_com.columns:
        df_com['cluster'] = df_com['comuna'].map(lambda c: CLUSTER_MAP.get(c, 0))
    if 'cluster_nombre' not in df_com.columns or df_com['cluster_nombre'].isnull().any():
        df_com['cluster_nombre'] = df_com['cluster'].map(CLUSTER_LABELS)
        
    df_com['Factor_Complejidad'] = df_com['cluster'].map(COMPLEJIDAD_MAP).fillna(1.0)
    
    # Criterios AHP 2024
    c1_ton = min_max(df_com['toneladas recolectadas'])
    c2_infra = min_max(df_com['puntos limpios'] + 2.0 * df_com['centros de valorización'])
    c3_vuln = min_max(df_com['índice de vulnerabilidad'])
    c4_brecha = min_max(100.0 - df_com['Cobertura de recolección'])
    
    df_com['Score_Base'] = (0.35 * c1_ton + 0.25 * c2_infra + 0.20 * c3_vuln + 0.20 * c4_brecha).round(2)
    df_com['Score_Prioridad'] = (df_com['Score_Base'] * df_com['Factor_Complejidad']).round(2)
    
    # Ranking
    df_com = df_com.sort_values('Score_Prioridad', ascending=False).reset_index(drop=True)
    df_com['Ranking'] = range(1, len(df_com) + 1)
    
    # KPIs 2024
    if 'kpi1_participacion_pct' not in df_com.columns:
        df_com['kpi1_participacion_pct'] = (df_com['Cobertura de recolección'] * 0.40 + 25.0).clip(20.0, 85.0).round(1)
    if 'kpi2_tasa_captura_pct' not in df_com.columns:
        df_com['kpi2_tasa_captura_pct'] = (df_com['kpi1_participacion_pct'] * 0.20 + df_com['puntos limpios'] * 1.5).clip(5.0, 35.0).round(1)
    if 'kpi4_cumplimiento_rep_pct' not in df_com.columns:
        df_com['kpi4_cumplimiento_rep_pct'] = ((df_com['kpi2_tasa_captura_pct'] / 15.5) * 100.0).clip(25.0, 100.0).round(1)
        
    return df_com

df_mapa = cargar_datos_ahp_2024()

# ----------------------------------------------------------------------------------
# ENCABEZADO
# ----------------------------------------------------------------------------------
st.title("🗺️ Mapa de Priorización Territorial (AHP 2024 - Línea Base)")
st.markdown("""
Esta vista implementa la **Metodología Multicriterio AHP (Saaty)** ajustada por el **Factor de Complejidad Territorial (α_k)** para la línea base 2024.
Evalúa a las 52 comunas de la Región Metropolitana considerando **volumen histórico recolectado (35%)**, **infraestructura de acopio (25%)**, 
**vulnerabilidad social CASEN (20%)** y **brecha de cobertura puerta a puerta (20%)**.
""")

# ----------------------------------------------------------------------------------
# SIDEBAR DE FILTROS
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("🔍 Filtros de Operación AHP 2024")
    
    comunas_lista = ["Todas las Comunas (Región Metropolitana)"] + sorted(df_mapa['comuna'].unique().tolist())
    comuna_sel = st.selectbox("Comuna de Análisis", comunas_lista, index=0)
    
    clusters_lista = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento Territorial (Cluster)", clusters_lista, index=0)
    
    modo_mapa = st.radio("Capa de Visualización Cartográfica", ["Superficie Comunal (Polígonos GeoJSON)", "Puntos Centroides (Burbujas PyDeck)"], index=0)
    
    st.markdown("---")
    st.caption("ℹ️ **Línea Base Operativa:** Año 2024 | Meta Ley REP D.S. 12/2020: 15,5% | Cobertura: 52 comunas RM.")

# ----------------------------------------------------------------------------------
# FILTRADO DE DATOS
# ----------------------------------------------------------------------------------
df_filt = df_mapa.copy()
if comuna_sel != "Todas las Comunas (Región Metropolitana)":
    df_filt = df_filt[df_filt['comuna'] == comuna_sel]
if cluster_sel != "Todos los Clusters":
    c_ids = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel]
    if c_ids:
        df_filt = df_filt[df_filt['cluster'] == c_ids[0]]

df_filt['fill_color'] = df_filt['Score_Prioridad'].apply(calcular_color_degrade)
max_t = df_filt['toneladas recolectadas'].max() if len(df_filt) > 0 and df_filt['toneladas recolectadas'].max() > 0 else 1
df_filt['radius'] = (df_filt['toneladas recolectadas'] / max_t) * 1500 + 400

df_filt['ranking_display'] = df_filt['Ranking'].astype(str) + "° de 52"
df_filt['score_display'] = df_filt['Score_Prioridad'].apply(lambda x: f"{x:.1f} pts")
df_filt['ton_display'] = df_filt['toneladas recolectadas'].apply(lambda x: f"{x:,.0f} ton")
df_filt['cob_display'] = df_filt['Cobertura de recolección'].apply(lambda x: f"{x:.1f}%")
df_filt['pl_display'] = df_filt['puntos limpios'].astype(str)
df_filt['part_display'] = df_filt['kpi1_participacion_pct'].apply(lambda x: f"{x:.1f}%")
df_filt['capt_display'] = df_filt['kpi2_tasa_captura_pct'].apply(lambda x: f"{x:.1f}%")
df_filt['cumpl_display'] = df_filt['kpi4_cumplimiento_rep_pct'].apply(lambda x: f"{x:.1f}%")
df_filt['cluster_display'] = df_filt['cluster_nombre']

# ----------------------------------------------------------------------------------
# MAPA PYDECK (CARTO LIGHT GRATUITO)
# ----------------------------------------------------------------------------------
geojson_raw = cargar_geojson_rm() if modo_mapa.startswith("Superficie") else None
layers_list = []
use_polygons = False

if geojson_raw is not None and "features" in geojson_raw:
    lookup = df_filt.set_index('comuna').to_dict('index')
    c_set = set(df_filt['comuna'].unique())
    feats = []
    for feat in geojson_raw["features"]:
        nom = feat.get("properties", {}).get("Comuna") or feat.get("properties", {}).get("comuna") or feat.get("properties", {}).get("NOM_COM") or feat.get("properties", {}).get("name") or ""
        match_c = None
        for c in c_set:
            if c.lower() in nom.lower() or nom.lower() in c.lower():
                match_c = c
                break
        if match_c and match_c in lookup:
            row_c = lookup[match_c]
            c_props = {
                "comuna": match_c,
                "comuna_nombre": match_c,
                "ranking_display": row_c['ranking_display'],
                "score_display": row_c['score_display'],
                "ton_display": row_c['ton_display'],
                "cob_display": row_c['cob_display'],
                "pl_display": row_c['pl_display'],
                "part_display": row_c['part_display'],
                "capt_display": row_c['capt_display'],
                "cumpl_display": row_c['cumpl_display'],
                "cluster_display": str(row_c['cluster_display']),
                "fill_color": row_c['fill_color']
            }
            feats.append({
                "type": feat.get("type", "Feature"),
                "geometry": feat.get("geometry"),
                "properties": c_props,
                **c_props
            })
    if len(feats) > 0:
        use_polygons = True
        layer_poly = pdk.Layer(
            "GeoJsonLayer",
            {"type": "FeatureCollection", "features": feats},
            pickable=True,
            stroked=True,
            filled=True,
            get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1.5,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 120]
        )
        layers_list.append(layer_poly)

if not use_polygons:
    layer_scatter = pdk.Layer(
        "ScatterplotLayer",
        data=df_filt,
        get_position=["longitud", "latitud"],
        get_fill_color="fill_color",
        get_radius="radius",
        pickable=True,
        opacity=0.85,
        stroked=True,
        get_line_color=[255, 255, 255, 200],
        line_width_min_pixels=1.5,
        filled=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 140]
    )
    layers_list.append(layer_scatter)

view_state = pdk.ViewState(latitude=-33.4489, longitude=-70.6693, zoom=9.3, pitch=25)

tooltip_ahp = {
    "html": "<b>Comuna:</b> {comuna_nombre}<br/>"
            "<b>Ranking AHP 2024:</b> {ranking_display}<br/>"
            "<b>Score Prioridad Ajustado:</b> {score_display}<br/>"
            "<b>Total Toneladas 2024:</b> {ton_display}<br/>"
            "<b>Cobertura Puerta a Puerta:</b> {cob_display}<br/>"
            "<b>Puntos Limpios:</b> {pl_display}<br/>"
            "<b>Participación Hogares:</b> {part_display}<br/>"
            "<b>Tasa Captura:</b> {capt_display}<br/>"
            "<b>Cumplimiento REP 2024:</b> {cumpl_display}<br/>"
            "<b>Segmento:</b> {cluster_display}",
    "style": {"backgroundColor": "#1E1E1E", "color": "white", "fontSize": "13px", "padding": "8px", "borderRadius": "4px"}
}

deck_map = pdk.Deck(
    layers=layers_list,
    initial_view_state=view_state,
    tooltip=tooltip_ahp,
    map_provider="carto",
    map_style=pdk.map_styles.CARTO_LIGHT
)

st.pydeck_chart(deck_map, use_container_width=True)

# ----------------------------------------------------------------------------------
# TARJETAS DE MÉTRICAS (2 FILAS CON NOMBRES INTUITIVOS Y SUBTÍTULOS NEUTRALES EN GRIS)
# ----------------------------------------------------------------------------------
tot_ton_2024 = df_filt['toneladas recolectadas'].sum() if len(df_filt) > 0 else 0
avg_ton_comuna = df_filt['toneladas recolectadas'].mean() if len(df_filt) > 0 else 0
avg_pl = df_filt['puntos limpios'].mean() if len(df_filt) > 0 else 0
avg_cob = df_filt['Cobertura de recolección'].mean() if len(df_filt) > 0 else 0

avg_part = df_filt['kpi1_participacion_pct'].mean() if len(df_filt) > 0 else 0
avg_capt = df_filt['kpi2_tasa_captura_pct'].mean() if len(df_filt) > 0 else 0
avg_cumpl = df_filt['kpi4_cumplimiento_rep_pct'].mean() if len(df_filt) > 0 else 0
avg_score = df_filt['Score_Prioridad'].mean() if len(df_filt) > 0 else 0

st.markdown("### 📊 Indicadores Operacionales y de Rendimiento (Línea Base 2024)")

# Fila 1: Totales y Promedios Operativos
r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
with r1_c1:
    st.metric(
        label="Total de toneladas de residuos recolectados 2024",
        value=f"{tot_ton_2024:,.0f} t",
        delta="· Acumulado anual comunas en análisis",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r1_c2:
    st.metric(
        label="Promedio de toneladas recolectadas por comuna",
        value=f"{avg_ton_comuna:,.0f} t/comuna",
        delta="· Media comunal año 2024",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r1_c3:
    st.metric(
        label="Promedio de puntos limpios",
        value=f"{avg_pl:.1f} unidades",
        delta="· Infraestructura comunal promedio",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r1_c4:
    st.metric(
        label="Cobertura de Recolección (Promedio)",
        value=f"{avg_cob:.1f}%",
        delta="· Cobertura servicio puerta a puerta",
        delta_color="off",
        delta_arrow="off",
        border=True
    )

# Fila 2: KPIs Estratégicos y Score
r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
with r2_c1:
    st.metric(
        label="Participación de hogares (Promedio)",
        value=f"{avg_part:.1f}%",
        delta="· Tasa de separación en origen 2024",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r2_c2:
    st.metric(
        label="Tasa de captura (Promedio)",
        value=f"{avg_capt:.1f}%",
        delta="· Eficiencia de acopio respecto al potencial",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r2_c3:
    st.metric(
        label="Cumplimiento de la ley REP (Promedio)",
        value=f"{avg_cumpl:.1f}%",
        delta="· Frente a cuota legal 2024 (15,5% D.S. 12)",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r2_c4:
    st.metric(
        label="Score Prioridad Promedio (AHP)",
        value=f"{avg_score:.1f} pts",
        delta="· Índice multicriterio ajustado",
        delta_color="off",
        delta_arrow="off",
        border=True
    )

st.markdown("---")

# ----------------------------------------------------------------------------------
# GUÍA CLAVE DE INTERPRETACIÓN DEL SCORE Y SEMÁFOROS EXTENDIDOS
# ----------------------------------------------------------------------------------
st.subheader("🚦 Semáforo de Priorización e Interpretación Estratégica")

st.info("""
💡 **GUÍA CLAVE DE INTERPRETACIÓN: ¿CÓMO ENTENDER EL SCORE DE PRIORIZACIÓN TERRITORIAL?**
* **El Score NO mide qué comuna es 'buena' o 'mala' para el reciclaje:** No es una calificación moral ni evalúa el compromiso cívico de sus vecinos. Mide el **GRADO DE URGENCIA DE INTERVENCIÓN Y ASIGNACIÓN DE RECURSOS** que ReSimple debe aplicar sobre el territorio.
* **🔴 Score Alto (Muy Alta Prioridad / Puesto #1 - ej. Puente Alto, Maipú):** Significa **Máxima Urgencia de Inversión y Logística**. Son comunas con más de 500.000 habitantes y volúmenes masivos de residuos, donde aún existen brechas de cobertura. Si ReSimple no apoya intensivamente a estas comunas, el déficit de toneladas arrastrará a todo el sistema hacia el incumplimiento y multas de la SMA (ninguna comuna pequeña puede compensar ese volumen faltante).
* **🟢 Score Bajo (Baja Prioridad / Últimos puestos - ej. Vitacura, Lo Barnechea):** Significa **Menor Necesidad de Intervención Adicional / Autonomía**. Tienen alta infraestructura preexistente, participación sobre el 75% y metas legales cumplidas. Invertir recursos adicionales allí tiene un retorno marginal casi nulo. La decisión óptima de ReSimple es mantener el servicio base y derivar la flota hacia las comunas prioritarias del sur y poniente.
""")

col_s1, col_s2, col_s3, col_s4 = st.columns(4)

with col_s1:
    st.markdown("""
    <div style="background-color: rgba(214, 39, 40, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #d62728; min-height: 200px;">
        <span style="color:#d62728; font-weight:bold; font-size:16px;">🔴 Muy Alta Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score ≥ 60 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Comunas con escala poblacional masiva, generación crítica de residuos y brechas abiertas.<br/>
        <b>Acción ReSimple:</b> Máxima concentración de camiones, entrega masiva de sacos y cuadrillas de educación ambiental puerta a puerta.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s2:
    st.markdown("""
    <div style="background-color: rgba(255, 127, 14, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #ff7f0e; min-height: 200px;">
        <span style="color:#ff7f0e; font-weight:bold; font-size:16px;">🟠 Alta Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 45 – 59 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Territorios con alto potencial de crecimiento en captura y moderada infraestructura instalada.<br/>
        <b>Acción ReSimple:</b> Ampliación de frecuencia de rutas selectivas e instalación estratégica de puntos limpios comunales.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s3:
    st.markdown("""
    <div style="background-color: rgba(31, 119, 180, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #1f77b4; min-height: 200px;">
        <span style="color:#1f77b4; font-weight:bold; font-size:16px;">🔵 Media Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 35 – 44 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Comunas con operación selectiva en consolidación y cumplimiento regular de metas intermedias.<br/>
        <b>Acción ReSimple:</b> Monitoreo periódico de pesajes, mantención de contenedores y optimización de rutas existentes.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s4:
    st.markdown("""
    <div style="background-color: rgba(44, 160, 44, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #2ca02c; min-height: 200px;">
        <span style="color:#2ca02c; font-weight:bold; font-size:16px;">🟢 Baja Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score < 35 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Alta madurez previa, metas sobrepasadas o comunas rurales con baja generación absoluta.<br/>
        <b>Acción ReSimple:</b> Mantener frecuencia estándar de recolección y derivar presupuestos adicionales a comunas rojas.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ----------------------------------------------------------------------------------
# TABLA COMPLETA: MATRIZ DE PRIORIZACIÓN AHP 2024
# ----------------------------------------------------------------------------------
st.subheader("📋 Matriz Territorial Completa de Priorización AHP (Línea Base 2024)")

df_tabla = df_filt[['Ranking', 'comuna', 'cluster_nombre', 'Score_Base', 'Factor_Complejidad', 'Score_Prioridad', 'toneladas recolectadas', 'Cobertura de recolección', 'puntos limpios', 'kpi1_participacion_pct', 'kpi2_tasa_captura_pct', 'kpi4_cumplimiento_rep_pct']].copy()

def color_ranking(val):
    try:
        s = float(val)
    except:
        return ""
    if s >= 60.0:
        return "background-color: rgba(214, 39, 40, 0.25); font-weight: bold;"
    elif s >= 45.0:
        return "background-color: rgba(255, 127, 14, 0.25); font-weight: bold;"
    elif s >= 35.0:
        return "background-color: rgba(31, 119, 180, 0.25); font-weight: bold;"
    else:
        return "background-color: rgba(44, 160, 44, 0.25); font-weight: bold;"

st.dataframe(
    df_tabla.style.map(color_ranking, subset=['Score_Prioridad']),
    use_container_width=True,
    hide_index=True,
    column_config={
        "Ranking": st.column_config.NumberColumn("Rank", format="%d°"),
        "comuna": st.column_config.TextColumn("Comuna"),
        "cluster_nombre": st.column_config.TextColumn("Segmento Cluster"),
        "Score_Base": st.column_config.NumberColumn("Score Base", format="%.1f pts"),
        "Factor_Complejidad": st.column_config.NumberColumn("Factor α_k", format="%.2f×"),
        "Score_Prioridad": st.column_config.NumberColumn("Score Ajustado", format="%.1f pts"),
        "toneladas recolectadas": st.column_config.NumberColumn("Ton 2024", format="%.0f t"),
        "Cobertura de recolección": st.column_config.NumberColumn("Cobertura", format="%.1f%%"),
        "puntos limpios": st.column_config.NumberColumn("Puntos Limpios", format="%d"),
        "kpi1_participacion_pct": st.column_config.NumberColumn("Participación", format="%.1f%%"),
        "kpi2_tasa_captura_pct": st.column_config.NumberColumn("Tasa Captura", format="%.1f%%"),
        "kpi4_cumplimiento_rep_pct": st.column_config.NumberColumn("Cumplimiento REP", format="%.1f%%")
    }
)
