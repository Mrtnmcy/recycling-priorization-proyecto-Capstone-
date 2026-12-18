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
    page_title="Mapa de Priorización Territorial (KPI's 2024) - ReSimple",
    page_icon="🎯",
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
def cargar_datos_kpis_2024():
    p_rank = resolver_ruta_dataset('ranking_proyectado_kpis_2025.csv')
    p_rec = resolver_ruta_dataset('recoleccion_santiago_2024.csv')
    
    df_rank = pd.read_csv(p_rank) if os.path.exists(p_rank) else pd.DataFrame()
    df_rec = pd.read_csv(p_rec) if os.path.exists(p_rec) else pd.DataFrame()
    
    if not df_rec.empty:
        rec_2024 = df_rec.groupby('comuna', as_index=False).agg({
            'toneladas recolectadas': 'sum',
            'latitud': 'first',
            'longitud': 'first'
        })
    else:
        rec_2024 = pd.DataFrame([{'comuna': k, 'latitud': v[0], 'longitud': v[1], 'toneladas recolectadas': 10000} for k, v in COMUNA_COORDS.items()])
        
    df_k24 = pd.merge(df_rank, rec_2024, on='comuna', how='left')
    df_k24['latitud'] = df_k24['latitud'].fillna(df_k24['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.65))[0]))
    df_k24['longitud'] = df_k24['longitud'].fillna(df_k24['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.65))[1]))
    df_k24['toneladas recolectadas'] = df_k24['toneladas recolectadas'].fillna(10000)
    
    # Meta legal 2024: 15.5% (D.S. N° 12/2020)
    df_k24['kpi4_cumpl_2024'] = ((df_k24['kpi2_tasa_captura_pct'] / 15.5) * 100.0).clip(25.0, 100.0).round(1)
    
    # Brechas 2024
    b_rep = min_max(100.0 - df_k24['kpi4_cumpl_2024'])
    b_part = min_max(100.0 - df_k24['kpi1_participacion_pct'])
    e_ton = min_max(df_k24['toneladas recolectadas'])
    b_capt = min_max(100.0 - df_k24['kpi2_tasa_captura_pct'])
    
    df_k24['Score_KPIs_2024'] = (0.35 * b_rep + 0.25 * b_part + 0.25 * e_ton + 0.15 * b_capt).round(2)
    df_k24 = df_k24.sort_values('Score_KPIs_2024', ascending=False).reset_index(drop=True)
    df_k24['Rank_KPIs_2024'] = range(1, len(df_k24) + 1)
    
    return df_k24

df_kpis_2024 = cargar_datos_kpis_2024()

# ----------------------------------------------------------------------------------
# ENCABEZADO
# ----------------------------------------------------------------------------------
st.title("🎯 Mapa de Priorización Territorial (KPI's 2024 - Línea Base)")
st.markdown("""
Esta plataforma implementa la **Metodología de Priorización Operacional Basada en Brechas de KPI's** para el año **2024**.
Evalúa el desempeño real de la línea base contrastando la tasa de valorización lograda frente a la **meta legal vigente de 2024 (15,5% según D.S. N° 12/2020)**, 
la participación ciudadana y el volumen bruto recolectado.
""")

# ----------------------------------------------------------------------------------
# SIDEBAR DE FILTROS
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("🔍 Filtros de Operación KPI's 2024")
    comunas_lista = ["Todas las Comunas (Región Metropolitana)"] + sorted(df_kpis_2024['comuna'].unique().tolist())
    comuna_sel = st.selectbox("Comuna de Consulta", comunas_lista, index=0)
    
    clusters_lista = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento Territorial (Cluster)", clusters_lista, index=0)
    
    modo_mapa = st.radio("Capa de Visualización Cartográfica", ["Superficie Comunal (Polígonos GeoJSON)", "Puntos Centroides (Burbujas PyDeck)"], index=0)
    st.markdown("---")
    st.caption("ℹ️ **Línea Base Operativa:** Año 2024 | Meta Legal D.S. 12/2020: 15,5% | Total: 52 comunas RM.")

df_filt = df_kpis_2024.copy()
if comuna_sel != "Todas las Comunas (Región Metropolitana)":
    df_filt = df_filt[df_filt['comuna'] == comuna_sel]
if cluster_sel != "Todos los Clusters":
    c_ids = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel]
    if c_ids:
        df_filt = df_filt[df_filt['cluster_nombre'] == CLUSTER_LABELS[c_ids[0]]]

df_filt['fill_color'] = df_filt['Score_KPIs_2024'].apply(calcular_color_degrade)
max_t = df_filt['toneladas recolectadas'].max() if len(df_filt) > 0 and df_filt['toneladas recolectadas'].max() > 0 else 1
df_filt['radius'] = (df_filt['toneladas recolectadas'] / max_t) * 1500 + 400

df_filt['ranking_display'] = df_filt['Rank_KPIs_2024'].astype(str) + "° de 52"
df_filt['score_display'] = df_filt['Score_KPIs_2024'].apply(lambda x: f"{x:.1f} pts")
df_filt['ton_display'] = df_filt['toneladas recolectadas'].apply(lambda x: f"{x:,.0f} ton")
df_filt['cob_display'] = df_filt['Cobertura de recolección'].apply(lambda x: f"{x:.1f}%")
df_filt['pl_display'] = df_filt['puntos limpios'].astype(str)
df_filt['part_display'] = df_filt['kpi1_participacion_pct'].apply(lambda x: f"{x:.1f}%")
df_filt['capt_display'] = df_filt['kpi2_tasa_captura_pct'].apply(lambda x: f"{x:.1f}%")
df_filt['cumpl_display'] = df_filt['kpi4_cumpl_2024'].apply(lambda x: f"{x:.1f}%")
df_filt['cluster_display'] = df_filt['cluster_nombre']

# ----------------------------------------------------------------------------------
# MAPA PYDECK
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

tooltip_kpis_2024 = {
    "html": "<b>Comuna:</b> {comuna_nombre}<br/>"
            "<b>Ranking KPI's 2024:</b> {ranking_display}<br/>"
            "<b>Score Brechas 2024:</b> {score_display}<br/>"
            "<b>Total Toneladas 2024:</b> {ton_display}<br/>"
            "<b>Puntos Limpios:</b> {pl_display}<br/>"
            "<b>Participación Hogares:</b> {part_display}<br/>"
            "<b>Tasa de Valorización:</b> {capt_display}<br/>"
            "<b>Cumplimiento REP (Meta 15,5%):</b> {cumpl_display}<br/>"
            "<b>Segmento:</b> {cluster_display}",
    "style": {"backgroundColor": "#1E1E1E", "color": "white", "fontSize": "13px", "padding": "8px", "borderRadius": "4px"}
}

deck_map_kpis_2024 = pdk.Deck(
    layers=layers_list,
    initial_view_state=view_state,
    tooltip=tooltip_kpis_2024,
    map_provider="carto",
    map_style=pdk.map_styles.CARTO_LIGHT
)

st.pydeck_chart(deck_map_kpis_2024, use_container_width=True)

# ----------------------------------------------------------------------------------
# TARJETAS DE MÉTRICAS KPI'S 2024
# ----------------------------------------------------------------------------------
tot_ton_2024 = df_filt['toneladas recolectadas'].sum() if len(df_filt) > 0 else 0
avg_ton_comuna_2024 = df_filt['toneladas recolectadas'].mean() if len(df_filt) > 0 else 0
avg_pl = df_filt['puntos limpios'].mean() if len(df_filt) > 0 else 0

avg_part_2024 = df_filt['kpi1_participacion_pct'].mean() if len(df_filt) > 0 else 0
avg_capt_2024 = df_filt['kpi2_tasa_captura_pct'].mean() if len(df_filt) > 0 else 0
avg_cumpl_2024 = df_filt['kpi4_cumpl_2024'].mean() if len(df_filt) > 0 else 0
avg_score_kpi_2024 = df_filt['Score_KPIs_2024'].mean() if len(df_filt) > 0 else 0

st.markdown("### 📊 Indicadores Estratégicos de Desempeño (Línea Base 2024)")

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
        value=f"{avg_ton_comuna_2024:,.0f} t/comuna",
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
        label="Comunas Evaluadas",
        value=f"{len(df_filt)}",
        delta="· Universo territorial analizado",
        delta_color="off",
        delta_arrow="off",
        border=True
    )

r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
with r2_c1:
    st.metric(
        label="Participación de hogares Promedio",
        value=f"{avg_part_2024:.1f}%",
        delta="· Separación en origen año 2024",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r2_c2:
    st.metric(
        label="Tasa de Valorización Promedio",
        value=f"{avg_capt_2024:.1f}%",
        delta="· Residuos rescatados ReSimple",
        delta_color="off",
        delta_arrow="off",
        help="ReSimple define 'valorización' para referir a los residuos que logra rescatar y 'recolección' a los residuos que han ingresado a su sistema tras recolectarlo de las casas o puntos limpios.",
        border=True
    )
with r2_c3:
    st.metric(
        label="Cumplimiento Ley REP Promedio",
        value=f"{avg_cumpl_2024:.1f}%",
        delta="· Meta D.S. 12/2020: 15,5%",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with r2_c4:
    st.metric(
        label="Score KPI Promedio (2024)",
        value=f"{avg_score_kpi_2024:.1f} pts",
        delta="· Urgencia basada en brechas",
        delta_color="off",
        delta_arrow="off",
        border=True
    )

st.markdown("---")

# ----------------------------------------------------------------------------------
# SEMÁFORO E INTERPRETACIÓN
# ----------------------------------------------------------------------------------
st.subheader("🚦 Semáforo de Priorización por Brechas de KPI's 2024")

st.info("""
💡 **GUÍA CLAVE DE INTERPRETACIÓN: ¿CÓMO ENTENDER EL SCORE DE PRIORIZACIÓN BASADO EN KPIS?**
* **El Score mide urgencia operacional y riesgo legal:** Identifica en qué comunas la brecha entre la generación potencial y la valorización real expone a ReSimple a multas de la SMA.
* **🔴 Score Alto (Muy Alta Prioridad / Puesto #1 - ej. Puente Alto, Maipú):** Comunas con gran masa demográfica que no alcanzaron el 15,5% de la Ley REP en 2024 o presentan participación desvinculada. Exigen asignación urgente de camiones y sacos.
* **🟢 Score Bajo (Baja Prioridad / Últimos puestos - ej. Vitacura, Lo Barnechea):** Comunas con alta tasa de valorización (>25%), participación vecinal consolidada (>75%) y cumplimiento saturado en 100%. Requieren menor apoyo directo.
""")

col_s1, col_s2, col_s3, col_s4 = st.columns(4)

with col_s1:
    st.markdown("""
    <div style="background-color: rgba(214, 39, 40, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #d62728; min-height: 200px;">
        <span style="color:#d62728; font-weight:bold; font-size:16px;">🔴 Muy Alta Prioridad 2024</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score ≥ 60 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Brecha crítica respecto a la cuota 15,5% y masa de residuos masiva.<br/>
        <b>Acción ReSimple:</b> Focalización de rutas selectivas, entrega masiva de sacos y cuadrillas cívicas.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s2:
    st.markdown("""
    <div style="background-color: rgba(255, 127, 14, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #ff7f0e; min-height: 200px;">
        <span style="color:#ff7f0e; font-weight:bold; font-size:16px;">🟠 Alta Prioridad 2024</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 45 – 59 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Desempeño medio con oportunidad de captura rápida reforzando tolvas comunitarias.<br/>
        <b>Acción ReSimple:</b> Instalación de puntos limpios e intensificación de campañas en colegios y juntas de vecinos.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s3:
    st.markdown("""
    <div style="background-color: rgba(31, 119, 180, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #1f77b4; min-height: 200px;">
        <span style="color:#1f77b4; font-weight:bold; font-size:16px;">🔵 Media Prioridad 2024</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 35 – 44 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Cumplimiento regular en etapa de consolidación logística.<br/>
        <b>Acción ReSimple:</b> Monitoreo de trazabilidad en plantas de clasificación y mantención periódica de contenedores.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s4:
    st.markdown("""
    <div style="background-color: rgba(44, 160, 44, 0.12); padding: 14px; border-radius: 8px; border-left: 6px solid #2ca02c; min-height: 200px;">
        <span style="color:#2ca02c; font-weight:bold; font-size:16px;">🟢 Baja Prioridad 2024</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score < 35 pts</b><br/>
        <p style="font-size:12px; color:#ffffff; margin-top:6px; line-height:1.4;">
        <b>Diagnóstico:</b> Cumplimiento saturado en 100% de la meta o baja escala donde la intervención no altera el balance.<br/>
        <b>Acción ReSimple:</b> Mantener frecuencia estándar y destinar esfuerzos a comunas rezagadas.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ----------------------------------------------------------------------------------
# TABLA KPIS 2024
# ----------------------------------------------------------------------------------
st.subheader("📋 Matriz Territorial de Desempeño y KPI's 2024")

df_tabla_k24 = df_filt[['Rank_KPIs_2024', 'comuna', 'cluster_nombre', 'Score_KPIs_2024', 'toneladas recolectadas', 'puntos limpios', 'kpi1_participacion_pct', 'kpi2_tasa_captura_pct', 'kpi4_cumpl_2024']].copy()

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
    df_tabla_k24.style.map(color_ranking, subset=['Score_KPIs_2024']),
    use_container_width=True,
    hide_index=True,
    column_config={
        "Rank_KPIs_2024": st.column_config.NumberColumn("Rank", format="%d°"),
        "comuna": st.column_config.TextColumn("Comuna"),
        "cluster_nombre": st.column_config.TextColumn("Segmento Cluster"),
        "Score_KPIs_2024": st.column_config.NumberColumn("Score Brechas 2024", format="%.1f pts"),
        "toneladas recolectadas": st.column_config.NumberColumn("Ton 2024", format="%.0f t"),
        "puntos limpios": st.column_config.NumberColumn("Puntos Limpios", format="%d"),
        "kpi1_participacion_pct": st.column_config.NumberColumn("Participación de Hogares", format="%.1f%%"),
        "kpi2_tasa_captura_pct": st.column_config.NumberColumn("Tasa de Valorización", format="%.1f%%"),
        "kpi4_cumpl_2024": st.column_config.NumberColumn("Cumplimiento REP 2024 (15,5%)", format="%.1f%%")
    }
)
