import os
import json
import urllib.request
import ssl
import pandas as pd
import numpy as np
import streamlit as st
import pydeck as pdk

# ----------------------------------------------------------------------------------
# 1. CONFIGURACIÓN DE PÁGINA
# ----------------------------------------------------------------------------------
st.set_page_config(
    page_title="Mapa de Priorización (KPI's) - ReSimple",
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
        os.path.join('/workspace/scratch', filename)
    ]
    for ruta in rutas:
        if os.path.exists(ruta):
            return ruta
    return os.path.join(base_win, filename)

st.title("🗺️ Mapa de Priorización Territorial (KPI's Dinámicos 2025)")
st.markdown("""
Esta plataforma implementa el **Método Alternativo de Priorización Dinámica** para la Región Metropolitana, 
utilizando las **proyecciones de los 4 KPI's estratégicos de la Ley REP para el año 2025** (modelados con algoritmos econométricos S/ARIMAX y VAR). 
A diferencia del enfoque estático AHP, este método evalúa la trayectoria esperada para focalizar los recursos donde exista **mayor riesgo regulatorio de incumplimiento y mayor masa crítica recuperable**.
""")

# ----------------------------------------------------------------------------------
# 2. CARGA Y PROCESAMIENTO DE DATOS PROYECTADOS
# ----------------------------------------------------------------------------------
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

@st.cache_data
def cargar_datos_mapa_kpis():
    # 1. Ranking Dinámico Proyectado 2025
    p_rank = resolver_ruta_dataset('ranking_proyectado_kpis_2025.csv')
    df_rank = pd.read_csv(p_rank) if os.path.exists(p_rank) else pd.DataFrame()
    
    # 2. Serie Temporal 2022-2025 (mensual)
    p_ts = resolver_ruta_dataset('series_tiempo_kpis_2022_2025.csv')
    df_ts = pd.read_csv(p_ts) if os.path.exists(p_ts) else pd.DataFrame()
    
    # 3. Datos de coordenadas
    p_rec = resolver_ruta_dataset('recoleccion_santiago_2024.csv')
    if os.path.exists(p_rec):
        df_rec = pd.read_csv(p_rec)
        coords = df_rec.groupby('comuna', as_index=False)[['latitud', 'longitud']].first()
    else:
        coords = pd.DataFrame([{'comuna': k, 'latitud': v[0], 'longitud': v[1]} for k, v in COMUNA_COORDS.items()])
        
    if not df_rank.empty:
        df_rank = pd.merge(df_rank, coords, on='comuna', how='left')
        df_rank['latitud'] = df_rank['latitud'].fillna(df_rank['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.65))[0]))
        df_rank['longitud'] = df_rank['longitud'].fillna(df_rank['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.65))[1]))
        
    return df_rank, df_ts

df_rank, df_ts = cargar_datos_mapa_kpis()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas",
    2: "Cluster 2: Altos Ingresos",
    3: "Cluster 3: Periféricas / Extensas"
}

# ----------------------------------------------------------------------------------
# 3. RECORDATORIO METODOLÓGICO: RANKING DINÁMICO DE PRIORIZACIÓN BASADO EN KPIS 2025
# ----------------------------------------------------------------------------------
with st.expander("📐 Metodología y Recordatorio: Ranking Dinámico de Priorización Basado en Proyecciones de KPI's 2025", expanded=False):
    st.markdown("""
    ### 🎯 Fundamento Metodológico: Del Ranking Estático al Ranking Prospectivo
    Mientras que el **Mapa AHP Estático** evalúa los datos históricos consolidados a 2024, este **Mapa Alternativo Dinámico** 
    clasifica a las comunas evaluando su **desempeño proyectado para el año 2025** frente a las exigencias crecientes de la **Ley REP (Ley 20.920)**.
    """)
    
    st.markdown("#### 1. Formulación del Score Dinámico de Priorización 2025:")
    st.latex(r"\text{Score Dinámico}_{2025} = 0{,}35 \cdot \text{Brecha REP}_{2025} + 0{,}25 \cdot \text{Brecha Part.}_{2025} + 0{,}25 \cdot \text{Escala Ton}_{2025} + 0{,}15 \cdot \text{Brecha Captura}_{2025}")
    
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.markdown(r"""
        **Ponderaciones Estratégicas del Ranking:**
        * 🎯 **Brecha de Cumplimiento REP (35%):** $(100\% - \text{Cumplimiento Proyectado})$ frente a la nueva meta legal 2025 (18,0%). Máxima prioridad regulatoria para mitigar riesgos sancionatorios de la SMA.
        * 👥 **Brecha de Participación de Hogares (25%):** $(100\% - \text{Participación Proyectada})$ para focalizar rutas puerta a puerta, entrega de sacos y educación ambiental donde hay desvinculación vecinal.
        * 📦 **Escala Demográfica y Toneladas (25%):** Volumen neto proyectado mediante S/ARIMAX para asegurar la masa crítica indispensable que cumple las metas nacionales agregadas.
        * 🔍 **Brecha de Tasa de Captura (15%):** $(100\% - \text{Tasa de Captura Proyectada})$ para detectar ineficiencias de acopio e impulsar Puntos Limpios e IRAs.
        """)
    with col_exp2:
        st.markdown(r"""
        **Resumen del Cálculo de los 4 KPI's:**
        * **1. Participación de Hogares (%):** Proporción de familias activas en separación en origen:
        $$\\text{Part.} = \\frac{\\text{Hogares Activos Clasificadores}}{\\text{Total Hogares}} \\times 100$$
        * **2. Tasa de Captura EyE (%):** Eficiencia de recuperación respecto al potencial comunal:
        $$\\text{Captura} = \\frac{\\text{Toneladas EyE Recolectadas}}{\\text{Generación Potencial Total EyE}} \\times 100$$
        * **3. Toneladas Recolectadas (Ton):** Masa física pesada en báscula de camiones y tolvas.
        * **4. Metas REP por Material (%):** Desempeño frente a la cuota legal anual:
        $$\\text{Cumplimiento} = \\min\\left(100{,}0,\\, \\frac{\\text{Tasa Captura Efectiva}}{\\text{Meta Legal Asignada}} \\times 100\\right)$$
        """)

# ----------------------------------------------------------------------------------
# 4. FUNCIONES DE COLORACIÓN EN DEGRADÉ Y CARGA GEOESPACIAL
# ----------------------------------------------------------------------------------
def calcular_color_degrade_kpi(score):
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
        a = 220
    elif s >= 45.0:
        ratio = (s - 45.0) / 15.0
        r = int(252 * (1 - ratio) + 225 * ratio)
        g = int(169 * (1 - ratio) + 38 * ratio)
        b = int(28 * (1 - ratio) + 39 * ratio)
        a = 210
    elif s >= 35.0:
        ratio = (s - 35.0) / 10.0
        r = int(96 * (1 - ratio) + 24 * ratio)
        g = int(174 * (1 - ratio) + 80 * ratio)
        b = int(242 * (1 - ratio) + 188 * ratio)
        a = 205
    else:
        ratio = max(0.0, (s - 15.0) / 20.0)
        r = int(182 * (1 - ratio) + 19 * ratio)
        g = int(233 * (1 - ratio) + 123 * ratio)
        b = int(148 * (1 - ratio) + 42 * ratio)
        a = 195
    return [r, g, b, a]

def calcular_color_hex(score):
    rgba = calcular_color_degrade_kpi(score)
    return f"#{rgba[0]:02x}{rgba[1]:02x}{rgba[2]:02x}"

@st.cache_data
def cargar_geojson_rm():
    rutas_geojson = [
        resolver_ruta_dataset('comunas_rm.geojson'),
        resolver_ruta_dataset('13.geojson'),
        os.path.join(os.path.dirname(__file__), "..", "..", "Databases", "comunas_rm.geojson"),
        os.path.join("Databases", "comunas_rm.geojson"),
        "comunas_rm.geojson"
    ]
    for r in rutas_geojson:
        if os.path.exists(r) and os.path.getsize(r) > 1000:
            try:
                with open(r, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass

    url_geojson = "https://raw.githubusercontent.com/caracena/chile-geojson/master/13.geojson"
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url_geojson, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=4, context=ctx) as response:
            data = json.loads(response.read().decode('utf-8'))
            try:
                save_dir = r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases"
                if os.path.exists(save_dir):
                    with open(os.path.join(save_dir, "comunas_rm.geojson"), 'w', encoding='utf-8') as out_f:
                        json.dump(data, out_f)
            except Exception:
                pass
            return data
    except Exception:
        return None

# ----------------------------------------------------------------------------------
# 5. SIDEBAR: FILTROS DE OPERACIÓN
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Filtros de Operación")
    
    # Filtro por Comuna
    comunas_disponibles = ["Todas las Comunas (Toda la RM)"] + sorted(df_rank['comuna'].unique().tolist())
    comuna_sel = st.selectbox("Comuna a Consultar", comunas_disponibles, index=0)
    
    # Filtro por Período Temporal de Proyección 2025
    meses_dict = {
        0: "Todo el Año 2025 (Acumulado Anual)",
        1: "Enero 2025", 2: "Febrero 2025", 3: "Marzo 2025", 4: "Abril 2025",
        5: "Mayo 2025", 6: "Junio 2025", 7: "Julio 2025", 8: "Agosto 2025",
        9: "Septiembre 2025", 10: "Octubre 2025", 11: "Noviembre 2025", 12: "Diciembre 2025"
    }
    mes_sel = st.selectbox("Período de Proyección 2025", options=list(meses_dict.keys()), format_func=lambda x: meses_dict[x], index=0)
    
    # Filtro por Cluster
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento Territorial (Cluster)", clusters_opciones, index=0)
    
    # Selector de Modo Cartográfico
    st.markdown("---")
    st.subheader("🗺️ Representación Cartográfica")
    modo_mapa = st.radio(
        "Estilo de Georreferenciación:",
        ["Superficie Total Comunal (Polígonos / Coropléjico)", "Puntos Centroides (Burbujas en Degradé)"],
        index=0
    )

# ----------------------------------------------------------------------------------
# 6. FILTRADO Y CONSTRUCCIÓN DE LA CAPA CARTOGRÁFICA
# ----------------------------------------------------------------------------------
df_rank_filt = df_rank.copy()

if cluster_sel != "Todos los Clusters":
    c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
    df_rank_filt = df_rank_filt[df_rank_filt['cluster'] == c_id]

if comuna_sel != "Todas las Comunas (Toda la RM)":
    df_rank_filt = df_rank_filt[df_rank_filt['comuna'] == comuna_sel]

# Ajuste mensual si se seleccionó un mes específico de 2025
if mes_sel != 0 and not df_ts.empty:
    sub_mes = df_ts[(df_ts['año'] == 2025) & (df_ts['mes'] == mes_sel)].copy()
    if not sub_mes.empty:
        df_rank_filt = pd.merge(
            df_rank_filt.drop(columns=['kpi1_proy_2025', 'kpi2_tasa_proy_2025', 'kpi3_ton_proy_2025', 'kpi4_cumpl_proy_2025'], errors='ignore'),
            sub_mes[['comuna', 'kpi1_hibrido', 'kpi2_hibrido', 'kpi3_hibrido', 'kpi4_hibrido']].rename(columns={
                'kpi1_hibrido': 'kpi1_proy_2025',
                'kpi2_hibrido': 'kpi2_tasa_proy_2025',
                'kpi3_hibrido': 'kpi3_ton_proy_2025',
                'kpi4_hibrido': 'kpi4_cumpl_proy_2025'
            }),
            on='comuna',
            how='left'
        )

# Asignar propiedades de color y formato para Deck.gl
df_rank_filt['fill_color'] = df_rank_filt['Score_KPIs_2025'].apply(calcular_color_degrade_kpi)
df_rank_filt['color_hex'] = df_rank_filt['Score_KPIs_2025'].apply(calcular_color_hex)
df_rank_filt['comuna_nombre'] = df_rank_filt['comuna']
df_rank_filt['ranking_display'] = "#" + df_rank_filt['Rank_Dinamico_2025'].astype(str)
df_rank_filt['score_display'] = df_rank_filt['Score_KPIs_2025'].map("{:.1f} pts".format)
df_rank_filt['delta_display'] = df_rank_filt['Delta_Ranking'].map(lambda d: f"+{d} puestos vs AHP" if d > 0 else (f"{d} puestos vs AHP" if d < 0 else "Sin cambio vs AHP"))
df_rank_filt['part_display'] = df_rank_filt['kpi1_proy_2025'].map("{:.1f}%".format)
df_rank_filt['capt_display'] = df_rank_filt['kpi2_tasa_proy_2025'].map("{:.1f}%".format)
df_rank_filt['ton_display'] = df_rank_filt['kpi3_ton_proy_2025'].map("{:,.1f} t".format)
df_rank_filt['cumpl_display'] = df_rank_filt['kpi4_cumpl_proy_2025'].map("{:.1f}%".format)
df_rank_filt['cluster_display'] = df_rank_filt['cluster_nombre'].fillna("RM")

max_t = df_rank_filt['kpi3_ton_proy_2025'].max() if (len(df_rank_filt) > 0 and df_rank_filt['kpi3_ton_proy_2025'].max() > 0) else 1.0
df_rank_filt['radius'] = (df_rank_filt['kpi3_ton_proy_2025'] / max_t) * 1600 + 400

# ----------------------------------------------------------------------------------
# 7. CONSTRUCCIÓN DE CAPAS PYDECK CON MAPA BASE CARTO LIBRE
# ----------------------------------------------------------------------------------
geojson_raw = cargar_geojson_rm() if modo_mapa.startswith("Superficie") else None
layers_list = []
use_polygons = False

if geojson_raw is not None and "features" in geojson_raw:
    data_lookup = df_rank_filt.set_index('comuna').to_dict('index')
    comunas_disponibles_set = set(df_rank_filt['comuna'].unique())
    
    features_coloreadas = []
    for feat in geojson_raw["features"]:
        props = feat.get("properties", {})
        nom = props.get("Comuna") or props.get("comuna") or props.get("NOM_COM") or props.get("name") or ""
        
        match_comuna = None
        for c in comunas_disponibles_set:
            if c.lower() in nom.lower() or nom.lower() in c.lower():
                match_comuna = c
                break
                
        if match_comuna and match_comuna in data_lookup:
            row_c = data_lookup[match_comuna]
            c_props = {
                "comuna": match_comuna,
                "comuna_nombre": match_comuna,
                "ranking_display": row_c['ranking_display'],
                "delta_display": row_c['delta_display'],
                "score_display": row_c['score_display'],
                "part_display": row_c['part_display'],
                "capt_display": row_c['capt_display'],
                "ton_display": row_c['ton_display'],
                "cumpl_display": row_c['cumpl_display'],
                "cluster_display": str(row_c['cluster_display']),
                "fill_color": row_c['fill_color']
            }
            new_feat = {
                "type": feat.get("type", "Feature"),
                "geometry": feat.get("geometry"),
                "properties": c_props,
                **c_props
            }
            features_coloreadas.append(new_feat)
            
    if len(features_coloreadas) > 0:
        use_polygons = True
        geojson_data = {"type": "FeatureCollection", "features": features_coloreadas}
        layer_poly = pdk.Layer(
            "GeoJsonLayer",
            geojson_data,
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
        data=df_rank_filt,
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

view_state = pdk.ViewState(latitude=-33.4489, longitude=-70.6693, zoom=9.5, pitch=30)

deck_tooltip = {
    "html": "<b>Comuna:</b> {comuna_nombre}<br/>"
            "<b>Rank Dinámico 2025:</b> {ranking_display} ({delta_display})<br/>"
            "<b>Score Dinámico:</b> {score_display}<br/>"
            "<b>Participación Proy.:</b> {part_display}<br/>"
            "<b>Tasa Captura Proy.:</b> {capt_display}<br/>"
            "<b>Captura Proy. 2025:</b> {ton_display}<br/>"
            "<b>Cumplimiento REP Proy.:</b> {cumpl_display}<br/>"
            "<b>Segmento:</b> {cluster_display}",
    "style": {"backgroundColor": "#1E1E1E", "color": "white", "fontSize": "13px", "padding": "8px", "borderRadius": "4px"}
}

deck_map = pdk.Deck(
    layers=layers_list,
    initial_view_state=view_state,
    tooltip=deck_tooltip,
    map_provider="carto",
    map_style=pdk.map_styles.CARTO_LIGHT
)

# ----------------------------------------------------------------------------------
# 8. RENDERIZADO: MAPA (NIVEL SUPERIOR, ANCHO COMPLETO)
# ----------------------------------------------------------------------------------
st.subheader("📍 Georreferenciación Territorial de Prioridad 2025")
st.caption(f"Visualizando {len(df_rank_filt)} comunas evaluadas bajo el **Score Dinámico 2025 (KPI's)** en modo {'Polígonos Coropléjicos' if use_polygons else 'Puntos Centroides'}.")
st.pydeck_chart(deck_map, use_container_width=True)

# ----------------------------------------------------------------------------------
# 9. RENDERIZADO: TARJETAS MÉTRICAS Y LEYENDA (NIVEL MEDIO, ENTRE MAPA Y TABLA)
# ----------------------------------------------------------------------------------
tot_ton_proy = df_rank_filt['kpi3_ton_proy_2025'].sum() if len(df_rank_filt) > 0 else 0
avg_part_proy = df_rank_filt['kpi1_proy_2025'].mean() if len(df_rank_filt) > 0 else 0
avg_capt_proy = df_rank_filt['kpi2_tasa_proy_2025'].mean() if len(df_rank_filt) > 0 else 0
avg_cumpl_proy = df_rank_filt['kpi4_cumpl_proy_2025'].mean() if len(df_rank_filt) > 0 else 0
avg_score_din = df_rank_filt['Score_KPIs_2025'].mean() if len(df_rank_filt) > 0 else 0

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric(label="Comunas Evaluadas", value=f"{len(df_rank_filt)}", delta=f"{cluster_sel.split(':')[0]}", border=True)
with col2:
    st.metric(label="Captura Proy. 2025", value=f"{tot_ton_proy:,.0f} Ton", delta="EyE Proyectado", border=True)
with col3:
    st.metric(label="Participación Promedio", value=f"{avg_part_proy:.1f}%", delta="Hogares en Origen", border=True)
with col4:
    st.metric(label="Tasa de Captura Prom.", value=f"{avg_capt_proy:.1f}%", delta="Eficiencia Recuperación", border=True)
with col5:
    st.metric(label="Score Dinámico Prom.", value=f"{avg_score_din:.1f} pts", delta="Escala [0-100]", border=True)

# Leyenda de Semáforos en Degradé (Alto Contraste)
st.markdown("#### 🎨 Leyenda del Semáforo en Degradé Continuo")
col_l1, col_l2, col_l3, col_l4 = st.columns(4)

with col_l1:
    st.markdown("""
    <div style="background-color: rgba(214, 39, 40, 0.12); padding: 12px; border-radius: 8px; border-left: 6px solid #d62728;">
        <span style="color:#d62728; font-weight:bold; font-size:15px;">🔴 Muy Alta Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score ≥ 60 pts</b><br/>
        <span style="font-size:12px; color:#ffffff;">Riesgo crítico de meta legal REP 2025 y masa indispensable.</span>
    </div>
    """, unsafe_allow_html=True)

with col_l2:
    st.markdown("""
    <div style="background-color: rgba(255, 127, 14, 0.12); padding: 12px; border-radius: 8px; border-left: 6px solid #ff7f0e;">
        <span style="color:#ff7f0e; font-weight:bold; font-size:15px;">🟠 Alta Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 45 – 59 pts</b><br/>
        <span style="font-size:12px; color:#ffffff;">Brecha moderada-alta en participación y necesidad de acopio.</span>
    </div>
    """, unsafe_allow_html=True)

with col_l3:
    st.markdown("""
    <div style="background-color: rgba(31, 119, 180, 0.12); padding: 12px; border-radius: 8px; border-left: 6px solid #1f77b4;">
        <span style="color:#1f77b4; font-weight:bold; font-size:15px;">🔵 Media Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score 35 – 44 pts</b><br/>
        <span style="font-size:12px; color:#ffffff;">Cumplimiento regular y operación selectiva en consolidación.</span>
    </div>
    """, unsafe_allow_html=True)

with col_l4:
    st.markdown("""
    <div style="background-color: rgba(44, 160, 44, 0.12); padding: 12px; border-radius: 8px; border-left: 6px solid #2ca02c;">
        <span style="color:#2ca02c; font-weight:bold; font-size:15px;">🟢 Baja Prioridad</span><br/>
        <b style="font-size:14px; color:#ffffff;">Score < 35 pts</b><br/>
        <span style="font-size:12px; color:#ffffff;">Alta madurez previa o menor escala de generación.</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ----------------------------------------------------------------------------------
# 10. TABLA COMPLETA: MATRIZ DE PRIORIZACIÓN DINÁMICA Y KPIS (NIVEL INFERIOR)
# ----------------------------------------------------------------------------------
st.subheader("📋 Matriz de Priorización Territorial Dinámica y Valores de KPI's 2025")
st.markdown("La siguiente tabla detalla la clasificación oficial del **Método Alternativo Dinámico**, incluyendo la variación de puestos respecto al ranking estático AHP y los valores proyectados para cada KPI:")

df_tabla = df_rank_filt[[
    'Rank_Dinamico_2025', 'comuna', 'cluster_nombre', 'Score_KPIs_2025',
    'Ranking_Global_Ajustado', 'Delta_Ranking',
    'kpi1_proy_2025', 'kpi2_tasa_proy_2025', 'kpi3_ton_proy_2025', 'kpi4_cumpl_proy_2025',
    'poblacion', 'Cobertura de recolección'
]].copy().sort_values('Rank_Dinamico_2025').reset_index(drop=True)

df_tabla.rename(columns={
    'Rank_Dinamico_2025': 'Rank Dinámico',
    'comuna': 'Comuna',
    'cluster_nombre': 'Segmento Cluster',
    'Score_KPIs_2025': 'Score Dinámico',
    'Ranking_Global_Ajustado': 'Rank AHP 2024',
    'Delta_Ranking': 'Δ vs AHP',
    'kpi1_proy_2025': 'Participación Proy (%)',
    'kpi2_tasa_proy_2025': 'Tasa Captura Proy (%)',
    'kpi3_ton_proy_2025': 'Captura EyE Proy (t/año)',
    'kpi4_cumpl_proy_2025': 'Cumplimiento REP (%)',
    'poblacion': 'Población (hab)',
    'Cobertura de recolección': 'Cobertura (%)'
}, inplace=True)

def estilo_score_celda(val):
    try:
        s = float(val)
        hex_c = calcular_color_hex(s)
        return f"background-color: {hex_c}; color: #ffffff; font-weight: bold; text-align: center;"
    except Exception:
        return ""

def estilo_delta_celda(val):
    try:
        d = int(val)
        if d > 0:
            return "background-color: rgba(44, 160, 44, 0.25); color: #2ca02c; font-weight: bold; text-align: center;"
        elif d < 0:
            return "background-color: rgba(214, 39, 40, 0.25); color: #d62728; font-weight: bold; text-align: center;"
        else:
            return "color: #7f7f7f; text-align: center;"
    except Exception:
        return ""

styler = df_tabla.style.format({
    'Score Dinámico': '{:.1f} pts',
    'Δ vs AHP': '{:+d}',
    'Participación Proy (%)': '{:.1f}%',
    'Tasa Captura Proy (%)': '{:.1f}%',
    'Captura EyE Proy (t/año)': '{:,.1f} t',
    'Cumplimiento REP (%)': '{:.1f}%',
    'Población (hab)': '{:,.0f}',
    'Cobertura (%)': '{:.1f}%'
}).map(estilo_score_celda, subset=['Score Dinámico']).map(estilo_delta_celda, subset=['Δ vs AHP'])

st.dataframe(
    styler,
    use_container_width=True,
    height=520,
    column_config={
        "Rank Dinámico": st.column_config.NumberColumn("Rank 2025", format="%d"),
        "Comuna": st.column_config.TextColumn("Comuna"),
        "Segmento Cluster": st.column_config.TextColumn("Cluster Territorial"),
        "Score Dinámico": st.column_config.TextColumn("Score Dinámico (0-100)"),
        "Rank AHP 2024": st.column_config.NumberColumn("Rank AHP 2024", format="%d"),
        "Δ vs AHP": st.column_config.TextColumn("Δ Puestos vs AHP")
    }
)

csv_exp = df_tabla.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Descargar Matriz de Priorización Dinámica y KPI's 2025 (CSV)",
    data=csv_exp,
    file_name="matriz_priorizacion_dinamica_kpis_2025.csv",
    mime="text/csv"
)
