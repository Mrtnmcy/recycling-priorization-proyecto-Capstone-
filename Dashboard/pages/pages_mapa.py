import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import pydeck as pdk

# 1. Configuración de página
try:
    st.set_page_config(
        page_title="Mapa de Priorización ReSimple",
        page_icon="🗺️",
        layout="wide"
    )
except Exception:
    pass

st.title("🗺️ Mapa de Servicio y Priorización Territorial")
st.markdown("""
Esta vista permite monitorear la distribución geográfica de la recolección de residuos en la Región Metropolitana, 
evaluar la infraestructura disponible y analizar el **Score Multicriterio de Priorización Territorial** por comuna.
""")

# ----------------------------------------------------
# 2. RESOLVEDOR DE RUTAS Y CARGA DE DATOS (CSV)
# ----------------------------------------------------
def resolver_ruta_bd(nombre):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(script_dir, "..", "..", "Databases", nombre),
        os.path.join(script_dir, "..", "Databases", nombre),
        os.path.join(script_dir, "Databases", nombre),
        os.path.join(script_dir, nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        os.path.join(".", nombre),
        nombre,
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join("Databases", nombre)

# Coordenadas geográficas oficiales de respaldo (Centroides de las 52 comunas RM)
COMUNA_COORDS = {
    'Alhué': (-34.0335, -71.1008), 'Buin': (-33.7318, -70.7417), 'Calera de Tango': (-33.6302, -70.7615),
    'Cerrillos': (-33.4879, -70.7031), 'Cerro Navia': (-33.4350, -70.7288), 'Colina': (-33.2051, -70.6840),
    'Conchalí': (-33.3963, -70.6713), 'Curacaví': (-33.4055, -71.1367), 'El Bosque': (-33.5558, -70.6658),
    'El Monte': (-33.6778, -70.9772), 'Estación Central': (-33.4542, -70.6896), 'Huechuraba': (-33.3749, -70.6350),
    'Independencia': (-33.4211, -70.6545), 'Isla de Maipo': (-33.7465, -70.9000), 'La Cisterna': (-33.5348, -70.6640),
    'La Florida': (-33.5227, -70.5987), 'La Granja': (-33.5437, -70.6325), 'La Pintana': (-33.5851, -70.6302),
    'La Reina': (-33.4525, -70.5300), 'Lampa': (-33.2849, -70.8782), 'Las Condes': (-33.4162, -70.5947),
    'Lo Barnechea': (-33.3640, -70.4937), 'Lo Espejo': (-33.5225, -70.6984), 'Lo Prado': (-33.4437, -70.7186),
    'Macul': (-33.4852, -70.5992), 'Maipú': (-33.5107, -70.7606), 'María Pinto': (-33.5177, -71.1239),
    'Melipilla': (-33.6858, -71.2166), 'Padre Hurtado': (-33.5765, -70.8226), 'Paine': (-33.8078, -70.7419),
    'Pedro Aguirre Cerda': (-33.4889, -70.6642), 'Peñaflor': (-33.6064, -70.8987), 'Peñalolén': (-33.4719, -70.5628),
    'Pirque': (-33.6348, -70.5730), 'Providencia': (-33.4320, -70.6093), 'Pudahuel': (-33.4421, -70.7641),
    'Puente Alto': (-33.5929, -70.5795), 'Quilicura': (-33.3687, -70.7312), 'Quinta Normal': (-33.4228, -70.6943),
    'Recoleta': (-33.4016, -70.6436), 'Renca': (-33.4053, -70.7029), 'San Bernardo': (-33.5953, -70.7015),
    'San Joaquín': (-33.4792, -70.6415), 'San José de Maipo': (-33.6406, -70.3536), 'San Miguel': (-33.4858, -70.6497),
    'San Pedro': (-33.8943, -71.4561), 'San Ramón': (-33.5424, -70.6442), 'Santiago': (-33.4378, -70.6504),
    'Talagante': (-33.6652, -70.9274), 'Tiltil': (-33.0851, -70.9290), 'Vitacura': (-33.3988, -70.6014),
    'Ñuñoa': (-33.4552, -70.5939)
}

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas / Alta Generación",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura",
    3: "Cluster 3: Periféricas / Extensa Superficie"
}

@st.cache_data
def load_data():
    p_rec = resolver_ruta_bd("recoleccion_santiago_52.csv")
    if not os.path.exists(p_rec):
        p_rec = resolver_ruta_bd("recoleccion_santiago_2024.csv")
    df_rec = pd.read_csv(p_rec) if os.path.exists(p_rec) else pd.DataFrame()

    p_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
    if not os.path.exists(p_mat):
        p_mat = resolver_ruta_bd("matriz_priorizacion_santiago_v2.csv")
    df_mat = pd.read_csv(p_mat) if os.path.exists(p_mat) else pd.DataFrame()

    # Garantizar nombres de columnas homogéneos
    if not df_mat.empty:
        if 'Score_Ajustado' in df_mat.columns and 'Score_Prioridad' not in df_mat.columns:
            df_mat['Score_Prioridad'] = df_mat['Score_Ajustado']
        elif 'Score_Prioridad' in df_mat.columns and 'Score_Ajustado' not in df_mat.columns:
            df_mat['Score_Ajustado'] = df_mat['Score_Prioridad']
            
        if 'Ranking_Global_Ajustado' in df_mat.columns and 'Ranking' not in df_mat.columns:
            df_mat['Ranking'] = df_mat['Ranking_Global_Ajustado']
        elif 'Ranking' in df_mat.columns and 'Ranking_Global_Ajustado' not in df_mat.columns:
            df_mat['Ranking_Global_Ajustado'] = df_mat['Ranking']

        if 'cluster_nombre' not in df_mat.columns and 'cluster' in df_mat.columns:
            df_mat['cluster_nombre'] = df_mat['cluster'].map(CLUSTER_LABELS)

    # Inyectar coordenadas si faltan
    if not df_rec.empty and ('latitud' not in df_rec.columns or df_rec['latitud'].isnull().all()):
        df_rec['latitud'] = df_rec['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.66))[0])
        df_rec['longitud'] = df_rec['comuna'].map(lambda c: COMUNA_COORDS.get(c, (-33.45, -70.66))[1])

    return df_rec, df_mat

df_recoleccion, df_matriz = load_data()

# ----------------------------------------------------
# 3. GESTOR DE LÍMITES COMUNALES EN GEOJSON (COROPLÉJICO)
# ----------------------------------------------------
@st.cache_data
def cargar_geojson_rm():
    """
    Busca o descarga el GeoJSON de polígonos de las comunas de la RM.
    Permite colorear la totalidad de la superficie comunal en lugar de solo puntos centroides.
    """
    posibles_geo = [
        resolver_ruta_bd("comunas_rm.geojson"),
        resolver_ruta_bd("comunas.geojson"),
        resolver_ruta_bd("13.geojson"),
    ]
    for p in posibles_geo:
        if os.path.exists(p) and os.path.getsize(p) > 2000:
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    return json.load(f), "local"
            except Exception:
                pass
                
    # Intento de descarga automática desde repositorio de cartografía abierta de Chile
    url_remota = "https://raw.githubusercontent.com/caracena/chile-geojson/master/13.geojson"
    try:
        import urllib.request
        req = urllib.request.Request(url_remota, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            # Guardar copia local en la carpeta de bases de datos
            try:
                ruta_local = resolver_ruta_bd("comunas_rm.geojson")
                with open(ruta_local, 'w', encoding='utf-8') as f_out:
                    json.dump(data, f_out)
            except Exception:
                pass
            return data, "descargado"
    except Exception:
        pass
        
    return None, "no_disponible"

geojson_data, origen_geo = cargar_geojson_rm()

# ----------------------------------------------------
# 4. VENTANA RECORDATORIA: METODOLOGÍA Y AJUSTE DE PESOS
# ----------------------------------------------------
with st.expander("📐 Metodología y Recordatorio: Cálculo de la Matriz de Priorización y Ajuste de Pesos por Ranking", expanded=False):
    st.markdown("""
    ### 🎯 1. Fundamento Metodológico Multicriterio (AHP de Saaty)
    El **Sistema de Priorización Territorial de ReSimple** evalúa las 52 comunas de la Región Metropolitana mediante un 
    modelo multicriterio basado en el **Proceso de Jerarquía Analítica (AHP)**. Su propósito es balancear la **eficiencia operativa** 
    (maximizar toneladas de envases y embalajes recuperadas bajo la Ley REP) con la **equidad socioterritorial** y la urgencia de inversión.
    """)
    
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        st.info("""
        **C1: Volumen de Captura (35%)**  
        *Toneladas Anuales Recolectadas*  
        Mide el potencial físico de masa en el territorio para cumplir las metas legales obligatorias.
        """)
    with col_c2:
        st.info("""
        **C2: Infraestructura Instalada (25%)**  
        *Puntos Limpios + Centros IRAs*  
        Mide la capacidad de acopio preexistente disponible para recepción y pretratamiento.
        """)
    with col_c3:
        st.info("""
        **C3: Vulnerabilidad CASEN (20%)**  
        *Pobreza Multidimensional (%)*  
        Criterio de equidad territorial para focalizar subsidios, educación y apoyo a municipios vulnerables.
        """)
    with col_c4:
        st.info("""
        **C4: Brecha de Cobertura (20%)**  
        *(100% - Cobertura Actual)*  
        Prioriza comunas con menor porcentaje de hogares atendidos con recolección selectiva puerta a puerta.
        """)

    st.markdown(r"""
    #### ⚙️ 2. Ecuación del Score Base Normalizado
    Cada variable comunal $j$ se normaliza a una escala estándar de $0$ a $100$ puntos mediante transformación Min-Max:
    $$\text{Score Base} = 0{,}35 \cdot C_1' + 0{,}25 \cdot C_2' + 0{,}20 \cdot C_3' + 0{,}20 \cdot C_4'$$
    
    #### ⚖️ 3. Ajuste por Factor de Complejidad Territorial ($\alpha_k$)
    Para que el modelo no sea ciego ante las diferencias de escala y dificultades operativas, el Score Base se multiplica por el **Factor de Complejidad ($\alpha_k$)** asignado a cada clúster:
    $$\text{Score Ajustado} = \text{Score Base} \times \alpha_k$$
    """)
    
    col_k1, col_k2 = st.columns([1.6, 1.2])
    with col_k1:
        st.markdown("""
        | Clúster Territorial | Factor $\\alpha_k$ | Justificación Operativa ReSimple |
        | :--- | :---: | :--- |
        | **Clúster 1: Megapobladas** | **$1{,}15\\times$ (+15%)** | Concentración crítica de habitantes; indispensables para asegurar el tonelaje anual de la Ley REP. |
        | **Clúster 3: Periféricas / Extensas** | **$1{,}10\\times$ (+10%)** | Alta dispersión territorial, mayores costos logísticos de flete y mayor brecha de cobertura. |
        | **Clúster 0: Urbanas Tradicionales** | **$1{,}00\\times$ (Neutro)** | Base operativa de referencia estándar para la expansión progresiva del servicio. |
        | **Clúster 2: Altos Ingresos** | **$0{,}90\\times$ (-10%)** | Menor necesidad relativa de subsidio; disponen de alta infraestructura privada y hábitos consolidados. |
        """)
    with col_k2:
        st.markdown(r"""
        #### 🏆 Tipos de Ranking y Gestión Operativa:
        * **1. Ranking Global Ajustado (1 a 52):** Escala integral que ordena a todas las comunas de la RM para la priorización del despliegue financiero y licitaciones de flota.
        * **2. Ranking Intra-Clúster:** Compara a cada comuna únicamente contra sus pares de tipología, permitiendo asignar presupuestos equitativamente sin que las comunas grandes opaquen a las rurales.
        
        #### 🎨 Semáforo de Priorización en el Mapa:
        * 🔴 **Rojo (Score $\ge 60$ pts):** Prioridad Muy Alta de Intervención
        * 🟠 **Naranja (Score $45 - 60$ pts):** Prioridad Alta
        * 🔵 **Azul (Score $35 - 45$ pts):** Prioridad Media / Seguimiento
        * 🟢 **Verde (Score $< 35$ pts):** Prioridad Baja / Servicio Consolidado
        """)

# ----------------------------------------------------
# 5. SIDEBAR: FILTROS Y ESTILO CARTOGRÁFICO
# ----------------------------------------------------
with st.sidebar:
    st.header("🔍 Filtros de Operación")
    
    # Selector de estilo de visualización
    opciones_visualizacion = ["🗺️ Colorear Superficie Total (Polígonos / Coropléjico)", "📍 Puntos Centroides (Burbujas)"]
    if geojson_data is None:
        st.warning("⚠️ No se detectó 'comunas_rm.geojson' localmente. El mapa operará en modo Puntos Centroides.")
        vista_mapa = "📍 Puntos Centroides (Burbujas)"
    else:
        vista_mapa = st.radio("Estilo de Visualización Territorial:", opciones_visualizacion, index=0)
    
    # Filtro por Clúster
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Cluster Comunal", clusters_opciones, index=0)
    
    # Filtro por Comuna dependiente del clúster
    if cluster_sel != "Todos los Clusters":
        cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        if not df_matriz.empty and 'cluster' in df_matriz.columns:
            comunas_disponibles = sorted(df_matriz[df_matriz['cluster'] == cluster_id]['comuna'].unique().tolist())
        else:
            comunas_disponibles = sorted(df_recoleccion['comuna'].unique().tolist())
    else:
        comunas_disponibles = sorted(df_recoleccion['comuna'].unique().tolist()) if not df_recoleccion.empty else []
        
    comuna_sel = st.selectbox("Comuna Específica", ["Todas las Comunas"] + comunas_disponibles, index=0)
    
    # Filtro por Mes
    meses_dict = {
        0: "Todo el Año 2024", 1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
        7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
    }
    mes_sel = st.selectbox("Mes de Análisis", options=list(meses_dict.keys()), format_func=lambda x: meses_dict[x], index=0)

# ----------------------------------------------------
# 6. FILTRADO Y PROCESAMIENTO DE DATOS
# ----------------------------------------------------
df_rec_filtered = df_recoleccion.copy()
df_mat_filtered = df_matriz.copy()

if cluster_sel != "Todos los Clusters":
    cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
    df_mat_filtered = df_mat_filtered[df_mat_filtered['cluster'] == cluster_id]
    comunas_cluster = df_mat_filtered['comuna'].tolist()
    df_rec_filtered = df_rec_filtered[df_rec_filtered['comuna'].isin(comunas_cluster)]

if comuna_sel != "Todas las Comunas":
    df_rec_filtered = df_rec_filtered[df_rec_filtered['comuna'] == comuna_sel]
    df_mat_filtered = df_mat_filtered[df_mat_filtered['comuna'] == comuna_sel]

if mes_sel != 0:
    df_rec_filtered = df_rec_filtered[df_rec_filtered['mes'] == mes_sel]

# Agregación para PyDeck por comuna
map_data = df_rec_filtered.groupby('comuna', as_index=False).agg({
    'toneladas recolectadas': 'sum',
    'latitud': 'first',
    'longitud': 'first',
    'Cobertura de recolección': 'mean',
    'puntos limpios': 'first',
    'centros de valorización': 'first'
})

# Vincular con la matriz de priorización
score_cols = [c for c in ['Score_Ajustado', 'Score_Prioridad', 'Ranking_Global_Ajustado', 'Ranking', 'cluster_nombre', 'cluster'] if c in df_mat_filtered.columns]
map_data = pd.merge(map_data, df_mat_filtered[['comuna'] + score_cols], on='comuna', how='left')

score_col_name = 'Score_Ajustado' if 'Score_Ajustado' in map_data.columns else 'Score_Prioridad'
rank_col_name = 'Ranking_Global_Ajustado' if 'Ranking_Global_Ajustado' in map_data.columns else 'Ranking'

map_data['Score_Final'] = map_data[score_col_name].fillna(0)
map_data['Ranking_Final'] = map_data[rank_col_name].fillna(99).astype(int)

# Radio dinámico para modo burbujas
max_ton = map_data['toneladas recolectadas'].max() if len(map_data) > 0 and map_data['toneladas recolectadas'].max() > 0 else 1
map_data['radius'] = (map_data['toneladas recolectadas'] / max_ton) * 1600 + 400

# Asignación de colores según el semáforo institucional ReSimple
def get_color_rgb(score):
    if score >= 60:
        return [214, 39, 40, 190]   # Rojo (Prioridad Muy Alta)
    elif score >= 45:
        return [255, 127, 14, 190]  # Naranja (Prioridad Alta)
    elif score >= 35:
        return [31, 119, 180, 190]  # Azul (Prioridad Media)
    else:
        return [44, 160, 44, 190]   # Verde (Baja Prioridad / Consolidado)

map_data['color'] = map_data['Score_Final'].apply(get_color_rgb)

# ----------------------------------------------------
# 7. CONSTRUCCIÓN DE CAPAS PYDECK (POLÍGONOS VS PUNTOS)
# ----------------------------------------------------
layers = []

# Normalizador de nombres de comunas para cruce con GeoJSON
def normalizar_comuna(txt):
    if not txt:
        return ""
    txt = str(txt).lower().strip()
    reemplazos = {'á': 'a', 'é': 'e', 'í': 'i', 'ó': 'o', 'ú': 'u', 'ñ': 'n'}
    for k, v in reemplazos.items():
        txt = txt.replace(k, v)
    return txt

dict_comuna_info = {}
for _, row in map_data.iterrows():
    c_norm = normalizar_comuna(row['comuna'])
    dict_comuna_info[c_norm] = {
        'comuna': row['comuna'],
        'score': float(row['Score_Final']),
        'toneladas': float(row['toneladas recolectadas']),
        'cobertura': float(row['Cobertura de recolección']) if pd.notnull(row['Cobertura de recolección']) else 0.0,
        'puntos_limpios': int(row['puntos limpios']) if pd.notnull(row['puntos limpios']) else 0,
        'cluster': str(row.get('cluster_nombre', 'RM')),
        'ranking': int(row['Ranking_Final']),
        'color': row['color']
    }

if vista_mapa == "🗺️ Colorear Superficie Total (Polígonos / Coropléjico)" and geojson_data is not None:
    # Preparar el GeoJSON inyectando las métricas en las propiedades de cada polígono
    geojson_render = json.loads(json.dumps(geojson_data)) # Copia profunda en memoria
    
    for feature in geojson_render.get('features', []):
        props = feature.get('properties', {})
        # Identificar el nombre de comuna en distintos estándares de GeoJSON chilenos
        nombre_prop = props.get('Comuna') or props.get('comuna') or props.get('NOM_COM') or props.get('NAME_2') or props.get('name')
        c_norm = normalizar_comuna(nombre_prop)
        
        if c_norm in dict_comuna_info:
            info = dict_comuna_info[c_norm]
            props['comuna'] = info['comuna']
            props['Score_Prioridad'] = f"{info['score']:.1f}"
            props['toneladas_txt'] = f"{info['toneladas']:,.1f}"
            props['cobertura_txt'] = f"{info['cobertura']:.1f}%"
            props['puntos_limpios'] = str(info['puntos_limpios'])
            props['cluster_nombre'] = info['cluster']
            props['ranking'] = str(info['ranking'])
            props['fill_color'] = info['color']
        else:
            # Comunas fuera del filtro activo se muestran en gris tenue semitransparente
            props['comuna'] = str(nombre_prop)
            props['Score_Prioridad'] = "Fuera de filtro"
            props['toneladas_txt'] = "0"
            props['cobertura_txt'] = "-"
            props['puntos_limpios'] = "0"
            props['cluster_nombre'] = "No seleccionado"
            props['ranking'] = "-"
            props['fill_color'] = [220, 220, 220, 40]
            
    polygon_layer = pdk.Layer(
        "GeoJsonLayer",
        data=geojson_render,
        opacity=0.85,
        stroked=True,
        filled=True,
        extruded=False,
        wireframe=True,
        get_fill_color="properties.fill_color",
        get_line_color=[70, 70, 70, 220],
        get_line_width=25,
        pickable=True,
        auto_highlight=True
    )
    layers.append(polygon_layer)

else:
    # Capa de Puntos Centroides (ScatterplotLayer)
    scatterplot_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data,
        get_position=["longitud", "latitud"],
        get_color="color",
        get_radius="radius",
        pickable=True,
        opacity=0.85,
        stroke_width=2,
        filled=True
    )
    layers.append(scatterplot_layer)

# Configuración de cámara y visualización PyDeck
view_state = pdk.ViewState(
    latitude=-33.4500,
    longitude=-70.6650,
    zoom=9.2,
    pitch=20
)

tooltip_cfg = {
    'html': '<b>Comuna:</b> {comuna}<br/>'
            '<b>Score de Priorización:</b> {Score_Prioridad} pts (Rank #{ranking})<br/>'
            '<b>Toneladas Recolectadas:</b> {toneladas_txt} ton<br/>'
            '<b>Cobertura Puerta a Puerta:</b> {cobertura_txt}<br/>'
            '<b>Puntos Limpios:</b> {puntos_limpios}<br/>'
            '<b>Tipología Territorial:</b> {cluster_nombre}',
    'style': {'color': 'white', 'backgroundColor': '#1E1E1E', 'fontSize': '12px', 'borderRadius': '6px'}
}

deck_map = pdk.Deck(
    layers=layers,
    initial_view_state=view_state,
    tooltip=tooltip_cfg
)

# ----------------------------------------------------
# 8. LAYOUT PRINCIPAL: MAPA + MÉTRICAS + TABLA RANKING
# ----------------------------------------------------
col_mapa, col_ranking = st.columns([3, 1.2])

with col_mapa:
    st.subheader(f"🗺️ Vista Territorial: {vista_mapa.split('(')[0]}")
    st.pydeck_chart(deck_map, use_container_width=True)
    
    # Tarjetas métricas inferiores
    tot_ton = df_rec_filtered['toneladas recolectadas'].sum()
    avg_cob = df_rec_filtered['Cobertura de recolección'].mean() if len(df_rec_filtered) > 0 else 0
    tot_pts = df_mat_filtered['puntos limpios'].sum() if 'puntos limpios' in df_mat_filtered else 0
    avg_score = df_mat_filtered['Score_Ajustado'].mean() if 'Score_Ajustado' in df_mat_filtered else (df_mat_filtered['Score_Prioridad'].mean() if 'Score_Prioridad' in df_mat_filtered else 0)
    
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label="Toneladas Totales",
            value=f"{tot_ton:,.0f} ton",
            delta=f"Período: {meses_dict[mes_sel]}",
            border=True
        )
    with k2:
        st.metric(
            label="Cobertura Media",
            value=f"{avg_cob:.1f}%",
            delta="Meta REP: 100%",
            border=True
        )
    with k3:
        st.metric(
            label="Puntos Limpios",
            value=f"{tot_pts:,.0f} estaciones",
            delta=f"Filtro: {cluster_sel.split(':')[0]}",
            border=True
        )
    with k4:
        st.metric(
            label="Score Prioridad Medio",
            value=f"{avg_score:.1f} pts",
            delta="Modelo AHP Ajustado",
            border=True
        )

with col_ranking:
    st.subheader("📋 Ranking Territorial")
    
    # Preparar tabla lateral
    df_lateral = map_data[['Ranking_Final', 'comuna', 'Score_Final', 'toneladas recolectadas']].copy()
    df_lateral = df_lateral.sort_values('Score_Final', ascending=False).reset_index(drop=True)
    
    max_s = df_lateral['Score_Final'].max() if len(df_lateral) > 0 else 1
    min_s = df_lateral['Score_Final'].min() if len(df_lateral) > 0 else 0

    def style_score(val):
        ratio = (val - min_s) / (max_s - min_s) if max_s > min_s else 0.5
        r = int(220 * ratio + 30 * (1 - ratio))
        g = int(50 * ratio + 180 * (1 - ratio))
        b = int(50)
        return f"background-color: rgba({r}, {g}, {b}, 0.25); font-weight: bold;"

    st.dataframe(
        df_lateral.style.map(style_score, subset=['Score_Final']),
        height=540,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ranking_Final": st.column_config.NumberColumn("Rank", format="#%d"),
            "comuna": st.column_config.TextColumn("Comuna"),
            "Score_Final": st.column_config.NumberColumn("Score", format="%.1f pts"),
            "toneladas recolectadas": st.column_config.NumberColumn("Ton", format="%.0f t")
        }
    )
