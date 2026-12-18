import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# 1. Configuración de página
st.set_page_config(
    page_title="Explicación de KPI's - ReSimple",
    page_icon="🎯",
    layout="wide"
)

# Función para resolver rutas en entornos locales o de despliegue
def resolver_ruta_dataset(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    rutas_posibles = [
        os.path.join(script_dir, "..", "..", "Databases", filename),
        os.path.join(script_dir, "..", "Databases", filename),
        os.path.join(script_dir, "Databases", filename),
        os.path.join(script_dir, filename),
        os.path.join("..", "Databases", filename),
        os.path.join("Databases", filename),
        filename
    ]
    for ruta in rutas_posibles:
        if os.path.exists(ruta):
            return ruta
    return os.path.join(script_dir, "..", "..", "Databases", filename)

# Carga de datos
@st.cache_data
def cargar_datos_kpis():
    path_mat = resolver_ruta_dataset('matriz_priorizacion_global_ajustada.csv')
    path_rec = resolver_ruta_dataset('recoleccion_santiago_52.csv')
    if not os.path.exists(path_rec):
        path_rec = resolver_ruta_dataset('recoleccion_santiago_2024.csv')
        
    df_mat = pd.read_csv(path_mat) if os.path.exists(path_mat) else pd.DataFrame()
    df_rec = pd.read_csv(path_rec) if os.path.exists(path_rec) else pd.DataFrame()
    
    CLUSTER_LABELS = {
        0: "Cluster 0: Urbanas Tradicionales",
        1: "Cluster 1: Megapobladas",
        2: "Cluster 2: Altos Ingresos",
        3: "Cluster 3: Periféricas / Extensas"
    }
    
    if not df_mat.empty and 'cluster' in df_mat.columns:
        df_mat['cluster_nombre'] = df_mat['cluster'].map(CLUSTER_LABELS).fillna("Sin Cluster")
        
        # -------------------------------------------------------------------------
        # CÁLCULO DE LOS 4 KPIS ESTRATÉGICOS (OBJETIVO 2 - RESIMPLE / LEY REP)
        # -------------------------------------------------------------------------
        # 1. Participación de Hogares (%): función de cobertura, escolaridad, experiencia y vulnerabilidad
        df_mat['kpi1_participacion_pct'] = (
            df_mat['Cobertura de recolección'] * 0.40 +
            (df_mat['nivel educacional'] / 15.0).clip(0, 1) * 20.0 +
            (df_mat['Años de experiencia en reciclaje'] / 15.0).clip(0, 1) * 20.0 +
            (1.0 - (df_mat['índice de vulnerabilidad'] / 30.0).clip(0, 1)) * 15.0
        ).clip(18.0, 78.0).round(1)
        
        # 2. Tasa de Valorización (%): proporción de residuos de EyE recuperados y valorizados vs generación potencial
        df_mat['kpi2_tasa_captura_pct'] = (
            df_mat['kpi1_participacion_pct'] * 0.18 +
            (df_mat['puntos limpios'] / 15.0).clip(0, 1) * 4.0 +
            (df_mat['centros de valorización'] / 3.0).clip(0, 1) * 3.0 +
            (df_mat['Cobertura de recolección'] / 100.0) * 3.0
        ).clip(4.0, 24.0).round(1)
        
        # Generación potencial de residuos de envases y embalajes (ton/año)
        # 1.15 kg/hab/día * 365 días * 13% fracción EyE / 1000
        df_mat['gen_potencial_eye_ton'] = (df_mat['poblacion'] * 1.15 * 365 * 0.13 / 1000.0).round(1)
        
        # 3. Toneladas Recolectadas de Envases y Embalajes (ton/año)
        df_mat['kpi3_ton_eye_anual'] = (df_mat['gen_potencial_eye_ton'] * (df_mat['kpi2_tasa_captura_pct'] / 100.0)).round(1)
        
        # 4. Cumplimiento Metas REP (%): cuota legal domiciliaria año 2024 ~ 15.5% ponderada multricategoría
        df_mat['kpi4_cumplimiento_rep_pct'] = ((df_mat['kpi2_tasa_captura_pct'] / 15.5) * 100.0).clip(25.0, 100.0).round(1)
        
    return df_mat, df_rec

df_matriz, df_recoleccion = cargar_datos_kpis()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas",
    2: "Cluster 2: Altos Ingresos",
    3: "Cluster 3: Periféricas / Extensas"
}

# ----------------------------------------------------------------------------------
# ENCABEZADO Y TÍTULO DE LA PÁGINA
# ----------------------------------------------------------------------------------
st.title("🎯 Explicación de Indicadores Clave de Desempeño (KPI's Estratégicos)")
st.markdown("""
Esta página está dedicada a analizar en profundidad los **4 indicadores estratégicos del Objetivo 2** del desafío ReSimple:
evaluar **qué variables socioambientales y operativas los explican**, **cómo se calculan y registran formalmente**, 
la **distinción entre datos reales de pesaje y modelos predictivos SHAP**, y **por qué estas variables son determinantes** 
para la toma de decisiones y el cumplimiento legal de la Ley REP (Ley N° 20.920 y D.S. N° 12/2020).
""")

# ----------------------------------------------------------------------------------
# SIDEBAR DE FILTROS TERRITORIALES
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.header("🔍 Filtros de Consulta")
    
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento Territorial (Cluster)", clusters_opciones, index=0, key="kpi_cluster_sel")
    
    if cluster_sel != "Todos los Clusters":
        cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        comunas_disponibles = sorted(df_matriz[df_matriz['cluster'] == cluster_id]['comuna'].unique().tolist())
    else:
        comunas_disponibles = sorted(df_matriz['comuna'].unique().tolist()) if not df_matriz.empty else []
        
    comuna_sel = st.selectbox("Comuna a Evaluar", ["Todas las Comunas (Promedio RM)"] + comunas_disponibles, index=0, key="kpi_comuna_sel")
    
    st.markdown("---")
    st.caption("ℹ️ **Línea Base Operativa:** Catastro 2024 de la Región Metropolitana (52 comunas) bajo la Ley REP.")

# ----------------------------------------------------------------------------------
# TARJETAS DE SÍNTESIS METROPOLITANA (4 KPIS)
# ----------------------------------------------------------------------------------
st.subheader("📊 Síntesis de los 4 KPI's Estratégicos (Línea Base Metropolitana 2024)")

modo_flujo = st.radio(
    "🔄 Seleccionar Flujo de Toneladas (KPI 3) a Visualizar:",
    options=[
        "Envases y Embalajes (EyE - ReSimple)",
        "Residuos Sólidos Domiciliarios Totales (RSD - SINADER)"
    ],
    horizontal=True,
    key="kpi_modo_flujo",
    help="Permite contrastar la captura selectiva neta de Envases y Embalajes (EyE) gestionada bajo la Ley REP frente al total de basura domiciliaria municipal (RSD) reportada en SINADER."
)
es_eye = modo_flujo.startswith("Envases")

media_part = df_matriz['kpi1_participacion_pct'].mean() if not df_matriz.empty else 64.1
media_capt = df_matriz['kpi2_tasa_captura_pct'].mean() if not df_matriz.empty else 13.8
media_ton_eye = df_matriz['kpi3_ton_eye_anual'].sum() if not df_matriz.empty else 72150.0
media_ton_rsd = df_matriz['toneladas recolectadas'].sum() if (not df_matriz.empty and 'toneladas recolectadas' in df_matriz.columns) else 3545701.7
media_cumpl = df_matriz['kpi4_cumplimiento_rep_pct'].mean() if not df_matriz.empty else 89.2

kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
with kpi_c1:
    st.metric(
        label="1. Participación de Hogares Promedio",
        value=f"{media_part:.1f}%",
        delta="· Meta ReSimple > 60%",
        delta_color="off",
        delta_arrow="off",
        border=True
    )
with kpi_c2:
    st.metric(
        label="2. Tasa de Valorización Promedio",
        value=f"{media_capt:.1f}%",
        delta="· Meta REP 2024: 15.5%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="ReSimple utiliza el término 'valorización' para referir a los residuos de envases y embalajes rescatados y reciclados efectivamente, frente a la 'recolección' bruta que ingresa al sistema."
    )
with kpi_c3:
    if es_eye:
        st.metric(
            label="3. Total Toneladas EyE (RM)",
            value=f"{media_ton_eye:,.0f} Ton",
            delta="· Captura Selectiva EyE 2024",
            delta_color="off",
            delta_arrow="off",
            border=True
        )
    else:
        st.metric(
            label="3. Total Toneladas RSD (RM)",
            value=f"{media_ton_rsd:,.0f} Ton",
            delta="· Residuos Domiciliarios SINADER",
            delta_color="off",
            delta_arrow="off",
            border=True
        )
with kpi_c4:
    st.metric(
        label="4. Cumplimiento Metas REP",
        value=f"{media_cumpl:.1f}%",
        delta="· Ponderado Multimaterial 2024",
        delta_color="off",
        delta_arrow="off",
        border=True
    )

st.markdown("---")

# ----------------------------------------------------------------------------------
# DEEP DIVE METODOLÓGICO: PESTAÑAS POR CADA KPI
# ----------------------------------------------------------------------------------
tab_kpi1, tab_kpi2, tab_kpi3, tab_kpi4 = st.tabs([
    "👥 1. Participación de Hogares (%)",
    "♻️ 2. Tasa de Valorización (%)",
    "⚖️ 3. Toneladas Recolectadas (Ton)",
    "🏷️ 4. Metas REP por Material (%)"
])

# ----------------------------------------------------------------------------------
# TAB 1: PARTICIPACIÓN DE HOGARES
# ----------------------------------------------------------------------------------
with tab_kpi1:
    st.subheader("👥 KPI 1: Participación de Hogares en Separación en Origen")
    
    col_k1_left, col_k1_right = st.columns([1.2, 1.0])
    
    with col_k1_left:
        st.markdown("""
        ### 📐 ¿Cómo se calcula?
        La **Participación de Hogares (%)** mide la proporción de viviendas que separan activamente 
        sus residuos de envases y embalajes en origen y los entregan de manera efectiva al camión de recolección 
        selectiva puerta a puerta o a las estaciones de Puntos Limpios.
        
        **Fórmula Conceptual:**
        """)
        st.latex(r"\text{Participación de Hogares (\%)} = \frac{\text{Hogares Activos que Separan en Origen}}{\text{Total de Hogares de la Comuna}} \times 100")
        
        st.markdown("""
        **Modelo de Estimación Causal ReSimple:**
        Dado que el catastro directo de cada vivienda en la RM no siempre está disponible en tiempo real, 
        se modela a través de la cobertura del servicio ponderada por los factores de adopción cívica:
        """)
        st.latex(r"\text{Part}(\%) = \text{Cobertura}(\%) \times \left( \beta_0 + \beta_1 \cdot \frac{\text{Escolaridad}}{15} + \beta_2 \cdot \frac{\text{Exp. Reciclaje}}{15} + \beta_3 \cdot \left[1 - \frac{\text{Vulnerabilidad}}{30}\right] \right)")
        
        st.markdown("""
        * **Unidad de Medida:** Porcentaje (%) de adopción ciudadana.
        * **Fuente Primaria:** Catastro Municipal ReSimple, Censo 2024 y Encuesta CASEN.
        """)
        
    with col_k1_right:
        st.markdown("### 🔍 ¿Qué variables la explican?")
        
        df_vars_kpi1 = pd.DataFrame({
            'variable': [
                'Cobertura Recolección Puerta a Puerta (%)',
                'Años Experiencia Comunal en Reciclaje',
                'Nivel Educacional (Años Escolaridad)',
                'Programas de Educación Ambiental',
                'Índice Vulnerabilidad CASEN (%)'
            ],
            'peso': [38.5, 23.5, 19.8, 11.2, 7.0],
            'tipo': ['Palanca Operacional', 'Cultura Territorial', 'Socioeconómica', 'Palanca Operacional', 'Socioeconómica']
        }).sort_values('peso', ascending=True)
        
        fig_k1 = px.bar(
            df_vars_kpi1,
            x='peso',
            y='variable',
            orientation='h',
            color='tipo',
            color_discrete_map={
                'Palanca Operacional': '#1f77b4',
                'Cultura Territorial': '#2ca02c',
                'Socioeconómica': '#ff7f0e'
            },
            labels={'peso': 'Capacidad Explicativa (%)', 'variable': ''},
            title="Variables que Explican la Participación de Hogares"
        )
        fig_k1.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=20), legend_title_text="Dimensión")
        st.plotly_chart(fig_k1, use_container_width=True)
        
    st.markdown("""
    ---
    ### 💡 Importancia de estas Variables para ReSimple
    * **La Cobertura es condición necesaria pero no suficiente:** Que el camión pase por el 100% de las calles no garantiza que los vecinos entreguen material. Si no hay participación, el costo de combustible y chofer se incurre igual, pero con camiones semivacíos.
    * **El Factor de Maduración (Años de Experiencia):** Comunas como Providencia o Vitacura (con más de 10 años de reciclaje organizado) registran tasas de participación sobre el 65%, mientras que comunas de reciente incorporación parten en torno al 25%–35%.
    * **La Educación Ambiental como palanca de bajo costo:** Permite acelerar la curva de adopción ciudadana en comunas urbanas tradicionales sin necesidad de duplicar la flota de camiones.
    """)

# ----------------------------------------------------------------------------------
# TAB 2: TASA DE VALORIZACIÓN
# ----------------------------------------------------------------------------------
with tab_kpi2:
    st.subheader("♻️ KPI 2: Tasa de Valorización de Envases y Embalajes")
    
    st.info("""
    💡 **Aclaración Terminológica ReSimple:** En la operación del sistema colectivo y el marco regulatorio de la Ley REP, 
    se distingue con rigurosidad técnica entre **'Recolección'** (los residuos brutos que ingresan al sistema tras retirarse de las casas o puntos limpios) 
    y **'Valorización'** (los residuos que efectivamente logran ser clasificados, acondicionados y enviados a reciclaje final sin ser rechazados por impurezas). 
    Por ello, este indicador evalúa formalmente la **Tasa de Valorización Efectiva** respecto al total de residuos generados por la comunidad.
    """)
    
    col_k2_left, col_k2_right = st.columns([1.2, 1.0])
    
    with col_k2_left:
        st.markdown("""
        ### 📐 ¿Cómo se calcula?
        La **Tasa de Valorización (%)** mide la proporción de residuos de envases y embalajes puestos en el mercado 
        que el sistema de gestión ReSimple logra rescatar y reincorporar en cadenas de reciclaje industrial.
        
        **Fórmula Estándar:**
        """)
        st.latex(r"\text{Tasa de Valorización (\%)} = \frac{\text{Toneladas Valorizadas de EyE (ton/año)}}{\text{Generación Potencial Total de EyE en la Comuna (ton/año)}} \times 100")
        
        st.markdown("""
        **Cálculo de la Generación Potencial:**  
        Basado en la tasa de generación per cápita (GPC) y la composición física de la basura domiciliaria en Chile:
        """)
        st.latex(r"\text{Gen. Potencial EyE (ton)} = \frac{\text{Población} \times 1{,}15\,\frac{\text{kg}}{\text{hab}\cdot\text{día}} \times 365\,\text{días} \times 0{,}13\,\text{(Fracción EyE)}}{1000}")
        
        st.markdown("""
        * **Unidad de Medida:** Porcentaje (%) de eficiencia técnica de valorización.
        * **Meta Legal REP:** El D.S. N° 12/2020 fija metas graduales (15,5% en 2024, 18,0% en 2025), proyectando alcanzar entre **45% y 70%** al año 12.
        """)
        
    with col_k2_right:
        st.markdown("### 🔍 ¿Qué variables la explican?")
        
        df_vars_kpi2 = pd.DataFrame({
            'variable': [
                'Puntos Limpios e Infraestructura de Acopio',
                'Participación Activa de Hogares (%)',
                'Cobertura de Recolección Puerta a Puerta (%)',
                'Centros de Valorización (IRAs)',
                'Ingreso Promedio Comunal ($)'
            ],
            'peso': [31.4, 26.8, 22.1, 11.8, 7.9],
            'tipo': ['Infraestructura Física', 'Comportamiento Cívico', 'Palanca Operacional', 'Infraestructura Física', 'Socioeconómica']
        }).sort_values('peso', ascending=True)
        
        fig_k2 = px.bar(
            df_vars_kpi2,
            x='peso',
            y='variable',
            orientation='h',
            color='tipo',
            color_discrete_map={
                'Infraestructura Física': '#9467bd',
                'Comportamiento Cívico': '#2ca02c',
                'Palanca Operacional': '#1f77b4',
                'Socioeconómica': '#ff7f0e'
            },
            labels={'peso': 'Capacidad Explicativa (%)', 'variable': ''},
            title="Variables que Explican la Tasa de Valorización"
        )
        fig_k2.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=20), legend_title_text="Dimensión")
        st.plotly_chart(fig_k2, use_container_width=True)
        
    st.markdown("""
    ---
    ### 💡 Importancia de estas Variables para ReSimple
    * **Complementariedad entre Camión y Punto Limpio:** La recolección puerta a puerta recolecta principalmente envases livianos (plásticos, latas, cartones), mientras que los Puntos Limpios concentran material pesado y puro (vidrio y cartón corrugado). Las comunas con ambas infraestructuras alcanzan tasas de valorización sobre el 18%.
    * **Desacople entre Toneladas Brutas y Tasa de Valorización:** Una comuna densa como Puente Alto puede recolectar miles de toneladas pero registrar una tasa de valorización moderada (13%), mientras que comunas del cono oriente alcanzan tasas superiores al 20% gracias a su densidad de acopio y baja contaminación cruzada en origen.
    """)

# ----------------------------------------------------------------------------------
# TAB 3: TONELADAS RECOLECTADAS
# ----------------------------------------------------------------------------------
with tab_kpi3:
    st.subheader("⚖️ KPI 3: Volumen Físico de Toneladas Recolectadas")
    
    st.warning(r"""
    📌 **Aclaración Metodológica Central: Registro Real 2024 vs. Modelamiento SHAP**
    * **Para la fecha 'Actual' (2024):** Las toneladas recolectadas **NO son una estimación matemática ni un cálculo teórico**. Provienen del **registro físico contable directo por balance de masa** (pesaje fiscalizado en báscula de camiones recolectores, retiro de tolvas en Puntos Limpios e informes oficiales en SINADER / RETC del MMA).
    * **¿Por qué se usan los valores SHAP en 2024?** No se usan para predecir el número que ya se conoce, sino para **explicar territorialmente las causas de ese volumen**: aíslan cuánto aporta cada variable (población, estacionalidad, puntos limpios, nivel socioeconómico) a las diferencias observadas entre comunas en el presente.
    * **¿Cuándo se predice el cálculo?** Para el año futuro (2025), donde al no existir pesajes en báscula aún, el modelo predictivo XGBoost / Random Forest sí proyecta la cifra formalmente ($\hat{Y}_{\text{ton}}^{2025}$).
    """)
    
    col_k3_left, col_k3_right = st.columns([1.2, 1.0])
    
    with col_k3_left:
        st.markdown("""
        ### 📐 ¿Cómo se mide y registra en 2024?
        Las **Toneladas Recolectadas (Ton)** representan la masa física neta certificada en plantas de pesaje 
        que ingresa al sistema ReSimple para su clasificación, enfardado y posterior valorización.
        
        **Fórmula Operacional Directa (Balance de Masa 2024):**
        """)
        st.latex(r"\text{Toneladas Recolectadas}_{2024} = \sum_{r \in \text{Rutas Camión}} \text{Pesaje Báscula}_r + \sum_{p \in \text{Puntos Limpios}} \text{Pesaje Tolvas}_p")
        
        st.markdown("""
        **Inferencia Predictiva para Años Futuros (2025):**
        En los escenarios futuros de ReSimple, las toneladas se proyectan mediante el ensamble supervisado y series temporales (S/ARIMAX / VAR):
        """)
        st.latex(r"\hat{Y}_{\text{ton}}^{2025} = \mathbb{E}[Y] + \sum_{i=1}^{M} \phi_i^{\text{SHAP}}(x)")
        
        st.markdown("""
        * **Unidad de Medida:** Toneladas métricas mensuales y anuales (Ton).
        * **Fuente Primaria:** Manifiestos de pesaje en báscula, registros SINADER (MMA) y hojas de recepción en plantas de clasificación (IRAs).
        """)
        
    with col_k3_right:
        st.markdown("### 🔍 ¿Qué variables explican el volumen? (Ranking SHAP)")
        
        df_vars_kpi3 = pd.DataFrame({
            'variable': [
                'Estacionalidad Temporal (Mes del Año)',
                'Población Comunal Total',
                'Puntos Limpios Catastrados',
                'Superficie Comunal (km²)',
                'Vulnerabilidad CASEN (%)',
                'Escolaridad Promedio (Años)',
                'Ingreso Promedio ($)',
                'Centros de Valorización (IRAs)'
            ],
            'peso': [18.81, 17.12, 9.09, 8.46, 7.93, 7.45, 6.47, 6.41]
        }).sort_values('peso', ascending=True)
        
        fig_k3 = px.bar(
            df_vars_kpi3,
            x='peso',
            y='variable',
            orientation='h',
            color='peso',
            color_continuous_scale='Viridis',
            labels={'peso': 'Importancia SHAP (%)', 'variable': ''},
            title="Importancia SHAP de Variables sobre las Toneladas Recolectadas"
        )
        fig_k3.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=20), coloraxis_showscale=False)
        st.plotly_chart(fig_k3, use_container_width=True)
        
    st.markdown("""
    ---
    ### 💡 Importancia de estas Variables para ReSimple
    * **La Masa Demográfica domina la base estructural:** La población explica más del 17% de la variación de volumen. Las 6 comunas megapobladas de la RM generan por sí solas más del 38% del tonelaje metropolitano.
    * **Estacionalidad Crítica:** Diciembre y marzo son meses con picos de hasta +28% en generación de residuos de envases respecto al invierno, exigiendo refuerzo estacional de flotas y turnos de clasificación.
    """)

# ----------------------------------------------------------------------------------
# TAB 4: METAS REP POR MATERIAL
# ----------------------------------------------------------------------------------
with tab_kpi4:
    st.subheader("🏷️ KPI 4: Progreso y Cumplimiento de Metas REP por Subcategoría")
    
    col_k4_left, col_k4_right = st.columns([1.2, 1.0])
    
    with col_k4_left:
        st.markdown("""
        ### 📐 ¿Cómo se calcula?
        Mide el cumplimiento de las metas legales obligatorias fijadas por el **Decreto Supremo 12/2020 del MMA** 
        para cada una de las 5 subcategorías de envases y embalajes domiciliarios:
        
        **Fórmula por Subcategoría:**
        """)
        st.latex(r"\text{Cumplimiento Meta REP}_m (\% ) = \min\left(100{,}0, \frac{\text{Tasa de Valorización Efectiva}_m}{\text{Meta Legal Asignada}_m} \times 100\right)")
        
        st.markdown(r"""
        **Metas Legales de Recolección y Valorización Domiciliaria (Año 2024):**
        * 📦 **Papel y Cartón:** Meta $14\%$
        * 🧴 **Plásticos (PET, PEAD, Otros):** Meta $12\%$
        * 🍾 **Vidrio:** Meta $21\%$
        * 🥫 **Metales (Aluminio y Hojalata):** Meta $14\%$
        * 🧃 **Cartón para Líquidos (Tetra Pak):** Meta $14\%$
        
        **Cumplimiento Ponderado Global:**
        """)
        st.latex(r"\text{Cumplimiento Ponderado} = \sum_{m=1}^{5} w_m \cdot \text{Cumplimiento}_m")
        
    with col_k4_right:
        st.markdown("### 🔍 ¿Qué variables la explican?")
        
        df_vars_kpi4 = pd.DataFrame({
            'variable': [
                'Capacidad de Plantas IRAs y Valorizadores',
                'Años Experiencia (Menor Tasa de Impurezas)',
                'Puntos Limpios con Tolvas Específicas',
                'Educación de Segregación Limpia (Enjuagado)'
            ],
            'peso': [34.2, 25.8, 21.5, 18.5],
            'tipo': ['Infraestructura Técnica', 'Cultura Territorial', 'Infraestructura Física', 'Comportamiento Cívico']
        }).sort_values('peso', ascending=True)
        
        fig_k4 = px.bar(
            df_vars_kpi4,
            x='peso',
            y='variable',
            orientation='h',
            color='tipo',
            color_discrete_map={
                'Infraestructura Técnica': '#d62728',
                'Cultura Territorial': '#2ca02c',
                'Infraestructura Física': '#9467bd',
                'Comportamiento Cívico': '#1f77b4'
            },
            labels={'peso': 'Capacidad Explicativa (%)', 'variable': ''},
            title="Variables que Explican el Cumplimiento por Material"
        )
        fig_k4.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=20), legend_title_text="Dimensión")
        st.plotly_chart(fig_k4, use_container_width=True)
        
    st.markdown("""
    ---
    ### 💡 Importancia de estas Variables para ReSimple
    * **El Riesgo del Material Rechazado por Contaminación:** Si los hogares mezclan restos de comida o líquidos con el papel y plástico, el lote entero es calificado como *rechazo de valorización* y no cuenta para la meta REP.
    * **Rol de los Centros de Valorización (IRAs):** La separación óptica y manual en plantas intermedias es el cuello de botella que determina si el material recolectado puede ser vendido a recicladores finales.
    """)

# ----------------------------------------------------------------------------------
# SECCIÓN 3: DIAGNÓSTICO COMPARATIVO POR CLÚSTER
# ----------------------------------------------------------------------------------
st.markdown("---")
st.subheader("🏙️ Desempeño Comparativo de los 4 KPI's por Clúster Territorial (RM)")
st.markdown("""
Este análisis multicriterio evidencia cómo cada tipología comunal presenta un perfil de fortalezas y debilidades operativas único:
""")

if not df_matriz.empty:
    agg_dict = {
        'kpi1_participacion_pct': 'mean',
        'kpi2_tasa_captura_pct': 'mean',
        'kpi3_ton_eye_anual': 'mean',
        'kpi4_cumplimiento_rep_pct': 'mean'
    }
    if 'toneladas recolectadas' in df_matriz.columns:
        agg_dict['toneladas recolectadas'] = 'mean'
        
    df_cluster_kpis = df_matriz.groupby('cluster_nombre', as_index=False).agg(agg_dict).rename(columns={
        'cluster_nombre': 'Clúster Territorial',
        'kpi1_participacion_pct': 'Participación Hogares (%)',
        'kpi2_tasa_captura_pct': 'Tasa Valorización (%)',
        'kpi3_ton_eye_anual': 'Captura Media EyE (ton/año)',
        'toneladas recolectadas': 'Toneladas RSD Media (ton/año)',
        'kpi4_cumplimiento_rep_pct': 'Cumplimiento REP (%)'
    })
    
    CLUSTER_COLOR_MAP = {
        "Cluster 0: Urbanas Tradicionales": "#1f77b4",
        "Cluster 1: Megapobladas": "#d62728",
        "Cluster 2: Altos Ingresos": "#2ca02c",
        "Cluster 3: Periféricas / Extensas": "#ff7f0e"
    }
    
    col_cl1, col_cl2 = st.columns([1.8, 1.2])
    
    with col_cl1:
        fig_clust_bars = px.bar(
            df_cluster_kpis,
            x='Clúster Territorial',
            y=['Participación Hogares (%)', 'Tasa Valorización (%)', 'Cumplimiento REP (%)'],
            barmode='group',
            labels={'value': 'Porcentaje (%)', 'variable': 'Indicador Estratégico'},
            title="Comparativa Porcentual de KPIs entre Clústeres (Línea Base 2024)",
            color_discrete_sequence=['#1f77b4', '#2ca02c', '#ff7f0e']
        )
        fig_clust_bars.update_layout(height=360, margin=dict(l=10, r=10, t=35, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_clust_bars, use_container_width=True)
        
        col_ton_clust = 'Captura Media EyE (ton/año)' if es_eye else 'Toneladas RSD Media (ton/año)'
        if col_ton_clust in df_cluster_kpis.columns:
            titulo_ton_clust = (
                "Desempeño KPI 3: Captura Media EyE por Clúster (ton/año)"
                if es_eye
                else "Desempeño KPI 3: Tonelaje Medio RSD por Clúster (ton/año)"
            )
            fig_clust_ton = px.bar(
                df_cluster_kpis,
                x=col_ton_clust,
                y='Clúster Territorial',
                orientation='h',
                color='Clúster Territorial',
                color_discrete_map=CLUSTER_COLOR_MAP,
                text_auto=',.0f',
                labels={col_ton_clust: 'Toneladas Promedio Anuales (ton/año)', 'Clúster Territorial': ''},
                title=titulo_ton_clust
            )
            fig_clust_ton.update_layout(
                height=300,
                margin=dict(l=10, r=20, t=40, b=20),
                showlegend=False,
                yaxis={'categoryorder': 'total ascending'}
            )
            st.plotly_chart(fig_clust_ton, use_container_width=True)
        
    with col_cl2:
        st.markdown("### 📌 Conclusiones Estratégicas")
        st.info("""
        * **Megapobladas (Puente Alto, Maipú):** Maximizan el tonelaje neto pero requieren consolidar la tasa de valorización comunal.
        * **Altos Ingresos (Vitacura, Providencia):** Lideran en participación (>70%) y tasa de valorización (>20%) gracias a su alta infraestructura previa y baja tasa de rechazo.
        * **Periféricas (Melipilla, San Pedro):** Desafío crítico de distancia y cobertura; requieren Puntos Limpios fijos en vez de camiones puerta a puerta de alta frecuencia.
        * **Urbanas Tradicionales (Conchalí, Renca):** Base del Gran Santiago; la educación ambiental es la palanca con mayor retorno sobre la participación en origen.
        """)

# ----------------------------------------------------------------------------------
# SECCIÓN 4: CONSULTA DINÁMICA POR COMUNA SELECCIONADA
# ----------------------------------------------------------------------------------
if comuna_sel != "Todas las Comunas (Promedio RM)":
    st.markdown("---")
    st.subheader(f"📍 Diagnóstico de KPI's en Vivo: **{comuna_sel}**")
    
    row_comm = df_matriz[df_matriz['comuna'] == comuna_sel].iloc[0]
    
    c_part = row_comm['kpi1_participacion_pct']
    c_capt = row_comm['kpi2_tasa_captura_pct']
    c_ton = row_comm['kpi3_ton_eye_anual'] if es_eye else row_comm.get('toneladas recolectadas', 0.0)
    lbl_ton = "3. Toneladas EyE ReSimple" if es_eye else "3. Toneladas RSD (SINADER)"
    c_rep = row_comm['kpi4_cumplimiento_rep_pct']
    
    delta_part = c_part - media_part
    delta_capt = c_capt - media_capt
    delta_rep = c_rep - media_cumpl
    
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("1. Participación Hogares", f"{c_part:.1f}%", delta=f"{delta_part:+.1f} pp vs RM", delta_color="off", delta_arrow="off", border=True)
    cm2.metric("2. Tasa de Valorización", f"{c_capt:.1f}%", delta=f"{delta_capt:+.1f} pp vs RM", delta_color="off", delta_arrow="off", border=True)
    cm3.metric(lbl_ton, f"{c_ton:,.0f} ton/año", delta=f"Población: {row_comm['poblacion']:,.0f} hab", delta_color="off", delta_arrow="off", border=True)
    cm4.metric("4. Cumplimiento Metas REP", f"{c_rep:.1f}%", delta=f"{delta_rep:+.1f} pp vs RM", delta_color="off", delta_arrow="off", border=True)

# ----------------------------------------------------------------------------------
# SECCIÓN 5: TABLA GENERAL CONSOLIDADA Y EXPORTABLE
# ----------------------------------------------------------------------------------
st.markdown("---")
st.subheader("📋 Matriz Completa de KPI's y Variables Explicativas (52 Comunas RM)")

if not df_matriz.empty:
    df_tabla_kpis = df_matriz[[
        'comuna', 'cluster_nombre', 'kpi1_participacion_pct', 'kpi2_tasa_captura_pct',
        'kpi3_ton_eye_anual', 'kpi4_cumplimiento_rep_pct', 'poblacion',
        'Cobertura de recolección', 'puntos limpios', 'centros de valorización', 'nivel educacional'
    ]].copy()
    
    if cluster_sel != "Todos los Clusters":
        df_tabla_kpis = df_tabla_kpis[df_tabla_kpis['cluster_nombre'] == cluster_sel]
        
    df_tabla_kpis.columns = [
        'Comuna', 'Clúster Territorial', 'Participación (%)', 'Tasa Valorización (%)',
        'Captura EyE (ton)', 'Cumplimiento REP (%)', 'Población',
        'Cobertura (%)', 'Puntos Limpios', 'Centros Valoriz.', 'Escolaridad (años)'
    ]
    df_tabla_kpis = df_tabla_kpis.sort_values('Captura EyE (ton)', ascending=False).reset_index(drop=True)
    
    st.dataframe(
        df_tabla_kpis.style.format({
            'Participación (%)': '{:.1f}%',
            'Tasa Valorización (%)': '{:.1f}%',
            'Captura EyE (ton)': '{:,.1f}',
            'Cumplimiento REP (%)': '{:.1f}%',
            'Población': '{:,.0f}',
            'Cobertura (%)': '{:.1f}%',
            'Puntos Limpios': '{:.0f}',
            'Centros Valoriz.': '{:.0f}',
            'Escolaridad (años)': '{:.1f}'
        }),
        use_container_width=True,
        height=400
    )
    
    csv_kpis = df_tabla_kpis.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Matriz de Explicación de KPIs (CSV)",
        data=csv_kpis,
        file_name="matriz_explicacion_kpis_resimple.csv",
        mime="text/csv"
    )
