import os
import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBRegressor

# 1. Configuración de página
try:
    st.set_page_config(
        page_title="Predicción 2025 ReSimple",
        page_icon="🔮",
        layout="wide"
    )
except Exception:
    pass

st.title("🔮 Proyección y Predicción del Año Siguiente (2025)")
st.markdown("""
Esta vista permite proyectar el volumen de recolección de residuos de envases y embalajes para los **12 meses del año 2025**, 
utilizando el algoritmo **XGBoost Regressor** entrenado con la serie histórica completa (2022 – 2024). 
Permite evaluar metas operacionales tanto a nivel metropolitano como para cada comuna y clúster territorial.
""")

# 2. Resolvedor de Rutas Inteligente (SQLite / CSV)
def resolver_ruta_bd(nombre):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre),
        os.path.join(script_dir, "..", "..", "Databases", nombre),
        os.path.join(script_dir, "..", "Databases", nombre),
        os.path.join(script_dir, "Databases", nombre),
        os.path.join(script_dir, nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        os.path.join(".", nombre),
        os.path.join("/workspace/artifacts", nombre),
        os.path.join("/workspace/scratch", nombre),
        nombre
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre)

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas / Alta Generación",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura",
    3: "Cluster 3: Periféricas / Extensa Superficie"
}

MESES_NOMBRES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}

@st.cache_data
def cargar_datos_prediccion(dataset_tipo):
    db_path = resolver_ruta_bd("resimple_operaciones.db")
    tabla_rec = "recoleccion_13" if "13" in dataset_tipo else "recoleccion_52"
    df_rec = None
    df_mat = None
    
    # Intento de lectura desde SQLite
    if os.path.exists(db_path) and os.path.getsize(db_path) > 0:
        try:
            conn = sqlite3.connect(db_path)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
            if tabla_rec in tables:
                df_rec = pd.read_sql(f"SELECT * FROM {tabla_rec}", conn)
            if 'matriz_priorizacion' in tables:
                df_mat = pd.read_sql("SELECT * FROM matriz_priorizacion", conn)
            conn.close()
        except Exception:
            pass
            
    # Fallback a archivos CSV
    if df_rec is None or df_rec.empty:
        archivo_csv = "recoleccion_santiago_13.csv" if "13" in dataset_tipo else "recoleccion_santiago_52.csv"
        p = resolver_ruta_bd(archivo_csv)
        if os.path.exists(p):
            df_rec = pd.read_csv(p)
        else:
            p_alt = resolver_ruta_bd("recoleccion_santiago_2024.csv")
            df_rec = pd.read_csv(p_alt) if os.path.exists(p_alt) else pd.DataFrame()

    if df_mat is None or df_mat.empty:
        p_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
        if not os.path.exists(p_mat):
            p_mat = resolver_ruta_bd("matriz_priorizacion_santiago_v2.csv")
        df_mat = pd.read_csv(p_mat) if os.path.exists(p_mat) else pd.DataFrame()

    # Normalizar columnas y mapear clústers
    if not df_rec.empty:
        ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
        cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
        if 'ruralidad_encoded' not in df_rec.columns and 'ruralidad' in df_rec.columns:
            df_rec['ruralidad_encoded'] = df_rec['ruralidad'].map(ruralidad_map).fillna(0)
        if 'certificacion_encoded' not in df_rec.columns and 'Certificación ambiental' in df_rec.columns:
            df_rec['certificacion_encoded'] = df_rec['Certificación ambiental'].map(cert_map).fillna(0)
            
        if not df_mat.empty and 'cluster' in df_mat.columns and 'comuna' in df_mat.columns:
            cl_map = dict(zip(df_mat['comuna'], df_mat['cluster']))
            if 'cluster' not in df_rec.columns:
                df_rec['cluster'] = df_rec['comuna'].map(cl_map).fillna(0).astype(int)
        elif 'cluster' not in df_rec.columns:
            df_rec['cluster'] = 0
            
        df_rec['cluster_nombre'] = df_rec['cluster'].map(CLUSTER_LABELS)
        
    return df_rec, df_mat

# 3. Sidebar: Filtros de Configuración
with st.sidebar:
    st.header("⚙️ Parámetros de Predicción 2025")
    
    # Filtro 1: Dataset de Comunas (13 vs 52)
    dataset_option = st.radio(
        "Seleccione Dataset Base:",
        ["52 Comunas (Metropolitano Extendido)", "13 Comunas (Benchmark 100% Real)"],
        index=0,
        key="pred2025_dataset"
    )
    
    df_rec, df_mat = cargar_datos_prediccion(dataset_option)
    
    if df_rec.empty:
        st.error("No se pudieron cargar los datos de recolección.")
        st.stop()
        
    # Filtro 2: Clúster
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento (Cluster)", clusters_opciones, index=0, key="pred2025_cluster")
    
    # Filtrar comunas disponibles según clúster
    df_filtrado_side = df_rec.copy()
    if cluster_sel != "Todos los Clusters":
        c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        df_filtrado_side = df_filtrado_side[df_filtrado_side['cluster'] == c_id]
        
    comunas_disponibles = sorted(df_filtrado_side['comuna'].unique().tolist())
    comunas_opciones = ["Todas las Comunas (Total Agregado)"] + comunas_disponibles
    comuna_sel = st.selectbox("Comuna a Consultar", comunas_opciones, index=0, key="pred2025_comuna")
    
    st.markdown("---")
    st.markdown("### 📈 Escenario de Crecimiento REP")
    factor_rep = st.slider(
        "Aceleración Metas REP 2025 (% adicional)",
        min_value=0.0,
        max_value=15.0,
        value=0.0,
        step=0.5,
        help="Ajuste fino opcional para simular un cumplimiento acelerado de las metas de recolección en 2025."
    )

# 4. Modelo de Inferencia Predictiva (XGBoost)
@st.cache_resource
def entrenar_modelo_xgboost(dataset_tipo):
    df_base, _ = cargar_datos_prediccion(dataset_tipo)
    
    feature_cols = [
        'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
        'puntos limpios', 'centros de valorización', 'mes'
    ]
    
    # Entrenar con todo el histórico disponible (2022, 2023, 2024)
    for col in feature_cols:
        if col not in df_base.columns:
            df_base[col] = 0.0
            
    X_train = df_base[feature_cols].copy().fillna(0)
    y_train = df_base['toneladas recolectadas'].copy().fillna(0)
    
    model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    return model, feature_cols

model_xgb, feat_cols = entrenar_modelo_xgboost(dataset_option)

# 5. Generación de la Proyección 2025 (Mes a Mes)
# Usar 2024 como año base estructural y proyectar para 2025
df_2024 = df_rec[df_rec['año'] == 2024].copy()
if df_2024.empty:
    df_2024 = df_rec.groupby(['comuna', 'mes'], as_index=False).first()

# Aplicar filtros de clúster y comuna
if cluster_sel != "Todos los Clusters":
    c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
    df_2024 = df_2024[df_2024['cluster'] == c_id]

if comuna_sel != "Todas las Comunas (Total Agregado)":
    df_2024 = df_2024[df_2024['comuna'] == comuna_sel]

# Crear plantilla de proyección 2025 para cada comuna y mes (1 a 12)
comunas_target = sorted(df_2024['comuna'].unique().tolist())
rows_2025 = []

for c in comunas_target:
    sub_c = df_2024[df_2024['comuna'] == c].copy()
    row_base = sub_c.iloc[0].copy()
    
    for m in range(1, 13):
        # Buscar registro del mes en 2024 si existe para conservar estacionalidad
        sub_m = sub_c[sub_c['mes'] == m]
        if not sub_m.empty:
            r = sub_m.iloc[0].copy()
        else:
            r = row_base.copy()
            r['mes'] = m
            
        r['año'] = 2025
        # Incrementar experiencia en reciclaje para el nuevo año
        r['Años de experiencia en reciclaje'] = r.get('Años de experiencia en reciclaje', 0) + 1
        rows_2025.append(r)

df_template_2025 = pd.DataFrame(rows_2025)

# Predicción mensual con XGBoost
for col in feat_cols:
    if col not in df_template_2025.columns:
        df_template_2025[col] = 0.0

X_pred_2025 = df_template_2025[feat_cols].copy().fillna(0)
pred_raw = model_xgb.predict(X_pred_2025)

# Aplicar factor de aceleración si se configuró
if factor_rep > 0:
    pred_raw = pred_raw * (1.0 + (factor_rep / 100.0))

df_template_2025['pred_ton_2025'] = np.clip(pred_raw, a_min=0, a_max=None)

# Agregación mensual comparativa (2024 Real vs 2025 Proyectado)
df_comp_monthly = pd.DataFrame({'mes': list(range(1, 13))})
df_comp_monthly['mes_nombre'] = df_comp_monthly['mes'].map(MESES_NOMBRES)

# Suma 2024
sum_2024 = df_2024.groupby('mes')['toneladas recolectadas'].sum().reset_index()
df_comp_monthly = pd.merge(df_comp_monthly, sum_2024.rename(columns={'toneladas recolectadas': 'real_ton_2024'}), on='mes', how='left').fillna(0)

# Suma 2025
sum_2025 = df_template_2025.groupby('mes')['pred_ton_2025'].sum().reset_index()
df_comp_monthly = pd.merge(df_comp_monthly, sum_2025, on='mes', how='left').fillna(0)

df_comp_monthly['diferencia_ton'] = df_comp_monthly['pred_ton_2025'] - df_comp_monthly['real_ton_2024']
df_comp_monthly['variacion_pct'] = np.where(df_comp_monthly['real_ton_2024'] > 0, 
                                            (df_comp_monthly['diferencia_ton'] / df_comp_monthly['real_ton_2024']) * 100.0, 
                                            0.0)

# 6. Tarjetas con Métricas Clave Superiores
total_2024 = df_comp_monthly['real_ton_2024'].sum()
total_2025 = df_comp_monthly['pred_ton_2025'].sum()
delta_total = total_2025 - total_2024
delta_pct = (delta_total / total_2024 * 100.0) if total_2024 > 0 else 0.0

promedio_mensual_2025 = total_2025 / 12.0

mes_pico_idx = df_comp_monthly['pred_ton_2025'].idxmax()
mes_pico_nombre = df_comp_monthly.loc[mes_pico_idx, 'mes_nombre']
mes_pico_ton = df_comp_monthly.loc[mes_pico_idx, 'pred_ton_2025']

titulo_alcance = comuna_sel if comuna_sel != "Todas las Comunas (Total Agregado)" else f"Total {len(comunas_target)} Comunas ({cluster_sel})"
st.subheader(f"📌 Indicadores Prospectivos 2025: **{titulo_alcance}**")

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    label="Proyección Total 2025",
    value=f"{total_2025:,.0f} ton",
    delta=f"{delta_total:+,.0f} ton ({delta_pct:+.1f}% vs 2024)",
    border=True
)
col2.metric(
    label="Promedio Mensual Estimado",
    value=f"{promedio_mensual_2025:,.1f} ton/mes",
    delta=f"Base: {total_2024/12:,.1f} ton (2024)",
    border=True
)
col3.metric(
    label="Mes de Máxima Demanda (Pico)",
    value=f"{mes_pico_nombre}",
    delta=f"{mes_pico_ton:,.0f} ton proyectadas",
    border=True
)
col4.metric(
    label="Tasa de Crecimiento REP Proyectada",
    value=f"{delta_pct:+.2f}%",
    delta="Crecimiento Interanual",
    border=True
)

st.markdown("---")

# 7. Gráfico de Línea con la Predicción 2025
st.subheader("📈 Trayectoria Mensual Proyectada (Enero – Diciembre 2025)")

fig = go.Figure()

# Traza Histórica 2024 (Referencia en Azul)
fig.add_trace(go.Scatter(
    x=df_comp_monthly['mes_nombre'],
    y=df_comp_monthly['real_ton_2024'],
    mode='lines+markers',
    name='Histórico Real 2024 (Base)',
    line=dict(color='#1f77b4', width=2.5, dash='dot'),
    marker=dict(size=7, symbol='circle')
))

# Traza Predicción 2025 (Destacada en Púrpura / Magenta)
fig.add_trace(go.Scatter(
    x=df_comp_monthly['mes_nombre'],
    y=df_comp_monthly['pred_ton_2025'],
    mode='lines+markers',
    name='Predicción XGBoost 2025',
    line=dict(color='#9467bd', width=3.5),
    marker=dict(size=9, symbol='diamond')
))

fig.update_layout(
    title=f"Curva de Recolección Proyectada: Año 2024 vs. Proyección 2025 ({titulo_alcance})",
    xaxis_title="Mes Calendario",
    yaxis_title="Toneladas Métricas (ton)",
    hovermode="x unified",
    template="plotly_white",
    height=480,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)

# 8. Tabla Detallada con Descarga CSV
st.subheader("📋 Tabla de Desglose Mensual Proyectado (Año 2025)")
st.markdown("Detalle comparativo mes a mes entre la recolección observada en 2024 y la proyección para 2025:")

df_export = df_comp_monthly[['mes', 'mes_nombre', 'real_ton_2024', 'pred_ton_2025', 'diferencia_ton', 'variacion_pct']].copy()
df_export.columns = ['Mes N°', 'Mes', 'Histórico 2024 (Ton)', 'Proyección 2025 (Ton)', 'Diferencia (Ton)', 'Variación (%)']

st.dataframe(df_export.style.format({
    'Histórico 2024 (Ton)': '{:,.1f}',
    'Proyección 2025 (Ton)': '{:,.1f}',
    'Diferencia (Ton)': '{:+,.1f}',
    'Variación (%)': '{:+.2f}%'
}), use_container_width=True)

csv_data = df_export.to_csv(index=False).encode('utf-8')
nombre_archivo = f"proyeccion_2025_{comuna_sel.lower().replace(' ', '_')}.csv"

st.download_button(
    label=f"📥 Descargar Proyección 2025 ({titulo_alcance}) en CSV",
    data=csv_data,
    file_name=nombre_archivo,
    mime="text/csv"
)
