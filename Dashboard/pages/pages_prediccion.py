import os
import sqlite3
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBRegressor

st.set_page_config(page_title="Predicción de Residuos 2024 (XGBoost)", layout="wide")

st.title("🔮 Predicción y Proyección de Residuos (Inferencia en Tiempo Real)")
st.markdown("""
Módulo de estimación de masa de residuos de envases y embalajes mediante el algoritmo **XGBoost Regressor**, 
entrenado con la serie histórica trianual y evaluado en el segundo semestre de prueba (**2024-2H**).
""")

# 1. Función de resolución de rutas
def resolver_ruta_bd(nombre):
    posibles = [
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        os.path.join(".", "Databases", nombre),
        os.path.join(".", nombre),
        os.path.join("/workspace/artifacts", nombre),
        os.path.join("/workspace/knowledge", nombre),
        nombre
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre)

# 2. Carga y Preparación de Datos (Soporte Híbrido SQLite con Fallback CSV)
@st.cache_data
def cargar_datos_prediccion(dataset_choice):
    table_name = "recoleccion_13" if "13" in dataset_choice else "recoleccion_52"
    file_name = "recoleccion_santiago_13.csv" if "13" in dataset_choice else "recoleccion_santiago_52.csv"
    
    db_path = resolver_ruta_bd("resimple_operaciones.db")
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            conn.close()
        except Exception:
            df = pd.read_csv(resolver_ruta_bd(file_name))
    else:
        df = pd.read_csv(resolver_ruta_bd(file_name))
        
    ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
    cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
    
    df['ruralidad_encoded'] = df['ruralidad'].map(ruralidad_map).fillna(0)
    df['certificacion_encoded'] = df['Certificación ambiental'].map(cert_map).fillna(0)
    return df

# Paleta de colores distintiva por año
COLOR_ANOS = {
    2022: '#2ca02c',   # Verde
    2023: '#ff7f0e',   # Naranja
    2024: '#1f77b4',   # Azul
    2025: '#9467bd',
    '2022': '#2ca02c',
    '2023': '#ff7f0e',
    '2024': '#1f77b4',
    '2025': '#9467bd'
}

MESES_NOMBRES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}

# 3. Entrenamiento del Modelo XGBoost en Caché
@st.cache_resource
def entrenar_modelo_xgboost(dataset_choice):
    df = cargar_datos_prediccion(dataset_choice)
    
    feature_cols = [
        'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
        'puntos limpios', 'centros de valorización', 'mes', 'año'
    ]
    
    eval_year = int(df['año'].max())
    train_mask = (df['año'] < eval_year) | ((df['año'] == eval_year) & (df['mes'] <= 6))
    df_train = df[train_mask]
    
    X_train = df_train[feature_cols]
    y_train = df_train['toneladas recolectadas']
    
    model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    return model, feature_cols, eval_year

# 4. Barra Lateral de Configuración
st.sidebar.header("⚙️ Configuración del Modelo")
dataset_option = st.sidebar.radio(
    "Seleccione Dataset de Evaluación:",
    ["13 Comunas (Benchmark 100% Real)", "52 Comunas (Metropolitano Extendido)"]
)

df_current = cargar_datos_prediccion(dataset_option)
model_xgb, feature_cols, eval_year = entrenar_modelo_xgboost(dataset_option)

comunas_disponibles = ["Todas las Comunas (Total RM)"] + sorted(df_current['comuna'].unique().tolist())
comuna_sel = st.sidebar.selectbox("Seleccione Comuna a Consultar:", comunas_disponibles)

# ==============================================================================
# 5. SECCIÓN 1: SERIE TEMPORAL HISTÓRICA (2022 – 2024) CON COLORES DIFERENCIADOS
# ==============================================================================
st.subheader("📅 Serie Temporal Histórica (2022 – 2024)")
st.markdown("""
Visualización de la recolección mes a mes a lo largo de los 3 años históricos observados, 
destacando cada año con un color específico para facilitar la comparación interanual.
""")

# Selector de Orientación de los 3 Años: Horizontal vs Vertical
col_orient, _ = st.columns([2, 1])
with col_orient:
    orientacion_hist = st.radio(
        "Orientación de la Serie Histórica:",
        ["↔️ Horizontal (Serie Continua 2022 – 2024)", "↕️ Vertical (3 Gráficos Anuales Comparativos)"],
        horizontal=True,
        key="orientacion_hist_pred"
    )

# Filtrar datos históricos
if comuna_sel == "Todas las Comunas (Total RM)":
    df_ts_hist = df_current.groupby(['año', 'mes'], as_index=False)['toneladas recolectadas'].sum()
else:
    df_ts_hist = df_current[df_current['comuna'] == comuna_sel].groupby(['año', 'mes'], as_index=False)['toneladas recolectadas'].sum()

df_ts_hist = df_ts_hist.sort_values(['año', 'mes']).reset_index(drop=True)
df_ts_hist['año'] = df_ts_hist['año'].astype(int)
df_ts_hist['mes'] = df_ts_hist['mes'].astype(int)
df_ts_hist['mes_nombre'] = df_ts_hist['mes'].map(MESES_NOMBRES)
df_ts_hist['Periodo'] = df_ts_hist['año'].astype(str) + '-' + df_ts_hist['mes'].astype(str).str.zfill(2)

if orientacion_hist == "↔️ Horizontal (Serie Continua 2022 – 2024)":
    # Mismo estilo de presentación que la página de performance
    fig_hist = go.Figure()
    
    # Línea tenue conectora entre todos los meses de la serie
    fig_hist.add_trace(go.Scatter(
        x=df_ts_hist['Periodo'],
        y=df_ts_hist['toneladas recolectadas'],
        mode='lines',
        line=dict(color='rgba(180, 180, 180, 0.45)', width=2, dash='dot'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Trazos independientes con color distintivo por cada año
    for y in sorted(df_ts_hist['año'].unique()):
        sub_y = df_ts_hist[df_ts_hist['año'] == y]
        color_y = COLOR_ANOS.get(y, '#1f77b4')
        fig_hist.add_trace(go.Scatter(
            x=sub_y['Periodo'],
            y=sub_y['toneladas recolectadas'],
            mode='lines+markers',
            name=f"Año {y}",
            line=dict(color=color_y, width=3.5),
            marker=dict(size=8, color=color_y),
            hovertemplate=f"<b>Año {y}</b><br>Período: %{{x}}<br>Captura: %{{y:,.1f}} ton<extra></extra>"
        ))
        
    fig_hist.update_layout(
        title=f"Evolución Histórica de Recolección (2022 – 2024) - {comuna_sel}",
        xaxis_title="Período Calendario (Año-Mes)",
        yaxis_title="Toneladas Recolectadas",
        hovermode="x unified",
        template="plotly_white",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

else:
    # ↕️ Disposición Vertical: 3 gráficos apilados verticalmente con su respectivo color
    for y in sorted(df_ts_hist['año'].unique()):
        sub_y = df_ts_hist[df_ts_hist['año'] == y].sort_values('mes')
        color_y = COLOR_ANOS.get(y, '#1f77b4')
        
        fig_sub = go.Figure()
        fig_sub.add_trace(go.Scatter(
            x=sub_y['mes_nombre'],
            y=sub_y['toneladas recolectadas'],
            mode='lines+markers',
            name=f"Año {y}",
            line=dict(color=color_y, width=3.5),
            marker=dict(size=8, color=color_y),
            hovertemplate=f"<b>Año {y}</b><br>Mes: %{{x}}<br>Captura: %{{y:,.1f}} ton<extra></extra>"
        ))
        
        fig_sub.update_layout(
            title=f"📅 Captura Mensual Año {y} - {comuna_sel}",
            xaxis_title="Mes Calendario",
            yaxis_title="Toneladas Métricas",
            template="plotly_white",
            hovermode="x unified",
            height=290,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_sub, use_container_width=True)

st.divider()

# ==============================================================================
# 6. SECCIÓN 2: INFERENCIA Y EVALUACIÓN EN PERÍODO TEST (2024-2H)
# ==============================================================================
st.subheader(f"🔮 Inferencia y Evaluación en Período Test (Segundo Semestre {eval_year})")
st.markdown(f"""
Evaluación del modelo XGBoost sobre el **segundo semestre de {eval_year} (Julio a Diciembre)**, comparando el 
volumen empírico observado con la predicción del algoritmo entrenado con los datos previos.
""")

# Preparación de datos de 2024 para inferencia
if comuna_sel == "Todas las Comunas (Total RM)":
    # Predicciones a nivel de cada comuna y agregadas a nivel regional
    df_eval_comunas = df_current[df_current['año'] == eval_year].copy()
    X_test_all = df_eval_comunas[feature_cols]
    df_eval_comunas['Prediccion_XGBoost'] = model_xgb.predict(X_test_all)
    
    # Agrupar a nivel mensual RM
    df_comuna_year = df_eval_comunas.groupby('mes', as_index=False).agg({
        'toneladas recolectadas': 'sum',
        'Prediccion_XGBoost': 'sum'
    }).sort_values('mes')
else:
    df_comuna_year = df_current[(df_current['comuna'] == comuna_sel) & (df_current['año'] == eval_year)].copy().sort_values('mes')
    if not df_comuna_year.empty:
        X_test_comuna = df_comuna_year[feature_cols]
        df_comuna_year['Prediccion_XGBoost'] = model_xgb.predict(X_test_comuna)

if not df_comuna_year.empty:
    df_comuna_year['mes'] = df_comuna_year['mes'].astype(int)
    df_comuna_year['Nombre_Mes'] = df_comuna_year['mes'].map(MESES_NOMBRES)
    
    # En 1H (Ene-Jun), la predicción no aplica para evaluación
    df_comuna_year['Pred_Grafico'] = np.where(df_comuna_year['mes'] >= 7, df_comuna_year['Prediccion_XGBoost'], np.nan)
    
    df_test_semestre = df_comuna_year[df_comuna_year['mes'] >= 7]
    y_real_semestre = df_test_semestre['toneladas recolectadas'].values
    y_pred_semestre = df_test_semestre['Prediccion_XGBoost'].values
    
    # Métricas de Resumen
    total_real = np.sum(y_real_semestre)
    total_pred = np.sum(y_pred_semestre)
    mae_val = np.mean(np.abs(y_pred_semestre - y_real_semestre))
    wmape_val = (np.sum(np.abs(y_pred_semestre - y_real_semestre)) / total_real) * 100 if total_real > 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Proyección Total (Jul-Dic)", f"{total_pred:,.1f} ton", delta=f"{total_pred - total_real:+,.1f} ton vs real")
    col2.metric("Volumen Real Observado", f"{total_real:,.1f} ton")
    col3.metric("Error Medio Absoluto (MAE)", f"{mae_val:,.1f} ton/mes")
    col4.metric("Error Porcentual Ponderado (WMAPE)", f"{wmape_val:.2f}%")
    
    # Gráfico de Evaluación: Real vs Predicción
    fig_eval = go.Figure()
    
    # Curva Real (Todo el año)
    fig_eval.add_trace(go.Scatter(
        x=df_comuna_year['Nombre_Mes'],
        y=df_comuna_year['toneladas recolectadas'],
        mode='lines+markers',
        name='Volumen Real Observado',
        line=dict(color='#1f77b4', width=3.5),
        marker=dict(size=8, color='#1f77b4')
    ))
    
    # Curva Predicción (Solo Segundo Semestre)
    fig_eval.add_trace(go.Scatter(
        x=df_comuna_year['Nombre_Mes'],
        y=df_comuna_year['Pred_Grafico'],
        mode='lines+markers',
        name='Predicción XGBoost (Período Test)',
        line=dict(color='#ff7f0e', width=3.5, dash='dash'),
        marker=dict(size=8, symbol='diamond', color='#ff7f0e')
    ))
    
    # Línea vertical divisoria entre Train y Test
    fig_eval.add_vline(
        x=5.5, line_width=2, line_dash="dash", line_color="#d62728",
        annotation_text="Inicio Período Test (2024-2H)", annotation_position="top left",
        annotation_font_color="#d62728", annotation_font_size=11
    )
    
    fig_eval.update_layout(
        title=f"Ajuste y Predicción de Recolección en {comuna_sel} ({eval_year})",
        xaxis_title="Mes Calendario",
        yaxis_title="Toneladas Métricas",
        hovermode="x unified",
        template="plotly_white",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig_eval, use_container_width=True)
    
    # Tabla Detallada Mensual y Descarga
    st.subheader(f"📋 Tabla de Desglose Mensual ({eval_year})")
    
    df_tabla = df_comuna_year[['mes', 'Nombre_Mes', 'toneladas recolectadas', 'Prediccion_XGBoost']].copy()
    df_tabla['Etapa'] = np.where(df_tabla['mes'] <= 6, 'Entrenamiento (1H)', 'Test / Inferencia (2H)')
    df_tabla['Diferencia_Ton'] = np.where(df_tabla['mes'] >= 7, df_tabla['Prediccion_XGBoost'] - df_tabla['toneladas recolectadas'], np.nan)
    df_tabla['Error_Porcentual'] = np.where(df_tabla['mes'] >= 7, (df_tabla['Diferencia_Ton'] / df_tabla['toneladas recolectadas']) * 100, np.nan)
    
    df_tabla_display = df_tabla[['mes', 'Nombre_Mes', 'Etapa', 'toneladas recolectadas', 'Prediccion_XGBoost', 'Diferencia_Ton', 'Error_Porcentual']].copy()
    df_tabla_display.columns = ['Mes N°', 'Mes', 'Etapa del Modelo', 'Real (Ton)', 'Predicción XGBoost (Ton)', 'Diferencia (Ton)', 'Variación (%)']
    
    st.dataframe(df_tabla_display.style.format({
        'Real (Ton)': '{:,.2f}',
        'Predicción XGBoost (Ton)': '{:,.2f}',
        'Diferencia (Ton)': '{:+,.2f}',
        'Variación (%)': '{:+.2f}%'
    }, na_rep='-'), use_container_width=True)
    
    csv_data = df_tabla_display.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=f"📥 Descargar Reporte de Predicción para {comuna_sel} (CSV)",
        data=csv_data,
        file_name=f"prediccion_{eval_year}_{comuna_sel.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        type="primary"
    )
else:
    st.warning("No se encontraron registros de evaluación para la comuna seleccionada.")
