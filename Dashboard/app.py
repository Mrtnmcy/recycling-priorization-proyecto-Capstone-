import os
import streamlit as st

# Configuración inicial de la página
st.set_page_config(
    page_title="ReSimple - Plataforma Territorial y Predictiva",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inicialización del estado de autenticación
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False


# Vista de inicio de sesión
def login():
    st.title("♻️ Bienvenido al Sistema de Priorización y Predicción ReSimple")
    st.subheader("Por favor inicie sesión para acceder a los módulos de análisis")

    col1, col2 = st.columns([1, 2])
    with col1:
        username = st.text_input("Usuario")
        password = st.text_input("Contraseña", type="password")
        if st.button("Iniciar Sesión", type="primary"):
            if username == "admin" and password == "admin123":
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("El usuario o la contraseña ingresados son inválidos.")


# Diálogo de cierre de sesión
@st.dialog("Cerrar sesión")
def logout():
    st.write("¿Está seguro de que desea cerrar la sesión actual de la plataforma?")
    if st.button("Confirmar Cierre de Sesión", type="primary"):
        st.session_state.authenticated = False
        st.rerun()


# Función para resolver dinámicamente las rutas de cada página (portable)
def resolver_ruta_pagina(nombre_archivo):
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    posibles_rutas = [
        os.path.join(base_dir, "pages", nombre_archivo),
        os.path.join(base_dir, nombre_archivo),
        os.path.join("pages", nombre_archivo),
        os.path.join(".", "pages", nombre_archivo),
        nombre_archivo,
    ]
    for ruta in posibles_rutas:
        if os.path.exists(ruta):
            return ruta
    return os.path.join(base_dir, "pages", nombre_archivo)


def registrar_pagina_si_existe(nombre_archivo, titulo, icono):
    ruta = resolver_ruta_pagina(nombre_archivo)
    if os.path.exists(ruta):
        return st.Page(ruta, title=titulo, icon=icono)
    return None


# Definición de páginas de sesión
login_page = st.Page(login, title="Iniciar Sesión", icon=":material/login:")
logout_page = st.Page(logout, title="Cerrar Sesión", icon=":material/logout:")

# 1. Monitoreo Territorial (Mapas coropléjicos AHP / KPIs + Performance histórica)
monitoreo_pages = [
    registrar_pagina_si_existe("pages_mapa_ahp_2024.py", "Mapa Priorización AHP (2024)", ":material/map:"),
    registrar_pagina_si_existe("pages_mapa_ahp_2025.py", "Mapa Priorización AHP (2025)", ":material/map:"),
    registrar_pagina_si_existe("pages_mapa_kpis_2024.py", "Mapa Priorización KPIs (2024)", ":material/analytics:"),
    registrar_pagina_si_existe("pages_mapa_kpis.py", "Mapa Priorización KPIs (2025)", ":material/online_prediction:"),
    registrar_pagina_si_existe("pages_plots.py", "Performance de Recolección", ":material/bar_chart:"),
]
monitoreo_pages = [p for p in monitoreo_pages if p is not None]

# Fallback si solo existiera el mapa clásico
if not any("mapa" in getattr(p, "url_path", "") for p in monitoreo_pages):
    mapa_clasico = registrar_pagina_si_existe("pages_mapa.py", "Mapa de Priorización", ":material/map:")
    if mapa_clasico is not None:
        monitoreo_pages.insert(0, mapa_clasico)

# 2. Modelos de Predicción y Series de Tiempo
prediccion_pages = [
    registrar_pagina_si_existe("pages_prediccion.py", "Evaluación Modelos (2024)", ":material/model_training:"),
    registrar_pagina_si_existe("pages_prediccion_2025.py", "Predicción Siguiente Año (2025)", ":material/trending_up:"),
    registrar_pagina_si_existe("pages_series_tiempo_kpis.py", "Series de Tiempo KPIs (S/ARIMAX - VAR)", ":material/timeline:"),
    registrar_pagina_si_existe("pages_shap.py", "Valores SHAP de Predicciones", ":material/psychology:"),
]
prediccion_pages = [p for p in prediccion_pages if p is not None]

# 3. Explicación de Variables e Indicadores
explicacion_pages = [
    registrar_pagina_si_existe("pages_explicador_variables.py", "Explicación de Variables (ANOVA 2024)", ":material/insights:"),
    registrar_pagina_si_existe("pages_explicacion_kpis.py", "Explicación de KPIs (EyE vs. RSD)", ":material/fact_check:"),
]
explicacion_pages = [p for p in explicacion_pages if p is not None]

# Navegación del Sistema por Estado de Sesión
if st.session_state.authenticated:
    menu = {}
    if monitoreo_pages:
        menu["Monitoreo Territorial"] = monitoreo_pages
    if prediccion_pages:
        menu["Modelos de Predicción"] = prediccion_pages
    if explicacion_pages:
        menu["Explicación de Variables y KPIs"] = explicacion_pages
    menu["Cuenta"] = [logout_page]
    pg = st.navigation(menu)
else:
    pg = st.navigation([login_page])

pg.run()
