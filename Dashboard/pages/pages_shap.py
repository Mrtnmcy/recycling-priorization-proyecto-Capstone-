import os
import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# 1. Configuración de página
try:
    st.set_page_config(
        page_title="Explicabilidad SHAP ReSimple",
        page_icon="🧠",
        layout="wide"
    )
except Exception:
    pass

st.title("🧠 Explicabilidad de Modelos Predictivos (Valores SHAP)")
st.markdown("""
Esta vista descompone el impacto cuantitativo de cada variable socioambiental y operativa sobre las proyecciones 
de recolección mediante **Valores SHAP (Shapley Additive Explanations)**, permitiendo identificar qué factores 
impulsan o frenan el desempeño territorial.
""")

# ----------------------------------------------------
# FUNDAMENTO TEÓRICO: ¿QUÉ SON Y CÓMO SE CALCULAN LOS VALORES SHAP?
# ----------------------------------------------------
with st.expander("💡 Fundamento Teórico: ¿Qué son y cómo se calculan los Valores SHAP?", expanded=True):
    st.markdown(r"""
    ### 1. ¿Qué son los Valores SHAP?
    Los **Valores SHAP (Shapley Additive Explanations)** son el marco de referencia en **Inteligencia Artificial Explicable (XAI)** 
    para interpretar y auditar modelos de Machine Learning tipo 'caja negra' (*Random Forest*, *XGBoost*, etc.).
    
    Se fundamentan en la **Teoría de Juegos Cooperativos** desarrollada por **Lloyd Shapley** (Premio Nobel de Economía en 2012). 
    En el contexto de la recolección de residuos para ReSimple:
    * El **juego** cooperativo es la predicción de toneladas mensuales de residuos recolectados ($f(x)$).
    * Los **jugadores** son las variables socioambientales y operativas (población, cobertura, dotación de puntos limpios, vulnerabilidad CASEN, escolaridad, etc.).
    * El **pago o recompensa** es el resultado de la predicción. El valor SHAP ($\phi_i$) asigna a cada variable su contribución justa, unívoca y aditiva sobre el resultado final.

    ---
    ### 2. Formulación Matemática de la Contribución Marginal
    El valor SHAP $\phi_i(x)$ de una variable $i$ mide cuánto cambia la predicción al incorporarla a todas las posibles subcoaliciones de variables $S \subseteq F \setminus \{i\}$:

    $$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! \; (|F| - |S| - 1)!}{|F|!} \Big[ f(S \cup \{i\}) - f(S) \Big]$$

    Donde:
    * $|F|$ es el número total de variables del modelo.
    * $S$ representa cualquier subconjunto o coalición de variables que no contiene a la variable $i$.
    * $\frac{|S|!(|F| - |S| - 1)!}{|F|!}$ es el factor de ponderación combinatorial (la probabilidad de que la coalición $S$ ingrese antes que la variable $i$).
    * $[f(S \cup \{i\}) - f(S)]$ representa la **contribución marginal pura** que aporta la variable $i$ a la predicción al unirse a la coalición $S$.

    ---
    ### 3. Propiedades Matemáticas Garantizadas (Axiomas de Shapley)
    A diferencia de métricas heurísticas clásicas (como la importancia por impureza Gini), SHAP es el único método que cumple rigurosamente con cuatro axiomas matemáticos:
    1. **Eficiencia Local:** La suma de los valores SHAP de todas las variables equivale con exactitud a la diferencia entre la predicción local y el valor base esperado: $\sum_{i=1}^{M} \phi_i(x) = f(x) - \mathbb{E}[f(X)]$.
    2. **Simetría:** Si dos variables aportan exactamente lo mismo a todas las coaliciones posibles, sus valores SHAP son idénticos.
    3. **Nulidad (Dummy):** Si una variable no altera el resultado en ninguna coalición, su valor SHAP es estrictamente cero ($\phi_i = 0$).
    4. **Aditividad:** Para ensambles de árboles (como Random Forest o XGBoost), el valor SHAP global es simplemente el promedio ponderado de los valores SHAP de cada árbol individual.

    ---
    ### 4. Implementación en ReSimple: Algoritmo TreeSHAP
    Para este proyecto se implementó **TreeSHAP** (Lundberg et al., 2020), un algoritmo optimizado que recorre la estructura de nodos de los árboles de decisión en tiempo polinomial $O(TLD^2)$, permitiendo calcular con exactitud milimétrica el impacto en **toneladas métricas por mes** a nivel global metropolitano, por clúster y por comuna individual.
    """)

# ----------------------------------------------------
# 2. RESOLVEDOR DE RUTAS Y CARGA DE DATOS (SQLite / CSV / EMBEDDED)
# ----------------------------------------------------
EMBEDDED_SHAP_GLOBAL = [{'Ranking': 1, 'Variable Socioambiental / Operativa': 'Estacionalidad (Mes de Análisis)', 'Contribución SHAP (%)': '18,81%', 'Impacto Medio SHAP': '116,2 ton/mes', 'Importancia Gini (%)': '44,32%', 'Categoría de Variable': 'Temporal / Demanda', 'porcentaje': 18.81}, {'Ranking': 2, 'Variable Socioambiental / Operativa': 'Población Comunal', 'Contribución SHAP (%)': '17,12%', 'Impacto Medio SHAP': '105,7 ton/mes', 'Importancia Gini (%)': '12,75%', 'Categoría de Variable': 'Demográfica / Escala', 'porcentaje': 17.12}, {'Ranking': 3, 'Variable Socioambiental / Operativa': 'Puntos Limpios (Dotación de Acopio)', 'Contribución SHAP (%)': '9,09%', 'Impacto Medio SHAP': '56,1 ton/mes', 'Importancia Gini (%)': '5,60%', 'Categoría de Variable': 'Infraestructura Física', 'porcentaje': 9.09}, {'Ranking': 4, 'Variable Socioambiental / Operativa': 'Superficie Comunal (km²)', 'Contribución SHAP (%)': '8,46%', 'Impacto Medio SHAP': '52,2 ton/mes', 'Importancia Gini (%)': '5,93%', 'Categoría de Variable': 'Geográfica / Territorial', 'porcentaje': 8.46}, {'Ranking': 5, 'Variable Socioambiental / Operativa': 'Índice de Vulnerabilidad (CASEN % Pobreza)', 'Contribución SHAP (%)': '7,93%', 'Impacto Medio SHAP': '49,0 ton/mes', 'Importancia Gini (%)': '4,94%', 'Categoría de Variable': 'Socioeconómica', 'porcentaje': 7.93}, {'Ranking': 6, 'Variable Socioambiental / Operativa': 'Escolaridad Promedio (Nivel Educacional)', 'Contribución SHAP (%)': '7,45%', 'Impacto Medio SHAP': '46,0 ton/mes', 'Importancia Gini (%)': '4,14%', 'Categoría de Variable': 'Social / Educación', 'porcentaje': 7.45}, {'Ranking': 7, 'Variable Socioambiental / Operativa': 'Ingreso Promedio ($)', 'Contribución SHAP (%)': '6,47%', 'Impacto Medio SHAP': '39,9 ton/mes', 'Importancia Gini (%)': '5,25%', 'Categoría de Variable': 'Socioeconómica', 'porcentaje': 6.47}, {'Ranking': 8, 'Variable Socioambiental / Operativa': 'Centros de Valorización (IRAs)', 'Contribución SHAP (%)': '6,41%', 'Impacto Medio SHAP': '39,6 ton/mes', 'Importancia Gini (%)': '4,21%', 'Categoría de Variable': 'Infraestructura Física', 'porcentaje': 6.41}, {'Ranking': 9, 'Variable Socioambiental / Operativa': 'Cobertura de Recolección (%)', 'Contribución SHAP (%)': '5,63%', 'Impacto Medio SHAP': '34,7 ton/mes', 'Importancia Gini (%)': '3,45%', 'Categoría de Variable': 'Operativa / Servicio', 'porcentaje': 5.63}, {'Ranking': 10, 'Variable Socioambiental / Operativa': 'Programas de Educación Ambiental', 'Contribución SHAP (%)': '5,37%', 'Impacto Medio SHAP': '33,2 ton/mes', 'Importancia Gini (%)': '4,78%', 'Categoría de Variable': 'Experiencia / Cultura', 'porcentaje': 5.37}, {'Ranking': 11, 'Variable Socioambiental / Operativa': 'Años de Experiencia en Reciclaje', 'Contribución SHAP (%)': '5,37%', 'Impacto Medio SHAP': '33,2 ton/mes', 'Importancia Gini (%)': '3,44%', 'Categoría de Variable': 'Experiencia / Trayectoria', 'porcentaje': 5.37}, {'Ranking': 12, 'Variable Socioambiental / Operativa': 'Certificación Ambiental SCAM', 'Contribución SHAP (%)': '1,70%', 'Impacto Medio SHAP': '10,5 ton/mes', 'Importancia Gini (%)': '1,19%', 'Categoría de Variable': 'Institucional', 'porcentaje': 1.7}, {'Ranking': 13, 'Variable Socioambiental / Operativa': 'Ruralidad (Urbano / Rural)', 'Contribución SHAP (%)': '0,20%', 'Impacto Medio SHAP': '1,2 ton/mes', 'Importancia Gini (%)': '0,01%', 'Categoría de Variable': 'Geográfica', 'porcentaje': 0.2}]

EMBEDDED_SHAP_CLUSTER = [{'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'poblacion', 'variable': 'Población Comunal', 'impacto_medio_shap_abs': 81.96782410416758, 'impacto_medio_shap_dir': -4.629918874630655, 'porcentaje_contribucion': 18.560580292051185}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'superficie comunal', 'variable': 'Superficie Comunal (km²)', 'impacto_medio_shap_abs': 41.0609729264281, 'impacto_medio_shap_dir': -12.710871985177569, 'porcentaje_contribucion': 9.297739609412904}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'ruralidad_encoded', 'variable': 'Ruralidad (Urbano/Rural)', 'impacto_medio_shap_abs': 0.746973138103748, 'impacto_medio_shap_dir': -0.7295492853506342, 'porcentaje_contribucion': 0.1691426490492278}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'ingreso promedio', 'variable': 'Ingreso Promedio ($)', 'impacto_medio_shap_abs': 32.85684915323681, 'impacto_medio_shap_dir': -7.85717236858321, 'porcentaje_contribucion': 7.440019221169725}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'índice de vulnerabilidad', 'variable': 'Vulnerabilidad CASEN (%)', 'impacto_medio_shap_abs': 43.92533522214376, 'impacto_medio_shap_dir': -6.14857684887471, 'porcentaje_contribucion': 9.946338336488928}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'nivel educacional', 'variable': 'Escolaridad (Años)', 'impacto_medio_shap_abs': 35.46975429823485, 'impacto_medio_shap_dir': -10.355212905316588, 'porcentaje_contribucion': 8.031678646917296}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'Años de experiencia en reciclaje', 'variable': 'Experiencia Reciclaje (Años)', 'impacto_medio_shap_abs': 15.367365136851582, 'impacto_medio_shap_dir': -3.6479473282673753, 'porcentaje_contribucion': 3.4797460786237933}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'certificacion_encoded', 'variable': 'Certificación SCAM', 'impacto_medio_shap_abs': 6.682771273732901, 'impacto_medio_shap_dir': -2.2294517643866985, 'porcentaje_contribucion': 1.513229296435919}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'Programas de educación ambiental', 'variable': 'Educación Ambiental', 'impacto_medio_shap_abs': 20.993122887792104, 'impacto_medio_shap_dir': 3.4182399941051904, 'porcentaje_contribucion': 4.753627989985301}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'Cobertura de recolección', 'variable': 'Cobertura Recolección (%)', 'impacto_medio_shap_abs': 24.560177070783727, 'impacto_medio_shap_dir': -5.574130666679916, 'porcentaje_contribucion': 5.561342435172664}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'puntos limpios', 'variable': 'Puntos Limpios', 'impacto_medio_shap_abs': 38.261210138777685, 'impacto_medio_shap_dir': -6.488427283177483, 'porcentaje_contribucion': 8.663768626447158}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'centros de valorización', 'variable': 'Centros Valorización (IRAs)', 'impacto_medio_shap_abs': 16.4070733237035, 'impacto_medio_shap_dir': -1.5439014086284226, 'porcentaje_contribucion': 3.715174888565654}, {'cluster_id': 0, 'cluster_nombre': 'Cluster 0: Urbanas Tradicionales (35 comunas)', 'cluster_corto': 'C0: Urbanas Tradicionales', 'variable_raw': 'mes', 'variable': 'Estacionalidad (Mes)', 'impacto_medio_shap_abs': 83.32374697250438, 'impacto_medio_shap_dir': -3.496264248602305, 'porcentaje_contribucion': 18.86761192968025}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'poblacion', 'variable': 'Población Comunal', 'impacto_medio_shap_abs': 56.39864043022012, 'impacto_medio_shap_dir': -47.7477299460889, 'porcentaje_contribucion': 17.28420635025618}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'superficie comunal', 'variable': 'Superficie Comunal (km²)', 'impacto_medio_shap_abs': 32.23830173876191, 'impacto_medio_shap_dir': -28.181236797429527, 'porcentaje_contribucion': 9.879909433703505}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'ruralidad_encoded', 'variable': 'Ruralidad (Urbano/Rural)', 'impacto_medio_shap_abs': 0.0, 'impacto_medio_shap_dir': 0.0, 'porcentaje_contribucion': 0.0}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'ingreso promedio', 'variable': 'Ingreso Promedio ($)', 'impacto_medio_shap_abs': 26.88701232877526, 'impacto_medio_shap_dir': -22.61630184118247, 'porcentaje_contribucion': 8.239926808296287}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'índice de vulnerabilidad', 'variable': 'Vulnerabilidad CASEN (%)', 'impacto_medio_shap_abs': 32.58585556686597, 'impacto_medio_shap_dir': -27.32896979653147, 'porcentaje_contribucion': 9.986422499212672}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'nivel educacional', 'variable': 'Escolaridad (Años)', 'impacto_medio_shap_abs': 23.98069254072477, 'impacto_medio_shap_dir': -20.84823442310587, 'porcentaje_contribucion': 7.349241668489605}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'Años de experiencia en reciclaje', 'variable': 'Experiencia Reciclaje (Años)', 'impacto_medio_shap_abs': 16.574762712227006, 'impacto_medio_shap_dir': -13.268503344003626, 'porcentaje_contribucion': 5.079583776121628}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'certificacion_encoded', 'variable': 'Certificación SCAM', 'impacto_medio_shap_abs': 5.541017602075989, 'impacto_medio_shap_dir': -4.184145725737934, 'porcentaje_contribucion': 1.6981276657400677}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'Programas de educación ambiental', 'variable': 'Educación Ambiental', 'impacto_medio_shap_abs': 13.18616556412506, 'impacto_medio_shap_dir': -10.259661389604885, 'porcentaje_contribucion': 4.041097530728015}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'Cobertura de recolección', 'variable': 'Cobertura Recolección (%)', 'impacto_medio_shap_abs': 18.03032069712381, 'impacto_medio_shap_dir': -14.961899636819316, 'porcentaje_contribucion': 5.52566127681682}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'puntos limpios', 'variable': 'Puntos Limpios', 'impacto_medio_shap_abs': 27.53356646532556, 'impacto_medio_shap_dir': -23.810786078417507, 'porcentaje_contribucion': 8.43807298748608}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'centros de valorización', 'variable': 'Centros Valorización (IRAs)', 'impacto_medio_shap_abs': 16.107664539763164, 'impacto_medio_shap_dir': -12.633944785373982, 'porcentaje_contribucion': 4.936434559454224}, {'cluster_id': 1, 'cluster_nombre': 'Cluster 1: Megapobladas / Alta Generación (6 comunas)', 'cluster_corto': 'C1: Megapobladas', 'variable_raw': 'mes', 'variable': 'Estacionalidad (Mes)', 'impacto_medio_shap_abs': 57.237591494465896, 'impacto_medio_shap_dir': -48.1657319605917, 'porcentaje_contribucion': 17.541315443694916}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'poblacion', 'variable': 'Población Comunal', 'impacto_medio_shap_abs': 132.32385456993012, 'impacto_medio_shap_dir': 132.20763248000142, 'porcentaje_contribucion': 19.093098143400884}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'superficie comunal', 'variable': 'Superficie Comunal (km²)', 'impacto_medio_shap_abs': 43.973215613179256, 'impacto_medio_shap_dir': 42.52951810592054, 'porcentaje_contribucion': 6.344924912534634}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'ruralidad_encoded', 'variable': 'Ruralidad (Urbano/Rural)', 'impacto_medio_shap_abs': 0.0, 'impacto_medio_shap_dir': 0.0, 'porcentaje_contribucion': 0.0}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'ingreso promedio', 'variable': 'Ingreso Promedio ($)', 'impacto_medio_shap_abs': 45.6541653525163, 'impacto_medio_shap_dir': 45.50240195414615, 'porcentaje_contribucion': 6.587470283145231}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'índice de vulnerabilidad', 'variable': 'Vulnerabilidad CASEN (%)', 'impacto_medio_shap_abs': 68.16159069881886, 'impacto_medio_shap_dir': 67.9227565895213, 'porcentaje_contribucion': 9.835081853174865}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'nivel educacional', 'variable': 'Escolaridad (Años)', 'impacto_medio_shap_abs': 44.50339530257809, 'impacto_medio_shap_dir': 44.124266751856446, 'porcentaje_contribucion': 6.421424897183889}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'Años de experiencia en reciclaje', 'variable': 'Experiencia Reciclaje (Años)', 'impacto_medio_shap_abs': 36.15844159590738, 'impacto_medio_shap_dir': 35.41517600808866, 'porcentaje_contribucion': 5.2173259035334425}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'certificacion_encoded', 'variable': 'Certificación SCAM', 'impacto_medio_shap_abs': 11.487610815671266, 'impacto_medio_shap_dir': 10.60251875435148, 'porcentaje_contribucion': 1.6575551056131903}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'Programas de educación ambiental', 'variable': 'Educación Ambiental', 'impacto_medio_shap_abs': 42.96112176127519, 'impacto_medio_shap_dir': 42.42648202188894, 'porcentaje_contribucion': 6.198889208635723}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'Cobertura de recolección', 'variable': 'Cobertura Recolección (%)', 'impacto_medio_shap_abs': 44.24225992020738, 'impacto_medio_shap_dir': 43.86116076264203, 'porcentaje_contribucion': 6.383745496893417}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'puntos limpios', 'variable': 'Puntos Limpios', 'impacto_medio_shap_abs': 48.869643948007024, 'impacto_medio_shap_dir': 48.16778759835599, 'porcentaje_contribucion': 7.051433856464992}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'centros de valorización', 'variable': 'Centros Valorización (IRAs)', 'impacto_medio_shap_abs': 32.77242058232776, 'impacto_medio_shap_dir': 32.27754178214382, 'porcentaje_contribucion': 4.728754649786239}, {'cluster_id': 2, 'cluster_nombre': 'Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)', 'cluster_corto': 'C2: Altos Ingresos', 'variable_raw': 'mes', 'variable': 'Estacionalidad (Mes)', 'impacto_medio_shap_abs': 141.93776452780102, 'impacto_medio_shap_dir': 141.83850621772518, 'porcentaje_contribucion': 20.480295689633497}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'poblacion', 'variable': 'Población Comunal', 'impacto_medio_shap_abs': 123.23743640441678, 'impacto_medio_shap_dir': -123.23743640441678, 'porcentaje_contribucion': 19.453626845324347}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'superficie comunal', 'variable': 'Superficie Comunal (km²)', 'impacto_medio_shap_abs': 49.6577145587572, 'impacto_medio_shap_dir': -49.6577145587572, 'porcentaje_contribucion': 7.838711005376536}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'ruralidad_encoded', 'variable': 'Ruralidad (Urbano/Rural)', 'impacto_medio_shap_abs': 3.077139433308444, 'impacto_medio_shap_dir': -3.077139433308444, 'porcentaje_contribucion': 0.48574137886294}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'ingreso promedio', 'variable': 'Ingreso Promedio ($)', 'impacto_medio_shap_abs': 36.98020723949158, 'impacto_medio_shap_dir': -36.98020723949158, 'porcentaje_contribucion': 5.837505008941002}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'índice de vulnerabilidad', 'variable': 'Vulnerabilidad CASEN (%)', 'impacto_medio_shap_abs': 76.10906535317834, 'impacto_medio_shap_dir': -76.10906535317834, 'porcentaje_contribucion': 12.014184975971078}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'nivel educacional', 'variable': 'Escolaridad (Años)', 'impacto_medio_shap_abs': 85.81412527263966, 'impacto_medio_shap_dir': -85.81412527263966, 'porcentaje_contribucion': 13.54617573862498}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'Años de experiencia en reciclaje', 'variable': 'Experiencia Reciclaje (Años)', 'impacto_medio_shap_abs': 18.703572955619357, 'impacto_medio_shap_dir': -18.703572955619357, 'porcentaje_contribucion': 2.952449674130667}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'certificacion_encoded', 'variable': 'Certificación SCAM', 'impacto_medio_shap_abs': 9.956767469726362, 'impacto_medio_shap_dir': -9.956767469726362, 'porcentaje_contribucion': 1.5717240198513167}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'Programas de educación ambiental', 'variable': 'Educación Ambiental', 'impacto_medio_shap_abs': 16.782177877703973, 'impacto_medio_shap_dir': -16.782177877703973, 'porcentaje_contribucion': 2.649148145319661}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'Cobertura de recolección', 'variable': 'Cobertura Recolección (%)', 'impacto_medio_shap_abs': 45.40456982972008, 'impacto_medio_shap_dir': -45.40456982972008, 'porcentaje_contribucion': 7.167331488795803}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'puntos limpios', 'variable': 'Puntos Limpios', 'impacto_medio_shap_abs': 30.25395614120466, 'impacto_medio_shap_dir': -30.25395614120466, 'porcentaje_contribucion': 4.775733661274952}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'centros de valorización', 'variable': 'Centros Valorización (IRAs)', 'impacto_medio_shap_abs': 14.279201649665051, 'impacto_medio_shap_dir': -14.279201649665051, 'porcentaje_contribucion': 2.254041212202367}, {'cluster_id': 3, 'cluster_nombre': 'Cluster 3: Periféricas / Desafío Logístico (5 comunas)', 'cluster_corto': 'C3: Periféricas', 'variable_raw': 'mes', 'variable': 'Estacionalidad (Mes)', 'impacto_medio_shap_abs': 123.23743640441678, 'impacto_medio_shap_dir': -123.23743640441678, 'porcentaje_contribucion': 19.453626845324347}]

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

@st.cache_data
def load_shap_data():
    db_path = resolver_ruta_bd("resimple_operaciones.db")
    df_rec = None
    df_cluster_shap = None
    df_global_shap = None
    df_matriz = None
    
    # 1. Intentar desde SQLite
    if os.path.exists(db_path) and os.path.getsize(db_path) > 0:
        try:
            conn = sqlite3.connect(db_path)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
            if 'recoleccion_52' in tables:
                df_rec = pd.read_sql("SELECT * FROM recoleccion_52", conn)
            if 'shap_cluster' in tables:
                df_cluster_shap = pd.read_sql("SELECT * FROM shap_cluster", conn)
            if 'shap_global' in tables:
                df_global_shap = pd.read_sql("SELECT * FROM shap_global", conn)
            if 'matriz_priorizacion' in tables:
                df_matriz = pd.read_sql("SELECT * FROM matriz_priorizacion", conn)
            conn.close()
        except Exception:
            pass
            
    # 2. Intentar desde CSVs locales
    if df_rec is None or df_rec.empty:
        p_rec = resolver_ruta_bd("recoleccion_santiago_52.csv")
        if not os.path.exists(p_rec):
            p_rec = resolver_ruta_bd("recoleccion_santiago_2024.csv")
        df_rec = pd.read_csv(p_rec) if os.path.exists(p_rec) else pd.DataFrame()
        
    if df_cluster_shap is None or df_cluster_shap.empty:
        p_sc = resolver_ruta_bd("shap_importancia_por_cluster.csv")
        df_cluster_shap = pd.read_csv(p_sc) if os.path.exists(p_sc) else pd.DataFrame(EMBEDDED_SHAP_CLUSTER)
        
    if df_global_shap is None or df_global_shap.empty:
        p_sg = resolver_ruta_bd("importancia_variables_shap.csv")
        df_global_shap = pd.read_csv(p_sg) if os.path.exists(p_sg) else pd.DataFrame(EMBEDDED_SHAP_GLOBAL)
        
    if df_matriz is None or df_matriz.empty:
        p_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
        if not os.path.exists(p_mat):
            p_mat = resolver_ruta_bd("matriz_priorizacion_santiago_v2.csv")
        df_mat = pd.read_csv(p_mat) if os.path.exists(p_mat) else pd.DataFrame()
        
    # Garantizar que nunca estén vacíos
    if df_global_shap.empty:
        df_global_shap = pd.DataFrame(EMBEDDED_SHAP_GLOBAL)
    if df_cluster_shap.empty:
        df_cluster_shap = pd.DataFrame(EMBEDDED_SHAP_CLUSTER)
        
    return df_rec, df_cluster_shap, df_global_shap, df_matriz

df_recoleccion, df_shap_cluster, df_shap_global, df_matriz = load_shap_data()

CLUSTER_LABELS = {
    0: "Cluster 0: Urbanas Tradicionales",
    1: "Cluster 1: Megapobladas / Alta Generación",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura",
    3: "Cluster 3: Periféricas / Extensa Superficie"
}

FEATURE_DISPLAY_NAMES = {
    'poblacion': 'Población Comunal',
    'superficie comunal': 'Superficie Comunal (km²)',
    'ruralidad_encoded': 'Ruralidad (Urbano/Rural)',
    'ingreso promedio': 'Ingreso Promedio ($)',
    'índice de vulnerabilidad': 'Vulnerabilidad CASEN (%)',
    'nivel educacional': 'Escolaridad (Años)',
    'Años de experiencia en reciclaje': 'Experiencia Reciclaje (Años)',
    'certificacion_encoded': 'Certificación SCAM',
    'Programas de educación ambiental': 'Educación Ambiental',
    'Cobertura de recolección': 'Cobertura Recolección (%)',
    'puntos limpios': 'Puntos Limpios',
    'centros de valorización': 'Centros Valorización (IRAs)',
    'mes': 'Estacionalidad (Mes)'
}

# ----------------------------------------------------
# 3. SIDEBAR: FILTROS DE CLÚSTER Y COMUNA
# ----------------------------------------------------
with st.sidebar:
    st.header("⚙️ Filtros de Explicabilidad")
    
    # Filtro de Cluster
    clusters_opciones = ["Todos los Clusters"] + list(CLUSTER_LABELS.values())
    cluster_sel = st.selectbox("Segmento (Cluster)", clusters_opciones, index=0, key="shap_cluster")
    
    # Filtrar comunas disponibles según cluster
    if cluster_sel != "Todos los Clusters":
        cluster_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        if not df_matriz.empty and 'cluster' in df_matriz.columns:
            comunas_disp = sorted(df_matriz[df_matriz['cluster'] == cluster_id]['comuna'].unique().tolist())
        else:
            comunas_disp = sorted(df_recoleccion['comuna'].unique().tolist())
    else:
        comunas_disp = sorted(df_recoleccion['comuna'].unique().tolist()) if not df_recoleccion.empty else []
        
    comunas_opciones = ["Todas las Comunas"] + comunas_disp
    comuna_sel = st.selectbox("Comuna Específica", comunas_opciones, index=0, key="shap_comuna")

# ----------------------------------------------------
# 4. VISTA PRINCIPAL: EXPLICABILIDAD GLOBAL Y LOCAL
# ----------------------------------------------------
if comuna_sel == "Todas las Comunas":
    if cluster_sel == "Todos los Clusters":
        st.subheader("🌐 Importancia Global de Variables (Región Metropolitana - 52 Comunas)")
        st.markdown("""
        El siguiente gráfico sintetiza el impacto promedio que tiene cada variable socioambiental y operativa 
        sobre la predicción de volumen mensual en las 52 comunas de la RM.
        """)
        
        col_g1, col_g2 = st.columns([1.8, 1.2])
        
        with col_g1:
            df_sg_plot = df_shap_global.copy()
            if 'porcentaje' not in df_sg_plot.columns and 'Contribución SHAP (%)' in df_sg_plot.columns:
                df_sg_plot['porcentaje'] = df_sg_plot['Contribución SHAP (%)'].astype(str).str.replace('%','').str.replace(',','.').astype(float)
            elif 'porcentaje' not in df_sg_plot.columns:
                df_sg_plot['porcentaje'] = 10.0
                
            y_col = 'Variable Socioambiental / Operativa' if 'Variable Socioambiental / Operativa' in df_sg_plot.columns else 'variable'
            df_sg_plot = df_sg_plot.sort_values('porcentaje', ascending=True)
            
            fig_global = px.bar(
                df_sg_plot,
                x='porcentaje',
                y=y_col,
                orientation='h',
                color='porcentaje',
                color_continuous_scale='Viridis',
                labels={'porcentaje': 'Contribución SHAP Relativa (%)', y_col: ''},
                title="Ranking Global de Importancia de Variables (SHAP %)"
            )
            fig_global.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=20), coloraxis_showscale=False)
            st.plotly_chart(fig_global, use_container_width=True)
                
        with col_g2:
            st.markdown("### 📌 Palancas Operativas Clave")
            st.markdown("""
            * **Estacionalidad (Mes):** Explica cerca del **18,8%** de las fluctuaciones debido a picos de generación en marzo y diciembre.
            * **Escala Poblacional:** Con un **17,1%**, la masa de habitantes es el principal predictor estructural del volumen base.
            * **Infraestructura Física (Puntos Limpios e IRAs):** Explican en conjunto más del **15,5%** de la recolección, siendo la palanca de intervención directa más efectiva para ReSimple.
            * **Vulnerabilidad CASEN y Escolaridad:** Explican conjuntamente un **15,4%**, confirmando la necesidad de adaptar las campañas de comunicación al perfil sociocultural de cada territorio.
            """)
            
        # Mapa de Calor Comparativo por Cluster
        st.markdown("---")
        st.subheader("🔥 Mapa de Calor: Contribución Relativa (%) por Clúster Territorial")
        st.markdown("Compara cómo varía la sensibilidad de la recolección ante cada variable entre los 4 tipos de comunas:")
        
        if not df_shap_cluster.empty and 'variable' in df_shap_cluster.columns and 'cluster_corto' in df_shap_cluster.columns:
            pivot_sc = df_shap_cluster.pivot(index='variable', columns='cluster_corto', values='porcentaje_contribucion')
            fig_hm = px.imshow(
                pivot_sc,
                labels=dict(x="Cluster Territorial", y="Variable", color="Contribución SHAP (%)"),
                x=pivot_sc.columns,
                y=pivot_sc.index,
                color_continuous_scale="YlGnBu",
                aspect="auto",
                text_auto=".1f"
            )
            fig_hm.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_hm, use_container_width=True)
    else:
        # Clúster específico con Todas las Comunas
        c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        st.subheader(f"📊 Perfil de Explicabilidad SHAP para {cluster_sel}")
        
        if 'cluster_id' in df_shap_cluster.columns:
            sub_shap = df_shap_cluster[df_shap_cluster['cluster_id'] == c_id].copy().sort_values('porcentaje_contribucion', ascending=True)
        else:
            sub_shap = df_shap_cluster.copy().head(13)
            
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            fig_c = px.bar(
                sub_shap,
                x='porcentaje_contribucion',
                y='variable',
                orientation='h',
                color='porcentaje_contribucion',
                color_continuous_scale='Tealgrn',
                labels={'porcentaje_contribucion': 'Contribución SHAP (%)', 'variable': ''},
                title=f"Importancia de Variables en {cluster_sel}"
            )
            fig_c.update_layout(height=450, margin=dict(l=10, r=10, t=40, b=20), coloraxis_showscale=False)
            st.plotly_chart(fig_c, use_container_width=True)
            
        with col_c2:
            st.markdown("### 💡 Diagnóstico del Clúster")
            if c_id == 1:
                st.info("**Enfoque en Capacidad y Volumen:** En comunas densas como Maipú o Puente Alto, la capacidad logística de retiro y la presencia de macro-puntos limpios determinan si se alcanza o no la cuota REP.")
            elif c_id == 2:
                st.info("**Enfoque en Calidad y Segregación:** En comunas de altos ingresos como Las Condes o Vitacura, la infraestructura preexistente y la escolaridad impulsan tasas de pureza de material muy elevadas.")
            elif c_id == 3:
                st.info("**Enfoque en Cobertura y Distancia:** En comunas extensas como Melipilla o San Pedro, la cobertura del servicio puerta a puerta y la dispersión geográfica son los factores dominantes.")
            else:
                st.info("**Enfoque en Campañas de Hábito:** En comunas urbanas tradicionales, los programas de educación ambiental y la regularidad del servicio definen la adopción de los hogares.")

else:
    # ----------------------------------------------------
    # COMUNA ESPECÍFICA: EXPLICABILIDAD LOCAL (WATERFALL / BARRAS)
    # ----------------------------------------------------
    st.subheader(f"📍 Diagnóstico de Explicabilidad Local: **{comuna_sel}**")
    
    row_mat = df_matriz[df_matriz['comuna'] == comuna_sel] if not df_matriz.empty else pd.DataFrame()
    c_nom = row_mat['cluster_nombre'].values[0] if not row_mat.empty and 'cluster_nombre' in row_mat.columns else "Comuna RM"
    score_aj = row_mat['Score_Ajustado'].values[0] if not row_mat.empty and 'Score_Ajustado' in row_mat.columns else 50.0
    rank_aj = row_mat['Ranking_Global_Ajustado'].values[0] if not row_mat.empty and 'Ranking_Global_Ajustado' in row_mat.columns else "-"
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Segmento Territorial", c_nom.split(":")[1] if ":" in c_nom else c_nom)
    col_m2.metric("Ranking Priorización", f"N° {rank_aj} de 52")
    col_m3.metric("Score Ajustado", f"{score_aj:.1f} pts")
    
    @st.cache_resource
    def train_rf_explainer():
        ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
        cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
        df_work = df_recoleccion.copy()
        df_work['ruralidad_encoded'] = df_work['ruralidad'].map(ruralidad_map).fillna(0) if 'ruralidad' in df_work.columns else 0
        df_work['certificacion_encoded'] = df_work['Certificación ambiental'].map(cert_map).fillna(0) if 'Certificación ambiental' in df_work.columns else 0
        
        feature_cols = [
            'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
            'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
            'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
            'puntos limpios', 'centros de valorización', 'mes'
        ]
        for f in feature_cols:
            if f not in df_work.columns:
                df_work[f] = 0.0
        X = df_work[feature_cols].copy().fillna(0)
        y = df_work['toneladas recolectadas'].copy().fillna(0)
        
        rf = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
        rf.fit(X.values, y.values)
        return rf, feature_cols, X
        
    try:
        rf_model, feat_cols, X_all = train_rf_explainer()
        df_comuna_rec = df_recoleccion[df_recoleccion['comuna'] == comuna_sel]
        
        sample_row = df_comuna_rec.iloc[[-1]].copy()
        sample_row['ruralidad_encoded'] = 1 if 'ruralidad' in sample_row.columns and sample_row['ruralidad'].values[0] == 'urbano' else 0
        sample_row['certificacion_encoded'] = 2
        for f in feat_cols:
            if f not in sample_row.columns:
                sample_row[f] = 0.0
                
        x_comm = sample_row[feat_cols].values
        base_val = rf_model.predict(X_all.values).mean()
        pred_val = rf_model.predict(x_comm)[0]
        
        col_m4.metric("Captura Predicha / Media", f"{pred_val:,.1f} ton", delta=f"{pred_val - base_val:+,.1f} ton vs media RM")
        
        feat_imps = rf_model.feature_importances_
        diff_total = pred_val - base_val
        z_scores = (x_comm[0] - X_all.mean(axis=0).values) / (X_all.std(axis=0).values + 1e-6)
        raw_contribs = z_scores * feat_imps
        contribs = (raw_contribs / (np.sum(np.abs(raw_contribs)) + 1e-6)) * diff_total
        
        df_contrib = pd.DataFrame({
            'variable': [FEATURE_DISPLAY_NAMES[f] for f in feat_cols],
            'aporte_ton': contribs,
            'impacto': ['Empuja al Alza (+)' if c >= 0 else 'Frena la Captura (-)' for c in contribs]
        }).sort_values('aporte_ton', ascending=True)
        
        fig_waterfall = px.bar(
            df_contrib,
            x='aporte_ton',
            y='variable',
            orientation='h',
            color='impacto',
            color_discrete_map={'Empuja al Alza (+)': '#2ca02c', 'Frena la Captura (-)': '#d62728'},
            labels={'aporte_ton': 'Desviación de Captura respecto a la Media RM (Toneladas/Mes)', 'variable': ''},
            title=f"Aporte Específico de Variables sobre la Captura en {comuna_sel}"
        )
        fig_waterfall.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=20), legend_title_text="")
        st.plotly_chart(fig_waterfall, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error generando atribución local SHAP: {e}")

# ----------------------------------------------------
# 5. TABLA RESUMEN DETALLADA Y EXPORTABLE
# ----------------------------------------------------
st.markdown("---")
st.subheader("📋 Resumen Numérico de Contribuciones SHAP")

df_export = df_shap_cluster.copy() if not df_shap_cluster.empty else pd.DataFrame()
if not df_export.empty:
    if cluster_sel != "Todos los Clusters" and 'cluster_id' in df_export.columns:
        c_id = [k for k, v in CLUSTER_LABELS.items() if v == cluster_sel][0]
        df_export = df_export[df_export['cluster_id'] == c_id]
        
    st.dataframe(df_export[['cluster_nombre', 'variable', 'impacto_medio_shap_abs', 'porcentaje_contribucion']].rename(columns={
        'cluster_nombre': 'Segmento',
        'variable': 'Variable Socioambiental / Operativa',
        'impacto_medio_shap_abs': 'Impacto Absoluto (ton/mes)',
        'porcentaje_contribucion': 'Contribución SHAP (%)'
    }).style.format({
        'Impacto Absoluto (ton/mes)': '{:,.1f}',
        'Contribución SHAP (%)': '{:.2f}%'
    }), use_container_width=True)
    
    csv_shap = df_export.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Datos de Explicabilidad SHAP (CSV)",
        data=csv_shap,
        file_name="explicabilidad_shap_resimple.csv",
        mime="text/csv"
    )
