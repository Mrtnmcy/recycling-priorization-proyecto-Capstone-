# Sistema de Priorización Territorial y Predicción - ReSimple (RM)

Plataforma analítica desarrollada en Streamlit para apoyar la toma de decisiones operacionales bajo la Ley REP (Ley N° 20.920) en las 52 comunas de la Región Metropolitana de Santiago, Chile.

## Estructura del Proyecto
- `Dashboard/`: Aplicación web interactiva (`app.py` y módulos en `pages/`).
- `Databases/`: Conjuntos de datos procesados y cartografía (`comunas_rm.geojson`).
- `utils/`: Scripts de generación de insumos, respaldo en SQLite (`utils/streamlit/`) y análisis exploratorios (`utils/analisis/`).

## Cómo ejecutar localmente
1. Clonar el repositorio y crear un entorno virtual:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate

2. Instalar dependencias:
   ```bash
    pip install -r requirements.txt

4. Ejecutar la aplicación:
   ```bash
    streamlit run Dashboard/app.py


Nota: Las credenciales de acceso incluidas por defecto (`admin` / `admin123`) son solo para fines de demostración.
