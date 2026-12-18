import os
import sqlite3
import pandas as pd

"""
===============================================================================
 SCRIPT DE MIGRACIÓN Y RESPALDO A SQLITE - PLATAFORMA RESIMPLE
 Consolida los archivos CSV operativos de Databases/ y los CSV de respaldo
 analítico en utils/analisis/CSVs de respaldo/ dentro de resimple_operaciones.db
 para respaldo estructurado en utils/streamlit/ y trazabilidad del proyecto.
===============================================================================
"""

TABLAS_CSV = {
    "recoleccion_52": "recoleccion_santiago_52.csv",
    "recoleccion_13": "recoleccion_santiago_13.csv",
    "recoleccion_2024": "recoleccion_santiago_2024.csv",
    "matriz_priorizacion": "matriz_priorizacion_global_ajustada.csv",
    "ranking_proyectado_kpis_2025": "ranking_proyectado_kpis_2025.csv",
    "series_tiempo_kpis": "series_tiempo_kpis_2022_2025.csv",
    "metricas_sarimax_var": "metricas_evaluacion_sarimax_var.csv",
    "recomendacion_modelos_kpi": "recomendacion_modelos_por_kpi.csv",
    "anova_ranking_2024": "anova_ranking_variables_2024.csv",
    "cluster_zscores_2024": "cluster_zscores_variables_2024.csv",
    "perfil_clusters": "perfil_clusters_santiago.csv",
    "importancia_shap": "importancia_variables_shap.csv",
    "shap_por_cluster": "shap_importancia_por_cluster.csv",
    "evaluacion_modelos_13_52": "evaluacion_modelos_13_52.csv",
    "comparativa_modelos_5fold_cv": "comparativa_modelos_5fold_cv.csv",
    "comparativa_modelos_pca": "comparativa_modelos_pca.csv",
    "pesos_matriz_priorizacion": "pesos_matriz_priorizacion.csv",
}


def resolver_carpetas_origen():
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."

    candidatos_databases = [
        os.path.join(script_dir, "..", "..", "Databases"),
        os.path.join(script_dir, "..", "Databases"),
        os.path.join(script_dir, "Databases"),
        os.path.join("..", "Databases"),
        "Databases",
    ]

    candidatos_respaldo = [
        os.path.join(script_dir, "..", "analisis", "CSVs de respaldo"),
        os.path.join(script_dir, "..", "..", "utils", "analisis", "CSVs de respaldo"),
        os.path.join("utils", "analisis", "CSVs de respaldo"),
        os.path.join("..", "analisis", "CSVs de respaldo"),
        os.path.join("analisis", "CSVs de respaldo"),
        "CSVs de respaldo",
    ]

    rutas_validas = []

    for grupo in (candidatos_databases, candidatos_respaldo):
        for ruta in grupo:
            abs_ruta = os.path.abspath(ruta)
            if os.path.isdir(abs_ruta) and abs_ruta not in rutas_validas:
                rutas_validas.append(abs_ruta)
                break

    if not rutas_validas:
        rutas_validas.append(os.path.abspath("."))

    return rutas_validas


def buscar_archivo_csv(nombre_csv, carpetas_origen):
    for carpeta in carpetas_origen:
        ruta = os.path.join(carpeta, nombre_csv)
        if os.path.exists(ruta):
            return ruta, carpeta
    return None, None


def migrar_csvs_a_sqlite(db_output_path=None):
    carpetas_origen = resolver_carpetas_origen()
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    if db_output_path is None:
        db_output_path = os.path.join(script_dir, "resimple_operaciones.db")

    print("=" * 76)
    print(" MIGRACIÓN CONSOLIDADA DE DATASETS FINALES A SQLITE (RESPALDO)")
    print("=" * 76)
    print("Carpetas de búsqueda activas:")
    for idx, carpeta in enumerate(carpetas_origen, start=1):
        print(f"  {idx}. {carpeta}")
    print(f"Archivo SQLite de salida : {db_output_path}\n")

    conn = sqlite3.connect(db_output_path)
    migradas = 0
    omitidas = []

    for tabla, archivo_csv in TABLAS_CSV.items():
        ruta_csv, carpeta_encontrada = buscar_archivo_csv(archivo_csv, carpetas_origen)
        if ruta_csv:
            df = pd.read_csv(ruta_csv)
            df.to_sql(tabla, conn, if_exists="replace", index=False)
            origen_lbl = os.path.basename(carpeta_encontrada)
            print(f"[OK] {archivo_csv:40s} ({origen_lbl}) -> '{tabla}' ({len(df)} filas)")
            migradas += 1
        else:
            omitidas.append(archivo_csv)

    conn.commit()
    conn.close()

    print("\n" + "-" * 76)
    print(f"Resumen: {migradas} tablas migradas correctamente a {os.path.basename(db_output_path)}.")
    if omitidas:
        print(f"Archivos opcionales no encontrados: {', '.join(omitidas)}")
    print("=" * 76)


if __name__ == "__main__":
    migrar_csvs_a_sqlite()
