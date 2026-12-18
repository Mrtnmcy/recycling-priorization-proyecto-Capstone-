import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from scipy import stats

"""
===============================================================================
 SCRIPT DE ANÁLISIS DE VARIANZA (ANOVA), Z-SCORES Y PERFIL DE CLÚSTERES (2024)
 ReSimple - Explicabilidad Territorial y Caracterización de Clústeres
===============================================================================
 Genera:
 1. anova_ranking_variables_2024.csv
 2. cluster_zscores_variables_2024.csv
 3. perfil_clusters_santiago.csv
===============================================================================
"""

CLUSTER_NAMES = {
    0: "Cluster 0: Urbanas Tradicionales (35 comunas)",
    1: "Cluster 1: Megapobladas / Alta Generación (6 comunas)",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)",
    3: "Cluster 3: Periféricas / Desafío Logístico (5 comunas)"
}

CLUSTER_SHORT_NAMES = {
    0: "C0: Tradicionales",
    1: "C1: Megapobladas",
    2: "C2: Altos Ingresos",
    3: "C3: Periféricas"
}

VARS_CONFIG = [
    ('Cobertura de recolección', 'Cobertura Recolección (%)', 'Operativa'),
    ('Años de experiencia en reciclaje', 'Años Experiencia Reciclaje', 'Cultura e Institucional'),
    ('índice de vulnerabilidad', 'Vulnerabilidad CASEN (%)', 'Socioeconómica'),
    ('poblacion', 'Población Comunal (hab)', 'Demográfica'),
    ('toneladas recolectadas', 'Toneladas Recolectadas (ton/año)', 'Operativa'),
    ('nivel educacional', 'Escolaridad Promedio (años)', 'Socioeconómica'),
    ('ingreso promedio', 'Ingreso Promedio ($/mes)', 'Socioeconómica'),
    ('centros de valorización', 'Centros de Valorización (IRAs)', 'Infraestructura'),
    ('superficie comunal', 'Superficie Comunal (km²)', 'Territorial'),
    ('puntos limpios', 'Puntos Limpios Catastrados', 'Infraestructura')
]


def resolver_ruta_bd(nombre):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(script_dir, "..", "..", "Databases", nombre),
        os.path.join(script_dir, "..", "Databases", nombre),
        os.path.join(script_dir, "Databases", nombre),
        os.path.join(script_dir, nombre),
        os.path.join("Databases", nombre),
        os.path.join(".", nombre),
        os.path.join("/workspace/artifacts", nombre),
        os.path.join("/workspace/scratch", nombre),
        nombre
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(script_dir, nombre)


def ejecutar_analisis_anova(output_dir="."):
    path_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
    df_commune = pd.read_csv(path_mat)

    # 1. ANOVA Unidireccional
    anova_records = []
    for col, display_name, cat in VARS_CONFIG:
        groups = [g[col].values for _, g in df_commune.groupby('cluster')]
        f_stat, p_val = stats.f_oneway(*groups)
        grand_mean = df_commune[col].mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
        ss_total = sum((df_commune[col] - grand_mean) ** 2)
        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
        eta_sq_pct = eta_sq * 100.0

        if eta_sq_pct >= 70:
            nivel = "Determinante Crítico (η² > 70%)"
        elif eta_sq_pct >= 50:
            nivel = "Alta Relevancia (50% - 70%)"
        else:
            nivel = "Moderada Relevancia (< 50%)"

        anova_records.append({
            'variable_raw': col,
            'variable': display_name,
            'categoria': cat,
            'f_stat': f_stat,
            'p_val': p_val,
            'eta_sq': eta_sq,
            'eta_sq_pct': eta_sq_pct,
            'nivel_relevancia': nivel
        })

    df_anova = pd.DataFrame(anova_records).sort_values('eta_sq', ascending=False).reset_index(drop=True)
    df_anova['ranking'] = df_anova.index + 1

    # 2. Z-Scores por clúster
    z_records = []
    for cid in sorted(df_commune['cluster'].unique()):
        sub = df_commune[df_commune['cluster'] == cid]
        for col, display_name, cat in VARS_CONFIG:
            mu_rm = df_commune[col].mean()
            std_rm = df_commune[col].std(ddof=0)
            mu_c = sub[col].mean()
            z = (mu_c - mu_rm) / std_rm if std_rm > 0 else 0.0
            z_records.append({
                'cluster_id': int(cid),
                'cluster_nombre': CLUSTER_NAMES.get(cid, f"Cluster {cid}"),
                'cluster_corto': CLUSTER_SHORT_NAMES.get(cid, f"C{cid}"),
                'num_comunas': len(sub),
                'variable_raw': col,
                'variable': display_name,
                'categoria': cat,
                'media_cluster': mu_c,
                'media_metropolitana': mu_rm,
                'std_metropolitana': std_rm,
                'z_score': z
            })

    df_z = pd.DataFrame(z_records)

    # 3. Perfil resumido por clúster
    agg_cols = {col: 'mean' for col, _, _ in VARS_CONFIG}
    df_perfil = df_commune.groupby('cluster', as_index=False).agg(agg_cols)
    counts = df_commune.groupby('cluster').size().to_dict()
    df_perfil['num_comunas'] = df_perfil['cluster'].map(counts)
    df_perfil['cluster_nombre'] = df_perfil['cluster'].map(CLUSTER_NAMES)

    os.makedirs(output_dir, exist_ok=True)
    df_anova.to_csv(os.path.join(output_dir, "anova_ranking_variables_2024.csv"), index=False, encoding="utf-8-sig")
    df_z.to_csv(os.path.join(output_dir, "cluster_zscores_variables_2024.csv"), index=False, encoding="utf-8-sig")
    df_perfil.to_csv(os.path.join(output_dir, "perfil_clusters_santiago.csv"), index=False, encoding="utf-8-sig")
    print("Archivos ANOVA, Z-Scores y Perfil de Clústeres generados correctamente.")


if __name__ == "__main__":
    ejecutar_analisis_anova("/workspace/scratch" if os.path.exists("/workspace/scratch") else ".")
