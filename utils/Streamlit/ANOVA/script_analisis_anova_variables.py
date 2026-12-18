import warnings
warnings.filterwarnings('ignore')

import os
import shutil
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

"""
===============================================================================
 SCRIPT DE ANÁLISIS DE VARIANZA (ANOVA) Y Z-SCORES COMUNALES (2024)
 ReSimple - Explicabilidad Territorial y Caracterización de Clústeres
===============================================================================
 Propósito:
 1. Evaluar el peso e importancia actual (2024) de las variables socioambientales
    y operativas para explicar la segmentación de clústeres en la RM.
 2. Calcular el ANOVA Unidireccional (Estadístico F, p-value y Eta Cuadrado η²).
 3. Calcular las medias comunales y desviaciones estandarizadas (Z-Scores)
    para obtener el "ADN Territorial" de cada clúster.
 4. Generar gráficos de alta resolución para presentación técnica ante ReSimple.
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
        os.path.join(script_dir, nombre),
        os.path.join(".", nombre),
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        os.path.join("/workspace/artifacts", nombre),
        os.path.join("/workspace/scratch", nombre)
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(script_dir, nombre)

def ejecutar_analisis_anova():
    print("=" * 80)
    print(" EJECUTANDO ANÁLISIS DE VARIANZA (ANOVA) Y Z-SCORES TERRITORIALES (2024)")
    print("=" * 80)
    
    # 1. Cargar datos
    path_rec = resolver_ruta_bd("recoleccion_santiago_52.csv")
    path_mat = resolver_ruta_bd("matriz_priorizacion_global_ajustada.csv")
    
    print(f"1. Cargando datos de recolección: {path_rec}")
    df_rec = pd.read_csv(path_rec)
    df_2024 = df_rec[df_rec['año'] == 2024].copy()
    
    print(f"   Cargando matriz de clústeres: {path_mat}")
    df_mat = pd.read_csv(path_mat)
    c_map = dict(zip(df_mat['comuna'], df_mat['cluster']))
    cn_map = dict(zip(df_mat['comuna'], df_mat['cluster_nombre']))
    
    # Agregación anual 2024 por comuna
    df_commune = df_2024.groupby('comuna', as_index=False).agg({
        'poblacion': 'first',
        'superficie comunal': 'first',
        'ingreso promedio': 'first',
        'índice de vulnerabilidad': 'first',
        'nivel educacional': 'first',
        'Años de experiencia en reciclaje': 'first',
        'Cobertura de recolección': 'first',
        'puntos limpios': 'first',
        'centros de valorización': 'first',
        'toneladas recolectadas': 'sum'
    })
    df_commune['cluster'] = df_commune['comuna'].map(c_map)
    df_commune['cluster_nombre'] = df_commune['comuna'].map(cn_map)
    
    # 2. Cálculo de ANOVA Unidireccional
    print("\n2. Calculando ANOVA Unidireccional y Varianza Explicada (Eta Cuadrado η²)...")
    anova_records = []
    
    for col, display_name, cat in VARS_CONFIG:
        groups = [df_commune[df_commune['cluster'] == k][col].dropna() for k in range(4)]
        f_stat, p_val = stats.f_oneway(*groups)
        
        overall_mean = df_commune[col].mean()
        ss_total = ((df_commune[col] - overall_mean) ** 2).sum()
        ss_between = sum(len(g) * (g.mean() - overall_mean) ** 2 for g in groups)
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        
        relevancia = "Determinante Crítico (η² > 70%)" if eta_sq >= 0.70 else (
            "Alta Relevancia (50% - 70%)" if eta_sq >= 0.50 else "Moderada Relevancia (< 50%)"
        )
        
        anova_records.append({
            'variable_raw': col,
            'variable': display_name,
            'categoria': cat,
            'f_stat': f_stat,
            'p_val': p_val,
            'eta_sq': eta_sq,
            'eta_sq_pct': eta_sq * 100.0,
            'nivel_relevancia': relevancia
        })
        
    df_anova = pd.DataFrame(anova_records).sort_values('eta_sq', ascending=False).reset_index(drop=True)
    df_anova['ranking'] = range(1, len(df_anova) + 1)
    
    print("\n" + "=" * 80)
    print("             RANKING METROPOLITANO ANOVA: PESO DE VARIABLES (2024)")
    print("=" * 80)
    for idx, r in df_anova.iterrows():
        print(f" {r['ranking']:2d}. {r['variable']:<35} | F = {r['f_stat']:7.2f} | η² = {r['eta_sq_pct']:5.1f}% | {r['nivel_relevancia']}")
    print("=" * 80)
    
    # 3. Cálculo de Z-Scores y Perfil de Clúster
    print("\n3. Calculando Desviaciones Estandarizadas (Z-Scores) por Clúster...")
    z_records = []
    
    for k in range(4):
        sub = df_commune[df_commune['cluster'] == k]
        c_name = CLUSTER_NAMES[k]
        c_short = CLUSTER_SHORT_NAMES[k]
        n_comunas = len(sub)
        
        for col, display_name, cat in VARS_CONFIG:
            m_k = sub[col].mean()
            m_tot = df_commune[col].mean()
            s_tot = df_commune[col].std()
            z_k = (m_k - m_tot) / s_tot if s_tot > 0 else 0
            
            z_records.append({
                'cluster_id': k,
                'cluster_nombre': c_name,
                'cluster_corto': c_short,
                'num_comunas': n_comunas,
                'variable_raw': col,
                'variable': display_name,
                'categoria': cat,
                'media_cluster': m_k,
                'media_metropolitana': m_tot,
                'std_metropolitana': s_tot,
                'z_score': z_k
            })
            
    df_zscores = pd.DataFrame(z_records)
    
    # Guardar CSVs en scratch
    scratch_dir = "/workspace/scratch"
    os.makedirs(scratch_dir, exist_ok=True)
    
    path_csv_anova = os.path.join(scratch_dir, "anova_ranking_variables_2024.csv")
    path_csv_z = os.path.join(scratch_dir, "cluster_zscores_variables_2024.csv")
    
    df_anova.to_csv(path_csv_anova, index=False)
    df_zscores.to_csv(path_csv_z, index=False)
    print(f"\n[OK] CSVs exportados:")
    print(f"   • {path_csv_anova}")
    print(f"   • {path_csv_z}")
    
    # 4. Generación de Gráficos de Presentación
    print("\n4. Generando gráficos de alta resolución para presentación técnica...")
    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    
    # --- GRÁFICO 1: Ranking ANOVA de Varianza Explicada (η²) ---
    fig, ax = plt.subplots(figsize=(12, 7))
    df_anova_plot = df_anova.sort_values('eta_sq_pct', ascending=True)
    
    colors = ['#2ca02c' if x >= 70 else ('#1f77b4' if x >= 50 else '#ff7f0e') for x in df_anova_plot['eta_sq_pct']]
    bars = ax.barh(df_anova_plot['variable'], df_anova_plot['eta_sq_pct'], color=colors, height=0.65, edgecolor='black', linewidth=0.8)
    
    ax.set_title('Capacidad Explicativa de Variables Territoriales (ANOVA Unidireccional 2024)\nPorcentaje de Varianza Explicada por la Segmentación (Eta Cuadrado η²)',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Varianza Explicada por Clústeres (η² %)', fontsize=11, fontweight='bold')
    ax.set_ylabel('')
    ax.set_xlim(0, 105)
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f'{w:.1f}%', ha='left', va='center', fontsize=9.5, fontweight='bold')
        
    ax.axvline(70, color='#2ca02c', linestyle='--', alpha=0.7, label='Umbral Determinante Crítico (η² ≥ 70%)')
    ax.axvline(50, color='#1f77b4', linestyle=':', alpha=0.7, label='Umbral Alta Relevancia (η² ≥ 50%)')
    ax.legend(loc='lower right', frameon=True, fontsize=9.5)
    
    sns.despine(top=True, right=True)
    plt.tight_layout()
    path_png_anova = os.path.join(scratch_dir, "anova_ranking_varianza_explicada.png")
    plt.savefig(path_png_anova, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"   • Gráfico 1 guardado: {path_png_anova}")
    
    # --- GRÁFICO 2: ADN Territorial (Z-Scores Divergentes 2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('ADN Territorial de los Clústeres ReSimple (2024)\nDesviaciones Estandarizadas (Z-Scores) respecto a la Media de la Región Metropolitana',
                 fontsize=14, fontweight='bold', y=0.98)
    
    for k in range(4):
        ax = axes[k // 2, k % 2]
        sub = df_zscores[df_zscores['cluster_id'] == k].sort_values('z_score', ascending=True)
        
        c_bar = ['#2ca02c' if z >= 0 else '#d62728' for z in sub['z_score']]
        bars = ax.barh(sub['variable'], sub['z_score'], color=c_bar, height=0.65, edgecolor='black', linewidth=0.6)
        
        ax.axvline(0, color='black', linewidth=1.2)
        ax.axvline(+1.0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(-1.0, color='gray', linestyle='--', alpha=0.5)
        
        ax.set_title(CLUSTER_NAMES[k], fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Desviación Z-Score (σ respecto a media RM)', fontsize=9.5)
        ax.set_xlim(-3.5, 3.5)
        
        for bar in bars:
            w = bar.get_width()
            align = 'left' if w >= 0 else 'right'
            offset = 0.1 if w >= 0 else -0.1
            ax.text(w + offset, bar.get_y() + bar.get_height() / 2, f'{w:+.2f}σ', ha=align, va='center', fontsize=8, fontweight='bold')
            
    sns.despine()
    plt.tight_layout(pad=2.0)
    path_png_z = os.path.join(scratch_dir, "cluster_adn_zscores_comparativo.png")
    plt.savefig(path_png_z, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"   • Gráfico 2 guardado: {path_png_z}")
    
    # --- GRÁFICO 3: Boxplots Comparativos de Variables Clave ---
    top_vars = [
        ('Cobertura de recolección', 'Cobertura Recolección (%)'),
        ('Años de experiencia en reciclaje', 'Experiencia Reciclaje (Años)'),
        ('índice de vulnerabilidad', 'Vulnerabilidad CASEN (%)'),
        ('toneladas recolectadas', 'Toneladas Recolectadas (ton/año)')
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Distribución Inter-Clúster de las Variables Más Determinantes (Línea Base 2024)',
                 fontsize=14, fontweight='bold', y=0.98)
    
    palette_clusters = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (col, d_name) in enumerate(top_vars):
        ax = axes[idx // 2, idx % 2]
        sns.boxplot(data=df_commune, x='cluster', y=col, palette=palette_clusters, ax=ax, width=0.5, boxprops=dict(alpha=0.8))
        sns.stripplot(data=df_commune, x='cluster', y=col, color='black', alpha=0.5, jitter=0.2, size=5, ax=ax)
        
        ax.set_title(d_name, fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Clúster Territorial', fontsize=10)
        ax.set_xticklabels([CLUSTER_SHORT_NAMES[i] for i in range(4)], rotation=15)
        ax.set_ylabel('')
        
    sns.despine()
    plt.tight_layout(pad=2.0)
    path_png_box = os.path.join(scratch_dir, "anova_boxplots_variables_clave.png")
    plt.savefig(path_png_box, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"   • Gráfico 3 guardado: {path_png_box}")
    
    # 5. Publicar archivos en out/
    out_dir = "/workspace/out"
    os.makedirs(out_dir, exist_ok=True)
    
    shutil.copy(path_csv_anova, os.path.join(out_dir, "anova_ranking_variables_2024.csv"))
    shutil.copy(path_csv_z, os.path.join(out_dir, "cluster_zscores_variables_2024.csv"))
    shutil.copy(path_png_anova, os.path.join(out_dir, "anova_ranking_varianza_explicada.png"))
    shutil.copy(path_png_z, os.path.join(out_dir, "cluster_adn_zscores_comparativo.png"))
    shutil.copy(path_png_box, os.path.join(out_dir, "anova_boxplots_variables_clave.png"))
    shutil.copy(__file__, os.path.join(out_dir, "script_analisis_anova_variables.py"))
    
    print("\n" + "=" * 80)
    print(" ¡ANÁLISIS ANOVA FINALIZADO Y ARTEFACTOS PUBLICADOS EN STUDIO (/workspace/out/)!")
    print("=" * 80)

if __name__ == '__main__':
    ejecutar_analisis_anova()
