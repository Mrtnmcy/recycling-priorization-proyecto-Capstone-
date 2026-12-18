"""
========================================================================================
  SCRIPT DE GENERACIÓN: MATRIZ DE PRIORIZACIÓN GLOBAL AJUSTADA Y RANKING INTRA-CLUSTER
  Proyecto Académico ReSimple - Modelo de Priorización Territorial de Recolección
========================================================================================
  Propósito:
  1. Integrar las variables operativas y socioambientales de las 52 comunas de la RM.
  2. Implementar la metodología de Análisis de Decisión Multicriterio (AHP de Saaty)
     con opción de Ponderación Adaptativa por Clúster.
  3. Aplicar el Factor de Complejidad Territorial por Clúster Comunal.
  4. Generar el dataset consolidado 'matriz_priorizacion_global_ajustada.csv' y gráficos.
========================================================================================
"""

import os
import sys
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------------------
# 1. Función para resolver rutas de forma inteligente (local, databases, script dir)
# --------------------------------------------------------------------------------------
def resolver_ruta_bd(nombre):
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(script_dir, nombre),
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre),
        os.path.join("..", "Databases", nombre),
        os.path.join("Databases", nombre),
        os.path.join(".", nombre),
        os.path.join("/workspace/artifacts", nombre),
        os.path.join("/workspace/knowledge", nombre)
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    return os.path.join(script_dir, nombre)

def min_max(serie):
    """Escalamiento Min-Max a rango 0 - 100 pts."""
    s_min = serie.min()
    s_max = serie.max()
    if s_max == s_min:
        return pd.Series(50.0, index=serie.index)
    return (serie - s_min) / (s_max - s_min) * 100.0

def generar_matriz_priorizacion(export_sqlite=True):
    print("="*80)
    print(" GENERANDO MATRIZ DE PRIORIZACIÓN TERRITORIAL (ReSimple RM - 52 COMUNAS)")
    print("="*80)
    
    # Intentar cargar matriz preexistente o reconstruir desde recolección 2024
    path_mat = resolver_ruta_bd('matriz_priorizacion_global_ajustada.csv')
    path_rec = resolver_ruta_bd('recoleccion_santiago_2024.csv')
    path_rec52 = resolver_ruta_bd('recoleccion_santiago_52.csv')
    
    if os.path.exists(path_mat):
        print(f"Cargando matriz existente desde: {path_mat}")
        df = pd.read_csv(path_mat)
    else:
        print(f"Construyendo matriz desde base comunal 2024...")
        src_rec = path_rec if os.path.exists(path_rec) else path_rec52
        df_raw = pd.read_csv(src_rec)
        
        # Filtrar año 2024 si viene en serie multianual
        if 'año' in df_raw.columns:
            df_raw = df_raw[df_raw['año'] == 2024]
            
        group_cols = ['comuna']
        agg_dict = {
            'poblacion': 'first',
            'superficie comunal': 'first',
            'ingreso promedio': 'first',
            'índice de vulnerabilidad': 'first',
            'nivel educacional': 'first',
            'Años de experiencia en reciclaje': 'first',
            'Cobertura de recolección': 'mean',
            'puntos limpios': 'max',
            'centros de valorización': 'max',
            'toneladas recolectadas': 'sum'
        }
        df = df_raw.groupby(group_cols, as_index=False).agg(agg_dict)
        
        # Mapeo de clusters K-Means consolidado
        CLUSTER_MAP = {
            'Puente Alto': 2, 'Maipú': 2, 'San Bernardo': 2, 'Peñalolén': 2, 'Santiago': 2, 'La Florida': 2,
            'Ñuñoa': 1, 'Las Condes': 1, 'La Reina': 1, 'Lo Barnechea': 1, 'Providencia': 1, 'Vitacura': 1,
            'San José de Maipo': 3, 'Alhué': 3, 'San Pedro': 3, 'María Pinto': 3, 'Tiltil': 3
        }
        df['cluster'] = df['comuna'].map(lambda c: CLUSTER_MAP.get(c, 0))
        
        CLUSTER_LABELS = {
            0: "Cluster 0: Urbanas Tradicionales",
            1: "Cluster 1: Megapobladas",
            2: "Cluster 2: Altos Ingresos",
            3: "Cluster 3: Periféricas / Extensas"
        }
        df['cluster_nombre'] = df['cluster'].map(CLUSTER_LABELS)

    # ----------------------------------------------------------------------------------
    # 2. Factores de Complejidad y Ponderaciones AHP
    # ----------------------------------------------------------------------------------
    COMPLEJIDAD_MAP = {
        0: 1.00,  # Urbanas Tradicionales (Neutro)
        1: 1.15,  # Megapobladas (+15% urgencia volumen REP)
        2: 0.90,  # Altos Ingresos (-10% alta infraestructura preexistente)
        3: 1.10   # Periféricas (+10% equidad y extensión territorial)
    }
    df['Factor_Complejidad'] = df['cluster'].map(COMPLEJIDAD_MAP).fillna(1.0)
    
    # Normalización de Criterios Base (0 - 100)
    c1_ton = min_max(df['toneladas recolectadas'])
    c2_infra = min_max(df['puntos limpios'] + df['centros de valorización'])
    c3_vuln = min_max(df['índice de vulnerabilidad'])
    c4_brecha = min_max(100.0 - df['Cobertura de recolección'])
    
    # Score Base AHP Estandarizado (35% - 25% - 20% - 20%)
    if 'Score_Base' not in df.columns:
        df['Score_Base'] = (0.35 * c1_ton) + (0.25 * c2_infra) + (0.20 * c3_vuln) + (0.20 * c4_brecha)
        
    # Score Global Ajustado por Factor de Complejidad
    df['Score_Ajustado'] = df['Score_Base'] * df['Factor_Complejidad']
    
    # Ranking Global Ordenado
    df = df.sort_values('Score_Ajustado', ascending=False).reset_index(drop=True)
    df['Ranking_Global_Ajustado'] = range(1, len(df) + 1)
    
    # ----------------------------------------------------------------------------------
    # 3. Exportar Archivo CSV Consolidado
    # ----------------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    out_csv = os.path.join(out_dir, 'matriz_priorizacion_global_ajustada.csv')
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] CSV exportado exitosamente en: {out_csv}")
    
    # Guardar en SQLite si está habilitado
    if export_sqlite:
        db_path = resolver_ruta_bd('resimple_operaciones.db')
        try:
            conn = sqlite3.connect(db_path)
            df.to_sql('matriz_priorizacion', conn, if_exists='replace', index=False)
            conn.close()
            print(f"[OK] Tabla 'matriz_priorizacion' sincronizada en SQLite: {db_path}")
        except Exception as e:
            print(f"[Aviso] No se pudo escribir en SQLite ({e}). Continuando...")

    # ----------------------------------------------------------------------------------
    # 4. Generar Gráfico del Ranking Global Ajustado
    # ----------------------------------------------------------------------------------
    sns.set_theme(style='whitegrid', font='DejaVu Sans')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), gridspec_kw={'width_ratios': [1.1, 1.3]})
    fig.suptitle('Matriz Multicriterio ReSimple: Ranking Global Ajustado por Complejidad Territorial',
                 fontsize=15, fontweight='bold', y=0.98)

    top15 = df.head(15).copy()

    # Panel 1: Top 15 Comunas Score Ajustado
    sns.barplot(data=top15, x='Score_Ajustado', y='comuna', palette='mako', ax=ax1)
    ax1.set_title('Top 15 Comunas Prioritarias de la RM\n(Score Ajustado por Multiplicador de Clúster)',
                  fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel('Score Ajustado de Prioridad (pts)', fontweight='bold')
    ax1.set_ylabel('Comuna', fontweight='bold')
    ax1.set_xlim(0, 85)
    for c in ax1.containers:
        ax1.bar_label(c, fmt='%.1f pts', padding=4, fontsize=9, fontweight='bold')

    # Panel 2: Comparativa Base vs Ajustado
    df_melt = top15.melt(id_vars=['comuna'], value_vars=['Score_Base', 'Score_Ajustado'],
                         var_name='Tipo_Score', value_name='Puntaje')
    df_melt['Tipo_Score'] = df_melt['Tipo_Score'].map({
        'Score_Base': 'Score Base (AHP)',
        'Score_Ajustado': 'Score Ajustado (x Factor)'
    })

    palette_scores = {'Score Base (AHP)': '#7b2cbf', 'Score Ajustado (x Factor)': '#f77f00'}
    sns.barplot(data=df_melt, x='Puntaje', y='comuna', hue='Tipo_Score',
                palette=palette_scores, ax=ax2)
    ax2.set_title('Efecto del Ponderador de Complejidad (Base vs Ajustado)',
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel('Puntaje (0 a 100 pts)', fontweight='bold')
    ax2.set_ylabel('')
    ax2.set_xlim(0, 85)
    ax2.legend(loc='lower right', frameon=True, fontsize=10)

    # Etiquetas de datos
    for c in ax2.containers:
        ax2.bar_label(c, fmt='%.1f pts', padding=3, fontsize=8, fontweight='bold')

    sns.despine(fig=fig)
    plt.tight_layout(pad=2.0)
    
    out_png = os.path.join(out_dir, 'matriz_ranking_global_ajustado.png')
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[OK] Gráfico exportado exitosamente en: {out_png}")
    print("="*80)

if __name__ == '__main__':
    generar_matriz_priorizacion()
