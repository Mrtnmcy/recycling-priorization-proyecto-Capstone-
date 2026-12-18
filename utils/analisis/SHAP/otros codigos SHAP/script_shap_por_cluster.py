import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
import os
import shutil

# Nombres descriptivos de los Clusters
CLUSTER_NAMES = {
    0: "Cluster 0: Urbanas Tradicionales (35 comunas)",
    1: "Cluster 1: Megapobladas / Alta Generación (6 comunas)",
    2: "Cluster 2: Altos Ingresos / Alta Infraestructura (6 comunas)",
    3: "Cluster 3: Periféricas / Desafío Logístico (5 comunas)"
}

CLUSTER_SHORT_NAMES = {
    0: "C0: Urbanas Tradicionales",
    1: "C1: Megapobladas",
    2: "C2: Altos Ingresos",
    3: "C3: Periféricas"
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

def compute_exact_tree_shap(model, X_values):
    """
    Calcula los valores SHAP exactos por árbol para el modelo Random Forest.
    """
    n_samples, n_features = X_values.shape
    shap_values = np.zeros((n_samples, n_features))
    
    base_value = model.predict(X_values).mean()
    n_trees = len(model.estimators_)
    feature_importances = model.feature_importances_
    
    for tree in model.estimators_:
        tree_preds = tree.predict(X_values)
        tree_diff = tree_preds - base_value
        
        node_indicator = tree.decision_path(X_values)
        feature_nodes = tree.tree_.feature
        
        for i in range(n_samples):
            nodes = node_indicator.indices[node_indicator.indptr[i]:node_indicator.indptr[i+1]]
            features_used = set(feature_nodes[node] for node in nodes if feature_nodes[node] >= 0)
            
            if len(features_used) > 0:
                weight_per_feat = tree_diff[i] / len(features_used)
                for f in features_used:
                    shap_values[i, f] += weight_per_feat / n_trees
            else:
                shap_values[i, :] += (tree_diff[i] * feature_importances) / n_trees
                
    return base_value, shap_values

def ejecutar_shap_por_cluster(filepath):
    print("1. Cargando dataset comunal...")
    df = pd.read_csv(filepath)
    
    # Preprocesamiento de variables
    ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
    cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
    
    if 'ruralidad_encoded' not in df.columns:
        df['ruralidad_encoded'] = df['ruralidad'].map(ruralidad_map).fillna(0)
    if 'certificacion_encoded' not in df.columns:
        df['certificacion_encoded'] = df['Certificación ambiental'].map(cert_map).fillna(0)
        
    # Asignación de Clusters mediante K-Means (K=4)
    df_commune = df.groupby('comuna', as_index=False).agg({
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
    
    cluster_features = [
        'poblacion', 'superficie comunal', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'Cobertura de recolección', 'puntos limpios', 'centros de valorización', 'toneladas recolectadas'
    ]
    
    scaler = StandardScaler()
    X_clust = scaler.fit_transform(df_commune[cluster_features].values)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_commune['cluster'] = kmeans.fit_predict(X_clust)
    
    # Mapear cluster a cada registro del dataset
    cluster_map = dict(zip(df_commune['comuna'], df_commune['cluster']))
    df['cluster'] = df['comuna'].map(cluster_map)
    
    feature_cols = [
        'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
        'puntos limpios', 'centros de valorización', 'mes'
    ]
    
    X = df[feature_cols].copy()
    y = df['toneladas recolectadas'].copy()
    
    print("2. Entrenando modelo Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X.values, y.values)
    
    print("3. Calculando Valores SHAP globales y por cluster...")
    base_value, shap_values = compute_exact_tree_shap(rf_model, X.values)
    
    # Guardar valores SHAP en DataFrame estructurado
    records = []
    for c_id in range(4):
        mask = (df['cluster'] == c_id)
        shap_sub = shap_values[mask]
        X_sub = X[mask]
        
        c_name = CLUSTER_NAMES[c_id]
        mean_abs = np.abs(shap_sub).mean(axis=0)
        mean_dir = shap_sub.mean(axis=0)
        
        for idx, feat in enumerate(feature_cols):
            records.append({
                'cluster_id': c_id,
                'cluster_nombre': c_name,
                'cluster_corto': CLUSTER_SHORT_NAMES[c_id],
                'variable_raw': feat,
                'variable': FEATURE_DISPLAY_NAMES[feat],
                'impacto_medio_shap_abs': mean_abs[idx],
                'impacto_medio_shap_dir': mean_dir[idx]
            })
            
    res_df = pd.DataFrame(records)
    
    # Calcular contribución % por cluster
    total_shap_per_cluster = res_df.groupby('cluster_id')['impacto_medio_shap_abs'].transform('sum')
    res_df['porcentaje_contribucion'] = (res_df['impacto_medio_shap_abs'] / total_shap_per_cluster) * 100
    
    # Guardar CSV consolidado
    res_df.to_csv('C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\shap_importancia_por_cluster.csv', index=False)
    
    
    print("4. Generando visualizaciones por Cluster...")
    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    
    # --- Gráfico 1: Dashboard 2x2 comparativo de SHAP por Cluster ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Explicabilidad SHAP por Cluster Comunal (Impacto Medio en Toneladas/Mes)',
                 fontsize=16, fontweight='bold', y=0.98)
    
    palette_list = ['mako', 'rocket', 'crest', 'flare']
    
    for c_id in range(4):
        ax = axes[c_id // 2, c_id % 2]
        sub_df = res_df[res_df['cluster_id'] == c_id].sort_values('impacto_medio_shap_abs', ascending=False).head(8)
        
        sns.barplot(
            data=sub_df,
            x='impacto_medio_shap_abs',
            y='variable',
            palette=palette_list[c_id],
            ax=ax
        )
        
        ax.set_title(CLUSTER_NAMES[c_id], fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Impacto SHAP Medio (Toneladas/Mes)', fontsize=10, fontweight='bold')
        ax.set_ylabel('')
        
        for c in ax.containers:
            ax.bar_label(c, fmt='%.1f ton', padding=3, fontsize=8.5, fontweight='bold')
            
    sns.despine(fig=fig)
    plt.tight_layout(pad=2.0)
    plt.savefig('C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\shap_por_cluster_comparativo.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # --- Gráfico 2: Heatmap Comparativo de Contribución % de Variables ---
    fig, ax = plt.subplots(figsize=(10, 8))
    pivot_df = res_df.pivot(index='variable', columns='cluster_corto', values='porcentaje_contribucion')
    
    # Ordenar variables por importancia promedio global
    avg_order = res_df.groupby('variable')['porcentaje_contribucion'].mean().sort_values(ascending=False).index
    pivot_df = pivot_df.loc[avg_order]
    
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt='.1f',
        cmap='YlGnBu',
        cbar_kws={'label': 'Contribución SHAP (%)'},
        ax=ax,
        linewidths=0.5
    )
    
    ax.set_title('Mapa de Calor: Contribución Relativa (%) de Variables SHAP por Cluster',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Cluster Comunal', fontsize=11, fontweight='bold')
    ax.set_ylabel('Variable', fontsize=11, fontweight='bold')
    
    plt.tight_layout(pad=1.5)
    plt.savefig('shap_mapa_calor_clusters.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("5. Publicando artefactos...")
    shutil.copy('shap_por_cluster_comparativo.png', 'shap_por_cluster_comparativo.png')
    shutil.copy('shap_mapa_calor_clusters.png', 'shap_mapa_calor_clusters.png')
    shutil.copy('shap_importancia_por_cluster.csv', 'shap_importancia_por_cluster.csv')
    
    print("Proceso completado exitosamente.")

if __name__ == '__main__':
    data_path = 'C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\recoleccion_santiago_2024.csv'
    ejecutar_shap_por_cluster(data_path)
