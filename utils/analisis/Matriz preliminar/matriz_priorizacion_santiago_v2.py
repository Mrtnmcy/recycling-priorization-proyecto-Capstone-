import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def min_max_scale(series):
    if series.max() == series.min():
        return np.zeros_like(series)
    return (series - series.min()) / (series.max() - series.min())

def calcular_matriz_priorizacion_v2(filepath):
    # 1. Cargar dataset comunal 2024
    df = pd.read_csv(filepath)
    
    # Codificación de variables cualitativas
    ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
    cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
    
    df['ruralidad_encoded'] = df['ruralidad'].map(ruralidad_map).fillna(0)
    df['certificacion_encoded'] = df['Certificación ambiental'].map(cert_map).fillna(0)
    
    # Agregación a nivel comunal (52 comunas)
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
        'toneladas recolectadas': 'sum' # Anual acumulado
    })
    
    # 2. Re-generación de Clusters (K-Means K=4) para integrar factor de complejidad comunal
    feature_cols = [
        'poblacion', 'superficie comunal', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'Cobertura de recolección', 'puntos limpios', 'centros de valorización', 'toneladas recolectadas'
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_commune[feature_cols].values)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_commune['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Factor de complejidad de costo por cluster
    # Cluster 0: Urbano Tradicional (1.0x)
    # Cluster 1: Megapobladas (1.25x - Alta escala de equipamiento y frecuencia)
    # Cluster 2: Altos Ingresos (0.85x - Alta infraestructura base previa)
    # Cluster 3: Periféricas (1.40x - Mayor distancia logística y dispersión)
    cluster_cost_factor = {0: 1.00, 1: 1.25, 2: 0.85, 3: 1.40}
    df_commune['factor_cluster'] = df_commune['cluster'].map(cluster_cost_factor)
    
    # 3. Integración de Criterios para el Score de Prioridad (0 a 100 pts)
    # C1: Volumen Proyectado / Potencial (Modelo Predictivo) [35%]
    c1_volumen = min_max_scale(df_commune['toneladas recolectadas'])
    
    # C2: Infraestructura y Equipamiento Existente [25%]
    c2_infra = min_max_scale(df_commune['puntos limpios'] + 2 * df_commune['centros de valorización'])
    
    # C3: Vulnerabilidad Social CASEN [20%]
    c3_vulnerabilidad = min_max_scale(df_commune['índice de vulnerabilidad'])
    
    # C4: Brecha de Cobertura Sin Atender (100% - Cobertura Actual) [20%]
    c4_brecha = min_max_scale(100.0 - df_commune['Cobertura de recolección'])
    
    w1, w2, w3, w4 = 0.35, 0.25, 0.20, 0.20
    df_commune['Score_Prioridad'] = (w1 * c1_volumen + w2 * c2_infra + w3 * c3_vulnerabilidad + w4 * c4_brecha) * 100.0
    
    # 4. Cálculo del Costo de Intervención (MM CLP)
    # Fórmula explícita:
    # Costo_Base = 15.0 MM CLP
    # Costo_Poblacion = 25.0 * norm(poblacion)
    # Costo_Superficie = 15.0 * norm(superficie)
    # Costo_Gap_Toneladas = 20.0 * norm(toneladas_proyectadas * (1 - Cobertura/100))
    # Costo_Intervencion = (Costo_Base + Costo_Poblacion + Costo_Superficie + Costo_Gap) * Factor_Cluster
    
    gap_toneladas = df_commune['toneladas recolectadas'] * (1.0 - df_commune['Cobertura de recolección'] / 100.0)
    norm_poblacion = min_max_scale(df_commune['poblacion'])
    norm_superficie = min_max_scale(df_commune['superficie comunal'])
    norm_gap_ton = min_max_scale(gap_toneladas)
    
    base_cost = 15.0
    cost_pop = 25.0 * norm_poblacion
    cost_surf = 15.0 * norm_superficie
    cost_gap = 20.0 * norm_gap_ton
    
    df_commune['Costo_Intervencion_MMCLP'] = (base_cost + cost_pop + cost_surf + cost_gap) * df_commune['factor_cluster']
    
    # Ordenar y asignar Ranking
    df_commune = df_commune.sort_values('Score_Prioridad', ascending=False).reset_index(drop=True)
    df_commune['Ranking'] = df_commune.index + 1
    
    # Columnas finales simplificadas (sin Presupuesto Asignado ni % Implementación)
    cols_export = [
        'Ranking', 'comuna', 'cluster', 'Score_Prioridad', 'Costo_Intervencion_MMCLP',
        'poblacion', 'superficie comunal', 'Cobertura de recolección', 'puntos limpios', 'toneladas recolectadas'
    ]
    df_export = df_commune[cols_export]
    
    # 5. Generación del Gráfico Simplificado v2
    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    fig.suptitle('Matriz de Priorización Territorial: Ranking y Costo Estimado de Intervención (RM)',
                 fontsize=15, fontweight='bold', y=1.02)
    
    top15 = df_export.head(15)
    
    # Gráfico 1: Score de Prioridad
    sns.barplot(data=top15, x='Score_Prioridad', y='comuna', palette='mako', ax=ax1)
    ax1.set_title('Top 15 Comunas Prioritarias (Score Multicriterio 0-100 pts)', fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel('Score de Prioridad (pts)', fontsize=11)
    ax1.set_ylabel('Comuna', fontsize=11)
    for c in ax1.containers:
        ax1.bar_label(c, fmt='%.1f pts', padding=3, fontsize=8.5, fontweight='bold')
        
    # Gráfico 2: Costo Estimado de Intervención
    sns.barplot(data=top15, x='Costo_Intervencion_MMCLP', y='comuna', palette='rocket', ax=ax2)
    ax2.set_title('Costo Estimado de Intervención por Comuna (MM CLP)', fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel('Costo de Intervención (Millones CLP)', fontsize=11)
    ax2.set_ylabel('')
    for c in ax2.containers:
        ax2.bar_label(c, fmt='$%.1fM', padding=3, fontsize=8.5, fontweight='bold')
        
    sns.despine(fig=fig)
    plt.tight_layout(pad=1.5)
    
    # Guardar en scratch primero
    plt.savefig('/workspace/scratch/matriz_priorizacion_santiago_v2.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    df_export.to_csv('/workspace/scratch/matriz_priorizacion_santiago_v2.csv', index=False)
    print("Versión v2 generada exitosamente en scratch.")
    return df_export

if __name__ == '__main__':
    data_path = '/workspace/artifacts/recoleccion_santiago_2024.csv'
    calcular_matriz_priorizacion_v2(data_path)
