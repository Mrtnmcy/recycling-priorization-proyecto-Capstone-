import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linprog

def calcular_matriz_priorizacion(filepath):
    # 1. Cargar dataset comunal
    df = pd.read_csv(filepath)
    
    # Codificación de variables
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
        'toneladas recolectadas': 'sum' # Anual 2024
    })
    
    # 2. Normalización Min-Max [0, 1] de Criterios
    def min_max_scale(series):
        if series.max() == series.min():
            return np.zeros_like(series)
        return (series - series.min()) / (series.max() - series.min())
    
    # Criterio 1: Potencial de Captura (Volumen de Residuos - Toneladas) [Peso = 0.35]
    c1_volumen = min_max_scale(df_commune['toneladas recolectadas'])
    
    # Criterio 2: Brecha e Infraestructura Existente (Puntos Limpios + Centros) [Peso = 0.25]
    c2_infra = min_max_scale(df_commune['puntos limpios'] + 2 * df_commune['centros de valorización'])
    
    # Criterio 3: Equidad Social / Vulnerabilidad CASEN [Peso = 0.20]
    c3_vulnerabilidad = min_max_scale(df_commune['índice de vulnerabilidad'])
    
    # Criterio 4: Brecha de Cobertura (100% - Cobertura Actual) [Peso = 0.20]
    c4_brecha_cobertura = min_max_scale(100.0 - df_commune['Cobertura de recolección'])
    
    # Cálculo del Score Multicriterio Ponderado (0 a 100)
    w1, w2, w3, w4 = 0.35, 0.25, 0.20, 0.20
    score_raw = (w1 * c1_volumen + w2 * c2_infra + w3 * c3_vulnerabilidad + w4 * c4_brecha_cobertura) * 100
    df_commune['Score_Prioridad'] = score_raw
    
    # Ordenar Ranking de Priorización
    df_commune = df_commune.sort_values('Score_Prioridad', ascending=False).reset_index(drop=True)
    df_commune['Ranking'] = df_commune.index + 1
    
    # 3. Optimización con Programación Lineal (Asignación de Presupuesto)
    # Ejemplo: Presupuesto total de inversión = $1.500 Millones CLP
    # Costo base de intervención comunal = Proporcional a superficie y población
    presupuesto_total = 1500.0 # Millones CLP
    
    # Costo estimado por comuna (MM CLP)
    costo_intervencion = 15.0 + 10.0 * min_max_scale(df_commune['superficie comunal']) + 20.0 * min_max_scale(df_commune['poblacion'])
    df_commune['Costo_Intervencion_MMCLP'] = costo_intervencion
    
    # Formulación Linprog: Maximizar Suma(Score_i * X_i) => Minimizar -Suma(Score_i * X_i)
    c_objective = -df_commune['Score_Prioridad'].values
    A_ub = [df_commune['Costo_Intervencion_MMCLP'].values]
    b_ub = [presupuesto_total]
    bounds = [(0, 1) for _ in range(len(df_commune))] # X_i entre 0 (0%) y 1 (100% de implementación)
    
    res_opt = linprog(c_objective, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    
    df_commune['Porcentaje_Inversion_Asignado'] = res_opt.x * 100.0
    df_commune['Presupuesto_Asignado_MMCLP'] = res_opt.x * df_commune['Costo_Intervencion_MMCLP']
    
    # 4. Generación de Gráficos de Priorización
    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    fig.suptitle('Matriz de Priorización Territorial y Optimización de Inversiones (ReSimple RM)',
                 fontsize=15, fontweight='bold', y=1.02)
    
    # Gráfico 1: Top 15 Comunas con Mayor Prioridad Multicriterio
    top15 = df_commune.head(15)
    sns.barplot(data=top15, x='Score_Prioridad', y='comuna', palette='crest', ax=ax1)
    ax1.set_title('Top 15 Comunas Prioritarias (Score Multicriterio)', fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel('Score de Prioridad (0 a 100)', fontsize=11)
    ax1.set_ylabel('Comuna', fontsize=11)
    for c in ax1.containers:
        ax1.bar_label(c, fmt='%.1f pts', padding=3, fontsize=8.5, fontweight='bold')
        
    # Gráfico 2: Asignación de Presupuesto Óptimo por Programación Lineal
    top_inversion = df_commune[df_commune['Presupuesto_Asignado_MMCLP'] > 0.1].head(15)
    sns.barplot(data=top_inversion, x='Presupuesto_Asignado_MMCLP', y='comuna', palette='viridis', ax=ax2)
    ax2.set_title('Asignación de Presupuesto Óptimo (Programación Lineal MM CLP)', fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel('Presupuesto Asignado (Millones CLP)', fontsize=11)
    ax2.set_ylabel('')
    for c in ax2.containers:
        ax2.bar_label(c, fmt='$%.1fM', padding=3, fontsize=8.5, fontweight='bold')
        
    sns.despine(fig=fig)
    plt.tight_layout(pad=1.5)
    
    # Guardar Artefactos
    output_png = '/workspace/scratch/matriz_priorizacion_santiago.png'
    output_csv = '/workspace/scratch/matriz_priorizacion_santiago.csv'
    
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    plt.close()
    
    df_commune.to_csv(output_csv, index=False)
    
    print("="*75)
    print("   RESULTADOS DE LA MATRIZ DE PRIORIZACIÓN TERRITORIAL (TOP 10)")
    print("="*75)
    print(df_commune[['Ranking', 'comuna', 'Score_Prioridad', 'Costo_Intervencion_MMCLP', 'Presupuesto_Asignado_MMCLP', 'Porcentaje_Inversion_Asignado']].head(10).to_string(index=False))
    print(f"\nPresupuesto Total Utilizado: ${df_commune['Presupuesto_Asignado_MMCLP'].sum():.2f} MM CLP / ${presupuesto_total:.2f} MM CLP")
    
    return df_commune

if __name__ == '__main__':
    data_path = '/workspace/artifacts/recoleccion_santiago_2024.csv'
    calcular_matriz_priorizacion(data_path)
