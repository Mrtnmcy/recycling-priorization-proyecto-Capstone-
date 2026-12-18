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

from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

def resolver_ruta_bd(nombre):
    """
    Resuelve la ruta del archivo dataset priorizando:
    1. La misma carpeta donde reside este script (os.path.dirname(__file__)).
    2. Directorio de trabajo actual (./).
    3. Carpeta 'Databases' local en Windows.
    4. Fallbacks relativos habituales.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    posibles = [
        os.path.join(script_dir, nombre),
        os.path.join('.', nombre),
        os.path.join(r"C:\Users\marti\OneDrive\Escritorio\Capstone\recycling-priorization-dashboard-main\Databases", nombre),
        os.path.join('..', 'Databases', nombre),
        os.path.join('Databases', nombre),
        os.path.join('/workspace/artifacts', nombre),
        os.path.join('/workspace/scratch', nombre),
        nombre
    ]
    for p in posibles:
        if os.path.exists(p):
            return p
    # Default: en la misma carpeta del script
    return os.path.join(script_dir, nombre)

def prepare_data(df):
    """
    Prepara la matriz de características X y el vector objetivo y
    realizando la codificación cualitativa y la división temporal:
    - Train: 2022, 2023 y primer semestre del año más reciente (Meses 1 a 6)
    - Test: Segundo semestre del año más reciente (Meses 7 a 12)
    """
    df = df.copy()
    ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
    cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
    
    df['ruralidad_encoded'] = df['ruralidad'].map(ruralidad_map).fillna(0)
    df['certificacion_encoded'] = df['Certificación ambiental'].map(cert_map).fillna(0)
    
    feature_cols = [
        'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
        'puntos limpios', 'centros de valorización', 'mes', 'año'
    ]
    
    # Detectar dinámicamente el año de evaluación más reciente (ej. 2024)
    eval_year = int(df['año'].max())
    train_mask = (df['año'] < eval_year) | ((df['año'] == eval_year) & (df['mes'] <= 6))
    test_mask = (df['año'] == eval_year) & (df['mes'] >= 7)
    
    X_train = df.loc[train_mask, feature_cols]
    y_train = df.loc[train_mask, 'toneladas recolectadas']
    X_test = df.loc[test_mask, feature_cols]
    y_test = df.loc[test_mask, 'toneladas recolectadas']
    
    return X_train, y_train, X_test, y_test, eval_year

def evaluar_algoritmos_13_52():
    path13 = resolver_ruta_bd('recoleccion_santiago_13.csv')
    path52 = resolver_ruta_bd('recoleccion_santiago_52.csv')
    
    print(f"1. Cargando datasets:")
    print(f"   • 13 Comunas: {path13}")
    print(f"   • 52 Comunas: {path52}")
    
    df13 = pd.read_csv(path13)
    df52 = pd.read_csv(path52)
    
    X_tr13, y_tr13, X_te13, y_te13, eval_year = prepare_data(df13)
    X_tr52, y_tr52, X_te52, y_te52, _ = prepare_data(df52)
    
    print(f"\n   -> Partición temporal detectada: Train (< {eval_year} y {eval_year}-1H) | Test ({eval_year}-2H)")
    print(f"   -> Filas Train 13: {len(X_tr13)}, Test 13: {len(X_te13)}")
    print(f"   -> Filas Train 52: {len(X_tr52)}, Test 52: {len(X_te52)}")
    
    models = {
        'Regresión Lineal': LinearRegression(),
        'Ridge Regression': Ridge(alpha=100.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Hist Gradient Boosting': HistGradientBoostingRegressor(random_state=42)
    }
    if HAS_XGB:
        models['XGBoost'] = XGBRegressor(n_estimators=100, random_state=42, learning_rate=0.1)
        
    results = []
    
    print("\n2. Evaluando algoritmos en Dataset 13 Comunas (Benchmark Continuo)...")
    for name, model in models.items():
        model.fit(X_tr13, y_tr13)
        preds = model.predict(X_te13)
        
        r2 = r2_score(y_te13, preds)
        mae = mean_absolute_error(y_te13, preds)
        rmse = root_mean_squared_error(y_te13, preds)
        wmape = (np.sum(np.abs(y_te13 - preds)) / np.sum(y_te13)) * 100.0
        
        results.append({
            'Dataset': '13 Comunas (Real)',
            'Algoritmo': name,
            'R2_Score': r2,
            'MAE_Ton': mae,
            'RMSE_Ton': rmse,
            'WMAPE_%': wmape
        })
        
    print("3. Evaluando algoritmos en Dataset 52 Comunas (Metropolitano Extendido)...")
    for name, model in models.items():
        model.fit(X_tr52, y_tr52)
        preds = model.predict(X_te52)
        
        r2 = r2_score(y_te52, preds)
        mae = mean_absolute_error(y_te52, preds)
        rmse = root_mean_squared_error(y_te52, preds)
        wmape = (np.sum(np.abs(y_te52 - preds)) / np.sum(y_te52)) * 100.0
        
        results.append({
            'Dataset': '52 Comunas (Metropolitano)',
            'Algoritmo': name,
            'R2_Score': r2,
            'MAE_Ton': mae,
            'RMSE_Ton': rmse,
            'WMAPE_%': wmape
        })
        
    df_results = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print(f"         TABLA COMPARATIVA DE MODELOS PREDICTIVOS (TEST {eval_year}-2H)")
    print("="*80)
    print(df_results.to_string(index=False))
    
    # 4. Generación de Gráfico Comparativo
    output_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    # Si estamos en entorno de sandbox, asegurar scratch
    if os.path.exists('/workspace/scratch'):
        scratch_dir = '/workspace/scratch'
    else:
        scratch_dir = output_dir

    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Evaluación de Algoritmos Predictivos: 13 Comunas (Real) vs 52 Comunas (Metropolitano)\nEvaluación Temporal en Test Set ({eval_year}-2H)',
                 fontsize=14, fontweight='bold', y=1.03)
    
    # Gráfico 1: R2 Score
    sns.barplot(data=df_results, x='Algoritmo', y='R2_Score', hue='Dataset', palette='mako', ax=ax1)
    ax1.set_title('Precisión R² (Bondad de Ajuste)', fontsize=12, fontweight='bold', pad=12)
    ax1.set_ylabel('R² Score (0.0 a 1.0)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('')
    ax1.set_ylim(0.80, 1.02)
    ax1.tick_params(axis='x', rotation=30)
    for c in ax1.containers:
        ax1.bar_label(c, fmt='%.3f', padding=2, fontsize=8)
        
    # Gráfico 2: MAE (Error Absoluto Medio en Toneladas)
    sns.barplot(data=df_results, x='Algoritmo', y='MAE_Ton', hue='Dataset', palette='rocket', ax=ax2)
    ax2.set_title('Error Absoluto Medio (MAE en Toneladas/Mes)', fontsize=12, fontweight='bold', pad=12)
    ax2.set_ylabel('MAE (Toneladas/Mes)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('')
    ax2.tick_params(axis='x', rotation=30)
    for c in ax2.containers:
        ax2.bar_label(c, fmt='%.1f t', padding=2, fontsize=8)
        
    sns.despine(fig=fig)
    plt.tight_layout(pad=1.5)
    
    out_csv = os.path.join(scratch_dir, 'evaluacion_modelos_13_52.csv')
    out_png = os.path.join(scratch_dir, 'comparativa_modelos_13_vs_52.png')
    
    df_results.to_csv(out_csv, index=False)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Publicar si out/ existe
    if os.path.exists('C:\Users\marti\OneDrive\Escritorio\Capstone\codigos\Modelo predictivo'):
        shutil.copy(out_csv, 'C:\Users\marti\OneDrive\Escritorio\Capstone\codigos\Modelo predictivo\evaluacion_modelos_13_52.csv')
        shutil.copy(out_png, 'C:\Users\marti\OneDrive\Escritorio\Capstone\codigos\Modelo predictivo\comparativa_modelos_13_vs_52.png')
        if os.path.abspath(__file__) != os.path.abspath('C:\Users\marti\OneDrive\Escritorio\Capstone\codigos\Modelo predictivo\script_evaluacion_modelos_13_52.py'):
            shutil.copy(os.path.abspath(__file__), 'C:\Users\marti\OneDrive\Escritorio\Capstone\codigos\Modelo predictivo\script_evaluacion_modelos_13_52.py')
    
    print(f"\n¡Ejecución finalizada con éxito! Archivos guardados en '{scratch_dir}'.")
    return df_results

if __name__ == '__main__':
    evaluar_algoritmos_13_52()
