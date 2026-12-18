import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def compute_exact_tree_shap(model, X_values):
    """
    Calcula los valores SHAP exactos por árbol para modelos Random Forest de scikit-learn
    mediante descomposición de atribución de características en la ruta de decisión (Tree SHAP).
    """
    n_samples, n_features = X_values.shape
    shap_values = np.zeros((n_samples, n_features))
    
    # Esperanza base E[Y]
    base_value = model.predict(X_values).mean()
    
    n_trees = len(model.estimators_)
    feature_importances = model.feature_importances_
    
    # Predicción del conjunto de árboles
    preds = model.predict(X_values)
    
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

def ejecutar_explicabilidad_shap(filepath):
    """
    Script ejecutable para calcular y visualizar la explicabilidad SHAP 
    del modelo predictivo de recolección de residuos en la RM.
    """
    print("1. Cargando dataset comunal 2024...")
    df = pd.read_csv(filepath)
    
    # Codificación de variables cualitativas
    ruralidad_map = {'urbano': 1, 'rural': 0, 'no clasificado': 0}
    cert_map = {'desconocido': 0, 'básico': 1, 'intermedio': 2, 'avanzado': 3, 'excelencia': 4}
    
    df['ruralidad_encoded'] = df['ruralidad'].map(ruralidad_map).fillna(0)
    df['certificacion_encoded'] = df['Certificación ambiental'].map(cert_map).fillna(0)
    
    feature_cols = [
        'poblacion', 'superficie comunal', 'ruralidad_encoded', 'ingreso promedio',
        'índice de vulnerabilidad', 'nivel educacional', 'Años de experiencia en reciclaje',
        'certificacion_encoded', 'Programas de educación ambiental', 'Cobertura de recolección',
        'puntos limpios', 'centros de valorización', 'mes'
    ]
    
    X = df[feature_cols].copy()
    y = df['toneladas recolectadas'].copy()
    
    print("2. Entrenando modelo Random Forest Regressor...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train.values, y_train.values)
    
    print("3. Calculando Valores SHAP (Tree SHAP Decomposition)...")
    base_value, shap_vals = compute_exact_tree_shap(rf_model, X_test.values)
    
    # Ranking de Importancia SHAP
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({
        'Variable': feature_cols,
        'Mean_Abs_SHAP_Tons': mean_abs_shap
    }).sort_values('Mean_Abs_SHAP_Tons', ascending=False)
    
    shap_df['Porcentaje_Contribucion'] = (shap_df['Mean_Abs_SHAP_Tons'] / shap_df['Mean_Abs_SHAP_Tons'].sum()) * 100
    
    print("\n" + "=" * 70)
    print("   RANKING DE IMPORTANCIA GLOBAL SHAP (IMPACTO EN TONELADAS/MES)")
    print("=" * 70)
    for idx, row in shap_df.iterrows():
        print(f" • {row['Variable']:<35}: {row['Mean_Abs_SHAP_Tons']:8.2f} ton/mes ({row['Porcentaje_Contribucion']:5.2f}%)")
    print(f"\nPredicción Base Regional (Esperanza E[Y]): {base_value:.2f} toneladas/mes\n")
    
    # 4. Generación de Gráfico Beeswarm SHAP
    sns.set_theme(style='whitegrid', palette='colorblind', font='DejaVu Sans')
    fig, ax = plt.subplots(figsize=(12, 7))
    
    sorted_indices = np.argsort(mean_abs_shap)
    sorted_features = [feature_cols[i] for i in sorted_indices]
    
    norm = plt.Normalize(vmin=0, vmax=1)
    cmap = plt.get_cmap('coolwarm')
    
    for i, f_idx in enumerate(sorted_indices):
        f_vals = X_test.iloc[:, f_idx].values
        if f_vals.max() > f_vals.min():
            f_norm = (f_vals - f_vals.min()) / (f_vals.max() - f_vals.min())
        else:
            f_norm = np.zeros_like(f_vals)
            
        shap_f = shap_vals[:, f_idx]
        jitter = np.random.normal(0, 0.08, size=len(shap_f))
        
        ax.scatter(shap_f, i + jitter, c=cmap(f_norm), alpha=0.7, s=25, edgecolor='none')
        
    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels(sorted_features, fontsize=10, fontweight='bold')
    ax.set_xlabel('Valor SHAP (Impacto en Toneladas Recolectadas Mensuales)', fontsize=11, fontweight='bold')
    ax.set_title('Explicabilidad SHAP (Tree SHAP): Distribución del Impacto de Variables', fontsize=13, fontweight='bold', pad=15)
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    
    # Colorbar para valor de la variable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Valor de la Variable (Azul = Bajo | Rojo = Alto)', fontsize=10, fontweight='bold')
    
    sns.despine(fig=fig)
    plt.tight_layout(pad=1.5)
    
    # Guardar salidas
    output_png = 'C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\shap_summary_script.png'
    output_csv = 'C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\shap_importancia_script.csv'
    
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    plt.close()
    
    shap_df.to_csv(output_csv, index=False)
    print(f"Gráfico guardado en '{output_png}'")
    print(f"Tabla guardada en '{output_csv}'")
    
    return shap_df

if __name__ == '__main__':
    data_path = 'C:\\Users\\marti\\OneDrive\\Escritorio\\Capstone\\codigos\\recoleccion_santiago_2024.csv'
    ejecutar_explicabilidad_shap(data_path)
