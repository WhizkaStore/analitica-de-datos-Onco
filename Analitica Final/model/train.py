import pandas as pd
import numpy as np
import requests
import io
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    print("Descargando el dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
    response = requests.get(url)
    if response.status_code != 200:
        print("Error descargando los datos")
        return
    
    # Nombres de las columnas según la documentación de UCI
    column_names = [
        "id", "diagnosis", "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
        "smoothness_mean", "compactness_mean", "concavity_mean", "concave_points_mean",
        "symmetry_mean", "fractal_dimension_mean", "radius_se", "texture_se", "perimeter_se",
        "area_se", "smoothness_se", "compactness_se", "concavity_se", "concave_points_se",
        "symmetry_se", "fractal_dimension_se", "radius_worst", "texture_worst", "perimeter_worst",
        "area_worst", "smoothness_worst", "compactness_worst", "concavity_worst", "concave_points_worst",
        "symmetry_worst", "fractal_dimension_worst"
    ]
    
    df = pd.read_csv(io.StringIO(response.text), names=column_names)
    print("Dataset cargado exitosamente. Forma:", df.shape)
    
    # Procesamiento de datos
    # Convertir variable objetivo: M (maligno) -> 1, B (benigno) -> 0
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    # Separar características (X) de la variable objetivo (y), descartamos 'id'
    X = df.drop(['id', 'diagnosis'], axis=1)
    y = df['diagnosis']
    
    # Separar en entrenamiento y prueba (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Escalar los datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n--- Entrenando Regresión Logística ---")
    log_reg = LogisticRegression(random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    
    print("--- Entrenando Red Neuronal (MLP) ---")
    # Arquitectura simple: 2 capas ocultas de 64 y 32 neuronas
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
    mlp.fit(X_train_scaled, y_train)
    
    # Evaluación
    models = {
        "Regresión Logística": log_reg,
        "Red Neuronal (MLP)": mlp
    }
    
    best_model = None
    best_f1 = -1
    best_model_name = ""
    
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\nResultados para {name}:")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print("Matriz de Confusión:\n", cm)
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    print(f"\nEl mejor modelo según F1-Score es: {best_model_name}")
    
    # Guardar el modelo y el escalador en la carpeta ../backend
    # Asegurarnos de que el directorio backend exista
    backend_dir = os.path.join(os.path.dirname(__file__), '..', 'backend')
    os.makedirs(backend_dir, exist_ok=True)
    
    model_path = os.path.join(backend_dir, 'model.pkl')
    scaler_path = os.path.join(backend_dir, 'scaler.pkl')
    
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Modelo y escalador guardados en {backend_dir}")

if __name__ == "__main__":
    main()
