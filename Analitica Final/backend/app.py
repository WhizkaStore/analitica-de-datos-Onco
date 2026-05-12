from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import io
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

app = FastAPI(title="Breast Cancer Prediction API")

# Configurar CORS para permitir que el frontend se comunique con el backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En producción, limitar esto a la URL del frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar el modelo y el escalador
base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, 'model.pkl')
scaler_path = os.path.join(base_dir, 'scaler.pkl')

model = None
scaler = None

@app.on_event("startup")
def load_artifacts():
    global model, scaler
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print("Modelo y escalador cargados exitosamente.")
    else:
        print("Advertencia: No se encontró model.pkl o scaler.pkl. Ejecute train.py primero.")

# Definir la estructura de los datos de entrada para predicción individual
class PredictionRequest(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(request: PredictionRequest):
    if not model or not scaler:
        return {"error": "El modelo no está disponible."}
        
    if len(request.features) != 30:
        return {"error": f"Se esperaban 30 características, se recibieron {len(request.features)}"}
        
    # Convertir a numpy array y hacer reshape para un solo ejemplo
    features_array = np.array(request.features).reshape(1, -1)
    
    # Escalar
    features_scaled = scaler.transform(features_array)
    
    # Predecir
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1] # Probabilidad de ser maligno
    
    result = "Maligno" if prediction == 1 else "Benigno"
    
    return {
        "prediction": int(prediction),
        "result": result,
        "probability_malignant": float(probability)
    }

@app.post("/predict_batch")
async def predict_batch(file: UploadFile = File(...)):
    if not model or not scaler:
        return {"error": "El modelo no está disponible."}
        
    contents = await file.read()
    df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    
    # Verificar si tiene la columna diagnosis (para evaluación)
    has_labels = 'diagnosis' in df.columns
    
    if has_labels:
        y_true = df['diagnosis'].map({'M': 1, 'B': 0, 1: 1, 0: 0}).fillna(-1).astype(int)
        # Asegurarnos de que no hay -1 (por si el formato es distinto)
        if -1 in y_true.values:
             has_labels = False # Ignoramos las etiquetas si hay formato incorrecto
        
    # Eliminar columnas no predictivas si existen
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    if 'diagnosis' in df.columns:
        X = df.drop('diagnosis', axis=1)
    else:
        X = df
        
    # Si las columnas no son exactamente 30, podría haber error
    if X.shape[1] != 30:
        return {"error": f"El archivo debe tener 30 características. Encontradas: {X.shape[1]}"}
        
    # Escalar
    X_scaled = scaler.transform(X)
    
    # Predecir
    predictions = model.predict(X_scaled)
    
    results = {
        "total_processed": len(predictions),
        "malignant_count": int(sum(predictions == 1)),
        "benign_count": int(sum(predictions == 0)),
        "predictions": predictions.tolist()
    }
    
    # Si teníamos etiquetas, calcular métricas
    if has_labels:
        acc = accuracy_score(y_true, predictions)
        prec = precision_score(y_true, predictions)
        rec = recall_score(y_true, predictions)
        f1 = f1_score(y_true, predictions)
        cm = confusion_matrix(y_true, predictions).tolist()
        
        results["metrics"] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm
        }
        
    return results

@app.get("/")
def read_root():
    return {"message": "API de Diagnóstico de Cáncer de Mama funcionando"}
