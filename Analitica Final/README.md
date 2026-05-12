# Proyecto de Clasificación de Cáncer de Mama (ML)

Este es un proyecto completo de Machine Learning que utiliza el dataset Breast Cancer Wisconsin (Diagnostic) para clasificar si un tumor es benigno o maligno basándose en características celulares.

## Estructura del Proyecto

- `/model`: Scripts para descargar datos, entrenar y evaluar los modelos (Regresión Logística y Red Neuronal - MLP), y guardar los artefactos (`model.pkl` y `scaler.pkl`).
- `/backend`: API construida con FastAPI para servir el modelo entrenado. Tiene endpoints para predicción individual y por lotes (vía CSV).
- `/frontend`: Interfaz web simple usando HTML, CSS y JavaScript vainilla. Permite ingresar datos manualmente o subir un CSV.

---

## 1. Instalación y Ejecución Local

### Paso 1: Entrenar el Modelo
Primero, necesitas instalar las dependencias de Machine Learning, descargar el dataset y generar el modelo.

```bash
cd "c:\python\Analitica Final"
pip install -r model/requirements.txt
python model/train.py
```
*Este script imprimirá las métricas de evaluación de Regresión Logística y de la Red Neuronal (MLP), guardando el mejor en la carpeta `backend`.*

### Paso 2: Levantar el Backend (API)
Inicia el servidor FastAPI.

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload
```
*La API estará disponible en `http://localhost:8000`. Puedes ver la documentación interactiva en `http://localhost:8000/docs`.*

### Paso 3: Abrir el Frontend
Simplemente abre el archivo `c:\python\Analitica Final\frontend\index.html` en tu navegador de preferencia. No requiere de un servidor para el frontend si lo abres localmente.

---

## 2. Explicación de Resultados del Modelo

Al correr `train.py`, se evalúan dos modelos. Generalmente, la Regresión Logística o el MLP obtienen resultados excelentes (Accuracy > 96%) debido a que el dataset es linealmente separable en gran medida y cuenta con buenas características numéricas.

Métricas clave:
- **Accuracy (Exactitud):** Porcentaje de aciertos totales.
- **Precision:** De todos los casos predichos como malignos, cuántos lo eran realmente.
- **Recall:** De todos los casos que eran realmente malignos, cuántos logramos detectar. *(Esta métrica es crítica en medicina, para no dejar escapar falsos negativos)*.
- **F1-Score:** Promedio armónico entre Precision y Recall.

---

## 3. Despliegue del Frontend en GitHub Pages

Para alojar la página web de forma gratuita:

1. Crea un repositorio en GitHub.
2. Sube únicamente el contenido de la carpeta `/frontend` a la rama `main`.
3. Ve a **Settings (Configuración)** del repositorio > **Pages**.
4. En **Source**, selecciona `Deploy from a branch`. Selecciona la rama `main` y guarda.
5. Tras unos minutos, tu página estará online.

*(Nota: En producción, deberás reemplazar `http://localhost:8000` en `script.js` por la URL pública de tu API desplegada, por ejemplo usando Render, Heroku o Railway para el backend)*.
