const API_URL = 'http://localhost:8000';

function switchTab(tabName) {
    // Ocultar todos los tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Desactivar todos los botones
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Activar el seleccionado
    document.getElementById(`${tabName}-tab`).classList.add('active');
    event.currentTarget.classList.add('active');
}

// Lógica para Predicción Individual
document.getElementById('individual-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const input = document.getElementById('features-input').value;
    const btn = e.target.querySelector('button');
    
    // Parsear el string a array de floats
    const features = input.split(',').map(val => parseFloat(val.trim()));
    
    if (features.length !== 30 || features.some(isNaN)) {
        alert("Por favor, ingrese exactamente 30 números válidos separados por comas.");
        return;
    }
    
    btn.disabled = true;
    btn.innerText = "Analizando...";
    
    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ features })
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert(data.error);
            return;
        }
        
        // Mostrar resultado
        const resultCard = document.getElementById('individual-result');
        const badge = document.getElementById('prediction-badge');
        const prob = document.getElementById('malignant-prob');
        
        resultCard.classList.remove('hidden');
        
        if (data.prediction === 1) {
            badge.innerText = "Maligno";
            badge.className = "result-badge badge-malignant";
        } else {
            badge.innerText = "Benigno";
            badge.className = "result-badge badge-benign";
        }
        
        prob.innerText = (data.probability_malignant * 100).toFixed(2);
        
    } catch (error) {
        alert("Error de conexión. Asegúrese de que el backend esté corriendo en http://localhost:8000");
        console.error(error);
    } finally {
        btn.disabled = false;
        btn.innerText = "Analizar Paciente";
    }
});

// Lógica para Archivo CSV
const fileInput = document.getElementById('csv-file');
const fileName = document.getElementById('file-name');
const batchSubmitBtn = document.getElementById('batch-submit');

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        fileName.innerText = e.target.files[0].name;
        batchSubmitBtn.disabled = false;
    } else {
        fileName.innerText = "Ningún archivo seleccionado";
        batchSubmitBtn.disabled = true;
    }
});

batchSubmitBtn.addEventListener('click', async () => {
    const file = fileInput.files[0];
    if (!file) return;
    
    batchSubmitBtn.disabled = true;
    batchSubmitBtn.innerText = "Procesando Lote...";
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
        const response = await fetch(`${API_URL}/predict_batch`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert(data.error);
            return;
        }
        
        // Mostrar resultados generales
        document.getElementById('batch-result').classList.remove('hidden');
        document.getElementById('total-processed').innerText = data.total_processed;
        document.getElementById('total-malignant').innerText = data.malignant_count;
        document.getElementById('total-benign').innerText = data.benign_count;
        
        // Mostrar métricas si el archivo contenía etiquetas (diagnosis)
        const metricsContainer = document.getElementById('metrics-container');
        if (data.metrics) {
            metricsContainer.classList.remove('hidden');
            
            document.getElementById('metric-acc').innerText = data.metrics.accuracy.toFixed(4);
            document.getElementById('metric-prec').innerText = data.metrics.precision.toFixed(4);
            document.getElementById('metric-rec').innerText = data.metrics.recall.toFixed(4);
            document.getElementById('metric-f1').innerText = data.metrics.f1_score.toFixed(4);
            
            // Matriz de confusión
            const cm = data.metrics.confusion_matrix;
            document.getElementById('cm-tn').innerText = cm[0][0];
            document.getElementById('cm-fp').innerText = cm[0][1];
            document.getElementById('cm-fn').innerText = cm[1][0];
            document.getElementById('cm-tp').innerText = cm[1][1];
        } else {
            metricsContainer.classList.add('hidden');
        }
        
    } catch (error) {
        alert("Error de conexión con el servidor.");
        console.error(error);
    } finally {
        batchSubmitBtn.disabled = false;
        batchSubmitBtn.innerText = "Analizar Lote";
    }
});
