# Paso 1 — Viabilidad del modelo

**Objetivo:** Cargar Q-HEART y verificar que (a) responde sobre ECG, (b) permite extraer
y reemplazar activaciones internas, y (c) corre dentro de los recursos disponibles.

**Resultado esperado:** modelo y configuración experimental definidos.

---

## Secuencia de ejecución

Correr los scripts en orden desde esta carpeta con el entorno `ecgqa` activo.

```
cd experimentos\paso1_viabilidad
conda activate ecgqa

python scripts\01_check_env.py
python scripts\02_download_weights.py
python scripts\03_first_inference.py
python scripts\04_test_hooks.py
```

Todos los resultados se guardan en `resultados/`.

---

## 1. Preparar entorno

### Requisito previo: Miniforge o Miniconda

Descargar desde https://conda-forge.org/miniforge/  
Instalar con las opciones por defecto.

### Crear el entorno

```powershell
conda env create -f setup\environment.yml
conda activate ecgqa
```

O con el script automático:
```powershell
.\setup\setup_env.ps1
```

### Token de Hugging Face para el tokenizador

La descarga de los pesos públicos de Q-HEART no requiere token. Los scripts de
inferencia cargan el tokenizador de **Llama-3.2-1B-Instruct**, de acceso
controlado. Para esos scripts:

1. Crear cuenta en https://huggingface.co
2. Aceptar la licencia en https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
3. Generar un token en https://huggingface.co/settings/tokens (tipo "read")
4. Guardarlo como variable de entorno:
   ```powershell
   $env:HF_TOKEN = 'tu_token_de_lectura'
   ```

---

## 2. Script 01 — Verificar entorno

**Archivo:** `scripts/01_check_env.py`

Comprueba: versión de Python, PyTorch, disponibilidad de CUDA, VRAM, RAM y disco.
Guarda `resultados/01_env_check.json`.

**Criterio de éxito:** `cuda_available = true` y al menos 4 GB de VRAM libre.

---

## 3. Script 02 — Descargar pesos

**Archivo:** `scripts/02_download_weights.py`

Descarga desde HuggingFace Hub:
- Pesos de Q-HEART (~5.7 GB) → `data/models/qheart/`
- Tokenizador de Llama-3.2-1B → `data/models/llama-tokenizer/`
- 2 registros de PTB-XL para pruebas → `data/sample/`

Guarda `resultados/02_download_report.json`.

---

## 4. Script 03 — Primera inferencia

**Archivo:** `scripts/03_first_inference.py`

Carga Q-HEART, procesa 2 registros reales de PTB-XL con una pregunta sí/no
y registra: respuesta generada, logits de sí/no, tiempo y memoria pico.

**Criterio de éxito:** el modelo produce una respuesta coherente ("yes"/"no")
sin agotar la VRAM.

Guarda `resultados/03_inference_results.json`.

---

## 5. Script 04 — Prueba de hooks

**Archivo:** `scripts/04_test_hooks.py`

Registra hooks en:
- Salida del codificador ECG
- Salida del módulo de alineamiento
- Capas 0, 8 y 15 del LLM (Llama)

Verifica que:
1. Las formas de los tensores son las esperadas.
2. Se pueden capturar activaciones en cada punto.
3. Reemplazar las activaciones de un ejemplo por las de otro cambia los logits
   de sí/no (prueba de viabilidad del patching).

Guarda `resultados/04_hooks_report.json`.

---

## Espacio en disco necesario

| Componente              | Aprox.  |
|-------------------------|---------|
| Q-HEART pesos (fp16)    | 5.7 GB  |
| Llama tokenizador       | 100 MB  |
| Registros PTB-XL muestra| 10 MB   |
| Entorno conda           | 4–6 GB  |
| **Total**               | ~12 GB  |
