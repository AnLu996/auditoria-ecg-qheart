# Reproducción paso a paso

Guía detallada para reproducir los experimentos de la tesis «Auditoría y localización interna de la dependencia del ECG en un modelo multimodal de preguntas y respuestas».

> **Estado:** experimentos ejecutados localmente en Windows 11 con RTX 4050 Laptop (6 GB VRAM) y 16 GB RAM. No se ha verificado una ejecución completa desde cero en otra máquina.

---

## Índice

1. [Requisitos previos](#1-requisitos-previos)
2. [Configurar el entorno conda](#2-configurar-el-entorno-conda)
3. [Token de Hugging Face](#3-token-de-hugging-face)
4. [Descargar pesos y verificar inferencia](#4-descargar-pesos-y-verificar-inferencia)
5. [Preparar datos PTB-XL](#5-preparar-datos-ptb-xl)
6. [Fase E1/E2 — Inferencia y métricas](#6-fase-e1e2--inferencia-y-métricas)
7. [Fase E3 — Consistencia ante paráfrasis](#7-fase-e3--consistencia-ante-paráfrasis)
8. [Fase E4 — Sondas lineales](#8-fase-e4--sondas-lineales)
9. [Fase E5 — Reemplazo de activaciones](#9-fase-e5--reemplazo-de-activaciones)
10. [Fase E6 — Oclusión](#10-fase-e6--oclusión)
11. [Baselines y controles de revisión](#11-baselines-y-controles-de-revisión)
12. [Resumen final](#12-resumen-final)
13. [Espacio en disco y tiempos orientativos](#13-espacio-en-disco-y-tiempos-orientativos)
14. [Archivos versionados y excluidos](#14-archivos-versionados-y-excluidos)
15. [Limitaciones conocidas](#15-limitaciones-conocidas)

---

## 1. Requisitos previos

- **GPU NVIDIA** con ≥ 6 GB VRAM y drivers CUDA 12.1 instalados.
- **Miniforge o Miniconda** instalado. Descargar desde [conda-forge.org/miniforge](https://conda-forge.org/miniforge/).
- **Git** (para clonar el repositorio si aún no está disponible localmente).
- Cuenta en [huggingface.co](https://huggingface.co) con licencia de Llama-3.2-1B-Instruct aceptada.
- Conexión a internet para descargar pesos y datos.

Verificar CUDA antes de continuar:

```powershell
nvidia-smi
```

---

## 2. Configurar el entorno conda

Desde la raíz del repositorio (`experimentos/`):

```powershell
conda env create -f .\paso1_viabilidad\setup\environment.yml
conda activate ecgqa
```

O con el script automático:

```powershell
.\paso1_viabilidad\setup\setup_env.ps1
```

Verificar la instalación:

```powershell
python .\paso1_viabilidad\scripts\01_check_env.py
```

Salida esperada en `paso1_viabilidad/resultados/01_env_check.json`:

```json
{
  "cuda_available": true,
  "vram_free_gb": 5.x,
  "ram_gb": 16,
  ...
}
```

**Criterio de éxito:** `cuda_available = true` y al menos 4 GB de VRAM libre.

---

## 3. Token de Hugging Face

Los pesos públicos de Q-HEART no requieren token. El tokenizador de **Llama-3.2-1B-Instruct** sí requiere acceso controlado.

1. Crear cuenta en [huggingface.co](https://huggingface.co).
2. Aceptar la licencia en [huggingface.co/meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).
3. Generar un token de tipo *read* en [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
4. Configurar la variable de entorno **en la sesión** (nunca en archivos del repositorio):

```powershell
$env:HF_TOKEN = 'hf_xxxxxxxxxxxxxxxxxxxx'
```

> Este token debe estar presente en cada sesión de PowerShell antes de ejecutar scripts de inferencia. No lo guardes en `.env`, `config.py` ni ningún archivo versionado.

---

## 4. Descargar pesos y verificar inferencia

```powershell
# Descarga Q-HEART (~5,7 GB) y tokenizador Llama (~100 MB)
python .\paso1_viabilidad\scripts\02_download_weights.py
```

Resultado en `paso1_viabilidad/resultados/02_download_report.json`. Los pesos se guardan en `paso1_viabilidad/data/models/`.

```powershell
# Primera inferencia sobre 2 registros de muestra
python .\paso1_viabilidad\scripts\03_first_inference.py

# Verificar que los hooks de activaciones funcionan
python .\paso1_viabilidad\scripts\04_test_hooks.py
```

Resultado en `resultados/03_inference_results.json` y `resultados/04_hooks_report.json`.

**Criterio de éxito:** el modelo produce "yes" o "no" sin agotar VRAM, y el patching de prueba cambia los logits.

---

## 5. Preparar datos PTB-XL

Los scripts deben ejecutarse en orden:

```powershell
# 5a. Descargar metadatos PTB-XL (CSV con etiquetas SCP)
python .\paso2_datos\scripts\01_download_ptbxl_meta.py

# 5b. Seleccionar atributos relevantes (NDT, LAFB, ASMI)
python .\paso2_datos\scripts\02_select_attributes.py

# 5c. Construir pares de preguntas (versión original)
python .\paso2_datos\scripts\03_build_pairs.py

# 5d. Construir pares v2 (negativos normales, semilla 42, separación por paciente)
python .\paso2_datos\scripts\03_build_pairs_v2.py
```

`pairs` (v1) se usa en `paso3_inferencia/` y `paso4_probes/`. `pairs_v2` se usa en los análisis de `revision_q1/`. Ambas versiones son necesarias.

```powershell
# 5e. Descargar señales ECG completas (puede tardar y ocupar varios GB)
python .\paso2_datos\scripts\04b_download_ptbxl_complete.py

# Alternativa: descargar solo los registros requeridos por los pares
python .\paso2_datos\scripts\04_download_ecg_records.py

# 5f. Validar que los pares tienen señal ECG asociada
python .\paso2_datos\scripts\05_validate_pairs.py
```

El resumen de cantidades y semilla se guarda en `paso2_datos/resultados/pairs_v2/pairs_summary.json`.

---

## 6. Fase E1/E2 — Inferencia y métricas

```powershell
# Inferencia sobre G1 y G2 (guarda logits_cache.json en resultados/)
python .\paso3_inferencia\scripts\01_run_inference.py

# Calcular acc_both (G1) y consistencia (G2) con intervalos de Wilson
python .\paso3_inferencia\scripts\02_analyze_metrics.py
```

Salida principal en `paso3_inferencia/resultados/`. Los archivos `logits_cache.json` son grandes y están excluidos de Git; son necesarios para los análisis de `revision_q1/`.

---

## 7. Fase E3 — Consistencia ante paráfrasis

```powershell
# Piloto sobre subconjunto pequeño de G3
python .\paso3_inferencia\scripts\03_g3_pilot.py

# Bootstrap con intervalos de confianza (1000 iteraciones, separación por paciente, semilla 42)
python .\paso3_inferencia\scripts\07_bootstrap_ci.py
python .\paso3_inferencia\scripts\08_bootstrap_patients.py
```

---

## 8. Fase E4 — Sondas lineales

```powershell
# Extraer activaciones y entrenar sondas lineales (puede tardar, guarda activations.npz)
python .\paso4_probes\scripts\01_extract_and_probe.py

# Entrenamiento con PyTorch (alternativa con más control)
python .\paso4_probes\scripts\02_probes_torch.py

# Validación de sondas
python .\paso4_probes\scripts\03_probe_validate.py

# Semillas adicionales para estabilidad
python .\paso4_probes\scripts\04_probe_seeds.py
```

> Si la extracción de activaciones se interrumpe, usa `03b_probe_finish.py` para reanudar desde un log local:
> ```powershell
> $env:PROBE_FINISH_LOG = 'ruta\al\log\interrumpido.log'
> python .\paso4_probes\scripts\03b_probe_finish.py
> ```

Los archivos `activations.npz` son grandes y están excluidos de Git.

---

## 9. Fase E5 — Reemplazo de activaciones

```powershell
# Experimento principal de patching
python .\paso5_patching\scripts\01_patch_experiment.py

# Versión v2 con análisis extendido
python .\paso5_patching\scripts\02_patch_v2.py
python .\paso5_patching\scripts\03_patch_analysis_v2.py

# E5-ext: análisis por capa y por punto del pipeline
python .\paso5_patching\scripts\04_patch_e5_extended.py
python .\paso5_patching\scripts\06_patch_analysis_extended.py

# Figuras de patching
python .\paso5_patching\scripts\05_patch_figures.py
```

Alternativamente, `run_v2.py` en la raíz del repositorio lanza la secuencia v2 completa.

---

## 10. Fase E6 — Oclusión

```powershell
# Piloto sobre subconjunto pequeño
python .\paso7_occlusion\scripts\01_occlusion_pilot.py

# Oclusión completa (puede tardar)
python .\paso7_occlusion\scripts\02_occlusion_full.py

# Generar figuras ECG con ventanas destacadas
python .\paso7_occlusion\scripts\03_ecg_figures.py
```

Las figuras se guardan en `paso7_occlusion/figuras/ecg_ejemplos/` y están versionadas en Git.

---

## 11. Baselines y controles de revisión

```powershell
# B1/B2: predicción sin señal ECG
python .\paso6_baselines\scripts\01_baselines.py

# Análisis complementarios de cierre
python .\paso6_cierre\scripts\01_baselines_analysis.py
python .\paso6_cierre\scripts\02_summary.py

# Revisión Q1 — controles adicionales (cualquier orden)
python .\revision_q1\scripts\b1_overlap_check.py        # solapamiento PTB-XL/MIMIC
python .\revision_q1\scripts\b2_g3_test_reanalysis.py   # reanálisis G3
python .\revision_q1\scripts\b3_probes_bootstrap.py     # bootstrap de sondas
python .\revision_q1\scripts\b4_dataset_stats.py        # estadísticas del conjunto
python .\revision_q1\scripts\b5_e6_analysis.py          # análisis E6 adicional

python .\revision_q1\scripts\c1_null_ecg_control.py     # C1: ECG nulo
python .\revision_q1\scripts\c2_abnormal_negatives.py   # C2: negativos anormales vs. normales
python .\revision_q1\scripts\c3_partial_patching.py     # C3: reemplazo parcial del prefijo ECG
```

Los resultados de cada control se guardan en `revision_q1/resultados/`.

---

## 12. Resumen final

```powershell
python .\resumen_cierre\01_summary.py
```

Lee los resultados de todas las fases y genera `resumen_cierre/closing_summary.json`. Este archivo está versionado en Git.

---

## 13. Espacio en disco y tiempos orientativos

| Componente | Espacio aproximado |
|---|---|
| Q-HEART pesos (fp16) | 5,7 GB |
| Tokenizador Llama | 100 MB |
| Señales PTB-XL completas | ~5–8 GB |
| Entorno conda (`ecgqa`) | 4–6 GB |
| Caché de logits (`logits_cache.json`) | 500 MB – 2 GB |
| Activaciones (`activations.npz`) | 1–3 GB |
| **Total estimado** | **~20–25 GB** |

Los tiempos dependen de la GPU y la velocidad de internet. La descarga de PTB-XL completo puede tardar 30–60 minutos. La inferencia sobre todos los pares puede tardar varias horas.

---

## 14. Archivos versionados y excluidos

**Versionados en Git:**

- Scripts Python y PowerShell (`scripts/`, `setup/`)
- Configuración del entorno (`environment.yml`)
- Figuras (`.png`, `.pdf` en `figuras/`)
- Resultados resumidos (`resultados/` seleccionados, `closing_summary.json`)
- Este archivo y el `README.md`

**Excluidos de Git** (regenerar localmente):

- `data/` — señales ECG y metadatos PTB-XL
- Pares completos en formato `.json` / `.csv`
- `logits_cache.json` — caché de inferencia
- `activations.npz` — activaciones extraídas
- `logs/` — logs de ejecución
- Checkpoints de sondas

Ver `.gitignore` para la lista completa.

---

## 15. Limitaciones conocidas

- **Pares derivados de PTB-XL:** no son el conjunto ECG-QA oficial; usan plantillas propias.
- **Negativos normales en `pairs_v2`:** los ECG negativos son `NORM=100 %`, lo que puede inducir un atajo de normalidad. Los controles C2 evalúan este efecto.
- **Separación de activaciones para sondas vs. patching:** las sondas usan agregación por media sobre la dimensión de secuencia; el patching usa el tensor completo. No son directamente comparables.
- **C3 (reemplazo parcial):** el heurístico `seq_len // 2` detecta K_int=13 posiciones en lugar de K=12 (constante arquitectónica). La 13.ª posición no está identificada.
- **Posible solapamiento PTB-XL / datos de entrenamiento de Q-HEART:** PTB-XL es una fuente pública que puede estar en los datos de pre-entrenamiento. `b1_overlap_check.py` analiza este aspecto.
- **Ejecución completa no verificada en otra máquina:** el repositorio fue desarrollado y ejecutado en una única máquina. Puede haber dependencias de rutas o versiones no documentadas.
