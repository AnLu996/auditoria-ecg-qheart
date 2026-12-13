# Auditoría de la dependencia del ECG en Q-HEART

Repositorio de experimentos de la tesis **«Auditoría y localización interna de la dependencia del ECG en un modelo multimodal de preguntas y respuestas»** (Universidad Nacional de San Agustín de Arequipa, 2026).

Se estudia [Q-HEART](https://arxiv.org/pdf/2505.06296) (ECAI 2025), un modelo multimodal que responde preguntas clínicas a partir de señales ECG, mediante cuatro estrategias complementarias: evaluación de respuestas, sondas lineales, reemplazo de activaciones y oclusión de señales.

---

## Contenido

| Carpeta | Experimento | Qué hace |
|---|---|---|
| `paso1_viabilidad/` | — | Configuración del entorno, descarga de pesos, primera inferencia y verificación de hooks |
| `paso2_datos/` | — | Descarga de PTB-XL, selección de atributos y construcción de pares de preguntas |
| `paso3_inferencia/` | E1 · E2 · E3 | Inferencia sobre los conjuntos G1, G2 y G3; métricas e intervalos de confianza |
| `paso4_probes/` | E4 | Extracción de activaciones y sondas lineales por capa |
| `paso5_patching/` | E5 | Reemplazo de activaciones entre pares (patching) y análisis extendido |
| `paso6_baselines/` | B1 · B2 | Baselines sin señal ECG (predictor constante y por distribución) |
| `paso6_cierre/` | — | Análisis complementarios de cierre |
| `paso7_occlusion/` | E6 | Oclusión de ventanas temporales y figuras ECG |
| `revision_q1/` | B1–B5 · C1–C3 | Controles adicionales de revisión: PTB-XL overlap, bootstraps, stats, controles C1/C2/C3 |
| `resumen_cierre/` | — | Agregación final → `closing_summary.json` |

Los resultados principales se encuentran en `resumen_cierre/closing_summary.json`. Las métricas resumidas de cada fase se guardan en la subcarpeta `resultados/` de cada paso.

---

## Requisitos de hardware y software

| Recurso | Mínimo recomendado |
|---|---|
| GPU | NVIDIA con ≥ 6 GB VRAM (probado en RTX 4050 Laptop 6 GB) |
| RAM | 16 GB |
| Disco | ~40 GB libres en la partición de trabajo |
| SO | Windows 10/11 o Linux (probado en Windows 11) |
| Python | 3.10 vía Conda / Miniforge |
| CUDA | 12.1 |

---

## Datos y modelos externos

| Recurso | Uso | Dónde se descarga |
|---|---|---|
| [Q-HEART](https://huggingface.co/Manhph2211/Q-HEART) | Modelo auditado (~5,7 GB fp16) | Automático con `02_download_weights.py` |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | ECG y metadatos | Automático con scripts de `paso2_datos/` |
| [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | Tokenizador (acceso controlado) | Requiere cuenta HF y aceptar licencia |

> **Nunca** guardes el `HF_TOKEN` en Git ni en ningún archivo del repositorio.

---

## Inicio rápido

```powershell
# 1. Crear y activar el entorno
conda env create -f .\paso1_viabilidad\setup\environment.yml
conda activate ecgqa

# 2. Token de Hugging Face (solo para inferencia; no pegar en archivos)
$env:HF_TOKEN = 'tu_token_de_lectura'

# 3. Verificar entorno y descargar pesos
python .\paso1_viabilidad\scripts\01_check_env.py
python .\paso1_viabilidad\scripts\02_download_weights.py

# 4. Descargar metadatos PTB-XL y construir pares
python .\paso2_datos\scripts\01_download_ptbxl_meta.py
python .\paso2_datos\scripts\02_select_attributes.py
python .\paso2_datos\scripts\03_build_pairs.py
python .\paso2_datos\scripts\03_build_pairs_v2.py

# 5. Descargar señales ECG (puede tardar varios minutos y ocupar varios GB)
python .\paso2_datos\scripts\04b_download_ptbxl_complete.py
python .\paso2_datos\scripts\05_validate_pairs.py
```

A partir de aquí, cada fase se ejecuta de forma independiente. Ver la sección siguiente y [docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md) para el orden detallado.

---

## Descripción de los experimentos

### E1 / E2 — Evaluación de respuestas (paso3_inferencia)

Mide la capacidad del modelo para responder pares de preguntas opuestas (G1) y consistencia sobre pares con la misma etiqueta (G2). Calcula `acc_both` para G1 y consistencia para G2 con intervalos de Wilson.

```powershell
python .\paso3_inferencia\scripts\01_run_inference.py
python .\paso3_inferencia\scripts\02_analyze_metrics.py
```

### E3 — Consistencia ante paráfrasis (paso3_inferencia)

Evalúa si las respuestas cambian con variaciones superficiales de la pregunta (G3). Incluye piloto y bootstraps con separación por paciente.

```powershell
python .\paso3_inferencia\scripts\03_g3_pilot.py
python .\paso3_inferencia\scripts\07_bootstrap_ci.py
python .\paso3_inferencia\scripts\08_bootstrap_patients.py
```

### E4 — Sondas lineales (paso4_probes)

Extrae activaciones en puntos internos del pipeline (codificador ECG, mapper, capas LLM) y entrena clasificadores lineales para medir la recuperabilidad de la etiqueta clínica.

```powershell
python .\paso4_probes\scripts\01_extract_and_probe.py
python .\paso4_probes\scripts\02_probes_torch.py
python .\paso4_probes\scripts\03_probe_validate.py
```

> Si la extracción se interrumpe, `03b_probe_finish.py` reconstruye desde un log local. Ver [docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md).

### E5 — Reemplazo de activaciones (paso5_patching)

Reemplaza las activaciones de un ECG receptor por las de un ECG donante en puntos específicos del pipeline. Mide cuánto cambia la predicción hacia la etiqueta del donante (`flip_to_donor`).

```powershell
python .\paso5_patching\scripts\01_patch_experiment.py
python .\paso5_patching\scripts\02_patch_v2.py
python .\paso5_patching\scripts\03_patch_analysis_v2.py
python .\paso5_patching\scripts\04_patch_e5_extended.py
python .\paso5_patching\scripts\06_patch_analysis_extended.py
```

### E6 — Oclusión de señales (paso7_occlusion)

Enmascara ventanas temporales y derivaciones del ECG para identificar las regiones con mayor influencia sobre la predicción.

```powershell
python .\paso7_occlusion\scripts\01_occlusion_pilot.py
python .\paso7_occlusion\scripts\02_occlusion_full.py
python .\paso7_occlusion\scripts\03_ecg_figures.py   # genera figuras en figuras/ecg_ejemplos/
```

### Baselines y controles (paso6_baselines, revision_q1)

```powershell
# B1/B2: predicción sin señal ECG
python .\paso6_baselines\scripts\01_baselines.py

# Controles de revisión Q1
python .\revision_q1\scripts\c1_null_ecg_control.py   # C1: ECG nulo
python .\revision_q1\scripts\c2_abnormal_negatives.py # C2: negativos anormales
python .\revision_q1\scripts\c3_partial_patching.py   # C3: reemplazo parcial del prefijo
python .\revision_q1\scripts\b4_dataset_stats.py      # estadísticas del conjunto
```

### Resumen final

```powershell
python .\resumen_cierre\01_summary.py
```

Genera `resumen_cierre/closing_summary.json` a partir de los resultados de todas las fases.

---

## Alcance e interpretación

Los pares son un **piloto derivado de PTB-XL** con plantillas propias; no son el conjunto ECG-QA oficial. En `pairs_v2`, los negativos son ECG normales (`NORM=100 %`) sin el atributo objetivo, lo que puede inducir un atajo de normalidad. Los resultados de `paso3_inferencia/` y `paso4_probes/` que usan `pairs` (versión original) y los que usan `pairs_v2` no son directamente comparables.

---

## Reproducción

Instrucciones detalladas, advertencias y archivos generados en [docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md).

> Este repositorio conserva scripts, métricas resumidas y figuras. Los datos, pesos y artefactos intermedios (`data/`, `logits_cache.json`, `activations.npz`, logs, checkpoints) se excluyen de Git y se regeneran localmente.

---

## Cita

Si usas o referencias este código en una publicación, cita la tesis (referencia a añadir al publicar) y el modelo Q-HEART:

```bibtex
@inproceedings{pham2025qheart,
  title     = {Q-HEART: ECG Question Answering via Knowledge-Informed Multimodal LLMs},
  author    = {Pham, Hung Manh and Tang, Jialu and Saeed, Aaqib and Ma, Dong},
  booktitle = {Proceedings of the European Conference on Artificial Intelligence (ECAI)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {413},
  pages     = {4545--4552},
  year      = {2025},
  publisher = {IOS Press},
  doi       = {10.3233/FAIA251356}
}
```

PTB-XL, Q-HEART y Llama-3.2 se rigen por sus respectivas licencias originales.

---

## Licencia

El código de este repositorio se distribuye bajo la licencia [MIT](LICENSE).
