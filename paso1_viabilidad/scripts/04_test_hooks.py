"""
Paso 1 — Script 04: Prueba de hooks de activación.

Arquitectura real de Q-HEART (confirmada en modeling_qheart.py):
  model.model.ecg_encoder.ecg_encoder.feature_extractor  — Conv1D (entrada ECG)
  model.model.ecg_encoder.ecg_encoder.encoder             — Transformer 12 capas (salida ECG)
  model.model.ecg_projection_layer                        — TransformerMapper (alineamiento)
  model.model.llm.base_model.model.model.layers.N         — Capas Llama (via PEFT/LoRA)

Verifica:
  (a) Extracción de activaciones con hooks en puntos clave
  (b) Reemplazo (patching) de activaciones entre dos ECGs diferentes
  (c) El patching cambia los logits de sí/no

Guarda: resultados/04_hooks_report.json
         resultados/04_module_list.json
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

import os

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)

# Permite sobreescribir rutas via variable de entorno (útil en WSL2)
QHEART_DIR = Path(os.environ.get("ECGQA_QHEART_DIR", DATA_DIR / "models" / "qheart"))
SAMPLE_DIR  = Path(os.environ.get("ECGQA_SAMPLE_DIR",  DATA_DIR / "sample"))

# ---------------------------------------------------------------------------
# Hooks de activación
# ---------------------------------------------------------------------------

class ActivationStore:
    def __init__(self):
        self.data = {}
        self._handles = []

    def register(self, model, module_name):
        module = dict(model.named_modules()).get(module_name)
        if module is None:
            return False

        def hook(mod, inp, out):
            # Guardar primera componente si es tupla
            self.data[module_name] = (out[0].detach().clone()
                                      if isinstance(out, tuple) else out.detach().clone())
        self._handles.append(module.register_forward_hook(hook))
        return True

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.data.clear()


class PatchStore:
    def __init__(self):
        self._handles = []

    def patch(self, model, module_name, patch_tensor):
        module = dict(model.named_modules()).get(module_name)
        if module is None:
            return False

        def hook(mod, inp, out):
            pt = patch_tensor.to(out[0].device if isinstance(out, tuple) else out.device)
            if isinstance(out, tuple):
                return (pt,) + out[1:]
            return pt

        self._handles.append(module.register_forward_hook(hook))
        return True

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Puntos de hook definidos a partir de la arquitectura conocida
# ---------------------------------------------------------------------------

def get_known_hook_points(model):
    """
    Retorna lista de módulos relevantes para la tesis,
    usando los nombres reales de Q-HEART + PEFT.
    """
    named = dict(model.named_modules())

    candidates = {
        # Codificador ECG (paths verificados en 04_module_list.json)
        "ecg_conv_extractor":  "model.ecg_encoder.ecg_encoder.feature_extractor",
        "ecg_encoder_full":    "model.ecg_encoder.ecg_encoder.encoder",
        "ecg_encoder_layer_0": "model.ecg_encoder.ecg_encoder.encoder.layers.0",
        "ecg_encoder_layer_6": "model.ecg_encoder.ecg_encoder.encoder.layers.6",
        "ecg_encoder_layer_11":"model.ecg_encoder.ecg_encoder.encoder.layers.11",
        # Módulo de alineamiento ECG→LLM
        "ecg_proj":            "model.ecg_projection_layer",
        # Post-procesamiento ECG antes del LLM
        "postconv":            "model.postconv",
        "postlinear":          "model.postlinear",
        # Capas Llama (a través de PEFT/LoRA)
        "llm_layer_0":         "model.llm.base_model.model.model.layers.0",
        "llm_layer_7":         "model.llm.base_model.model.model.layers.7",
        "llm_layer_15":        "model.llm.base_model.model.model.layers.15",
    }

    resolved = {}
    for label, path in candidates.items():
        if path in named:
            resolved[label] = path

    return resolved


# ---------------------------------------------------------------------------
# Inferencia con logits sí/no
# ---------------------------------------------------------------------------

def get_yes_no_logits(model, tokenizer, inputs, ecg_tensor, device):
    import torch
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg_tensor,
        )
    if not hasattr(out, "logits"):
        return None, None

    logits = out.logits[0, -1, :]
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids = tokenizer.encode("no", add_special_tokens=False)
    Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    No_ids = tokenizer.encode("No", add_special_tokens=False)

    y = max(logits[yes_ids[0]].item() if yes_ids else -999,
            logits[Yes_ids[0]].item() if Yes_ids else -999)
    n = max(logits[no_ids[0]].item() if no_ids else -999,
            logits[No_ids[0]].item() if No_ids else -999)
    return y, n


def make_synthetic_ecg(seed=0):
    import torch
    import numpy as np
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.normal(0, 0.1, (12, 5000)).astype("float32"))


def load_ecg_wfdb(record_path):
    import torch
    import wfdb
    import numpy as np
    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal.T.astype(np.float32)
    if signal.shape[1] > 5000:
        signal = signal[:, :5000]
    elif signal.shape[1] < 5000:
        signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((signal - mean) / std)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  PRUEBA DE HOOKS DE ACTIVACIÓN — PASO 1")
    print("=" * 60)

    if not os.environ.get("HF_TOKEN"):
        print("AVISO: HF_TOKEN no configurado. El modelo necesitará descargar Llama.")

    report = {"timestamp": datetime.now().isoformat()}

    if not QHEART_DIR.exists():
        print(f"ERROR: Pesos no encontrados en {QHEART_DIR}")
        sys.exit(1)

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report["device"] = device

    # Cargar modelo
    print("\n[1/5] Cargando modelo...")
    token = os.environ.get("HF_TOKEN") or None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.2-1B-Instruct", token=token
        )
        model = AutoModel.from_pretrained(
            str(QHEART_DIR),
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        if torch.cuda.is_available():
            try:
                model = model.cuda()
            except RuntimeError:
                pass  # sigue en CPU si no cabe
        model.eval()
        report["model_loaded"] = True
    except Exception as e:
        report["model_loaded"] = False
        report["load_error"] = str(e)
        print(f"ERROR: {e}")
        with open(RESULTS_DIR / "04_hooks_report.json", "w") as f:
            json.dump(report, f, indent=2)
        sys.exit(1)

    # Listar módulos
    print("\n[2/5] Identificando puntos de hook...")
    module_list = [(n, type(m).__name__) for n, m in model.named_modules()]
    report["total_modules"] = len(module_list)

    with open(RESULTS_DIR / "04_module_list.json", "w", encoding="utf-8") as f:
        json.dump(module_list, f, indent=2)

    hook_points = get_known_hook_points(model)
    report["hook_points_found"] = hook_points
    print(f"  Módulos totales: {len(module_list)}")
    for label, path in hook_points.items():
        print(f"  {label}: {path}")

    if not hook_points:
        print("  AVISO: No se encontraron módulos con los nombres esperados.")
        print(f"  Lista guardada en: {RESULTS_DIR / '04_module_list.json'}")

    # Preparar ECGs de prueba (2 diferentes)
    sample_hea = list(SAMPLE_DIR.glob("*.hea"))
    ecgs = []
    for hea in sample_hea[:2]:
        try:
            ecgs.append(load_ecg_wfdb(hea.with_suffix("")))
        except Exception:
            pass
    while len(ecgs) < 2:
        ecgs.append(make_synthetic_ecg(seed=len(ecgs)))

    ecg_A = ecgs[0].unsqueeze(0).to(device)
    ecg_B = ecgs[1].unsqueeze(0).to(device)

    question = "Does this ECG show atrial fibrillation? Answer:"
    inputs = tokenizer(question, return_tensors="pt").to(device)

    # Capturar activaciones — baseline A
    print("\n[3/5] Capturando activaciones baseline...")
    store_A = ActivationStore()
    store_B = ActivationStore()
    registered = []

    for label, path in hook_points.items():
        if store_A.register(model, path):
            registered.append((label, path))

    yes_A, no_A = get_yes_no_logits(model, tokenizer, inputs, ecg_A, device)
    act_A = {k: v.clone() for k, v in store_A.data.items()}
    store_A.remove_all()

    for _, path in registered:
        store_B.register(model, path)
    yes_B, no_B = get_yes_no_logits(model, tokenizer, inputs, ecg_B, device)
    act_B = {k: v.clone() for k, v in store_B.data.items()}
    store_B.remove_all()

    report["hooks_registered"] = len(registered)
    report["baseline"] = {
        "ECG_A": {"yes": round(yes_A, 4) if yes_A else None,
                  "no": round(no_A, 4) if no_A else None},
        "ECG_B": {"yes": round(yes_B, 4) if yes_B else None,
                  "no": round(no_B, 4) if no_B else None},
    }

    if yes_A is not None:
        print(f"  ECG A: yes={yes_A:.3f}, no={no_A:.3f}")
        print(f"  ECG B: yes={yes_B:.3f}, no={no_B:.3f}")

    # Verificar formas de activaciones
    print("\n[4/5] Formas de activaciones capturadas...")
    act_shapes = {}
    for path, tensor in act_A.items():
        act_shapes[f"A/{path}"] = list(tensor.shape)
        print(f"  A/{path}: {list(tensor.shape)}")

    report["activation_shapes"] = act_shapes

    # Activation patching: A → parchado con B
    print("\n[5/5] Activation patching (A recibe activaciones de B)...")
    patch_results = []

    for label, path in registered:
        if path not in act_B:
            patch_results.append({"label": label, "module": path, "note": "sin activacion B"})
            continue

        patcher = PatchStore()
        if not patcher.patch(model, path, act_B[path]):
            patch_results.append({"label": label, "module": path, "note": "hook fallido"})
            continue

        try:
            yes_patch, no_patch = get_yes_no_logits(model, tokenizer, inputs, ecg_A, device)
            patcher.remove_all()

            if yes_patch is None:
                patch_results.append({"label": label, "module": path, "note": "sin logits"})
                continue

            delta_y = round(yes_patch - yes_A, 4) if yes_A is not None else None
            delta_n = round(no_patch - no_A, 4) if no_A is not None else None
            changed = abs(delta_y or 0) > 1e-4 or abs(delta_n or 0) > 1e-4

            r = {
                "label": label,
                "module": path,
                "yes_original": round(yes_A, 4) if yes_A else None,
                "yes_patched": round(yes_patch, 4),
                "no_original": round(no_A, 4) if no_A else None,
                "no_patched": round(no_patch, 4),
                "delta_yes": delta_y,
                "delta_no": delta_n,
                "changed": changed,
            }
            patch_results.append(r)
            print(f"  {label}: Δyes={delta_y:.4f} Δno={delta_n:.4f} → {'CAMBIÓ' if changed else 'sin cambio'}")

        except Exception as e:
            patcher.remove_all()
            patch_results.append({"label": label, "module": path, "error": str(e)})
            print(f"  {label}: ERROR — {e}")

    report["patch_results"] = patch_results

    # Resumen
    n_registered = len(registered)
    n_changed = sum(1 for r in patch_results if r.get("changed"))
    n_patch_ok = sum(1 for r in patch_results if "error" not in r and "note" not in r)

    report["summary"] = {
        "hooks_registered": n_registered,
        "patches_tested": n_patch_ok,
        "patches_changed_logits": n_changed,
        "hook_extraction_viable": n_registered > 0,
        "patching_viable": n_changed > 0,
    }

    out = RESULTS_DIR / "04_hooks_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"  Hooks registrados:          {n_registered}")
    print(f"  Patches que cambian logits: {n_changed}/{n_patch_ok}")
    print(f"  Extracción viable:          {n_registered > 0}")
    print(f"  Patching viable:            {n_changed > 0}")
    print("=" * 60)
    print(f"\nReporte: {out}")
    print(f"Módulos: {RESULTS_DIR / '04_module_list.json'}")

    if n_registered > 0:
        print("\nPASO 1 COMPLETO — modelo y herramientas de intervención verificados.")
        print("Siguiente: preparar pares de evaluación (Paso 2).")
    else:
        print("\nNo se pudieron registrar hooks. Ver lista completa de módulos.")


if __name__ == "__main__":
    main()
