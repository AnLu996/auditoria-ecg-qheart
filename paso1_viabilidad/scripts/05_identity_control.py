"""
Paso 1 — Script 05: Control de identidad del patching.

Verifica que insertar la propia activacion de un ECG no cambie los logits.
Esto valida que el mecanismo de patching es transparente cuando la intervencion
es la identidad (A patched con act(A) debe dar el mismo resultado que A sin parcheo).

Protocolo:
  Para cada hook point:
    1. Correr ECG A sin intervencion → (yes_A, no_A)
    2. Correr ECG A con hook que reemplaza la activacion por act(A) capturada en 1
    3. Verificar que |yes_parch - yes_A| < TOL y |no_parch - no_A| < TOL

Tolerancia: 1e-4 (float16 tiene epsilon ~1e-3, pero la misma activacion deberia
dar exactamente el mismo resultado si el modelo es determinista en eval mode).

Guarda: resultados/05_identity_control.json
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import wfdb

DATA_DIR    = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)

QHEART_DIR  = Path(os.environ.get("ECGQA_QHEART_DIR", DATA_DIR / "models" / "qheart"))
RECORDS_DIR = Path(__file__).parent.parent.parent / "paso2_datos" / "data" / "ptbxl" / "records500"

TOLERANCE = 1e-4

HOOK_POINTS = {
    "ecg_conv":    "model.ecg_encoder.ecg_encoder.feature_extractor",
    "ecg_enc_L0":  "model.ecg_encoder.ecg_encoder.encoder.layers.0",
    "ecg_enc_L6":  "model.ecg_encoder.ecg_encoder.encoder.layers.6",
    "ecg_enc_L11": "model.ecg_encoder.ecg_encoder.encoder.layers.11",
    "ecg_proj":    "model.ecg_projection_layer",
    "postconv":    "model.postconv",
    "postlinear":  "model.postlinear",
    "llm_L0":      "model.llm.base_model.model.model.layers.0",
    "llm_L7":      "model.llm.base_model.model.model.layers.7",
    "llm_L15":     "model.llm.base_model.model.model.layers.15",
}


def load_first_ptbxl_ecg():
    """Carga el primer ECG disponible en records500."""
    for folder in sorted(RECORDS_DIR.iterdir()):
        for hea in sorted(folder.glob("*.hea")):
            try:
                record = wfdb.rdrecord(str(hea.with_suffix("")))
                sig = record.p_signal.T.astype(np.float32)
                if sig.shape[1] > 5000:
                    sig = sig[:, :5000]
                elif sig.shape[1] < 5000:
                    sig = np.pad(sig, ((0, 0), (0, 5000 - sig.shape[1])))
                mean = sig.mean(axis=1, keepdims=True)
                std  = sig.std(axis=1, keepdims=True) + 1e-8
                ecg_id = int(hea.stem.replace("_hr", ""))
                return torch.tensor((sig - mean) / std, dtype=torch.float32), ecg_id
            except Exception:
                continue
    return None, None


def get_yes_no_logits(model, tokenizer, inputs, ecg_t, device):
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg_t,
        )
    logits = out.logits[0, -1, :]
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids  = tokenizer.encode("no",  add_special_tokens=False)
    Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    No_ids  = tokenizer.encode("No",  add_special_tokens=False)
    y = max(logits[yes_ids[0]].item() if yes_ids else -999,
            logits[Yes_ids[0]].item() if Yes_ids else -999)
    n = max(logits[no_ids[0]].item()  if no_ids  else -999,
            logits[No_ids[0]].item()  if No_ids  else -999)
    return round(y, 6), round(n, 6)


def capture_activations(model, hook_paths, inputs, ecg_t):
    """Un forward pass capturando activaciones en todos los hook points."""
    captured = {}
    handles  = []

    named = dict(model.named_modules())
    for key, path in hook_paths.items():
        if path not in named:
            continue
        mod = named[path]
        def _hook(m, inp, out, k=key):
            captured[k] = out[0].detach().clone() if isinstance(out, tuple) else out.detach().clone()
        handles.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg_t,
        )
    logits = out.logits[0, -1, :]
    yes_ids = model.config.vocab_size  # dummy fallback
    for h in handles:
        h.remove()
    return captured


def patch_and_run(model, hook_path, patch_tensor, inputs, ecg_t, tokenizer, device):
    """Un forward pass reemplazando la salida de hook_path con patch_tensor."""
    named = dict(model.named_modules())
    mod   = named.get(hook_path)
    if mod is None:
        return None, None

    def _patch(m, inp, out):
        pt = patch_tensor.to(out[0].device if isinstance(out, tuple) else out.device)
        return (pt,) + out[1:] if isinstance(out, tuple) else pt

    h = mod.register_forward_hook(_patch)
    try:
        y, n = get_yes_no_logits(model, tokenizer, inputs, ecg_t, device)
    finally:
        h.remove()
    return y, n


def main():
    print("=" * 60)
    print("  CONTROL DE IDENTIDAD — PASO 1")
    print("=" * 60)
    print(f"  Tolerancia: {TOLERANCE}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "tolerance": TOLERANCE,
        "protocol": "identity_patch: run(A, patch=act(A)) must equal run(A)",
    }

    token = os.environ.get("HF_TOKEN") or None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report["device"] = device

    print("\n[1/4] Cargando modelo...")
    t0 = time.time()
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16
    )
    if device == "cuda":
        model = model.cuda()
    model.eval()
    print(f"  Cargado en {time.time()-t0:.1f}s")

    print("\n[2/4] Cargando ECG de prueba...")
    ecg_tensor, ecg_id = load_first_ptbxl_ecg()
    if ecg_tensor is None:
        print("  ERROR: No se encontró ningún ECG en records500.")
        sys.exit(1)
    print(f"  ECG {ecg_id} cargado. Shape: {ecg_tensor.shape}")
    report["ecg_id"] = int(ecg_id)

    ecg_t = ecg_tensor.unsqueeze(0).to(device)
    question = "Does this ECG show atrial fibrillation? Answer:"
    inputs = tokenizer(question, return_tensors="pt").to(device)

    print("\n[3/4] Forward pass baseline (sin intervención)...")
    yes_base, no_base = get_yes_no_logits(model, tokenizer, inputs, ecg_t, device)
    print(f"  Baseline: yes={yes_base:.6f}  no={no_base:.6f}")
    report["baseline"] = {"yes": yes_base, "no": no_base}

    print("\n[4/4] Capturando activaciones y aplicando identity patch por capa...")

    named = dict(model.named_modules())
    missing = [k for k, p in HOOK_POINTS.items() if p not in named]
    if missing:
        print(f"  AVISO: hooks no encontrados: {missing}")

    captured = capture_activations(model, HOOK_POINTS, inputs, ecg_t)
    print(f"  Activaciones capturadas: {list(captured.keys())}")

    results = []
    all_passed = True

    for key, path in HOOK_POINTS.items():
        if key not in captured:
            results.append({"hook": key, "status": "not_captured"})
            print(f"  {key:<16}: NO capturado")
            continue

        act = captured[key]
        y_patch, n_patch = patch_and_run(
            model, path, act, inputs, ecg_t, tokenizer, device
        )

        if y_patch is None:
            results.append({"hook": key, "status": "patch_failed"})
            print(f"  {key:<16}: FALLO del patch")
            continue

        delta_y = abs(y_patch - yes_base)
        delta_n = abs(n_patch - no_base)
        passed  = delta_y < TOLERANCE and delta_n < TOLERANCE

        if not passed:
            all_passed = False

        results.append({
            "hook":    key,
            "module":  path,
            "yes_base":   yes_base,
            "no_base":    no_base,
            "yes_patched": y_patch,
            "no_patched":  n_patch,
            "delta_yes": round(float(delta_y), 8),
            "delta_no":  round(float(delta_n), 8),
            "tolerance": TOLERANCE,
            "passed":  passed,
            "status":  "pass" if passed else "FAIL",
        })
        mark = "OK" if passed else "FAIL"
        print(f"  {key:<16}: Δyes={delta_y:.2e}  Δno={delta_n:.2e}  → {mark}")

    report["identity_results"] = results
    report["all_passed"] = all_passed
    report["n_tested"]   = sum(1 for r in results if "passed" in r)
    report["n_passed"]   = sum(1 for r in results if r.get("passed"))

    out = RESULTS_DIR / "05_identity_control.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"  Hooks probados: {report['n_tested']}")
    print(f"  Pasaron:        {report['n_passed']}/{report['n_tested']}")
    print(f"  Control global: {'PASÓ' if all_passed else 'FALLÓ'}")
    print("=" * 60)
    print(f"\nReporte: {out}")

    if not all_passed:
        print("\nAVISO: Algunos hooks NO pasan el control de identidad.")
        print("Esto puede indicar no-determinismo (dropout activo, etc.).")
        print("Verifica que model.eval() esté activo y que no haya dropout.")


if __name__ == "__main__":
    main()
