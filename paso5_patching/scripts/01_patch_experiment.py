"""
Paso 5 — Experimento de patching de activaciones (versión v2).

Para cada par G1 (ECG_A pos, ECG_B neg con la misma pregunta), procesa
un par a la vez:
  1. Forward de A → baseline_A (yes, no) + todas las activaciones de A
  2. Forward de B → baseline_B + activaciones de B
  3. Para cada hook h: forward de A con act_B inyectada → logit_A_patched
  4. Para cada hook h: forward de B con act_A inyectada → logit_B_patched

Mide delta_S = logit_yes_patched - logit_yes_baseline y flip (cambio de pred).
Mismo control con pares G2 (misma etiqueta).

No pre-cachea activaciones en disco: cada par usa ~0 memoria adicional.

Uso:
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/01_patch_experiment.py
    python scripts/01_patch_experiment.py --dry-run
    python scripts/01_patch_experiment.py --max-pairs 50 --attrs NDT
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import wfdb

BASE_DIR     = Path(__file__).parent.parent
PAIRS_DIR    = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR  = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR   = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
RESULTS_DIR  = BASE_DIR / "resultados"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PROGRESS_PATH = RESULTS_DIR / "patch_progress.json"
OUTPUT_PATH   = RESULTS_DIR / "patch_results.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
MAX_PAIRS_PER_ATTR = 150
RANDOM_SEED = 42
CHECKPOINT_EVERY = 20

HOOK_POINTS = {
    "ecg_enc_L0":  "model.ecg_encoder.ecg_encoder.encoder.layers.0",
    "ecg_enc_L11": "model.ecg_encoder.ecg_encoder.encoder.layers.11",
    "ecg_proj":    "model.ecg_projection_layer",
    "llm_L0":      "model.llm.base_model.model.model.layers.0",
    "llm_L15":     "model.llm.base_model.model.model.layers.15",
}

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

def load_model():
    from transformers import AutoModel, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.cuda()
    model.eval()
    print(f"  Modelo cargado en {time.time()-t0:.1f}s  device={device}")
    return model, tokenizer, device


def load_ecg(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    signal = record.p_signal.T.astype(np.float32)
    if signal.shape[1] > 5000:
        signal = signal[:, :5000]
    elif signal.shape[1] < 5000:
        signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
    mean = signal.mean(axis=1, keepdims=True)
    std  = signal.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((signal - mean) / std, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

def get_yes_no_logits(model, tokenizer, inputs, ecg_t):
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
    return float(y), float(n)


def forward_capture_all(model, tokenizer, inputs, ecg_t):
    """Un forward que captura todas las activaciones en HOOK_POINTS + logits."""
    named    = dict(model.named_modules())
    captured = {}
    handles  = []

    for hook_name, hook_path in HOOK_POINTS.items():
        mod = named.get(hook_path)
        if mod is None:
            continue
        def _hook(m, inp, out, k=hook_name):
            if isinstance(out, tuple):
                captured[k] = out[0].detach().clone()
            else:
                captured[k] = out.detach().clone()
        handles.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg_t,
        )

    for h in handles:
        h.remove()

    logits = out.logits[0, -1, :]
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids  = tokenizer.encode("no",  add_special_tokens=False)
    Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    No_ids  = tokenizer.encode("No",  add_special_tokens=False)
    y_logit = max(logits[yes_ids[0]].item() if yes_ids else -999,
                  logits[Yes_ids[0]].item() if Yes_ids else -999)
    n_logit = max(logits[no_ids[0]].item()  if no_ids  else -999,
                  logits[No_ids[0]].item()  if No_ids  else -999)

    return captured, float(y_logit), float(n_logit)


def patch_and_run(model, tokenizer, hook_path, patch_tensor, inputs, ecg_t):
    """Forward reemplazando la salida de hook_path con patch_tensor."""
    named = dict(model.named_modules())
    mod   = named.get(hook_path)
    if mod is None:
        return None, None

    target_device = next(model.parameters()).device

    def _patch(m, inp, out):
        pt = patch_tensor.to(target_device)
        return (pt,) + out[1:] if isinstance(out, tuple) else pt

    h = mod.register_forward_hook(_patch)
    try:
        y, n = get_yes_no_logits(model, tokenizer, inputs, ecg_t)
    finally:
        h.remove()
    return y, n


# ---------------------------------------------------------------------------
# Pares
# ---------------------------------------------------------------------------

def load_pairs(max_per_attr, attrs, splits=("val", "test")):
    rng = random.Random(RANDOM_SEED)
    pairs_g1 = {a: [] for a in attrs}
    pairs_g2 = {a: [] for a in attrs}

    for attr in attrs:
        for group, d in [("G1", pairs_g1), ("G2", pairs_g2)]:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            filtered = [p for p in raw if p["split"] in splits]
            rng.shuffle(filtered)
            d[attr] = filtered[:max_per_attr]

    return pairs_g1, pairs_g2


# ---------------------------------------------------------------------------
# Experimento principal (par a par, sin cache)
# ---------------------------------------------------------------------------

def process_pair(model, tokenizer, device, pair, attr, group_label, results):
    """Procesa un par: 2 baseline + 2*n_hooks patching. Agrega a results."""
    eid_a = pair["ecg_a"]
    eid_b = pair["ecg_b"]
    lbl_a = pair["label_a"]
    lbl_b = pair["label_b"]
    question = ATTR_QUESTIONS[attr]

    try:
        ecg_a = load_ecg(eid_a).unsqueeze(0).to(device)
        ecg_b = load_ecg(eid_b).unsqueeze(0).to(device)
    except Exception as e:
        return False

    inputs = tokenizer(question, return_tensors="pt").to(device)

    # Baseline A + captura todas las activaciones de A
    try:
        acts_a, yes_a, no_a = forward_capture_all(model, tokenizer, inputs, ecg_a)
    except Exception:
        del ecg_a, ecg_b
        return False

    # Baseline B + captura todas las activaciones de B
    try:
        acts_b, yes_b, no_b = forward_capture_all(model, tokenizer, inputs, ecg_b)
    except Exception:
        del ecg_a, ecg_b, acts_a
        return False

    pred_a = "yes" if yes_a > no_a else "no"
    pred_b = "yes" if yes_b > no_b else "no"

    for hook_name, hook_path in HOOK_POINTS.items():
        act_a = acts_a.get(hook_name)
        act_b = acts_b.get(hook_name)
        if act_a is None or act_b is None:
            continue

        # A→B: inyectar act_B en A
        try:
            y_patch_a, n_patch_a = patch_and_run(
                model, tokenizer, hook_path, act_b, inputs, ecg_a)
        except Exception:
            y_patch_a = None
        if y_patch_a is not None:
            pred_patch_a = "yes" if y_patch_a > n_patch_a else "no"
            results.append({
                "group": group_label,
                "attr": attr,
                "hook": hook_name,
                "direction": "A_to_B",
                "eid_host": eid_a,
                "eid_donor": eid_b,
                "label_host": lbl_a,
                "label_donor": lbl_b,
                "baseline_yes": round(yes_a, 5),
                "patched_yes":  round(y_patch_a, 5),
                "delta_s":      round(y_patch_a - yes_a, 5),
                "flip":         bool(pred_patch_a != pred_a),
                "toward_donor": bool(pred_patch_a == lbl_b),
            })

        # B→A: inyectar act_A en B
        try:
            y_patch_b, n_patch_b = patch_and_run(
                model, tokenizer, hook_path, act_a, inputs, ecg_b)
        except Exception:
            y_patch_b = None
        if y_patch_b is not None:
            pred_patch_b = "yes" if y_patch_b > n_patch_b else "no"
            results.append({
                "group": group_label,
                "attr": attr,
                "hook": hook_name,
                "direction": "B_to_A",
                "eid_host": eid_b,
                "eid_donor": eid_a,
                "label_host": lbl_b,
                "label_donor": lbl_a,
                "baseline_yes": round(yes_b, 5),
                "patched_yes":  round(y_patch_b, 5),
                "delta_s":      round(y_patch_b - yes_b, 5),
                "flip":         bool(pred_patch_b != pred_b),
                "toward_donor": bool(pred_patch_b == lbl_a),
            })

    # Liberar tensores CUDA
    del ecg_a, ecg_b, acts_a, acts_b
    torch.cuda.empty_cache()
    return True


def run_experiment(model, tokenizer, device, pairs_g1, pairs_g2):
    # Cargar progreso previo si existe
    results = []
    done_keys = set()
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH) as f:
            saved = json.load(f)
        results = saved.get("results", [])
        done_keys = set(tuple(k) for k in saved.get("done_keys", []))
        print(f"  Progreso previo: {len(results)} registros, {len(done_keys)} pares procesados")

    all_pairs = []
    for attr in ATTRIBUTES:
        for group, label in [(pairs_g1, "G1_opposite"), (pairs_g2, "G2_samelabel")]:
            for p in group.get(attr, []):
                key = (label, attr, p["ecg_a"], p["ecg_b"])
                if key not in done_keys:
                    all_pairs.append((p, attr, label, key))

    print(f"  Pares pendientes: {len(all_pairs)}")
    if not all_pairs:
        return results

    t0   = time.time()
    done = 0
    for p, attr, label, key in all_pairs:
        ok = process_pair(model, tokenizer, device, p, attr, label, results)
        if ok:
            done_keys.add(key)
        done += 1

        elapsed = time.time() - t0
        rate    = done / elapsed if elapsed > 0 else 0
        eta     = (len(all_pairs) - done) / rate if rate > 0 else 0
        print(f"\r  {done:,}/{len(all_pairs):,}  {rate:.2f}/s  ETA {eta:.0f}s",
              end="", flush=True)

        if done % CHECKPOINT_EVERY == 0:
            with open(PROGRESS_PATH, "w") as f:
                json.dump({"results": results,
                           "done_keys": [list(k) for k in done_keys]}, f)

    with open(PROGRESS_PATH, "w") as f:
        json.dump({"results": results,
                   "done_keys": [list(k) for k in done_keys]}, f)
    print(f"\n  Completado: {len(results)} registros en {time.time()-t0:.0f}s")
    return results


# ---------------------------------------------------------------------------
# Analisis
# ---------------------------------------------------------------------------

def analyze(records):
    from collections import defaultdict
    summary = defaultdict(lambda: {"n": 0, "flips": 0, "delta_s": [], "toward": 0})
    for r in records:
        key = (r["group"], r["attr"], r["hook"])
        summary[key]["n"]      += 1
        summary[key]["flips"]  += int(r["flip"])
        summary[key]["delta_s"].append(r["delta_s"])
        summary[key]["toward"] += int(r.get("toward_donor", False))
    out = {}
    for (group, attr, hook), v in summary.items():
        n  = v["n"]
        ds = v["delta_s"]
        out.setdefault(group, {}).setdefault(attr, {})[hook] = {
            "n":           n,
            "flip_rate":   round(v["flips"] / n, 4) if n > 0 else 0,
            "toward_rate": round(v["toward"] / n, 4) if n > 0 else 0,
            "mean_delta_s": round(float(np.mean(ds)), 5) if ds else 0,
            "std_delta_s":  round(float(np.std(ds)),  5) if ds else 0,
        }
    return out


def print_summary(summary):
    print("\n" + "=" * 72)
    print("  PASO 5 — PATCHING DE ACTIVACIONES")
    print("=" * 72)
    for group in sorted(summary):
        print(f"\n--- {group} ---")
        for attr in ATTRIBUTES:
            if attr not in summary.get(group, {}):
                continue
            print(f"\n  {attr}")
            hooks = summary[group][attr]
            rows  = sorted(hooks.items(), key=lambda x: -x[1]["flip_rate"])
            print(f"  {'Hook':<16} {'n':>5} {'flip%':>7} {'toward%':>8} {'mean_dS':>9}")
            print("  " + "-" * 50)
            for hook, v in rows:
                print(f"  {hook:<16} {v['n']:>5} {v['flip_rate']*100:>6.1f}% "
                      f"{v['toward_rate']*100:>7.1f}% {v['mean_delta_s']:>9.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",   action="store_true")
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS_PER_ATTR)
    parser.add_argument("--attrs",     nargs="+", default=ATTRIBUTES)
    parser.add_argument("--splits",    nargs="+", default=["val", "test"])
    args = parser.parse_args()

    print("=" * 72)
    print("  PASO 5 — PATCHING DE ACTIVACIONES v2 (sin cache de activaciones)")
    print("=" * 72)
    print(f"  attrs={args.attrs}  max_pairs={args.max_pairs}  splits={args.splits}")

    pairs_g1, pairs_g2 = load_pairs(args.max_pairs, args.attrs, args.splits)

    for attr in args.attrs:
        print(f"  G1 {attr}: {len(pairs_g1[attr])} pares")
        print(f"  G2 {attr}: {len(pairs_g2[attr])} pares")

    n_pairs = sum(len(pairs_g1[a]) + len(pairs_g2[a]) for a in args.attrs)
    n_passes = n_pairs * (2 + 2 * len(HOOK_POINTS))
    print(f"\n  Pares totales: {n_pairs}  Forward passes estimados: {n_passes:,}")
    print(f"  ETA ~{n_passes * 3:.0f}s = {n_passes * 3 / 3600:.1f}h a 0.3/s")

    if args.dry_run:
        print("\n  [dry-run] Sin ejecucion.")
        return

    print("\n  Cargando modelo...")
    model, tokenizer, device = load_model()

    print("\n  Ejecutando experimento de patching...")
    records = run_experiment(model, tokenizer, device, pairs_g1, pairs_g2)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\n  Resultados: {OUTPUT_PATH}  ({len(records):,} registros)")

    summary = analyze(records)
    print_summary(summary)

    summary_path = RESULTS_DIR / "patch_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Resumen: {summary_path}")


if __name__ == "__main__":
    main()
