"""
B2 — Reanálisis de G3 en split de prueba + bootstrap G1 vs G3 (CM5).

Problemas que corrige:
  1. Las métricas G3 en metrics_extended_v2.json se calculaban sobre train+val+test.
     Este script calcula G3 consistency SOLO en el split de prueba.
  2. Añade bootstrap por paciente (1000 iters, seed=42) para IC 95%.
  3. Compara directamente G1 acc_both vs G3 consistency en test (mismo split).

Definición operacional de G3 consistency per ECG:
  - Cada ECG tiene 5 plantillas → C(5,2) = 10 pares en pairs_G3.
  - Un ECG es "consistente" si el modelo da la misma respuesta en las 10 comparaciones.
  - Consistency = fracción de ECGs consistentes en test.

Output: revision_q1/resultados/b2_g3_test_reanalysis.json
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR     = Path(__file__).parent.parent.parent
PAIRS_DIR    = BASE_DIR / "paso2_datos" / "resultados" / "pairs_v2"
LOGITS_CACHE = BASE_DIR / "paso3_inferencia" / "resultados" / "logits_cache.json"
META_CSV     = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_PATH     = Path(__file__).parent.parent / "resultados" / "b2_g3_test_reanalysis.json"

ATTRS       = ["NDT", "LAFB", "ASMI"]
N_BOOTSTRAP = 1000
SEED        = 42


def load_logits(path):
    print(f"Loading logits cache ({path.stat().st_size/1e6:.1f} MB)...")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict(logits_cache, ecg_id, question):
    key = f"{ecg_id}|||{question}"
    entry = logits_cache.get(key)
    if entry is None:
        return None
    return "yes" if entry["yes"] > entry["no"] else "no"


def load_patient_map(meta_csv):
    df = pd.read_csv(meta_csv)
    return dict(zip(df["ecg_id"].astype(int), df["patient_id"].astype(int)))


def bootstrap_ci(values, n_iter=N_BOOTSTRAP, seed=SEED, ci=0.95):
    """Patient-level bootstrap CI. values is list of (patient_id, is_consistent)."""
    rng = np.random.default_rng(seed)
    by_patient = defaultdict(list)
    for pid, val in values:
        by_patient[pid].append(val)
    patient_ids = list(by_patient.keys())

    boot_means = []
    for _ in range(n_iter):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        vals = [v for pid in sampled for v in by_patient[pid]]
        boot_means.append(np.mean(vals))

    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def analyze_g3_test(attr, logits_cache, patient_map):
    path = PAIRS_DIR / f"pairs_G3_{attr}.json"
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)

    test_pairs = [p for p in pairs if p.get("split") == "test"]
    print(f"  {attr}: {len(test_pairs)} test pairs")

    # Group pairs by ecg_id
    by_ecg = defaultdict(list)
    for p in test_pairs:
        by_ecg[p["ecg_id"]].append(p)

    ecg_results = {}
    skipped = 0
    for ecg_id, ecg_pairs in by_ecg.items():
        pred_a_list = []
        pred_b_list = []
        all_ok = True
        for p in ecg_pairs:
            pa = predict(logits_cache, ecg_id, p["question_a"])
            pb = predict(logits_cache, ecg_id, p["question_b"])
            if pa is None or pb is None:
                all_ok = False
                skipped += 1
                break
            pred_a_list.append(pa)
            pred_b_list.append(pb)
        if not all_ok:
            continue

        # Collect all unique predictions from all questions
        all_preds = pred_a_list + pred_b_list
        # ECG-level consistency: all predictions agree
        consistent = len(set(all_preds)) == 1
        ecg_results[ecg_id] = consistent

    print(f"    Evaluated: {len(ecg_results)} ECGs, skipped: {skipped}")

    consistent_ecgs = sum(ecg_results.values())
    total_ecgs      = len(ecg_results)
    consistency     = consistent_ecgs / total_ecgs if total_ecgs > 0 else 0.0

    # Patient-level bootstrap
    patient_vals = []
    for ecg_id, is_consistent in ecg_results.items():
        pid = patient_map.get(int(ecg_id), int(ecg_id))
        patient_vals.append((pid, int(is_consistent)))

    ci_lo, ci_hi = bootstrap_ci(patient_vals)

    return {
        "total_ecgs": total_ecgs,
        "consistent_ecgs": consistent_ecgs,
        "skipped_ecgs": skipped,
        "consistency": round(consistency, 4),
        "ci_95_lo": round(ci_lo, 4),
        "ci_95_hi": round(ci_hi, 4),
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_level": "patient",
    }


def analyze_g1_test(attr, logits_cache):
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)

    test_pairs = [p for p in pairs if p.get("split") == "test"]
    correct_both = 0
    total        = 0
    for p in test_pairs:
        # G1 pairs share one question for both ECGs
        question = p.get("question") or p.get("question_a", "")
        pa = predict(logits_cache, p["ecg_a"], question)
        pb = predict(logits_cache, p["ecg_b"], question)
        if pa is None or pb is None:
            continue
        if pa == p["label_a"] and pb == p["label_b"]:
            correct_both += 1
        total += 1
    acc_both = correct_both / total if total > 0 else 0.0
    return {
        "total_pairs": total,
        "correct_both": correct_both,
        "acc_both": round(acc_both, 4),
        "chance_level": 0.25,
    }


def main():
    logits_cache = load_logits(LOGITS_CACHE)
    patient_map  = load_patient_map(META_CSV)
    print(f"Patient map: {len(patient_map)} entries")

    results = {}
    for attr in ATTRS:
        print(f"\n── {attr} ──")
        g1 = analyze_g1_test(attr, logits_cache)
        g3 = analyze_g3_test(attr, logits_cache, patient_map)
        gap = round(g1["acc_both"] - g3["consistency"], 4)
        results[attr] = {
            "G1_test": g1,
            "G3_test": g3,
            "gap_G1_minus_G3": gap,
        }
        print(f"  G1 acc_both={g1['acc_both']:.4f} (chance=0.25)")
        print(f"  G3 consistency={g3['consistency']:.4f} [{g3['ci_95_lo']:.4f}, {g3['ci_95_hi']:.4f}]")
        print(f"  Gap = {gap:+.4f}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "n_bootstrap": N_BOOTSTRAP, "results": results}, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
