"""
C1 — Control de señal nula: ECG de paciente diferente (CM9, corrección imprescindible).

Pregunta: ¿La predicción del modelo cambia cuando se reemplaza el ECG del paciente
          objetivo por el ECG de un paciente diferente, manteniendo la misma pregunta?

Protocolo:
  - Para cada ECG en el split de prueba (todos los atributos):
      * Inferencia con ECG original  → logit_orig
      * Inferencia con ECG de un paciente diferente, elegido al azar (seed=42) → logit_null
  - Métricas:
      * flip_rate: fracción de pares donde la predicción cambia (orig vs null)
      * margin_shift: media de |margin_orig − margin_null|
      * acc_orig, acc_null: exactitud individual
  - Bootstrap por paciente (1000 iters, IC 95%)

Interpretación:
  - Si flip_rate ≈ 0.5 → el modelo no distingue entre el ECG correcto y uno incorrecto
    (evidencia de dominancia textual).
  - Si flip_rate ≫ 0: el ECG correcto sí importa.

Output: revision_q1/resultados/c1_null_ecg_control.json
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

BASE_DIR    = Path(__file__).parent.parent.parent
PAIRS_DIR   = BASE_DIR / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR / "paso1_viabilidad" / "data" / "models" / "qheart"
META_CSV    = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_DIR     = Path(__file__).parent.parent / "resultados"
OUT_PATH    = OUT_DIR / "c1_null_ecg_control.json"
CKPT_PATH   = OUT_DIR / "c1_null_ecg_control_ckpt.json"

ATTRS      = ["NDT", "LAFB", "ASMI"]
N_SAMPLES  = 5000
N_LEADS    = 12
SEED       = 42

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


# ── ECG loading ────────────────────────────────────────────────────────────────
def load_ecg_np(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    signal = record.p_signal.T.astype(np.float32)
    if signal.shape[1] > N_SAMPLES:
        signal = signal[:, :N_SAMPLES]
    elif signal.shape[1] < N_SAMPLES:
        signal = np.pad(signal, ((0, 0), (0, N_SAMPLES - signal.shape[1])))
    mean = signal.mean(axis=1, keepdims=True)
    std  = signal.std(axis=1, keepdims=True) + 1e-8
    return (signal - mean) / std


# ── Model helpers ──────────────────────────────────────────────────────────────
def load_model():
    from transformers import AutoModel, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or None
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    print(f"Loading Q-HEART from {QHEART_DIR}...")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"  Loaded in {time.time()-t0:.1f}s  device={device}")
    return model, tokenizer, device


def yes_no_ids(tokenizer):
    def _tok(t):
        ids = tokenizer.encode(t, add_special_tokens=False)
        return ids[0] if ids else None
    return _tok("yes"), _tok("Yes"), _tok("no"), _tok("No")


@torch.no_grad()
def infer(model, tokenizer, ecg_np, question, device, yn_tuple):
    yes_lc, yes_uc, no_lc, no_uc = yn_tuple
    ecg_t  = torch.tensor(ecg_np, dtype=torch.float32).unsqueeze(0).to(device)
    inputs = tokenizer(question, return_tensors="pt").to(device)
    out    = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        ecg=ecg_t,
    )
    logits = out.logits[0, -1, :]
    y = max(logits[yes_lc].item() if yes_lc is not None else -999,
            logits[yes_uc].item() if yes_uc is not None else -999)
    n = max(logits[no_lc].item()  if no_lc  is not None else -999,
            logits[no_uc].item()  if no_uc  is not None else -999)
    return float(y), float(n)


# ── Patient map ────────────────────────────────────────────────────────────────
def load_patient_map():
    df = pd.read_csv(META_CSV)
    return dict(zip(df["ecg_id"].astype(int), df["patient_id"].astype(int)))


def select_null_ecg(ecg_id, patient_id, all_ecg_ids_sorted, patient_map, rng):
    """Select a random ECG from a different patient."""
    candidates = [eid for eid in all_ecg_ids_sorted
                  if patient_map.get(eid, eid) != patient_id]
    if not candidates:
        return None
    return int(rng.choice(candidates))


# ── Bootstrap CI ───────────────────────────────────────────────────────────────
def bootstrap_ci(patient_vals, n_iter=1000, seed=SEED, ci=0.95):
    rng = np.random.default_rng(seed)
    by_patient = defaultdict(list)
    for pid, val in patient_vals:
        by_patient[pid].append(val)
    patient_ids = list(by_patient.keys())
    boot = []
    for _ in range(n_iter):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        vals = [v for pid in sampled for v in by_patient[pid]]
        boot.append(np.mean(vals))
    lo = np.percentile(boot, (1 - ci) / 2 * 100)
    hi = np.percentile(boot, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


# ── Plan construction ──────────────────────────────────────────────────────────
def build_plan(patient_map):
    """
    For each attribute, take all test ECGs from G1 (yes and no labels).
    Returns list of {attr, ecg_id, label, null_ecg_id}.
    """
    rng = np.random.default_rng(SEED)
    all_ecg_ids_sorted = sorted(patient_map.keys())
    plan = []
    for attr in ATTRS:
        path = PAIRS_DIR / f"pairs_G1_{attr}.json"
        with open(path, encoding="utf-8") as f:
            pairs = json.load(f)
        seen = set()
        for p in pairs:
            if p.get("split") != "test":
                continue
            for eid, lbl in [(p["ecg_a"], p["label_a"]), (p["ecg_b"], p["label_b"])]:
                if eid not in seen:
                    seen.add(eid)
                    pid = patient_map.get(int(eid), int(eid))
                    null_id = select_null_ecg(int(eid), pid, all_ecg_ids_sorted, patient_map, rng)
                    plan.append({
                        "attr":        attr,
                        "ecg_id":      int(eid),
                        "label":       lbl,
                        "patient_id":  pid,
                        "null_ecg_id": null_id,
                    })
    return plan


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    patient_map = load_patient_map()
    plan        = build_plan(patient_map)

    n_by_attr = defaultdict(int)
    for item in plan:
        n_by_attr[item["attr"]] += 1
    print(f"\nC1 Null-ECG Control plan:")
    for attr in ATTRS:
        print(f"  {attr}: {n_by_attr[attr]} test ECGs")
    print(f"  Total: {len(plan)} ECGs × 2 inferences = {len(plan)*2} forward passes")
    print(f"  Est. time: ~{len(plan)*2*0.3/60:.0f} min at 0.3s/pass")

    if args.dry_run:
        print("\n[dry-run] Exiting.")
        return

    # Resume
    done_keys = set()
    existing  = []
    if CKPT_PATH.exists():
        with open(CKPT_PATH, encoding="utf-8") as f:
            ckpt = json.load(f)
        existing  = ckpt.get("results", [])
        done_keys = {(r["attr"], r["ecg_id"]) for r in existing}
        print(f"\nResuming: {len(done_keys)} done.")

    remaining = [p for p in plan if (p["attr"], p["ecg_id"]) not in done_keys]
    print(f"  Remaining: {len(remaining)}\n")

    model, tokenizer, device = load_model()
    yn_tuple = yes_no_ids(tokenizer)

    results = list(existing)
    t_total = time.time()

    for i, item in enumerate(remaining):
        global_i = len(done_keys) + i + 1
        t0       = time.time()
        attr     = item["attr"]
        ecg_id   = item["ecg_id"]
        label    = item["label"]
        null_id  = item["null_ecg_id"]
        question = ATTR_QUESTIONS[attr]

        try:
            ecg_orig = load_ecg_np(ecg_id)
            ecg_null = load_ecg_np(null_id)
        except Exception as e:
            print(f"[{global_i}/{len(plan)}] Load error ecg_id={ecg_id}: {e}")
            continue

        try:
            orig_y, orig_n = infer(model, tokenizer, ecg_orig, question, device, yn_tuple)
            null_y, null_n = infer(model, tokenizer, ecg_null, question, device, yn_tuple)
        except Exception as e:
            print(f"[{global_i}/{len(plan)}] Infer error ecg_id={ecg_id}: {e}")
            continue

        orig_pred = "yes" if orig_y > orig_n else "no"
        null_pred = "yes" if null_y > null_n else "no"
        flipped   = orig_pred != null_pred
        orig_margin = orig_y - orig_n
        null_margin = null_y - null_n

        elapsed = time.time() - t0
        print(f"[{global_i}/{len(plan)}] {attr} ecg={ecg_id}({label}) null={null_id} "
              f"orig={orig_pred} null={null_pred} flip={flipped} ({elapsed:.1f}s)")

        rec = {
            "attr":           attr,
            "ecg_id":         int(ecg_id),
            "label":          label,
            "patient_id":     item["patient_id"],
            "null_ecg_id":    int(null_id),
            "orig_yes":       round(orig_y, 5),
            "orig_no":        round(orig_n, 5),
            "orig_margin":    round(float(orig_margin), 5),
            "orig_pred":      orig_pred,
            "orig_correct":   orig_pred == label,
            "null_yes":       round(null_y, 5),
            "null_no":        round(null_n, 5),
            "null_margin":    round(float(null_margin), 5),
            "null_pred":      null_pred,
            "null_correct":   null_pred == label,
            "flipped":        flipped,
            "margin_shift":   round(abs(float(orig_margin - null_margin)), 5),
        }
        results.append(rec)

        # Checkpoint
        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f)

        eta_s = (time.time() - t_total) / (i + 1) * (len(remaining) - i - 1)
        print(f"  ETA: {eta_s/60:.0f} min")

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    summary = {}
    for attr in ATTRS:
        recs = [r for r in results if r["attr"] == attr]
        if not recs:
            continue
        flip_rate   = np.mean([r["flipped"] for r in recs])
        margin_shift = np.mean([r["margin_shift"] for r in recs])
        acc_orig    = np.mean([r["orig_correct"] for r in recs])
        acc_null    = np.mean([r["null_correct"] for r in recs])

        pv_flip  = [(r["patient_id"], int(r["flipped"])) for r in recs]
        pv_shift = [(r["patient_id"], r["margin_shift"]) for r in recs]
        ci_flip  = bootstrap_ci(pv_flip)
        ci_shift = bootstrap_ci(pv_shift)

        summary[attr] = {
            "n":                len(recs),
            "flip_rate":        round(float(flip_rate),   4),
            "flip_ci_95":       [round(ci_flip[0], 4), round(ci_flip[1], 4)],
            "margin_shift_mean":round(float(margin_shift),4),
            "margin_shift_ci95":[round(ci_shift[0], 4), round(ci_shift[1], 4)],
            "acc_orig":         round(float(acc_orig),   4),
            "acc_null":         round(float(acc_null),   4),
        }
        print(f"\n{attr}: flip_rate={flip_rate:.4f} [{ci_flip[0]:.4f},{ci_flip[1]:.4f}] "
              f"acc_orig={acc_orig:.4f} acc_null={acc_null:.4f}")

    out = {"seed": SEED, "summary": summary, "results": results}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f)
    total_min = (time.time() - t_total) / 60
    print(f"\nDone. {len(results)}/{len(plan)} ECGs. Time: {total_min:.1f} min")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
