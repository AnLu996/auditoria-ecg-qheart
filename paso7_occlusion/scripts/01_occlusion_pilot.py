"""
E6 — Occlusion pilot: lead masking + temporal sliding window.

Methodology:
  For a small pilot set (N_PER_ATTR ECGs per attribute from test split):
  1. Baseline forward: get (score_yes, score_no) on unmodified ECG.
  2. Lead masking (12 passes): zero out one lead at a time, re-run forward.
     Sensitivity for lead l = oriented_margin_baseline - oriented_margin_masked_l
  3. Temporal occlusion (N_WINDOWS passes): zero out a [WIN_LEN]-sample window
     across ALL 12 leads simultaneously, re-run forward.
     Sensitivity at window w = oriented_margin_baseline - oriented_margin_occluded_w

Oriented margin:
  label=yes → M = score_yes - score_no   (positive = model favors 'yes')
  label=no  → M = score_no  - score_yes

A positive Δ at a given region/lead means occluding it reduces the correct-label
confidence — i.e. that region is SUPPORTING the model's response.

Output (paso7_occlusion/resultados/occlusion_pilot.json):
  List of records:
  {
    "ecg_id": int,
    "attr": str,
    "label": "yes"|"no",
    "question": str,
    "baseline_yes": float,
    "baseline_no": float,
    "baseline_margin": float,
    "lead_sensitivities": [float×12],   # Δ per lead
    "temporal_sensitivities": [float×N_WINDOWS],  # Δ per time window
    "temporal_window_centers": [float×N_WINDOWS]  # center in seconds
  }

Usage:
    $env:HF_TOKEN = "hf_..."
    python scripts/01_occlusion_pilot.py
    # or --dry-run to show config only
    # or --attr NDT to run a single attribute
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import wfdb

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
PAIRS_DIR   = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
PTB_CSV     = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_DIR     = BASE_DIR / "resultados"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH    = OUT_DIR / "occlusion_pilot.json"

# ── Config ─────────────────────────────────────────────────────────────────────
ATTRIBUTES   = ["NDT", "LAFB", "ASMI"]
N_PER_ATTR   = 5          # ECGs per attribute (pilot: small)
WIN_LEN      = 100        # occlusion window length in samples (0.2 s at 500 Hz)
WIN_STRIDE   = 50         # stride in samples (0.1 s)
FS           = 500        # sampling frequency
N_LEADS      = 12
N_SAMPLES    = 5000
N_WINDOWS    = (N_SAMPLES - WIN_LEN) // WIN_STRIDE + 1  # 99

LEAD_NAMES   = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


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
    if device == "cuda":
        print(f"  VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return model, tokenizer, device


def yes_no_ids(tokenizer):
    def _tok(t):
        ids = tokenizer.encode(t, add_special_tokens=False)
        return ids[0] if ids else None
    return _tok("yes"), _tok("Yes"), _tok("no"), _tok("No")


@torch.no_grad()
def infer(model, tokenizer, ecg_np, question, device, yn_tuple):
    """
    ecg_np: np.float32 [12, 5000] — already z-scored
    Returns (score_yes, score_no) as floats.
    """
    yes_lc, yes_uc, no_lc, no_uc = yn_tuple
    ecg_t = torch.tensor(ecg_np, dtype=torch.float32).unsqueeze(0).to(device)
    inputs = tokenizer(question, return_tensors="pt").to(device)
    out = model(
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


def oriented_margin(score_yes, score_no, label):
    return (score_yes - score_no) if label == "yes" else (score_no - score_yes)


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


# ── Pilot ECG selection ────────────────────────────────────────────────────────
def select_pilot_ecgs(attr, n_per_attr=N_PER_ATTR):
    """
    Select N_PER_ATTR ECGs from test split of G1 pairs for the given attribute.
    Tries to balance yes/no labels.
    """
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)
    test_pairs = [p for p in pairs if p["split"] == "test"]

    # Collect unique ECGs with labels
    ecg_labels = {}
    for p in test_pairs:
        ecg_labels[p["ecg_a"]] = p["label_a"]
        ecg_labels[p["ecg_b"]] = p["label_b"]

    yes_ecgs = [eid for eid, lbl in ecg_labels.items() if lbl == "yes"]
    no_ecgs  = [eid for eid, lbl in ecg_labels.items() if lbl == "no"]

    # Deterministic selection: sort and take first N/2 from each
    yes_ecgs.sort()
    no_ecgs.sort()
    n_yes = n_per_attr // 2
    n_no  = n_per_attr - n_yes
    selected = yes_ecgs[:n_yes] + no_ecgs[:n_no]
    labels   = ["yes"] * n_yes + ["no"] * n_no
    return list(zip(selected, labels))


# ── Main experiment ────────────────────────────────────────────────────────────
def run_occlusion(model, tokenizer, device, yn_tuple, attr, ecg_id, label):
    question = ATTR_QUESTIONS[attr]
    ecg_np = load_ecg_np(ecg_id)

    # Baseline
    by, bn = infer(model, tokenizer, ecg_np, question, device, yn_tuple)
    base_m = oriented_margin(by, bn, label)

    # --- Lead masking ---
    lead_sensitivities = []
    for lead_idx in range(N_LEADS):
        masked = ecg_np.copy()
        masked[lead_idx, :] = 0.0
        my, mn = infer(model, tokenizer, masked, question, device, yn_tuple)
        delta = base_m - oriented_margin(my, mn, label)
        lead_sensitivities.append(round(float(delta), 5))

    # --- Temporal occlusion ---
    temporal_sensitivities = []
    temporal_centers = []
    for w in range(N_WINDOWS):
        t_start = w * WIN_STRIDE
        t_end   = t_start + WIN_LEN
        occluded = ecg_np.copy()
        occluded[:, t_start:t_end] = 0.0  # zero all leads in this window
        oy, on = infer(model, tokenizer, occluded, question, device, yn_tuple)
        delta = base_m - oriented_margin(oy, on, label)
        temporal_sensitivities.append(round(float(delta), 5))
        center_s = (t_start + WIN_LEN / 2) / FS
        temporal_centers.append(round(center_s, 4))

    return {
        "ecg_id": int(ecg_id),
        "attr": attr,
        "label": label,
        "question": question,
        "baseline_yes": round(float(by), 5),
        "baseline_no": round(float(bn), 5),
        "baseline_margin": round(float(base_m), 5),
        "prediction": "yes" if by > bn else "no",
        "correct": (by > bn) == (label == "yes"),
        "lead_sensitivities": lead_sensitivities,
        "temporal_sensitivities": temporal_sensitivities,
        "temporal_window_centers_s": temporal_centers,
        "lead_names": LEAD_NAMES,
        "win_len_samples": WIN_LEN,
        "win_stride_samples": WIN_STRIDE,
    }


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--attr", choices=ATTRIBUTES, default=None,
                        help="Run only this attribute")
    args = parser.parse_args()

    attrs = [args.attr] if args.attr else ATTRIBUTES

    # Collect pilot plan
    plan = []
    for attr in attrs:
        for ecg_id, label in select_pilot_ecgs(attr):
            plan.append({"attr": attr, "ecg_id": ecg_id, "label": label})

    n_passes = len(plan) * (1 + N_LEADS + N_WINDOWS)
    print(f"\nOcclusion pilot plan:")
    print(f"  Attributes: {attrs}")
    print(f"  ECGs: {len(plan)} total ({N_PER_ATTR} per attr)")
    print(f"  Lead masks: {N_LEADS} per ECG")
    print(f"  Temporal windows: {N_WINDOWS} per ECG (win={WIN_LEN}s stride={WIN_STRIDE}s @ {FS}Hz)")
    print(f"  Total forward passes: {n_passes}")
    print(f"  Estimated time (0.3s/pass on GPU): {n_passes*0.3/60:.1f} min")
    print()
    for item in plan:
        print(f"  {item['attr']:6} ecg_id={item['ecg_id']:6} label={item['label']}")

    if args.dry_run:
        print("\n[dry-run] Exiting without running inference.")
        return

    model, tokenizer, device = load_model()
    yn_tuple = yes_no_ids(tokenizer)

    results = []
    t_total = time.time()
    for i, item in enumerate(plan):
        t0 = time.time()
        print(f"\n[{i+1}/{len(plan)}] {item['attr']} ecg_id={item['ecg_id']} label={item['label']}")
        try:
            rec = run_occlusion(model, tokenizer, device, yn_tuple,
                                item["attr"], item["ecg_id"], item["label"])
            elapsed = time.time() - t0
            print(f"  baseline: yes={rec['baseline_yes']:.3f} no={rec['baseline_no']:.3f} "
                  f"margin={rec['baseline_margin']:.3f} pred={rec['prediction']} "
                  f"correct={rec['correct']}  ({elapsed:.1f}s)")
            # Top-3 leads by sensitivity
            lead_sens = rec["lead_sensitivities"]
            top3 = sorted(range(N_LEADS), key=lambda x: -abs(lead_sens[x]))[:3]
            for li in top3:
                print(f"  lead {LEAD_NAMES[li]:4}: Δ={lead_sens[li]:+.4f}")
            results.append(rec)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # Checkpoint after each ECG
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({"config": {
                "n_per_attr": N_PER_ATTR,
                "win_len": WIN_LEN, "win_stride": WIN_STRIDE,
                "n_windows": N_WINDOWS, "fs": FS,
                "attrs": attrs,
            }, "results": results}, f, indent=2)

    total_min = (time.time() - t_total) / 60
    print(f"\nDone. {len(results)}/{len(plan)} ECGs. Total time: {total_min:.1f} min")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
