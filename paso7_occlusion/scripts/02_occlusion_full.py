"""
E6 (full run) — Lead masking + temporal sliding window over all test ECGs.

Same methodology as 01_occlusion_pilot.py but uses ALL yes-class ECGs from
the test split and an equal number of randomly-sampled no-class ECGs
(balanced, seed=42).  Checkpoint is written after every ECG so the run
can be interrupted and resumed.

Output: paso7_occlusion/resultados/occlusion_full.json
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
OUT_DIR     = BASE_DIR / "resultados"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH    = OUT_DIR / "occlusion_full.json"
CKPT_PATH   = OUT_DIR / "occlusion_full_ckpt.json"   # resume checkpoint

# ── Config ─────────────────────────────────────────────────────────────────────
ATTRIBUTES  = ["NDT", "LAFB", "ASMI"]
WIN_LEN     = 100       # 0.2 s at 500 Hz
WIN_STRIDE  = 50        # 0.1 s
FS          = 500
N_LEADS     = 12
N_SAMPLES   = 5000
N_WINDOWS   = (N_SAMPLES - WIN_LEN) // WIN_STRIDE + 1   # 99
SEED        = 42

LEAD_NAMES  = ["I", "II", "III", "aVR", "aVL", "aVF",
               "V1", "V2", "V3", "V4", "V5", "V6"]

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


# ── Full ECG selection (balanced, all yes + same N no) ─────────────────────────
def select_full_ecgs(attr):
    """
    Returns list of (ecg_id, label) from the test split of G1 pairs.
    Takes ALL yes-class ECGs and an equal number of no-class ECGs (seed=42).
    """
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)
    test_pairs = [p for p in pairs if p["split"] == "test"]

    ecg_labels = {}
    for p in test_pairs:
        ecg_labels[p["ecg_a"]] = p["label_a"]
        ecg_labels[p["ecg_b"]] = p["label_b"]

    yes_ecgs = sorted([eid for eid, lbl in ecg_labels.items() if lbl == "yes"])
    no_ecgs  = sorted([eid for eid, lbl in ecg_labels.items() if lbl == "no"])

    rng = np.random.default_rng(SEED)
    n_yes = len(yes_ecgs)
    if len(no_ecgs) >= n_yes:
        no_ecgs = rng.choice(no_ecgs, size=n_yes, replace=False).tolist()
        no_ecgs.sort()
    # (if fewer no than yes, use all no — shouldn't happen in practice)

    selected = [(eid, "yes") for eid in yes_ecgs] + [(eid, "no") for eid in no_ecgs]
    return selected


# ── Main experiment ────────────────────────────────────────────────────────────
def run_occlusion(model, tokenizer, device, yn_tuple, attr, ecg_id, label):
    question = ATTR_QUESTIONS[attr]
    ecg_np   = load_ecg_np(ecg_id)

    by, bn  = infer(model, tokenizer, ecg_np, question, device, yn_tuple)
    base_m  = oriented_margin(by, bn, label)

    lead_sensitivities = []
    for lead_idx in range(N_LEADS):
        masked = ecg_np.copy()
        masked[lead_idx, :] = 0.0
        my, mn = infer(model, tokenizer, masked, question, device, yn_tuple)
        lead_sensitivities.append(round(float(base_m - oriented_margin(my, mn, label)), 5))

    temporal_sensitivities = []
    temporal_centers       = []
    for w in range(N_WINDOWS):
        t_start  = w * WIN_STRIDE
        t_end    = t_start + WIN_LEN
        occluded = ecg_np.copy()
        occluded[:, t_start:t_end] = 0.0
        oy, on   = infer(model, tokenizer, occluded, question, device, yn_tuple)
        temporal_sensitivities.append(round(float(base_m - oriented_margin(oy, on, label)), 5))
        temporal_centers.append(round((t_start + WIN_LEN / 2) / FS, 4))

    return {
        "ecg_id":    int(ecg_id),
        "attr":      attr,
        "label":     label,
        "question":  question,
        "baseline_yes":    round(float(by), 5),
        "baseline_no":     round(float(bn), 5),
        "baseline_margin": round(float(base_m), 5),
        "prediction": "yes" if by > bn else "no",
        "correct":    (by > bn) == (label == "yes"),
        "lead_sensitivities":        lead_sensitivities,
        "temporal_sensitivities":    temporal_sensitivities,
        "temporal_window_centers_s": temporal_centers,
        "lead_names":        LEAD_NAMES,
        "win_len_samples":   WIN_LEN,
        "win_stride_samples": WIN_STRIDE,
    }


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--attr", choices=ATTRIBUTES, default=None)
    args = parser.parse_args()

    attrs = [args.attr] if args.attr else ATTRIBUTES

    plan = []
    for attr in attrs:
        for ecg_id, label in select_full_ecgs(attr):
            plan.append({"attr": attr, "ecg_id": ecg_id, "label": label})

    n_passes = len(plan) * (1 + N_LEADS + N_WINDOWS)
    print(f"\nE6 full run plan:")
    print(f"  Attributes : {attrs}")
    print(f"  ECGs total : {len(plan)}")
    for attr in attrs:
        sub = [p for p in plan if p["attr"] == attr]
        n_y = sum(1 for p in sub if p["label"] == "yes")
        n_n = sum(1 for p in sub if p["label"] == "no")
        print(f"    {attr}: {len(sub)} ECGs  (yes={n_y}, no={n_n})")
    print(f"  Lead masks : {N_LEADS} per ECG")
    print(f"  Temp wins  : {N_WINDOWS} per ECG (win={WIN_LEN} stride={WIN_STRIDE} @ {FS}Hz)")
    print(f"  Total fwd  : {n_passes:,}")
    print(f"  Est. time  : {n_passes*0.3/60:.0f} min  (~{n_passes*0.3/3600:.1f} h at 0.3 s/pass)")
    print(f"  Output     : {OUT_PATH}")

    if args.dry_run:
        print("\n[dry-run] Exiting.")
        return

    # Resume: load already-done ecg_ids
    done_keys = set()
    existing_results = []
    if CKPT_PATH.exists():
        with open(CKPT_PATH, encoding="utf-8") as f:
            ckpt = json.load(f)
        existing_results = ckpt.get("results", [])
        done_keys = {(r["attr"], r["ecg_id"]) for r in existing_results}
        print(f"\nResuming: {len(done_keys)} ECGs already done.")

    remaining = [p for p in plan if (p["attr"], p["ecg_id"]) not in done_keys]
    print(f"  Remaining: {len(remaining)} ECGs\n")

    model, tokenizer, device = load_model()
    yn_tuple = yes_no_ids(tokenizer)

    results    = list(existing_results)
    t_total    = time.time()
    n_done     = len(done_keys)

    for i, item in enumerate(remaining):
        global_i = n_done + i + 1
        t0 = time.time()
        print(f"[{global_i}/{len(plan)}] {item['attr']} ecg_id={item['ecg_id']} label={item['label']}")
        try:
            rec     = run_occlusion(model, tokenizer, device, yn_tuple,
                                    item["attr"], item["ecg_id"], item["label"])
            elapsed = time.time() - t0
            print(f"  baseline: yes={rec['baseline_yes']:.3f} no={rec['baseline_no']:.3f} "
                  f"margin={rec['baseline_margin']:.3f} pred={rec['prediction']} "
                  f"correct={rec['correct']}  ({elapsed:.1f}s)")
            top3 = sorted(range(N_LEADS), key=lambda x: -abs(rec["lead_sensitivities"][x]))[:3]
            for li in top3:
                print(f"  lead {LEAD_NAMES[li]:4}: Δ={rec['lead_sensitivities'][li]:+.4f}")
            results.append(rec)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # Checkpoint after every ECG
        payload = {"config": {
            "win_len": WIN_LEN, "win_stride": WIN_STRIDE,
            "n_windows": N_WINDOWS, "fs": FS,
            "attrs": attrs, "seed": SEED,
        }, "results": results}
        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        # ETA
        elapsed_total = time.time() - t_total
        done_so_far   = i + 1
        eta_s = elapsed_total / done_so_far * (len(remaining) - done_so_far)
        print(f"  ETA: {eta_s/60:.0f} min remaining")

    # Final save
    payload = {"config": {
        "win_len": WIN_LEN, "win_stride": WIN_STRIDE,
        "n_windows": N_WINDOWS, "fs": FS,
        "attrs": attrs, "seed": SEED,
    }, "results": results}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    total_min = (time.time() - t_total) / 60
    print(f"\nDone. {len(results)}/{len(plan)} ECGs processed.")
    print(f"Total time: {total_min:.1f} min")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
