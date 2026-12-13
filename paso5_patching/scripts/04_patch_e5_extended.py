"""
E5 Extended — adds ecg_conv and ecg_enc_L6 hooks to the existing experiment.

Runs activation patching on the SAME 300-pair manifest from patch_progress.json,
but only for two new hooks not covered in patch_results_v2.json:
  - ecg_conv:    output of ConvFeatureExtraction [B, 312, 256]
  - ecg_enc_L6:  output of encoder layer 6     [313, B, 768]  (T-first)

Scientific motivation:
  patch_results_v2.json shows UNIFORM flip rates across all 5 existing hooks.
  ecg_conv has probe AUC ≈ 0.51–0.60 (near-random), much lower than
  ecg_enc_L0–L11 (AUC ≥ 0.88–0.994). If patching ecg_conv also produces
  the same flip rate, it rules out that the uniform result is an artifact
  of the hooks chosen. If ecg_conv shows LOWER flip rate, it confirms that
  the separability threshold (between conv and transformer) is also the
  causal threshold.

Output: patch_results_v2_extended.json  (same schema as v2)
        patch_analysis_v2_extended.json (same analysis format)

Usage (from paso5_patching dir or any):
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/04_patch_e5_extended.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

BASE_DIR     = Path(__file__).parent.parent
PAIRS_DIR    = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR  = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR   = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
PTB_CSV      = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
PROGRESS_OLD = BASE_DIR / "resultados" / "patch_progress.json"
OUT_PATH     = BASE_DIR / "resultados" / "patch_results_v2_extended.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]

# Only the two new hooks
NEW_HOOK_POINTS = {
    "ecg_conv":   "model.ecg_encoder.ecg_encoder.feature_extractor",
    "ecg_enc_L6": "model.ecg_encoder.ecg_encoder.encoder.layers.6",
}

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


# ── Model helpers ──────────────────────────────────────────────────────────────
def load_model():
    from transformers import AutoModel, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"  Model loaded in {time.time()-t0:.1f}s  device={device}")
    return model, tokenizer, device


def load_patient_map():
    df = pd.read_csv(PTB_CSV, usecols=["ecg_id", "patient_id"])
    return {row.ecg_id: int(row.patient_id) for row in df.itertuples()}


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


def yes_no_ids(tokenizer):
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids  = tokenizer.encode("no",  add_special_tokens=False)
    Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    No_ids  = tokenizer.encode("No",  add_special_tokens=False)
    return yes_ids, no_ids, Yes_ids, No_ids


def logits_to_yn(logits, yes_ids, no_ids, Yes_ids, No_ids):
    y = max(logits[yes_ids[0]].item() if yes_ids else -999,
            logits[Yes_ids[0]].item() if Yes_ids else -999)
    n = max(logits[no_ids[0]].item()  if no_ids  else -999,
            logits[No_ids[0]].item()  if No_ids  else -999)
    return float(y), float(n)


def forward_capture(model, inputs, ecg_t, yn_ids):
    named    = dict(model.named_modules())
    captured = {}
    handles  = []
    for hook_name, hook_path in NEW_HOOK_POINTS.items():
        mod = named.get(hook_path)
        if mod is None:
            print(f"  WARNING: hook path not found: {hook_path}")
            continue
        def _hook(m, inp, out, k=hook_name):
            captured[k] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        handles.append(mod.register_forward_hook(_hook))
    with torch.no_grad():
        out = model(input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    ecg=ecg_t)
    for h in handles:
        h.remove()
    logits = out.logits[0, -1, :]
    y, n = logits_to_yn(logits, *yn_ids)
    return captured, y, n


def patch_forward(model, hook_path, patch_tensor, inputs, ecg_t, yn_ids):
    named = dict(model.named_modules())
    mod   = named.get(hook_path)
    if mod is None:
        return None, None
    dev = next(model.parameters()).device
    def _patch(m, inp, out):
        pt = patch_tensor.to(dev)
        return (pt,) + out[1:] if isinstance(out, tuple) else pt
    h = mod.register_forward_hook(_patch)
    try:
        with torch.no_grad():
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        ecg=ecg_t)
        logits = out.logits[0, -1, :]
        y, n = logits_to_yn(logits, *yn_ids)
    finally:
        h.remove()
    return y, n


def oriented_margin(score_yes, score_no, donor_label):
    return (score_yes - score_no) if donor_label == "yes" else (score_no - score_yes)


# ── Manifest ───────────────────────────────────────────────────────────────────
def load_manifest():
    with open(PROGRESS_OLD, encoding="utf-8") as f:
        prog = json.load(f)
    done_keys = prog["done_keys"]

    pair_index = {}
    for attr in ATTRIBUTES:
        for group, label in [("G1", "G1_opposite"), ("G2", "G2_samelabel")]:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
            for r in rows:
                key = (label, attr, r["ecg_a"], r["ecg_b"])
                pair_index[key] = r

    manifest = []
    for dk in done_keys:
        key = tuple(dk)
        row = pair_index.get(key)
        if row is None:
            print(f"  WARNING: pair not found: {key}")
            continue
        manifest.append({
            "group":    key[0],
            "attr":     key[1],
            "ecg_a":    row["ecg_a"],
            "ecg_b":    row["ecg_b"],
            "label_a":  row["label_a"],
            "label_b":  row["label_b"],
            "question": ATTR_QUESTIONS[key[1]],
            "split":    row["split"],
        })
    return manifest


# ── Process pair ───────────────────────────────────────────────────────────────
def process_pair(model, tokenizer, device, pair, patient_map, yn_ids, results, failures):
    eid_a, eid_b = pair["ecg_a"], pair["ecg_b"]
    lbl_a, lbl_b = pair["label_a"], pair["label_b"]
    question = pair["question"]
    group, attr, split = pair["group"], pair["attr"], pair["split"]
    pid_a = patient_map.get(eid_a, -1)
    pid_b = patient_map.get(eid_b, -1)

    try:
        ecg_a = load_ecg(eid_a).unsqueeze(0).to(device)
        ecg_b = load_ecg(eid_b).unsqueeze(0).to(device)
    except Exception as e:
        failures.append({"pair": [eid_a, eid_b], "stage": "load_ecg", "error": str(e)})
        return

    inputs = tokenizer(question, return_tensors="pt").to(device)

    try:
        acts_a, yes_a, no_a = forward_capture(model, inputs, ecg_a, yn_ids)
        acts_b, yes_b, no_b = forward_capture(model, inputs, ecg_b, yn_ids)
    except Exception as e:
        failures.append({"pair": [eid_a, eid_b], "stage": "forward_baseline", "error": str(e)})
        del ecg_a, ecg_b
        torch.cuda.empty_cache()
        return

    pred_a = "yes" if yes_a > no_a else "no"
    pred_b = "yes" if yes_b > no_b else "no"

    for direction, (eid_h, eid_d, lbl_h, lbl_d, pid_h, pid_d,
                    yes_h, no_h, pred_h, acts_h, ecg_h, acts_d) in [
        ("A_to_B", (eid_a, eid_b, lbl_a, lbl_b, pid_a, pid_b,
                    yes_a, no_a, pred_a, acts_a, ecg_a, acts_b)),
        ("B_to_A", (eid_b, eid_a, lbl_b, lbl_a, pid_b, pid_a,
                    yes_b, no_b, pred_b, acts_b, ecg_b, acts_a)),
    ]:
        m_base = oriented_margin(yes_h, no_h, lbl_d)

        for hook_name, hook_path in NEW_HOOK_POINTS.items():
            act_donor = acts_d.get(hook_name)
            if act_donor is None:
                failures.append({
                    "pair": [eid_h, eid_d], "stage": "missing_hook",
                    "hook": hook_name, "direction": direction
                })
                continue

            try:
                yp, np_ = patch_forward(model, hook_path, act_donor, inputs, ecg_h, yn_ids)
            except Exception as e:
                failures.append({
                    "pair": [eid_h, eid_d], "stage": "patch_forward",
                    "hook": hook_name, "direction": direction, "error": str(e)
                })
                continue

            if yp is None:
                continue

            pred_p = "yes" if yp > np_ else "no"
            m_patch = oriented_margin(yp, np_, lbl_d)
            dm = m_patch - m_base

            flip       = pred_p != pred_h
            flip_to_d  = flip and (pred_p == lbl_d)
            match_d    = pred_p == lbl_d
            margin_sh  = dm > 0

            results.append({
                "group": group, "attr": attr, "split": split,
                "eid_host": eid_h, "eid_donor": eid_d,
                "pid_host": pid_h, "pid_donor": pid_d,
                "label_host": lbl_h, "label_donor": lbl_d,
                "question": question,
                "baseline_yes": round(yes_h, 5), "baseline_no": round(no_h, 5),
                "patched_yes":  round(yp, 5),    "patched_no":  round(np_, 5),
                "baseline_margin": round(m_base, 5),
                "patched_margin":  round(m_patch, 5),
                "delta_margin":    round(dm, 5),
                "pred_baseline": pred_h, "pred_patched": pred_p,
                "hook": hook_name, "direction": direction,
                "match_donor":   match_d,
                "flip":          flip,
                "flip_to_donor": flip_to_d,
                "margin_shift":  margin_sh,
            })

    del ecg_a, ecg_b
    if device == "cuda":
        torch.cuda.empty_cache()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  E5 EXTENDED — ecg_conv + ecg_enc_L6 hooks")
    print("=" * 70)

    manifest = load_manifest()
    print(f"  Manifest: {len(manifest)} pairs")

    model, tokenizer, device = load_model()
    patient_map = load_patient_map()
    yn_ids = yes_no_ids(tokenizer)

    results  = []
    failures = []
    t_start  = time.time()
    SAVE_EVERY = 20

    for i, pair in enumerate(manifest):
        process_pair(model, tokenizer, device, pair, patient_map, yn_ids, results, failures)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  [{i+1}/{len(manifest)}] results={len(results)} "
                  f"failures={len(failures)} elapsed={elapsed:.0f}s")
        if (i + 1) % SAVE_EVERY == 0:
            payload = {"results": results, "failures": failures,
                       "coverage": f"{i+1}/{len(manifest)}",
                       "new_hooks": list(NEW_HOOK_POINTS.keys())}
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f)

    total_min = (time.time() - t_start) / 60
    print(f"\nDone. {len(results)} results, {len(failures)} failures. {total_min:.1f} min")

    payload = {"results": results, "failures": failures,
               "coverage": f"{len(manifest)}/{len(manifest)}",
               "new_hooks": list(NEW_HOOK_POINTS.keys())}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved: {OUT_PATH}")

    # Quick summary
    from collections import defaultdict
    by_hook_attr_grp = defaultdict(lambda: {"n": 0, "flip": 0})
    for r in results:
        if r["split"] == "test":
            k = (r["hook"], r["attr"], r["group"])
            by_hook_attr_grp[k]["n"] += 1
            by_hook_attr_grp[k]["flip"] += r["flip_to_donor"]

    print("\n=== Quick summary (test, dedup by pair) ===")
    # Deduplicate by (eid_host, eid_donor, direction) per hook
    seen = set()
    dedup = defaultdict(list)
    for r in results:
        if r["split"] != "test":
            continue
        pk = (r["eid_host"], r["eid_donor"], r["direction"], r["hook"])
        if pk not in seen:
            seen.add(pk)
            dedup[(r["hook"], r["attr"], r["group"])].append(r)

    for hook in NEW_HOOK_POINTS:
        for attr in ATTRIBUTES:
            for grp in ["G1_opposite", "G2_samelabel"]:
                recs = dedup[(hook, attr, grp)]
                if not recs:
                    continue
                n = len(recs)
                flip = sum(r["flip_to_donor"] for r in recs) / n
                ms   = sum(r["margin_shift"] for r in recs) / n
                print(f"  {hook:15} {attr:5} {grp:14} n={n:3} flip={flip:.3f} mshift={ms:.3f}")


if __name__ == "__main__":
    main()
