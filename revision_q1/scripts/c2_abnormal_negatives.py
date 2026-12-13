"""
C2 — G1 con negativos anormales (CM4 — sesgo de negativos normales).

Problema que corrige:
  Los negativos en G1/G2/G3 son ECGs con NORM=100%. Esto puede inflar la
  exactitud si el modelo detecta cualquier anormalidad, no el atributo específico.

Solución:
  Construir pares G1 donde los negativos son ECGs con OTRAS patologías
  (no NORM, y el atributo específico no aparece en scp_codes).
  Si la exactitud cae significativamente, sugiere que el modelo distingue
  "normal vs. anormal" más que el atributo específico.

Protocolo:
  1. Cargar PTB-XL metadata.
  2. Para cada atributo: positivos = scp_codes[attr] == 100 (mismo criterio).
     Negativos anormales = no tienen el atributo, y NORM < 50 (o ausente),
     es decir, tienen alguna patología pero no la del atributo.
  3. Construir pares balanceados en el split de prueba.
  4. Correr inferencia Q-HEART sobre estos pares.
  5. Comparar acc_both con la G1 original.

Output: revision_q1/resultados/c2_abnormal_negatives.json
"""

import argparse
import ast
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

BASE_DIR    = Path(__file__).parent.parent.parent
META_CSV    = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
RECORDS_DIR = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR / "paso1_viabilidad" / "data" / "models" / "qheart"
OUT_DIR     = Path(__file__).parent.parent / "resultados"
OUT_PATH    = OUT_DIR / "c2_abnormal_negatives.json"
CKPT_PATH   = OUT_DIR / "c2_abnormal_negatives_ckpt.json"

ATTRS      = ["NDT", "LAFB", "ASMI"]
SEED       = 42
N_SAMPLES  = 5000
MAX_PAIRS  = 200   # per attribute in test split

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


def parse_scp(raw):
    if isinstance(raw, dict):
        return raw
    try:
        return ast.literal_eval(str(raw))
    except Exception:
        return {}


def fold_split(fold: int) -> str:
    if fold <= 8:
        return "train"
    return "val" if fold == 9 else "test"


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


def load_model():
    from transformers import AutoModel, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device).eval()
    print(f"  Loaded  device={device}")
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


def build_abnormal_pairs(df, attr, rng):
    """Build up to MAX_PAIRS G1 pairs with abnormal negatives in test split."""
    df["scp_parsed"] = df["scp_codes"].apply(parse_scp)

    test_df = df[df["split"] == "test"].copy()

    # Positives: attr == 100
    pos = test_df[test_df["scp_parsed"].apply(lambda s: s.get(attr, 0) >= 100)]
    pos_ids = pos["ecg_id"].astype(int).tolist()

    # Abnormal negatives: attr not present OR < 50, AND NORM not 100
    def is_abnormal_neg(scp):
        if scp.get(attr, 0) >= 50:
            return False
        if scp.get("NORM", 0) >= 100:
            return False
        return True

    neg = test_df[test_df["scp_parsed"].apply(is_abnormal_neg)]
    neg_ids = neg["ecg_id"].astype(int).tolist()

    print(f"  {attr}: positives={len(pos_ids)}, abnormal_negatives={len(neg_ids)}")

    if len(pos_ids) == 0 or len(neg_ids) == 0:
        return []

    # Build balanced pairs
    rng_shuf = np.random.default_rng(rng.integers(1 << 31))
    pos_shuf = rng_shuf.permutation(pos_ids).tolist()
    neg_shuf = rng_shuf.permutation(neg_ids).tolist()

    n = min(len(pos_shuf), len(neg_shuf), MAX_PAIRS)
    pairs = []
    for i in range(n):
        pairs.append({
            "attr":    attr,
            "ecg_a":   pos_shuf[i],
            "label_a": "yes",
            "ecg_b":   neg_shuf[i],
            "label_b": "no",
            "neg_type": "abnormal",
        })
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("Loading PTB-XL metadata...")
    df = pd.read_csv(META_CSV)
    df["split"] = df["strat_fold"].apply(fold_split)

    rng  = np.random.default_rng(SEED)
    plan = []
    for attr in ATTRS:
        plan.extend(build_abnormal_pairs(df, attr, rng))

    print(f"\nC2 Abnormal Negatives plan:")
    for attr in ATTRS:
        n = sum(1 for p in plan if p["attr"] == attr)
        print(f"  {attr}: {n} pairs")
    print(f"  Total: {len(plan)} pairs → {len(plan)*2} inferences")
    print(f"  Est. time: ~{len(plan)*2*0.3/60:.0f} min")

    if args.dry_run:
        print("\n[dry-run] Exiting.")
        return

    done_keys = set()
    existing  = []
    if CKPT_PATH.exists():
        with open(CKPT_PATH, encoding="utf-8") as f:
            ckpt = json.load(f)
        existing  = ckpt.get("results", [])
        done_keys = {(r["attr"], r["ecg_a"], r["ecg_b"]) for r in existing}
        print(f"\nResuming: {len(done_keys)} done.")

    remaining = [p for p in plan
                 if (p["attr"], p["ecg_a"], p["ecg_b"]) not in done_keys]
    print(f"  Remaining: {len(remaining)}\n")

    model, tokenizer, device = load_model()
    yn_tuple = yes_no_ids(tokenizer)

    results = list(existing)
    t_total = time.time()

    for i, pair in enumerate(remaining):
        global_i = len(done_keys) + i + 1
        t0       = time.time()
        attr     = pair["attr"]
        question = ATTR_QUESTIONS[attr]

        try:
            ecg_a = load_ecg_np(pair["ecg_a"])
            ecg_b = load_ecg_np(pair["ecg_b"])
        except Exception as e:
            print(f"[{global_i}] Load error: {e}")
            continue

        try:
            ya, na = infer(model, tokenizer, ecg_a, question, device, yn_tuple)
            yb, nb = infer(model, tokenizer, ecg_b, question, device, yn_tuple)
        except Exception as e:
            print(f"[{global_i}] Infer error: {e}")
            continue

        pred_a       = "yes" if ya > na else "no"
        pred_b       = "yes" if yb > nb else "no"
        correct_both = (pred_a == pair["label_a"]) and (pred_b == pair["label_b"])

        elapsed = time.time() - t0
        print(f"[{global_i}/{len(plan)}] {attr} a={pair['ecg_a']}({pred_a}) "
              f"b={pair['ecg_b']}({pred_b}) correct_both={correct_both} ({elapsed:.1f}s)")

        results.append({
            "attr":        attr,
            "ecg_a":       pair["ecg_a"],
            "label_a":     pair["label_a"],
            "ecg_b":       pair["ecg_b"],
            "label_b":     pair["label_b"],
            "neg_type":    pair["neg_type"],
            "pred_a":      pred_a,
            "pred_b":      pred_b,
            "correct_both": correct_both,
            "margin_a":    round(float(ya - na), 5),
            "margin_b":    round(float(yb - nb), 5),
        })
        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f)

        eta_s = (time.time() - t_total) / (i + 1) * (len(remaining) - i - 1)
        print(f"  ETA: {eta_s/60:.0f} min")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    summary = {}
    for attr in ATTRS:
        recs = [r for r in results if r["attr"] == attr]
        if not recs:
            continue
        acc_both = np.mean([r["correct_both"] for r in recs])
        summary[attr] = {
            "n_pairs":  len(recs),
            "acc_both": round(float(acc_both), 4),
            "neg_type": "abnormal",
        }
        print(f"\n{attr}: acc_both_abnormal_neg = {acc_both:.4f}  (n={len(recs)})")

    out = {"seed": SEED, "summary": summary, "results": results}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
