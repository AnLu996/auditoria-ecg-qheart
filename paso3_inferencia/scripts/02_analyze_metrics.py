"""
Paso 3 — Script 02: Métricas extendidas por partición y grupo.

Diferencias respecto a las métricas de 01_run_inference.py:
  - Separa train / val / test en todos los grupos.
  - G1: exactitud individual (acc_a, acc_b) y conjunta (acc_both).
  - G2: consistencia + corrección separadas
        (consistir en la respuesta incorrecta ≠ acertar).
  - G3: consistencia + corrección; marca "parcial" mientras falten infs.
  - Reporta pares planificados / evaluados / omitidos.
  - Puede usar pares de v1 (original) o v2 (G2 cuotas corregidas).

Uso:
    python scripts/02_analyze_metrics.py          # usa pairs/ (v1)
    python scripts/02_analyze_metrics.py --v2     # usa pairs_v2/

Genera:
    resultados/metrics_extended.json        (v1)
    resultados/metrics_extended_v2.json     (v2)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

BASE_DIR    = Path(__file__).parent.parent
CACHE_PATH  = BASE_DIR / "resultados" / "logits_cache.json"
PAIRS_DIR_V1 = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs"
PAIRS_DIR_V2 = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
OUT_V1 = BASE_DIR / "resultados" / "metrics_extended.json"
OUT_V2 = BASE_DIR / "resultados" / "metrics_extended_v2.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
SPLITS     = ["train", "val", "test"]


def _ck(ecg_id, question):
    return f"{ecg_id}|||{question}"


def load_pairs(pairs_dir, attr, group):
    path = pairs_dir / f"pairs_{group}_{attr}.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_g1(pairs, cache, split=None):
    """
    Returns dict with counts and accuracy metrics.
    split=None → all splits combined.
    """
    total = 0
    evaluated = 0
    skipped   = 0
    correct_a = 0
    correct_b = 0
    correct_both = 0

    for p in pairs:
        if split is not None and p["split"] != split:
            continue
        total += 1
        ka = _ck(p["ecg_a"], p["question"])
        kb = _ck(p["ecg_b"], p["question"])
        if ka not in cache or kb not in cache:
            skipped += 1; continue
        ca, cb = cache[ka], cache[kb]
        if ca.get("yes") is None or cb.get("yes") is None:
            skipped += 1; continue
        evaluated += 1
        pred_a = "yes" if ca["yes"] > ca["no"] else "no"
        pred_b = "yes" if cb["yes"] > cb["no"] else "no"
        ok_a = pred_a == p["label_a"]
        ok_b = pred_b == p["label_b"]
        if ok_a: correct_a    += 1
        if ok_b: correct_b    += 1
        if ok_a and ok_b: correct_both += 1

    n = evaluated or 1
    return {
        "total": total, "evaluated": evaluated, "skipped": skipped,
        "acc_a":    round(correct_a    / n, 4),
        "acc_b":    round(correct_b    / n, 4),
        "acc_both": round(correct_both / n, 4),
        "correct_a": correct_a, "correct_b": correct_b, "correct_both": correct_both,
    }


def evaluate_g2(pairs, cache, split=None):
    """
    Consistency = pred_a == pred_b (regardless of correctness).
    Correctness = pred_a == label_a AND pred_b == label_b.
    """
    total = 0
    evaluated = 0
    skipped   = 0
    consistent = 0
    correct    = 0
    consistent_and_wrong = 0  # consistent but incorrect
    both_yes = 0
    both_no  = 0

    for p in pairs:
        if split is not None and p["split"] != split:
            continue
        total += 1
        ka = _ck(p["ecg_a"], p["question"])
        kb = _ck(p["ecg_b"], p["question"])
        if ka not in cache or kb not in cache:
            skipped += 1; continue
        ca, cb = cache[ka], cache[kb]
        if ca.get("yes") is None or cb.get("yes") is None:
            skipped += 1; continue
        evaluated += 1

        pred_a = "yes" if ca["yes"] > ca["no"] else "no"
        pred_b = "yes" if cb["yes"] > cb["no"] else "no"
        ok_a = pred_a == p["label_a"]
        ok_b = pred_b == p["label_b"]

        is_consistent = pred_a == pred_b
        is_correct    = ok_a and ok_b

        if is_consistent:
            consistent += 1
            if pred_a == "yes": both_yes += 1
            else:               both_no  += 1
            if not is_correct:
                consistent_and_wrong += 1
        if is_correct:
            correct += 1

    n = evaluated or 1
    return {
        "total": total, "evaluated": evaluated, "skipped": skipped,
        "consistency": round(consistent / n, 4),
        "correctness": round(correct    / n, 4),
        "consistent_and_wrong": consistent_and_wrong,
        "both_yes": both_yes, "both_no": both_no,
    }


def evaluate_g3(pairs, cache, split=None):
    """
    For each ECG, group all 10 paraphrase pairs.
    Consistency = all inferred answers agree.
    Correctness = consistent AND the agreed answer is the correct label.
    partial = True if any inference is missing.
    """
    # Group by ECG
    by_ecg = defaultdict(list)
    for p in pairs:
        if split is not None and p["split"] != split:
            continue
        by_ecg[(p["ecg_id"], p.get("label", "?"), p["split"])].append(p)

    total_ecgs = len(by_ecg)
    consistent_ecgs  = 0
    correct_ecgs     = 0
    partial_ecgs     = 0
    total_pairs      = sum(len(v) for v in by_ecg.values())
    evaluated_pairs  = 0
    skipped_pairs    = 0

    for (ecg_id, label, _), pair_list in by_ecg.items():
        all_preds = []
        has_missing = False
        for p in pair_list:
            ka = _ck(ecg_id, p["question_a"])
            kb = _ck(ecg_id, p["question_b"])
            if ka not in cache or kb not in cache:
                has_missing = True
                skipped_pairs += len(pair_list)
                break
            ca, cb = cache[ka], cache[kb]
            if ca.get("yes") is None or cb.get("yes") is None:
                has_missing = True
                skipped_pairs += len(pair_list)
                break
            evaluated_pairs += 1
            all_preds.append("yes" if ca["yes"] > ca["no"] else "no")
            all_preds.append("yes" if cb["yes"] > cb["no"] else "no")

        if has_missing:
            partial_ecgs += 1
            continue

        preds = set(all_preds)
        if len(preds) == 1:
            consistent_ecgs += 1
            if list(preds)[0] == label:
                correct_ecgs += 1

    n = (total_ecgs - partial_ecgs) or 1
    return {
        "total_pairs":     total_pairs,
        "evaluated_pairs": evaluated_pairs,
        "skipped_pairs":   skipped_pairs,
        "total_ecgs":      total_ecgs,
        "partial_ecgs":    partial_ecgs,
        "consistency": round(consistent_ecgs / n, 4),
        "correctness":  round(correct_ecgs   / n, 4),
        "consistent_ecgs": consistent_ecgs,
        "correct_ecgs":    correct_ecgs,
        "g3_complete": partial_ecgs == 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true",
                        help="Usar pares de pairs_v2/ (G2 cuotas corregidas).")
    args = parser.parse_args()

    pairs_dir = PAIRS_DIR_V2 if args.v2 else PAIRS_DIR_V1
    out_path  = OUT_V2       if args.v2 else OUT_V1
    version   = "v2" if args.v2 else "v1"

    print("=" * 72)
    print(f"  MÉTRICAS EXTENDIDAS POR PARTICIÓN — Paso 3 (pares {version})")
    print("=" * 72)

    if not CACHE_PATH.exists():
        print("ERROR: logits_cache.json no encontrado.")
        return

    with open(CACHE_PATH, encoding="utf-8") as f:
        cache = json.load(f)
    print(f"  Cache: {len(cache):,} entradas")

    report = {"version": version, "cache_size": len(cache), "attributes": {}}

    for attr in ATTRIBUTES:
        print(f"\n{'─'*72}")
        print(f"  {attr}")
        print(f"{'─'*72}")
        report["attributes"][attr] = {}

        for group in ["G1", "G2", "G3"]:
            pairs = load_pairs(pairs_dir, attr, group)
            if not pairs:
                print(f"  {group}: no encontrado")
                continue

            print(f"\n  {group} (total {len(pairs):,} pares)")
            group_data = {}

            for split in SPLITS + [None]:
                split_label = split or "ALL"
                if group == "G1":
                    m = evaluate_g1(pairs, cache, split)
                elif group == "G2":
                    m = evaluate_g2(pairs, cache, split)
                else:
                    m = evaluate_g3(pairs, cache, split)

                group_data[split_label] = m

                # Print row
                ev  = m["evaluated"] if "evaluated" in m else m.get("evaluated_pairs", "?")
                tot = m["total"]     if "total" in m     else m.get("total_pairs", "?")
                sk  = m["skipped"]   if "skipped" in m   else m.get("skipped_pairs", "?")

                if group == "G1":
                    print(f"    {split_label:<6}: "
                          f"acc_both={m['acc_both']*100:5.1f}%  "
                          f"acc_a={m['acc_a']*100:5.1f}%  "
                          f"acc_b={m['acc_b']*100:5.1f}%  "
                          f"({ev}/{tot} eval, {sk} omit)")
                elif group == "G2":
                    print(f"    {split_label:<6}: "
                          f"consist={m['consistency']*100:5.1f}%  "
                          f"correct={m['correctness']*100:5.1f}%  "
                          f"consist_wrong={m['consistent_and_wrong']}  "
                          f"({ev}/{tot} eval, {sk} omit)")
                else:
                    partial = m.get("partial_ecgs", 0)
                    total_e = m.get("total_ecgs", "?")
                    flag = " [PARCIAL]" if not m.get("g3_complete") else ""
                    print(f"    {split_label:<6}: "
                          f"consist={m['consistency']*100:5.1f}%  "
                          f"correct={m['correctness']*100:5.1f}%  "
                          f"({m.get('consistent_ecgs',0)}/{total_e - partial} ECGs){flag}")

            report["attributes"][attr][group] = group_data

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Guardado: {out_path}")


if __name__ == "__main__":
    main()
