"""
B1 — Verificación de separación de pacientes (CM4).

Comprueba que strat_fold=10 (test) no comparte patient_id con folds 1-8 (train).
También reporta cuántos ECGs únicos hay por fold y por split.

Nota: El dataset ECG-QA oficial no está disponible localmente (ver 03_build_pairs_v2.py).
      Este script verifica la separación a nivel PTB-XL, que es la garantía de partición
      que tenemos. No puede verificar si Q-HEART fue entrenado en estos ECGs.

Output: revision_q1/resultados/b1_overlap_check.json
"""

import ast
import json
from pathlib import Path
from collections import defaultdict

import pandas as pd

BASE_DIR  = Path(__file__).parent.parent.parent
META_CSV  = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
PAIRS_DIR = BASE_DIR / "paso2_datos" / "resultados" / "pairs_v2"
OUT_PATH  = Path(__file__).parent.parent / "resultados" / "b1_overlap_check.json"

ATTRS = ["NDT", "LAFB", "ASMI"]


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
    if fold == 9:
        return "val"
    return "test"


def main():
    print("Loading PTB-XL metadata...")
    df = pd.read_csv(META_CSV)
    df["split"] = df["strat_fold"].apply(fold_split)
    df["patient_id"] = df["patient_id"].astype(int)

    # ── 1. Patient-level separation across splits ────────────────────────────
    patients_by_split = {
        "train": set(df[df["split"] == "train"]["patient_id"]),
        "val":   set(df[df["split"] == "val"]["patient_id"]),
        "test":  set(df[df["split"] == "test"]["patient_id"]),
    }

    overlap_train_test = patients_by_split["train"].intersection(patients_by_split["test"])
    overlap_val_test   = patients_by_split["val"].intersection(patients_by_split["test"])
    overlap_train_val  = patients_by_split["train"].intersection(patients_by_split["val"])

    print(f"PTB-XL patient counts:")
    for s, pset in patients_by_split.items():
        print(f"  {s}: {len(pset)} unique patients")
    print(f"  train+test overlap: {len(overlap_train_test)} (expected 0)")
    print(f"  val+test overlap:   {len(overlap_val_test)}   (expected 0)")
    print(f"  train+val overlap:  {len(overlap_train_val)}  (expected 0)")

    # ── 2. ECG counts per split in PTB-XL ──────────────────────────────────
    ecg_by_split = df.groupby("split")["ecg_id"].count().to_dict()

    # ── 3. Per-attribute overlap check using pairs_v2 ──────────────────────
    attr_stats = {}
    for attr in ATTRS:
        for group in ["G1", "G2", "G3"]:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                pairs = json.load(f)

            ecgs_by_split = defaultdict(set)
            for p in pairs:
                split = p.get("split", "?")
                ecg_a = p.get("ecg_a") or p.get("ecg_id")
                ecg_b = p.get("ecg_b")
                if ecg_a is not None:
                    ecgs_by_split[split].add(int(ecg_a))
                if ecg_b is not None:
                    ecgs_by_split[split].add(int(ecg_b))

            # Check patient overlap
            patients_in_split = {}
            for s, ecg_ids in ecgs_by_split.items():
                patient_ids = set(
                    df[df["ecg_id"].isin(ecg_ids)]["patient_id"].tolist()
                )
                patients_in_split[s] = patient_ids

            train_test_p = patients_in_split.get("train", set()).intersection(patients_in_split.get("test", set()))
            val_test_p   = patients_in_split.get("val",   set()).intersection(patients_in_split.get("test", set()))

            key = f"{group}_{attr}"
            attr_stats[key] = {
                "ecg_counts":    {s: len(ids) for s, ids in ecgs_by_split.items()},
                "patient_counts": {s: len(ps)  for s, ps  in patients_in_split.items()},
                "patient_overlap_train_test": len(train_test_p),
                "patient_overlap_val_test":   len(val_test_p),
            }
            print(f"  {key}: train+test patients overlap = {len(train_test_p)}, "
                  f"val+test = {len(val_test_p)}")

    # ── 4. Summary ─────────────────────────────────────────────────────────
    result = {
        "ptbxl_patient_counts": {s: len(ps) for s, ps in patients_by_split.items()},
        "ptbxl_ecg_counts": ecg_by_split,
        "ptbxl_patient_overlaps": {
            "train_test": len(overlap_train_test),
            "val_test":   len(overlap_val_test),
            "train_val":  len(overlap_train_val),
        },
        "pairs_v2_stats": attr_stats,
        "note": (
            "Separación garantizada por strat_fold (PTB-XL). "
            "No es posible verificar si Q-HEART fue preentrenado en estos ECGs "
            "sin acceso al listado de entrenamiento de ECG-QA oficial."
        ),
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    any_overlap = any(
        v["patient_overlap_train_test"] > 0
        for v in attr_stats.values()
    )
    print(f"\n{'ALERTA: hay solapamiento de pacientes!' if any_overlap else 'OK: sin solapamiento de pacientes entre train y test.'}")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
