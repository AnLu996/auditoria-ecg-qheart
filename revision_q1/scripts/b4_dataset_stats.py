"""
B4 — Estadísticas del conjunto de evaluación (Cuadro 5.3).

Cuenta ECGs únicos, pares y pacientes únicos por split/atributo/grupo (G1/G2/G3).
Llena la columna de conteos que faltaba en la tabla del PDF.

Output: revision_q1/resultados/b4_dataset_stats.json
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

BASE_DIR  = Path(__file__).parent.parent.parent
PAIRS_DIR = BASE_DIR / "paso2_datos" / "resultados" / "pairs_v2"
META_CSV  = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_PATH  = Path(__file__).parent.parent / "resultados" / "b4_dataset_stats.json"

ATTRS  = ["NDT", "LAFB", "ASMI"]
GROUPS = ["G1", "G2", "G3"]


def load_patient_map(meta_csv):
    df = pd.read_csv(meta_csv)
    return dict(zip(df["ecg_id"].astype(int), df["patient_id"].astype(int)))


def stats_g1(pairs, patient_map):
    by_split = defaultdict(lambda: {"ecgs": set(), "pairs": 0, "patients": set()})
    for p in pairs:
        s = p.get("split", "?")
        by_split[s]["pairs"] += 1
        for field in ["ecg_a", "ecg_b"]:
            eid = p.get(field)
            if eid is not None:
                by_split[s]["ecgs"].add(int(eid))
                pid = patient_map.get(int(eid), int(eid))
                by_split[s]["patients"].add(pid)
    return {s: {"n_pairs": v["pairs"], "n_ecgs": len(v["ecgs"]), "n_patients": len(v["patients"])}
            for s, v in by_split.items()}


def stats_g2(pairs, patient_map):
    return stats_g1(pairs, patient_map)


def stats_g3(pairs, patient_map):
    by_split = defaultdict(lambda: {"ecgs": set(), "pairs": 0, "patients": set()})
    for p in pairs:
        s = p.get("split", "?")
        by_split[s]["pairs"] += 1
        eid = p.get("ecg_id")
        if eid is not None:
            by_split[s]["ecgs"].add(int(eid))
            pid = patient_map.get(int(eid), int(eid))
            by_split[s]["patients"].add(pid)
    return {s: {"n_pairs": v["pairs"], "n_ecgs": len(v["ecgs"]), "n_patients": len(v["patients"])}
            for s, v in by_split.items()}


def main():
    patient_map = load_patient_map(META_CSV)
    print(f"Patient map: {len(patient_map)} entries")

    all_stats = {}
    for attr in ATTRS:
        all_stats[attr] = {}
        for group in GROUPS:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            if not path.exists():
                print(f"  {group}_{attr}: NOT FOUND")
                continue
            with open(path, encoding="utf-8") as f:
                pairs = json.load(f)
            print(f"  {group}_{attr}: {len(pairs)} pairs total")
            if group == "G3":
                s = stats_g3(pairs, patient_map)
            else:
                s = stats_g1(pairs, patient_map)
            all_stats[attr][group] = s

            for split in ["train", "val", "test", "ALL"]:
                if split in s:
                    d = s[split]
                    print(f"    {split}: {d['n_pairs']} pairs, {d['n_ecgs']} ECGs, {d['n_patients']} patients")

    # Overall unique ECGs across all attributes + splits
    all_ecg_ids = set()
    for attr in ATTRS:
        for group in GROUPS:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                pairs = json.load(f)
            for p in pairs:
                for field in ["ecg_a", "ecg_b", "ecg_id"]:
                    eid = p.get(field)
                    if eid is not None:
                        all_ecg_ids.add(int(eid))

    print(f"\nTotal unique ECG IDs across all pairs: {len(all_ecg_ids)}")

    out = {
        "total_unique_ecg_ids": len(all_ecg_ids),
        "stats_by_attr_group": all_stats,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
