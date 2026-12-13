"""
Paso 2 — Script 03v2: Reconstruye pares con cuotas corregidas.

Cambios respecto a 03_build_pairs.py:
  - G2: cuotas por partición (train=1600, val=200, test=200) y por label (yes/no)
    para evitar que el límite global llene train y deje val/test con 1 par.
  - Registra conteo de pacientes únicos por partición y verifica que no se
    compartan entre train/val/test (PTB-XL strat_fold ya lo garantiza).
  - Escribe a resultados/pairs_v2/ para poder comparar con la versión anterior.
  - No modifica resultados/pairs/ (versión original intacta).

LIMITACIONES DOCUMENTADAS:
  - No usa ECG-QA oficial (archivos no disponibles en el proyecto).
    El dataset oficial requiere descargar de https://github.com/Jwoo5/ecg-qa.
    Este piloto es DERIVADO DE PTB-XL y usa etiquetas SCP propias.
  - Los negativos son ECGs con NORM=100% y atributo=0. Esto puede facilitar
    la detección de CUALQUIER anormalidad (no solo el atributo específico).
    Riesgo: métricas infladas por separabilidad general normal vs. anormal.
  - Las preguntas son plantillas propias, no las del ECG-QA oficial.

Semilla: 42 (igual que v1 para comparabilidad).
"""

import ast
import json
import random
from pathlib import Path

import pandas as pd

META_DIR   = Path(__file__).parent.parent / "data" / "ptbxl" / "metadata"
STATS_DIR  = Path(__file__).parent.parent / "resultados" / "stats"
PAIRS_DIR  = Path(__file__).parent.parent / "resultados" / "pairs_v2"
PAIRS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# G1: mismos límites que v1
MAX_USES_G1  = 5
MAX_PAIRS_G1 = 2000

# G2: cuotas POR PARTICIÓN (suman 2000)
G2_QUOTA = {"train": 1600, "val": 200, "test": 200}

PARAPHRASE_TEMPLATES = [
    "Does this ECG show {condition}? Answer:",
    "Is {condition} present in this ECG? Answer:",
    "Can you detect {condition} in this ECG? Answer:",
    "Is there evidence of {condition} in this ECG? Answer:",
    "Does the ECG indicate {condition}? Answer:",
]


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


def build_g1(pos_by_fold, neg_by_fold, attr, cond_name, rng):
    """Igual que v1: pares opuestos, balanceados, MAX_USES_G1."""
    pairs = []
    uses = {}

    def can_use(eid):
        return uses.get(eid, 0) < MAX_USES_G1

    def add_use(eid):
        uses[eid] = uses.get(eid, 0) + 1

    for split in ["train", "val", "test"]:
        pos = pos_by_fold.get(split, [])
        neg = neg_by_fold.get(split, [])
        rng.shuffle(pos); rng.shuffle(neg)

        for direction, (pool_a, lbl_a), (pool_b, lbl_b) in [
            ("pos->neg", (pos, "yes"), (neg, "no")),
            ("neg->pos", (neg, "no"),  (pos, "yes")),
        ]:
            added = 0
            for a in pool_a:
                if not can_use(a):
                    continue
                for b in pool_b:
                    if not can_use(b):
                        continue
                    pairs.append({
                        "split": split,
                        "ecg_a": a, "label_a": lbl_a,
                        "ecg_b": b, "label_b": lbl_b,
                        "question": PARAPHRASE_TEMPLATES[0].format(condition=cond_name),
                        "expected_change": True,
                        "attr": attr,
                        "group": "G1",
                    })
                    add_use(a); add_use(b); added += 1
                    break
                if added >= MAX_PAIRS_G1 // 6:
                    break

    rng.shuffle(pairs)
    return pairs[:MAX_PAIRS_G1]


def build_g2(pos_by_fold, neg_by_fold, attr, cond_name, rng):
    """
    Pares equivalentes con cuotas por partición y label.

    Fix sobre v1: v1 tenía break que solo salía del bucle de labels, no del de
    split, llenando train con ~1998 pares y dejando val/test con 1 par cada uno.
    Ahora se aplica G2_QUOTA[split] independientemente para cada split.
    """
    all_pairs = []

    for split in ["train", "val", "test"]:
        quota = G2_QUOTA[split]
        per_label = quota // 2       # balance yes/no dentro de la partición
        split_pairs = []

        for label_name, group in [("yes", pos_by_fold.get(split, [])),
                                   ("no",  neg_by_fold.get(split, []))]:
            ids = list(group)
            rng.shuffle(ids)
            added = 0
            for i in range(0, len(ids) - 1, 2):
                if added >= per_label:
                    break
                a, b = ids[i], ids[i + 1]
                split_pairs.append({
                    "split": split,
                    "ecg_a": a, "label_a": label_name,
                    "ecg_b": b, "label_b": label_name,
                    "question": PARAPHRASE_TEMPLATES[0].format(condition=cond_name),
                    "expected_change": False,
                    "attr": attr,
                    "group": "G2",
                })
                added += 1

        rng.shuffle(split_pairs)
        all_pairs.extend(split_pairs)

    rng.shuffle(all_pairs)
    return all_pairs


def build_g3(pos_by_fold, neg_by_fold, attr, cond_name, rng):
    """Igual que v1: paráfrasis, sin límite."""
    pairs = []
    for split in ["train", "val", "test"]:
        for label_name, group in [("yes", pos_by_fold.get(split, [])),
                                   ("no",  neg_by_fold.get(split, []))]:
            ids = list(group)
            rng.shuffle(ids)
            for eid in ids:
                for i, t1 in enumerate(PARAPHRASE_TEMPLATES):
                    for t2 in PARAPHRASE_TEMPLATES[i + 1:]:
                        pairs.append({
                            "split": split,
                            "ecg_id": eid,
                            "label": label_name,
                            "question_a": t1.format(condition=cond_name),
                            "question_b": t2.format(condition=cond_name),
                            "expected_change": False,
                            "attr": attr,
                            "group": "G3",
                        })
    rng.shuffle(pairs)
    return pairs


def patient_overlap_check(df, pos_by_fold, neg_by_fold):
    """Verifica que pacientes no crucen particiones (esperado: 0 en PTB-XL)."""
    pid_col = df.set_index("ecg_id")["patient_id"].to_dict()
    overlap = {}
    all_splits = {
        "train": set(pos_by_fold["train"] + neg_by_fold["train"]),
        "val":   set(pos_by_fold["val"]   + neg_by_fold["val"]),
        "test":  set(pos_by_fold["test"]  + neg_by_fold["test"]),
    }
    patients = {sp: {pid_col.get(e) for e in ids} - {None}
                for sp, ids in all_splits.items()}
    tv = patients["train"] & patients["val"]
    tt = patients["train"] & patients["test"]
    vt = patients["val"]   & patients["test"]
    return {
        "train_val_overlap": len(tv),
        "train_test_overlap": len(tt),
        "val_test_overlap": len(vt),
        "patients_train": len(patients["train"]),
        "patients_val":   len(patients["val"]),
        "patients_test":  len(patients["test"]),
    }


def main():
    print("=" * 60)
    print("  CONSTRUCCIÓN DE PARES v2 (G2 con cuotas corregidas)")
    print("=" * 60)
    print("\n  NOTA: piloto derivado de PTB-XL (no ECG-QA oficial).")
    print("  Negativos = ECGs con NORM=100%. Riesgo de sesgo de anormalidad.")

    sel_path = STATS_DIR / "02_selected_attributes.json"
    with open(sel_path, encoding="utf-8") as f:
        selected = json.load(f)

    df = pd.read_csv(META_DIR / "ptbxl_database.csv")
    df["scp_codes"] = df["scp_codes"].apply(parse_scp)
    df["split"] = df["strat_fold"].apply(fold_split)

    rng = random.Random(RANDOM_SEED)
    summary = []
    all_ecg_ids = set()

    for attr_info in selected:
        attr      = attr_info["attr"]
        cond_name = attr_info["name"]
        print(f"\n--- {attr} ({cond_name}) ---")

        pos_mask = df["scp_codes"].apply(lambda d: d.get(attr, 0) == 100)
        neg_mask = df["scp_codes"].apply(
            lambda d: d.get("NORM", 0) == 100 and d.get(attr, 0) == 0
        )

        pos_by_fold = {}
        neg_by_fold = {}
        for split in ["train", "val", "test"]:
            pos_by_fold[split] = df.loc[pos_mask & (df["split"] == split), "ecg_id"].tolist()
            neg_by_fold[split] = df.loc[neg_mask & (df["split"] == split), "ecg_id"].tolist()
            print(f"  {split}: pos={len(pos_by_fold[split])}  neg={len(neg_by_fold[split])}")

        # Patient overlap check
        overlap = patient_overlap_check(df, pos_by_fold, neg_by_fold)
        print(f"  Pacientes train/val/test: {overlap['patients_train']}/{overlap['patients_val']}/{overlap['patients_test']}")
        print(f"  Cruce entre particiones: tv={overlap['train_val_overlap']} tt={overlap['train_test_overlap']} vt={overlap['val_test_overlap']}")

        g1 = build_g1(pos_by_fold, neg_by_fold, attr, cond_name, rng)
        g2 = build_g2(pos_by_fold, neg_by_fold, attr, cond_name, rng)
        g3 = build_g3(pos_by_fold, neg_by_fold, attr, cond_name, rng)

        # Verificar distribución G2
        from collections import Counter
        g2_splits = Counter(p["split"] for p in g2)
        g2_labels = {sp: Counter(p["label_a"] for p in g2 if p["split"] == sp)
                     for sp in ["train", "val", "test"]}
        print(f"  G2 distribución: train={g2_splits['train']} val={g2_splits['val']} test={g2_splits['test']}")
        for sp in ["train", "val", "test"]:
            print(f"    {sp}: yes={g2_labels[sp]['yes']} no={g2_labels[sp]['no']}")

        for group_name, group_data in [("G1", g1), ("G2", g2), ("G3", g3)]:
            out = PAIRS_DIR / f"pairs_{group_name}_{attr}.json"
            with open(out, "w", encoding="utf-8") as f:
                json.dump(group_data, f, indent=2, ensure_ascii=False)
            print(f"  {group_name}: {len(group_data)} pares → {out.name}")

        for p in g1:
            all_ecg_ids.add(p["ecg_a"]); all_ecg_ids.add(p["ecg_b"])
        for p in g2:
            all_ecg_ids.add(p["ecg_a"]); all_ecg_ids.add(p["ecg_b"])
        for p in g3:
            all_ecg_ids.add(p["ecg_id"])

        summary.append({
            "attr": attr,
            "name": cond_name,
            "G1_pairs": len(g1),
            "G2_pairs": len(g2),
            "G3_pairs": len(g3),
            "total_pairs": len(g1) + len(g2) + len(g3),
            "G2_by_split": dict(g2_splits),
            "patient_overlap": overlap,
        })

    ecg_id_list = sorted(all_ecg_ids)
    with open(PAIRS_DIR / "ecg_ids_needed.json", "w", encoding="utf-8") as f:
        json.dump(ecg_id_list, f)

    total_all = sum(s["total_pairs"] for s in summary)
    print(f"\n{'=' * 60}")
    print(f"  Total pares: {total_all:,}")
    print(f"  ECG únicos: {len(ecg_id_list):,}")
    print(f"  Semilla: {RANDOM_SEED}")
    print(f"  Guardado en: {PAIRS_DIR}")

    out = PAIRS_DIR / "pairs_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "version": "v2",
            "seed": RANDOM_SEED,
            "attributes": summary,
            "total_pairs": total_all,
            "unique_ecg_ids": len(ecg_id_list),
            "protocol": "PTB-XL-derived pilot (no ECG-QA oficial)",
            "negatives_definition": "NORM=100% and attr=0",
            "bias_risk": "negatives are strictly normal ECGs; may detect any abnormality",
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Resumen: {out}")


if __name__ == "__main__":
    main()
