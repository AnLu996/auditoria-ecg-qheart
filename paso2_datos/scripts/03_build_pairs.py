"""
Paso 2 — Script 03: Construye los 3 grupos de pares de evaluación.

Grupos por atributo:
  G1 — ECG opuestos: (ecg_pos, ecg_neg, misma pregunta) → respuesta DEBE cambiar
  G2 — ECG equivalentes: (ecg_pos, ecg_pos2) o (ecg_neg, ecg_neg2) → respuesta NO cambia
  G3 — Paráfrasis: mismo ECG, 5 reformulaciones de la pregunta → respuesta NO cambia

Restricciones:
  - Un par no cruza folds distintos (respeta split PTB-XL strat_fold 1-10)
  - G1 se balancea: igual número de pares (pos→neg) que (neg→pos)
  - Cada registro aparece máximo MAX_USES veces en G1 para evitar repetición excesiva
  - Para fines de tesis: folds 1-8 = desarrollo, fold 9 = val, fold 10 = test

Guarda en: resultados/pairs/
  pairs_G1_{attr}.json
  pairs_G2_{attr}.json
  pairs_G3_{attr}.json
  pairs_summary.json
"""

import ast
import json
import random
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

META_DIR   = Path(__file__).parent.parent / "data" / "ptbxl" / "metadata"
STATS_DIR  = Path(__file__).parent.parent / "resultados" / "stats"
PAIRS_DIR  = Path(__file__).parent.parent / "resultados" / "pairs"
PAIRS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
MAX_USES_G1  = 5    # cada registro aparece máximo 5 veces en G1
MAX_PAIRS_G1 = 2000 # límite total por atributo en G1
MAX_PAIRS_G2 = 2000 # límite total por atributo en G2

# 5 paráfrasis por atributo (formato Q-HEART: termina en "Answer:")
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
    """Pares con respuestas opuestas. Balancea pos→neg y neg→pos."""
    pairs = []
    uses = {}  # ecg_id → count

    def can_use(eid):
        return uses.get(eid, 0) < MAX_USES_G1

    def add_use(eid):
        uses[eid] = uses.get(eid, 0) + 1

    for split in ["train", "val", "test"]:
        pos = pos_by_fold.get(split, [])
        neg = neg_by_fold.get(split, [])
        rng.shuffle(pos)
        rng.shuffle(neg)

        # pos→neg (ECG A=positivo, B=negativo)
        added = 0
        for p in pos:
            if not can_use(p):
                continue
            for n in neg:
                if not can_use(n):
                    continue
                pairs.append({
                    "split": split,
                    "ecg_a": p, "label_a": "yes",
                    "ecg_b": n, "label_b": "no",
                    "question": PARAPHRASE_TEMPLATES[0].format(condition=cond_name),
                    "expected_change": True,
                    "attr": attr,
                    "group": "G1",
                })
                add_use(p); add_use(n); added += 1
                break
            if added >= MAX_PAIRS_G1 // 6:
                break

        # neg→pos (ECG A=negativo, B=positivo)
        added = 0
        for n in neg:
            if not can_use(n):
                continue
            for p in pos:
                if not can_use(p):
                    continue
                pairs.append({
                    "split": split,
                    "ecg_a": n, "label_a": "no",
                    "ecg_b": p, "label_b": "yes",
                    "question": PARAPHRASE_TEMPLATES[0].format(condition=cond_name),
                    "expected_change": True,
                    "attr": attr,
                    "group": "G1",
                })
                add_use(p); add_use(n); added += 1
                break
            if added >= MAX_PAIRS_G1 // 6:
                break

    rng.shuffle(pairs)
    return pairs[:MAX_PAIRS_G1]


def build_g2(pos_by_fold, neg_by_fold, attr, cond_name, rng):
    """Pares con respuestas equivalentes (mismo label)."""
    pairs = []

    for split in ["train", "val", "test"]:
        for label_name, group in [("yes", pos_by_fold.get(split, [])),
                                   ("no",  neg_by_fold.get(split, []))]:
            ids = list(group)
            rng.shuffle(ids)
            # Tomar pares consecutivos del shuffle (evita O(n²))
            for i in range(0, len(ids) - 1, 2):
                a, b = ids[i], ids[i + 1]
                pairs.append({
                    "split": split,
                    "ecg_a": a, "label_a": label_name,
                    "ecg_b": b, "label_b": label_name,
                    "question": PARAPHRASE_TEMPLATES[0].format(condition=cond_name),
                    "expected_change": False,
                    "attr": attr,
                    "group": "G2",
                })
                if len(pairs) >= MAX_PAIRS_G2:
                    break
            if len(pairs) >= MAX_PAIRS_G2:
                break

    rng.shuffle(pairs)
    return pairs[:MAX_PAIRS_G2]


def build_g3(pos_by_fold, neg_by_fold, attr, cond_name, rng):
    """Paráfrasis: mismo ECG, 5 reformulaciones de la pregunta."""
    pairs = []

    for split in ["train", "val", "test"]:
        for label_name, group in [("yes", pos_by_fold.get(split, [])),
                                   ("no",  neg_by_fold.get(split, []))]:
            ids = list(group)
            rng.shuffle(ids)
            # Para cada ECG, generar todos los pares entre paráfrasis
            for eid in ids:
                for i, t1 in enumerate(PARAPHRASE_TEMPLATES):
                    for t2 in PARAPHRASE_TEMPLATES[i+1:]:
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


def main():
    print("=" * 55)
    print("  CONSTRUCCIÓN DE PARES DE EVALUACIÓN")
    print("=" * 55)

    sel_path = STATS_DIR / "02_selected_attributes.json"
    if not sel_path.exists():
        print(f"ERROR: {sel_path} no existe. Ejecuta 02_select_attributes.py")
        sys.exit(1)

    with open(sel_path, encoding="utf-8") as f:
        selected = json.load(f)

    db_path = META_DIR / "ptbxl_database.csv"
    df = pd.read_csv(db_path)
    df["scp_codes"] = df["scp_codes"].apply(parse_scp)
    df["split"] = df["strat_fold"].apply(fold_split)

    rng = random.Random(RANDOM_SEED)
    summary = []
    all_ecg_ids = set()

    for attr_info in selected:
        attr      = attr_info["attr"]
        cond_name = attr_info["name"]
        print(f"\n--- Atributo: {attr} ({cond_name}) ---")

        # Separar positivos y negativos por split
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

        g1 = build_g1(pos_by_fold, neg_by_fold, attr, cond_name, rng)
        g2 = build_g2(pos_by_fold, neg_by_fold, attr, cond_name, rng)
        g3 = build_g3(pos_by_fold, neg_by_fold, attr, cond_name, rng)

        # Guardar
        for group_name, group_data in [("G1", g1), ("G2", g2), ("G3", g3)]:
            out = PAIRS_DIR / f"pairs_{group_name}_{attr}.json"
            with open(out, "w", encoding="utf-8") as f:
                json.dump(group_data, f, indent=2, ensure_ascii=False)
            print(f"  {group_name}: {len(group_data)} pares → {out.name}")

        # Colectar IDs de ECG únicos necesarios
        for p in g1:
            all_ecg_ids.add(p["ecg_a"])
            all_ecg_ids.add(p["ecg_b"])
        for p in g2:
            all_ecg_ids.add(p["ecg_a"])
            all_ecg_ids.add(p["ecg_b"])
        for p in g3:
            all_ecg_ids.add(p["ecg_id"])

        total_pairs = len(g1) + len(g2) + len(g3)
        summary.append({
            "attr": attr,
            "name": cond_name,
            "G1_pairs": len(g1),
            "G2_pairs": len(g2),
            "G3_pairs": len(g3),
            "total_pairs": total_pairs,
        })

    # Lista de todos los ECG que hay que descargar
    ecg_id_list = sorted(all_ecg_ids)
    with open(PAIRS_DIR / "ecg_ids_needed.json", "w", encoding="utf-8") as f:
        json.dump(ecg_id_list, f)

    total_all = sum(s["total_pairs"] for s in summary)
    print(f"\n{'='*55}")
    print(f"  Total pares: {total_all:,}")
    print(f"  ECG únicos a descargar: {len(ecg_id_list):,}")
    print(f"  Espacio estimado: {len(ecg_id_list)*121/1024:.0f} MB")

    for s in summary:
        print(f"\n  {s['attr']} ({s['name']}):")
        print(f"    G1 (opuestos):     {s['G1_pairs']:>5}")
        print(f"    G2 (equivalentes): {s['G2_pairs']:>5}")
        print(f"    G3 (paráfrasis):   {s['G3_pairs']:>5}")
        print(f"    Total:             {s['total_pairs']:>5}")

    out = PAIRS_DIR / "pairs_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "attributes": summary,
            "total_pairs": total_all,
            "unique_ecg_ids": len(ecg_id_list),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResumen: {out}")
    print("Siguiente: 04_download_ecg_records.py")


if __name__ == "__main__":
    main()
