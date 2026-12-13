"""
Paso 2 — Script 05: Valida los pares construidos.

Verifica:
  (a) Separación de pacientes: un paciente no aparece en splits distintos
  (b) Los archivos ECG existen en disco
  (c) Distribución de splits en cada grupo
  (d) Conteo final por atributo y grupo

Guarda: resultados/stats/05_validation_report.json
"""

import ast
import json
import sys
from pathlib import Path

import pandas as pd

META_DIR    = Path(__file__).parent.parent / "data" / "ptbxl" / "metadata"
PAIRS_DIR   = Path(__file__).parent.parent / "resultados" / "pairs"
RECORDS_DIR = Path(__file__).parent.parent / "data" / "ptbxl" / "records500"
STATS_DIR   = Path(__file__).parent.parent / "resultados" / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)


def folder_for(ecg_id: int) -> str:
    return str((ecg_id // 1000) * 1000).zfill(5)


def parse_scp(raw):
    if isinstance(raw, dict):
        return raw
    try:
        return ast.literal_eval(str(raw))
    except Exception:
        return {}


def fold_split(fold):
    if fold <= 8:
        return "train"
    return "val" if fold == 9 else "test"


def main():
    print("=" * 55)
    print("  VALIDACIÓN DE PARES")
    print("=" * 55)

    # Cargar metadata
    df = pd.read_csv(META_DIR / "ptbxl_database.csv")
    df["scp_codes"] = df["scp_codes"].apply(parse_scp)
    df["split"] = df["strat_fold"].apply(fold_split)
    ecg_to_patient = dict(zip(df["ecg_id"], df["patient_id"]))
    ecg_to_split   = dict(zip(df["ecg_id"], df["split"]))

    summary_path = PAIRS_DIR / "pairs_summary.json"
    if not summary_path.exists():
        print("ERROR: pairs_summary.json no encontrado. Ejecuta 03_build_pairs.py")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    report = {"attributes": []}
    total_issues = 0

    for attr_info in summary["attributes"]:
        attr = attr_info["attr"]
        attr_report = {"attr": attr, "groups": {}}
        print(f"\n--- {attr} ---")

        for group in ["G1", "G2", "G3"]:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            if not path.exists():
                print(f"  {group}: archivo no encontrado")
                continue

            with open(path) as f:
                pairs = json.load(f)

            issues = []
            split_counts = {"train": 0, "val": 0, "test": 0}
            files_missing = 0

            for p in pairs:
                # Colectar todos los IDs del par
                if group in ("G1", "G2"):
                    ids = [p["ecg_a"], p["ecg_b"]]
                else:  # G3
                    ids = [p["ecg_id"]]

                # Verificar archivos en disco
                for eid in ids:
                    folder = folder_for(eid)
                    dat = RECORDS_DIR / folder / f"{eid:05d}_hr.dat"
                    if not dat.exists():
                        files_missing += 1

                # Verificar separación de pacientes (G1 y G2 tienen ecg_a y ecg_b)
                if group in ("G1", "G2"):
                    split = p.get("split", ecg_to_split.get(p["ecg_a"], "?"))
                    split_counts[split] = split_counts.get(split, 0) + 1
                    # Verificar que ambos están en el mismo split
                    split_a = ecg_to_split.get(p["ecg_a"])
                    split_b = ecg_to_split.get(p["ecg_b"])
                    if split_a != split_b:
                        issues.append(f"cross-split: {p['ecg_a']}({split_a}) + {p['ecg_b']}({split_b})")
                    # Verificar separación de pacientes
                    pat_a = ecg_to_patient.get(p["ecg_a"])
                    pat_b = ecg_to_patient.get(p["ecg_b"])
                    if pat_a and pat_b and pat_a == pat_b:
                        issues.append(f"mismo paciente {pat_a}: {p['ecg_a']} + {p['ecg_b']}")
                else:
                    split = ecg_to_split.get(p["ecg_id"], "?")
                    split_counts[split] = split_counts.get(split, 0) + 1

            total_issues += len(issues)
            files_ok = sum(1 for p in pairs
                          for eid in ([p.get("ecg_a"), p.get("ecg_b")] if group != "G3"
                                      else [p.get("ecg_id")])
                          if eid and (RECORDS_DIR / folder_for(eid) / f"{eid:05d}_hr.dat").exists())

            status = "OK" if not issues and files_missing == 0 else "ISSUES"
            print(f"  {group}: {len(pairs):>5} pares  |  "
                  f"train={split_counts.get('train',0)}  val={split_counts.get('val',0)}  "
                  f"test={split_counts.get('test',0)}  |  "
                  f"archivos_faltantes={files_missing}  {status}")

            if issues[:3]:
                for iss in issues[:3]:
                    print(f"    ISSUE: {iss}")
                if len(issues) > 3:
                    print(f"    ... y {len(issues)-3} más")

            attr_report["groups"][group] = {
                "n_pairs": len(pairs),
                "split_counts": split_counts,
                "files_missing": files_missing,
                "patient_issues": len([i for i in issues if "paciente" in i]),
                "cross_split_issues": len([i for i in issues if "cross" in i]),
            }

        report["attributes"].append(attr_report)

    report["total_issues"] = total_issues

    out = STATS_DIR / "05_validation_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*55}")
    print(f"  Issues totales: {total_issues}")
    print(f"  Reporte: {out}")

    if total_issues == 0:
        print("\n  PASO 2 COMPLETO — datos listos para Paso 3.")
    else:
        print(f"\n  ADVERTENCIA: {total_issues} issues encontrados. Revisa el reporte.")


if __name__ == "__main__":
    main()
