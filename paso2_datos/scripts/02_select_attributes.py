"""
Paso 2 — Script 02: Analiza PTB-XL y selecciona atributos para los pares.

Criterios de selección:
  - Positivos limpios: scp_codes[attr] == 100 (confianza plena)
  - Negativos limpios: NORM == 100 y el atributo no aparece en scp_codes
  - Mínimo 400 positivos Y 400 negativos limpios
  - Excluye: NORM como atributo (es la clase de referencia negativa)

Guarda: resultados/stats/02_attribute_report.json
         resultados/stats/02_selected_attributes.json
"""

import ast
import json
import sys
from pathlib import Path

import pandas as pd

META_DIR  = Path(__file__).parent.parent / "data" / "ptbxl" / "metadata"
STATS_DIR = Path(__file__).parent.parent / "resultados" / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)

MIN_POSITIVES = 400
MIN_NEGATIVES = 400
MAX_ATTRIBUTES = 3  # seleccionar los N mejores

# Mapeo SCP → nombre legible para las preguntas
SCP_NAMES = {
    # Ritmo
    "AFIB":  "atrial fibrillation",
    "AFLT":  "atrial flutter",
    "PACE":  "pacemaker rhythm",
    "STACH": "sinus tachycardia",
    "SBRAD": "sinus bradycardia",
    "SARRH": "sinus arrhythmia",
    "SVTAC": "supraventricular tachycardia",
    "SVARR": "supraventricular arrhythmia",
    "BIGU":  "bigeminy",
    "TRIGU": "trigeminy",
    "PAC":   "premature atrial complex",
    "PVC":   "premature ventricular complex",
    "PSVT":  "paroxysmal supraventricular tachycardia",
    "WPW":   "Wolff-Parkinson-White syndrome",
    # Conducción
    "1AVB":  "first degree atrioventricular block",
    "2AVB":  "second degree atrioventricular block",
    "3AVB":  "third degree atrioventricular block",
    "CLBBB": "complete left bundle branch block",
    "CRBBB": "complete right bundle branch block",
    "IRBBB": "incomplete right bundle branch block",
    "ILBBB": "incomplete left bundle branch block",
    "LAFB":  "left anterior fascicular block",
    "LPFB":  "left posterior fascicular block",
    "IVCD":  "intraventricular conduction delay",
    # Hipertrofia / eje
    "LVH":   "left ventricular hypertrophy",
    "RVH":   "right ventricular hypertrophy",
    "LAO/LAE": "left atrial overload",
    "RAO/RAE": "right atrial overload",
    "VCLVH": "voltage criteria for left ventricular hypertrophy",
    "HVOLT": "high QRS voltage",
    "LVOLT": "low QRS voltage",
    # Isquemia / infarto
    "NDT":   "non-diagnostic T-wave changes",
    "NST_":  "non-specific ST changes",
    "ISC_":  "non-specific ischemic changes",
    "ISCAL": "ischemia in anterolateral leads",
    "ISCIN": "ischemia in inferior leads",
    "ISCIL": "ischemia in inferolateral leads",
    "ISCAS": "ischemia in anteroseptal leads",
    "ISCLA": "ischemia in lateral leads",
    "ISCAN": "ischemia in anterior leads",
    "STD_":  "ST depression",
    "STE_":  "ST elevation",
    "ASMI":  "anteroseptal myocardial infarction",
    "AMI":   "anterior myocardial infarction",
    "IMI":   "inferior myocardial infarction",
    "ALMI":  "anterolateral myocardial infarction",
    "ILMI":  "inferolateral myocardial infarction",
    "IPMI":  "inferoposterior myocardial infarction",
    "IPLMI": "inferoposterolateral myocardial infarction",
    "LMI":   "lateral myocardial infarction",
    "PMI":   "posterior myocardial infarction",
    "INJAS": "acute injury in anteroseptal leads",
    "INJAL": "acute injury in anterolateral leads",
    "INJIN": "acute injury in inferior leads",
    "INJIL": "acute injury in inferolateral leads",
    "INJLA": "acute injury in lateral leads",
    # Otros
    "LNGQT": "long QT interval",
    "ANEUR": "ST-T changes suggesting ventricular aneurysm",
    "DIG":   "digitalis effect",
    "SEHYP": "septal hypertrophy",
    "EL":    "electrolyte disturbance",
    "NT_":   "T-wave inversion",
    "INVT":  "T-wave inversion",
    "LOWT":  "low T-wave amplitude",
    "QWAVE": "pathologic Q waves",
    "ABQRS": "abnormal QRS complex",
    "TAB_":  "T-wave abnormality",
    "PRC(S)":"ventricular pre-excitation",
    "LPR":   "long PR interval",
    "SR":    "sinus rhythm",
}


def parse_scp(raw):
    if isinstance(raw, dict):
        return raw
    try:
        return ast.literal_eval(str(raw))
    except Exception:
        return {}


def main():
    print("=" * 55)
    print("  ANÁLISIS DE ATRIBUTOS PTB-XL")
    print("=" * 55)

    db_path = META_DIR / "ptbxl_database.csv"
    if not db_path.exists():
        print(f"ERROR: {db_path} no existe. Ejecuta 01_download_ptbxl_meta.py")
        sys.exit(1)

    df = pd.read_csv(db_path)
    df["scp_codes"] = df["scp_codes"].apply(parse_scp)
    total = len(df)
    print(f"  Registros totales: {total}")

    # Registros NORM puro (negativos de referencia)
    norm_mask = df["scp_codes"].apply(
        lambda d: d.get("NORM", 0) == 100
    )
    norm_ids = set(df.loc[norm_mask, "ecg_id"].tolist())
    print(f"  Registros NORM=100 (negativos limpios base): {len(norm_ids)}")

    # Contar positivos y negativos limpios por atributo
    results = []
    all_attrs = set()
    for d in df["scp_codes"]:
        all_attrs.update(d.keys())
    all_attrs -= {"NORM"}

    for attr in sorted(all_attrs):
        # Positivos: attr == 100 en ese registro
        pos_mask = df["scp_codes"].apply(lambda d: d.get(attr, 0) == 100)
        pos_ids  = set(df.loc[pos_mask, "ecg_id"].tolist())

        # Negativos limpios: NORM==100 Y attr no presente
        neg_mask = df["scp_codes"].apply(
            lambda d: d.get("NORM", 0) == 100 and d.get(attr, 0) == 0
        )
        neg_ids = set(df.loc[neg_mask, "ecg_id"].tolist())

        n_pos = len(pos_ids)
        n_neg = len(neg_ids)

        results.append({
            "attr":   attr,
            "name":   SCP_NAMES.get(attr, attr.lower()),
            "n_pos":  n_pos,
            "n_neg":  n_neg,
            "viable": n_pos >= MIN_POSITIVES and n_neg >= MIN_NEGATIVES,
        })

    results.sort(key=lambda x: x["n_pos"], reverse=True)

    print(f"\n{'Código':<8} {'Positivos':>10} {'Neg.limpios':>12} {'Viable':>8}  Nombre")
    print("-" * 65)
    for r in results:
        flag = "SI" if r["viable"] else "--"
        print(f"  {r['attr']:<6} {r['n_pos']:>10} {r['n_neg']:>12} {flag:>8}  {r['name']}")

    viable = [r for r in results if r["viable"]]
    selected = viable[:MAX_ATTRIBUTES]

    print(f"\nAtributos seleccionados ({len(selected)}):")
    for r in selected:
        opp_pairs = min(r["n_pos"], r["n_neg"])
        same_pairs_pos = r["n_pos"] * (r["n_pos"] - 1) // 2
        same_pairs_pos_capped = min(same_pairs_pos, opp_pairs * 2)
        print(f"  {r['attr']:8} pos={r['n_pos']:5}  neg={r['n_neg']:5}  "
              f"~{opp_pairs} pares opuestos posibles")

    with open(STATS_DIR / "02_attribute_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(STATS_DIR / "02_selected_attributes.json", "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)

    print(f"\nReporte: {STATS_DIR}/02_attribute_report.json")
    print(f"Seleccionados: {STATS_DIR}/02_selected_attributes.json")

    if not selected:
        print("ERROR: ningún atributo cumple los criterios mínimos.")
        sys.exit(1)


if __name__ == "__main__":
    main()
