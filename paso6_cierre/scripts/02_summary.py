"""
Paso 6 — Resumen verificable de cierre.

Integra todos los resultados disponibles en un único documento estructurado.
Señala explícitamente los datos ausentes o pendientes.

Salida: paso6_cierre/resultados/summary.json
        paso6_cierre/resultados/summary.txt  (tabla legible)
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
EXP      = BASE_DIR.parent
RESULTS  = BASE_DIR / "resultados"
RESULTS.mkdir(parents=True, exist_ok=True)

PATHS = {
    "baselines":          RESULTS / "baselines.json",
    "probe_validation":   EXP / "paso4_probes" / "resultados" / "probe_validation.json",
    "probe_original":     EXP / "paso4_probes" / "resultados" / "probe_results.json",
    "patch_v2":           EXP / "paso5_patching" / "resultados" / "patch_results_v2.json",
    "patch_identity":     EXP / "paso5_patching" / "resultados" / "patch_identity.json",
    "bootstrap_patients": EXP / "paso3_inferencia" / "resultados" / "bootstrap_patients.json",
    "bootstrap_wilson":   EXP / "paso3_inferencia" / "resultados" / "confidence_intervals.json",
    "metrics_v2":         EXP / "paso3_inferencia" / "resultados" / "metrics_extended_v2.json",
}

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]


def load(key):
    p = PATHS[key]
    if not p.exists():
        return None, f"FALTANTE: {p}"
    with open(p, encoding="utf-8") as f:
        return json.load(f), None


def section_baselines(data):
    if data is None:
        return {"status": "pendiente", "note": "Ejecutar paso6_cierre/scripts/01_baselines.py"}
    rows = []
    for r in data:
        rows.append({
            "attr":     r.get("attr"),
            "baseline": r.get("baseline"),
            "balanced_accuracy": r.get("balanced_accuracy"),
            "majority_class": r.get("majority_class"),
            "train_n": r.get("train_n") or r.get("train_n_obs"),
        })
    return {"status": "disponible", "results": rows}


def section_probes(probe_val, probe_orig):
    if probe_val is None:
        # Usar resultados originales con advertencia
        if probe_orig is None:
            return {"status": "pendiente"}
        note = ("Validación pendiente (03_probe_validate.py no ejecutado). "
                "Se muestran AUC originales con una semilla, sin permutación.")
        rows = []
        for attr in ATTRIBUTES:
            for hook, v in probe_orig.get(attr, {}).items():
                rows.append({
                    "attr": attr, "hook": hook,
                    "test_auc_seed42": v.get("test", {}).get("auc"),
                    "train_auc": v.get("train", {}).get("auc"),
                    "n_seeds": 1,
                    "perm_auc": "N/A",
                })
        return {"status": "parcial", "note": note, "results": rows}

    rows = []
    for r in probe_val:
        rows.append({
            "attr":     r["attr"],
            "hook":     r["hook"],
            "test_n":   r["test_n"],
            "auc_mean": r["auc_mean"],
            "auc_std":  r["auc_std"],
            "perm_auc_mean": r.get("perm_auc_mean"),
            "perm_p_value":  r.get("perm_p_value"),
        })
    return {"status": "disponible", "n_seeds": 3, "n_perm": 100, "results": rows}


def section_patching(patch_v2, patch_id):
    if patch_v2 is None:
        return {
            "status": "v1_solamente",
            "note": (
                "patch_results_v2.json no disponible. "
                "patch_results.json (v1) tiene baseline_yes/patched_yes pero carece de "
                "baseline_no/patched_no. No es posible calcular margen M o 3-way breakdown. "
                "Ejecutar paso5_patching/scripts/02_patch_v2.py."
            ),
        }

    results = patch_v2.get("results", [])
    failures = patch_v2.get("failures", [])
    coverage = patch_v2.get("coverage", {})

    # Resumen por (attr, group, hook)
    from collections import defaultdict
    agg = defaultdict(lambda: {
        "n": 0, "match_donor": 0, "flip": 0, "flip_to_donor": 0, "margin_shift": 0,
        "delta_margins": [],
    })
    for r in results:
        k = (r["attr"], r["group"], r["hook"])
        agg[k]["n"]            += 1
        agg[k]["match_donor"]  += int(r.get("match_donor", False))
        agg[k]["flip"]         += int(r.get("flip", False))
        agg[k]["flip_to_donor"]+= int(r.get("flip_to_donor", False))
        agg[k]["margin_shift"] += int(r.get("margin_shift", False))
        agg[k]["delta_margins"].append(r.get("delta_margin", 0))

    summary_rows = []
    for (attr, group, hook), v in sorted(agg.items()):
        n = v["n"]
        import statistics
        dm = v["delta_margins"]
        summary_rows.append({
            "attr": attr, "group": group, "hook": hook, "n": n,
            "match_donor_pct":   round(v["match_donor"] / n, 3) if n else None,
            "flip_pct":          round(v["flip"] / n, 3) if n else None,
            "flip_to_donor_pct": round(v["flip_to_donor"] / n, 3) if n else None,
            "margin_shift_pct":  round(v["margin_shift"] / n, 3) if n else None,
            "delta_margin_mean": round(statistics.mean(dm), 4) if dm else None,
            "delta_margin_std":  round(statistics.stdev(dm), 4) if len(dm) > 1 else None,
        })

    # Identidad
    id_summary = None
    if patch_id is not None:
        n_ok  = sum(1 for r in patch_id if r.get("identity_ok", False))
        n_tot = sum(1 for r in patch_id if "identity_ok" in r)
        id_summary = {
            "n_tested": n_tot,
            "identity_ok_n":   n_ok,
            "identity_ok_pct": round(n_ok / n_tot, 3) if n_tot else None,
        }

    return {
        "status":   "disponible",
        "coverage": coverage,
        "n_failures": len(failures),
        "failure_sample": failures[:3] if failures else [],
        "identity_control": id_summary,
        "results_by_hook": summary_rows,
        "note": (
            "match_donor: predicción final == etiqueta donante. "
            "flip: predicción cambió respecto a baseline. "
            "flip_to_donor: cambió Y nueva pred == donante. "
            "margin_shift: margen orientado hacia donante aumentó (incluye sin flip)."
        ),
    }


def section_bootstrap(boot_data, wilson_data):
    if boot_data is None:
        note = "Ejecutar paso3_inferencia/scripts/08_bootstrap_patients.py"
        # Usar Wilson original
        rows = []
        if wilson_data:
            for attr in ATTRIBUTES:
                for m in ["G1 acc_both (test)", "G2 consistencia (test)",
                          "G3 consistencia (ALL)"]:
                    # los datos vienen del script 07
                    pass
        return {"status": "wilson_solamente", "note": note,
                "wilson_original": wilson_data}

    rows = []
    for r in boot_data:
        attr = r["attr"]
        m    = r["metric"]
        if m in ("G1_acc_both", "G2_consistency"):
            rows.append({
                "attr": attr, "metric": m,
                "split": r.get("split"),
                "n_pairs": r.get("n_pairs"),
                "n_patients": r.get("n_patients"),
                "point": r.get("point"),
                "wilson_95ci": r.get("wilson_95ci"),
                "boot_patient_95ci": r.get("boot_patient_95ci"),
            })
        elif m == "G3":
            for scope, v in r.get("scopes", {}).items():
                if v:
                    rows.append({
                        "attr": attr, "metric": f"G3_{scope}",
                        "scope": scope,
                        "n_pairs": v["n_pairs"],
                        "n_patients": v["n_patients"],
                        "consistency": v["consistency"],
                        "correctness": v["correctness"],
                    })
    return {
        "status": "disponible",
        "note": (
            "Bootstrap a nivel de paciente. "
            "G1/G2: cluster = min(pid_A, pid_B). "
            "G3: cluster = patient_id del ECG."
        ),
        "results": rows,
    }


def section_limitations():
    return [
        "Sesgo de negativos normales: negativos son NORM=100%: puede inflar exactitud "
        "si el modelo detecta cualquier anormalidad.",
        "Cobertura del checkpoint: no puede descartarse que Q-HEART haya sido entrenado "
        "sobre pacientes de PTB-XL. Resultados de exactitud no atribuibles exclusivamente "
        "a generalización OOD.",
        "Análisis exploratorio: la partición de validación y test fue usada para "
        "inspección y ajuste de código antes de fijarse como evaluación final. "
        "Presentar como análisis exploratorio, no como confirmación independiente.",
        "Patching con reemplazo completo de estado: el reemplazo de tensores completos "
        "puede transportar información de posición y contexto del donante además de la "
        "patología. No interpretar flip como evidencia exclusiva de transferencia patológica.",
        "Uniformidad entre hooks: flip rates iguales entre capas no implica influencia "
        "uniforme; puede reflejar que el reemplazo en cualquier capa redirige el estado "
        "completo del donante. Se requiere corrupción controlada para localización causal fina.",
        "Tres atributos: hallazgos pueden ser específicos de NDT/LAFB/ASMI.",
    ]


def main():
    print("Cargando archivos de resultados...")
    loaded = {}
    missing = []
    for key, path in PATHS.items():
        data, err = load(key)
        loaded[key] = data
        if err:
            missing.append(err)
            print(f"  {key}: {err}")
        else:
            print(f"  {key}: OK")

    summary = {
        "experiment": "Auditoría conductual e interna de Q-HEART sobre ECG-QA/PTB-XL",
        "attributes": ATTRIBUTES,
        "missing_files": missing,
        "sections": {
            "baselines":    section_baselines(loaded["baselines"]),
            "probes":       section_probes(loaded["probe_validation"], loaded["probe_original"]),
            "patching":     section_patching(loaded["patch_v2"], loaded["patch_identity"]),
            "bootstrap":    section_bootstrap(loaded["bootstrap_patients"], loaded["bootstrap_wilson"]),
            "limitations":  section_limitations(),
        },
    }

    out_json = RESULTS / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado: {out_json}")

    # Tabla de texto
    lines = []
    lines.append("=" * 72)
    lines.append("RESUMEN DE CIERRE — EXPERIMENTOS Q-HEART / ECG-QA")
    lines.append("=" * 72)

    lines.append("\n[BASELINES SIN SEÑAL ECG]")
    bsec = summary["sections"]["baselines"]
    if bsec["status"] == "disponible":
        for r in bsec["results"]:
            lines.append(f"  {r['attr']:5} {r['baseline']:35} bacc={r['balanced_accuracy']}")
    else:
        lines.append(f"  {bsec['status']}")

    lines.append("\n[SONDAS LINEALES — AUC MEDIO ± DESV (3 semillas) + PERMUTACIÓN]")
    psec = summary["sections"]["probes"]
    if psec["status"] == "disponible":
        for r in psec["results"]:
            lines.append(f"  {r['attr']:5} {r['hook']:15} "
                         f"AUC={r['auc_mean']:.4f}±{r['auc_std']:.4f}  "
                         f"perm={r['perm_auc_mean']}  p={r['perm_p_value']}")
    else:
        lines.append(f"  {psec['status']}: {psec.get('note','')[:80]}")

    lines.append("\n[PATCHING — EFECTOS POR (ATTR, GROUP)]")
    ptsec = summary["sections"]["patching"]
    if ptsec["status"] == "disponible":
        from itertools import groupby
        rows = ptsec.get("results_by_hook", [])
        # Agrupar por (attr, group): reportar solo un hook representativo
        shown = {}
        for r in rows:
            k = (r["attr"], r["group"])
            if k not in shown:
                shown[k] = r
        for k, r in sorted(shown.items()):
            lines.append(f"  {r['attr']:5} {r['group']:15}  "
                         f"match_donor={r['match_donor_pct']:.2%}  "
                         f"flip={r['flip_pct']:.2%}  "
                         f"flip_to_donor={r['flip_to_donor_pct']:.2%}  "
                         f"n={r['n']}")
        if ptsec.get("identity_control"):
            ic = ptsec["identity_control"]
            lines.append(f"  Identidad OK: {ic['identity_ok_n']}/{ic['n_tested']} "
                         f"({ic.get('identity_ok_pct', 0):.1%})")
    else:
        lines.append(f"  {ptsec['status']}: {ptsec.get('note','')[:80]}")

    lines.append("\n[INTERVALOS DE INCERTIDUMBRE (BOOTSTRAP PACIENTES)]")
    btsec = summary["sections"]["bootstrap"]
    if btsec["status"] == "disponible":
        for r in btsec["results"]:
            if "consistency" in r:
                v = r["consistency"]
                lines.append(f"  {r['attr']:5} {r['metric']:15}  "
                              f"cons={v['point']}  wilson={v['wilson_95ci']}  "
                              f"boot={v['boot_patient_95ci']}  "
                              f"patients={r['n_patients']}")
            else:
                lines.append(f"  {r['attr']:5} {r['metric']:15}  "
                              f"point={r['point']}  wilson={r['wilson_95ci']}  "
                              f"boot={r['boot_patient_95ci']}  "
                              f"patients={r['n_patients']}")
    else:
        lines.append(f"  {btsec['status']}")

    lines.append("\n[LIMITACIONES]")
    for lim in summary["sections"]["limitations"]:
        lines.append(f"  - {lim[:90]}")

    if missing:
        lines.append("\n[ARCHIVOS PENDIENTES]")
        for m in missing:
            lines.append(f"  {m}")

    lines.append("=" * 72)

    out_txt = RESULTS / "summary.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Guardado: {out_txt}")
    print("\n".join(lines).encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
