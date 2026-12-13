"""
Paso 3 — Bootstrap de incertidumbre a nivel de paciente.

El bootstrap previo (07_bootstrap_ci.py) remuestreaba éxitos/fracasos
agregados, sin respetar la dependencia intra-paciente.

Este script:
  - Remuestrea clusters de pacientes (todas las observaciones del mismo
    paciente se trasladan juntas).
  - Para G1 (pares): un par pertenece al cluster del paciente con menor ID
    de los dos ECG involucrados. Se documenta el tratamiento.
  - Para G3 (paráfrasis): todas las parejas de preguntas de un mismo ECG
    no se tratan como independientes.
  - Usa exclusivamente la partición correspondiente a cada tabla.

Métricas:
  - G1 test: acc_both (par correcto en ambas direcciones)
  - G2 test: consistency (misma predicción en par de igual etiqueta)
  - G3 ALL:  consistency (misma pred entre question_a y question_b)
  - G3 ALL:  correctness (pred == etiqueta del ECG)

Salida: paso3_inferencia/resultados/bootstrap_patients.json
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_DIR   = Path(__file__).parent.parent
PAIRS_DIR  = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RESULTS    = BASE_DIR / "resultados"
CACHE_PATH = RESULTS / "logits_cache.json"
PTB_CSV    = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_PATH   = RESULTS / "bootstrap_patients.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
N_BOOT     = 5000
SEED       = 42


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def load_patient_map():
    import csv
    pmap = {}
    with open(PTB_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pmap[int(row["ecg_id"])] = int(float(row["patient_id"]))
    return pmap


def load_cache():
    with open(CACHE_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict(cache, ecg_id, question):
    key  = f"{ecg_id}|||{question}"
    vals = cache.get(key)
    if vals is None:
        return None
    return "yes" if vals["yes"] > vals["no"] else "no"


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    spread = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return (round(max(0, center - spread), 4), round(min(1, center + spread), 4))


def bootstrap_cluster(clusters_data, metric_fn, rng, n_boot):
    """
    clusters_data: lista de listas de observaciones (una por cluster/paciente).
    metric_fn: f(list_of_obs) -> float
    Devuelve (percentil_2.5, percentil_97.5)
    """
    estimates = []
    n_clusters = len(clusters_data)
    for _ in range(n_boot):
        sample = []
        for _ in range(n_clusters):
            sample.extend(rng.choice(clusters_data, replace=True))
        estimates.append(metric_fn(sample))
    estimates.sort()
    lo = estimates[int(0.025 * n_boot)]
    hi = estimates[int(0.975 * n_boot)]
    return round(lo, 4), round(hi, 4)


# ---------------------------------------------------------------------------
# G1: acc_both
# ---------------------------------------------------------------------------

def analyze_g1(attr, cache, patient_map, rng, n_boot):
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    test_rows = [r for r in rows if r["split"] == "test"]

    obs = []
    skipped = 0
    for r in test_rows:
        q  = r["question"]
        pa = predict(cache, r["ecg_a"], q)
        pb = predict(cache, r["ecg_b"], q)
        if pa is None or pb is None:
            skipped += 1
            continue
        correct_a = int(pa == r["label_a"])
        correct_b = int(pb == r["label_b"])
        both = int(correct_a and correct_b)
        # Cluster: menor patient_id de los dos ECG
        pid_a = patient_map.get(r["ecg_a"], r["ecg_a"])
        pid_b = patient_map.get(r["ecg_b"], r["ecg_b"])
        pid   = min(pid_a, pid_b)
        obs.append({"pid": pid, "both": both, "ca": correct_a, "cb": correct_b})

    if not obs:
        return None

    # Agrupar por paciente
    by_pid = defaultdict(list)
    for o in obs:
        by_pid[o["pid"]].append(o)
    clusters = list(by_pid.values())

    point = round(sum(o["both"] for o in obs) / len(obs), 4)
    ci_w  = wilson_ci(sum(o["both"] for o in obs), len(obs))

    # Bootstrap
    clusters_arr = np.array(clusters, dtype=object)
    ci_b = bootstrap_cluster(
        clusters_arr,
        lambda s: sum(o["both"] for o in s) / len(s),
        rng, n_boot,
    )

    return {
        "attr": attr,
        "metric": "G1_acc_both",
        "split": "test",
        "n_pairs": len(obs),
        "n_patients": len(clusters),
        "n_skipped": skipped,
        "point": point,
        "wilson_95ci": ci_w,
        "boot_patient_95ci": ci_b,
        "note": (
            "Cluster = min(patient_id_A, patient_id_B). "
            "Un paciente puede aparecer en múltiples pares; todos van al mismo cluster."
        ),
    }


# ---------------------------------------------------------------------------
# G2: consistency
# ---------------------------------------------------------------------------

def analyze_g2(attr, cache, patient_map, rng, n_boot):
    path = PAIRS_DIR / f"pairs_G2_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    test_rows = [r for r in rows if r["split"] == "test"]

    obs = []
    skipped = 0
    for r in test_rows:
        q  = r["question"]
        pa = predict(cache, r["ecg_a"], q)
        pb = predict(cache, r["ecg_b"], q)
        if pa is None or pb is None:
            skipped += 1
            continue
        consistent = int(pa == pb)
        pid_a = patient_map.get(r["ecg_a"], r["ecg_a"])
        pid_b = patient_map.get(r["ecg_b"], r["ecg_b"])
        pid   = min(pid_a, pid_b)
        obs.append({"pid": pid, "consistent": consistent})

    if not obs:
        return None

    by_pid = defaultdict(list)
    for o in obs:
        by_pid[o["pid"]].append(o)
    clusters = list(by_pid.values())

    point = round(sum(o["consistent"] for o in obs) / len(obs), 4)
    ci_w  = wilson_ci(sum(o["consistent"] for o in obs), len(obs))
    clusters_arr = np.array(clusters, dtype=object)
    ci_b  = bootstrap_cluster(
        clusters_arr,
        lambda s: sum(o["consistent"] for o in s) / len(s),
        rng, n_boot,
    )

    return {
        "attr": attr,
        "metric": "G2_consistency",
        "split": "test",
        "n_pairs": len(obs),
        "n_patients": len(clusters),
        "n_skipped": skipped,
        "point": point,
        "wilson_95ci": ci_w,
        "boot_patient_95ci": ci_b,
    }


# ---------------------------------------------------------------------------
# G3: consistency + correctness
# ---------------------------------------------------------------------------

def analyze_g3(attr, cache, patient_map, rng, n_boot):
    path = PAIRS_DIR / f"pairs_G3_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    # ALL split (train+val+test juntos, como reportado en Cap5)
    # También reportar solo test para comparación
    results = {}
    for scope_name, scope_filter in [("ALL", None), ("test", "test")]:
        scope_rows = rows if scope_filter is None else [r for r in rows if r["split"] == scope_filter]

        obs = []
        skipped = 0
        for r in scope_rows:
            pa = predict(cache, r["ecg_id"], r["question_a"])
            pb = predict(cache, r["ecg_id"], r["question_b"])
            if pa is None or pb is None:
                skipped += 1
                continue
            pid = patient_map.get(r["ecg_id"], r["ecg_id"])
            consistent = int(pa == pb)
            correct_a  = int(pa == r["label"])
            correct_b  = int(pb == r["label"])
            obs.append({
                "pid": pid,
                "consistent": consistent,
                "correct_a":  correct_a,
                "correct_b":  correct_b,
            })

        if not obs:
            results[scope_name] = None
            continue

        by_pid = defaultdict(list)
        for o in obs:
            by_pid[o["pid"]].append(o)
        clusters = list(by_pid.values())
        clusters_arr = np.array(clusters, dtype=object)

        cons_point = round(sum(o["consistent"] for o in obs) / len(obs), 4)
        corr_point = round(sum(o["correct_a"] + o["correct_b"] for o in obs) / (2 * len(obs)), 4)

        ci_cons_w = wilson_ci(sum(o["consistent"] for o in obs), len(obs))
        ci_corr_w = wilson_ci(sum(o["correct_a"] + o["correct_b"] for o in obs), 2 * len(obs))

        ci_cons_b = bootstrap_cluster(
            clusters_arr,
            lambda s: sum(o["consistent"] for o in s) / len(s),
            rng, n_boot,
        )
        ci_corr_b = bootstrap_cluster(
            clusters_arr,
            lambda s: sum(o["correct_a"] + o["correct_b"] for o in s) / (2 * len(s)),
            rng, n_boot,
        )

        results[scope_name] = {
            "n_pairs": len(obs),
            "n_patients": len(clusters),
            "n_skipped": skipped,
            "consistency": {
                "point": cons_point,
                "wilson_95ci": ci_cons_w,
                "boot_patient_95ci": ci_cons_b,
            },
            "correctness": {
                "point": corr_point,
                "wilson_95ci": ci_corr_w,
                "boot_patient_95ci": ci_corr_b,
            },
        }

    return {"attr": attr, "metric": "G3", "scopes": results,
            "note": (
                "Cluster = patient_id del ECG. Todas las parejas de preguntas "
                "del mismo ECG van al mismo cluster (no son independientes)."
            )}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Cargando datos...")
    cache       = load_cache()
    patient_map = load_patient_map()
    rng         = random.Random(SEED)
    # numpy rng para elección de clusters
    np.random.seed(SEED)

    print(f"  Cache: {len(cache)} entradas")
    print(f"  Mapa de pacientes: {len(patient_map)} ECGs")

    all_results = []

    for attr in ATTRIBUTES:
        print(f"\n--- {attr} ---")

        r = analyze_g1(attr, cache, patient_map, rng, N_BOOT)
        if r:
            all_results.append(r)
            print(f"  G1  point={r['point']}  wilson={r['wilson_95ci']}  "
                  f"boot_patient={r['boot_patient_95ci']}  "
                  f"pairs={r['n_pairs']}  patients={r['n_patients']}")

        r = analyze_g2(attr, cache, patient_map, rng, N_BOOT)
        if r:
            all_results.append(r)
            print(f"  G2  point={r['point']}  wilson={r['wilson_95ci']}  "
                  f"boot_patient={r['boot_patient_95ci']}")

        r = analyze_g3(attr, cache, patient_map, rng, N_BOOT)
        if r:
            all_results.append(r)
            for scope, v in r["scopes"].items():
                if v:
                    print(f"  G3[{scope}]  cons={v['consistency']['point']}  "
                          f"wilson={v['consistency']['wilson_95ci']}  "
                          f"boot={v['consistency']['boot_patient_95ci']}  "
                          f"n={v['n_pairs']}  patients={v['n_patients']}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado: {OUT_PATH}")


if __name__ == "__main__":
    main()
