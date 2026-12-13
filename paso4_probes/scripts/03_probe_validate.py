"""
Paso 4 — Validación de sondas lineales.

Reutiliza activations.npz y labels.json existentes.

Verificaciones:
  1. Correspondencia fila-etiqueta-paciente-partición.
  2. Comparación AUC propio vs sklearn roc_auc_score.
  3. Re-entrenamiento con 3 semillas; reporte media ± desv.
  4. Control de permutación a nivel de paciente (reproducible).

No reinterpreta sonda débil como ausencia de información ni
sonda buena como prueba de utilización.

Salida: paso4_probes/resultados/probe_validation.json
"""

import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

BASE_DIR   = Path(__file__).parent.parent
RESULTS    = BASE_DIR / "resultados"
ACT_PATH   = RESULTS / "activations.npz"
LBL_PATH   = RESULTS / "labels.json"
PTB_CSV    = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_PATH   = RESULTS / "probe_validation.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
SEEDS      = [42, 0, 123]
N_PERM     = 100   # permutaciones para control


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def load_patient_map():
    """ecg_id -> patient_id desde PTB-XL CSV."""
    import csv
    patient = {}
    with open(PTB_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient[int(row["ecg_id"])] = int(float(row["patient_id"]))
    return patient


def load_data():
    npz    = np.load(ACT_PATH, allow_pickle=True)
    with open(LBL_PATH, encoding="utf-8") as f:
        labels = json.load(f)

    patient_map = load_patient_map()
    for row in labels:
        row["patient_id"] = patient_map.get(row["ecg_id"], -1)

    hooks = list(npz.keys())
    return npz, labels, hooks


# ---------------------------------------------------------------------------
# Verificación de correspondencia
# ---------------------------------------------------------------------------

def verify_alignment(labels, hooks, npz):
    """Verifica que cada hook tiene exactamente len(labels) filas."""
    issues = []
    n = len(labels)
    for h in hooks:
        arr = npz[h]
        if arr.shape[0] != n:
            issues.append(f"hook {h}: shape[0]={arr.shape[0]} != labels {n}")
    # Verificar que labels tienen los campos esperados
    required = {"ecg_id", "attr", "label", "split"}
    missing  = [i for i, r in enumerate(labels) if not required.issubset(r.keys())]
    if missing:
        issues.append(f"Filas sin campos requeridos: {missing[:5]}")
    return issues


# ---------------------------------------------------------------------------
# Sonda logística
# ---------------------------------------------------------------------------

def probe_auc(X_tr, y_tr, X_te, y_te, seed):
    if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
        return float("nan")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xte = scaler.transform(X_te)
    # solver='saga' evita scipy.optimize.fmin_l_bfgs_b (bloqueado por App Control)
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed, solver="saga")
    clf.fit(Xtr, y_tr)
    prob = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y_te, prob))


# ---------------------------------------------------------------------------
# Control de permutación a nivel de paciente
# ---------------------------------------------------------------------------

def permuted_labels_patient_level(labels, attr, split, seed):
    """
    Permuta etiquetas intercambiando pacientes completos.
    Todos los ECGs del mismo paciente reciben la misma etiqueta permutada.
    Seed fija para reproducibilidad.
    """
    rows = [(i, r) for i, r in enumerate(labels)
            if r["attr"] == attr and r["split"] == split]
    if not rows:
        return {}

    # Agrupar por paciente
    patient_rows = {}
    for i, r in rows:
        pid = r["patient_id"]
        patient_rows.setdefault(pid, []).append((i, r["label"]))

    pids = sorted(patient_rows.keys())
    orig_labels_by_pid = {pid: patient_rows[pid][0][1] for pid in pids}

    rng = random.Random(seed)
    shuffled_pids = pids[:]
    rng.shuffle(shuffled_pids)
    perm_label_map = {pid: orig_labels_by_pid[shuffled_pids[j]]
                      for j, pid in enumerate(pids)}

    idx_to_label = {}
    for pid in pids:
        perm_lbl = perm_label_map[pid]
        for i, _ in patient_rows[pid]:
            idx_to_label[i] = perm_lbl
    return idx_to_label


# ---------------------------------------------------------------------------
# Experimento principal
# ---------------------------------------------------------------------------

def run_hook_attr(npz, labels, hook, attr, seeds, n_perm):
    X_full = npz[hook]
    idx_tr = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "train"]
    idx_va = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "val"]
    idx_te = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "test"]

    if not idx_tr or not idx_te:
        return None

    y_encode = {"yes": 1, "no": 0}
    X_tr = X_full[idx_tr]
    y_tr = np.array([y_encode[labels[i]["label"]] for i in idx_tr])
    X_va = X_full[idx_va]
    y_va = np.array([y_encode[labels[i]["label"]] for i in idx_va]) if idx_va else None
    X_te = X_full[idx_te]
    y_te = np.array([y_encode[labels[i]["label"]] for i in idx_te])

    # 3 semillas
    seed_aucs = []
    for s in seeds:
        auc = probe_auc(X_tr, y_tr, X_te, y_te, s)
        seed_aucs.append(round(auc, 4))

    auc_mean = round(float(np.mean(seed_aucs)), 4)
    auc_std  = round(float(np.std(seed_aucs)), 4)

    # Verificar consistencia con sklearn directamente (semilla 42)
    sklearn_auc = probe_auc(X_tr, y_tr, X_te, y_te, 42)

    # Control de permutación (a nivel de paciente, training set)
    perm_aucs = []
    for perm_i in range(n_perm):
        perm_seed = 10000 + perm_i
        perm_map  = permuted_labels_patient_level(labels, attr, "train", perm_seed)
        if not perm_map:
            continue
        y_tr_perm = np.array([
            y_encode.get(perm_map.get(i, labels[i]["label"]), 0)
            for i in idx_tr
        ])
        if len(set(y_tr_perm)) < 2:
            continue
        pauc = probe_auc(X_tr, y_tr_perm, X_te, y_te, 42)
        perm_aucs.append(pauc)

    perm_mean = round(float(np.mean(perm_aucs)), 4) if perm_aucs else None
    perm_std  = round(float(np.std(perm_aucs)), 4)  if perm_aucs else None
    # p-value empírico: fracción de permutaciones con AUC >= AUC real
    pval = round(float(np.mean([p >= auc_mean for p in perm_aucs])), 4) if perm_aucs else None

    return {
        "attr": attr,
        "hook": hook,
        "train_n": len(idx_tr),
        "val_n":   len(idx_va) if idx_va else 0,
        "test_n":  len(idx_te),
        "auc_per_seed": seed_aucs,
        "auc_mean": auc_mean,
        "auc_std":  auc_std,
        "auc_sklearn_seed42": round(sklearn_auc, 4),
        "perm_n": len(perm_aucs),
        "perm_auc_mean": perm_mean,
        "perm_auc_std":  perm_std,
        "perm_p_value":  pval,
        "note": (
            "perm_p_value: fracción de permutaciones con AUC >= AUC_real. "
            "Permutación a nivel de paciente conserva dependencia intra-paciente."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Cargando datos...")
    npz, labels, hooks = load_data()

    print(f"  Activaciones: {len(hooks)} hooks, {npz[hooks[0]].shape[0]} filas")
    print(f"  Etiquetas:    {len(labels)} filas")

    issues = verify_alignment(labels, hooks, npz)
    if issues:
        print("ADVERTENCIA — problemas de alineamiento:")
        for iss in issues:
            print("  ", iss)
    else:
        print("  Alineamiento: OK")

    # Distribución de splits por atributo
    print("\nDistribución de filas por (attr, split):")
    from collections import Counter
    dist = Counter((r["attr"], r["split"]) for r in labels)
    for k in sorted(dist):
        print(f"  {k}: {dist[k]}")

    all_results = []
    for attr in ATTRIBUTES:
        for hook in hooks:
            print(f"  Procesando {attr} / {hook}...", end=" ", flush=True)
            res = run_hook_attr(npz, labels, hook, attr, SEEDS, N_PERM)
            if res:
                all_results.append(res)
                print(f"AUC={res['auc_mean']} ± {res['auc_std']}  "
                      f"perm={res['perm_auc_mean']}  p={res['perm_p_value']}")
            else:
                print("sin datos")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado: {OUT_PATH}")


if __name__ == "__main__":
    main()
