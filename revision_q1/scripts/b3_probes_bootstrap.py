"""
B3 — Bootstrap por paciente para AUROCs de sondas lineales (CM10).

Problemas que corrige:
  - probe_results.json reporta AUROCs puntuales sin intervalo de confianza.
  - Este script añade IC 95% bootstrap por paciente (1000 iters, seed=42)
    y test de permutación (N=1000) para cada hook/attr en el split de prueba.

Output: revision_q1/resultados/b3_probes_bootstrap.json
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE_DIR   = Path(__file__).parent.parent.parent
ACT_PATH   = BASE_DIR / "paso4_probes" / "resultados" / "activations.npz"
LABELS_PATH = BASE_DIR / "paso4_probes" / "resultados" / "labels.json"
META_CSV   = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
OUT_PATH   = Path(__file__).parent.parent / "resultados" / "b3_probes_bootstrap.json"

ATTRS       = ["NDT", "LAFB", "ASMI"]
N_BOOTSTRAP = 1000
N_PERM      = 1000
SEED        = 42


def load_data():
    print("Loading activations...")
    data = np.load(ACT_PATH)
    hooks = [k for k in data.files]
    print(f"  Hooks: {hooks}")
    print(f"  Shapes: { {k: data[k].shape for k in hooks} }")

    print("Loading labels...")
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    print(f"  {len(labels)} samples")

    print("Loading PTB-XL patient map...")
    df = pd.read_csv(META_CSV)
    patient_map = dict(zip(df["ecg_id"].astype(int), df["patient_id"].astype(int)))

    return data, hooks, labels, patient_map


def compute_auroc_linear_probe(X_tr, y_tr, X_te, y_te):
    """Fit logistic regression probe, return test AUROC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(X_tr_s, y_tr)
    probs = clf.predict_proba(X_te_s)[:, 1]
    return roc_auc_score(y_te, probs), clf, scaler


def bootstrap_auroc_by_patient(clf, scaler, X_te, y_te, patient_ids_te,
                                 n_iter=N_BOOTSTRAP, seed=SEED):
    """Patient-level bootstrap CI for AUROC on test set."""
    rng = np.random.default_rng(seed)
    by_patient = defaultdict(list)
    for i, pid in enumerate(patient_ids_te):
        by_patient[pid].append(i)
    patient_ids = list(by_patient.keys())

    X_te_s = scaler.transform(X_te)
    boot_aurocs = []
    for _ in range(n_iter):
        sampled_pids = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        idx = [i for pid in sampled_pids for i in by_patient[pid]]
        y_b = y_te[idx]
        if len(np.unique(y_b)) < 2:
            continue
        probs_b = clf.predict_proba(X_te_s[idx])[:, 1]
        boot_aurocs.append(roc_auc_score(y_b, probs_b))

    lo = np.percentile(boot_aurocs, 2.5)
    hi = np.percentile(boot_aurocs, 97.5)
    return float(lo), float(hi), len(boot_aurocs)


def permutation_test_auroc(clf, scaler, X_te, y_te, n_perm=N_PERM, seed=SEED):
    """Permutation test: shuffle y_te N times, return p-value."""
    rng = np.random.default_rng(seed)
    X_te_s = scaler.transform(X_te)
    obs_auroc = roc_auc_score(y_te, clf.predict_proba(X_te_s)[:, 1])
    perm_aurocs = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y_te)
        if len(np.unique(y_perm)) < 2:
            continue
        perm_aurocs.append(roc_auc_score(y_perm, clf.predict_proba(X_te_s)[:, 1]))
    p_val = np.mean(np.array(perm_aurocs) >= obs_auroc)
    return float(p_val), len(perm_aurocs)


def main():
    data, hooks, labels, patient_map = load_data()

    results = {}
    for attr in ATTRS:
        print(f"\n── {attr} ──")
        # Filter by attribute
        attr_mask = [i for i, l in enumerate(labels) if l["attr"] == attr]
        attr_labels = [labels[i] for i in attr_mask]

        train_idx = [i for i, l in enumerate(attr_labels) if l["split"] == "train"]
        val_idx   = [i for i, l in enumerate(attr_labels) if l["split"] == "val"]
        test_idx  = [i for i, l in enumerate(attr_labels) if l["split"] == "test"]

        # Use train+val to train probe, test to evaluate
        trainval_idx = train_idx + val_idx
        y_tr = np.array([1 if attr_labels[i]["label"] == "yes" else 0 for i in trainval_idx])
        y_te = np.array([1 if attr_labels[i]["label"] == "yes" else 0 for i in test_idx])

        global_test_idx  = [attr_mask[i] for i in test_idx]
        patient_ids_te   = [patient_map.get(labels[gi]["ecg_id"], labels[gi]["ecg_id"]) for gi in global_test_idx]

        results[attr] = {}
        for hook in hooks:
            X_all = data[hook][attr_mask]
            X_tr  = X_all[trainval_idx]
            X_te  = X_all[test_idx]

            auroc, clf, scaler = compute_auroc_linear_probe(X_tr, y_tr, X_te, y_te)
            ci_lo, ci_hi, n_boot = bootstrap_auroc_by_patient(
                clf, scaler, X_te, y_te, patient_ids_te
            )
            p_val, n_perm_ok = permutation_test_auroc(clf, scaler, X_te, y_te)

            results[attr][hook] = {
                "auroc":       round(auroc, 4),
                "ci_95_lo":    round(ci_lo, 4),
                "ci_95_hi":    round(ci_hi, 4),
                "perm_p_val":  round(p_val, 4),
                "n_bootstrap": n_boot,
                "n_perm":      n_perm_ok,
                "n_train_val": len(trainval_idx),
                "n_test":      len(test_idx),
            }
            print(f"  {hook:20s}: AUROC={auroc:.4f} [{ci_lo:.4f},{ci_hi:.4f}] p={p_val:.4f}")

    out = {
        "seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "n_perm": N_PERM,
        "bootstrap_level": "patient",
        "probe": "LogisticRegression C=1 fit on train+val",
        "results": results,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
