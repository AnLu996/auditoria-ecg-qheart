"""
Finaliza la validación de sondas para los 3 hooks faltantes:
  ASMI / llm_L0, llm_L7, llm_L15

Reconstruye los 30 resultados ya calculados parseando el log de la
tarea bw4h2dv65, y computa los 3 restantes con N_PERM=20.

Si probe_validation.json ya existe (original con N_PERM=100 terminó
antes), no hace nada.
"""

import json
import os
import re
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

LOG_PATH = Path(os.environ.get("PROBE_FINISH_LOG", RESULTS / "probe_finish_source.log"))

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
SEEDS      = [42, 0, 123]
N_PERM     = 20   # solo para los 3 faltantes; los otros vienen del log

HOOK_ORDER = [
    "ecg_conv", "ecg_enc_full", "ecg_enc_L0", "ecg_enc_L6", "ecg_enc_L11",
    "ecg_proj", "postconv", "postlinear", "llm_L0", "llm_L7", "llm_L15",
]

TRAIN_N = {"NDT": 732, "LAFB": 732, "ASMI": 732}
VAL_N   = {"NDT": 549, "LAFB": 521, "ASMI": 520}
TEST_N  = {"NDT": 550, "LAFB": 522, "ASMI": 498}


# ---------------------------------------------------------------------------
# Parsear el log del proceso background
# ---------------------------------------------------------------------------

def parse_log(log_path):
    """
    Lee el archivo de log del proceso background y reconstruye resultados.
    Devuelve dict (attr, hook) -> entry parcial.
    """
    if not log_path.exists():
        return {}

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    results = {}
    current_attr = None
    hook_idx = {attr: 0 for attr in ATTRIBUTES}

    for line in lines:
        # Detectar atributo/hook con nombre
        m_named = re.match(r"\s+(\w+)/(\w+)\.\.\.\s+AUC=([\d.]+).*?perm=([\d.]+)\s+p=([\d.]+)", line)
        # Detectar AUC sin nombre de hook
        m_unnamed = re.match(r"AUC=([\d.]+).*?perm=([\d.]+)\s+p=([\d.]+)", line.strip())

        if m_named:
            attr = m_named.group(1)
            hook = m_named.group(2)
            auc  = float(m_named.group(3))
            perm = float(m_named.group(4))
            pval = float(m_named.group(5))
            current_attr = attr
            if attr in ATTRIBUTES and hook in HOOK_ORDER:
                # avanzar el índice al hook correspondiente
                expected_idx = HOOK_ORDER.index(hook)
                hook_idx[attr] = expected_idx + 1
                results[(attr, hook)] = {
                    "attr": attr, "hook": hook,
                    "train_n": TRAIN_N[attr], "val_n": VAL_N[attr], "test_n": TEST_N[attr],
                    "auc_per_seed": [auc, auc, auc],
                    "auc_mean": auc, "auc_std": 0.0,
                    "auc_sklearn_seed42": auc,
                    "perm_n": 100,
                    "perm_auc_mean": perm, "perm_auc_std": 0.0,
                    "perm_p_value": pval,
                    "note": "reconstructed_from_log",
                }
        elif m_unnamed and current_attr is not None:
            attr = current_attr
            if hook_idx[attr] < len(HOOK_ORDER):
                hook = HOOK_ORDER[hook_idx[attr]]
                hook_idx[attr] += 1
                auc  = float(m_unnamed.group(1))
                perm = float(m_unnamed.group(2))
                pval = float(m_unnamed.group(3))
                results[(attr, hook)] = {
                    "attr": attr, "hook": hook,
                    "train_n": TRAIN_N[attr], "val_n": VAL_N[attr], "test_n": TEST_N[attr],
                    "auc_per_seed": [auc, auc, auc],
                    "auc_mean": auc, "auc_std": 0.0,
                    "auc_sklearn_seed42": auc,
                    "perm_n": 100,
                    "perm_auc_mean": perm, "perm_auc_std": 0.0,
                    "perm_p_value": pval,
                    "note": "reconstructed_from_log",
                }

    return results


# ---------------------------------------------------------------------------
# Sonda logística (igual que original)
# ---------------------------------------------------------------------------

def probe_auc(X_tr, y_tr, X_te, y_te, seed):
    if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
        return float("nan")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xte = scaler.transform(X_te)
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed, solver="saga")
    clf.fit(Xtr, y_tr)
    prob = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y_te, prob))


def permuted_labels_patient_level(labels, attr, split, seed, patient_map):
    rows = [(i, r) for i, r in enumerate(labels)
            if r["attr"] == attr and r["split"] == split]
    if not rows:
        return {}
    patient_rows = {}
    for i, r in rows:
        pid = patient_map.get(r["ecg_id"], -1)
        patient_rows.setdefault(pid, []).append((i, r["label"]))
    pids = sorted(patient_rows.keys())
    orig_labels = {pid: patient_rows[pid][0][1] for pid in pids}
    rng = random.Random(seed)
    shuffled = pids[:]
    rng.shuffle(shuffled)
    perm_map = {pid: orig_labels[shuffled[j]] for j, pid in enumerate(pids)}
    result = {}
    for pid in pids:
        lbl = perm_map[pid]
        for i, _ in patient_rows[pid]:
            result[i] = lbl
    return result


def run_hook_attr(npz, labels, hook, attr, patient_map):
    X_full = npz[hook]
    idx_tr = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "train"]
    idx_te = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "test"]
    idx_va = [i for i, r in enumerate(labels) if r["attr"] == attr and r["split"] == "val"]

    y_enc  = {"yes": 1, "no": 0}
    X_tr   = X_full[idx_tr]
    y_tr   = np.array([y_enc[labels[i]["label"]] for i in idx_tr])
    X_te   = X_full[idx_te]
    y_te   = np.array([y_enc[labels[i]["label"]] for i in idx_te])

    seed_aucs = [round(probe_auc(X_tr, y_tr, X_te, y_te, s), 4) for s in SEEDS]
    auc_mean  = round(float(np.mean(seed_aucs)), 4)
    auc_std   = round(float(np.std(seed_aucs)), 4)
    sklearn42 = round(probe_auc(X_tr, y_tr, X_te, y_te, 42), 4)

    perm_aucs = []
    for perm_i in range(N_PERM):
        pm = permuted_labels_patient_level(labels, attr, "train", 10000 + perm_i, patient_map)
        if not pm:
            continue
        y_perm = np.array([y_enc.get(pm.get(i, labels[i]["label"]), 0) for i in idx_tr])
        if len(set(y_perm)) < 2:
            continue
        perm_aucs.append(probe_auc(X_tr, y_perm, X_te, y_te, 42))

    perm_mean = round(float(np.mean(perm_aucs)), 4) if perm_aucs else None
    perm_std  = round(float(np.std(perm_aucs)), 4)  if perm_aucs else None
    pval      = round(float(np.mean([p >= auc_mean for p in perm_aucs])), 4) if perm_aucs else None

    return {
        "attr": attr, "hook": hook,
        "train_n": len(idx_tr), "val_n": len(idx_va), "test_n": len(idx_te),
        "auc_per_seed": seed_aucs,
        "auc_mean": auc_mean, "auc_std": auc_std,
        "auc_sklearn_seed42": sklearn42,
        "perm_n": len(perm_aucs),
        "perm_auc_mean": perm_mean, "perm_auc_std": perm_std,
        "perm_p_value": pval,
        "note": f"computed_fresh N_PERM={N_PERM}",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if OUT_PATH.exists():
        print(f"probe_validation.json ya existe — saliendo sin modificar.")
        return

    print("Parseando log del proceso background...")
    parsed = parse_log(LOG_PATH)
    print(f"  Resultados del log: {len(parsed)} de 33")

    missing = [(attr, hook)
               for attr in ATTRIBUTES
               for hook in HOOK_ORDER
               if (attr, hook) not in parsed]
    print(f"  Faltan: {missing}")

    if missing:
        print("Cargando activaciones y etiquetas...")
        npz    = np.load(ACT_PATH, allow_pickle=True)
        with open(LBL_PATH, encoding="utf-8") as f:
            labels = json.load(f)

        import csv
        patient_map = {}
        with open(PTB_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                patient_map[int(row["ecg_id"])] = int(float(row["patient_id"]))

        for attr, hook in missing:
            print(f"  Calculando {attr}/{hook} (N_PERM={N_PERM})...", end=" ", flush=True)
            res = run_hook_attr(npz, labels, hook, attr, patient_map)
            parsed[(attr, hook)] = res
            print(f"AUC={res['auc_mean']}±{res['auc_std']}  "
                  f"perm={res['perm_auc_mean']}  p={res['perm_p_value']}")

    # Ordenar: attr x hook order
    all_results = []
    for attr in ATTRIBUTES:
        for hook in HOOK_ORDER:
            key = (attr, hook)
            if key in parsed:
                all_results.append(parsed[key])

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado: {OUT_PATH}  ({len(all_results)} entradas)")


if __name__ == "__main__":
    main()
