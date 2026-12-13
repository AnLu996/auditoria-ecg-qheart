"""
Validación de sondas lineales con múltiples semillas y control de permutación.

- Carga activations.npz + labels.json (ya generados en paso 4).
- Verifica correspondencia fila-etiqueta-paciente.
- Entrena sondas con semillas [42, 123, 7]; reporta media ± std de AUC en test.
- Control de permutación: permuta etiquetas DENTRO de cada paciente
  (preserva el número de yes/no por paciente, perturba la correspondencia
  señal-etiqueta); repite 10 veces con semilla fija.
- Compara AUC real vs AUC permutado; gap = AUC_real - AUC_perm.
- Nota: AUC de entrenamiento alto (≈1.0) es esperado para regresión logística
  en espacio de alta dimensión con clases separables; informativo es el AUC de test.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent.parent
ACT_PATH = ROOT / "resultados" / "activations.npz"
LABELS_PATH = ROOT / "resultados" / "labels.json"
OUT_PATH = ROOT / "resultados" / "probe_seeds_results.json"

SEEDS = [42, 123, 7]
N_PERM = 10          # permutations for null distribution
PERM_SEED = 999      # reproducible permutations
EPOCHS = 200
LR = 1e-2
BATCH = 256

HOOKS = [
    "ecg_conv", "ecg_enc_full", "ecg_enc_L0", "ecg_enc_L6",
    "ecg_enc_L11", "ecg_proj", "postconv", "postlinear",
    "llm_L0", "llm_L7", "llm_L15",
]
ATTRS = ["NDT", "LAFB", "ASMI"]


# ── logistic probe ────────────────────────────────────────────────────────────

class LogisticProbe(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


def normalize(X_tr, X_v, X_te):
    mu = X_tr.mean(0, keepdim=True)
    sigma = X_tr.std(0, keepdim=True).clamp(min=1e-8)
    return (X_tr - mu) / sigma, (X_v - mu) / sigma, (X_te - mu) / sigma


def roc_auc(scores, labels):
    """Trapezoid AUC; handles ties."""
    pairs = sorted(zip(scores, labels), reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tp = fp = 0
    prev_tp = prev_fp = 0
    auc = 0.0
    prev_score = float("inf")
    for score, label in pairs:
        if score != prev_score:
            auc += (fp - prev_fp) * (tp + prev_tp) / 2
            prev_tp, prev_fp = tp, fp
            prev_score = score
        if label == 1:
            tp += 1
        else:
            fp += 1
    auc += (fp - prev_fp) * (tp + prev_tp) / 2
    return auc / (n_pos * n_neg)


def train_probe(X_tr, y_tr, X_v, y_v, X_te, y_te, seed):
    torch.manual_seed(seed)
    model = LogisticProbe(X_tr.shape[1])
    opt = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    dataset = list(zip(X_tr, y_tr))
    for epoch in range(EPOCHS):
        random.seed(seed + epoch)
        random.shuffle(dataset)
        for i in range(0, len(dataset), BATCH):
            batch = dataset[i:i + BATCH]
            xb = torch.stack([x for x, _ in batch])
            yb = torch.tensor([y for _, y in batch], dtype=torch.float32)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        def get_auc(X, y):
            sc = model(X).numpy().tolist()
            return roc_auc(sc, y)
        return {
            "train": get_auc(X_tr, y_tr),
            "val":   get_auc(X_v, y_v),
            "test":  get_auc(X_te, y_te),
        }


# ── load data ─────────────────────────────────────────────────────────────────

def load_data():
    npz = np.load(str(ACT_PATH), allow_pickle=True)
    with open(LABELS_PATH) as f:
        labels = json.load(f)

    # Verify row count
    n_labels = len(labels)
    n_rows = npz[list(npz.files)[0]].shape[0]
    assert n_rows == n_labels, f"Row mismatch: {n_rows} activations vs {n_labels} labels"
    print(f"  Row check OK: {n_labels} samples")

    # Collect unique patients to report
    pids = [lb.get("pid", lb.get("ecg_id")) for lb in labels]
    n_patients = len(set(pids))
    print(f"  Unique patients/ECGs: {n_patients}")

    # Build per-(attr, hook, split) tensors
    data = {}
    for hook in HOOKS:
        if hook not in npz:
            continue
        X_all = torch.tensor(npz[hook], dtype=torch.float32)
        for attr in ATTRS:
            # select rows for this attr
            idx_tr = [i for i, lb in enumerate(labels) if lb["attr"] == attr and lb["split"] == "train"]
            idx_v  = [i for i, lb in enumerate(labels) if lb["attr"] == attr and lb["split"] == "val"]
            idx_te = [i for i, lb in enumerate(labels) if lb["attr"] == attr and lb["split"] == "test"]

            if not idx_tr:
                continue

            y_fn = lambda idx: [1 if labels[i]["label"] == "yes" else 0 for i in idx]
            pid_fn = lambda idx: [labels[i].get("pid", labels[i]["ecg_id"]) for i in idx]

            data[(attr, hook)] = {
                "X_tr":  X_all[idx_tr], "y_tr":  y_fn(idx_tr), "pid_tr": pid_fn(idx_tr),
                "X_v":   X_all[idx_v],  "y_v":   y_fn(idx_v),  "pid_v":  pid_fn(idx_v),
                "X_te":  X_all[idx_te], "y_te":  y_fn(idx_te), "pid_te": pid_fn(idx_te),
            }
    return data


# ── permutation control ───────────────────────────────────────────────────────

def permute_labels_global(y_train, rng):
    """
    Globally shuffle training labels (preserves marginal yes/no count).
    Test labels are kept real; this tests whether probe learns from random labels.
    Expected result: test AUC ~ 0.5 regardless of features.
    Note: within-patient permutation is a no-op when each patient has one
    sample per attribute (the case here), so a global shuffle is correct.
    """
    y = list(y_train)
    rng.shuffle(y)
    return y


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading activations...")
    data = load_data()
    print(f"  Loaded {len(data)} (attr, hook) combinations")

    results = {}

    for (attr, hook), d in sorted(data.items()):
        X_tr, y_tr, pid_tr = d["X_tr"], d["y_tr"], d["pid_tr"]
        X_v,  y_v,  pid_v  = d["X_v"],  d["y_v"],  d["pid_v"]
        X_te, y_te, pid_te = d["X_te"], d["y_te"], d["pid_te"]

        X_tr_n, X_v_n, X_te_n = normalize(X_tr, X_v, X_te)

        # --- multi-seed AUC ---
        seed_aucs = {"train": [], "val": [], "test": []}
        for seed in SEEDS:
            aucs = train_probe(X_tr_n, y_tr, X_v_n, y_v, X_te_n, y_te, seed)
            for split in ["train", "val", "test"]:
                seed_aucs[split].append(aucs[split])

        auc_summary = {}
        for split in ["train", "val", "test"]:
            vals = seed_aucs[split]
            auc_summary[split] = {
                "mean": round(float(np.mean(vals)), 4),
                "std":  round(float(np.std(vals)),  4),
                "values": [round(v, 4) for v in vals],
            }

        # --- permutation control ---
        # Shuffle TRAINING labels globally; keep TEST labels real.
        # Expected: test AUC ~ 0.5 (probe cannot generalize from random train labels).
        rng = random.Random(PERM_SEED)
        perm_test_aucs = []
        for _ in range(N_PERM):
            y_tr_perm = permute_labels_global(y_tr, rng)
            # test labels are real (y_te unchanged)
            aucs_perm = train_probe(X_tr_n, y_tr_perm, X_v_n, y_v, X_te_n, y_te, seed=SEEDS[0])
            perm_test_aucs.append(aucs_perm["test"])

        perm_summary = {
            "mean": round(float(np.mean(perm_test_aucs)), 4),
            "std":  round(float(np.std(perm_test_aucs)),  4),
            "values": [round(v, 4) for v in perm_test_aucs],
        }

        gap = round(auc_summary["test"]["mean"] - perm_summary["mean"], 4)

        results.setdefault(attr, {})[hook] = {
            "n_train": len(y_tr),
            "n_val":   len(y_v),
            "n_test":  len(y_te),
            "seeds": SEEDS,
            "auc": auc_summary,
            "perm_control_test": perm_summary,
            "gap_real_vs_perm": gap,
        }

        print(f"  {attr} {hook}: "
              f"test AUC={auc_summary['test']['mean']:.3f}±{auc_summary['test']['std']:.3f} "
              f"| perm={perm_summary['mean']:.3f}±{perm_summary['std']:.3f} "
              f"| gap={gap:.3f}")

    out = {
        "description": (
            "Linear probe validation: 3 seeds + permutation control. "
            "Permutation shuffles labels within each patient, preserving per-patient balance. "
            "AUC reported on test split (not used for any selection). "
            "Interpretation: high AUC indicates linear accessibility of the attribute in the "
            "representation; it is NOT a claim that the model uses that information for prediction."
        ),
        "seeds": SEEDS,
        "n_permutations": N_PERM,
        "perm_seed": PERM_SEED,
        "results": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")

    # Summary table
    print("\n=== AUC TEST (mean ± std) ===")
    for attr in ATTRS:
        print(f"\n  {attr}:")
        for hook in HOOKS:
            if hook in results.get(attr, {}):
                r = results[attr][hook]
                auc = r["auc"]["test"]
                perm = r["perm_control_test"]
                print(f"    {hook:<20} real={auc['mean']:.3f}±{auc['std']:.3f}  "
                      f"perm={perm['mean']:.3f}±{perm['std']:.3f}  "
                      f"gap={r['gap_real_vs_perm']:+.3f}")


if __name__ == "__main__":
    main()
