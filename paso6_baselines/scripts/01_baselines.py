"""
B1/B2 — Baselines sin señal ECG.

B1: predicción de clase mayoritaria, calculada únicamente sobre train.
B2: TF-IDF sobre texto de pregunta + regresión logística, entrenado sobre train.

Evalúa sobre los mismos ejemplos y particiones usados en G1/G2.
Reporta exactitud balanceada, sensibilidad (yes), especificidad (no),
y acc_both (ambos ECGs del par correctos) para comparar con Q-HEART.

Decisión de diseño: solo se entrena y selecciona configuración sobre train.
Los resultados de test nunca informan la selección de modelo.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
PAIRS_DIR = ROOT / "paso2_datos" / "resultados" / "pairs_v2"
LOGITS_CACHE = ROOT / "paso3_inferencia" / "resultados" / "logits_cache.json"
OUT_DIR = ROOT / "paso6_baselines" / "resultados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATTRS = ["NDT", "LAFB", "ASMI"]
GROUPS = ["G1", "G2"]
SEEDS = [42]  # B2 LR seed; single seed sufficient for reproducibility

# ── helpers ──────────────────────────────────────────────────────────────────

def load_pairs(attr: str, group: str) -> list[dict]:
    path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
    with open(path) as f:
        return json.load(f)


def pairs_to_records(pairs: list[dict]) -> list[dict]:
    """Flatten each pair into two individual (ecg_id, question, label, split) records."""
    records = []
    for p in pairs:
        for side in ("a", "b"):
            records.append({
                "ecg_id": p[f"ecg_{side}"],
                "label": p[f"label_{side}"],
                "question": p["question"],
                "split": p["split"],
                "pair_id": f"{p['ecg_a']}-{p['ecg_b']}",
                "pair_label_a": p["label_a"],
                "pair_label_b": p["label_b"],
            })
    return records


def balanced_acc(y_true, y_pred):
    """Balanced accuracy: mean of sensitivity and specificity."""
    return balanced_accuracy_score(y_true, y_pred)


def per_class_acc(y_true, y_pred, classes=("no", "yes")):
    cm = confusion_matrix(y_true, y_pred, labels=list(classes))
    out = {}
    for i, c in enumerate(classes):
        total = cm[i].sum()
        out[c] = float(cm[i, i] / total) if total > 0 else float("nan")
    return out


def acc_both(pairs: list[dict], pred_map: dict) -> float:
    """Fraction of pairs where both ECGs are correctly predicted."""
    correct = 0
    total = 0
    for p in pairs:
        pa = pred_map.get(p["ecg_a"])
        pb = pred_map.get(p["ecg_b"])
        if pa is None or pb is None:
            continue
        total += 1
        if pa == p["label_a"] and pb == p["label_b"]:
            correct += 1
    return correct / total if total > 0 else float("nan"), correct, total


# ── load Q-HEART predictions from logits cache ───────────────────────────────

def load_qheart_preds(logits_path: Path, pairs: list[dict]) -> dict:
    """
    Returns {ecg_id: 'yes'|'no'} for ECG IDs that appear in pairs,
    using the standard question template for each attr.
    """
    with open(logits_path) as f:
        cache = json.load(f)
    preds = {}
    for p in pairs:
        q = p["question"]
        for side, eid in (("a", p["ecg_a"]), ("b", p["ecg_b"])):
            key = f"{eid}|||{q}"
            if key in cache:
                s = cache[key]
                preds[eid] = "yes" if s["yes"] > s["no"] else "no"
    return preds


# ── B1: majority class ────────────────────────────────────────────────────────

def b1_baseline(train_records, val_records, test_records, attr):
    labels_train = [r["label"] for r in train_records]
    cnt = Counter(labels_train)
    majority = cnt.most_common(1)[0][0]
    n_yes_train = cnt.get("yes", 0)
    n_no_train = cnt.get("no", 0)

    results = {}
    for split_name, recs in [("val", val_records), ("test", test_records)]:
        y_true = [r["label"] for r in recs]
        y_pred = [majority] * len(y_true)
        bal = balanced_acc(y_true, y_pred)
        pca = per_class_acc(y_true, y_pred)
        results[split_name] = {
            "n": len(y_true),
            "majority_class": majority,
            "balanced_acc": round(bal, 4),
            "acc_yes": round(pca["yes"], 4),
            "acc_no": round(pca["no"], 4),
        }
    return {
        "baseline": "B1_majority",
        "attr": attr,
        "train_n": len(labels_train),
        "train_yes": n_yes_train,
        "train_no": n_no_train,
        "majority_class": majority,
        "splits": results,
    }


# ── numpy logistic regression (avoids sklearn LR DLL block on Windows) ───────

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def lr_numpy_fit(X, y, lam=1.0, lr=0.1, epochs=500, seed=42):
    """L2-regularized logistic regression via gradient descent (numpy only)."""
    rng = np.random.RandomState(seed)
    n, d = X.shape
    w = rng.randn(d) * 0.01
    b = 0.0
    y_arr = np.array(y, dtype=float)
    for _ in range(epochs):
        z = X @ w + b
        p = sigmoid(z)
        err = p - y_arr
        grad_w = (X.T @ err) / n + lam * w / n
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def lr_numpy_predict(X, w, b):
    z = X @ w + b
    p = sigmoid(z)
    return np.where(p >= 0.5, "yes", "no").tolist()


# ── B2: TF-IDF + LR (numpy) ──────────────────────────────────────────────────

def b2_baseline(train_records, val_records, test_records, attr, seed=42):
    X_train_text = [r["question"] for r in train_records]
    y_train = [1 if r["label"] == "yes" else 0 for r in train_records]

    # Fit TF-IDF on training text only
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    Xt = vec.fit_transform(X_train_text).toarray()

    # Select lambda via val balanced accuracy; never touch test here
    X_val_text = [r["question"] for r in val_records]
    y_val_str = [r["label"] for r in val_records]
    Xv = vec.transform(X_val_text).toarray()

    best_val_bal = -1
    best_lam = 1.0
    for lam in [0.01, 0.1, 1.0, 10.0]:
        w, b = lr_numpy_fit(Xt, y_train, lam=lam, seed=seed)
        y_val_pred = lr_numpy_predict(Xv, w, b)
        bal = balanced_acc(y_val_str, y_val_pred)
        if bal > best_val_bal:
            best_val_bal = bal
            best_lam = lam

    w, b = lr_numpy_fit(Xt, y_train, lam=best_lam, seed=seed)

    results = {}
    for split_name, recs in [("val", val_records), ("test", test_records)]:
        X_sp = vec.transform([r["question"] for r in recs]).toarray()
        y_true = [r["label"] for r in recs]
        y_pred = lr_numpy_predict(X_sp, w, b)
        bal = balanced_acc(y_true, y_pred)
        pca = per_class_acc(y_true, y_pred)
        results[split_name] = {
            "n": len(y_true),
            "balanced_acc": round(bal, 4),
            "acc_yes": round(pca["yes"], 4),
            "acc_no": round(pca["no"], 4),
        }

    return {
        "baseline": "B2_tfidf_lr_numpy",
        "attr": attr,
        "best_lambda": best_lam,
        "best_val_bal_acc": round(best_val_bal, 4),
        "splits": results,
    }


# ── acc_both for baselines on G1 pairs ───────────────────────────────────────

def acc_both_for_baseline(pairs_test, pred_fn):
    """
    pred_fn: callable(ecg_id, question) -> 'yes'|'no'
    Returns (rate, correct, total).
    """
    correct = 0
    total = 0
    for p in pairs_test:
        pa = pred_fn(p["ecg_a"], p["question"])
        pb = pred_fn(p["ecg_b"], p["question"])
        total += 1
        if pa == p["label_a"] and pb == p["label_b"]:
            correct += 1
    return correct / total if total else float("nan"), correct, total


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    all_results = []
    comparison_rows = []

    for attr in ATTRS:
        print(f"\n{'='*50}")
        print(f"Attribute: {attr}")
        print('='*50)

        # Load G1 pairs (used for acc_both comparison)
        g1_pairs = load_pairs(attr, "G1")
        g1_train = [p for p in g1_pairs if p["split"] == "train"]
        g1_val = [p for p in g1_pairs if p["split"] == "val"]
        g1_test = [p for p in g1_pairs if p["split"] == "test"]

        # Flatten to individual records
        train_recs = pairs_to_records(g1_train)
        val_recs = pairs_to_records(g1_val)
        test_recs = pairs_to_records(g1_test)

        # Deduplicate by ecg_id (a single ECG may appear in multiple pairs)
        def dedup(recs):
            seen = {}
            for r in recs:
                if r["ecg_id"] not in seen:
                    seen[r["ecg_id"]] = r
            return list(seen.values())

        train_u = dedup(train_recs)
        val_u = dedup(val_recs)
        test_u = dedup(test_recs)

        print(f"  Train ECGs: {len(train_u)}  Val: {len(val_u)}  Test: {len(test_u)}")

        # --- B1 ---
        b1 = b1_baseline(train_u, val_u, test_u, attr)
        all_results.append(b1)
        print(f"  B1 majority='{b1['majority_class']}' | test bal_acc={b1['splits']['test']['balanced_acc']}")

        # --- B2 ---
        b2 = b2_baseline(train_u, val_u, test_u, attr)
        all_results.append(b2)
        print(f"  B2 best_lam={b2['best_lambda']} | test bal_acc={b2['splits']['test']['balanced_acc']}")

        # --- acc_both on G1 test pairs ---
        b1_majority = b1["majority_class"]

        def b1_pred(eid, q):
            return b1_majority

        # For B2 we need to build a pred function
        vec_b2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        Xt_b2 = vec_b2.fit_transform([r["question"] for r in train_u]).toarray()
        y_train_b2 = [1 if r["label"] == "yes" else 0 for r in train_u]
        w_b2, b_b2 = lr_numpy_fit(Xt_b2, y_train_b2, lam=b2["best_lambda"], seed=42)

        def b2_pred(eid, q):
            x = vec_b2.transform([q]).toarray()
            return lr_numpy_predict(x, w_b2, b_b2)[0]

        ab_b1_rate, ab_b1_correct, ab_b1_total = acc_both_for_baseline(g1_test, b1_pred)
        ab_b2_rate, ab_b2_correct, ab_b2_total = acc_both_for_baseline(g1_test, b2_pred)

        # Q-HEART acc_both for reference (from logits cache)
        qh_preds = load_qheart_preds(LOGITS_CACHE, g1_test)
        # filter to pairs where both ECGs have predictions
        ab_qh_rate, ab_qh_correct, ab_qh_total = acc_both(g1_test, qh_preds)

        print(f"  G1 test acc_both: B1={ab_b1_rate:.3f} ({ab_b1_correct}/{ab_b1_total}) | "
              f"B2={ab_b2_rate:.3f} ({ab_b2_correct}/{ab_b2_total}) | "
              f"Q-HEART={ab_qh_rate:.3f} ({ab_qh_correct}/{ab_qh_total})")

        comparison_rows.append({
            "attr": attr,
            "g1_test_n_pairs": len(g1_test),
            "B1_bal_acc_test": b1["splits"]["test"]["balanced_acc"],
            "B2_bal_acc_test": b2["splits"]["test"]["balanced_acc"],
            "B1_acc_both_test": round(ab_b1_rate, 4) if not math.isnan(ab_b1_rate) else None,
            "B2_acc_both_test": round(ab_b2_rate, 4) if not math.isnan(ab_b2_rate) else None,
            "QHEART_acc_both_test": round(ab_qh_rate, 4) if not math.isnan(ab_qh_rate) else None,
            "B1_acc_both_n": ab_b1_total,
            "B2_acc_both_n": ab_b2_total,
            "QHEART_acc_both_n": ab_qh_total,
        })

    # Save
    out = {
        "description": "B1 (majority class) and B2 (TF-IDF+LR on question text) baselines without ECG signal.",
        "note": "B1 and B2 trained exclusively on train split. Val used only for C selection in B2.",
        "individual_results": all_results,
        "comparison_g1_test": comparison_rows,
    }
    out_path = OUT_DIR / "baselines.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Print summary table
    print("\n=== RESUMEN G1 TEST (acc_both) ===")
    print(f"{'Attr':<8} {'B1':>8} {'B2':>8} {'Q-HEART':>10}")
    print("-" * 36)
    for row in comparison_rows:
        b1v = row['B1_acc_both_test']
        b2v = row['B2_acc_both_test']
        qhv = row['QHEART_acc_both_test']
        print(f"{row['attr']:<8} {b1v:>8.3f} {b2v:>8.3f} {qhv:>10.3f}")

    print("\n=== RESUMEN G1 TEST (balanced accuracy individual) ===")
    print(f"{'Attr':<8} {'B1':>8} {'B2':>8}")
    print("-" * 26)
    for row in comparison_rows:
        print(f"{row['attr']:<8} {row['B1_bal_acc_test']:>8.3f} {row['B2_bal_acc_test']:>8.3f}")


if __name__ == "__main__":
    main()
