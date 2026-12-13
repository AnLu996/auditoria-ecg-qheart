"""
Paso 6 — Baselines sin señal ECG (B1 y B2).

B1: clasificador de clase mayoritaria (prior de entrenamiento).
B2: TF-IDF + regresión logística sobre texto de pregunta (sin señal).

Ambos se entrenan ÚNICAMENTE con la partición train y se evalúan sobre test.
No hay selección de hiperparámetros en test.

Salida: paso6_cierre/resultados/baselines.json
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report

BASE_DIR   = Path(__file__).parent.parent
PAIRS_DIR  = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RESULTS    = BASE_DIR / "resultados"
RESULTS.mkdir(parents=True, exist_ok=True)

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def load_ecg_labels(attr):
    """
    Devuelve {ecg_id: (label, split)} para los tres atributos,
    usando G3 (que tiene etiquetas individuales, no pares).
    Los ECG se toman de la partición en que aparecen en G3.
    Si un ECG aparece en varias particiones (edge case), se usa la más restrictiva.
    """
    path = PAIRS_DIR / f"pairs_G3_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    # Cada fila: {ecg_id, label, split, question_a, question_b, ...}
    ecg_split = {}
    priority = {"test": 0, "val": 1, "train": 2}
    for r in rows:
        eid = r["ecg_id"]
        s   = r["split"]
        if eid not in ecg_split or priority[s] < priority[ecg_split[eid][1]]:
            ecg_split[eid] = (r["label"], s)
    return ecg_split


def load_question_dataset(attr):
    """
    Dataset (question_text, label, split) desde G3.
    Cada fila G3 tiene question_a y question_b; se incluye cada una como
    observación independiente con la misma etiqueta del ECG.
    Usado para entrenar/evaluar B2.
    """
    path = PAIRS_DIR / f"pairs_G3_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    items = []
    for r in rows:
        for q in [r["question_a"], r["question_b"]]:
            items.append({"text": q, "label": r["label"], "split": r["split"]})
    return items


def load_g1_test_ecgs(attr):
    """ECGs únicos del test split de G1 con sus etiquetas."""
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    ecgs = {}
    for r in rows:
        if r["split"] != "test":
            continue
        ecgs[r["ecg_a"]] = r["label_a"]
        ecgs[r["ecg_b"]] = r["label_b"]
    return ecgs


# ---------------------------------------------------------------------------
# B1: clase mayoritaria
# ---------------------------------------------------------------------------

def run_b1(attr):
    ecg_split = load_ecg_labels(attr)
    train_labels = [lbl for lbl, s in ecg_split.values() if s == "train"]
    test_labels  = [(eid, lbl) for eid, (lbl, s) in ecg_split.items() if s == "test"]

    if not train_labels or not test_labels:
        return None

    counts = Counter(train_labels)
    majority = counts.most_common(1)[0][0]
    n_train  = len(train_labels)
    n_pos_train = counts.get("yes", 0)

    y_true = [lbl for _, lbl in test_labels]
    y_pred = [majority] * len(y_true)

    bacc = balanced_accuracy_score(
        [1 if y == "yes" else 0 for y in y_true],
        [1 if y == "yes" else 0 for y in y_pred],
    )
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    return {
        "attr": attr,
        "baseline": "B1_majority",
        "train_n": n_train,
        "train_pos": n_pos_train,
        "train_neg": n_train - n_pos_train,
        "majority_class": majority,
        "test_n": len(y_true),
        "balanced_accuracy": round(bacc, 4),
        "per_class": {
            "yes": {
                "precision": round(report.get("yes", {}).get("precision", 0), 4),
                "recall":    round(report.get("yes", {}).get("recall", 0), 4),
                "f1":        round(report.get("yes", {}).get("f1-score", 0), 4),
                "support":   int(report.get("yes", {}).get("support", 0)),
            },
            "no": {
                "precision": round(report.get("no", {}).get("precision", 0), 4),
                "recall":    round(report.get("no", {}).get("recall", 0), 4),
                "f1":        round(report.get("no", {}).get("f1-score", 0), 4),
                "support":   int(report.get("no", {}).get("support", 0)),
            },
        },
    }


# ---------------------------------------------------------------------------
# B2: TF-IDF + regresión logística sobre texto de pregunta
# ---------------------------------------------------------------------------

def run_b2(attr):
    items = load_question_dataset(attr)

    train = [(x["text"], x["label"]) for x in items if x["split"] == "train"]
    test  = [(x["text"], x["label"]) for x in items if x["split"] == "test"]

    if not train or not test:
        return None

    X_train = [t for t, _ in train]
    y_train = [l for _, l in train]
    X_test  = [t for t, _ in test]
    y_test  = [l for _, l in test]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
    X_tr_vec = tfidf.fit_transform(X_train)
    X_te_vec = tfidf.transform(X_test)

    # C=1 fijo, seleccionado a priori (no en función del resultado de test)
    # solver='saga' evita scipy.optimize.fmin_l_bfgs_b (bloqueado por App Control en esta máquina)
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42, solver='saga')
    clf.fit(X_tr_vec, y_train)

    y_pred = clf.predict(X_te_vec)
    bacc = balanced_accuracy_score(
        [1 if y == "yes" else 0 for y in y_test],
        [1 if y == "yes" else 0 for y in y_pred],
    )
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    n_uniq_train = len(set(X_train))
    n_uniq_test  = len(set(X_test))

    return {
        "attr": attr,
        "baseline": "B2_tfidf_question",
        "train_n_obs": len(train),
        "train_n_unique_questions": n_uniq_train,
        "test_n_obs": len(test),
        "test_n_unique_questions": n_uniq_test,
        "balanced_accuracy": round(bacc, 4),
        "note": (
            "Si n_unique_questions es pequeño, B2 aprende por clase mayoritaria "
            "por plantilla. Ver per_class para confirmar."
        ),
        "per_class": {
            "yes": {
                "precision": round(report.get("yes", {}).get("precision", 0), 4),
                "recall":    round(report.get("yes", {}).get("recall", 0), 4),
                "f1":        round(report.get("yes", {}).get("f1-score", 0), 4),
                "support":   int(report.get("yes", {}).get("support", 0)),
            },
            "no": {
                "precision": round(report.get("no", {}).get("precision", 0), 4),
                "recall":    round(report.get("no", {}).get("recall", 0), 4),
                "f1":        round(report.get("no", {}).get("f1-score", 0), 4),
                "support":   int(report.get("no", {}).get("support", 0)),
            },
        },
    }


# ---------------------------------------------------------------------------
# B1 sobre G1 test (mismo conjunto que el modelo)
# ---------------------------------------------------------------------------

def run_b1_g1(attr):
    """
    B1 evaluado sobre los ECGs únicos del test de G1 (mismo conjunto que las
    métricas conductuales del modelo). Entrena con todo el split train de G3.
    """
    ecg_split   = load_ecg_labels(attr)
    train_labels = [lbl for lbl, s in ecg_split.values() if s == "train"]
    g1_test     = load_g1_test_ecgs(attr)

    if not train_labels or not g1_test:
        return None

    counts   = Counter(train_labels)
    majority = counts.most_common(1)[0][0]

    y_true = list(g1_test.values())
    y_pred = [majority] * len(y_true)

    bacc = balanced_accuracy_score(
        [1 if y == "yes" else 0 for y in y_true],
        [1 if y == "yes" else 0 for y in y_pred],
    )
    return {
        "attr":     attr,
        "baseline": "B1_majority_on_G1test",
        "majority_class": majority,
        "train_n":  len(train_labels),
        "g1_test_unique_ecgs": len(g1_test),
        "balanced_accuracy": round(bacc, 4),
        "note": (
            "G1 test contiene ECGs con la misma pregunta estándar, así que B2 "
            "no aporta varianza adicional sobre B1 en este subconjunto."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_results = []

    for attr in ATTRIBUTES:
        print(f"\n--- {attr} ---")

        r_b1 = run_b1(attr)
        if r_b1:
            all_results.append(r_b1)
            print(f"  B1  balanced_acc={r_b1['balanced_accuracy']:.4f}  "
                  f"majority={r_b1['majority_class']}  "
                  f"train_pos/neg={r_b1['train_pos']}/{r_b1['train_neg']}")

        r_b2 = run_b2(attr)
        if r_b2:
            all_results.append(r_b2)
            print(f"  B2  balanced_acc={r_b2['balanced_accuracy']:.4f}  "
                  f"unique_q_train={r_b2['train_n_unique_questions']}  "
                  f"unique_q_test={r_b2['test_n_unique_questions']}")

        r_b1g1 = run_b1_g1(attr)
        if r_b1g1:
            all_results.append(r_b1g1)
            print(f"  B1@G1test  balanced_acc={r_b1g1['balanced_accuracy']:.4f}  "
                  f"ecgs={r_b1g1['g1_test_unique_ecgs']}")

    out_path = RESULTS / "baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado: {out_path}")


if __name__ == "__main__":
    main()
