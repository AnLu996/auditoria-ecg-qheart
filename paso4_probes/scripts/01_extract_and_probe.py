"""
Paso 4 — Script 01: Extrae activaciones de Q-HEART y entrena probes lineales.

Para cada ECG con etiqueta (de pares G1), hace un forward pass y captura
activaciones en 11 puntos de la red. Luego entrena regresores logísticos
(probes) por (atributo x capa) y evalua en val/test.

Uso:
    $env:HF_TOKEN = "hf_..."
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/01_extract_and_probe.py

Flags:
    --dry-run    Solo muestra cuantos ECGs hay, sin inferencia.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import wfdb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

BASE_DIR    = Path(__file__).parent.parent
PAIRS_DIR   = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs"
RECORDS_DIR = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
RESULTS_DIR = BASE_DIR / "resultados"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ACTS_PATH    = RESULTS_DIR / "activations.npz"
LABELS_PATH  = RESULTS_DIR / "labels.json"
PROBES_PATH  = RESULTS_DIR / "probe_results.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
CHECKPOINT_EVERY = 50

# Preguntas fijas por atributo (una sola, para estandarizar)
ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}

# Hook points y sus estrategias de pooling
HOOK_POINTS = {
    "ecg_conv":      ("model.ecg_encoder.ecg_encoder.feature_extractor", "mean_last"),
    "ecg_enc_full":  ("model.ecg_encoder.ecg_encoder.encoder",           "mean_last"),
    "ecg_enc_L0":    ("model.ecg_encoder.ecg_encoder.encoder.layers.0",  "mean_first"),
    "ecg_enc_L6":    ("model.ecg_encoder.ecg_encoder.encoder.layers.6",  "mean_first"),
    "ecg_enc_L11":   ("model.ecg_encoder.ecg_encoder.encoder.layers.11", "mean_first"),
    "ecg_proj":      ("model.ecg_projection_layer",                       "mean_last"),
    "postconv":      ("model.postconv",                                   "mean_last"),
    "postlinear":    ("model.postlinear",                                 "mean_last"),
    "llm_L0":        ("model.llm.base_model.model.model.layers.0",        "last_tok"),
    "llm_L7":        ("model.llm.base_model.model.model.layers.7",        "last_tok"),
    "llm_L15":       ("model.llm.base_model.model.model.layers.15",       "last_tok"),
}


# ---------------------------------------------------------------------------
# Modelo y hooks
# ---------------------------------------------------------------------------

def load_model():
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16
    )
    print(f"  Modelo cargado en {time.time()-t0:.1f}s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.cuda()
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"  VRAM: {vram:.2f} GB")
    model.eval()
    return model, tokenizer, device


def pool_activation(tensor, strategy):
    """Convierte un tensor de activacion en vector 1-D float32."""
    # CPU primero para evitar crear un tensor float32 intermedio en VRAM
    t = tensor.detach().cpu().float()
    if t.dim() == 3 and t.shape[0] == 1:
        t = t.squeeze(0)
    elif t.dim() == 3:
        t = t.squeeze(1)

    if strategy in ("mean_last", "mean_first"):
        if t.dim() == 2:
            return t.mean(0).numpy()
        return t.flatten().numpy()
    elif strategy == "last_tok":
        if t.dim() == 2:
            return t[-1].numpy()
        return t.flatten().numpy()
    else:
        return t.flatten().numpy()


def register_hooks(model):
    captures = {}
    handles  = []

    def make_hook(key):
        def hook(module, inp, out):
            # out puede ser tuple (hidden, ...) o tensor
            if isinstance(out, tuple):
                captures[key] = out[0]
            else:
                captures[key] = out
        return hook

    for hook_name, (module_path, _) in HOOK_POINTS.items():
        module = model
        for part in module_path.split("."):
            module = getattr(module, part)
        h = module.register_forward_hook(make_hook(hook_name))
        handles.append(h)

    return captures, handles


# ---------------------------------------------------------------------------
# ECG
# ---------------------------------------------------------------------------

def load_ecg(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    signal = record.p_signal.T.astype(np.float32)
    if signal.shape[1] > 5000:
        signal = signal[:, :5000]
    elif signal.shape[1] < 5000:
        signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
    mean = signal.mean(axis=1, keepdims=True)
    std  = signal.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((signal - mean) / std, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Recolectar etiquetas desde G1
# ---------------------------------------------------------------------------

def collect_labels():
    """
    Devuelve {attr: {ecg_id: {"label": "yes"/"no", "split": "train"/"val"/"test"}}}
    """
    labels = {attr: {} for attr in ATTRIBUTES}
    for attr in ATTRIBUTES:
        path = PAIRS_DIR / f"pairs_G1_{attr}.json"
        with open(path, encoding="utf-8") as f:
            pairs = json.load(f)
        for p in pairs:
            for eid, lbl in [(p["ecg_a"], p["label_a"]), (p["ecg_b"], p["label_b"])]:
                # Si el mismo ECG aparece con distinta label en distintos pares: inconsistente, omitir
                if eid in labels[attr] and labels[attr][eid]["label"] != lbl:
                    del labels[attr][eid]
                    continue
                labels[attr][eid] = {"label": lbl, "split": p["split"]}
    return labels


# ---------------------------------------------------------------------------
# Extraccion de activaciones
# ---------------------------------------------------------------------------

def extract_all(model, tokenizer, device, all_ecg_ids, attr_questions, labels_per_attr):
    """
    Para cada (ecg_id, attr), hace un forward y guarda activaciones.
    Retorna: {hook_name: np.array shape (n_samples, dim)}
             y list de (ecg_id, attr, label, split) en el mismo orden.
    """
    # Cargar cache previa si existe
    sample_meta = []
    acts_dict   = {k: [] for k in HOOK_POINTS}

    if ACTS_PATH.exists() and LABELS_PATH.exists():
        print("  Cargando activaciones previas...")
        saved = np.load(ACTS_PATH)
        with open(LABELS_PATH) as f:
            sample_meta = json.load(f)
        for k in HOOK_POINTS:
            if k in saved:
                acts_dict[k] = list(saved[k])
        print(f"  {len(sample_meta)} muestras en cache.")

    already = {(m["ecg_id"], m["attr"]) for m in sample_meta}

    # Construir lista de pendientes: (ecg_id, attr)
    pending = []
    for attr in ATTRIBUTES:
        for eid, info in labels_per_attr[attr].items():
            if (eid, attr) not in already:
                pending.append((eid, attr, info["label"], info["split"]))

    print(f"  Muestras pendientes: {len(pending):,}")
    if not pending:
        return acts_dict, sample_meta

    # Agrupar por ecg_id para cargar cada ECG una sola vez
    # (un ECG puede aparecer hasta 3 veces en pending, una por atributo)
    from collections import defaultdict
    pending_by_ecg = defaultdict(list)
    for eid, attr, lbl, split in pending:
        pending_by_ecg[eid].append((attr, lbl, split))
    ecg_order = sorted(pending_by_ecg.keys())

    captures, handles = register_hooks(model)

    t0 = time.time()
    done = 0

    for eid in ecg_order:
        try:
            ecg = load_ecg(eid)
        except Exception as e:
            print(f"\n  SKIP ECG {eid}: {e}")
            done += len(pending_by_ecg[eid])
            continue

        ecg_t = ecg.unsqueeze(0).to(device)

        for attr, lbl, split in pending_by_ecg[eid]:
            question = attr_questions[attr]
            inputs = tokenizer(question, return_tensors="pt").to(device)

            with torch.no_grad():
                try:
                    model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        ecg=ecg_t,
                    )
                except Exception as e:
                    print(f"\n  SKIP forward {eid}/{attr}: {e}")
                    done += 1
                    continue

            for hook_name, (_, strategy) in HOOK_POINTS.items():
                if hook_name in captures:
                    vec = pool_activation(captures[hook_name], strategy)
                    acts_dict[hook_name].append(vec)
                else:
                    acts_dict[hook_name].append(None)

            sample_meta.append({"ecg_id": eid, "attr": attr, "label": lbl, "split": split})
            done += 1

            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta  = (len(pending) - done) / rate if rate > 0 else 0
            print(f"\r  {done:,}/{len(pending):,}  {rate:.1f}/s  ETA {eta:.0f}s",
                  end="", flush=True)

            if done % CHECKPOINT_EVERY == 0:
                _save_cache(acts_dict, sample_meta)

    for h in handles:
        h.remove()

    _save_cache(acts_dict, sample_meta)
    elapsed = time.time() - t0
    print(f"\r  {len(sample_meta):,} muestras extraidas en {elapsed:.0f}s" + " " * 20)
    return acts_dict, sample_meta


def _save_cache(acts_dict, sample_meta):
    arrays = {}
    for k, lst in acts_dict.items():
        valid = [v for v in lst if v is not None]
        if valid:
            arrays[k] = np.stack(valid)
    np.savez_compressed(str(ACTS_PATH), **arrays)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_meta, f)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

def train_probes(acts_dict, sample_meta):
    results = {}

    for attr in ATTRIBUTES:
        results[attr] = {}
        # Filtrar muestras de este atributo
        idx    = [i for i, m in enumerate(sample_meta) if m["attr"] == attr]
        splits = {s: [i for i in idx if sample_meta[i]["split"] == s]
                  for s in ["train", "val", "test"]}

        y = {s: np.array([1 if sample_meta[i]["label"] == "yes" else 0
                          for i in splits[s]])
             for s in ["train", "val", "test"]}

        for hook_name in HOOK_POINTS:
            if hook_name not in acts_dict or not acts_dict[hook_name]:
                continue
            # acts_dict[hook_name] es lista de arrays; reconstruir por índice
            X_full = acts_dict[hook_name]
            if isinstance(X_full, list):
                X_full = np.stack(X_full)

            X = {s: X_full[splits[s]] for s in ["train", "val", "test"]}

            if len(X["train"]) < 10:
                continue

            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X["train"])
            Xva = scaler.transform(X["val"])  if len(X["val"])  > 0 else None
            Xte = scaler.transform(X["test"]) if len(X["test"]) > 0 else None

            clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
            try:
                clf.fit(Xtr, y["train"])
            except Exception as e:
                continue

            m = {}
            for split_name, Xs, ys in [("train", Xtr, y["train"]),
                                         ("val",   Xva, y["val"]),
                                         ("test",  Xte, y["test"])]:
                if Xs is None or len(ys) == 0:
                    continue
                acc = clf.score(Xs, ys)
                try:
                    auc = roc_auc_score(ys, clf.predict_proba(Xs)[:, 1])
                except Exception:
                    auc = None
                m[split_name] = {
                    "n":   len(ys),
                    "acc": round(acc, 4),
                    "auc": round(auc, 4) if auc is not None else None,
                }

            results[attr][hook_name] = m

    return results


def print_probe_results(results):
    print("\n" + "=" * 72)
    print("  PASO 4 — PROBES LINEALES (AUC en val)")
    print("=" * 72)
    for attr in ATTRIBUTES:
        print(f"\n--- {attr} ---")
        rows = []
        for hook_name, m in results[attr].items():
            val_auc = m.get("val", {}).get("auc")
            val_acc = m.get("val", {}).get("acc")
            test_auc = m.get("test", {}).get("auc")
            rows.append((val_auc or 0, hook_name, val_acc, val_auc, test_auc))
        rows.sort(reverse=True)
        print(f"  {'Hook':<16} {'val_acc':>8} {'val_AUC':>8} {'test_AUC':>9}")
        print("  " + "-" * 44)
        for _, hk, vacc, vauc, tauc in rows:
            print(f"  {hk:<16} {vacc or 0:>8.3f} {vauc or 0:>8.3f} {tauc or 0:>9.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=" * 72)
    print("  PASO 4 — EXTRACCION DE ACTIVACIONES + PROBES LINEALES")
    print("=" * 72)

    labels_per_attr = collect_labels()
    all_ecg_ids = set()
    for attr in ATTRIBUTES:
        all_ecg_ids.update(labels_per_attr[attr].keys())

    print(f"  ECGs únicos con etiqueta: {len(all_ecg_ids):,}")
    for attr in ATTRIBUTES:
        d = labels_per_attr[attr]
        pos = sum(1 for v in d.values() if v["label"] == "yes")
        neg = len(d) - pos
        tr  = sum(1 for v in d.values() if v["split"] == "train")
        va  = sum(1 for v in d.values() if v["split"] == "val")
        te  = sum(1 for v in d.values() if v["split"] == "test")
        print(f"  {attr}: {len(d):,} (pos={pos}, neg={neg}) | train={tr} val={va} test={te}")

    n_total = sum(len(labels_per_attr[a]) for a in ATTRIBUTES)
    est_min = n_total * 0.5 / 60
    print(f"\n  Total (ecg,attr) a extraer: {n_total:,}  (~{est_min:.0f} min en GPU)")

    if args.dry_run:
        print("\n  [dry-run] No se ejecuta extraccion.")
        return

    print("\n  Cargando modelo...")
    model, tokenizer, device = load_model()

    print("\n  Extrayendo activaciones...")
    acts_dict, sample_meta = extract_all(
        model, tokenizer, device, all_ecg_ids, ATTR_QUESTIONS, labels_per_attr
    )

    print(f"  Total muestras: {len(sample_meta):,}")

    # Reconstruir acts_dict como numpy arrays
    if ACTS_PATH.exists():
        saved = np.load(ACTS_PATH)
        acts_dict_np = {k: saved[k] for k in saved.files}
    else:
        acts_dict_np = {}
        for k, lst in acts_dict.items():
            valid = [v for v in lst if v is not None]
            if valid:
                acts_dict_np[k] = np.stack(valid)

    # Verificar dims
    print("\n  Dimensiones de activaciones:")
    for k, arr in acts_dict_np.items():
        print(f"    {k:<16}: {arr.shape}")

    print("\n  Entrenando probes lineales...")
    results = train_probes(acts_dict_np, sample_meta)
    print_probe_results(results)

    with open(PROBES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Resultados: {PROBES_PATH}")


if __name__ == "__main__":
    main()
