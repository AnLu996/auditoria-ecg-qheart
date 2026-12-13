"""
Paso 4 — Script 02: Continua extraccion si quedan muestras,
luego entrena probes lineales con PyTorch (sin sklearn/scipy).

Uso:
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/02_probes_torch.py
    python scripts/02_probes_torch.py --probes-only   # solo probes con cache actual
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
import torch.nn as nn
import torch.optim as optim

BASE_DIR    = Path(__file__).parent.parent
PAIRS_DIR   = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs"
RECORDS_DIR = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
RESULTS_DIR = BASE_DIR / "resultados"

ACTS_PATH   = RESULTS_DIR / "activations.npz"
LABELS_PATH = RESULTS_DIR / "labels.json"
PROBES_PATH = RESULTS_DIR / "probe_results.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
CHECKPOINT_EVERY = 50

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}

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
    from transformers import AutoModel, AutoTokenizer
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
    return t.flatten().numpy()


def register_hooks(model):
    captures = {}
    handles  = []

    def make_hook(key):
        def hook(module, inp, out):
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
    import wfdb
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
# Etiquetas desde G1
# ---------------------------------------------------------------------------

def collect_labels():
    labels = {attr: {} for attr in ATTRIBUTES}
    for attr in ATTRIBUTES:
        path = PAIRS_DIR / f"pairs_G1_{attr}.json"
        with open(path, encoding="utf-8") as f:
            pairs = json.load(f)
        for p in pairs:
            for eid, lbl in [(p["ecg_a"], p["label_a"]), (p["ecg_b"], p["label_b"])]:
                if eid in labels[attr] and labels[attr][eid]["label"] != lbl:
                    del labels[attr][eid]
                    continue
                labels[attr][eid] = {"label": lbl, "split": p["split"]}
    return labels


# ---------------------------------------------------------------------------
# Extraccion
# ---------------------------------------------------------------------------

def _save_cache(acts_dict, sample_meta):
    arrays = {}
    for k, lst in acts_dict.items():
        valid = [v for v in lst if v is not None]
        if valid:
            arrays[k] = np.stack(valid)
    np.savez_compressed(str(ACTS_PATH), **arrays)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_meta, f)


def extract_all(model, tokenizer, device, labels_per_attr):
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

    pending = []
    for attr in ATTRIBUTES:
        for eid, info in labels_per_attr[attr].items():
            if (eid, attr) not in already:
                pending.append((eid, attr, info["label"], info["split"]))

    print(f"  Muestras pendientes: {len(pending):,}")
    if not pending:
        return acts_dict, sample_meta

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
            question = ATTR_QUESTIONS[attr]
            inputs = tokenizer(question, return_tensors="pt").to(device)

            with torch.no_grad():
                try:
                    model(input_ids=inputs["input_ids"],
                          attention_mask=inputs["attention_mask"],
                          ecg=ecg_t)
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
    print(f"\r  {len(sample_meta):,} muestras extraidas en {time.time()-t0:.0f}s" + " " * 20)
    return acts_dict, sample_meta


# ---------------------------------------------------------------------------
# Probes con PyTorch (sin sklearn/scipy)
# ---------------------------------------------------------------------------

class LogisticProbe(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


def normalize(X_tr, X_va, X_te):
    mu  = X_tr.mean(0, keepdim=True)
    std = X_tr.std(0, keepdim=True) + 1e-8
    return (X_tr - mu) / std, (X_va - mu) / std if X_va is not None else None, \
           (X_te - mu) / std if X_te is not None else None


def roc_auc_torch(y_true, y_score):
    """AUC-ROC via trapezoidal rule, pure PyTorch/numpy."""
    order = torch.argsort(y_score, descending=True)
    y_sorted = y_true[order].float()
    n_pos = y_sorted.sum().item()
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    tp = torch.cumsum(y_sorted, dim=0)
    fp = torch.cumsum(1 - y_sorted, dim=0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    # Prepend (0,0)
    tpr = torch.cat([torch.tensor([0.0]), tpr])
    fpr = torch.cat([torch.tensor([0.0]), fpr])
    auc = torch.trapezoid(tpr, fpr).item()
    return abs(auc)


def train_probe_torch(X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=300, lr=0.01, wd=1e-4):
    in_dim = X_tr.shape[1]
    probe  = LogisticProbe(in_dim)
    opt    = optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    bce    = nn.BCEWithLogitsLoss()

    best_va_auc = -1
    best_state  = None

    for ep in range(epochs):
        probe.train()
        opt.zero_grad()
        logits = probe(X_tr)
        loss   = bce(logits, y_tr)
        loss.backward()
        opt.step()

        if ep % 50 == 49 and X_va is not None and len(y_va) > 0:
            probe.eval()
            with torch.no_grad():
                va_logits = probe(X_va)
                va_scores = torch.sigmoid(va_logits)
                va_auc    = roc_auc_torch(y_va, va_scores)
            if va_auc is not None and va_auc > best_va_auc:
                best_va_auc = va_auc
                best_state  = {k: v.clone() for k, v in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict(best_state)

    probe.eval()
    metrics = {}
    for split_name, Xs, ys in [("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)]:
        if Xs is None or ys is None or len(ys) == 0:
            continue
        with torch.no_grad():
            logits = probe(Xs)
            preds  = (logits > 0).float()
            acc    = (preds == ys).float().mean().item()
            scores = torch.sigmoid(logits)
            auc    = roc_auc_torch(ys, scores)
        metrics[split_name] = {
            "n":   len(ys),
            "acc": round(acc, 4),
            "auc": round(auc, 4) if auc is not None else None,
        }
    return metrics


def train_probes(acts_path, labels_path):
    print("  Cargando activaciones...")
    saved = np.load(str(acts_path))
    with open(labels_path) as f:
        sample_meta = json.load(f)

    results = {}

    for attr in ATTRIBUTES:
        results[attr] = {}
        idx    = [i for i, m in enumerate(sample_meta) if m["attr"] == attr]
        splits = {s: [i for i in idx if sample_meta[i]["split"] == s]
                  for s in ["train", "val", "test"]}
        y = {s: torch.tensor([1.0 if sample_meta[i]["label"] == "yes" else 0.0
                               for i in splits[s]])
             for s in ["train", "val", "test"]}

        print(f"\n  {attr}: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

        for hook_name in HOOK_POINTS:
            if hook_name not in saved.files:
                continue
            X_full = torch.tensor(saved[hook_name], dtype=torch.float32)

            X = {s: X_full[splits[s]] for s in ["train", "val", "test"]}
            if len(X["train"]) < 10:
                continue

            X_tr_n, X_va_n, X_te_n = normalize(
                X["train"],
                X["val"]  if len(X["val"])  > 0 else None,
                X["test"] if len(X["test"]) > 0 else None,
            )

            m = train_probe_torch(
                X_tr_n, y["train"],
                X_va_n, y["val"]  if len(y["val"])  > 0 else None,
                X_te_n, y["test"] if len(y["test"]) > 0 else None,
            )
            results[attr][hook_name] = m
            va_auc = m.get("val", {}).get("auc", 0) or 0
            te_auc = m.get("test", {}).get("auc", 0) or 0
            print(f"    {hook_name:<16}  val_AUC={va_auc:.3f}  test_AUC={te_auc:.3f}")

    return results


def print_summary(results):
    print("\n" + "=" * 72)
    print("  PASO 4 — PROBES LINEALES (PyTorch)")
    print("=" * 72)
    for attr in ATTRIBUTES:
        print(f"\n--- {attr} ---")
        rows = []
        for hook_name, m in results[attr].items():
            va  = m.get("val",  {}).get("auc") or 0
            te  = m.get("test", {}).get("auc") or 0
            acc = m.get("val",  {}).get("acc") or 0
            rows.append((va, hook_name, acc, va, te))
        rows.sort(reverse=True)
        print(f"  {'Hook':<16} {'val_acc':>8} {'val_AUC':>8} {'test_AUC':>9}")
        print("  " + "-" * 44)
        for _, hk, vacc, vauc, tauc in rows:
            print(f"  {hk:<16} {vacc:>8.3f} {vauc:>8.3f} {tauc:>9.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probes-only", action="store_true",
                        help="Solo entrena probes con cache actual, sin extraccion")
    args = parser.parse_args()

    print("=" * 72)
    print("  PASO 4 — EXTRACCION + PROBES (PyTorch backend)")
    print("=" * 72)

    if not args.probes_only:
        labels_per_attr = collect_labels()
        all_ecg_ids = set()
        for attr in ATTRIBUTES:
            all_ecg_ids.update(labels_per_attr[attr].keys())
        print(f"  ECGs totales con etiqueta: {len(all_ecg_ids):,}")

        # Verificar si quedan pendientes
        sample_meta_tmp = []
        if LABELS_PATH.exists():
            with open(LABELS_PATH) as f:
                sample_meta_tmp = json.load(f)
        already = {(m["ecg_id"], m["attr"]) for m in sample_meta_tmp}
        pending_count = sum(
            1 for attr in ATTRIBUTES
            for eid in labels_per_attr[attr]
            if (eid, attr) not in already
        )
        print(f"  Muestras pendientes: {pending_count:,}")

        if pending_count > 0:
            print("\n  Cargando modelo para extraccion...")
            model, tokenizer, device = load_model()
            print("\n  Extrayendo activaciones faltantes...")
            extract_all(model, tokenizer, device, labels_per_attr)
            del model
            torch.cuda.empty_cache()
        else:
            print("  Cache completo. Saltando extraccion.")

    # Entrenar probes
    print("\n  Entrenando probes lineales (PyTorch)...")
    results = train_probes(ACTS_PATH, LABELS_PATH)
    print_summary(results)

    with open(PROBES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Resultados guardados: {PROBES_PATH}")


if __name__ == "__main__":
    main()
