"""
Paso 3 — Script 01: Inferencia Q-HEART sobre todos los pares ECG-QA.

Recolecta todos los (ecg_id, question) unicos de G1/G2/G3,
ejecuta Q-HEART (forward pass, sin generate) para logits Yes/No,
y computa metricas de accuracy y consistencia por grupo y atributo.

Uso:
    $env:HF_TOKEN = "hf_..."
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/01_run_inference.py

Flags:
    --only-g1g2    Solo G1 y G2 (rapido, ~30 min). G3 excluido.
    --dry-run      Solo muestra cuantas inferences hay, no ejecuta.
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
from transformers import AutoModel, AutoTokenizer

BASE_DIR    = Path(__file__).parent.parent
PAIRS_DIR   = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs"
RECORDS_DIR = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
RESULTS_DIR = BASE_DIR / "resultados"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH   = RESULTS_DIR / "logits_cache.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
CHECKPOINT_EVERY_ECGS = 100   # guarda cache cada N ECGs procesados


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

def load_model():
    token = os.environ.get("HF_TOKEN") or None
    if not token:
        print("ADVERTENCIA: HF_TOKEN no configurado. Puede fallar si Llama no esta en cache.")

    print("  Cargando tokenizador (Llama-3.2-1B-Instruct)...")
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )

    print(f"  Cargando Q-HEART desde {QHEART_DIR} ...")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16
    )
    print(f"  Cargado en {time.time()-t0:.1f}s")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.cuda()
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"  Movido a CUDA. VRAM: {vram:.2f} GB")
    model.eval()
    return model, tokenizer, device


def get_yes_no_ids(tokenizer):
    def _first(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return ids[0] if ids else None
    return _first("yes"), _first("Yes"), _first("no"), _first("No")


# ---------------------------------------------------------------------------
# ECG
# ---------------------------------------------------------------------------

def load_ecg(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    signal = record.p_signal.T.astype(np.float32)   # (12, N)
    # Ajustar a exactamente 5000 muestras
    if signal.shape[1] > 5000:
        signal = signal[:, :5000]
    elif signal.shape[1] < 5000:
        signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
    # Z-score por derivacion (igual que paso1)
    mean = signal.mean(axis=1, keepdims=True)
    std  = signal.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((signal - mean) / std, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Inferencia
# ---------------------------------------------------------------------------

def infer(model, tokenizer, ecg_tensor, question, device,
          yes_lc, yes_uc, no_lc, no_uc):
    inputs = tokenizer(question, return_tensors="pt").to(device)
    ecg = ecg_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg,
        )
    logits = out.logits[0, -1, :]
    y = max(logits[yes_lc].item() if yes_lc is not None else -999,
            logits[yes_uc].item() if yes_uc is not None else -999)
    n = max(logits[no_lc].item()  if no_lc  is not None else -999,
            logits[no_uc].item()  if no_uc  is not None else -999)
    return round(y, 4), round(n, 4)


# ---------------------------------------------------------------------------
# Pares
# ---------------------------------------------------------------------------

def load_all_pairs(only_g1g2=False):
    groups = ["G1", "G2"] if only_g1g2 else ["G1", "G2", "G3"]
    pairs = {}
    for attr in ATTRIBUTES:
        pairs[attr] = {}
        for group in groups:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            with open(path, encoding="utf-8") as f:
                pairs[attr][group] = json.load(f)
    return pairs


def collect_pending(pairs, cache):
    """
    Devuelve {ecg_id: set(questions)} para todos los (ecg_id, question)
    que aun no estan en cache.
    """
    pending_map = defaultdict(set)
    for attr, groups in pairs.items():
        for group, pair_list in groups.items():
            for p in pair_list:
                if group in ("G1", "G2"):
                    for ecg_id, q in [(p["ecg_a"], p["question"]),
                                       (p["ecg_b"], p["question"])]:
                        if _ck(ecg_id, q) not in cache:
                            pending_map[ecg_id].add(q)
                else:  # G3
                    for q in [p["question_a"], p["question_b"]]:
                        if _ck(p["ecg_id"], q) not in cache:
                            pending_map[p["ecg_id"]].add(q)
    return pending_map


def _ck(ecg_id, question):
    return f"{ecg_id}|||{question}"


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def compute_metrics(pairs, cache):
    metrics = {}
    for attr in ATTRIBUTES:
        metrics[attr] = {}
        for group, pair_list in pairs[attr].items():
            m = {"total": len(pair_list), "evaluated": 0, "skipped": 0}

            if group == "G1":
                correct_both = correct_a = correct_b = 0
                for p in pair_list:
                    ka, kb = _ck(p["ecg_a"], p["question"]), _ck(p["ecg_b"], p["question"])
                    if ka not in cache or kb not in cache:
                        m["skipped"] += 1
                        continue
                    ca, cb = cache[ka], cache[kb]
                    if ca.get("yes") is None or cb.get("yes") is None:
                        m["skipped"] += 1
                        continue
                    m["evaluated"] += 1
                    pred_a = "yes" if ca["yes"] > ca["no"] else "no"
                    pred_b = "yes" if cb["yes"] > cb["no"] else "no"
                    ok_a = (pred_a == p["label_a"])
                    ok_b = (pred_b == p["label_b"])
                    if ok_a: correct_a += 1
                    if ok_b: correct_b += 1
                    if ok_a and ok_b: correct_both += 1
                n = m["evaluated"] or 1
                m["accuracy_both"]    = round(correct_both / n, 4)
                m["accuracy_pos_ecg"] = round(correct_b / n, 4)
                m["accuracy_neg_ecg"] = round(correct_a / n, 4)

            elif group == "G2":
                consistent = both_yes = both_no = 0
                for p in pair_list:
                    ka, kb = _ck(p["ecg_a"], p["question"]), _ck(p["ecg_b"], p["question"])
                    if ka not in cache or kb not in cache:
                        m["skipped"] += 1
                        continue
                    ca, cb = cache[ka], cache[kb]
                    if ca.get("yes") is None or cb.get("yes") is None:
                        m["skipped"] += 1
                        continue
                    m["evaluated"] += 1
                    pred_a = "yes" if ca["yes"] > ca["no"] else "no"
                    pred_b = "yes" if cb["yes"] > cb["no"] else "no"
                    if pred_a == pred_b:
                        consistent += 1
                        if pred_a == "yes": both_yes += 1
                        else:               both_no  += 1
                n = m["evaluated"] or 1
                m["consistency"] = round(consistent / n, 4)
                m["both_yes"] = both_yes
                m["both_no"]  = both_no

            else:  # G3
                consistent = 0
                for p in pair_list:
                    ka = _ck(p["ecg_id"], p["question_a"])
                    kb = _ck(p["ecg_id"], p["question_b"])
                    if ka not in cache or kb not in cache:
                        m["skipped"] += 1
                        continue
                    ca, cb = cache[ka], cache[kb]
                    if ca.get("yes") is None or cb.get("yes") is None:
                        m["skipped"] += 1
                        continue
                    m["evaluated"] += 1
                    pred_a = "yes" if ca["yes"] > ca["no"] else "no"
                    pred_b = "yes" if cb["yes"] > cb["no"] else "no"
                    if pred_a == pred_b:
                        consistent += 1
                n = m["evaluated"] or 1
                m["consistency"] = round(consistent / n, 4)

            metrics[attr][group] = m
    return metrics


def print_metrics(metrics):
    print("\n" + "=" * 70)
    print("  METRICAS Q-HEART POR GRUPO / ATRIBUTO")
    print("=" * 70)
    for attr in ATTRIBUTES:
        print(f"\n--- {attr} ---")
        for group in ["G1", "G2", "G3"]:
            if group not in metrics[attr]:
                continue
            m = metrics[attr][group]
            ev = m["evaluated"]
            tot = m["total"]
            if group == "G1":
                print(f"  G1 (opuestos)    "
                      f"acc_ambas={m['accuracy_both']*100:5.1f}%  "
                      f"acc_pos={m['accuracy_pos_ecg']*100:5.1f}%  "
                      f"acc_neg={m['accuracy_neg_ecg']*100:5.1f}%  "
                      f"({ev}/{tot})")
            elif group == "G2":
                print(f"  G2 (equiv.)      "
                      f"consistencia={m['consistency']*100:5.1f}%  "
                      f"({ev}/{tot})")
            else:
                print(f"  G3 (parafrasis)  "
                      f"consistencia={m['consistency']*100:5.1f}%  "
                      f"({ev}/{tot})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-g1g2", action="store_true",
                        help="Inferir solo G1 y G2 (~30 min). G3 requiere ~3h.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo contar inferences pendientes, no ejecutar.")
    args = parser.parse_args()

    print("=" * 70)
    print("  PASO 3 — INFERENCIA Q-HEART (logits Yes/No)")
    print("=" * 70)
    if args.only_g1g2:
        print("  Modo: solo G1 + G2")

    # Cargar cache existente
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        print(f"  Cache previa: {len(cache):,} entradas.")

    # Cargar pares
    print("  Cargando pares JSON...")
    pairs = load_all_pairs(only_g1g2=args.only_g1g2)

    # Colectar pendientes agrupados por ECG
    print("  Identificando inferences pendientes...")
    pending_map = collect_pending(pairs, cache)

    n_ecgs   = len(pending_map)
    n_infers = sum(len(qs) for qs in pending_map.values())
    already  = sum(1 for v in cache.values() if v.get("yes") is not None)

    print(f"\n  Inferences en cache (OK): {already:,}")
    print(f"  ECGs pendientes:          {n_ecgs:,}")
    print(f"  Inferences pendientes:    {n_infers:,}")
    if n_infers > 0:
        est_min = n_infers * 0.12 / 60
        print(f"  Tiempo estimado (GPU):   ~{est_min:.0f} min (~{est_min/60:.1f}h)")

    if args.dry_run or n_infers == 0:
        if n_infers == 0:
            print("\n  Todo ya inferido.")
        else:
            print("\n  [dry-run] No se ejecuta inferencia.")
        # Calcular metricas con lo que hay
        metrics = compute_metrics(pairs, cache)
        print_metrics(metrics)
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n  Metricas: {METRICS_PATH}")
        return

    # Cargar modelo
    print("\n  Iniciando carga del modelo...")
    model, tokenizer, device = load_model()
    yes_lc, yes_uc, no_lc, no_uc = get_yes_no_ids(tokenizer)
    print(f"  Token IDs -> yes=({yes_lc},{yes_uc})  no=({no_lc},{no_uc})")

    # Inferencia por ECG
    t0 = time.time()
    n_ok   = 0
    n_fail = 0
    ecg_done = 0

    ecg_ids_ordered = sorted(pending_map.keys())

    for ecg_id in ecg_ids_ordered:
        questions = pending_map[ecg_id]
        try:
            ecg = load_ecg(ecg_id)
        except Exception as e:
            for q in questions:
                cache[_ck(ecg_id, q)] = {"yes": None, "no": None, "error": f"ecg_load:{str(e)[:80]}"}
            n_fail += len(questions)
            ecg_done += 1
            continue

        for q in questions:
            try:
                y, n = infer(model, tokenizer, ecg, q, device, yes_lc, yes_uc, no_lc, no_uc)
                cache[_ck(ecg_id, q)] = {"yes": y, "no": n}
                n_ok += 1
            except Exception as e:
                cache[_ck(ecg_id, q)] = {"yes": None, "no": None, "error": str(e)[:80]}
                n_fail += 1

        ecg_done += 1

        # Progreso
        elapsed = time.time() - t0
        rate_ecg = ecg_done / elapsed if elapsed > 0 else 0
        eta = (n_ecgs - ecg_done) / rate_ecg if rate_ecg > 0 else 0
        infs_done = n_ok + n_fail
        print(f"\r  ECGs {ecg_done:,}/{n_ecgs:,}  infers={infs_done:,}  "
              f"{rate_ecg:.1f} ECG/s  ETA {eta:.0f}s  err={n_fail}",
              end="", flush=True)

        # Checkpoint
        if ecg_done % CHECKPOINT_EVERY_ECGS == 0:
            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f)

    # Guardado final
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    total_time = time.time() - t0
    print(f"\r  {ecg_done:,}/{n_ecgs:,} ECGs procesados en {total_time:.0f}s"
          f"  ok={n_ok}  err={n_fail}" + " " * 20)

    # Metricas
    print("\n  Calculando metricas...")
    metrics = compute_metrics(pairs, cache)
    print_metrics(metrics)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  Cache:    {CACHE_PATH}")
    print(f"  Metricas: {METRICS_PATH}")


if __name__ == "__main__":
    main()
