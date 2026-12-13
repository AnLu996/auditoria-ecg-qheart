"""
Paso 3 — Script 03: Piloto G3 determinista.

Selecciona 15 ECG positivos + 15 ECG negativos por atributo (seed=42)
de la partición de train, ejecuta 3 plantillas de pregunta por ECG,
actualiza la caché compartida y reporta métricas de consistencia.

Uso:
    $env:HF_TOKEN = "hf_..."
    python scripts/03_g3_pilot.py

Genera:
    resultados/g3_pilot.json
"""

import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import wfdb
from transformers import AutoModel, AutoTokenizer

BASE_DIR    = Path(__file__).parent.parent
PAIRS_DIR   = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
CACHE_PATH  = BASE_DIR / "resultados" / "logits_cache.json"
OUT_PATH    = BASE_DIR / "resultados" / "g3_pilot.json"

ATTRIBUTES  = ["NDT", "LAFB", "ASMI"]
PILOT_N     = 15          # 15 pos + 15 neg por atributo
SEED        = 42
SPLIT       = "train"
MAX_MINUTES = 40          # time budget

TEMPLATES = [
    "Does this ECG show {condition}? Answer:",
    "Is {condition} present in this ECG? Answer:",
    "Can you detect {condition} in this ECG? Answer:",
]

COND_NAMES = {
    "NDT":  "non-diagnostic T-wave changes",
    "LAFB": "left anterior fascicular block",
    "ASMI": "anteroseptal myocardial infarction",
}


def _ck(ecg_id, question):
    return f"{ecg_id}|||{question}"


def load_ecg(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    sig    = record.p_signal.T.astype(np.float32)
    if sig.shape[1] > 5000:
        sig = sig[:, :5000]
    elif sig.shape[1] < 5000:
        sig = np.pad(sig, ((0, 0), (0, 5000 - sig.shape[1])))
    mean = sig.mean(axis=1, keepdims=True)
    std  = sig.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((sig - mean) / std, dtype=torch.float32)


def infer(model, tokenizer, ecg_t, question, device, yes_lc, yes_uc, no_lc, no_uc):
    inputs = tokenizer(question, return_tensors="pt").to(device)
    ecg_b  = ecg_t.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            ecg=ecg_b,
        )
    logits = out.logits[0, -1, :]
    y = max(logits[yes_lc].item() if yes_lc is not None else -999,
            logits[yes_uc].item() if yes_uc is not None else -999)
    n = max(logits[no_lc].item()  if no_lc  is not None else -999,
            logits[no_uc].item()  if no_uc  is not None else -999)
    return round(y, 4), round(n, 4)


def sample_ecgs(pairs_dir, attr, split, n_pos, n_neg, seed):
    """Devuelve {ecg_id: label} para n_pos positivos y n_neg negativos."""
    path = pairs_dir / f"pairs_G3_{attr}.json"
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)
    pos_ids = sorted({p["ecg_id"] for p in pairs if p["split"] == split and p["label"] == "yes"})
    neg_ids = sorted({p["ecg_id"] for p in pairs if p["split"] == split and p["label"] == "no"})
    rng = random.Random(seed)
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)
    result = {eid: "yes" for eid in pos_ids[:n_pos]}
    result.update({eid: "no"  for eid in neg_ids[:n_neg]})
    return result


def pilot_metrics(ecg_label, cache, questions):
    """
    Calcula consistencia y corrección para el piloto.
    Un ECG es consistente si las 3 preguntas dan la misma predicción.
    Es correcto si consistente y la predicción coincide con la etiqueta.
    """
    consistent = correct = total = 0
    for ecg_id, label in ecg_label.items():
        preds = []
        for q in questions:
            k = _ck(ecg_id, q)
            if k not in cache:
                break
            c = cache[k]
            if c.get("yes") is None:
                break
            preds.append("yes" if c["yes"] > c["no"] else "no")
        if len(preds) < len(questions):
            continue
        total += 1
        preds_set = set(preds)
        if len(preds_set) == 1:
            consistent += 1
            if list(preds_set)[0] == label:
                correct += 1
    n = total or 1
    return {
        "total": total,
        "consistent": consistent,
        "correct": correct,
        "consistency": round(consistent / n, 4),
        "correctness": round(correct / n, 4),
    }


def main():
    print("=" * 60)
    print("  G3 PILOTO — 30 ECG/atributo, 3 plantillas, seed=42")
    print("=" * 60)

    token  = os.environ.get("HF_TOKEN") or None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # Cargar caché
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        print(f"  Caché cargada: {len(cache):,} entradas")
    else:
        cache = {}

    # Seleccionar ECGs por atributo
    pilot_plan = {}
    for attr in ATTRIBUTES:
        cond = COND_NAMES[attr]
        questions = [t.format(condition=cond) for t in TEMPLATES]
        ecg_label = sample_ecgs(PAIRS_DIR, attr, SPLIT, PILOT_N, PILOT_N, SEED)
        pilot_plan[attr] = {"ecg_label": ecg_label, "questions": questions, "cond": cond}
        print(f"  {attr}: {len(ecg_label)} ECGs seleccionados")

    # Encontrar pendientes
    pending = []
    for attr, plan in pilot_plan.items():
        for ecg_id, label in plan["ecg_label"].items():
            for q in plan["questions"]:
                if _ck(ecg_id, q) not in cache:
                    pending.append((ecg_id, q, attr))
    print(f"  Inferencias pendientes: {len(pending)}")

    if pending:
        # Cargar modelo
        print("\n  Cargando modelo...")
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.2-1B-Instruct", token=token
        )
        model = AutoModel.from_pretrained(
            str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16
        )
        if device == "cuda":
            model = model.cuda()
        model.eval()
        print(f"  Listo en {time.time()-t0:.1f}s")

        def _first(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            return ids[0] if ids else None
        yes_lc = _first("yes"); yes_uc = _first("Yes")
        no_lc  = _first("no");  no_uc  = _first("No")

        # Agrupar por ECG para cargar disco una vez
        by_ecg = defaultdict(list)
        for ecg_id, q, attr in pending:
            by_ecg[ecg_id].append((q, attr))

        done = 0
        t_start = time.time()
        for ecg_id, q_list in sorted(by_ecg.items()):
            elapsed_min = (time.time() - t_start) / 60
            if elapsed_min > MAX_MINUTES:
                print(f"  Tiempo máximo ({MAX_MINUTES} min) alcanzado.")
                break
            try:
                ecg_t = load_ecg(ecg_id)
            except Exception as e:
                print(f"  ERROR cargando ECG {ecg_id}: {e}")
                continue
            for q, attr in q_list:
                y, n = infer(model, tokenizer, ecg_t, q, device, yes_lc, yes_uc, no_lc, no_uc)
                cache[_ck(ecg_id, q)] = {"yes": y, "no": n}
                done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(pending)} inferences ({elapsed_min:.1f} min)")
                with open(CACHE_PATH, "w", encoding="utf-8") as f:
                    json.dump(cache, f)

        # Guardar caché final
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        print(f"  Caché guardada: {len(cache):,} entradas")

    # Métricas del piloto
    print("\n  Métricas del piloto:")
    report = {"seed": SEED, "split": SPLIT, "n_per_class": PILOT_N, "attributes": {}}
    for attr, plan in pilot_plan.items():
        m = pilot_metrics(plan["ecg_label"], cache, plan["questions"])
        report["attributes"][attr] = m
        print(f"  {attr}: consistencia={m['consistency']*100:.1f}%  "
              f"corrección={m['correctness']*100:.1f}%  "
              f"({m['total']}/{PILOT_N*2} ECG completos)")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Guardado: {OUT_PATH}")


if __name__ == "__main__":
    main()
