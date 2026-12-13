"""
Paso 5 — Patching v2: análisis completo de margen y efectos.

Re-ejecuta el experimento de patching sobre el MISMO manifiesto de 300 pares
(50/attr/grupo) fijado en patch_progress.json['done_keys'].
No repite la inferencia completa G1-G3.

Novedades respecto a v1:
  - Guarda baseline_no y patched_no (margen completo).
  - Margen M = score_yes - score_no orientado hacia etiqueta del donante.
  - Desglosa en tres tipos:
      (a) match_donor:    pred_patched == label_donor  (respuesta final = donante)
      (b) flip_to_donor:  pred cambió + ahora == label_donor
      (c) margin_shift:   M se movió hacia label_donor (sin necesariamente flip)
  - Incluye control de identidad: host parchado con su propia activación.
  - Guarda patient_id, split, ecg_id del par completo.
  - Registra cobertura y fallos explícitamente.

Salida: paso5_patching/resultados/patch_results_v2.json
        paso5_patching/resultados/patch_identity.json
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

BASE_DIR     = Path(__file__).parent.parent
PAIRS_DIR    = BASE_DIR.parent / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR  = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR   = BASE_DIR.parent / "paso1_viabilidad" / "data" / "models" / "qheart"
PTB_CSV      = BASE_DIR.parent / "paso2_datos" / "data" / "ptbxl" / "metadata" / "ptbxl_database.csv"
PROGRESS_OLD = BASE_DIR / "resultados" / "patch_progress.json"
OUT_PATH     = BASE_DIR / "resultados" / "patch_results_v2.json"
IDENTITY_PATH= BASE_DIR / "resultados" / "patch_identity.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]

HOOK_POINTS = {
    "ecg_enc_L0":  "model.ecg_encoder.ecg_encoder.encoder.layers.0",
    "ecg_enc_L11": "model.ecg_encoder.ecg_encoder.encoder.layers.11",
    "ecg_proj":    "model.ecg_projection_layer",
    "llm_L0":      "model.llm.base_model.model.model.layers.0",
    "llm_L15":     "model.llm.base_model.model.model.layers.15",
}

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}

# Muestra para identidad: 5 ECG × 3 atributos (1 pos + 1 neg por attr donde sea posible)
IDENTITY_SAMPLE_PER_ATTR = 4


# ---------------------------------------------------------------------------
# Modelo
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"  Modelo cargado en {time.time()-t0:.1f}s  device={device}")
    return model, tokenizer, device


def load_patient_map():
    df = pd.read_csv(PTB_CSV, usecols=["ecg_id", "patient_id", "strat_fold"])
    return {row.ecg_id: int(row.patient_id) for row in df.itertuples()}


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
# Forward helpers
# ---------------------------------------------------------------------------

def yes_no_ids(tokenizer):
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids  = tokenizer.encode("no",  add_special_tokens=False)
    Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    No_ids  = tokenizer.encode("No",  add_special_tokens=False)
    return yes_ids, no_ids, Yes_ids, No_ids


def logits_to_yn(logits, yes_ids, no_ids, Yes_ids, No_ids):
    y = max(logits[yes_ids[0]].item() if yes_ids else -999,
            logits[Yes_ids[0]].item() if Yes_ids else -999)
    n = max(logits[no_ids[0]].item()  if no_ids  else -999,
            logits[No_ids[0]].item()  if No_ids  else -999)
    return float(y), float(n)


def forward_capture(model, tokenizer, inputs, ecg_t, yn_ids):
    """Forward capturando todas las activaciones de HOOK_POINTS + logits y/n."""
    named    = dict(model.named_modules())
    captured = {}
    handles  = []
    for hook_name, hook_path in HOOK_POINTS.items():
        mod = named.get(hook_path)
        if mod is None:
            continue
        def _hook(m, inp, out, k=hook_name):
            captured[k] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        handles.append(mod.register_forward_hook(_hook))
    with torch.no_grad():
        out = model(input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    ecg=ecg_t)
    for h in handles:
        h.remove()
    logits = out.logits[0, -1, :]
    y, n = logits_to_yn(logits, *yn_ids)
    return captured, y, n


def patch_forward(model, tokenizer, hook_path, patch_tensor, inputs, ecg_t, yn_ids):
    """Forward reemplazando la salida de hook_path con patch_tensor."""
    named = dict(model.named_modules())
    mod   = named.get(hook_path)
    if mod is None:
        return None, None
    dev = next(model.parameters()).device
    def _patch(m, inp, out):
        pt = patch_tensor.to(dev)
        return (pt,) + out[1:] if isinstance(out, tuple) else pt
    h = mod.register_forward_hook(_patch)
    try:
        with torch.no_grad():
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        ecg=ecg_t)
        logits = out.logits[0, -1, :]
        y, n = logits_to_yn(logits, *yn_ids)
    finally:
        h.remove()
    return y, n


# ---------------------------------------------------------------------------
# Margen orientado
# ---------------------------------------------------------------------------

def oriented_margin(score_yes, score_no, donor_label):
    """
    Retorna el margen orientado hacia la etiqueta del donante:
      donor=yes  → M = score_yes - score_no   (positivo = favorece donante)
      donor=no   → M = score_no  - score_yes
    """
    if donor_label == "yes":
        return score_yes - score_no
    else:
        return score_no - score_yes


# ---------------------------------------------------------------------------
# Cargar manifiesto
# ---------------------------------------------------------------------------

def load_manifest():
    """
    Carga los 300 pares del manifiesto fijado en patch_progress.json.
    done_keys: [[group_label, attr, eid_a, eid_b], ...]
    Reconstruye los pares con labels consultando los pair files originales.
    """
    with open(PROGRESS_OLD, encoding="utf-8") as f:
        prog = json.load(f)
    done_keys = prog["done_keys"]

    # Indexar pair files por (group, attr, eid_a, eid_b)
    pair_index = {}
    for attr in ATTRIBUTES:
        for group, label in [("G1", "G1_opposite"), ("G2", "G2_samelabel")]:
            path = PAIRS_DIR / f"pairs_{group}_{attr}.json"
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
            for r in rows:
                key = (label, attr, r["ecg_a"], r["ecg_b"])
                pair_index[key] = r

    manifest = []
    for dk in done_keys:
        key = tuple(dk)
        row = pair_index.get(key)
        if row is None:
            print(f"  ADVERTENCIA: par no encontrado en pair files: {key}")
            continue
        manifest.append({
            "group":    key[0],
            "attr":     key[1],
            "ecg_a":    row["ecg_a"],
            "ecg_b":    row["ecg_b"],
            "label_a":  row["label_a"],
            "label_b":  row["label_b"],
            "question": ATTR_QUESTIONS[key[1]],
            "split":    row["split"],
        })
    return manifest


# ---------------------------------------------------------------------------
# Procesamiento de un par
# ---------------------------------------------------------------------------

def process_pair(model, tokenizer, device, pair, patient_map, yn_ids, results, failures):
    eid_a   = pair["ecg_a"]
    eid_b   = pair["ecg_b"]
    lbl_a   = pair["label_a"]
    lbl_b   = pair["label_b"]
    question = pair["question"]
    group    = pair["group"]
    attr     = pair["attr"]
    split    = pair["split"]
    pid_a    = patient_map.get(eid_a, -1)
    pid_b    = patient_map.get(eid_b, -1)

    try:
        ecg_a = load_ecg(eid_a).unsqueeze(0).to(device)
        ecg_b = load_ecg(eid_b).unsqueeze(0).to(device)
    except Exception as e:
        failures.append({"pair": [eid_a, eid_b], "stage": "load_ecg", "error": str(e)})
        return

    inputs = tokenizer(question, return_tensors="pt").to(device)

    try:
        acts_a, yes_a, no_a = forward_capture(model, tokenizer, inputs, ecg_a, yn_ids)
        acts_b, yes_b, no_b = forward_capture(model, tokenizer, inputs, ecg_b, yn_ids)
    except Exception as e:
        failures.append({"pair": [eid_a, eid_b], "stage": "forward_baseline", "error": str(e)})
        del ecg_a, ecg_b
        torch.cuda.empty_cache()
        return

    pred_a = "yes" if yes_a > no_a else "no"
    pred_b = "yes" if yes_b > no_b else "no"

    base_row = {
        "group": group, "attr": attr, "split": split,
        "eid_host": None, "eid_donor": None,
        "pid_host": None, "pid_donor": None,
        "label_host": None, "label_donor": None,
        "question": question,
        "baseline_yes": None, "baseline_no": None,
        "patched_yes":  None, "patched_no":  None,
        "baseline_margin": None, "patched_margin": None,
        "delta_margin":    None,
        "pred_baseline": None, "pred_patched": None,
        "hook": None,
        "direction": None,
        # Tres tipos de efecto
        "match_donor":    None,  # pred_patched == label_donor
        "flip":           None,  # pred cambió
        "flip_to_donor":  None,  # flip Y pred_patched == label_donor
        "margin_shift":   None,  # margen se movió hacia label_donor
    }

    for direction, (eid_h, eid_d, lbl_h, lbl_d, pid_h, pid_d,
                    yes_h, no_h, pred_h, acts_h, ecg_h, acts_d) in [
        ("A_to_B", (eid_a, eid_b, lbl_a, lbl_b, pid_a, pid_b,
                    yes_a, no_a, pred_a, acts_a, ecg_a, acts_b)),
        ("B_to_A", (eid_b, eid_a, lbl_b, lbl_a, pid_b, pid_a,
                    yes_b, no_b, pred_b, acts_b, ecg_b, acts_a)),
    ]:
        m_base = oriented_margin(yes_h, no_h, lbl_d)

        for hook_name, hook_path in HOOK_POINTS.items():
            act_donor = acts_d.get(hook_name)
            if act_donor is None:
                failures.append({
                    "pair": [eid_h, eid_d], "stage": "missing_hook",
                    "hook": hook_name, "direction": direction
                })
                continue

            try:
                yp, np_ = patch_forward(
                    model, tokenizer, hook_path, act_donor, inputs, ecg_h, yn_ids)
            except Exception as e:
                failures.append({
                    "pair": [eid_h, eid_d], "stage": "patch_forward",
                    "hook": hook_name, "direction": direction, "error": str(e)
                })
                continue

            if yp is None:
                continue

            pred_p = "yes" if yp > np_ else "no"
            m_patch = oriented_margin(yp, np_, lbl_d)

            row = dict(base_row)
            row.update({
                "eid_host":   eid_h, "eid_donor":  eid_d,
                "pid_host":   pid_h, "pid_donor":   pid_d,
                "label_host": lbl_h, "label_donor": lbl_d,
                "baseline_yes":  round(yes_h, 5),
                "baseline_no":   round(no_h,  5),
                "patched_yes":   round(yp,    5),
                "patched_no":    round(np_,   5),
                "baseline_margin": round(m_base,  5),
                "patched_margin":  round(m_patch, 5),
                "delta_margin":    round(m_patch - m_base, 5),
                "pred_baseline": pred_h,
                "pred_patched":  pred_p,
                "hook":       hook_name,
                "direction":  direction,
                "match_donor":   bool(pred_p == lbl_d),
                "flip":          bool(pred_p != pred_h),
                "flip_to_donor": bool(pred_p != pred_h and pred_p == lbl_d),
                "margin_shift":  bool(m_patch > m_base),
            })
            results.append(row)

    del ecg_a, ecg_b, acts_a, acts_b
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Control de identidad
# ---------------------------------------------------------------------------

def run_identity(model, tokenizer, device, patient_map, yn_ids):
    """
    Parchea cada ECG con su propia activación.
    Espera delta_margin ≈ 0, flip = False para todos los casos.
    """
    # Recopilar muestra: 2 pos + 2 neg por atributo
    sample_pairs = []
    for attr in ATTRIBUTES:
        path = PAIRS_DIR / f"pairs_G1_{attr}.json"
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        seen_yes, seen_no = 0, 0
        for r in rows:
            if r["split"] != "test":
                continue
            for eid, lbl in [(r["ecg_a"], r["label_a"]), (r["ecg_b"], r["label_b"])]:
                if lbl == "yes" and seen_yes < 2:
                    sample_pairs.append({"ecg_id": eid, "label": lbl, "attr": attr})
                    seen_yes += 1
                elif lbl == "no" and seen_no < 2:
                    sample_pairs.append({"ecg_id": eid, "label": lbl, "attr": attr})
                    seen_no += 1
            if seen_yes >= 2 and seen_no >= 2:
                break

    identity_results = []
    for item in sample_pairs:
        eid  = item["ecg_id"]
        attr = item["attr"]
        question = ATTR_QUESTIONS[attr]
        try:
            ecg_t  = load_ecg(eid).unsqueeze(0).to(device)
            inputs = tokenizer(question, return_tensors="pt").to(device)
            acts, yes0, no0 = forward_capture(model, tokenizer, inputs, ecg_t, yn_ids)
        except Exception as e:
            identity_results.append({"ecg_id": eid, "error": str(e)})
            continue

        pred0 = "yes" if yes0 > no0 else "no"
        for hook_name, hook_path in HOOK_POINTS.items():
            act = acts.get(hook_name)
            if act is None:
                continue
            try:
                yp, np_ = patch_forward(
                    model, tokenizer, hook_path, act, inputs, ecg_t, yn_ids)
            except Exception as e:
                identity_results.append({
                    "ecg_id": eid, "hook": hook_name, "error": str(e)})
                continue
            if yp is None:
                continue
            pred_p = "yes" if yp > np_ else "no"
            identity_results.append({
                "ecg_id":        eid,
                "attr":          attr,
                "label":         item["label"],
                "pid":           patient_map.get(eid, -1),
                "hook":          hook_name,
                "baseline_yes":  round(yes0, 5),
                "baseline_no":   round(no0,  5),
                "patched_yes":   round(yp,   5),
                "patched_no":    round(np_,  5),
                "delta_yes":     round(yp - yes0, 5),
                "delta_no":      round(np_ - no0, 5),
                "pred_baseline": pred0,
                "pred_patched":  pred_p,
                "flip":          bool(pred_p != pred0),
                "identity_ok":   bool(pred_p == pred0 and abs(yp - yes0) < 0.01),
            })

        del ecg_t, acts
        torch.cuda.empty_cache()

    return identity_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Cargando modelo...")
    model, tokenizer, device = load_model()
    patient_map = load_patient_map()
    yn_ids = yes_no_ids(tokenizer)

    print("Cargando manifiesto de pares...")
    manifest = load_manifest()
    print(f"  {len(manifest)} pares en manifiesto")

    results  = []
    failures = []
    t0 = time.time()

    for i, pair in enumerate(manifest):
        process_pair(model, tokenizer, device, pair, patient_map, yn_ids, results, failures)
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate    = (i + 1) / elapsed
            eta     = (len(manifest) - i - 1) / rate if rate > 0 else 0
            print(f"  Par {i+1}/{len(manifest)}  "
                  f"resultados={len(results)}  fallos={len(failures)}  "
                  f"ETA={eta/60:.1f}min")

    print(f"\nCompletado: {len(results)} resultados, {len(failures)} fallos")
    print(f"Tiempo total: {(time.time()-t0)/60:.1f}min")

    # Cobertura esperada = 300 pares × 2 direcciones × 5 hooks = 3000
    expected = len(manifest) * 2 * len(HOOK_POINTS)
    print(f"Cobertura: {len(results)}/{expected} = {len(results)/expected:.1%}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"results": results, "failures": failures,
                   "coverage": {"obtained": len(results), "expected": expected}},
                  f, indent=2, ensure_ascii=False)
    print(f"Guardado: {OUT_PATH}")

    # Control de identidad
    print("\nEjecutando control de identidad...")
    id_results = run_identity(model, tokenizer, device, patient_map, yn_ids)
    n_ok  = sum(1 for r in id_results if r.get("identity_ok", False))
    n_tot = sum(1 for r in id_results if "identity_ok" in r)
    print(f"  Identidad OK: {n_ok}/{n_tot} ({n_ok/n_tot:.1%} si n_tot>0)")
    with open(IDENTITY_PATH, "w", encoding="utf-8") as f:
        json.dump(id_results, f, indent=2, ensure_ascii=False)
    print(f"Guardado: {IDENTITY_PATH}")


if __name__ == "__main__":
    main()
