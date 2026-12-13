"""
C3 — Patching parcial: solo tokens ECG en capas LLM (C2/CM1 — localización causal).

Problema que corrige CM1:
  E5 reemplaza el tensor ECG completo en un solo hook (ecg_proj, postconv, etc.).
  Como Q-HEART inyecta el ECG como prefijo de tokens en el LLM, el reemplazo
  completo del tensor en cualquier hook es equivalente a dar al modelo el ECG
  del donante → la uniformidad entre hooks es una consecuencia de diseño, no
  un hallazgo de localización.

Solución (patching parcial en LLM):
  En lugar de reemplazar en un hook pre-LLM, se instalan hooks en capas
  específicas del LLM y se reemplazan ÚNICAMENTE las posiciones que corresponden
  a tokens ECG (posiciones 0..N_ECG_TOKENS-1 en el tensor de hidden states).
  Si se reemplaza solo en capa L y la predicción cambia, la causalidad se
  localiza en L o posterior.

  Protocolo:
    - Para cada par G1 (test), con ECG donante y receptor:
        * Para cada capa LLM target [L0, L4, L8, L12, L15]:
            - Forward del receptor con hooks que reemplazan activaciones ECG
              de las capas 0..target con las del donante.
            - Registrar si la predicción cambia.
    - Métricas: flip_rate por capa y atributo.

  Implementación:
    - Se necesita extraer N_ECG_TOKENS del modelo. Típicamente en Q-HEART
      los tokens ECG preceden al texto en el input al LLM. Se asume que
      los primeros N_ecg tokens en hidden_states son los tokens ECG.
    - Se usa 50 pares por atributo (mismo tamaño que E5v2).

IMPORTANTE: Este script requiere acceso al interior del LLM (Llama-3.2-1B).
            Usa hooks de PyTorch en model.language_model.model.layers[i].
            Si la arquitectura interna cambia, ajustar los hook points.

Output: revision_q1/resultados/c3_partial_patching.json
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import wfdb

BASE_DIR    = Path(__file__).parent.parent.parent
PAIRS_DIR   = BASE_DIR / "paso2_datos" / "resultados" / "pairs_v2"
RECORDS_DIR = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "records500"
QHEART_DIR  = BASE_DIR / "paso1_viabilidad" / "data" / "models" / "qheart"
OUT_DIR     = Path(__file__).parent.parent / "resultados"
OUT_PATH    = OUT_DIR / "c3_partial_patching.json"
CKPT_PATH   = OUT_DIR / "c3_partial_patching_ckpt.json"

ATTRS      = ["NDT", "LAFB", "ASMI"]
N_PAIRS    = 50        # per attribute, same as E5v2
SEED       = 42
N_SAMPLES  = 5000
# LLM layers to patch up to (inclusive). Llama-3.2-1B has 16 layers (0-15).
LLM_PATCH_LAYERS = [0, 4, 8, 12, 15]

ATTR_QUESTIONS = {
    "NDT":  "Does this ECG show non-diagnostic T-wave changes? Answer:",
    "LAFB": "Does this ECG show left anterior fascicular block? Answer:",
    "ASMI": "Does this ECG show anteroseptal myocardial infarction? Answer:",
}


def load_ecg_np(ecg_id):
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    signal = record.p_signal.T.astype(np.float32)
    if signal.shape[1] > N_SAMPLES:
        signal = signal[:, :N_SAMPLES]
    elif signal.shape[1] < N_SAMPLES:
        signal = np.pad(signal, ((0, 0), (0, N_SAMPLES - signal.shape[1])))
    mean = signal.mean(axis=1, keepdims=True)
    std  = signal.std(axis=1, keepdims=True) + 1e-8
    return (signal - mean) / std


def load_model():
    from transformers import AutoModel, AutoTokenizer
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", token=token
    )
    model = AutoModel.from_pretrained(
        str(QHEART_DIR), trust_remote_code=True, torch_dtype=torch.float16,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device).eval()
    print(f"  Loaded  device={device}")
    return model, tokenizer, device


def yes_no_ids(tokenizer):
    def _tok(t):
        ids = tokenizer.encode(t, add_special_tokens=False)
        return ids[0] if ids else None
    return _tok("yes"), _tok("Yes"), _tok("no"), _tok("No")


@torch.no_grad()
def infer_plain(model, tokenizer, ecg_np, question, device, yn_tuple):
    """Standard inference with no hooks."""
    yes_lc, yes_uc, no_lc, no_uc = yn_tuple
    ecg_t  = torch.tensor(ecg_np, dtype=torch.float32).unsqueeze(0).to(device)
    inputs = tokenizer(question, return_tensors="pt").to(device)
    out    = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        ecg=ecg_t,
    )
    logits = out.logits[0, -1, :]
    y = max(logits[yes_lc].item() if yes_lc is not None else -999,
            logits[yes_uc].item() if yes_uc is not None else -999)
    n = max(logits[no_lc].item()  if no_lc  is not None else -999,
            logits[no_uc].item()  if no_uc  is not None else -999)
    return float(y), float(n)


def get_llm_layers(model):
    """
    Try to find LLM decoder layers in Q-HEART.
    Q-HEART wraps Llama under model.language_model or similar.
    """
    # Try common attribute names
    for attr in ["language_model", "llm", "decoder"]:
        lm = getattr(model, attr, None)
        if lm is not None:
            for layers_attr in ["model", "transformer"]:
                lm_inner = getattr(lm, layers_attr, None)
                if lm_inner is not None:
                    layers = getattr(lm_inner, "layers", None)
                    if layers is not None:
                        return layers
    # Fallback: search recursively
    for name, module in model.named_modules():
        if "layers" in name and hasattr(module, "__len__"):
            try:
                if len(module) >= 8:
                    return module
            except Exception:
                pass
    return None


def extract_ecg_hidden_states(model, tokenizer, ecg_np, question, device, n_ecg_tokens=None):
    """
    Forward pass that captures the hidden states at each LLM layer for ECG positions.
    Returns dict: {layer_idx: tensor of shape (1, n_ecg_tokens, D)}
    """
    layers = get_llm_layers(model)
    if layers is None:
        raise RuntimeError("Could not find LLM layers in Q-HEART model.")

    captured = {}
    hooks    = []

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            # output is typically (hidden_states, ...) — take hidden states
            hs = output[0] if isinstance(output, tuple) else output
            # hs shape: (batch, seq_len, D)
            # ECG tokens are at the beginning of the sequence
            n_tok = n_ecg_tokens if n_ecg_tokens is not None else hs.shape[1] // 2
            captured[layer_idx] = hs[:, :n_tok, :].detach().clone()
        return hook_fn

    for li in LLM_PATCH_LAYERS:
        h = layers[li].register_forward_hook(make_hook(li))
        hooks.append(h)

    with torch.no_grad():
        ecg_t  = torch.tensor(ecg_np, dtype=torch.float32).unsqueeze(0).to(device)
        inputs = tokenizer(question, return_tensors="pt").to(device)
        model(input_ids=inputs["input_ids"],
              attention_mask=inputs["attention_mask"],
              ecg=ecg_t)

    for h in hooks:
        h.remove()

    return captured


def infer_with_partial_patch(model, tokenizer, ecg_recv, ecg_donor, question, device,
                              yn_tuple, patch_up_to_layer, n_ecg_tokens=None):
    """
    Inference with partial patching: replace ECG token hidden states in layers 0..patch_up_to_layer
    with donor activations.
    """
    yes_lc, yes_uc, no_lc, no_uc = yn_tuple
    layers = get_llm_layers(model)
    if layers is None:
        raise RuntimeError("Could not find LLM layers.")

    # Extract donor activations
    donor_acts = extract_ecg_hidden_states(model, tokenizer, ecg_donor, question, device, n_ecg_tokens)

    captured_ntok = {}
    hooks   = []
    patched = {}

    def make_patch_hook(layer_idx):
        def hook_fn(module, input, output):
            hs = output[0] if isinstance(output, tuple) else output
            if layer_idx not in donor_acts:
                return output
            n_tok = donor_acts[layer_idx].shape[1]
            captured_ntok[layer_idx] = n_tok
            if layer_idx <= patch_up_to_layer:
                new_hs = hs.clone()
                new_hs[:, :n_tok, :] = donor_acts[layer_idx].to(hs.dtype)
                patched[layer_idx] = True
                if isinstance(output, tuple):
                    return (new_hs,) + output[1:]
                return new_hs
            return output
        return hook_fn

    for li in LLM_PATCH_LAYERS:
        h = layers[li].register_forward_hook(make_patch_hook(li))
        hooks.append(h)

    with torch.no_grad():
        ecg_t  = torch.tensor(ecg_recv, dtype=torch.float32).unsqueeze(0).to(device)
        inputs = tokenizer(question, return_tensors="pt").to(device)
        out    = model(input_ids=inputs["input_ids"],
                       attention_mask=inputs["attention_mask"],
                       ecg=ecg_t)

    for h in hooks:
        h.remove()

    logits = out.logits[0, -1, :]
    y = max(logits[yes_lc].item() if yes_lc is not None else -999,
            logits[yes_uc].item() if yes_uc is not None else -999)
    n = max(logits[no_lc].item()  if no_lc  is not None else -999,
            logits[no_uc].item()  if no_uc  is not None else -999)
    return float(y), float(n)


def select_pairs(attr, rng):
    """Select N_PAIRS from G1 test split."""
    path = PAIRS_DIR / f"pairs_G1_{attr}.json"
    with open(path, encoding="utf-8") as f:
        all_pairs = json.load(f)
    test_pairs = [p for p in all_pairs if p.get("split") == "test"]
    idx = rng.choice(len(test_pairs), size=min(N_PAIRS, len(test_pairs)), replace=False)
    return [test_pairs[i] for i in sorted(idx)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-ecg-tokens", type=int, default=None,
                        help="Override auto-detection of ECG token count")
    args = parser.parse_args()

    rng  = np.random.default_rng(SEED)
    plan = []
    for attr in ATTRS:
        for pair in select_pairs(attr, rng):
            plan.append({"attr": attr, "pair": pair})

    print(f"\nC3 Partial Patching plan:")
    for attr in ATTRS:
        n = sum(1 for p in plan if p["attr"] == attr)
        print(f"  {attr}: {n} pairs × {len(LLM_PATCH_LAYERS)} layers = {n*len(LLM_PATCH_LAYERS)} runs")
    print(f"  LLM patch layers: {LLM_PATCH_LAYERS}")
    total_inf = len(plan) * (2 + len(LLM_PATCH_LAYERS))   # baseline A/B + 1 per layer
    print(f"  Total inferences: ~{total_inf}")
    print(f"  Est. time: ~{total_inf*0.3/60:.0f} min")

    if args.dry_run:
        print("\n[dry-run] Exiting.")
        return

    done_keys = set()
    existing  = []
    if CKPT_PATH.exists():
        with open(CKPT_PATH, encoding="utf-8") as f:
            ckpt = json.load(f)
        existing  = ckpt.get("results", [])
        done_keys = {(r["attr"], r["ecg_recv"], r["ecg_donor"]) for r in existing}
        print(f"\nResuming: {len(done_keys)} done.")

    remaining = [p for p in plan
                 if (p["attr"], p["pair"]["ecg_a"], p["pair"]["ecg_b"]) not in done_keys]

    model, tokenizer, device = load_model()
    yn_tuple  = yes_no_ids(tokenizer)

    # Probe: detect n_ecg_tokens from one forward pass
    n_ecg_tokens = args.n_ecg_tokens
    if n_ecg_tokens is None:
        print("Auto-detecting n_ecg_tokens...")
        try:
            sample_ecg = load_ecg_np(remaining[0]["pair"]["ecg_a"])
            question   = ATTR_QUESTIONS[remaining[0]["attr"]]
            acts = extract_ecg_hidden_states(model, tokenizer, sample_ecg, question, device)
            if acts:
                n_ecg_tokens = list(acts.values())[0].shape[1]
                print(f"  Detected n_ecg_tokens = {n_ecg_tokens}")
            else:
                print("  Warning: could not detect ECG token count. Using seq_len // 2.")
        except Exception as e:
            print(f"  Warning: {e}")

    results = list(existing)
    t_total = time.time()

    for i, item in enumerate(remaining):
        global_i = len(done_keys) + i + 1
        attr     = item["attr"]
        pair     = item["pair"]
        # G1 pairs have a single "question" field
        question = pair.get("question") or ATTR_QUESTIONS[attr]
        ecg_a_id = pair["ecg_a"]
        ecg_b_id = pair["ecg_b"]

        try:
            ecg_a = load_ecg_np(ecg_a_id)
            ecg_b = load_ecg_np(ecg_b_id)
        except Exception as e:
            print(f"[{global_i}] Load error: {e}")
            continue

        t0 = time.time()

        # Baseline predictions
        try:
            ya_base, na_base = infer_plain(model, tokenizer, ecg_a, question, device, yn_tuple)
            yb_base, nb_base = infer_plain(model, tokenizer, ecg_b, question, device, yn_tuple)
        except Exception as e:
            print(f"[{global_i}] Baseline error: {e}")
            continue

        pred_a_base = "yes" if ya_base > na_base else "no"
        pred_b_base = "yes" if yb_base > nb_base else "no"

        # Partial patching: for each layer, patch A with B's activations
        layer_results = {}
        for patch_layer in LLM_PATCH_LAYERS:
            try:
                y_p, n_p = infer_with_partial_patch(
                    model, tokenizer, ecg_a, ecg_b, question, device,
                    yn_tuple, patch_layer, n_ecg_tokens
                )
                pred_p   = "yes" if y_p > n_p else "no"
                flipped  = pred_p != pred_a_base
                toward_b = pred_p == pred_b_base
                layer_results[str(patch_layer)] = {
                    "pred":       pred_p,
                    "flipped":    flipped,
                    "toward_b":   toward_b,
                    "margin":     round(float(y_p - n_p), 5),
                }
            except Exception as e:
                print(f"  Layer {patch_layer} error: {e}")
                layer_results[str(patch_layer)] = {"error": str(e)}

        elapsed = time.time() - t0
        any_flip = any(v.get("flipped", False) for v in layer_results.values())
        print(f"[{global_i}/{len(plan)}] {attr} a={ecg_a_id}({pair['label_a']}) "
              f"b={ecg_b_id}({pair['label_b']}) any_flip={any_flip} ({elapsed:.1f}s)")

        rec = {
            "attr":        attr,
            "ecg_recv":    int(ecg_a_id),
            "ecg_donor":   int(ecg_b_id),
            "label_recv":  pair["label_a"],
            "label_donor": pair["label_b"],
            "pred_recv_base":  pred_a_base,
            "pred_donor_base": pred_b_base,
            "margin_recv_base":  round(float(ya_base - na_base), 5),
            "margin_donor_base": round(float(yb_base - nb_base), 5),
            "layer_results": layer_results,
        }
        results.append(rec)

        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f)

        eta_s = (time.time() - t_total) / (i + 1) * (len(remaining) - i - 1)
        print(f"  ETA: {eta_s/60:.0f} min")

    # ── Aggregate flip rates by attr and layer ──────────────────────────────
    summary = {}
    for attr in ATTRS:
        recs = [r for r in results if r["attr"] == attr]
        if not recs:
            continue
        summary[attr] = {}
        for li in LLM_PATCH_LAYERS:
            li_key = str(li)
            flips  = [r["layer_results"].get(li_key, {}).get("flipped", False)
                      for r in recs if li_key in r["layer_results"]]
            toward = [r["layer_results"].get(li_key, {}).get("toward_b", False)
                      for r in recs if li_key in r["layer_results"]]
            if flips:
                summary[attr][li_key] = {
                    "n":          len(flips),
                    "flip_rate":  round(float(np.mean(flips)), 4),
                    "toward_b_rate": round(float(np.mean(toward)), 4),
                }
                print(f"  {attr} L{li}: flip={np.mean(flips):.4f} toward_b={np.mean(toward):.4f}")

    out = {
        "seed":               SEED,
        "n_pairs_per_attr":   N_PAIRS,
        "llm_patch_layers":   LLM_PATCH_LAYERS,
        "n_ecg_tokens_used":  n_ecg_tokens,
        "summary":            summary,
        "results":            results,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
