"""
Paso 1 — Script 03: Primera inferencia con Q-HEART.

API del modelo (de modeling_qheart.py):
  forward(input_ids, attention_mask, ecg=tensor[B,12,5000]) → CausalLMOutputWithPast
  generate(input_ids, attention_mask, ecg=tensor[B,12,5000], max_new_tokens=N) → token_ids

NOTA IMPORTANTE — Q-HEART descarga modelos externos al inicializar:
  1. google/flan-t5-base  (~900 MB, público, automático)
  2. meta-llama/Llama-3.2-1B-Instruct  (~2.5 GB, REQUIERE HF_TOKEN con licencia aceptada)
     Ver: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
     Configurar: $env:HF_TOKEN = 'hf_xxxx'

Guarda: resultados/03_inference_results.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)

# Permite sobreescribir rutas via variable de entorno (útil en WSL2)
QHEART_DIR = Path(os.environ.get("ECGQA_QHEART_DIR", DATA_DIR / "models" / "qheart"))
SAMPLE_DIR  = Path(os.environ.get("ECGQA_SAMPLE_DIR",  DATA_DIR / "sample"))


def check_hf_token():
    """Verifica HF_TOKEN antes de intentar cargar el modelo."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("\n" + "=" * 60)
        print("  FALTA HF_TOKEN")
        print("=" * 60)
        print("  Q-HEART descarga Llama-3.2-1B-Instruct al inicializar.")
        print("  Este es un modelo con licencia Meta — necesitas:")
        print("  1. Cuenta en https://huggingface.co")
        print("  2. Aceptar licencia en:")
        print("     https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct")
        print("  3. Token en https://huggingface.co/settings/tokens (tipo 'read')")
        print("  4. Configurar: $env:HF_TOKEN = 'hf_xxxx'")
        print("=" * 60)
        return False
    return True


def load_ecg_wfdb(record_path):
    """Carga un registro .hea/.dat de PTB-XL. Devuelve tensor [12, 5000]."""
    import torch
    import wfdb
    import numpy as np

    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal.T.astype(np.float32)   # [12, N]
    if signal.shape[1] > 5000:
        signal = signal[:, :5000]
    elif signal.shape[1] < 5000:
        pad = np.zeros((12, 5000 - signal.shape[1]), dtype=np.float32)
        signal = np.concatenate([signal, pad], axis=1)
    # Normalización z-score por derivación
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True) + 1e-8
    return torch.tensor((signal - mean) / std, dtype=torch.float32)


def make_synthetic_ecg(seed=0):
    """ECG sintético como fallback si no hay registros reales."""
    import torch
    import numpy as np
    rng = np.random.default_rng(seed)
    signal = rng.normal(0, 0.1, (12, 5000)).astype(np.float32)
    return torch.tensor(signal)


def load_model(qheart_dir, load_in_4bit=False, load_in_8bit=False):
    """
    Carga Q-HEART desde directorio local.
    Internamente descarga flan-t5-base (público) y Llama-3.2-1B (gated).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    print(f"\nCargando modelo desde: {qheart_dir}")
    print("  (Descargará flan-t5-base y Llama-3.2-1B-Instruct si no están en caché)")

    # Q-HEART usa from_pretrained personalizado que no soporta device_map="auto"
    # (lo pasa como map_location a torch.load). Cargamos en CPU y movemos a GPU.
    quant_kwargs = {"torch_dtype": torch.float16}

    # Q-HEART no tiene tokenizador propio — se usa el de Llama
    llama_id = "meta-llama/Llama-3.2-1B-Instruct"
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(llama_id, token=token)

    t0 = time.time()
    model = AutoModel.from_pretrained(
        str(qheart_dir),
        trust_remote_code=True,
        **quant_kwargs,
    )
    load_time = time.time() - t0

    # Mover a GPU si está disponible
    if torch.cuda.is_available():
        try:
            model = model.cuda()
            print("  Modelo movido a CUDA.")
        except RuntimeError as e:
            print(f"  AVISO: No cabe en VRAM ({e}). Usando CPU.")
    model.eval()
    print(f"  Modelo cargado en {load_time:.1f}s")
    return model, tokenizer, load_time


def measure_vram():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / 1024**3, 3)
    except Exception:
        pass
    return None


def get_logits_and_answer(model, tokenizer, ecg_tensor, question, device="cuda"):
    """
    Ejecuta forward para logits y generate para respuesta de texto.
    Firma real del modelo: forward(input_ids, attention_mask, ecg=tensor)
    """
    import torch

    result = {}
    ecg = ecg_tensor.unsqueeze(0).to(device)
    inputs = tokenizer(question, return_tensors="pt").to(device)

    # --- forward para logits ---
    t0 = time.time()
    with torch.no_grad():
        try:
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                ecg=ecg,
            )
            result["forward_ok"] = True
        except Exception as e:
            result["forward_ok"] = False
            result["forward_error"] = str(e)
            out = None

    if out is not None and hasattr(out, "logits"):
        logits = out.logits[0, -1, :]
        yes_ids = tokenizer.encode("yes", add_special_tokens=False)
        no_ids = tokenizer.encode("no", add_special_tokens=False)
        Yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
        No_ids = tokenizer.encode("No", add_special_tokens=False)
        # Tomar el logit más alto entre mayúsculas y minúsculas
        y = max(logits[yes_ids[0]].item() if yes_ids else -999,
                logits[Yes_ids[0]].item() if Yes_ids else -999)
        n = max(logits[no_ids[0]].item() if no_ids else -999,
                logits[No_ids[0]].item() if No_ids else -999)
        result["yes_logit"] = round(y, 4)
        result["no_logit"] = round(n, 4)
        result["predicted_from_logits"] = "yes" if y > n else "no"
        result["output_logits_shape"] = list(out.logits.shape)

    # --- generate para respuesta de texto ---
    with torch.no_grad():
        try:
            gen_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                ecg=ecg,
                max_new_tokens=10,
            )
            # Solo los tokens nuevos (after the input)
            new_ids = gen_ids[0][inputs["input_ids"].shape[1]:]
            decoded = tokenizer.decode(new_ids, skip_special_tokens=True).strip().lower()
            result["generated_text"] = decoded
            # Detectar yes/no
            if decoded.startswith("yes"):
                result["predicted_from_gen"] = "yes"
            elif decoded.startswith("no"):
                result["predicted_from_gen"] = "no"
            else:
                result["predicted_from_gen"] = decoded[:20]
            result["generate_ok"] = True
        except Exception as e:
            result["generate_ok"] = False
            result["generate_error"] = str(e)

    result["inference_time_s"] = round(time.time() - t0, 3)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--load-8bit", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  PRIMERA INFERENCIA — PASO 1")
    print("=" * 60)

    if not check_hf_token():
        sys.exit(1)

    report = {"timestamp": datetime.now().isoformat()}

    if not QHEART_DIR.exists() or not any(QHEART_DIR.iterdir()):
        print(f"ERROR: No se encontraron pesos en {QHEART_DIR}")
        print("  Ejecuta primero: python scripts/02_download_weights.py")
        sys.exit(1)

    try:
        import torch
    except ImportError:
        print("ERROR: torch no instalado.")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report["device"] = device

    # Cargar modelo
    try:
        model, tokenizer, load_time = load_model(
            QHEART_DIR,
            load_in_4bit=args.load_4bit,
            load_in_8bit=args.load_8bit,
        )
        report["model_load_time_s"] = round(load_time, 2)
        report["model_load_ok"] = True
        report["vram_after_load_gb"] = measure_vram()
        print(f"  VRAM tras carga: {report['vram_after_load_gb']} GB")
    except Exception as e:
        report["model_load_ok"] = False
        report["model_load_error"] = str(e)
        print(f"\nERROR al cargar el modelo: {e}")
        if "401" in str(e) or "gated" in str(e).lower():
            print("\n  Solución: HF_TOKEN no tiene acceso a Llama.")
            print("  Acepta la licencia en:")
            print("  https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct")
        with open(RESULTS_DIR / "03_inference_results.json", "w") as f:
            json.dump(report, f, indent=2)
        sys.exit(1)

    # Cargar ECGs de muestra
    sample_hea = list(SAMPLE_DIR.glob("*.hea"))
    ecgs = []
    for hea in sample_hea[:2]:
        try:
            ecg = load_ecg_wfdb(hea.with_suffix(""))
            ecgs.append({"source": hea.stem, "ecg": ecg, "real": True})
            print(f"  ECG real: {hea.stem}")
        except Exception as e:
            print(f"  No se pudo cargar {hea.stem}: {e}")

    while len(ecgs) < 2:
        idx = len(ecgs)
        ecgs.append({"source": f"synthetic_{idx}", "ecg": make_synthetic_ecg(seed=idx), "real": False})
        print(f"  ECG sintético (seed={idx})")

    # Preguntas de evaluación sí/no
    questions = [
        "Does this ECG show atrial fibrillation? Answer:",
        "Is the heart rate normal in this ECG? Answer:",
    ]

    inferences = []
    for item in ecgs[:2]:
        for q in questions[:2]:
            print(f"\n  ECG: {item['source']} | {q[:45]}...")
            res = get_logits_and_answer(model, tokenizer, item["ecg"], q, device)
            res["ecg_source"] = item["source"]
            res["question"] = q
            res["ecg_real"] = item["real"]
            inferences.append(res)

            if "yes_logit" in res:
                print(f"    logits: yes={res['yes_logit']:.3f} no={res['no_logit']:.3f} "
                      f"-> {res.get('predicted_from_logits', '?')}")
            if "generated_text" in res:
                print(f"    texto generado: '{res['generated_text']}'")
            if "forward_error" in res:
                print(f"    forward error: {res['forward_error']}")

    report["inferences"] = inferences
    report["vram_peak_gb"] = measure_vram()

    out = RESULTS_DIR / "03_inference_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    successful = sum(1 for r in inferences if r.get("forward_ok") or r.get("generate_ok"))
    print("\n" + "=" * 60)
    print(f"  Inferencias exitosas: {successful}/{len(inferences)}")
    print(f"  VRAM pico: {report.get('vram_peak_gb', 'N/A')} GB")
    print("=" * 60)
    print(f"\nResultados guardados en: {out}")

    if successful > 0:
        print("\nSiguiente paso: python scripts/04_test_hooks.py")
    else:
        print("\nRevisa los errores. Si VRAM insuficiente: --load-4bit")


if __name__ == "__main__":
    main()
