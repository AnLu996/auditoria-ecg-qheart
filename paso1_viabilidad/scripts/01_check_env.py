"""
Paso 1 — Script 01: Verificar entorno
Comprueba Python, PyTorch/CUDA, memoria y dependencias clave.
Guarda resultados/01_env_check.json
"""

import sys
import os
import json
import shutil
import platform
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)


def check_environment():
    result = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
    }

    # Disco
    disk = shutil.disk_usage(Path(__file__).anchor)
    result["disk_free_gb"] = round(disk.free / 1024**3, 2)
    result["disk_total_gb"] = round(disk.total / 1024**3, 2)

    # RAM
    try:
        import psutil
        vm = psutil.virtual_memory()
        result["ram_total_gb"] = round(vm.total / 1024**3, 2)
        result["ram_available_gb"] = round(vm.available / 1024**3, 2)
    except ImportError:
        result["ram_note"] = "psutil no instalado — instalar con: pip install psutil"

    # PyTorch y CUDA
    try:
        import torch
        result["torch_version"] = torch.__version__
        result["cuda_available"] = torch.cuda.is_available()

        if torch.cuda.is_available():
            result["cuda_version"] = torch.version.cuda
            result["cudnn_version"] = str(torch.backends.cudnn.version())
            result["gpu_count"] = torch.cuda.device_count()
            gpus = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpus.append({
                    "index": i,
                    "name": props.name,
                    "vram_total_gb": round(props.total_memory / 1024**3, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
            result["gpus"] = gpus
        else:
            result["cuda_note"] = (
                "CUDA no disponible. Verifica que el entorno conda se creó "
                "con 'conda env create -f setup/environment.yml' y que "
                "el driver NVIDIA está instalado."
            )
    except ImportError:
        result["torch"] = "NO INSTALADO"

    # Transformers stack
    for pkg in ["transformers", "peft", "accelerate", "bitsandbytes"]:
        try:
            mod = __import__(pkg.replace("-", "_"))
            result[pkg] = getattr(mod, "__version__", "instalado")
        except ImportError:
            result[pkg] = "NO INSTALADO"

    # Señales ECG
    try:
        import wfdb
        result["wfdb"] = wfdb.__version__
    except ImportError:
        result["wfdb"] = "NO INSTALADO"

    # HuggingFace Hub
    try:
        import huggingface_hub
        result["huggingface_hub"] = huggingface_hub.__version__
        token = os.environ.get("HF_TOKEN", "")
        result["hf_token_set"] = bool(token)
        if not token:
            result["hf_token_note"] = (
                "Falta HF_TOKEN. Configurar con: $env:HF_TOKEN = 'hf_xxx'"
            )
    except ImportError:
        result["huggingface_hub"] = "NO INSTALADO"

    return result


def print_summary(r):
    print("\n" + "=" * 50)
    print("  VERIFICACIÓN DE ENTORNO — PASO 1")
    print("=" * 50)

    ok = "\033[92m OK\033[0m"
    fail = "\033[91m FALTA\033[0m"

    checks = [
        ("PyTorch", r.get("torch_version") not in (None, "NO INSTALADO")),
        ("CUDA disponible", r.get("cuda_available", False)),
        ("transformers", r.get("transformers") not in (None, "NO INSTALADO")),
        ("peft", r.get("peft") not in (None, "NO INSTALADO")),
        ("accelerate", r.get("accelerate") not in (None, "NO INSTALADO")),
        ("bitsandbytes", r.get("bitsandbytes") not in (None, "NO INSTALADO")),
        ("wfdb", r.get("wfdb") not in (None, "NO INSTALADO")),
        ("HF_TOKEN", r.get("hf_token_set", False)),
    ]

    for name, passed in checks:
        status = ok if passed else fail
        print(f"  {name:<20}{status}")

    if r.get("gpus"):
        gpu = r["gpus"][0]
        print(f"\n  GPU: {gpu['name']}")
        print(f"  VRAM: {gpu['vram_total_gb']} GB")

    if "ram_total_gb" in r:
        print(f"  RAM total: {r['ram_total_gb']} GB")

    print(f"  Disco libre: {r['disk_free_gb']} GB")

    all_ok = all(p for _, p in checks)
    print("\n" + "=" * 50)
    if all_ok:
        print("  RESULTADO: Todo listo. Continúa con 02_download_weights.py")
    else:
        print("  RESULTADO: Faltan dependencias. Revisa los items marcados.")
    print("=" * 50 + "\n")


def main():
    print("Verificando entorno...")
    r = check_environment()

    out = RESULTS_DIR / "01_env_check.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)

    print_summary(r)
    print(f"Resultados guardados en: {out}")


if __name__ == "__main__":
    main()
