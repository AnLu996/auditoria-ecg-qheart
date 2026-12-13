"""
Paso 1 — Script 02: Descargar pesos del modelo y datos de muestra.

Descarga:
  - Q-HEART (Manhph2211/Q-HEART) → data/models/qheart/   [repo público, ~5.7 GB]
  - 2 registros PTB-XL muestra   → data/sample/

Q-HEART es un repositorio PÚBLICO que incluye todos los pesos integrados en
pytorch_model.bin. No requiere HF_TOKEN ni aceptar ninguna licencia adicional.

Guarda: resultados/02_download_report.json
"""

import json
import sys
import time
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)

# Archivos del repositorio público Manhph2211/Q-HEART
QHEART_BASE_URL = "https://huggingface.co/Manhph2211/Q-HEART/resolve/main"
QHEART_FILES = [
    "config.json",
    "configuration_qheart.py",
    "modeling_qheart.py",
    "pytorch_model.bin",   # ~5.7 GB — el más pesado
]


# ---------------------------------------------------------------------------
# Descarga con barra de progreso
# ---------------------------------------------------------------------------

def download_file(url, dest_path, label=""):
    """Descarga un archivo por HTTP con progreso. Retoma si ya existe parcialmente."""
    import urllib.request

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Tamaño parcial existente (reanudación de descarga)
    existing = dest_path.stat().st_size if dest_path.exists() else 0

    headers = {}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0)) + existing
            total_mb = total / 1024**2 if total else 0

            mode = "ab" if existing else "wb"
            received = existing
            t0 = time.time()
            last_print = t0

            with open(dest_path, mode) as f:
                while True:
                    chunk = resp.read(1 << 20)  # 1 MB chunks
                    if not chunk:
                        break
                    f.write(chunk)
                    received += len(chunk)

                    now = time.time()
                    if now - last_print >= 5:
                        pct = received / total * 100 if total else 0
                        speed = (received - existing) / (now - t0) / 1024**2
                        done_mb = received / 1024**2
                        print(f"  {label}: {done_mb:.0f}/{total_mb:.0f} MB"
                              f"  ({pct:.1f}%)  {speed:.1f} MB/s")
                        last_print = now

    except Exception as e:
        # Si servidor no soporta Range, descargar desde 0
        if existing and "416" in str(e):
            existing = 0
            return download_file(url, dest_path, label)
        raise

    return dest_path


def download_qheart(report):
    """
    Descarga archivos de Q-HEART directamente desde HuggingFace CDN.
    Evita el SDK de huggingface_hub que tiene problemas con tokens cacheados.
    """
    dest = DATA_DIR / "models" / "qheart"
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n[Q-HEART] Destino: {dest}")
    print(f"[Q-HEART] Archivos a descargar: {QHEART_FILES}")

    downloaded = {}
    errors = {}

    for fname in QHEART_FILES:
        url = f"{QHEART_BASE_URL}/{fname}"
        out = dest / fname

        # Verificar si ya está completo
        if out.exists() and fname == "pytorch_model.bin" and out.stat().st_size > 5_000_000_000:
            print(f"  OK (ya existe): {fname}  {out.stat().st_size/1024**3:.2f} GB")
            downloaded[fname] = round(out.stat().st_size / 1024**3, 3)
            continue
        elif out.exists() and fname != "pytorch_model.bin" and out.stat().st_size > 100:
            print(f"  OK (ya existe): {fname}")
            downloaded[fname] = round(out.stat().st_size / 1024**2, 2)
            continue

        print(f"  Descargando: {fname}")
        try:
            download_file(url, out, label=fname)
            size = out.stat().st_size
            downloaded[fname] = round(size / (1024**3 if size > 1e9 else 1024**2), 3)
            unit = "GB" if size > 1e9 else "MB"
            print(f"  OK: {fname}  ({downloaded[fname]} {unit})")
        except Exception as e:
            errors[fname] = str(e)
            print(f"  ERROR {fname}: {e}")

    report["qheart_downloaded"] = downloaded
    report["qheart_errors"] = errors
    report["qheart_ok"] = "pytorch_model.bin" in downloaded and "config.json" in downloaded


def download_ptbxl_sample(report):
    """
    Descarga 2 registros de PTB-XL (500 Hz) directamente desde PhysioNet CDN.
    Se evita la API de wfdb que rechaza guiones bajos en nombres de archivo.
    Formato PhysioNet: cada registro tiene .hea (cabecera) y .dat (señal).
    """
    dest = DATA_DIR / "sample"
    dest.mkdir(parents=True, exist_ok=True)

    # PhysioNet CDN — acceso público, sin autenticación
    BASE = "https://physionet.org/files/ptb-xl/1.0.3/records500/00000"
    records = ["00001_hr", "00002_hr"]

    print(f"\n[PTB-XL] Descargando muestra en: {dest}")

    downloaded_records = []
    errors = []

    for rec in records:
        ok = True
        for ext in [".hea", ".dat"]:
            out = dest / f"{rec}{ext}"
            if out.exists() and out.stat().st_size > 0:
                continue
            url = f"{BASE}/{rec}{ext}"
            try:
                download_file(url, out, label=f"{rec}{ext}")
            except Exception as e:
                errors.append({"file": f"{rec}{ext}", "error": str(e)})
                print(f"  ERROR {rec}{ext}: {e}")
                ok = False
                break
        if ok:
            downloaded_records.append(rec)
            print(f"  OK: {rec}")

    report["ptbxl_sample_records"] = downloaded_records
    report["ptbxl_sample_errors"] = errors
    report["ptbxl_sample_ok"] = len(downloaded_records) > 0


def main():
    print("=" * 60)
    print("  DESCARGA DE PESOS — PASO 1")
    print("=" * 60)

    report = {
        "timestamp": datetime.now().isoformat(),
        "data_dir": str(DATA_DIR),
    }

    # wfdb solo necesario para cargar localmente los archivos descargados
    # La descarga de PTB-XL usa HTTP directo, no wfdb

    t0 = time.time()
    download_qheart(report)
    download_ptbxl_sample(report)

    # Si Q-HEART descargó correctamente, verificar tokenizador
    qheart_dest = DATA_DIR / "models" / "qheart"
    tok_files = list(qheart_dest.glob("tokenizer*")) + list(qheart_dest.glob("special_tokens*"))
    report["tokenizer_in_qheart"] = [f.name for f in tok_files]
    report["tokenizer_ok"] = len(tok_files) > 0

    elapsed = round(time.time() - t0, 1)
    out = RESULTS_DIR / "02_download_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"  Q-HEART descargado:    {report.get('qheart_ok', False)}")
    print(f"  Tokenizador bundled:   {report.get('tokenizer_ok', False)}")
    print(f"  PTB-XL muestra:        {report.get('ptbxl_sample_ok', False)}")
    print(f"  Tiempo total:          {elapsed}s")
    print("=" * 60)
    print(f"\nReporte guardado en: {out}")

    if report.get("qheart_ok") and report.get("ptbxl_sample_ok"):
        print("\nSiguiente paso: python scripts/03_first_inference.py")
    else:
        print("\nRevisa los errores antes de continuar.")
        if not report.get("qheart_ok"):
            print("  Q-HEART: comprueba conexión a internet o descarga manual:")
            print(f"  URL base: {QHEART_BASE_URL}/pytorch_model.bin")


if __name__ == "__main__":
    main()
