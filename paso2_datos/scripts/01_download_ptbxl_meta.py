"""
Paso 2 — Script 01: Descarga los metadatos de PTB-XL.

Descarga solo los CSV (< 6 MB total):
  ptbxl_database.csv   — 21 799 registros con scp_codes, strat_fold, patient_id
  scp_statements.csv   — 71 códigos SCP con categoría, descripción, ritmo/diagnóstico

Guarda en: data/ptbxl/metadata/
"""

import sys
import time
import urllib.request
from pathlib import Path

META_DIR = Path(__file__).parent.parent / "data" / "ptbxl" / "metadata"
META_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"

FILES = [
    "ptbxl_database.csv",
    "scp_statements.csv",
]


def download(url: str, dest: Path, label: str):
    if dest.exists() and dest.stat().st_size > 100:
        print(f"  Ya existe: {label}")
        return True
    print(f"  Descargando {label} ...", end=" ", flush=True)
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
        kb = dest.stat().st_size / 1024
        print(f"{kb:.0f} KB en {time.time()-t0:.1f}s")
        return True
    except Exception as e:
        print(f"ERROR: {e}")
        return False


def main():
    print("=" * 55)
    print("  DESCARGA METADATOS PTB-XL")
    print("=" * 55)
    ok = 0
    for fname in FILES:
        url = f"{BASE_URL}/{fname}"
        dest = META_DIR / fname
        if download(url, dest, fname):
            ok += 1

    print(f"\n{ok}/{len(FILES)} archivos descargados en {META_DIR}")
    if ok == len(FILES):
        print("OK — continua con 02_select_attributes.py")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
