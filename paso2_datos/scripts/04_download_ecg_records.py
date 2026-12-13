"""
Paso 2 — Script 04: Descarga solo los registros ECG necesarios para los pares.

Lee resultados/pairs/ecg_ids_needed.json y descarga solo esos archivos
desde PhysioNet CDN con descargas concurrentes (20 hilos).

Cada registro = 2 archivos: {id:05d}_hr.hea + {id:05d}_hr.dat (~121 KB)
Guarda en: data/ptbxl/records500/{folder}/
"""

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from queue import Empty, Queue

PAIRS_DIR   = Path(__file__).parent.parent / "resultados" / "pairs"
RECORDS_DIR = Path(__file__).parent.parent / "data" / "ptbxl" / "records500"
RECORDS_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL   = "https://physionet.org/files/ptb-xl/1.0.3/records500"
N_WORKERS  = 20
TIMEOUT_S  = 60


def folder_for(ecg_id: int) -> str:
    return str((ecg_id // 1000) * 1000).zfill(5)


def download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        return True  # ya existe
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(dest, "wb") as f:
            f.write(r.read())
        return True
    except Exception:
        return False


def worker(queue: Queue, results: list, lock: threading.Lock):
    while True:
        try:
            ecg_id = queue.get(timeout=2)
        except Empty:
            break
        folder  = folder_for(ecg_id)
        stem    = f"{ecg_id:05d}_hr"
        ok      = True
        for ext in [".hea", ".dat"]:
            url  = f"{BASE_URL}/{folder}/{stem}{ext}"
            dest = RECORDS_DIR / folder / f"{stem}{ext}"
            if not download_file(url, dest):
                ok = False
        with lock:
            results.append(ok)
        queue.task_done()


def main():
    print("=" * 55)
    print("  DESCARGA DE REGISTROS ECG (CONCURRENTE)")
    print("=" * 55)

    ids_path = PAIRS_DIR / "ecg_ids_needed.json"
    if not ids_path.exists():
        print(f"ERROR: {ids_path} no existe. Ejecuta 03_build_pairs.py")
        sys.exit(1)

    with open(ids_path) as f:
        ecg_ids = json.load(f)

    # Filtrar los que ya están descargados
    pending = []
    for eid in ecg_ids:
        folder = folder_for(eid)
        dat = RECORDS_DIR / folder / f"{eid:05d}_hr.dat"
        if not (dat.exists() and dat.stat().st_size > 100):
            pending.append(eid)

    already = len(ecg_ids) - len(pending)
    print(f"  Total necesarios:  {len(ecg_ids):,}")
    print(f"  Ya descargados:    {already:,}")
    print(f"  Por descargar:     {len(pending):,}")
    est_mb = len(pending) * 121 / 1024
    print(f"  Espacio estimado:  {est_mb:.0f} MB")

    if not pending:
        print("  Todos ya descargados.")
        return

    print(f"\n  Usando {N_WORKERS} hilos paralelos...")
    queue   = Queue()
    results = []
    lock    = threading.Lock()

    for eid in pending:
        queue.put(eid)

    threads = [threading.Thread(target=worker, args=(queue, results, lock), daemon=True)
               for _ in range(N_WORKERS)]
    for t in threads:
        t.start()

    t0 = time.time()
    total = len(pending)
    while not queue.empty() or any(t.is_alive() for t in threads):
        done = len(results)
        pct  = done / total * 100 if total else 100
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        eta  = (total - done) / rate if rate > 0 else 0
        print(f"\r  {done:,}/{total:,} ({pct:.1f}%)  {rate:.1f} reg/s  ETA {eta:.0f}s   ",
              end="", flush=True)
        time.sleep(2)

    queue.join()
    for t in threads:
        t.join()

    n_ok   = sum(results)
    n_fail = total - n_ok
    elapsed = time.time() - t0
    print(f"\r  {total:,}/{total:,} completados en {elapsed:.0f}s" + " " * 20)

    if n_fail:
        print(f"  ADVERTENCIA: {n_fail} registros fallaron. Re-ejecuta para reintentar.")
    else:
        print(f"  OK — todos los registros descargados.")

    print(f"\nRegistros en: {RECORDS_DIR}")
    print("Siguiente: 05_validate_pairs.py")


if __name__ == "__main__":
    main()
