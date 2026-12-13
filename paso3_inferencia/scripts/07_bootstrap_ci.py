"""
Paso 7 — Intervalos de confianza para metricas comportamentales.

Metodos:
  - Wilson (analitico, para proporciones binomiales)
  - Bootstrap percentil 95% sobre los recuentos binarios disponibles

Uso:
    python scripts/07_bootstrap_ci.py
"""

import json
import math
import random
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "resultados"
METRICS_PATH = RESULTS_DIR / "metrics_extended_v2.json"
OUTPUT_PATH  = RESULTS_DIR / "confidence_intervals.json"

ATTRIBUTES = ["NDT", "LAFB", "ASMI"]
N_BOOTSTRAP = 10000
RANDOM_SEED = 42
Z95 = 1.96


def wilson_ci(k, n, z=Z95):
    """Wilson score interval para proporcion k/n."""
    if n == 0:
        return None, None
    p_hat = k / n
    center = (k + z**2 / 2) / (n + z**2)
    margin = z * math.sqrt(n * p_hat * (1 - p_hat) + z**2 / 4) / (n + z**2)
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_ci(successes, trials, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED):
    """
    Bootstrap percentil sobre una secuencia binaria de longitud `trials`
    con `successes` unos. Retorna (lo, hi) al 95%.
    """
    rng = random.Random(seed)
    # Construir la secuencia binaria
    seq = [1] * successes + [0] * (trials - successes)
    boot_props = []
    for _ in range(n_boot):
        s = sum(rng.choices(seq, k=trials))
        boot_props.append(s / trials)
    boot_props.sort()
    lo = boot_props[int(0.025 * n_boot)]
    hi = boot_props[int(0.975 * n_boot)]
    return lo, hi


def ci_entry(k, n):
    """Devuelve dict con p, Wilson CI y Bootstrap CI."""
    p = round(k / n, 4) if n > 0 else None
    wlo, whi = wilson_ci(k, n)
    blo, bhi = bootstrap_ci(k, n)
    return {
        "p":    p,
        "n":    n,
        "k":    k,
        "wilson_lo":    round(wlo, 4) if wlo is not None else None,
        "wilson_hi":    round(whi, 4) if whi is not None else None,
        "boot_lo":      round(blo, 4),
        "boot_hi":      round(bhi, 4),
    }


def main():
    print("=" * 60)
    print("  E7 — INTERVALOS DE CONFIANZA (Wilson + Bootstrap)")
    print("=" * 60)

    with open(METRICS_PATH) as f:
        data = json.load(f)
    attrs_data = data["attributes"]

    results = {}

    for attr in ATTRIBUTES:
        results[attr] = {}

        # G1 test: acc_both
        g1t = attrs_data[attr]["G1"]["test"]
        k_g1 = g1t["correct_both"]
        n_g1 = g1t["total"]
        results[attr]["G1_acc_both_test"] = ci_entry(k_g1, n_g1)
        print(f"\n{attr} G1 test acc_both: {k_g1}/{n_g1} = {k_g1/n_g1:.3f}", end="  ")
        lo, hi = wilson_ci(k_g1, n_g1)
        print(f"Wilson [{lo:.3f}, {hi:.3f}]")

        # G2 test: consistency = (both_yes + both_no) / total
        g2t = attrs_data[attr]["G2"]["test"]
        k_g2 = g2t["both_yes"] + g2t["both_no"]
        n_g2 = g2t["total"]
        results[attr]["G2_consistency_test"] = ci_entry(k_g2, n_g2)
        lo, hi = wilson_ci(k_g2, n_g2)
        print(f"{attr} G2 test consistency: {k_g2}/{n_g2} = {k_g2/n_g2:.3f}  Wilson [{lo:.3f}, {hi:.3f}]")

        # G3 ALL: consistency over ECGs
        g3a = attrs_data[attr]["G3"]["ALL"]
        k_g3 = g3a["consistent_ecgs"]
        n_g3 = g3a["total_ecgs"]
        results[attr]["G3_consistency_all"] = ci_entry(k_g3, n_g3)
        lo, hi = wilson_ci(k_g3, n_g3)
        print(f"{attr} G3 ALL consistency: {k_g3}/{n_g3} = {k_g3/n_g3:.3f}  Wilson [{lo:.3f}, {hi:.3f}]")

        # G3 ALL: correctness over ECGs
        k_g3c = g3a["correct_ecgs"]
        results[attr]["G3_correctness_all"] = ci_entry(k_g3c, n_g3)

    # Save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Guardado: {OUTPUT_PATH}")

    # Print summary table
    print("\n" + "=" * 72)
    print("  RESUMEN — IC 95% (Wilson)")
    print("=" * 72)
    print(f"  {'Metrica':<30} {'NDT':>22} {'LAFB':>22} {'ASMI':>22}")
    print("  " + "-" * 68)

    metrics_keys = [
        ("G1_acc_both_test",    "G1 acc\\_both (test)"),
        ("G2_consistency_test", "G2 consistencia (test)"),
        ("G3_consistency_all",  "G3 consistencia (ALL)"),
        ("G3_correctness_all",  "G3 corrección (ALL)"),
    ]
    for key, label in metrics_keys:
        row = f"  {label:<30}"
        for attr in ATTRIBUTES:
            v = results[attr][key]
            p  = v["p"]
            lo = v["wilson_lo"]
            hi = v["wilson_hi"]
            row += f"  {p:.3f} [{lo:.3f},{hi:.3f}]"
        print(row)


if __name__ == "__main__":
    main()
