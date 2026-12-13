"""
B5 — Análisis completo de E6 (oclusión de lead y ventana temporal) (CM2).

Lee occlusion_full.json (producido por 02_occlusion_full.py) y genera:
  1. Sensibilidad media por lead (promedio sobre ECGs correctamente predichos)
  2. Sensibilidad temporal media (curva sobre los 99 ventanas)
  3. Figuras: heatmap lead × atributo, curvas temporales por atributo
  4. Tablas de ranking de leads por atributo

Puede ejecutarse parcialmente si el checkpoint está en progreso.

Output: revision_q1/resultados/b5_e6_analysis.json
        revision_q1/resultados/figs/e6_lead_heatmap.png
        revision_q1/resultados/figs/e6_temporal_curves.png
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

BASE_DIR    = Path(__file__).parent.parent.parent
OCCLUSION_F = BASE_DIR / "paso7_occlusion" / "resultados" / "occlusion_full.json"
CKPT_F      = BASE_DIR / "paso7_occlusion" / "resultados" / "occlusion_full_ckpt.json"
OUT_DIR     = Path(__file__).parent.parent / "resultados"
FIGS_DIR    = OUT_DIR / "figs"
OUT_PATH    = OUT_DIR / "b5_e6_analysis.json"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

ATTRS      = ["NDT", "LAFB", "ASMI"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_results():
    """Load from final file or checkpoint, whichever is available."""
    if OCCLUSION_F.exists():
        print(f"Loading final results: {OCCLUSION_F}")
        path = OCCLUSION_F
    elif CKPT_F.exists():
        print(f"Loading checkpoint: {CKPT_F}")
        path = CKPT_F
    else:
        raise FileNotFoundError(f"Neither {OCCLUSION_F} nor {CKPT_F} found.")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["results"], data.get("config", {})


def compute_lead_sensitivities(results, attr):
    """Mean lead sensitivity over correctly-predicted ECGs for given attr."""
    recs = [r for r in results if r["attr"] == attr and r["correct"]]
    if not recs:
        return None
    lead_sens = np.array([r["lead_sensitivities"] for r in recs])
    return lead_sens.mean(axis=0), lead_sens.std(axis=0), len(recs)


def compute_temporal_sensitivities(results, attr):
    """Mean temporal sensitivity curve over correctly-predicted ECGs."""
    recs = [r for r in results if r["attr"] == attr and r["correct"]]
    if not recs:
        return None
    temp_sens = np.array([r["temporal_sensitivities"] for r in recs])
    centers   = recs[0]["temporal_window_centers_s"]
    return temp_sens.mean(axis=0), temp_sens.std(axis=0), np.array(centers), len(recs)


def plot_lead_heatmap(lead_means_by_attr, out_path):
    """Heatmap: rows = attributes, cols = leads."""
    n_attrs = len(ATTRS)
    matrix  = np.array([lead_means_by_attr[attr] for attr in ATTRS])

    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(12))
    ax.set_xticklabels(LEAD_NAMES, fontsize=10)
    ax.set_yticks(range(n_attrs))
    ax.set_yticklabels(ATTRS, fontsize=10)
    ax.set_xlabel("Lead enmascarado")
    ax.set_title("Sensibilidad de lead promedio (Δmargen, ECGs correctos)")
    plt.colorbar(im, ax=ax, label="Δmargen orientado")
    for i in range(n_attrs):
        for j in range(12):
            ax.text(j, i, f"{matrix[i, j]:+.3f}", ha="center", va="center",
                    fontsize=7, color="black")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_temporal_curves(temporal_by_attr, out_path):
    """Line plot: temporal sensitivity curves by attribute."""
    colors = {"NDT": "#2196F3", "LAFB": "#4CAF50", "ASMI": "#F44336"}
    fig, ax = plt.subplots(figsize=(10, 4))
    for attr, (mean, std, centers, n) in temporal_by_attr.items():
        ax.plot(centers, mean, label=f"{attr} (n={n})", color=colors.get(attr))
        ax.fill_between(centers, mean - std, mean + std,
                        alpha=0.15, color=colors.get(attr))
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Centro de ventana (s)")
    ax.set_ylabel("Δmargen orientado promedio")
    ax.set_title("Sensibilidad temporal por ventana de oclusión (100 muestras, stride 50)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    results, config = load_results()
    print(f"Loaded {len(results)} ECG records  config={config}")

    # Summary by attr
    attr_counts = defaultdict(lambda: {"total": 0, "correct": 0, "yes": 0, "no": 0})
    for r in results:
        a = r["attr"]
        attr_counts[a]["total"] += 1
        if r["correct"]:
            attr_counts[a]["correct"] += 1
        attr_counts[a][r["label"]] += 1

    for attr, c in attr_counts.items():
        print(f"  {attr}: {c['total']} ECGs (yes={c['yes']}, no={c['no']}), "
              f"correct={c['correct']} ({c['correct']/c['total']:.1%})")

    lead_means_by_attr = {}
    temporal_by_attr   = {}
    out_stats = {}

    for attr in ATTRS:
        # Lead
        ls = compute_lead_sensitivities(results, attr)
        if ls is not None:
            mean, std, n = ls
            lead_means_by_attr[attr] = mean
            ranked = sorted(range(12), key=lambda i: -abs(mean[i]))
            top3   = ranked[:3]
            print(f"\n{attr} top-3 leads: " +
                  ", ".join(f"{LEAD_NAMES[i]} ({mean[i]:+.4f})" for i in top3))
            out_stats[attr] = {
                "n_correct_ecgs": n,
                "accuracy": round(attr_counts[attr]["correct"] / attr_counts[attr]["total"], 4),
                "lead_sensitivities_mean": [round(float(x), 5) for x in mean],
                "lead_sensitivities_std":  [round(float(x), 5) for x in std],
                "lead_ranking": [LEAD_NAMES[i] for i in ranked],
            }
        # Temporal
        ts = compute_temporal_sensitivities(results, attr)
        if ts is not None:
            mean, std, centers, n = ts
            temporal_by_attr[attr] = (mean, std, centers, n)
            out_stats[attr]["temporal_sensitivities_mean"] = [round(float(x), 5) for x in mean]
            out_stats[attr]["temporal_sensitivities_std"]  = [round(float(x), 5) for x in std]
            out_stats[attr]["temporal_window_centers_s"]   = [round(float(x), 4) for x in centers]

    # Figures
    if lead_means_by_attr:
        plot_lead_heatmap(lead_means_by_attr, FIGS_DIR / "e6_lead_heatmap.png")
    if temporal_by_attr:
        plot_temporal_curves(temporal_by_attr, FIGS_DIR / "e6_temporal_curves.png")

    out = {"config": config, "attr_counts": {k: dict(v) for k, v in attr_counts.items()},
           "stats": out_stats}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
