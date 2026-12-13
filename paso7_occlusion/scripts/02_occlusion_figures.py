"""
E6 Figures — Occlusion sensitivity maps.

Generates from occlusion_pilot.json:
  Fig 1: Lead sensitivity heatmap (12 leads × 3 attrs).
         Each cell = mean Δ_oriented_margin across pilot ECGs of that attr.
         Positive = occluding that lead reduces model confidence in correct answer.
  Fig 2: Temporal sensitivity profile (time × Δ_margin).
         One subplot per attr, with positive/negative ECGs shown separately.
  Fig 3: Per-ECG lead sensitivity bars (top contributing leads per attr).
  Fig 4: Summary table (all ECGs: attr, label, correct, baseline_margin,
         max_lead_sensitivity, max_temporal_sensitivity)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "resultados" / "occlusion_pilot.json"
FIG_DIR = ROOT / "figuras"
FIG_DIR.mkdir(exist_ok=True)

ATTRS = ["NDT", "LAFB", "ASMI"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ATTR_COLORS = {"NDT": "#1f77b4", "LAFB": "#ff7f0e", "ASMI": "#2ca02c"}
LABEL_STYLES = {"yes": "-", "no": "--"}


def load():
    with open(IN_PATH) as f:
        d = json.load(f)
    return d["config"], d["results"]


# ── Fig 1: Lead sensitivity heatmap ───────────────────────────────────────────
def fig1_lead_heatmap(results):
    # Build matrix: [n_attrs, n_leads], mean Δ_oriented
    matrix = np.zeros((len(ATTRS), 12))
    counts = np.zeros((len(ATTRS), 12))
    for rec in results:
        ai = ATTRS.index(rec["attr"])
        for li, delta in enumerate(rec["lead_sensitivities"]):
            matrix[ai, li] += delta
            counts[ai, li] += 1
    # Avoid division by zero
    counts[counts == 0] = 1
    matrix /= counts

    fig, ax = plt.subplots(figsize=(12, 4))
    vmax = np.abs(matrix).max() + 0.01
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(12))
    ax.set_xticklabels(LEAD_NAMES, fontsize=10)
    ax.set_yticks(range(len(ATTRS)))
    ax.set_yticklabels(ATTRS, fontsize=11)
    ax.set_title(
        "E6 — Sensibilidad por derivación (Δ margen orientado, media piloto)\n"
        "Positivo = ocluir esta derivación reduce confianza en la respuesta correcta",
        fontsize=10,
    )
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Δ margen orientado")

    # Annotate cells
    for i in range(len(ATTRS)):
        for j in range(12):
            val = matrix[i, j]
            color = "white" if abs(val) > vmax * 0.6 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                    fontsize=7.5, color=color)

    plt.tight_layout()
    out = FIG_DIR / "fig_e6_lead_heatmap.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 2: Temporal sensitivity profiles ──────────────────────────────────────
def fig2_temporal_profiles(results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    fig.suptitle(
        "E6 — Perfil de sensibilidad temporal (oclusión deslizante, ventana=0.2 s)\n"
        "Positivo = ocluir esa ventana temporal reduce confianza en respuesta correcta",
        fontsize=10, y=1.02,
    )

    for ax, attr in zip(axes, ATTRS):
        attr_recs = [r for r in results if r["attr"] == attr]
        if not attr_recs:
            ax.set_title(f"{attr} (sin datos)")
            continue

        # Time axis from first record
        t_centers = attr_recs[0]["temporal_window_centers_s"]

        for rec in attr_recs:
            ts = rec["temporal_sensitivities"]
            linestyle = LABEL_STYLES.get(rec["label"], "-")
            alpha = 0.9 if rec["correct"] else 0.4
            label_str = f"ecg={rec['ecg_id']} ({rec['label']})"
            ax.plot(t_centers, ts, linestyle=linestyle,
                    color=ATTR_COLORS[attr], alpha=alpha, linewidth=1.0,
                    label=label_str)

        # Mean across all ECGs
        all_ts = np.array([r["temporal_sensitivities"] for r in attr_recs])
        mean_ts = all_ts.mean(axis=0)
        ax.plot(t_centers, mean_ts, color="black", linewidth=2.0,
                label="Media", zorder=10)

        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(f"{attr}", fontsize=10)
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Δ margen orientado" if attr == "NDT" else "")
        ax.legend(fontsize=6, loc="upper right", ncol=1)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    out = FIG_DIR / "fig_e6_temporal_profiles.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 3: Per-attr top-lead bar chart ────────────────────────────────────────
def fig3_top_leads(results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    fig.suptitle(
        "E6 — Sensibilidad por derivación (media por atributo)",
        fontsize=10,
    )

    for ax, attr in zip(axes, ATTRS):
        attr_recs = [r for r in results if r["attr"] == attr]
        if not attr_recs:
            ax.set_title(f"{attr} (sin datos)")
            continue

        mean_lead = np.mean([r["lead_sensitivities"] for r in attr_recs], axis=0)
        order = np.argsort(-mean_lead)  # sort by descending sensitivity

        colors = [ATTR_COLORS[attr] if s >= 0 else "#d62728" for s in mean_lead[order]]
        ax.bar(range(12), mean_lead[order], color=colors, alpha=0.85, zorder=3)
        ax.set_xticks(range(12))
        ax.set_xticklabels([LEAD_NAMES[i] for i in order], fontsize=9)
        ax.set_title(f"{attr}", fontsize=10)
        ax.set_ylabel("Δ margen orientado" if attr == "NDT" else "")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)

        # Annotate top-2
        for rank in range(min(2, 12)):
            li = order[rank]
            ax.text(rank, mean_lead[li] + 0.002,
                    f"{mean_lead[li]:+.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / "fig_e6_top_leads.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 4: Summary scatter (baseline_margin vs max_sensitivity) ───────────────
def fig4_summary_scatter(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for rec in results:
        m = rec["baseline_margin"]
        max_lead = max(abs(x) for x in rec["lead_sensitivities"])
        color = ATTR_COLORS[rec["attr"]]
        marker = "o" if rec["label"] == "yes" else "s"
        ax.scatter(m, max_lead, color=color, marker=marker, s=80,
                   alpha=0.9, edgecolors="black", linewidths=0.7, zorder=3)
    ax.set_xlabel("Margen orientado (baseline)")
    ax.set_ylabel("Máx |Δ| sensibilidad de derivación")
    ax.set_title("Margen vs sensibilidad de derivación")
    ax.grid(alpha=0.3)
    handles = [mpatches.Patch(color=ATTR_COLORS[a], label=a) for a in ATTRS]
    handles += [plt.Line2D([0], [0], marker="o", color="gray", label="label=yes", ls=""),
                plt.Line2D([0], [0], marker="s", color="gray", label="label=no", ls="")]
    ax.legend(handles=handles, fontsize=8)

    ax = axes[1]
    for rec in results:
        m = rec["baseline_margin"]
        max_temp = max(abs(x) for x in rec["temporal_sensitivities"])
        color = ATTR_COLORS[rec["attr"]]
        marker = "o" if rec["label"] == "yes" else "s"
        ax.scatter(m, max_temp, color=color, marker=marker, s=80,
                   alpha=0.9, edgecolors="black", linewidths=0.7, zorder=3)
    ax.set_xlabel("Margen orientado (baseline)")
    ax.set_ylabel("Máx |Δ| sensibilidad temporal")
    ax.set_title("Margen vs sensibilidad temporal")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "E6 — Relación entre confianza del modelo y sensibilidad a oclusión",
        fontsize=11,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig_e6_margin_vs_sensitivity.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Summary stats ─────────────────────────────────────────────────────────────
def print_summary(results):
    print(f"\n{'='*60}")
    print(f"{'attr':6} {'ecg_id':8} {'label':5} {'pred':5} {'ok':3} "
          f"{'base_m':8} {'top_lead':10} {'lead_Δ':8} {'max_tΔ':8}")
    print(f"{'-'*60}")
    for rec in sorted(results, key=lambda r: (r["attr"], r["label"])):
        lead_s = rec["lead_sensitivities"]
        top_li = max(range(12), key=lambda i: abs(lead_s[i]))
        max_ts = max(abs(x) for x in rec["temporal_sensitivities"])
        print(f"{rec['attr']:6} {rec['ecg_id']:8} {rec['label']:5} "
              f"{rec['prediction']:5} {'Y' if rec['correct'] else 'N':3} "
              f"{rec['baseline_margin']:+8.3f} "
              f"{LEAD_NAMES[top_li]:10} {lead_s[top_li]:+8.4f} {max_ts:8.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config, results = load()
    print(f"Loaded {len(results)} occlusion records")
    print(f"Config: {config}")

    correct_pct = sum(r["correct"] for r in results) / len(results) * 100 if results else 0
    print(f"Accuracy on pilot set: {correct_pct:.1f}%")

    print_summary(results)
    fig1_lead_heatmap(results)
    fig2_temporal_profiles(results)
    fig3_top_leads(results)
    fig4_summary_scatter(results)
    print(f"\nAll figures saved to: {FIG_DIR}")
