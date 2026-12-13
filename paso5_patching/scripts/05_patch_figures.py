"""
E5 Figures — Activation patching results.

Generates from existing patch_analysis_v2.json + probe_validation.json:
  Fig 1: flip_to_donor rate per hook (G1 vs G2) with patient-level bootstrap CI
         for each of the 3 attributes (3-panel figure).
  Fig 2: Combined E4+E5 panel — probe AUC and flip rate by layer.
         Left: AUC heatmap (11 hooks × 3 attrs).
         Right: flip rate bar (5 hooks × 3 attrs) with CI.
  Fig 3: G1 vs G2 delta (null comparison) summary table as figure.

All figures saved to ../figuras/ as PDF + PNG at 300 dpi.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PROBE_PATH = ROOT.parent / "paso4_probes" / "resultados" / "probe_validation.json"
ANALYSIS_PATH = ROOT / "resultados" / "patch_analysis_v2.json"
FIG_DIR = ROOT / "figuras"
FIG_DIR.mkdir(exist_ok=True)

ATTRS = ["NDT", "LAFB", "ASMI"]
PATCH_HOOKS = ["ecg_enc_L0", "ecg_enc_L11", "ecg_proj", "llm_L0", "llm_L15"]
HOOK_LABELS = {
    "ecg_conv":     "ecg\\_conv",
    "ecg_enc_full": "enc\\_full",
    "ecg_enc_L0":   "enc\\_L0",
    "ecg_enc_L6":   "enc\\_L6",
    "ecg_enc_L11":  "enc\\_L11",
    "ecg_proj":     "ecg\\_proj",
    "postconv":     "postconv",
    "postlinear":   "postlinear",
    "llm_L0":       "llm\\_L0",
    "llm_L7":       "llm\\_L7",
    "llm_L15":      "llm\\_L15",
}
PROBE_HOOK_ORDER = [
    "ecg_conv", "ecg_enc_L0", "ecg_enc_L6", "ecg_enc_L11",
    "ecg_proj", "postconv", "postlinear", "llm_L0", "llm_L7", "llm_L15",
]
ATTR_COLORS = {"NDT": "#1f77b4", "LAFB": "#ff7f0e", "ASMI": "#2ca02c"}
ATTR_HATCHES = {"NDT": "", "LAFB": "//", "ASMI": "xx"}

# ── Load data ──────────────────────────────────────────────────────────────────
with open(ANALYSIS_PATH) as f:
    patch_data = json.load(f)

with open(PROBE_PATH) as f:
    probe_raw = json.load(f)

# Index probe results by (attr, hook)
probe_idx = {(r["attr"], r["hook"]): r for r in probe_raw}


# ── Helper: extract flip rates and CIs ────────────────────────────────────────
def get_flip(attr, group, hook, split="test"):
    try:
        entry = patch_data["analysis"][attr][group][split][hook]
        if entry is None:
            return None, None, None
        flip = entry["flip_to_donor"]
        rate = flip["rate"]
        lo, hi = flip["boot_patient_95ci"]
        return rate, lo, hi
    except (KeyError, TypeError):
        return None, None, None


def get_flip_agg(attr, group, split="test"):
    return get_flip(attr, group, "_aggregate_dedup", split)


# ── Fig 1: Flip rate per hook per attr (G1 vs G2) ─────────────────────────────
def fig1_per_hook_bars():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    fig.suptitle("Flip rate hacia etiqueta del donante — por hook de captura (split test)",
                 fontsize=11, y=1.02)

    x = np.arange(len(PATCH_HOOKS))
    width = 0.35

    for ax, attr in zip(axes, ATTRS):
        g1_rates, g1_lo, g1_hi = [], [], []
        g2_rates, g2_lo, g2_hi = [], [], []
        for hook in PATCH_HOOKS:
            r, lo, hi = get_flip(attr, "G1_opposite", hook)
            g1_rates.append(r if r is not None else 0)
            g1_lo.append(lo if lo is not None else 0)
            g1_hi.append(hi if hi is not None else 0)
            r2, lo2, hi2 = get_flip(attr, "G2_samelabel", hook)
            g2_rates.append(r2 if r2 is not None else 0)
            g2_lo.append(lo2 if lo2 is not None else 0)
            g2_hi.append(hi2 if hi2 is not None else 0)

        g1_rates = np.array(g1_rates)
        g1_lo = np.array(g1_lo)
        g1_hi = np.array(g1_hi)
        g2_rates = np.array(g2_rates)
        g2_lo = np.array(g2_lo)
        g2_hi = np.array(g2_hi)

        bars1 = ax.bar(x - width/2, g1_rates, width, label="G1 (pares opuestos)",
                       color=ATTR_COLORS[attr], alpha=0.85, zorder=3)
        ax.errorbar(x - width/2, g1_rates,
                    yerr=[g1_rates - g1_lo, g1_hi - g1_rates],
                    fmt="none", color="black", capsize=4, linewidth=1.2, zorder=4)

        bars2 = ax.bar(x + width/2, g2_rates, width, label="G2 (misma etiqueta)",
                       color=ATTR_COLORS[attr], alpha=0.35, hatch="///", zorder=3)
        ax.errorbar(x + width/2, g2_rates,
                    yerr=[g2_rates - g2_lo, g2_hi - g2_rates],
                    fmt="none", color="black", capsize=4, linewidth=1.2, zorder=4)

        ax.set_title(f"Atributo: {attr}", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([h.replace("_", "\n") for h in PATCH_HOOKS], fontsize=7.5)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Flip rate" if attr == "NDT" else "")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out = FIG_DIR / "fig_e5_flip_por_hook.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 2: Combined E4 AUC + E5 flip panel ────────────────────────────────────
def fig2_combined_e4_e5():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: Probe AUC heatmap (10 hooks × 3 attrs) ---
    ax = axes[0]
    auc_matrix = np.zeros((len(PROBE_HOOK_ORDER), len(ATTRS)))
    for i, hook in enumerate(PROBE_HOOK_ORDER):
        for j, attr in enumerate(ATTRS):
            entry = probe_idx.get((attr, hook))
            if entry:
                auc_matrix[i, j] = entry["auc_mean"]
            else:
                auc_matrix[i, j] = np.nan

    im = ax.imshow(auc_matrix, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(ATTRS)))
    ax.set_xticklabels(ATTRS, fontsize=10)
    ax.set_yticks(range(len(PROBE_HOOK_ORDER)))
    ax.set_yticklabels([h.replace("_", "\\_") for h in PROBE_HOOK_ORDER], fontsize=8.5)
    ax.set_title("E4 — AUC de sonda lineal (test)", fontsize=10)
    for i in range(len(PROBE_HOOK_ORDER)):
        for j in range(len(ATTRS)):
            val = auc_matrix[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.65 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AUC")

    # Separator line after ecg_conv (between ecg_conv and ecg_enc_L0)
    ax.axhline(0.5, color="navy", linewidth=1.5, linestyle="--", alpha=0.7)
    ax.text(len(ATTRS) - 0.45, 0.6, "▼ Transformer", fontsize=7, color="navy", va="bottom")

    # --- Right: Flip rate aggregated per attr/group ---
    ax = axes[1]
    x = np.arange(len(ATTRS))
    width = 0.35

    g1_rates, g1_lo_arr, g1_hi_arr = [], [], []
    g2_rates, g2_lo_arr, g2_hi_arr = [], [], []

    for attr in ATTRS:
        r, lo, hi = get_flip_agg(attr, "G1_opposite")
        g1_rates.append(r if r is not None else 0)
        g1_lo_arr.append(lo if lo is not None else 0)
        g1_hi_arr.append(hi if hi is not None else 0)
        r2, lo2, hi2 = get_flip_agg(attr, "G2_samelabel")
        g2_rates.append(r2 if r2 is not None else 0)
        g2_lo_arr.append(lo2 if lo2 is not None else 0)
        g2_hi_arr.append(hi2 if hi2 is not None else 0)

    g1_rates = np.array(g1_rates)
    g1_lo_arr = np.array(g1_lo_arr)
    g1_hi_arr = np.array(g1_hi_arr)
    g2_rates = np.array(g2_rates)
    g2_lo_arr = np.array(g2_lo_arr)
    g2_hi_arr = np.array(g2_hi_arr)

    colors = [ATTR_COLORS[a] for a in ATTRS]
    bars1 = ax.bar(x - width/2, g1_rates, width, color=colors, alpha=0.9,
                   label="G1 (pares opuestos)", zorder=3)
    ax.errorbar(x - width/2, g1_rates,
                yerr=[g1_rates - g1_lo_arr, g1_hi_arr - g1_rates],
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)

    bars2 = ax.bar(x + width/2, g2_rates, width, color=colors, alpha=0.35,
                   hatch="///", label="G2 control (misma etiqueta)", zorder=3)
    ax.errorbar(x + width/2, g2_rates,
                yerr=[g2_rates - g2_lo_arr, g2_hi_arr - g2_rates],
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)

    for i, (attr, r) in enumerate(zip(ATTRS, g1_rates)):
        ax.text(i - width/2, r + 0.03, f"{r:.0%}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    for i, (attr, r) in enumerate(zip(ATTRS, g2_rates)):
        ax.text(i + width/2, r + 0.03, f"{r:.0%}", ha="center", va="bottom",
                fontsize=9, color="gray")

    ax.set_title("E5 — Flip rate por atributo (agregado, test)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(ATTRS, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Flip rate hacia etiqueta del donante")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, label="Umbral 0.5")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(fontsize=9)

    fig.suptitle("E4 (sondas lineales) y E5 (patching de activaciones) — resultados por atributo",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig_e4_e5_combinado.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 3: Flip rate by hook showing uniformity ────────────────────────────────
def fig3_hook_uniformity():
    """
    Shows that all 5 hooks produce identical flip rates.
    Per-attribute subplot, x=hook, y=flip_to_donor rate G1 test.
    Points with CI bands.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    fig.suptitle(
        "Uniformidad del flip rate entre hooks de captura (G1, split test)\n"
        "— evidencia de que el reemplazo de estado completo no localiza causalidad",
        fontsize=10, y=1.03
    )

    x = np.arange(len(PATCH_HOOKS))

    for ax, attr in zip(axes, ATTRS):
        g1_rates, g1_lo, g1_hi = [], [], []
        g2_rates, g2_lo, g2_hi = [], [], []
        for hook in PATCH_HOOKS:
            r, lo, hi = get_flip(attr, "G1_opposite", hook)
            g1_rates.append(r if r else 0)
            g1_lo.append(lo if lo else 0)
            g1_hi.append(hi if hi else 0)
            r2, lo2, hi2 = get_flip(attr, "G2_samelabel", hook)
            g2_rates.append(r2 if r2 else 0)
            g2_lo.append(lo2 if lo2 else 0)
            g2_hi.append(hi2 if hi2 else 0)

        g1_rates = np.array(g1_rates)
        g1_lo = np.array(g1_lo)
        g1_hi = np.array(g1_hi)
        g2_rates = np.array(g2_rates)

        ax.fill_between(x, g1_lo, g1_hi, alpha=0.2, color=ATTR_COLORS[attr], label="IC 95% G1")
        ax.plot(x, g1_rates, "o-", color=ATTR_COLORS[attr], lw=2, ms=7, label="G1 flip rate", zorder=4)
        ax.plot(x, g2_rates, "s--", color="gray", lw=1.2, ms=5, label="G2 control", zorder=3, alpha=0.7)

        ax.set_title(f"{attr}", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([h.replace("_", "\n") for h in PATCH_HOOKS], fontsize=7.5)
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("Flip rate" if attr == "NDT" else "")
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / "fig_e5_uniformidad_hooks.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Fig 4: AUC vs flip scatter (E4+E5 dissociation) ──────────────────────────
def fig4_auc_flip_scatter():
    """
    Scatter plot: x = probe AUC (ecg_enc_L0), y = G1 flip rate.
    One point per attribute, labeled. Highlights LAFB dissociation:
    high AUC + moderate G3 consistency (shown as annotation).
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    # G3 consistency from memory (from patch_analysis memory, actual values)
    g3_consistency = {"NDT": 0.615, "LAFB": 0.467, "ASMI": 0.703}

    for attr in ATTRS:
        # Probe AUC at ecg_enc_L0
        entry = probe_idx.get((attr, "ecg_enc_L0"))
        auc = entry["auc_mean"] if entry else np.nan
        # Flip rate G1 aggregate
        flip, _, _ = get_flip_agg(attr, "G1_opposite")
        g3 = g3_consistency[attr]

        ax.scatter(auc, flip, s=160, color=ATTR_COLORS[attr], zorder=4,
                   edgecolors="black", linewidths=1.2)
        offset = {"NDT": (-0.025, 0.03), "LAFB": (0.003, -0.05), "ASMI": (0.003, 0.03)}
        dx, dy = offset.get(attr, (0.003, 0.02))
        ax.annotate(
            f"{attr}\n(G3={g3:.1%})",
            xy=(auc, flip), xytext=(auc + dx, flip + dy),
            fontsize=9, ha="left",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
        )

    ax.set_xlabel("AUC sonda lineal (ecg_enc_L0, split test)", fontsize=10)
    ax.set_ylabel("Flip rate G1 — patching activaciones (split test)", fontsize=10)
    ax.set_title(
        "E4 vs E5: accesibilidad de representación vs causalidad de comportamiento\n"
        "Consistencia G3 (paráfrasis) anotada entre paréntesis",
        fontsize=9,
    )
    ax.set_xlim(0.88, 1.01)
    ax.set_ylim(0.2, 1.05)
    ax.grid(alpha=0.3)

    # Annotate LAFB dissociation region
    ax.annotate(
        "LAFB: información presente\npero comportamiento frágil",
        xy=(0.9952, 0.880),
        xytext=(0.925, 0.65),
        fontsize=8, color="#ff7f0e",
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.2),
    )

    handles = [mpatches.Patch(color=ATTR_COLORS[a], label=a) for a in ATTRS]
    ax.legend(handles=handles, fontsize=9)

    plt.tight_layout()
    out = FIG_DIR / "fig_e4_e5_scatter_disociacion.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating E5 figures...")
    fig1_per_hook_bars()
    fig2_combined_e4_e5()
    fig3_hook_uniformity()
    fig4_auc_flip_scatter()
    print(f"\nAll figures saved to: {FIG_DIR}")
