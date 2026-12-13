"""
Analysis of E5 extended results (ecg_conv + ecg_enc_L6).

Compares flip rates of new hooks against original 5 hooks to test
whether the ecg_conv's low probe AUC (~0.52-0.60) corresponds to
a lower flip rate in activation patching.

Reads: patch_results_v2_extended.json
       patch_analysis_v2.json  (for original hooks)
Writes: patch_analysis_extended.json
        figuras/fig_e5_all_hooks.png  (all 7 hooks)
"""
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT         = Path(__file__).parent.parent
EXTENDED_IN  = ROOT / "resultados" / "patch_results_v2_extended.json"
ORIGINAL_IN  = ROOT / "resultados" / "patch_analysis_v2.json"
PROBE_IN     = ROOT.parent / "paso4_probes" / "resultados" / "probe_validation.json"
OUT_PATH     = ROOT / "resultados" / "patch_analysis_extended.json"
FIG_DIR      = ROOT / "figuras"
FIG_DIR.mkdir(exist_ok=True)

ATTRS   = ["NDT", "LAFB", "ASMI"]
GROUPS  = ["G1_opposite", "G2_samelabel"]
N_BOOT  = 5000
SEED    = 42

HOOK_ORDER = [
    "ecg_conv", "ecg_enc_L0", "ecg_enc_L6", "ecg_enc_L11",
    "ecg_proj", "llm_L0", "llm_L15",
]
HOOK_SHORT = {
    "ecg_conv":   "ecg_conv",
    "ecg_enc_L0": "enc_L0",
    "ecg_enc_L6": "enc_L6",
    "ecg_enc_L11":"enc_L11",
    "ecg_proj":   "ecg_proj",
    "llm_L0":     "llm_L0",
    "llm_L15":    "llm_L15",
}
ATTR_COLORS = {"NDT": "#1f77b4", "LAFB": "#ff7f0e", "ASMI": "#2ca02c"}


# ── Bootstrap CI ──────────────────────────────────────────────────────────────
def boot_patient_ci(records, key, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    by_pat = defaultdict(list)
    for r in records:
        by_pat[r["pid_host"]].append(r)
    patients = list(by_pat.keys())
    n_pat = len(patients)

    point = sum(r[key] for r in records) / len(records) if records else float("nan")
    boots = []
    for _ in range(n_boot):
        sampled = []
        for _ in range(n_pat):
            pid = rng.choice(patients)
            sampled.extend(by_pat[pid])
        boots.append(sum(r[key] for r in sampled) / len(sampled))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return round(point, 4), round(lo, 4), round(hi, 4)


# ── Load data ──────────────────────────────────────────────────────────────────
def load():
    with open(EXTENDED_IN) as f:
        ext = json.load(f)
    with open(ORIGINAL_IN) as f:
        orig = json.load(f)
    with open(PROBE_IN) as f:
        probes_raw = json.load(f)
    probe_idx = {(r["attr"], r["hook"]): r for r in probes_raw}
    return ext["results"], orig, probe_idx


# ── Main analysis ──────────────────────────────────────────────────────────────
def analyze(ext_results, orig_analysis, probe_idx):
    # Index extended results
    index = defaultdict(list)
    for r in ext_results:
        # Deduplicate: use first occurrence per (eid_host, eid_donor, dir, hook)
        key = (r["attr"], r["group"], r["hook"], r["split"])
        index[key].append(r)

    # Dedup by pair
    def dedup(recs):
        seen = set()
        out = []
        for r in recs:
            pk = (r["eid_host"], r["eid_donor"], r["direction"])
            if pk not in seen:
                seen.add(pk)
                out.append(r)
        return out

    output = {}
    for attr in ATTRS:
        output[attr] = {}
        for group in GROUPS:
            output[attr][group] = {}
            for split in ["val", "test"]:
                recs_all = []
                for hook in ["ecg_conv", "ecg_enc_L6"]:
                    recs_all.extend(index[(attr, group, hook, split)])
                deduped = dedup(recs_all)
                if deduped:
                    p, lo, hi = boot_patient_ci(deduped, "flip_to_donor")
                    ms_p, ms_lo, ms_hi = boot_patient_ci(deduped, "margin_shift")
                    output[attr][group][split] = {
                        "n": len(deduped),
                        "n_patients": len(set(r["pid_host"] for r in deduped)),
                        "flip_to_donor": {"rate": p, "boot_95ci": [lo, hi]},
                        "margin_shift":  {"rate": ms_p, "boot_95ci": [ms_lo, ms_hi]},
                    }
                    # Per hook
                    for hook in ["ecg_conv", "ecg_enc_L6"]:
                        recs_h = dedup(index[(attr, group, hook, split)])
                        if recs_h:
                            hp, hlo, hhi = boot_patient_ci(recs_h, "flip_to_donor")
                            output[attr][group][split][hook] = {
                                "n": len(recs_h),
                                "flip_to_donor": {"rate": hp, "boot_95ci": [hlo, hhi]},
                            }

    return output


# ── Figure: all 7 hooks ────────────────────────────────────────────────────────
def fig_all_hooks(ext_analysis, orig_analysis, probe_idx):
    # Collect flip rates from original analysis (from _aggregate_dedup per hook)
    # and from extended analysis (per hook)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    fig.suptitle(
        "E5 — Flip rate por hook de captura (G1 y G2, split test)\n"
        "con AUC de sonda lineal superpuesto (escala secundaria)",
        fontsize=10, y=1.02,
    )

    orig_hooks = ["ecg_enc_L0", "ecg_enc_L11", "ecg_proj", "llm_L0", "llm_L15"]

    for ax, attr in zip(axes, ATTRS):
        g1_rates, g1_lo, g1_hi = [], [], []
        g2_rates, g2_lo, g2_hi = [], [], []
        aucs = []
        present_hooks = []

        for hook in HOOK_ORDER:
            if hook in orig_hooks:
                # From original analysis per-hook
                try:
                    r = orig_analysis["analysis"][attr]["G1_opposite"]["test"][hook]
                    g1_rates.append(r["flip_to_donor"]["rate"])
                    ci = r["flip_to_donor"]["boot_patient_95ci"]
                    g1_lo.append(ci[0]); g1_hi.append(ci[1])
                except (KeyError, TypeError):
                    g1_rates.append(float("nan")); g1_lo.append(float("nan")); g1_hi.append(float("nan"))
                try:
                    r2 = orig_analysis["analysis"][attr]["G2_samelabel"]["test"][hook]
                    g2_rates.append(r2["flip_to_donor"]["rate"])
                    ci2 = r2["flip_to_donor"]["boot_patient_95ci"]
                    g2_lo.append(ci2[0]); g2_hi.append(ci2[1])
                except (KeyError, TypeError):
                    g2_rates.append(float("nan")); g2_lo.append(float("nan")); g2_hi.append(float("nan"))
            else:
                # From extended analysis per-hook
                try:
                    r = ext_analysis[attr]["G1_opposite"]["test"][hook]
                    g1_rates.append(r["flip_to_donor"]["rate"])
                    ci = r["flip_to_donor"]["boot_95ci"]
                    g1_lo.append(ci[0]); g1_hi.append(ci[1])
                except (KeyError, TypeError):
                    g1_rates.append(float("nan")); g1_lo.append(float("nan")); g1_hi.append(float("nan"))
                try:
                    r2 = ext_analysis[attr]["G2_samelabel"]["test"].get(hook, {})
                    g2_rates.append(r2.get("flip_to_donor", {}).get("rate", float("nan")))
                    ci2 = r2.get("flip_to_donor", {}).get("boot_95ci", [float("nan"), float("nan")])
                    g2_lo.append(ci2[0]); g2_hi.append(ci2[1])
                except (KeyError, TypeError):
                    g2_rates.append(float("nan")); g2_lo.append(float("nan")); g2_hi.append(float("nan"))

            # Probe AUC
            probe = probe_idx.get((attr, hook))
            aucs.append(probe["auc_mean"] if probe else float("nan"))
            present_hooks.append(HOOK_SHORT[hook])

        x = np.arange(len(HOOK_ORDER))
        g1_rates = np.array(g1_rates, dtype=float)
        g1_lo    = np.array(g1_lo,    dtype=float)
        g1_hi    = np.array(g1_hi,    dtype=float)
        g2_rates = np.array(g2_rates, dtype=float)
        aucs     = np.array(aucs,     dtype=float)

        # Bars: flip rate G1
        valid_g1 = ~np.isnan(g1_rates)
        bars = ax.bar(x[valid_g1], g1_rates[valid_g1], 0.5,
                      color=ATTR_COLORS[attr], alpha=0.85, label="G1 flip rate", zorder=3)
        ax.errorbar(x[valid_g1], g1_rates[valid_g1],
                    yerr=[g1_rates[valid_g1] - g1_lo[valid_g1],
                          g1_hi[valid_g1] - g1_rates[valid_g1]],
                    fmt="none", color="black", capsize=4, lw=1.2, zorder=4)
        # G2 dots
        valid_g2 = ~np.isnan(g2_rates)
        ax.plot(x[valid_g2], g2_rates[valid_g2], "s",
                color="gray", ms=5, alpha=0.7, label="G2 control", zorder=5)

        # Secondary axis: probe AUC
        ax2 = ax.twinx()
        valid_auc = ~np.isnan(aucs)
        ax2.plot(x[valid_auc], aucs[valid_auc], "D--",
                 color="#d62728", ms=5, lw=1.5, label="Probe AUC", zorder=6)
        ax2.set_ylim(0.4, 1.1)
        if attr == "ASMI":
            ax2.set_ylabel("AUC sonda lineal", color="#d62728")
            ax2.tick_params(axis="y", colors="#d62728")
        else:
            ax2.tick_params(axis="y", colors="#d62728", labelbottom=False)
            ax2.set_yticks([])

        # Separator between ecg_conv and enc_L0
        ax.axvline(0.5, color="navy", linestyle="--", linewidth=1, alpha=0.5)
        ax.text(0.55, 0.9, "Transformer ▶", fontsize=6.5, color="navy",
                transform=ax.get_xaxis_transform())

        ax.set_title(f"{attr}", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(present_hooks, fontsize=7.5, rotation=25, ha="right")
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("Flip rate" if attr == "NDT" else "")
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.grid(axis="y", alpha=0.25)

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        if attr == "NDT":
            ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right")

    plt.tight_layout()
    out = FIG_DIR / "fig_e5_all_hooks.png"
    plt.savefig(out, bbox_inches="tight", dpi=300)
    print(f"Saved: {out}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ext_results, orig_analysis, probe_idx = load()
    print(f"Extended results: {len(ext_results)} records")
    print(f"Hooks: {set(r['hook'] for r in ext_results)}")

    ext_analysis = analyze(ext_results, orig_analysis, probe_idx)

    with open(OUT_PATH, "w") as f:
        json.dump(ext_analysis, f, indent=2)
    print(f"Saved: {OUT_PATH}")

    # Print summary
    print("\n=== Extended hooks — test split ===")
    for attr in ATTRS:
        for group in GROUPS:
            d = ext_analysis.get(attr, {}).get(group, {}).get("test", {})
            if not d:
                continue
            flip = d.get("flip_to_donor", {})
            for hook in ["ecg_conv", "ecg_enc_L6"]:
                hd = d.get(hook, {})
                hflip = hd.get("flip_to_donor", {})
                probe = probe_idx.get((attr, hook))
                auc = probe["auc_mean"] if probe else float("nan")
                print(f"  {attr:5} {group:14} {hook:12} "
                      f"flip={hflip.get('rate', float('nan')):.3f} "
                      f"CI={hflip.get('boot_95ci', ['?','?'])}  "
                      f"probe_auc={auc:.4f}")

    fig_all_hooks(ext_analysis, orig_analysis, probe_idx)
    print("\nDone.")
