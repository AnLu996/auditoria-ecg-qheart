"""
Análisis limpio de resultados de patching (patch_results_v2.json).

- Separa val (exploratorio) de test (confirmatorio).
- Reporta las tres categorías de efecto por separado:
    match_donor:  la predicción final coincide con la etiqueta del donante
    flip_to_donor: cambió desde otra respuesta hacia la etiqueta del donante
    margin_shift:  el margen aumentó hacia la etiqueta del donante (sin importar flip)
  y delta_margin promedio (orienta la magnitud).
- Bootstrap por paciente para intervalos de confianza:
    cluster = pid_host (el receptor es quien recibe la intervención).
- Incluye resultados de identidad como sanity check.
- Interpretación del nulo para NDT ~47%: compara G1 vs G2 y discute
  si ~47% es distinto del G2 control (~23%).
- Nota sobre uniformidad: el reemplazo de estados completos transporta
  toda la información del donante, no solo la de esa capa.
"""
import json
import random
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH   = ROOT / "resultados" / "patch_results_v2.json"
IDENTITY_PATH  = ROOT / "resultados" / "patch_identity.json"
OUT_PATH       = ROOT / "resultados" / "patch_analysis_v2.json"

N_BOOT = 5000
BOOT_SEED = 42
HOOKS = ["ecg_enc_L0", "ecg_enc_L11", "ecg_proj", "llm_L0", "llm_L15"]
ATTRS = ["NDT", "LAFB", "ASMI"]
GROUPS = ["G1_opposite", "G2_samelabel"]


# ── Wilson score CI ───────────────────────────────────────────────────────────

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return round(center - spread, 4), round(center + spread, 4)


# ── patient-level bootstrap ───────────────────────────────────────────────────

def boot_patient_ci(records, metric_key, n_boot=N_BOOT, seed=BOOT_SEED):
    """
    Records: list of dicts, each with 'pid_host' and metric_key (bool).
    Clusters by pid_host: resample patients with replacement.
    """
    rng = random.Random(seed)
    patient_records = defaultdict(list)
    for r in records:
        patient_records[r["pid_host"]].append(r)
    patients = list(patient_records.keys())
    n_pat = len(patients)

    point = sum(r[metric_key] for r in records) / len(records) if records else float("nan")

    boot_stats = []
    for _ in range(n_boot):
        sampled = []
        for _ in range(n_pat):
            pid = rng.choice(patients)
            sampled.extend(patient_records[pid])
        stat = sum(r[metric_key] for r in sampled) / len(sampled)
        boot_stats.append(stat)

    boot_stats.sort()
    lo = boot_stats[int(0.025 * n_boot)]
    hi = boot_stats[int(0.975 * n_boot)]
    return round(point, 4), round(lo, 4), round(hi, 4)


def boot_patient_mean_ci(records, metric_key, n_boot=N_BOOT, seed=BOOT_SEED):
    """For continuous metrics (delta_margin)."""
    rng = random.Random(seed)
    patient_records = defaultdict(list)
    for r in records:
        patient_records[r["pid_host"]].append(r)
    patients = list(patient_records.keys())
    n_pat = len(patients)

    point = sum(r[metric_key] for r in records) / len(records) if records else float("nan")

    boot_stats = []
    for _ in range(n_boot):
        sampled = []
        for _ in range(n_pat):
            pid = rng.choice(patients)
            sampled.extend(patient_records[pid])
        stat = sum(r[metric_key] for r in sampled) / len(sampled)
        boot_stats.append(stat)

    boot_stats.sort()
    lo = boot_stats[int(0.025 * n_boot)]
    hi = boot_stats[int(0.975 * n_boot)]
    return round(point, 3), round(lo, 3), round(hi, 3)


# ── per-hook analysis ─────────────────────────────────────────────────────────

def analyze_subset(records, label):
    """Full analysis for a list of records (same attr/group/hook/split)."""
    n = len(records)
    if n == 0:
        return None

    n_pats = len(set(r["pid_host"] for r in records))

    # Three effect categories
    k_match = sum(r["match_donor"] for r in records)
    k_flip  = sum(r["flip_to_donor"] for r in records)
    k_mshift = sum(r["margin_shift"] for r in records)

    pt_match, lo_match, hi_match = boot_patient_ci(records, "match_donor")
    pt_flip,  lo_flip,  hi_flip  = boot_patient_ci(records, "flip_to_donor")
    pt_ms,    lo_ms,    hi_ms    = boot_patient_ci(records, "margin_shift")
    pt_dm,    lo_dm,    hi_dm    = boot_patient_mean_ci(records, "delta_margin")

    w_lo_m, w_hi_m = wilson_ci(k_match, n)
    w_lo_f, w_hi_f = wilson_ci(k_flip,  n)
    w_lo_s, w_hi_s = wilson_ci(k_mshift, n)

    return {
        "n": n,
        "n_patients": n_pats,
        "match_donor": {
            "k": k_match, "rate": round(k_match/n, 4),
            "wilson_95ci": [w_lo_m, w_hi_m],
            "boot_patient_95ci": [lo_match, hi_match],
        },
        "flip_to_donor": {
            "k": k_flip, "rate": round(k_flip/n, 4),
            "wilson_95ci": [w_lo_f, w_hi_f],
            "boot_patient_95ci": [lo_flip, hi_flip],
        },
        "margin_shift": {
            "k": k_mshift, "rate": round(k_mshift/n, 4),
            "wilson_95ci": [w_lo_s, w_hi_s],
            "boot_patient_95ci": [lo_ms, hi_ms],
        },
        "delta_margin_mean": {
            "mean": pt_dm,
            "boot_patient_95ci": [lo_dm, hi_dm],
        },
    }


# ── identity check ────────────────────────────────────────────────────────────

def analyze_identity(identity_records):
    n = len(identity_records)
    ok = sum(r["identity_ok"] for r in identity_records)
    max_delta_yes = max(abs(r["delta_yes"]) for r in identity_records)
    max_delta_no  = max(abs(r["delta_no"])  for r in identity_records)
    per_hook = {}
    for r in identity_records:
        h = r["hook"]
        per_hook.setdefault(h, []).append(r["identity_ok"])
    return {
        "n": n,
        "identity_ok": ok,
        "identity_ok_rate": round(ok / n, 4),
        "max_abs_delta_yes": round(max_delta_yes, 6),
        "max_abs_delta_no":  round(max_delta_no,  6),
        "per_hook": {h: {"ok": sum(v), "n": len(v)} for h, v in per_hook.items()},
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    with open(RESULTS_PATH) as f:
        raw = json.load(f)
    results_v2 = raw["results"]
    failures   = raw["failures"]
    coverage   = raw["coverage"]

    with open(IDENTITY_PATH) as f:
        identity = json.load(f)

    print(f"Loaded {len(results_v2)} records, {len(failures)} failures")
    print(f"Coverage: {coverage}")

    # Index by (attr, group, hook, split)
    index = defaultdict(list)
    for r in results_v2:
        key = (r["attr"], r["group"], r["hook"], r["split"])
        index[key].append(r)

    output = {
        "description": (
            "Patching analysis with patient-level bootstrap CI. "
            "Val split is exploratory; test split is confirmatory. "
            "Three effect metrics reported: match_donor (prediction = donor label), "
            "flip_to_donor (prediction changed toward donor label), "
            "margin_shift (margin increased toward donor label). "
            "Uniformity note: equal flip rates across hooks do NOT imply all hooks "
            "contribute equally causally. Full-state replacement transports all "
            "downstream information from the donor, making hook-level localization "
            "impossible with this method alone."
        ),
        "coverage": coverage,
        "failures": len(failures),
        "identity_check": analyze_identity(identity),
        "analysis": {},
        "null_comparison": {},
    }

    all_per_attr_group = {}

    for attr in ATTRS:
        output["analysis"][attr] = {}
        all_per_attr_group[attr] = {}
        for group in GROUPS:
            output["analysis"][attr][group] = {}
            all_per_attr_group[attr][group] = {}
            for split in ["val", "test"]:
                output["analysis"][attr][group][split] = {}
                all_per_attr_group[attr][group][split] = {}
                for hook in HOOKS:
                    recs = index[(attr, group, hook, split)]
                    res = analyze_subset(recs, f"{attr}/{group}/{hook}/{split}")
                    output["analysis"][attr][group][split][hook] = res

                # Aggregate across hooks (all hooks pooled per attr/group/split)
                # Note: same pair may appear 5 times (once per hook)
                # For overall, deduplicate by (eid_host, eid_donor, direction)
                all_recs = []
                seen_pairs = set()
                for hook in HOOKS:
                    for r in index[(attr, group, hook, split)]:
                        pk = (r["eid_host"], r["eid_donor"], r["direction"])
                        if pk not in seen_pairs:
                            seen_pairs.add(pk)
                            all_recs.append(r)

                agg = analyze_subset(all_recs, f"{attr}/{group}/ALL/{split}")
                output["analysis"][attr][group][split]["_aggregate_dedup"] = agg
                all_per_attr_group[attr][group][split] = agg

    # Null comparison: G1 vs G2 for NDT (is 47% different from G2 23%?)
    for attr in ATTRS:
        g1_test_dedup = all_per_attr_group[attr]["G1_opposite"]["test"]
        g2_test_dedup = all_per_attr_group[attr]["G2_samelabel"]["test"]
        if g1_test_dedup and g2_test_dedup:
            g1_flip = g1_test_dedup["flip_to_donor"]
            g2_flip = g2_test_dedup["flip_to_donor"]
            delta = round(g1_flip["rate"] - g2_flip["rate"], 4)
            output["null_comparison"][attr] = {
                "G1_flip_to_donor": g1_flip,
                "G2_flip_to_donor": g2_flip,
                "delta_G1_minus_G2": delta,
                "note": (
                    "G2 (same label) provides the null: how often does random patching flip "
                    "the prediction toward the donor when both have the same label? "
                    "If G1 is not substantially above G2, the causal effect is weak."
                ),
            }

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")

    # Print summary
    print("\n=== RESUMEN TEST (deduplicado por par, aggregate) ===")
    print(f"{'':5} {'G1 match':>10} {'G1 flip>D':>10} {'G1 marg':>10} | {'G2 match':>10} {'G2 flip>D':>10} {'G2 marg':>10} | dG1-G2 flip")
    for attr in ATTRS:
        g1 = all_per_attr_group[attr]["G1_opposite"]["test"]
        g2 = all_per_attr_group[attr]["G2_samelabel"]["test"]
        if g1 and g2:
            d = output["null_comparison"][attr]["delta_G1_minus_G2"]
            print(f"{attr:<5} "
                  f"{g1['match_donor']['rate']:>10.3f} "
                  f"{g1['flip_to_donor']['rate']:>10.3f} "
                  f"{g1['margin_shift']['rate']:>10.3f} | "
                  f"{g2['match_donor']['rate']:>10.3f} "
                  f"{g2['flip_to_donor']['rate']:>10.3f} "
                  f"{g2['margin_shift']['rate']:>10.3f} | "
                  f"{d:>+.3f}")

    print("\n=== IDENTIDAD ===")
    ident = output["identity_check"]
    print(f"  {ident['identity_ok']}/{ident['n']} identity OK | "
          f"max |Δyes|={ident['max_abs_delta_yes']:.2e} | "
          f"max |Δno|={ident['max_abs_delta_no']:.2e}")

    print("\n=== NULL: G1 vs G2 delta flip_to_donor (test) ===")
    import sys; sys.stdout.reconfigure(encoding='utf-8', errors='replace') if hasattr(sys.stdout, 'reconfigure') else None
    for attr in ATTRS:
        nc = output["null_comparison"].get(attr, {})
        if nc:
            print(f"  {attr}: G1={nc['G1_flip_to_donor']['rate']:.3f} "
                  f"G2={nc['G2_flip_to_donor']['rate']:.3f} "
                  f"Δ={nc['delta_G1_minus_G2']:+.3f} "
                  f"[G1 CI: {nc['G1_flip_to_donor']['boot_patient_95ci']}]")


if __name__ == "__main__":
    main()
