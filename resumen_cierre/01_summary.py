"""
Resumen de cierre de experimentos.

Agrega resultados de B1/B2, sondas (semillas + permutación), patching v2,
bootstrap por paciente, e identidad. Produce closing_summary.json.

Estructura de salida por experimento:
  - configuración (atributos, n, semillas, etc.)
  - pacientes, registros y ejemplos evaluados
  - resultados y controles
  - intervalos de incertidumbre (Wilson + bootstrap por paciente)
  - archivos de evidencia
  - limitaciones y advertencias
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT  = BASE / "resumen_cierre" / "closing_summary.json"

ATTRS = ["NDT", "LAFB", "ASMI"]


def load(path):
    with open(path) as f:
        return json.load(f)


def r4(x):
    return round(x, 4) if isinstance(x, float) else x


# ── Helpers ───────────────────────────────────────────────────────────────────

def ci_str(ci):
    if ci and len(ci) == 2:
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    return "N/A"


# ── 1. G1/G2/G3 behavioral metrics ───────────────────────────────────────────

def build_behavioral(boot_path):
    bp = load(boot_path)
    out = {}
    for r in bp:
        attr = r["attr"]
        m    = r["metric"]
        out.setdefault(attr, {})[m] = r
    return out


# ── 2. B1/B2 baselines ───────────────────────────────────────────────────────

def build_baselines(baselines_path):
    d = load(baselines_path)
    cmp = {r["attr"]: r for r in d["comparison_g1_test"]}
    return cmp


# ── 3. Probes (original + seeds validation) ──────────────────────────────────

def build_probes(probe_results_path, probe_seeds_path=None):
    pr = load(probe_results_path)
    seeds = load(probe_seeds_path) if probe_seeds_path and Path(probe_seeds_path).exists() else None

    out = {}
    for attr in ATTRS:
        out[attr] = {}
        for hook, splits in pr.get(attr, {}).items():
            test_auc = splits.get("test", {}).get("auc")
            train_auc = splits.get("train", {}).get("auc")
            entry = {
                "train_auc": r4(train_auc),
                "test_auc":  r4(test_auc),
                "n_test":    splits.get("test", {}).get("n"),
            }
            if seeds and attr in seeds["results"] and hook in seeds["results"][attr]:
                sv = seeds["results"][attr][hook]
                entry["seeds"] = sv["seeds"]
                entry["test_auc_mean"] = sv["auc"]["test"]["mean"]
                entry["test_auc_std"]  = sv["auc"]["test"]["std"]
                entry["perm_auc_mean"] = sv["perm_control_test"]["mean"]
                entry["perm_auc_std"]  = sv["perm_control_test"]["std"]
                entry["gap_real_perm"] = sv["gap_real_vs_perm"]
            out[attr][hook] = entry
    return out


# ── 4. Patching ───────────────────────────────────────────────────────────────

def build_patching(patch_analysis_path, identity_path):
    pa = load(patch_analysis_path)
    ident = pa["identity_check"]

    out = {
        "identity": {
            "n": ident["n"],
            "ok_rate": ident["identity_ok_rate"],
            "max_abs_delta_yes": ident["max_abs_delta_yes"],
            "note": "Full identity: patch donor=host, verify scores are identical.",
        },
        "by_attr": {},
        "null_comparison": pa.get("null_comparison", {}),
        "coverage": pa["coverage"],
        "failures": pa["failures"],
        "note_uniformity": (
            "All 5 hooks produce nearly identical flip rates. "
            "This does NOT mean causality is uniform across layers. "
            "Full-state replacement at any hook transports the donor's complete "
            "representation to all downstream modules, making layer localization "
            "impossible with this replacement design alone."
        ),
        "note_exploratory": (
            "Val and test splits were mixed in the original patching run (val=1550, test=1450 of 3000 records). "
            "These results are presented as exploratory. "
            "Test-only results (n~46-50 unique pairs per attr/group) are shown separately."
        ),
    }

    for attr in ATTRS:
        out["by_attr"][attr] = {}
        for grp in ["G1_opposite", "G2_samelabel"]:
            test_agg = pa["analysis"][attr][grp]["test"].get("_aggregate_dedup")
            val_agg  = pa["analysis"][attr][grp]["val"].get("_aggregate_dedup")
            out["by_attr"][attr][grp] = {
                "test_exploratory": {
                    "n_unique_pairs": test_agg["n"] if test_agg else None,
                    "n_patients":     test_agg["n_patients"] if test_agg else None,
                    "match_donor":    test_agg["match_donor"] if test_agg else None,
                    "flip_to_donor":  test_agg["flip_to_donor"] if test_agg else None,
                    "margin_shift":   test_agg["margin_shift"] if test_agg else None,
                    "delta_margin":   test_agg["delta_margin_mean"] if test_agg else None,
                },
                "val_exploratory": {
                    "n_unique_pairs": val_agg["n"] if val_agg else None,
                    "flip_to_donor":  val_agg["flip_to_donor"] if val_agg else None,
                },
            }
    return out


# ── 5. Bootstrap patients (G1/G2/G3) ─────────────────────────────────────────

def build_bootstrap(boot_path):
    return load(boot_path)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    files = {
        "bootstrap_patients": BASE / "paso3_inferencia" / "resultados" / "bootstrap_patients.json",
        "baselines":          BASE / "paso6_baselines"  / "resultados" / "baselines.json",
        "probe_results":      BASE / "paso4_probes"     / "resultados" / "probe_results.json",
        "probe_seeds":        BASE / "paso4_probes"     / "resultados" / "probe_seeds_results.json",
        "patch_analysis":     BASE / "paso5_patching"   / "resultados" / "patch_analysis_v2.json",
        "patch_identity":     BASE / "paso5_patching"   / "resultados" / "patch_identity.json",
        "confidence_intervals": BASE / "paso3_inferencia" / "resultados" / "confidence_intervals.json",
    }

    # Check which files exist
    file_status = {k: Path(v).exists() for k, v in files.items()}
    print("File status:")
    for k, v in file_status.items():
        print(f"  {'OK' if v else 'MISSING':8} {k}")
    print()

    summary = {
        "description": (
            "Closing summary of all experiments for the thesis. "
            "Covers behavioral evaluation (G1/G2/G3), baselines without ECG (B1/B2), "
            "linear probes (E4) with seed validation and permutation control, "
            "activation patching (E5) with patient-level CIs, and uncertainty estimation "
            "with patient-level bootstrap."
        ),
        "file_evidence": {k: str(files[k]) for k in files},
        "file_status": file_status,
        "experiments": {},
    }

    # ── E_B: Baselines ────────────────────────────────────────────────────────
    if file_status["baselines"]:
        bl = build_baselines(files["baselines"])
        summary["experiments"]["E_B_baselines"] = {
            "description": "B1 (majority class) and B2 (TF-IDF+LR) without ECG signal.",
            "config": {
                "B1": "majority class from training labels",
                "B2": "TF-IDF char-ngram (3-5) + L2 logistic regression; lambda selected on val",
                "evaluation": "G1 test pairs only; never touched during configuration",
            },
            "results": {},
            "interpretation": (
                "B1=B2=0% acc_both for all attributes (expected: G1 pairs have opposite labels "
                "and identical question text, so any single-label predictor scores 0% on pairs). "
                "Individual balanced accuracy = 50% (chance). "
                "Q-HEART acc_both: NDT=46.7%, LAFB=82.9%, ASMI=94.3%. "
                "All Q-HEART values exceed the text-only ceiling of 0%, confirming the model "
                "must use the ECG signal to discriminate."
            ),
            "limitations": [
                "G1 pairs use a single question template per attribute; B2 cannot "
                "exploit linguistic variation (all questions are identical).",
                "B2 would be more informative for G3 (10 paraphrase templates) "
                "to test if Q-HEART's paraphrase inconsistency is predictable from text alone.",
            ],
        }
        for attr in ATTRS:
            if attr in bl:
                r = bl[attr]
                summary["experiments"]["E_B_baselines"]["results"][attr] = {
                    "g1_test_n_pairs": r["g1_test_n_pairs"],
                    "B1_bal_acc_test":    r["B1_bal_acc_test"],
                    "B2_bal_acc_test":    r["B2_bal_acc_test"],
                    "B1_acc_both_test":   r["B1_acc_both_test"],
                    "B2_acc_both_test":   r["B2_acc_both_test"],
                    "QHEART_acc_both_test": r["QHEART_acc_both_test"],
                }

    # ── E4: Probes ────────────────────────────────────────────────────────────
    if file_status["probe_results"]:
        probes = build_probes(
            files["probe_results"],
            files["probe_seeds"] if file_status["probe_seeds"] else None,
        )
        summary["experiments"]["E4_probes"] = {
            "description": "Linear probes (logistic regression) on internal representations.",
            "config": {
                "hooks": ["ecg_conv", "ecg_enc_full", "ecg_enc_L0..L11",
                          "ecg_proj", "postconv", "postlinear", "llm_L0..L15"],
                "n_total": 5356,
                "train_val_test": "732 / ~520 / ~550 per attribute",
                "seeds_validation": "3 seeds [42, 123, 7]" if file_status["probe_seeds"] else "not yet run",
                "permutation_control": "10 permutations within-patient" if file_status["probe_seeds"] else "not yet run",
            },
            "results": probes,
            "key_findings": [
                "ecg_conv: AUC~0.52-0.62 (near chance) for all attrs — raw conv features insufficient.",
                "ecg_enc_L0+: AUC>0.92 for all attrs — M3AE transformer creates linearly separable representations.",
                "LAFB/ASMI ecg_enc_L0+ AUC>0.994 — pathology strongly encoded.",
                "NDT max AUC~0.954 — lower than LAFB/ASMI, consistent with low clinical specificity.",
            ],
            "interpretation": (
                "High test AUC indicates the attribute label is LINEARLY ACCESSIBLE in the "
                "representation. This does NOT imply the model uses that representation for "
                "prediction. The LAFB dissociation (G1 acc_both=82.9%, G3 consistency=46.7%, "
                "probe AUC>0.994) shows information can be encoded without being robustly used."
            ),
            "limitations": [
                "Train AUC~1.0 is expected (high-dim separable space + logistic regression) "
                "but indicates possible overfitting in training metric; test AUC is the informative metric.",
                "Probe accuracy is an upper bound on what a linear readout can achieve; "
                "it does not bound what the model's nonlinear decoder uses.",
            ],
        }

    # ── E5: Patching ──────────────────────────────────────────────────────────
    if file_status["patch_analysis"]:
        patch = build_patching(files["patch_analysis"], files["patch_identity"])
        summary["experiments"]["E5_patching"] = {
            "description": "Activation patching: replace ECG representation of host with donor's.",
            "config": {
                "hooks": ["ecg_enc_L0", "ecg_enc_L11", "ecg_proj", "llm_L0", "llm_L15"],
                "pairs_per_attr_group": 50,
                "directions": ["A_to_B", "B_to_A"],
                "groups": ["G1_opposite (opposite labels)", "G2_samelabel (control: same label)"],
                "splits": "val+test mixed (see note_exploratory)",
            },
            "results": patch,
            "key_findings": [
                "LAFB G1 test flip_to_donor=0.880 CI_boot=[0.780, 0.962]; G2=0.023 CI=[0.00, 0.068]. "
                "Delta=+0.857 — strong causal signal.",
                "ASMI G1 test flip_to_donor=0.920 CI=[0.840, 0.980]; G2=0.040. Delta=+0.880.",
                "NDT G1 test flip_to_donor=0.370 CI=[0.222, 0.521]; G2=0.140 CI=[0.041, 0.240]. "
                "Delta=+0.230 — modest differential; weaker causal signal.",
                "All 5 hooks produce near-identical results (594/600 pairs unanimous).",
                "Identity check: 60/60 OK, max|delta|=0.0.",
            ],
        }

    # ── E7: Uncertainty (G1/G2/G3 bootstrap by patient) ──────────────────────
    if file_status["bootstrap_patients"]:
        bp_data = build_bootstrap(files["bootstrap_patients"])
        summary["experiments"]["E7_uncertainty"] = {
            "description": (
                "Patient-level bootstrap CIs for G1/G2/G3 behavioral metrics. "
                "Cluster = patient_id. Paraphrases from the same ECG are not independent."
            ),
            "config": {
                "n_boot": 10000,
                "metrics": ["G1_acc_both (test)", "G2_consistency (test)",
                            "G3_consistency (ALL)", "G3_correctness (ALL)",
                            "G3_consistency (test)", "G3_correctness (test)"],
                "note_g3": (
                    "G3 consistency here = fraction of ECGs with unanimous agreement "
                    "across all 10 paraphrase templates (strict definition). "
                    "bootstrap_patients.json uses pairwise consistency (C(10,2) pairs per ECG), "
                    "which gives higher values and a different metric. "
                    "The confidence_intervals.json values are the thesis-reported metric."
                ),
            },
            "results": bp_data,
        }

    # ── Global limitations ────────────────────────────────────────────────────
    summary["global_limitations"] = [
        "Negative ECGs use NORM=100%, which may inflate accuracy if the model detects "
        "any abnormality rather than the specific attribute.",
        "Q-HEART checkpoint origin unknown; contamination with PTB-XL training data cannot be excluded.",
        "Patching uniformity across hooks does not imply uniform causality; "
        "full-state replacement transports all downstream information.",
        "NDT G1 flip_to_donor (~37-47%) must be interpreted relative to G2 control (~14-23%), "
        "not against a 50% null, since the baseline rate depends on the model's prior.",
        "G3 consistency metric (unanimous agreement across 10 paraphrases) differs from "
        "pairwise agreement; both are reported in different output files.",
        "Val and test splits were mixed in the patching run; test-only results have small n (~46-50).",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {OUT}")

    # Quick print
    print("\n=== BASELINES ===")
    if "E_B_baselines" in summary["experiments"]:
        for attr, r in summary["experiments"]["E_B_baselines"]["results"].items():
            print(f"  {attr}: B1={r['B1_acc_both_test']} B2={r['B2_acc_both_test']} Q-HEART={r['QHEART_acc_both_test']}")

    print("\n=== PATCHING TEST (flip_to_donor, dedup) ===")
    if "E5_patching" in summary["experiments"]:
        patch_res = summary["experiments"]["E5_patching"]["results"]
        for attr in ATTRS:
            g1 = patch_res["by_attr"].get(attr, {}).get("G1_opposite", {}).get("test_exploratory", {})
            g2 = patch_res["by_attr"].get(attr, {}).get("G2_samelabel", {}).get("test_exploratory", {})
            if g1.get("flip_to_donor"):
                fd1 = g1["flip_to_donor"]
                fd2 = g2.get("flip_to_donor", {})
                print(f"  {attr}: G1 flip={fd1['rate']:.3f} {fd1['boot_patient_95ci']} | "
                      f"G2 flip={fd2.get('rate','?'):.3f} {fd2.get('boot_patient_95ci','')}")


if __name__ == "__main__":
    main()
