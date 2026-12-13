"""
ECG figure generator for thesis.

Produces two types of figures:
  1. Full 12-lead ECG (clinical layout, 4 columns × 3 rows + rhythm strip)
     for one representative ECG per attribute (NDT, LAFB, ASMI) + one NORM.
  2. Compact single-strip (lead II, 2.5 s) for the pipeline diagram.

All figures saved to paso7_occlusion/figuras/ecg_ejemplos/ as PNG + PDF.

ECGs selected (from E6 pilot test split, confirmed correct predictions):
  NORM : ecg_id=9   (NDT-negative, confirmed NORM)
  NDT  : ecg_id=116 (positive, correct prediction)
  LAFB : ecg_id=157 (positive, correct prediction)
  ASMI : ecg_id=271 (positive, correct prediction)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import wfdb

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent.parent
RECORDS_DIR = BASE_DIR / "paso2_datos" / "data" / "ptbxl" / "records500"
OUT_DIR     = BASE_DIR / "paso7_occlusion" / "figuras" / "ecg_ejemplos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS       = 500   # Hz
DURATION = 10.0  # seconds
N        = 5000  # samples

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Standard clinical layout: 4 columns × 3 rows
LAYOUT = [
    ["I",   "aVR", "V1", "V4"],
    ["II",  "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]

ECG_SELECTION = {
    "NORM": {"ecg_id": 9,   "label": "Normal",                        "color": "#2ca02c"},
    "NDT":  {"ecg_id": 116, "label": "NDT (cambios en onda T)",        "color": "#1f77b4"},
    "LAFB": {"ecg_id": 157, "label": "LAFB (bloqueo fascicular ant.)", "color": "#ff7f0e"},
    "ASMI": {"ecg_id": 271, "label": "ASMI (infarto anteroseptal)",    "color": "#d62728"},
}


# ── Load ECG ──────────────────────────────────────────────────────────────────
def load_ecg(ecg_id: int) -> np.ndarray:
    folder = str((ecg_id // 1000) * 1000).zfill(5)
    path   = RECORDS_DIR / folder / f"{ecg_id:05d}_hr"
    record = wfdb.rdrecord(str(path))
    sig = record.p_signal.T.astype(np.float32)   # [12, N_samples]
    if sig.shape[1] > N:
        sig = sig[:, :N]
    elif sig.shape[1] < N:
        sig = np.pad(sig, ((0, 0), (0, N - sig.shape[1])))
    return sig  # raw mV, not z-scored


def lead_index(name: str) -> int:
    return LEAD_NAMES.index(name)


# ── Full 12-lead figure ────────────────────────────────────────────────────────
def plot_12lead(sig: np.ndarray, attr: str, label: str, color: str,
                ecg_id: int, show_seconds: float = 10.0):
    n_show = int(show_seconds * FS)
    t = np.linspace(0, show_seconds, n_show)

    fig = plt.figure(figsize=(18, 8))
    fig.patch.set_facecolor("white")

    n_rows = 3
    n_cols = 4
    row_h  = 1.0 / (n_rows + 0.6)   # extra 0.6 for rhythm strip

    axes = {}
    for r, row in enumerate(LAYOUT):
        for c, lname in enumerate(row):
            ax = fig.add_axes([
                c / n_cols + 0.005,
                (n_rows - r - 1) * row_h + 0.6 * row_h + 0.02,
                1 / n_cols - 0.01,
                row_h * 0.88,
            ])
            axes[lname] = ax

    # Rhythm strip (lead II, full width, bottom)
    ax_rhythm = fig.add_axes([0.005, 0.01, 0.99, row_h * 0.5])

    for lname, ax in axes.items():
        idx  = lead_index(lname)
        vals = sig[idx, :n_show]
        ax.plot(t, vals, color=color, lw=0.7)
        ax.set_xlim(0, show_seconds)
        _set_grid(ax)
        ax.text(0.02, 0.92, lname, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Rhythm strip
    vals_ii = sig[lead_index("II"), :n_show]
    ax_rhythm.plot(t, vals_ii, color=color, lw=0.7)
    ax_rhythm.set_xlim(0, show_seconds)
    _set_grid(ax_rhythm)
    ax_rhythm.text(0.005, 0.90, "II (tira de ritmo)", transform=ax_rhythm.transAxes,
                   fontsize=8, fontweight="bold", va="top", color="gray")
    ax_rhythm.tick_params(labelbottom=False, labelleft=False, length=0)
    for spine in ax_rhythm.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        f"{attr} — ECG #{ecg_id}  |  {label}",
        fontsize=11, y=0.995, ha="center",
    )

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_{attr.lower()}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


def _set_grid(ax):
    """Light ECG-style grid."""
    ax.set_facecolor("#fffdf8")
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.04))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.grid(which="major", color="#f0a0a0", lw=0.5, alpha=0.9)
    ax.grid(which="minor", color="#fad0d0", lw=0.3, alpha=0.6)


# ── Compact strip for pipeline figure ─────────────────────────────────────────
def plot_strip(sig: np.ndarray, attr: str, color: str, ecg_id: int,
               lead_name: str = "II", seconds: float = 2.5):
    n_show = int(seconds * FS)
    t = np.linspace(0, seconds, n_show)
    idx  = lead_index(lead_name)
    vals = sig[idx, :n_show]

    fig, ax = plt.subplots(figsize=(4, 1.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fffdf8")
    ax.plot(t, vals, color=color, lw=1.1)
    ax.set_xlim(0, seconds)
    _set_grid(ax)
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{attr}  (der. {lead_name})", fontsize=8, pad=3)
    plt.tight_layout(pad=0.3)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_strip_{attr.lower()}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


# ── Clean trace (solo trazo, sin fondo ni cuadrícula) ─────────────────────────
def plot_clean_trace(sig: np.ndarray, attr: str, color: str,
                     lead_name: str = "II", seconds: float = 5.0):
    """Trazo limpio: fondo blanco, sin ejes, sin cuadrícula, sin título."""
    n_show = int(seconds * FS)
    t = np.linspace(0, seconds, n_show)
    idx  = lead_index(lead_name)
    vals = sig[idx, :n_show]

    fig, ax = plt.subplots(figsize=(6, 1.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(t, vals, color=color, lw=1.4)
    ax.set_xlim(0, seconds)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_clean_{attr.lower()}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


def plot_clean_12lead(sig: np.ndarray, attr: str, color: str,
                      seconds: float = 5.0):
    """12 derivaciones limpias en cuadrícula 4×3, sin fondo ni ejes."""
    n_show = int(seconds * FS)
    t = np.linspace(0, seconds, n_show)

    fig, axes = plt.subplots(3, 4, figsize=(14, 5))
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(hspace=0.1, wspace=0.05, left=0.01, right=0.99,
                        top=0.93, bottom=0.01)

    for r, row in enumerate(LAYOUT):
        for c, lname in enumerate(row):
            ax = axes[r, c]
            idx  = lead_index(lname)
            vals = sig[idx, :n_show]
            ax.set_facecolor("white")
            ax.plot(t, vals, color=color, lw=0.9)
            ax.set_xlim(0, seconds)
            ax.axis("off")
            ax.text(0.02, 0.95, lname, transform=ax.transAxes,
                    fontsize=8, fontweight="bold", va="top", color="#444444")

    fig.suptitle(attr, fontsize=10, y=0.98, color="#333333")

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_clean12_{attr.lower()}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


# ── Combined 4-panel strip (all attrs in one figure) ─────────────────────────
def plot_combined_strips(sigs: dict, seconds: float = 3.0):
    n_show = int(seconds * FS)
    t = np.linspace(0, seconds, n_show)

    attrs   = list(sigs.keys())
    n_attrs = len(attrs)

    fig, axes = plt.subplots(n_attrs, 1, figsize=(6, n_attrs * 1.2),
                              sharex=True)
    fig.patch.set_facecolor("white")

    for ax, attr in zip(axes, attrs):
        info  = ECG_SELECTION[attr]
        idx   = lead_index("II")
        vals  = sigs[attr][idx, :n_show]
        ax.set_facecolor("#fffdf8")
        ax.plot(t, vals, color=info["color"], lw=0.9)
        ax.set_xlim(0, seconds)
        ax.set_ylabel(attr, fontsize=8, rotation=0, labelpad=28,
                      va="center", fontweight="bold", color=info["color"])
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
        ax.grid(which="major", color="#f0a0a0", lw=0.4, alpha=0.7)

    axes[-1].tick_params(labelbottom=True, labelsize=7)
    axes[-1].set_xlabel("Tiempo (s)", fontsize=8)
    fig.suptitle("Derivación II — ejemplos representativos por atributo",
                 fontsize=9, y=1.01)
    plt.tight_layout(pad=0.5)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_ejemplos_combinado.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


def plot_combined_clean(sigs: dict, seconds: float = 4.0):
    """Panel limpio: 4 trazos apilados, fondo blanco, sin ejes, etiqueta lateral."""
    n_show = int(seconds * FS)
    t = np.linspace(0, seconds, n_show)
    attrs = list(sigs.keys())

    fig, axes = plt.subplots(len(attrs), 1, figsize=(7, len(attrs) * 1.1),
                              sharex=True)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(hspace=0, left=0.08, right=0.99, top=0.97, bottom=0.01)

    for ax, attr in zip(axes, attrs):
        info = ECG_SELECTION[attr]
        vals = sigs[attr][lead_index("II"), :n_show]
        ax.set_facecolor("white")
        ax.plot(t, vals, color=info["color"], lw=1.1)
        ax.set_xlim(0, seconds)
        ax.axis("off")
        ax.text(-0.01, 0.5, attr, transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="center", ha="right",
                color=info["color"])

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"ecg_clean_combinado.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", format=ext)
        print(f"  Saved: {out}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sigs = {}
    for attr, info in ECG_SELECTION.items():
        eid = info["ecg_id"]
        print(f"\n[{attr}] Loading ecg_id={eid}...")
        sig = load_ecg(eid)
        sigs[attr] = sig
        print(f"  Shape: {sig.shape}, mV range: [{sig.min():.2f}, {sig.max():.2f}]")

        print(f"  Generating 12-lead figure...")
        plot_12lead(sig, attr, info["label"], info["color"], eid)

        print(f"  Generating compact strip...")
        plot_strip(sig, attr, info["color"], eid)

        print(f"  Generating clean trace (lead II, 5s)...")
        plot_clean_trace(sig, attr, info["color"])

        print(f"  Generating clean 12-lead...")
        plot_clean_12lead(sig, attr, info["color"])

    print("\nGenerating combined strip figure...")
    plot_combined_strips(sigs)

    print("\nGenerating clean combined panel...")
    plot_combined_clean(sigs)

    print(f"\nAll figures saved to: {OUT_DIR}")
    print("Files:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")
