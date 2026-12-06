"""Publication-grade Okabe-Ito visualization palette and matplotlib styling for SL5-Verify."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Mandatory Okabe-Ito colorblind-safe semantic palette (Nature Methods / Wong)
OKABE_ITO = {
    "blue": "#0072B2",          # SL5-Verify (arch5_z3_hybrid / Z3 Kernel)
    "bluish_green": "#009E73",  # Open-Weight Enclave Tier (gemma-4-31b-it) / TCB Verified
    "vermilion": "#D55E00",     # Unverified Frontier / LLM-Judge CoT / Unguided Alert
    "orange": "#E69F00",        # Mid-Tier / Standard LLM-Judge / arch4_gen_critic
    "sky_blue": "#56B4E9",      # STPA-Sec (arch3_stpa_sec) / Short-Lead Phase 1
    "reddish_purple": "#CC79A7",# STRIDE (arch2_stride_schema) / Tampered-LLM Camouflage
    "grey": "#7F7F7F",          # Single-Pass (arch1) / Threagile Baseline / Reference
    "light_grey": "#CBD5E1",
    "grid_grey": "#E5E7EB",
    "ink": "#1A1A1A",
    "muted_ink": "#4B5563",
    "bg_card": "#F8FAFC",
    "tint_blue": "#F0F7FC",
    "tint_vermilion": "#FFF5F0",
    "tint_green": "#EFFAF5",
    "tint_orange": "#FFFBEB",
    "tint_purple": "#FDF2F8",
}

ARCH_STYLE = {
    "arch5_z3_hybrid": {
        "label": "Arch 5: Z3-Hybrid (SL5-Verify)",
        "short": "Z3-Hybrid",
        "color": OKABE_ITO["blue"],
        "ls": "-",
        "lw": 2.2,
        "zorder": 6,
    },
    "arch4_gen_critic": {
        "label": "Arch 4: Gen+Critic LLM",
        "short": "Gen+Critic",
        "color": OKABE_ITO["orange"],
        "ls": "-.",
        "lw": 1.6,
        "zorder": 4,
    },
    "arch3_stpa_sec": {
        "label": "Arch 3: STPA-Sec LLM",
        "short": "STPA-Sec",
        "color": OKABE_ITO["sky_blue"],
        "ls": ":",
        "lw": 1.6,
        "zorder": 4,
    },
    "arch2_stride_schema": {
        "label": "Arch 2: STRIDE Schema",
        "short": "STRIDE",
        "color": OKABE_ITO["reddish_purple"],
        "ls": (0, (4, 2)),
        "lw": 1.5,
        "zorder": 3,
    },
    "arch1_single_pass": {
        "label": "Arch 1: Single-Pass LLM",
        "short": "Single-Pass",
        "color": OKABE_ITO["grey"],
        "ls": "--",
        "lw": 1.4,
        "zorder": 3,
    },
}

MODEL_STYLE = {
    "gemma-4-31b-it": {
        "label": "gemma-4-31b-it (Enclave Open)",
        "short": "Gemma-4-31B",
        "marker": "s",
        "color": OKABE_ITO["bluish_green"],
        "size": 78,
    },
    "gemini-2.5-flash-lite": {
        "label": "gemini-2.5-flash-lite",
        "short": "Flash-Lite",
        "marker": "^",
        "color": OKABE_ITO["sky_blue"],
        "size": 68,
    },
    "gemini-2.5-flash": {
        "label": "gemini-2.5-flash",
        "short": "2.5-Flash",
        "marker": "o",
        "color": OKABE_ITO["orange"],
        "size": 72,
    },
    "gemini-2.5-pro": {
        "label": "gemini-2.5-pro",
        "short": "2.5-Pro",
        "marker": "D",
        "color": OKABE_ITO["vermilion"],
        "size": 76,
    },
    "gemini-4-neon": {
        "label": "gemini-4-neon (Frontier)",
        "short": "Gemini-4-Neon",
        "marker": "P",
        "color": OKABE_ITO["reddish_purple"],
        "size": 90,
    },
    "gemini-4-hydrogen": {
        "label": "gemini-4-hydrogen",
        "short": "Gemini-4-H",
        "marker": "v",
        "color": OKABE_ITO["blue"],
        "size": 74,
    },
}


def apply_publication_style() -> None:
    """Apply uniform publication-grade matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "Inter"],
        "font.size": 8.5,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelcolor": OKABE_ITO["ink"],
        "axes.edgecolor": OKABE_ITO["ink"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": OKABE_ITO["grid_grey"],
        "grid.linewidth": 0.55,
        "grid.alpha": 0.9,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.color": OKABE_ITO["ink"],
        "ytick.color": OKABE_ITO["ink"],
        "text.color": OKABE_ITO["ink"],
        "text.parse_math": False,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": OKABE_ITO["light_grey"],
        "legend.framealpha": 0.95,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "figure.dpi": 150,
    })


def save_fig_both(fig: plt.Figure, out_stem, dpi: int = 300) -> tuple[str, str]:
    """Save figure as both editable vector PDF and 300-DPI PNG."""
    from pathlib import Path

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return str(pdf_path), str(png_path)
