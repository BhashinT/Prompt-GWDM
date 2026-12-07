"""Shared paper-figure styling and the percentile-band helper.

Replaces the seaborn styling the figure scripts previously used; seaborn was
only ever called for ``set_theme``, ``despine`` and two palettes, all of which
are a few lines of matplotlib.
"""

import matplotlib.pyplot as plt
import numpy as np

# seaborn's "colorblind" palette, hard-coded so seaborn is not a dependency.
COLORS = [
    "#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC",
    "#CA9161", "#FBAFE4", "#949494", "#ECE133", "#56B4E9",
]

# Case colours used in the cusp comparison figure.
COLOR_CUSP = "#2196F3"
COLOR_NOCUSP = "#FF9800"


def use_paper_style(font_scale=1.25):
    """Apply the serif/ticks style used for every figure in the paper."""
    base = 10.0 * font_scale
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": base,
        "axes.labelsize": base * 1.15,
        "axes.titlesize": base * 1.15,
        "legend.fontsize": base * 0.9,
        "xtick.labelsize": base * 0.9,
        "ytick.labelsize": base * 0.9,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.8,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
    })


def despine(ax, offset=0):
    """Remove the top/right spines and optionally offset the remaining two."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if offset:
        for side in ("left", "bottom"):
            ax.spines[side].set_position(("outward", offset))


def sequential_colors(n, cmap="magma_r"):
    """n colours sampled from a sequential colormap (was seaborn 'rocket_r')."""
    return [plt.get_cmap(cmap)(t) for t in np.linspace(0.25, 0.9, n)]


def grid(ax):
    """The standard major/minor grid used on every panel."""
    ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.4, color="gray")
    ax.grid(True, which="minor", ls=":", lw=0.3, alpha=0.2, color="gray")
    ax.set_axisbelow(True)


def percentile_band(ax, x, curves, color, label=None, lw=1.6):
    """Plot the median with shaded 68% and 95% percentile bands.

    Parameters
    ----------
    curves : sequence of 1-D arrays, one per realisation, all on grid ``x``.

    Returns the median curve, or None if ``curves`` is empty.
    """
    if len(curves) == 0:
        return None
    stacked = np.stack(curves, axis=0)
    med = np.median(stacked, axis=0)
    p16, p84 = np.percentile(stacked, [16, 84], axis=0)
    p2p5, p97p5 = np.percentile(stacked, [2.5, 97.5], axis=0)

    ax.fill_between(x, p2p5, p97p5, color=color, alpha=0.15, linewidth=0)
    ax.fill_between(x, p16, p84, color=color, alpha=0.30, linewidth=0)
    ax.plot(x, med, color=color, lw=lw, label=label)
    return med


def save(fig, out_base, formats=("pdf", "png"), dpi=200):
    """Save a figure to ``out_base.<ext>`` for each format and report."""
    for ext in formats:
        fig.savefig(f"{out_base}.{ext}", dpi=dpi)
    plt.close(fig)
    print(f"Saved -> {out_base}.{{{','.join(formats)}}}")
