"""Sensitivity of |F(f)| to the minimum subhalo mass included in the WO sum.

For each m_chi, the minimum subhalo mass m_sub_min is swept over
[1e-2, 1e2] x M_hm in one-dex steps and |F(f)| is recomputed, for a few
representative realisations shown side by side.  This identifies which
subhalo mass scales actually carry the LISA-band signal.

One figure per m_chi; within a figure the panels (a), (b), (c) are
independent realisations at that mass.

Usage
-----
python scripts/run_msub_sweep.py --seeds 42 43 44 --n-workers 3
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_gwdm import BruteForce2DWaveOpticsMicroLens, M_hm_Msun
from prompt_gwdm.config import (
    F0_HZ,
    M_CHI_KEV,
    log_freq_grid,
    make_macro,
    make_micro,
    positive_image_index,
)
from prompt_gwdm.ensemble import add_common_args, run_seeds, wo_kwargs_from_args
from prompt_gwdm.plotting import despine, grid, save, sequential_colors, use_paper_style

# m_sub_min offsets in dex relative to M_hm.
OFFSETS = [-2, -1, 0, 1, 2]
PANEL_LABELS = "abcdefghijklmnopqrstuvwxyz"


def run_seed(seed, f_grid, wo_kwargs, truncated_nfw):
    """Return (seed, {m_chi: {offset: |F(f)| or None}}) for one realisation.

    The WO solver is built once per m_chi and re-evaluated at each m_sub_min,
    so the sweep reuses one subhalo catalog rather than redrawing it.
    """
    out = {m: {k: None for k in OFFSETS} for m in M_CHI_KEV}

    macro = make_macro(seed)
    image_index = positive_image_index(macro)

    for m_chi in M_CHI_KEV:
        Mhm = M_hm_Msun(m_chi)
        micro = make_micro(macro, image_index=image_index, m_chi_keV=m_chi)
        wo = BruteForce2DWaveOpticsMicroLens(
            macro, micro, image_index=image_index, f0_Hz=F0_HZ, **wo_kwargs,
        )
        for k in OFFSETS:
            _, fw = wo.compute_Fw(f_grid, f0_Hz=F0_HZ, m_sub_min=Mhm * 10.0**k,
                                  truncated_nfw=truncated_nfw)
            abs_f = np.abs(fw)
            if len(abs_f) >= 1 and np.all(np.isfinite(abs_f)):
                out[m_chi][k] = abs_f
            else:
                print(f"  seed={seed} m_chi={m_chi}keV offset={k:+d} non-finite",
                      flush=True)

    return seed, out


def plot_one_mass(m_chi, results, seeds, f_grid, args, outdir):
    """Side-by-side realisation panels of the m_sub_min sweep at one m_chi."""
    Mhm = M_hm_Msun(m_chi)
    colors = sequential_colors(len(OFFSETS))

    fig, axes = plt.subplots(1, len(seeds), figsize=(6.5 * len(seeds), 4.2),
                             sharex=True)
    axes = np.atleast_1d(axes)

    for col, seed in enumerate(seeds):
        ax = axes[col]
        out = results.get(seed, {}).get(m_chi, {})

        drawn = []
        for i, k in enumerate(OFFSETS):
            abs_f = out.get(k)
            if abs_f is None:
                continue
            drawn.append(abs_f)
            lw = 2.2 if k == 0 else 1.8
            ax.plot(f_grid, abs_f, lw=lw, color=colors[i],
                    label=fr"$10^{{{np.log10(Mhm * 10.0**k):.1f}}}\,M_\odot$",
                    path_effects=[pe.withStroke(linewidth=lw + 1.8, foreground="white"),
                                  pe.Normal()])

        if drawn:
            stacked = np.stack(drawn, axis=0)
            span = max(stacked.max() - stacked.min(), np.median(stacked) * 5e-3)
            ax.set_ylim(stacked.min() - 0.15 * span, stacked.max() + 0.15 * span)

        ax.set_xscale("log")
        ax.set_xlim(args.f_min, args.f_max)
        ax.tick_params(which="both", top=False, right=False)
        grid(ax)
        despine(ax, offset=4)
        ax.text(0.03, 0.97, f"({PANEL_LABELS[col]})", transform=ax.transAxes,
                va="top", fontweight="bold")
        ax.set_xlabel(r"$f\ [\mathrm{Hz}]$")
        if col == 0:
            ax.set_ylabel(r"$|F(f)|$")

    axes[-1].legend(title=r"$m_{\rm sub,min}$", loc="upper left",
                    bbox_to_anchor=(1.02, 1.0), framealpha=0.92,
                    edgecolor="0.75", handlelength=2.2)
    fig.suptitle(fr"$m_\chi = {m_chi:g}\,$keV", y=1.01)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, os.path.join(outdir, f"msub_sweep_{m_chi:g}keV"))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44],
                   help="realisations to show side by side")
    add_common_args(p)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    f_grid = log_freq_grid(args.f_min, args.f_max, args.n_freq)

    print(f"m_sub_min sweep: seeds={args.seeds}, offsets={OFFSETS} dex about M_hm, "
          f"n_grid={args.n_grid}, workers={args.n_workers}", flush=True)

    results = {}
    for seed, out in run_seeds(
        run_seed, list(args.seeds), n_workers=args.n_workers,
        f_grid=f_grid, wo_kwargs=wo_kwargs_from_args(args),
        truncated_nfw=not args.no_truncated_nfw,
    ):
        results[seed] = out

    use_paper_style(font_scale=1.6)
    for m_chi in M_CHI_KEV:
        plot_one_mass(m_chi, results, args.seeds, f_grid, args, args.outdir)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
