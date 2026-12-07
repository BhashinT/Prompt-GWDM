"""Ensemble statistics of F(f) across the LISA band, one figure per m_chi.

Three stacked panels -- |F(f)|, the relative modulation |F/F_ref| - 1, and
arg F(f) -- with the median and 68%/95% percentile bands over independent
subhalo realisations.  Also records three representative seeds per m_chi,
ranked by |F| oscillation amplitude, for the minimum-mass sweep to reuse.

IMPORTANT -- reproducibility
----------------------------
Every m_chi draws its subhalo catalog from the same per-seed RNG stream, in
the fixed order given by ``prompt_gwdm.config.M_CHI_KEV``.  Each draw advances
that stream, so restricting the *draw* order changes the catalogs of all
later masses.  ``--m-chi`` therefore filters only which figures are written;
the ensemble is always run over the full six-mass list.  Do not reorder or
subset M_CHI_KEV if you want to reproduce the published figures.

Usage
-----
python scripts/run_ensemble.py --n-real 500 --n-workers 8
python scripts/run_ensemble.py --n-real 500 --m-chi 40    # all six run, one plotted
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_gwdm import BruteForce2DWaveOpticsMicroLens
from prompt_gwdm.config import (
    F0_HZ,
    F_REF_HZ,
    M_CHI_KEV,
    log_freq_grid,
    make_macro,
    make_micro,
    positive_image_index,
)
from prompt_gwdm.ensemble import (
    add_common_args,
    add_seed_range_args,
    run_seeds,
    wo_kwargs_from_args,
)
from prompt_gwdm.plotting import COLORS, despine, grid, save, use_paper_style

PANELS = [
    ("abs_F", r"$|F(f)|$", False),
    ("rel", r"$|F(f)/F(f_{\rm ref})| - 1$", True),
    ("phase", r"$\arg F(f)\ [\mathrm{rad}]$", True),
]


def run_seed(seed, f_grid, wo_kwargs, truncated_nfw):
    """Return (seed, {m_chi: {'abs_F','rel','phase'} or None}) for one realisation.

    Loops over the full M_CHI_KEV list in fixed order; see the module docstring
    on why this order must not change.
    """
    idx_ref = int(np.argmin(np.abs(f_grid - F_REF_HZ)))
    out = {m: None for m in M_CHI_KEV}

    macro = make_macro(seed)
    image_index = positive_image_index(macro)

    for m_chi in M_CHI_KEV:
        micro = make_micro(macro, image_index=image_index, m_chi_keV=m_chi)
        wo = BruteForce2DWaveOpticsMicroLens(
            macro, micro, image_index=image_index, f0_Hz=F0_HZ, **wo_kwargs,
        )
        _, fw = wo.compute_Fw(f_grid, f0_Hz=F0_HZ, truncated_nfw=truncated_nfw)

        if len(fw) < 1 or not np.all(np.isfinite(fw)):
            print(f"  seed={seed} m_chi={m_chi}keV non-finite", flush=True)
            continue

        out[m_chi] = {
            "abs_F": np.abs(fw),
            "rel": np.abs(fw / fw[idx_ref]) - 1.0,
            "phase": np.unwrap(np.angle(fw)),
        }

    return seed, out


def select_rep_seeds(seed_data, n_rep=3):
    """Pick representative seeds by |F| oscillation amplitude (max - min).

    Returns (seeds, results) of length ``n_rep``, ordered
    [lower-68%, upper-68%, outer-95%], padded with None if too few realisations.
    """
    items = sorted(
        ((s, d, float(d["abs_F"].max() - d["abs_F"].min())) for s, d in seed_data.items()),
        key=lambda x: x[2],
    )
    n = len(items)
    if n < n_rep:
        pad = [None] * (n_rep - n)
        return [i[0] for i in items] + pad, [i[1] for i in items] + pad

    quantiles = (0.33, 0.67, 0.90)[:n_rep]
    idxs = [min(n - 1, max(0, int(n * q))) for q in quantiles]
    return [items[i][0] for i in idxs], [items[i][1] for i in idxs]


def plot_one_mass(m_chi, color, arrays, seed_data, f_grid, args, outdir):
    """Write the three-panel percentile-band figure for a single m_chi."""
    n = len(arrays["abs_F"])
    if n < 2:
        print(f"  WARNING m_chi={m_chi}keV only {n} valid - skipping", flush=True)
        return

    def pct(key, q):
        return np.percentile(np.stack(arrays[key], axis=0), q, axis=0)

    rep_seeds, _ = select_rep_seeds(seed_data)
    print(f"  m_chi={m_chi}keV: {n} realisations, rep seeds "
          f"68%lo={rep_seeds[0]} 68%hi={rep_seeds[1]} 95%out={rep_seeds[2]}",
          flush=True)

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.5), sharex=True)
    for ax, (key, ylabel, hline) in zip(axes, PANELS):
        ax.fill_between(f_grid, pct(key, 2.5), pct(key, 97.5),
                        color=color, alpha=0.28, linewidth=0, label="95%")
        ax.fill_between(f_grid, pct(key, 16), pct(key, 84),
                        color=color, alpha=0.55, linewidth=0, label="68%")
        ax.plot(f_grid, pct(key, 50), ls="-", lw=2.0, color="k", label="median",
                path_effects=[pe.withStroke(linewidth=3.5, foreground="white"),
                              pe.Normal()])
        if hline:
            ax.axhline(0, color="0.3", lw=0.7, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(args.f_min, args.f_max)
        ax.set_ylabel(ylabel)
        grid(ax)
        despine(ax, offset=4)

    axes[0].legend(loc="upper right", framealpha=0.92, edgecolor="0.75")
    axes[-1].set_xlabel(r"$f\ [\mathrm{Hz}]$")

    label = f"{m_chi:g}keV"
    save(fig, os.path.join(outdir, f"ensemble_{label}"))

    rep_json = os.path.join(outdir, f"rep_seeds_{label}.json")
    with open(rep_json, "w") as fh:
        json.dump({"m_chi_keV": m_chi, "rep_seeds": rep_seeds,
                   "labels": ["68% lo", "68% hi", "95% out"]}, fh, indent=2)
    print(f"Saved rep seeds -> {rep_json}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m-chi", type=float, nargs="+", default=None,
                   help="restrict which m_chi are PLOTTED (all are always run)")
    add_seed_range_args(p, default_n_real=500)
    add_common_args(p)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    f_grid = log_freq_grid(args.f_min, args.f_max, args.n_freq)
    seeds = list(range(args.seed_base, args.seed_base + args.n_real))
    plotted = tuple(args.m_chi) if args.m_chi else M_CHI_KEV

    print(f"Ensemble: n_real={args.n_real}, m_chi={list(M_CHI_KEV)} keV, "
          f"n_grid={args.n_grid}, workers={args.n_workers}", flush=True)

    curves = {m: {k: [] for k in ("abs_F", "rel", "phase")} for m in M_CHI_KEV}
    per_seed = {m: {} for m in M_CHI_KEV}

    for seed, out in run_seeds(
        run_seed, seeds, n_workers=args.n_workers,
        f_grid=f_grid, wo_kwargs=wo_kwargs_from_args(args),
        truncated_nfw=not args.no_truncated_nfw,
    ):
        for m_chi, res in out.items():
            if res is not None:
                for key in curves[m_chi]:
                    curves[m_chi][key].append(res[key])
                per_seed[m_chi][seed] = res

    use_paper_style(font_scale=1.25)
    for i, m_chi in enumerate(M_CHI_KEV):
        if m_chi in plotted:
            plot_one_mass(m_chi, COLORS[i % len(COLORS)], curves[m_chi],
                          per_seed[m_chi], f_grid, args, args.outdir)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
