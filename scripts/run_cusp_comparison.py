"""Prompt-cusp comparison: identical subhalo catalogs, with and without cusps.

For each seed the macrolens and subhalo catalog are built once, then F(f) is
computed twice -- once with the cusp amplitudes from the Delos (2025)
cusp-halo relation, once with A = 0.  Because the RNG state is restored
between the two passes, the runs form matched pairs that differ only in
whether the central rho ~ r^-3/2 cusp is present.

Produces the cusp-comparison figure and the matched-pair enhancement
statistic R = s_cusp / s_no-cusp quoted in the paper.

Usage
-----
python scripts/run_cusp_comparison.py --m-chi 40 --n-real 500 --n-workers 8
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_gwdm import BruteForce2DWaveOpticsMicroLens
from prompt_gwdm.config import (
    F0_HZ,
    F_REF_HZ,
    log_freq_grid,
    make_macro,
    make_micro,
    positive_image_index,
)
from prompt_gwdm.ensemble import (
    add_common_args,
    add_seed_range_args,
    modulation_strength,
    run_seeds,
    wo_kwargs_from_args,
)
from prompt_gwdm.plotting import (
    COLOR_CUSP,
    COLOR_NOCUSP,
    despine,
    grid,
    percentile_band,
    save,
    use_paper_style,
)

CASES = [
    {"key": "cusp", "label": "With prompt cusps", "color": COLOR_CUSP},
    {"key": "nocusp", "label": "Without prompt cusps", "color": COLOR_NOCUSP},
]
METRICS = ("rms", "p95", "peak")


def run_seed(seed, f_grid, m_chi_keV, wo_kwargs, truncated_nfw):
    """Compute the cusped and cusp-free curves for one realisation."""
    idx_ref = int(np.argmin(np.abs(f_grid - F_REF_HZ)))
    out = {c["key"]: None for c in CASES}

    macro = make_macro(seed)
    image_index = positive_image_index(macro)
    rng_state = macro.rng.bit_generator.state

    for case in CASES:
        # Restore the RNG so both cases draw the IDENTICAL catalog; the only
        # difference between them is then the cusp amplitude.
        macro.rng.bit_generator.state = rng_state
        micro = make_micro(macro, image_index=image_index, m_chi_keV=m_chi_keV)
        if case["key"] == "nocusp" and "cusp_A" in micro.subs:
            micro.subs["cusp_A"][:] = 0.0

        wo = BruteForce2DWaveOpticsMicroLens(
            macro, micro, image_index=image_index, f0_Hz=F0_HZ, **wo_kwargs,
        )
        _, fw = wo.compute_Fw(f_grid, f0_Hz=F0_HZ, truncated_nfw=truncated_nfw)

        if len(fw) < 1 or not np.all(np.isfinite(fw)):
            continue

        out[case["key"]] = {
            "abs_F": np.abs(fw),
            "rel": np.abs(fw / fw[idx_ref]) - 1.0,
            "phase": np.unwrap(np.angle(fw)),
        }

    return seed, out


def plot_bands(f_grid, curves, f_min, f_max, out_base):
    """Three-panel overlay of the cusped and cusp-free ensembles."""
    use_paper_style(font_scale=1.3)
    keys = ["abs_F", "rel", "phase"]
    ylabels = [r"$|F(f)|$",
               r"$|F(f)/F(f_{\rm ref})|-1$",
               r"$\arg F(f)\ [\mathrm{rad}]$"]

    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    for case in CASES:
        for ax, key in zip(axes, keys):
            percentile_band(ax, f_grid, curves[case["key"]][key],
                            color=case["color"], label=case["label"])

    for ax, ylabel in zip(axes, ylabels):
        ax.set_xscale("log")
        ax.set_xlim(f_min, f_max)
        ax.set_ylabel(ylabel)
        grid(ax)
        despine(ax, offset=4)

    axes[0].legend(loc="upper right", framealpha=0.92, edgecolor="0.75")
    axes[-1].set_xlabel(r"$f\ [\mathrm{Hz}]$")
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.08, hspace=0.08)
    save(fig, out_base)


def paired_statistic(paired, out_base):
    """Matched-pair enhancement R = s_cusp / s_no-cusp, per strength metric."""
    seeds = sorted(s for s, d in paired.items() if "cusp" in d and "nocusp" in d)
    if not seeds:
        print("No matched cusp/nocusp pairs - skipping paired statistic.")
        return

    print(f"\n-- Prompt-cusp enhancement (paired, N={len(seeds)}) --")
    summary = {}
    for metric in METRICS:
        s_c = np.array([modulation_strength(paired[s]["cusp"], metric) for s in seeds])
        s_n = np.array([modulation_strength(paired[s]["nocusp"], metric) for s in seeds])

        ok = s_n > 0
        ratio = s_c[ok] / s_n[ok]
        med_R, R16, R84 = np.percentile(ratio, [50, 16, 84])
        # Geometric mean is the quantity quoted in the paper: R is broadly
        # distributed, so it is summarised on a logarithmic scale.
        geo_R = float(np.exp(np.mean(np.log(ratio))))
        frac_up = float(np.mean(s_c > s_n))
        try:
            pval = wilcoxon(np.log(ratio)).pvalue
        except ValueError:
            pval = float("nan")

        print(f"  [{metric:>4}]  median s_cusp={np.median(s_c):.2e}  "
              f"s_nocusp={np.median(s_n):.2e}  geo-mean R={geo_R:.2f}  "
              f"median R={med_R:.2f} ({R16:.2f}-{R84:.2f})  "
              f"frac(R>1)={frac_up:.0%}  p={pval:.1e}")
        summary[metric] = dict(s_cusp=s_c, s_nocusp=s_n, geo_R=geo_R,
                               median_R=med_R, frac_up=frac_up, pval=pval)

    np.savez(f"{out_base}_paired.npz", seeds=np.array(seeds),
             **{f"{m}_s_{c}": summary[m][f"s_{c}"]
                for m in METRICS for c in ("cusp", "nocusp")})

    cols = ["seed"] + [f"{m}_{s}" for m in METRICS for s in ("cusp", "nocusp", "R")]
    table = np.column_stack([np.array(seeds, float)] + [
        arr for m in METRICS for arr in (
            summary[m]["s_cusp"], summary[m]["s_nocusp"],
            summary[m]["s_cusp"] / np.where(summary[m]["s_nocusp"] > 0,
                                            summary[m]["s_nocusp"], np.nan))])
    np.savetxt(f"{out_base}_paired.txt", table, header="  ".join(cols),
               fmt=["%6d"] + ["%.6e"] * (len(cols) - 1))
    print(f"Saved paired data -> {out_base}_paired.{{npz,txt}}")

    # Histogram of the per-realisation log-ratio (primary metric = rms).
    s_c, s_n = summary["rms"]["s_cusp"], summary["rms"]["s_nocusp"]
    lr = np.log10(s_c[s_n > 0] / s_n[s_n > 0])
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.hist(lr, bins=30, color=COLOR_CUSP, alpha=0.85)
    ax.axvline(0.0, color="k", ls=":", lw=1.0)
    ax.axvline(np.log10(summary["rms"]["geo_R"]), color="r", lw=1.6,
               label=fr"geo-mean $R={summary['rms']['geo_R']:.2f}$")
    ax.set_xlabel(r"$\log_{10}\,(s_{\rm cusp}/s_{\rm no\text{-}cusp})$")
    ax.set_ylabel("realisations")
    ax.legend(framealpha=0.9)
    despine(ax)
    fig.tight_layout()
    save(fig, f"{out_base}_ratio_hist")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m-chi", type=float, default=40.0,
                   help="WDM particle mass [keV] (paper uses 40)")
    add_seed_range_args(p, default_n_real=500)
    add_common_args(p)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    f_grid = log_freq_grid(args.f_min, args.f_max, args.n_freq)
    seeds = range(args.seed_base, args.seed_base + args.n_real)
    out_base = os.path.join(args.outdir, f"cusp_comparison_{args.m_chi:g}keV")

    curves = {c["key"]: {k: [] for k in ("abs_F", "rel", "phase")} for c in CASES}
    paired = {}

    for seed, out in run_seeds(
        run_seed, list(seeds), n_workers=args.n_workers,
        f_grid=f_grid, m_chi_keV=args.m_chi,
        wo_kwargs=wo_kwargs_from_args(args),
        truncated_nfw=not args.no_truncated_nfw,
    ):
        paired[seed] = {}
        for case in CASES:
            res = out[case["key"]]
            if res is not None:
                paired[seed][case["key"]] = res["rel"]
                for k in curves[case["key"]]:
                    curves[case["key"]][k].append(res[k])

    plot_bands(f_grid, curves, args.f_min, args.f_max, out_base)
    paired_statistic(paired, out_base)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
