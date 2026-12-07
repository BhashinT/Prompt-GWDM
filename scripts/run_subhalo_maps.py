"""Spatial maps of the wave-optics subhalos, with and without prompt cusps.

WDM analogue of Ando (2026) Fig. 1: the SASHIMI-W subhalo population drawn
near the macro minimum image, in lens-plane coordinates, for one realisation.

One figure per (m_chi, case), each coloured by total subhalo mass on a common
scale so frames can be compared directly:

  nocusp : truncated NFW only (A = 0); total mass = m_sub from SASHIMI-W
  cusp   : the SAME subhalos with Delos (2025) cusps; total mass inside r_t
           includes the cusp, m_sub / (1 - cusp share)

The two cases are bit-identical catalogs, drawn by restoring the RNG state, so
they differ only in the cusp amplitude -- the same matched-pair construction
run_cusp_comparison.py uses, and why the positions coincide.

All six M_CHI_KEV are drawn in their fixed order and only the requested ones are
plotted, so for a given --seed these are the catalogs run_ensemble.py uses.
Building the six SASHIMI-W catalogs takes a few minutes.

Usage
-----
python scripts/run_subhalo_maps.py
python scripts/run_subhalo_maps.py --seed 51 --m-chi 6 40 100 --window-kpc 5
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_gwdm import M_hm_Msun, sashimi_c
from prompt_gwdm.config import M_CHI_KEV, make_macro, make_micro, positive_image_index
from prompt_gwdm.plotting import despine, save, use_paper_style
from prompt_gwdm.wdm import cusp_mass_fraction

_sh = sashimi_c.subhalo_properties()
MSUN = float(_sh.Msun)
KPC = float(_sh.kpc)

CMAP, NORM = plt.cm.plasma, Normalize(vmin=2, vmax=9)   # log10 total mass [Msun]
GO_WIN_KPC = 100.0                                      # inset half-width
CASES = {"cusp": "with prompt cusps", "nocusp": "without prompt cusps"}


def wo_subhalos(micro, xi0_kpc):
    """Positions [kpc], total masses [Msun] and cusp flags of the WO subhalos."""
    s = micro.subs
    wo = np.asarray(s["is_WO_sub"], bool)
    rs, rhos, rt = (np.asarray(s[k])[wo] for k in ("rs_sub", "rhos_sub", "rt_sub"))
    A = np.asarray(s.get("cusp_A", np.zeros(wo.size)))[wo]
    m_nfw = np.asarray(s["m_sub"])[wo] / MSUN

    # y = A / (rho_s r_s^{3/2}) in SASHIMI internal units; A is in Msun kpc^-3/2.
    y = A * MSUN / KPC**1.5 / (rhos * rs**1.5)
    share = np.zeros(wo.sum())
    ok = (y > 0) & (rt > 0) & np.isfinite(y)
    if ok.any():
        share[ok] = cusp_mass_fraction(rhos[ok], rs[ok], rt[ok], y[ok])

    return {
        "x1": np.asarray(s["x1_sub"])[wo] * xi0_kpc,
        "x2": np.asarray(s["x2_sub"])[wo] * xi0_kpc,
        "m_nfw": m_nfw,
        # share = (M_cusp+NFW - M_NFW) / M_cusp+NFW inside r_t, so the total is
        # M_NFW / (1 - share); identical to m_nfw when there is no cusp.
        "m_tot": m_nfw / (1.0 - share),
        "A": A,
    }


def draw_pairs(seed, plotted):
    """Matched cusped / cusp-free WO catalogs for each requested m_chi.

    Every mass in M_CHI_KEV is drawn, in order, so the RNG stream advances
    exactly as in run_ensemble.py. For each mass the state is saved, the
    cusped catalog drawn, the state restored and the same catalog redrawn
    with A = 0. Both draws consume the stream identically, so the next mass
    sees the same state either way.
    """
    macro = make_macro(seed)
    image_index = positive_image_index(macro)
    xi0_kpc = macro.xi0 / KPC

    pairs = {}
    for m_chi in M_CHI_KEV:
        state = macro.rng.bit_generator.state
        cusp = make_micro(macro, image_index=image_index, m_chi_keV=m_chi)
        macro.rng.bit_generator.state = state
        nocusp = make_micro(macro, image_index=image_index, m_chi_keV=m_chi)
        nocusp.subs["cusp_A"] = np.zeros_like(nocusp.subs["cusp_A"])

        if m_chi not in plotted:
            continue
        c, n = wo_subhalos(cusp, xi0_kpc), wo_subhalos(nocusp, xi0_kpc)
        for k in ("x1", "x2", "m_nfw"):
            assert np.array_equal(c[k], n[k]), f"{m_chi} keV: catalogs differ in {k}"
        pairs[m_chi] = {"cusp": c, "nocusp": n}

    return macro, image_index, xi0_kpc, pairs


def marker_size(m):
    """Area in pt^2 growing with log mass, matching the earlier Fig. 1 scaling."""
    return 6.0 + 40.0 * (np.log10(np.clip(m, 1e2, 1e9)) - 2.0) / 7.0


def plot_frame(macro, image_index, xi0_kpc, m_chi, case, subs, args, out_base):
    """One map: a single m_chi and a single cusp case, with its own colorbar."""
    img = macro.images[image_index]
    x0, y0 = img["x1_code"] * xi0_kpc, img["x2_code"] * xi0_kpc
    W = args.window_kpc

    shown = ((subs["m_tot"] >= args.m_disp_min)
             & (np.abs(subs["x1"] - x0) <= W) & (np.abs(subs["x2"] - y0) <= W))

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sc = ax.scatter(subs["x1"][shown], subs["x2"][shown],
                    s=marker_size(subs["m_tot"][shown]),
                    c=np.log10(subs["m_tot"][shown]), cmap=CMAP, norm=NORM,
                    linewidths=0, alpha=0.85, zorder=5)
    ax.scatter([x0], [y0], marker="+", color="red", s=180, linewidths=2.2, zorder=10)

    label = f"$m_\\chi = {m_chi:g}\\,$keV, {CASES[case]}\n$N_{{\\rm WO}} = {len(subs['m_tot'])}$"
    if case == "cusp":
        label += f", {int((subs['A'] > 0).sum())} cusped"
    ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
    ax.text(0.97, 0.03,
            fr"$M_{{\rm hm}} = 10^{{{np.log10(M_hm_Msun(m_chi)):.1f}}}\,M_\odot$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            color="steelblue")

    ax.set_xlim(x0 - W, x0 + W)
    ax.set_ylim(y0 - W, y0 + W)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\xi_x\ [\mathrm{kpc}]$")
    ax.set_ylabel(r"$\xi_y\ [\mathrm{kpc}]$")
    despine(ax, offset=4)

    # Inset: the heavy (m > 1e9 Msun) GO subhalos in the macrolens, as in Ando.
    go = np.asarray(macro.subs["is_GO_sub"], bool)
    if go.any():
        axins = inset_axes(ax, width="32%", height="32%", loc="upper right",
                           borderpad=0.6)
        axins.scatter(macro.subs["x1_sub"][go] * xi0_kpc,
                      macro.subs["x2_sub"][go] * xi0_kpc,
                      c=np.log10(macro.subs["m_sub"][go] / MSUN),
                      cmap=CMAP, norm=Normalize(vmin=9, vmax=12), s=12, linewidths=0)
        axins.scatter([x0], [y0], marker="+", color="red", s=40, linewidths=1.6)
        axins.set_xlim(-GO_WIN_KPC, GO_WIN_KPC)
        axins.set_ylim(-GO_WIN_KPC, GO_WIN_KPC)
        axins.set_aspect("equal")
        axins.tick_params(labelsize=6, which="both", top=False, right=False)

    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\log_{10}(m_{\rm sub}/M_\odot)$")

    save(fig, out_base)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--m-chi", type=float, nargs="+", default=[6.0, 40.0, 100.0],
                   help="masses to PLOT [keV]; all of M_CHI_KEV are always drawn")
    p.add_argument("--window-kpc", type=float, default=5.0,
                   help="half-width of each panel about the minimum image")
    p.add_argument("--m-disp-min", type=float, default=1e2,
                   help="smallest subhalo mass drawn on the map [Msun]")
    p.add_argument("--outdir", default="figures")
    args = p.parse_args()

    unknown = set(args.m_chi) - set(M_CHI_KEV)
    if unknown:
        p.error(f"--m-chi must be drawn from {M_CHI_KEV}; got {sorted(unknown)}")

    os.makedirs(args.outdir, exist_ok=True)
    macro, image_index, xi0_kpc, pairs = draw_pairs(args.seed, set(args.m_chi))

    print(f"\nseed={args.seed}")
    use_paper_style(font_scale=1.25)
    for m_chi in (m for m in M_CHI_KEV if m in pairs):
        c = pairs[m_chi]["cusp"]
        gain = np.median(c["m_tot"][c["A"] > 0] / c["m_nfw"][c["A"] > 0]) \
            if (c["A"] > 0).any() else float("nan")
        print(f"  {m_chi:5g} keV  N_WO={len(c['m_tot']):4d}  "
              f"cusped={(c['A'] > 0).sum():4d}  median m_tot/m_NFW (cusped)={gain:.3f}")

        for case, subs in pairs[m_chi].items():
            plot_frame(macro, image_index, xi0_kpc, m_chi, case, subs, args,
                       os.path.join(args.outdir,
                                    f"subhalo_map_{m_chi:g}keV_{case}_seed{args.seed}"))


if __name__ == "__main__":
    main()
