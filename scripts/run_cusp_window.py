"""Why prompt cusps leave the wave-optics signal nearly unchanged.

Top    : subhalo abundance dN/dln m_sub for each m_chi, showing the WDM cutoff
         sweeping down through the (fixed) wave-optics mass window.
Bottom : fraction of subhalo mass carried by the prompt cusp, same mass axis.

The two panels move in opposite directions against the shaded WO window: where
the cusp is a large fraction of the subhalo, the mass function has already been
suppressed, and vice versa.

Building all six SASHIMI-W catalogs takes a few minutes, so the binned result
is cached; delete the cache file to recompute.

Usage
-----
python scripts/run_cusp_window.py
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_gwdm import M_hm_Msun, cusp_A_array, sashimi_c
from prompt_gwdm import catalogs as sw
from prompt_gwdm.config import M200_PER_MSUN, M_CHI_KEV, Z_L
from prompt_gwdm.plotting import despine, save, use_paper_style
from prompt_gwdm.wdm import cusp_mass_fraction

_sh = sashimi_c.subhalo_properties()

WO_LO, WO_HI = 1e4, 1e7           # WO window set by the LISA band
BINS = np.logspace(2, 9, 36)      # subhalo mass bins [Msun]
M_SUB_LO, M_SUB_HI = 1e2, 1e9     # catalog mass cut [Msun]

# m_chi is ORDERED -> warm sequential ramp (black -> dark red -> red -> orange).
# Monotonic in lightness and confined to the red/orange hue family, so it stays
# distinguishable under red-green and blue-yellow colour-vision deficiency.
WARM = LinearSegmentedColormap.from_list(
    "warm_kro", ["#000000", "#67000d", "#a50f15", "#cb181d", "#ef6548", "#fc8d59"])


def load(m_chi_keV):
    """Return (m_sub, weight, cusp_fraction) for one WDM particle mass."""
    sh = sw.subhalos(mass_wdm=m_chi_keV)
    (ma200, z_acc, _ra, _rha, m0, rs_z0, rhos_z0,
     ct_z0, weight, survive) = sh.rs_rhos_calc(M0=M200_PER_MSUN * _sh.Msun,
                                               redshift=Z_L)

    fields = (ma200, z_acc, m0, rs_z0, rhos_z0, ct_z0, weight)
    ma200, z_acc, m0, rs_z0, rhos_z0, ct_z0, weight = [
        a[np.asarray(survive, bool)] for a in fields]

    ok = ((weight >= 0) & (rs_z0 > 0) & (rhos_z0 > 0)
          & (m0 > M_SUB_LO) & (m0 < M_SUB_HI))
    ma200, z_acc, m0, rs_z0, rhos_z0, ct_z0, weight = [
        a[ok] for a in (ma200, z_acc, m0, rs_z0, rhos_z0, ct_z0, weight)]

    # SASHIMI-W already assigns WDM concentrations (Ludlow+2016 on the WDM power
    # spectrum), so rs_z0/rhos_z0 carry the suppression. Do NOT apply the
    # Bose+2016 c_WDM_ratio on top -- prompt_gwdm.pipeline skips it too, and
    # double-applying inflates y (hence the cusp share) badly at low m_chi.
    rs = rs_z0 / 1e3            # kpc -> Mpc (internal length unit)
    rhos = rhos_z0 * 1e18       # Msun/pc^3 -> Msun/Mpc^3
    rt = ct_z0 * rs
    A = cusp_A_array(ma200, m_chi_keV, z_acc)
    y = A * _sh.Msun / _sh.kpc ** 1.5 / (rhos * rs ** 1.5)

    # A=0 subhalos (below the cusp-formation threshold) have zero cusp share and
    # MUST be counted, not dropped -- otherwise the statistic is taken over the
    # cusped subset only and inflates the low-mass, low-m_chi end. Only genuinely
    # invalid geometry (rt<=0, non-finite y) is excluded.
    valid = np.isfinite(y) & (rt > 0)
    cusped = valid & (y > 0)
    frac = np.zeros(len(y))
    frac[cusped] = cusp_mass_fraction(rhos[cusped], rs[cusped],
                                      rt[cusped], y[cusped])
    frac[~valid] = np.nan
    return m0, weight, frac


def binned(m_chi_keV):
    """Bin one catalog into (centres, dN/dln m, mean cusp share)."""
    m0, weight, frac = load(m_chi_keV)
    ctr = np.sqrt(BINS[:-1] * BINS[1:])
    dlnm = np.diff(np.log(BINS))
    idx = np.digitize(m0, BINS) - 1

    dn = np.array([weight[idx == i].sum() for i in range(len(ctr))]) / dlnm
    # Population MEAN cusp share (A=0 subhalos included as zeros). The mean is
    # used rather than the median because the per-mass distribution is bimodal
    # near the cusp-formation cutoff (a fraction at 0, a fraction cusped), so
    # the median jumps discontinuously as the cusped fraction crosses 50%.
    share = np.array([np.nanmean(frac[idx == i]) if (idx == i).sum() > 5 else np.nan
                      for i in range(len(ctr))])
    return ctr, dn, share


def gather(cache_path):
    """Load the binned catalogs from cache, or build and cache them."""
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        print(f"Loaded cached data from {cache_path} (delete it to recompute)")
        return {m: (z["ctr"], z[f"dn_{m:g}"], z[f"share_{m:g}"]) for m in M_CHI_KEV}

    data = {}
    for m_chi in M_CHI_KEV:
        data[m_chi] = binned(m_chi)
        print(f"  m_chi={m_chi:5.0f} keV  M_hm={M_hm_Msun(m_chi):.2e}", flush=True)

    np.savez(cache_path, ctr=data[M_CHI_KEV[0]][0],
             **{f"dn_{m:g}": data[m][1] for m in M_CHI_KEV},
             **{f"share_{m:g}": data[m][2] for m in M_CHI_KEV})
    print(f"Cached data -> {cache_path}")
    return data


def plot(data, out_base):
    use_paper_style(font_scale=1.25)
    colors = {m: WARM(v) for m, v in zip(M_CHI_KEV, np.linspace(0.0, 1.0, len(M_CHI_KEV)))}

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(6.6, 6.4), sharex=True)
    for ax in (ax0, ax1):
        ax.axvspan(WO_LO, WO_HI, color="0.85", alpha=0.55, lw=0, zorder=0)
        ax.set_xscale("log")
        ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.35, color="gray")
        ax.set_axisbelow(True)

    for m_chi in M_CHI_KEV:
        ctr, dn, share = data[m_chi]
        c = colors[m_chi]
        lw = 3.0 if m_chi == 40.0 else 1.8        # 40 keV is the fiducial
        ax0.plot(ctr, dn, color=c, lw=lw, label=rf"${m_chi:.0f}$")
        ax1.plot(ctr, 100 * share, color=c, lw=lw)
        ax0.axvline(M_hm_Msun(m_chi), color=c, lw=1.0, ls=":", alpha=0.8)

    ax0.set_yscale("log")
    ax0.set_ylabel(r"$dN/d\ln m_{\rm sub}$")
    ax0.text(np.sqrt(WO_LO * WO_HI), ax0.get_ylim()[1] * 0.35,
             "wave-optics\nwindow", ha="center", va="top", fontsize=10, color="0.35")
    leg = ax0.legend(title=r"$m_\chi\ [\mathrm{keV}]$", ncol=2, loc="lower left",
                     framealpha=0.92, edgecolor="0.75")
    leg.get_title().set_fontsize(10)

    ax1.set_yscale("log")
    ax1.set_ylim(0.05, 130)
    ax1.set_ylabel(r"cusp share of subhalo mass [%]")
    ax1.set_xlabel(r"$m_{\rm sub}\ [M_\odot]$")
    ax1.set_xlim(M_SUB_LO, M_SUB_HI)

    for ax in (ax0, ax1):
        despine(ax, offset=3)

    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.09, hspace=0.08)
    save(fig, out_base)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default="figures")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    data = gather(os.path.join(args.outdir, "cusp_window_data.npz"))
    plot(data, os.path.join(args.outdir, "cusp_window"))


if __name__ == "__main__":
    main()
