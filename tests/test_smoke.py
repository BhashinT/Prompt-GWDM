"""Smoke tests: the physics that is cheap to check and expensive to get wrong.

These do not validate the wave-optics result -- that needs a full ensemble.
They check that the package imports, that the WDM scalings are monotonic and
hit their published values, and that the cusp profile reduces to NFW when the
cusp amplitude is switched off.

Run with:  pytest -q
"""

import numpy as np
import pytest

from prompt_gwdm import M_hm_Msun, c_WDM_ratio, f_WDM
from prompt_gwdm.config import M_CHI_KEV
from prompt_gwdm.ensemble import modulation_strength
from prompt_gwdm.plotting import percentile_band


def test_half_mode_mass_matches_published_values():
    """M_hm against Table I of the paper (2 significant figures in log10)."""
    expected = {6.0: 7.62, 10.0: 6.88, 20.0: 5.88,
                40.0: 4.87, 80.0: 3.87, 100.0: 3.55}
    for m_chi, log_mhm in expected.items():
        assert np.log10(M_hm_Msun(m_chi)) == pytest.approx(log_mhm, abs=0.02)


def test_half_mode_mass_decreases_with_particle_mass():
    mhm = [M_hm_Msun(m) for m in M_CHI_KEV]
    assert all(a > b for a, b in zip(mhm, mhm[1:]))


def test_mass_function_suppression_is_bounded_and_monotonic():
    """f_WDM in [0,1], -> 1 well above M_hm, -> 0 well below."""
    m_chi = 40.0
    mhm = M_hm_Msun(m_chi)
    masses = mhm * np.logspace(-3, 3, 50)
    f = f_WDM(masses, m_chi)

    assert np.all((f >= 0) & (f <= 1))
    assert np.all(np.diff(f) > 0)                  # rises with subhalo mass
    assert f[-1] > 0.99                            # CDM limit
    assert f[0] < 0.01                             # fully suppressed
    assert f_WDM(mhm, m_chi) == pytest.approx(0.5, abs=0.1)


def test_concentration_ratio_approaches_cdm_above_half_mode():
    m_chi = 40.0
    mhm = M_hm_Msun(m_chi)
    assert c_WDM_ratio(1e6 * mhm, m_chi) == pytest.approx(1.0, abs=1e-3)
    assert c_WDM_ratio(0.01 * mhm, m_chi) < 0.5


def test_modulation_strength_metrics():
    rel = np.array([-0.02, 0.0, 0.01, 0.03])
    assert modulation_strength(rel, "peak") == pytest.approx(0.03)
    assert modulation_strength(rel, "rms") == pytest.approx(
        np.sqrt(np.mean(rel**2)))
    # p95 sits between the two largest absolute excursions
    assert 0.02 <= modulation_strength(rel, "p95") <= 0.03
    with pytest.raises(ValueError):
        modulation_strength(rel, "nonsense")


def test_percentile_band_returns_median_and_handles_empty():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(0, 1, 10)
    curves = [np.full_like(x, v) for v in (1.0, 2.0, 3.0)]
    fig, ax = plt.subplots()
    med = percentile_band(ax, x, curves, color="k")
    assert np.allclose(med, 2.0)
    assert percentile_band(ax, x, [], color="k") is None
    plt.close(fig)


def test_cusp_profile_reduces_to_nfw_when_amplitude_is_zero():
    """rho(r) of Eq. (2) with y=0 must be exactly the NFW profile."""
    x = np.logspace(-3, 2, 100)

    def rho_cuspnfw(x, y):
        return np.sqrt(y**2 + x) / (x**1.5 * (1.0 + x) ** 2)

    nfw = 1.0 / (x * (1.0 + x) ** 2)
    assert np.allclose(rho_cuspnfw(x, 0.0), nfw, rtol=1e-12)


def test_cusp_profile_goes_as_r_minus_three_halves_deep_inside():
    """For x << y^2 the profile must approach rho ~ A r^-3/2."""
    y = 0.5
    x = np.array([1e-8, 1e-7])            # well inside the cusp radius y^2
    rho = np.sqrt(y**2 + x) / (x**1.5 * (1.0 + x) ** 2)
    slope = np.diff(np.log(rho)) / np.diff(np.log(x))
    assert slope[0] == pytest.approx(-1.5, abs=1e-3)


def test_pipeline_imports_with_glow():
    """The lens classes need the GLoW C extension; skip cleanly without it."""
    pytest.importorskip("glow", reason="GLoW not installed")
    from prompt_gwdm import BruteForce2DWaveOpticsMicroLens, MacroLens
    assert MacroLens is not None and BruteForce2DWaveOpticsMicroLens is not None


def test_cusp_mass_fraction_limits():
    """Zero without a cusp, in (0,1) with one, growing with the cusp amplitude."""
    from prompt_gwdm.wdm import cusp_mass_fraction

    rs = np.ones(4)
    rt = np.full(4, 5.0)
    y = np.array([0.0, 0.1, 0.5, 2.0])
    f = cusp_mass_fraction(np.ones(4), rs, rt, y)
    assert f[0] == 0.0
    assert np.all((f[1:] > 0) & (f[1:] < 1))
    assert np.all(np.diff(f) > 0)
