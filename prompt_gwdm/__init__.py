"""Prompt-G(W)DM: wave-optics imprints of WDM subhalos with prompt cusps on
strongly lensed gravitational waves.

Computes the frequency-dependent GW amplification factor F(f) for a source
strongly lensed by a galaxy-scale halo whose wave-optics subhalo population is
drawn from SASHIMI-W, with a Delos (2025) prompt cusp assigned to each subhalo.

Reference implementation for Thakore & Ando (2026).

Typical use
-----------
>>> from prompt_gwdm import MacroLens, WDMMicroLens, BruteForce2DWaveOpticsMicroLens
>>> from prompt_gwdm.config import make_macro, make_micro, log_freq_grid
>>> macro = make_macro(seed=0)
>>> micro = make_micro(macro, image_index=0, m_chi_keV=40.0)
>>> wo    = BruteForce2DWaveOpticsMicroLens(macro, micro, image_index=0)
>>> w, Fw = wo.compute_Fw(log_freq_grid(1e-4, 1e-1, 128))
"""

__version__ = "0.1.0"

from .pipeline import (
    BruteForce2DWaveOpticsMicroLens,
    MacroLens,
    MicroLens,
    WaveOpticsMicroLens,
    WDMMicroLens,
)
from .wdm import M_hm_Msun, c_WDM_ratio, cusp_A_array, cusp_A_scalar, f_WDM

__all__ = [
    "MacroLens",
    "MicroLens",
    "WaveOpticsMicroLens",
    "WDMMicroLens",
    "BruteForce2DWaveOpticsMicroLens",
    "M_hm_Msun",
    "f_WDM",
    "c_WDM_ratio",
    "cusp_A_array",
    "cusp_A_scalar",
    "__version__",
]
