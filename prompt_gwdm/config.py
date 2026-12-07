"""Fiducial lens configuration and constructors shared by the figure scripts.

The macrolens setup follows Ando (2026): a 1e12 Msun NFW host at z_L = 0.5 with
a central SIS galaxy, lensing a source at z_S = 1.5.  Changing a value here
changes every figure, so treat these as the single source of truth rather than
redefining them per script.
"""

import numpy as np

from .pipeline import MacroLens, WDMMicroLens

# ── Fiducial macrolens (Ando 2026, Sec. II A) ────────────────────────────────
M200_PER_MSUN = 1e12        # host halo mass            [Msun]
Z_L = 0.5                   # lens redshift
Z_S = 1.5                   # source redshift
C200 = 10.0 / (1.0 + Z_L)   # concentration (Correa+2015)
Y_SRC = 0.1                 # source offset             [xi0 units]
SIGMA_V_KMS = 250.0         # BCG velocity dispersion   [km/s]
F0_HZ = 1.0                 # dimensionless-frequency normalisation

# ── LISA band ────────────────────────────────────────────────────────────────
F_MIN_HZ = 1e-4
F_MAX_HZ = 1e-1
F_REF_HZ = 1e-1             # modulation is normalised at this frequency

# ── Brute-force Fresnel grid ─────────────────────────────────────────────────
# n_grid x n_grid cell-centred grid spanning +/- HW_FRESNEL in xi0_WO units,
# with a Gaussian window of width sigma = sqrt(ALPHA_WINDOW / w).
N_GRID = 2048
HW_FRESNEL = 600.0
ALPHA_WINDOW = 25.0
SIGMA_MAX_FRAC_HW = 0.45

# WDM particle masses used throughout the paper [keV]
M_CHI_KEV = (6.0, 10.0, 20.0, 40.0, 80.0, 100.0)


def make_macro(seed):
    """Build the fiducial macrolens for a given realisation seed."""
    return MacroLens(
        M200_per_Msun=M200_PER_MSUN,
        c200=C200,
        z_L=Z_L,
        z_S=Z_S,
        y_src=Y_SRC,
        rng_seed=seed,
        bcg_sigma_v_kms=SIGMA_V_KMS,
    )


def positive_image_index(macro):
    """Index of the macro minimum image (det A > 0); falls back to 0."""
    return next((i for i, im in enumerate(macro.images) if im["detA"] > 0), 0)


def make_micro(macro, image_index, m_chi_keV, light_sub_mass_frac=1e-10):
    """Draw the wave-optics subhalo population near one macro image."""
    return WDMMicroLens(
        macro,
        image_index=image_index,
        m_chi_keV=m_chi_keV,
        light_sub_mass_frac=light_sub_mass_frac,
    )


def log_freq_grid(f_min=F_MIN_HZ, f_max=F_MAX_HZ, n_freq=128):
    """Log-spaced frequency grid [Hz]."""
    return np.logspace(np.log10(f_min), np.log10(f_max), n_freq)
