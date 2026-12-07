"""WDM (warm dark matter) parameters: mass function suppression + prompt cusp coefficients.

All public functions take masses in solar mass units (dimensionless numbers).
The half-mode mass formula follows Lovell+2014 / Schneider+2012.
The prompt cusp coefficient A uses the cusp-halo relation of Delos (2025),
ApJ 993, 93, via the cusp_halo_relation package (github.com/delos/cusp-halo-relation).
"""
import numpy as np

# Planck 2018 cosmology (matches Ando 2026)
_h        = 0.674
_Omega_m  = 0.315
_Omega_b  = 0.049
_Omega_DM = 0.265
_n_s      = 0.965
_A_s      = 2.1e-9

# Lovell+2014 transfer-function parameters
_mu      = 1.12
_alpha_s = 0.99


def M_hm_Msun(m_chi_keV, h=_h, Omega_DM=_Omega_DM):
    """Half-mode mass in M_sun for a thermal-relic WDM particle of mass m_chi_keV.

    Free-streaming scale alpha follows Viel+2005 / Bode+2001.
    Half-mode wavenumber from T(k_hm)^2 = 0.5 (T from Bode+2001 parametrization).
    M_hm = (4pi/3) Omega_DM rho_crit (lambda_hm/2)^3.

    Results for Planck 2018 (h=0.674, Omega_DM=0.265), consistent with
    Lovell+2014 Table 1:
        m_chi = 10 keV  ->  M_hm ~ 8e6  M_sun
        m_chi = 20 keV  ->  M_hm ~ 1e6  M_sun
        m_chi = 30 keV  ->  M_hm ~ 3e5  M_sun
        m_chi = 50 keV  ->  M_hm ~ 6e4  M_sun
    """
    # Free-streaming scale [Mpc/h, comoving]
    alpha = 0.049 * m_chi_keV**(-1.11) * (Omega_DM / 0.25)**0.11 * (h / 0.7)**1.22
    # Half-mode wavenumber [h/Mpc]
    k_hm = (2.**(_mu / 5.) - 1.)**(1. / (2. * _mu)) / alpha
    # Half-mode wavelength [Mpc, comoving]
    lam_Mpc = 2. * np.pi / k_hm / h
    # Comoving matter density [M_sun/Mpc^3]
    rho_m = 2.775e11 * Omega_DM * h**2
    return (4. * np.pi / 3.) * rho_m * (lam_Mpc / 2.)**3


def f_WDM(m_Msun, m_chi_keV):
    """Subhalo mass-function suppression factor relative to CDM (Lovell+2014 Eq. 5).

    Parameters
    ----------
    m_Msun   : array_like, subhalo mass in M_sun
    m_chi_keV: float, WDM particle mass in keV

    Returns
    -------
    array of suppression factors in [0, 1]
    """
    Mhm = M_hm_Msun(m_chi_keV)
    return (1. + (Mhm / np.asarray(m_Msun, dtype=float))**_mu)**(-_alpha_s)


# ── Bose+2016 WDM concentration correction ───────────────────────────────────

def c_WDM_ratio(m_infall_Msun, m_chi_keV):
    """c_WDM/c_CDM per Bose et al. (2016), Eq. 18 fitting formula.

    Parameters
    ----------
    m_infall_Msun : array_like  subhalo infall (accretion) mass in M_sun
    m_chi_keV     : float       WDM particle mass in keV

    Returns
    -------
    ndarray  ratio in (0, 1]; 1 for M >> M_hm, <1 near/below M_hm
    """
    Mhm = M_hm_Msun(m_chi_keV)
    m   = np.asarray(m_infall_Msun, dtype=float)
    return (1.0 + 60.0 * Mhm / m) ** (-0.17)


# ── Delos (2025) cusp-halo relation ──────────────────────────────────────────

_chr_cache = {}   # {m_chi_keV: CuspHaloWDM instance}

def _get_chr_model(m_chi_keV):
    """Return (cached) CuspHaloWDM for the given WDM particle mass."""
    if m_chi_keV not in _chr_cache:
        from .cusp_halo_relation import CuspHaloWDM
        _chr_cache[m_chi_keV] = CuspHaloWDM(
            mX      = float(m_chi_keV),
            verbose = False,
        )
    return _chr_cache[m_chi_keV]


def cusp_A_array(m_sub_Msun, m_chi_keV, z_obs):
    """Per-subhalo prompt-cusp coefficient A [M_sun/kpc^{1.5}] from Delos (2025).

    Uses the cusp-halo relation (M.S. Delos, ApJ 993, 93, 2025) to assign A
    to each subhalo based on its mass and accretion redshift.

    Halos below the cusp-formation threshold (A_at_z returns nan) are assigned
    A=0, reverting to a plain NFW profile without a central cusp.

    Parameters
    ----------
    m_sub_Msun : array_like  subhalo masses in M_sun
    m_chi_keV  : float       WDM particle mass in keV
    z_obs      : float or array_like
                 Accretion/formation redshift per subhalo (or a scalar applied
                 to all subhalos).  Should be the per-subhalo z_acc from SASHIMI,
                 not the lens redshift z_L.

    Returns
    -------
    ndarray  A values in M_sun/kpc^{1.5}, shape (N,)
    """
    model = _get_chr_model(m_chi_keV)
    m_arr = np.asarray(m_sub_Msun, dtype=float)
    z_arr = np.broadcast_to(np.asarray(z_obs, dtype=float), m_arr.shape)
    A_Mpc = np.array([model.A_at_z(float(m), float(z)) for m, z in zip(m_arr, z_arr)])
    # Convert M_sun Mpc^{-3/2} → M_sun kpc^{-3/2}: multiply by (1 Mpc/1000 kpc)^{3/2}
    A_kpc = A_Mpc * 1e3**-1.5
    # Halos below cusp formation threshold return nan → plain NFW
    A_kpc = np.where(np.isfinite(A_kpc), A_kpc, 0.0)
    return A_kpc


def cusp_A_scalar(M_Msun, m_chi_keV, z_obs):
    """Scalar wrapper for cusp_A_array."""
    return float(cusp_A_array([M_Msun], m_chi_keV, z_obs)[0])


# ── Cusp share of subhalo mass ───────────────────────────────────────────────

def cusp_mass_fraction(rhos, rs, rt, y, n_quad=512):
    """Fraction of the mass inside r_t carried by the prompt cusp, vectorised.

    Returns (M_cuspNFW - M_NFW) / M_cuspNFW for the profile of Delos (2025),
    rho = rho_s sqrt(y^2 + x) / [x^{3/2} (1+x)^2], x = r/r_s, by midpoint
    quadrature in x. Only the ratio rt/rs and y enter; rhos sets no scale here
    and is accepted for call-site symmetry. y = 0 gives exactly 0.
    """
    rs, rt, y = (np.asarray(a, dtype=float) for a in (rs, rt, y))
    X = (rt / rs)[:, None]
    x = X * (np.arange(n_quad) + 0.5) / n_quad
    common = np.sqrt(x) / (1.0 + x) ** 2
    Mc = (common * np.sqrt(y[:, None] ** 2 + x)).sum(1)
    Mn = (common * np.sqrt(x)).sum(1)
    return (Mc - Mn) / Mc
