# Derived from SASHIMI-W, https://github.com/shinichiroando/sashimi-w
# Copyright (c) 2026 Shin'ichiro Ando. MIT License; see THIRD_PARTY_NOTICES.md.
# Modified for Prompt-G(W)DM: Planck 2018 cosmology (details in the docstring below).

"""sashimi_w_planck.py — SASHIMI-W (Ando+) ported to Planck 2018 cosmology.

Identical physics to sashimi_w.py (shinichiroando/sashimi-w on GitHub):
  - WDM mass function via modified EPS (Yang+2011, Benson+2012)
  - Concentration-mass relation from Ludlow+2016 using WDM power spectrum
  - Tidal stripping evolution (Vmax/rmax fitting functions)
  - Critical overdensity modification for WDM Jeans mass (Benson+2012)

Changes from the original:
  - WMAP7 CAMB table replaced with Eisenstein & Hu (1998) fit + Planck 2018 params
  - Cosmological constants hard-coded to Planck 2018 (no external file needed)
"""

import numpy as np
import warnings
from scipy import integrate, optimize, special
from scipy.integrate import odeint
from scipy.interpolate import interp1d, splrep, splev
from scipy.special import cbrt, erf
from numpy.polynomial.hermite import hermgauss

warnings.filterwarnings("ignore", category=RuntimeWarning, append=True)


# ── Physical constants (CGS) ──────────────────────────────────────────────────
cm     = 1.
km     = 1.e5 * cm
s      = 1.
gram   = 1.
c_light = 2.99792e10 * cm / s
G      = 6.6742e-8 * cm**3 / gram / s**2
Mpc    = 3.086e24 * cm
kpc    = Mpc / 1000.
pc     = kpc / 1000.
Msolar = 1.988435e33 * gram


# ── Planck 2018 cosmology (Planck 2018 results VI, Table 2, TT,TE,EE+lowE) ──
h       = 0.674
OmegaB  = 0.049
OmegaM  = 0.315
OmegaC  = OmegaM - OmegaB          # = 0.266
OmegaL  = 1.0 - OmegaM             # flat universe, = 0.685
Omegar  = 0.0
Omega0  = 1.0
pOmega  = [OmegaC + OmegaB, Omegar, OmegaL]
sigma_8 = 0.811
n_s     = 0.965
A_s     = 2.1e-9
k_pivot = 0.05                      # Mpc^{-1}
T_cmb   = 2.725                     # K

H0       = h * 100 * km / s / Mpc
rhocrit0 = 3 * H0**2 / (8.0 * np.pi * G)


# ── Planck 2018 P(k) via CAMB ─────────────────────────────────────────────────

def _build_Pk_interp_camb():
    """Compute linear CDM P(k) at z=0 with Planck 2018 params using CAMB.

    Returns an interp1d over k [h/Mpc] → P(k) [(Mpc/h)^3].
    """
    import camb
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0     = h * 100,
        ombh2  = OmegaB * h**2,
        omch2  = OmegaC * h**2,
        mnu    = 0.06,
        omk    = 0,
        TCMB   = T_cmb,
    )
    pars.InitPower.set_params(As=A_s, ns=n_s, r=0)
    pars.set_matter_power(redshifts=[0.0], kmax=1e3)
    pars.NonLinear = camb.model.NonLinear_none
    results  = camb.get_results(pars)
    kh, _, pk = results.get_matter_power_spectrum(
        minkh=1e-4, maxkh=1e3, npoints=2000,
    )
    return interp1d(kh, pk[0], bounds_error=False,
                    fill_value=(pk[0][0], pk[0][-1]))


k_min     = 1e-4   # h/Mpc  (used elsewhere in the class)
k_max     = 1e3    # h/Mpc
Pk_interp = _build_Pk_interp_camb()


# ── subhalos class — identical to sashimi_w except cosmology & Pk_interp ─────

class subhalos:
    """WDM subhalo catalog following Ando (sashimi-w) with Planck 2018 cosmology.

    Parameters
    ----------
    mass_wdm : float
        WDM particle mass in keV (thermal relic).
    """

    def __init__(self, mass_wdm=6.0):
        self.mass_wdm = mass_wdm

        self.G_units    = G * (Msolar / Mpc) * (s**2 / km**2)
        self.Rhocrit_z  = 3.0 / (8.0 * np.pi * self.G_units) * 1e4   # M_sun/(Mpc/h)^3 h^2
        self.Omz        = OmegaM
        self.Rhomean_z  = self.Rhocrit_z * self.Omz                    # M_sun/(Mpc/h)^3 h^2

        # Mass / radius grids in h-units
        self.MassMin  = 1e-12
        self.MassMax  = 1e18
        self.dlogm    = (np.log10(self.MassMax) - np.log10(self.MassMin)) / (100 - 1)
        self.logM0    = np.log10(self.MassMin) + np.arange(100) * self.dlogm + 0.5 * self.dlogm
        self.filter_Mass = 10**self.logM0
        # Sharp-k filter radius [Mpc/h], Schneider (2014)
        self.R = cbrt(self.filter_Mass / (4. / 3 * np.pi * self.Rhomean_z)) / 2.5

        # WDM free-streaming scale [Mpc/h], Viel+2005
        self.a_wdm = (0.049 * (1. / self.mass_wdm)**1.11
                      * (OmegaC / 0.25)**0.11
                      * (h / 0.7)**1.22)

        # σ(M) with sharp-k filter and WDM transfer function
        log_k_lo = np.log10(k_min)
        log_k_hi = np.log10((9 * np.pi / 2)**(1. / 3.) / self.R)      # per-mass upper limit
        dlogk    = (log_k_hi - log_k_lo) / (500 - 1)

        tot = np.zeros(100)
        for ii in range(500):
            lk = log_k_lo + dlogk * ii
            kv = 10**lk
            wdm_fac = (1. + (self.a_wdm * kv)**(2 * 1.12))**(-5. / 1.12)
            tot += Pk_interp(kv) * kv**2 * kv * np.log(10) * wdm_fac * dlogk

        sigma_sq    = tot / (2 * np.pi**2)
        self.Sigma  = np.sqrt(sigma_sq)
        self.sig_interp = interp1d(self.filter_Mass, self.Sigma,
                                   bounds_error=False, fill_value='extrapolate')
        MassIn8Mpc  = 4. / 3 * np.pi * 8**3 * self.Rhomean_z
        self.normalise = self.sig_interp(MassIn8Mpc) / sigma_8
        self.Sigma  /= self.normalise
        self.Sigma_Sq   = self.Sigma**2
        self.Sigma_interp = interp1d(self.filter_Mass, self.Sigma,
                                     bounds_error=False, fill_value='extrapolate')

    # ── Helper methods ────────────────────────────────────────────────────────

    def dlnSigmadlnM_interp(self, M):
        lnS  = np.log(self.Sigma)
        lnM  = np.log(self.filter_Mass)
        deriv = np.diff(lnS) / np.diff(lnM)
        return np.interp(M, lnM[:-1], deriv)

    def TopHat(self, k, r):
        return 3.0 / (k * r)**2 * (np.sin(k * r) / (k * r) - np.cos(k * r))

    def SigmaIntegrand(self, k, r):
        a   = self.a_wdm
        nu  = 1.12
        return (k**2 * Pk_interp(k) * self.TopHat(k, r)**2
                * (1 + (a * k)**(2 * nu))**(-5. / nu))

    def integratePk_th(self, kmin, kmax, r):
        log_lo  = np.log10(kmin)
        log_hi  = np.log10(kmax)
        dlogk   = (log_hi - log_lo) / (500 - 1)
        logk_th = np.reshape(log_lo + np.arange(500) * dlogk, (500, 1))
        tot     = np.sum(self.SigmaIntegrand(10**logk_th, r) * 10**logk_th * np.log(10), axis=0)
        edge_lo = self.SigmaIntegrand(10**(log_lo - dlogk), r) * 10**(log_lo - dlogk) * np.log(10)
        edge_hi = self.SigmaIntegrand(10**(log_hi + dlogk), r) * 10**(log_hi + dlogk) * np.log(10)
        return (tot + 0.5 * edge_lo + 0.5 * edge_hi) * dlogk / (2 * np.pi**2)

    def linear_growth_factor(self, Omega_m0, Omega_l0, z):
        if len(np.atleast_1d(z)) == 2:
            z1, z2 = z[0], z[1]
        else:
            z1, z2 = 0., z
        def gz(zz, Om, Ol):
            Olz = Ol / (Ol + Om * (1. + zz)**3)
            Omz = 1. - Olz
            return 2.5 * Omz / (Omz**(4./7.) - Olz + (1. + Omz/2.) * (1. + Olz/70.))
        return (gz(z2, Omega_m0, Omega_l0) / (1. + z2)) / (gz(z1, Omega_m0, Omega_l0) / (1. + z1))

    def fc(self, x):
        return np.log(1 + x) - x / (1 + x)

    def g(self, z):
        return (OmegaB + OmegaC) * (1. + z)**3 + Omegar * (1 + z)**4 + OmegaL

    def rhocrit(self, z):
        return 3.0 * self.Hz(z)**2 / (8.0 * np.pi * G)

    def Hz(self, z):
        return H0 * np.sqrt(OmegaL + OmegaM * (1. + z)**3)

    def Omegaz(self, p, x):
        E = p[0] * (1 + x)**3 + p[1] * (1 + x)**2 + p[2]
        return p[0] * (1 + x)**3 / E

    def Delc(self, x):
        return 18 * np.pi**2 + 82. * x - 39 * x**2

    def growthD(self, z):
        Omega_Lz = OmegaL / (OmegaL + OmegaM * (1 + z)**3)
        Omega_Mz = 1 - Omega_Lz
        phiz = Omega_Mz**(4./7.) - Omega_Lz + (1 + Omega_Mz/2.) * (1 + Omega_Lz/70.)
        phi0 = OmegaM**(4./7.) - OmegaL + (1 + OmegaM/2.) * (1 + OmegaL/70.)
        return (Omega_Mz / OmegaM) * (phi0 / phiz) / (1 + z)

    def dOdz(self, z):
        return -OmegaL * 3 * OmegaM * (1 + z)**2 / (OmegaL + OmegaM * (1 + z)**3)**2

    def dDdz(self, z):
        Omega_Lz = OmegaL / (OmegaL + OmegaM * (1 + z)**3)
        Omega_Mz = 1 - Omega_Lz
        phiz  = Omega_Mz**(4./7.) - Omega_Lz + (1 + Omega_Mz/2.) * (1 + Omega_Lz/70.)
        phi0  = OmegaM**(4./7.) - OmegaL + (1 + OmegaM/2.) * (1 + OmegaL/70.)
        dphidz = self.dOdz(z) * ((-4./7.) * Omega_Mz**(-3./7.)
                                  + (Omega_Mz - Omega_Lz) / 140. + 1./70. - 1.5)
        return (phi0 / OmegaM) * (-self.dOdz(z) / (phiz * (1 + z))
                                   - Omega_Mz * (dphidz * (1 + z) + phiz) / phiz**2 / (1 + z)**2)

    def sigmaMz(self, M, z):
        return self.Sigma_interp(M) * self.growthD(z)

    def dsdm(self, M, z):
        sigma0 = self.Sigma_interp(M)
        dsdM0  = self.dlnSigmadlnM_interp(np.log(M)) * 2. * sigma0**2 / M
        return dsdM0 * self.growthD(z)

    def xi(self, M):
        return (M * (1e10 * h**-1)**-1)**-1

    def Mzi(self, M0, z):
        a  = 1.686 * np.sqrt(2. / np.pi) * self.dDdz(0) + 1.
        zf = -0.0064 * np.log10(M0)**2 + 0.0237 * np.log10(M0) + 1.8837
        q  = 4.137 * zf**-0.9476
        fM0 = (self.sigmaMz(M0/q, 0)**2 - self.sigmaMz(M0, 0)**2)**-0.5
        return M0 * (1 + z)**(a * fM0) * np.exp(-fM0 * z)

    def Mzzi(self, M0, z, zi):
        Mzi0 = self.Mzi(M0, zi)
        zf   = -0.0064 * np.log10(M0)**2 + 0.0237 * np.log10(M0) + 1.8837
        q    = 4.137 * zf**-0.9476
        fMzi = (self.sigmaMz(Mzi0/q, zi)**2 - self.sigmaMz(Mzi0, zi)**2)**-0.5
        alpha = fMzi * (1.686 * np.sqrt(2./np.pi) * self.growthD(zi)**-2 * self.dDdz(zi) + 1)
        beta  = -fMzi
        return Mzi0 * (1 + z - zi)**alpha * np.exp(beta * (z - zi))

    def dMdz(self, M0, z, zi, sigmafac=0):
        Mzi0  = self.Mzi(M0, zi)
        zf    = -0.0064 * np.log10(M0)**2 + 0.0237 * np.log10(M0) + 1.8837
        q     = 4.137 * zf**-0.9476
        fMzi  = (self.sigmaMz(Mzi0/q, zi)**2 - self.sigmaMz(Mzi0, zi)**2)**-0.5
        alpha = fMzi * (1.686 * np.sqrt(2./np.pi) * self.growthD(zi)**-2 * self.dDdz(zi) + 1)
        beta  = -fMzi
        Mzzidef = Mzi0 * (1 + z - zi)**alpha * np.exp(beta * (z - zi))
        Mzzivir = self.Mvir_from_M200_fit(Mzzidef * Msolar, z)
        return (beta + alpha / (1 + z - zi)) * Mzzivir / Msolar

    def Mvir_from_M200(self, M200, z):
        gz   = self.g(z)
        c200 = self.conc200(M200, z)
        r200 = (3. * M200 / (4 * np.pi * 200 * rhocrit0 * gz))**(1./3.)
        rs   = r200 / c200
        rhos = M200 / (4 * np.pi * rs**3 * self.fc(c200))
        Dc   = self.Delc(self.Omegaz(pOmega, z) - 1.)
        rvir = optimize.fsolve(
            lambda r: 3. * (rs/r)**3 * self.fc(r/rs) * rhos - Dc * rhocrit0 * gz,
            r200,
        )
        return 4 * np.pi * rs**3 * rhos * self.fc(rvir / rs)

    def Mvir_from_M200_fit(self, M200, z):
        a1, a2, a3, a4 = 0.5116, -0.4283, -3.13e-3, -3.52e-5
        Oz = self.Omegaz(pOmega, z)
        def ffunc(x):
            return x**3 * (np.log(1. + 1./x) - 1./(1. + x))
        def xfunc(f):
            p = a2 + a3 * np.log(f) + a4 * np.log(f)**2
            return (a1 * f**(2*p) + (3./4.)**2)**-0.5 + 2.*f
        return (self.Delc(Oz - 1) / 200. * M200
                * self.conc200(M200, z)**-3
                * xfunc(self.Delc(Oz - 1) / 200. * ffunc(1./self.conc200(M200, z)))**-3)

    def delc_Y11(self, M, z):
        """WDM critical overdensity, Benson+2012 Eq. 7."""
        gx   = 1.5
        z_eq = 3600 * (OmegaM * h**2 / 0.15) - 1
        Mj   = (3.06e8 * ((1 + z_eq) / 3000)**1.5
                * (OmegaM * h**2 / 0.15)**0.5
                * (gx / 1.5)**-1
                * self.mass_wdm**-4)
        x  = np.log(M / Mj)
        hh = 1. / (1 + np.exp((x + 2.4) / 0.1))
        return (1.686 / self.growthD(z)
                * (hh * (0.04 / np.exp(2.3 * x))
                   + (1 - hh) * np.exp(0.31687 / np.exp(0.809 * x))))

    def s_Y11(self, M):
        return self.sigmaMz(M, 0)**2

    def Ffunc_Yang(self, delc1, delc2, sig1, sig2):
        return ((2 * np.pi)**-0.5 * (delc2 - delc1) * (sig2 - sig1)**-1.5
                * np.exp(-(delc2 - delc1)**2 / (2 * (sig2 - sig1))))

    # ── Concentration–mass relation (Ludlow+2016) ─────────────────────────────

    def conc200(self, M, z):
        M = M / Msolar / h       # convert to M_sun/h (h-units)

        R_th       = cbrt(self.filter_Mass / (4./3 * np.pi * self.Rhomean_z))
        Sigma_Sq_th = self.integratePk_th(k_min, k_max, R_th)
        Sigma_th    = np.sqrt(Sigma_Sq_th)
        sig_interp_th = interp1d(self.filter_Mass, Sigma_th,
                                 bounds_error=False, fill_value='extrapolate')
        MassIn8Mpc = 4./3 * np.pi * 8**3 * self.Rhomean_z
        normalise_th = sig_interp_th(MassIn8Mpc) / sigma_8
        Sigma_th    /= normalise_th
        Sigma_Sq_th  = Sigma_th**2

        A        = 650. / 200.
        f        = 0.02
        delta_sc = 1.686
        OmL      = 1. - OmegaM
        sig2_interp_th = splrep(self.logM0 - 10., Sigma_Sq_th, k=1)

        def _c_scalar(Mi, zi):
            index = np.argmin(np.abs(10**self.logM0 - Mi))
            c_arr  = 10**(np.arange(100) * 4. / 99.)
            M2     = (np.log(2.) - 0.5) / (np.log(1. + c_arr) - c_arr / (1. + c_arr))
            rho_2  = 200. * c_arr**3 * M2
            rhoc   = rho_2 / (200. * A)
            z2     = (1./OmegaM * (rhoc * (OmegaM*(1+zi)**3 + OmL) - OmL))**0.3333 - 1.
            dsc_z2 = delta_sc / self.linear_growth_factor(OmegaM, OmL, z2)
            dsc_0  = delta_sc / self.linear_growth_factor(OmegaM, OmL, zi)
            s2fM   = splev(self.logM0[index] - 10. + np.log10(f), sig2_interp_th)
            s2M    = Sigma_Sq_th[index]
            arg    = A * rhoc / c_arr**3 - (1. - erf((dsc_z2 - dsc_0) / np.sqrt(2.*(s2fM - s2M))))
            mask   = np.isfinite(arg)
            return np.interp(0, arg[mask], c_arr[mask])

        M = np.atleast_1d(M)
        z = np.atleast_1d(z)
        c = np.array([_c_scalar(float(mi), float(zi))
                      for mi, zi in np.nditer([M.ravel(), np.broadcast_to(z, M.shape).ravel()])])
        return c.reshape(M.shape) if M.shape else float(c[0])

    # ── Merger-rate integral Na ───────────────────────────────────────────────

    def Na_calc(self, ma, zacc, Mhost, z0=0, N_herm=200, Nrand=1000, sigmafac=0):
        """Accretion rate Na, Yang+2011 Eq. 3, with WDM critical overdensity."""
        zacc_2d = zacc.reshape(len(zacc), 1)
        M200_0  = self.Mzzi(Mhost, zacc_2d, z0)
        xxi, wwi = hermgauss(N_herm)
        xxi = xxi.reshape(len(xxi), 1, 1)
        wwi = wwi.reshape(len(wwi), 1, 1)
        sigmalogM200 = 0.12 - 0.15 * np.log10(M200_0 / Mhost)
        logM200 = np.sqrt(2) * sigmalogM200 * xxi + np.log10(M200_0)
        M200    = 10**logM200
        mmax    = np.minimum(M200, Mhost / 2.)
        Mmax    = np.minimum(M200_0 + mmax, Mhost)
        zlist   = zacc_2d * np.linspace(1, 0, Nrand)
        iMmax   = np.argmin(np.abs(self.Mzzi(Mhost, zlist, z0) - Mmax), axis=-1)
        z_Max   = zlist[np.arange(len(zlist)), iMmax]
        z_Max_3d = z_Max.reshape(N_herm, len(zlist), 1)
        delcM   = self.delc_Y11(Mmax, z_Max_3d)
        delca   = self.delc_Y11(ma, zacc_2d)
        sM      = self.s_Y11(Mmax)
        sa      = self.s_Y11(ma)
        xmax    = (delca - delcM)**2 / (2 * (self.s_Y11(mmax) - sM))
        normB   = special.gamma(0.5) * special.gammainc(0.5, xmax) / np.sqrt(np.pi)
        Phi     = self.Ffunc_Yang(delcM, delca, sM, sa) / normB * np.heaviside(mmax - ma, 0)
        F2      = np.sum(np.nan_to_num(Phi) * wwi / np.sqrt(np.pi), axis=0)
        Na      = F2 * self.dsdm(ma, 0) * self.dMdz(Mhost, zacc_2d, z0, sigmafac) * (1 + zacc_2d)
        return Na

    # ── Main catalog generator ────────────────────────────────────────────────

    def rs_rhos_calc(self, M0, redshift=0.0, dz=0.1, zmax=7.0, N_ma=100,
                     sigmalogc=0.128, N_herm=5, logmamin=1, logmamax=None,
                     sigmafac=0, N_hermNa=200, profile_change=True):
        """Compute subhalo properties at accretion and after tidal stripping.

        Parameters
        ----------
        M0        : float   Host halo M200 in M_sun.
        redshift  : float   Lens (host) redshift.
        dz        : float   Accretion redshift step.
        zmax      : float   Maximum accretion redshift.
        N_ma      : int     Number of accretion-mass grid points.
        sigmalogc : float   Scatter in log10(c).
        N_herm    : int     Gauss-Hermite order for concentration scatter.
        logmamin  : float   log10(m_min / M_sun).
        logmamax  : float or None  log10(m_max / M_sun); default 0.1 M0.
        N_hermNa  : int     Gauss-Hermite order in Na_calc.
        profile_change : bool  Evolve NFW profile through tidal stripping.

        Returns
        -------
        ma200, z_acc, rs_acc[kpc], rhos_acc[M_sun/pc³],
        m0, rs_z0[kpc], rhos_z0[M_sun/pc³], ct_z0, weight, survive
        All arrays are 1-D with length len(zdist)*N_herm*N_ma.
        """
        zdist  = np.arange(redshift + dz, zmax + dz, dz)
        if logmamax is None:
            logmamax = np.log10(0.1 * M0)
        ma200  = np.logspace(logmamin, logmamax, N_ma)

        rs_acc   = np.zeros((len(zdist), N_herm, N_ma))
        rhos_acc = np.zeros_like(rs_acc)
        rs_z0    = np.zeros_like(rs_acc)
        rhos_z0  = np.zeros_like(rs_acc)
        ct_z0    = np.zeros_like(rs_acc)
        survive  = np.zeros_like(rs_acc)
        m0_mat   = np.zeros_like(rs_acc)

        def Mzvir(z):
            Mz200    = self.Mzzi(M0, z, 0)
            Mz200sol = Mz200 * Msolar
            return self.Mvir_from_M200(Mz200sol, z) / Msolar

        def AMz(z):
            loga = ((-0.0019 * np.log10(Mzvir(z)) + 0.045) * z
                    + (0.0097 * np.log10(Mzvir(z)) - 0.313))
            return 10**loga

        def zetaMz(z):
            return ((-5.55e-5 * np.log10(Mzvir(z)) + 1.43e-3) * z
                    + (3.34e-4 * np.log10(Mzvir(z)) - 8.11e-3))

        def tdynz(z):
            Oz_z = self.Omegaz(pOmega, z)
            return (1.628 * h**-1
                    * (self.Delc(Oz_z - 1) / 178.)**-0.5
                    * (self.Hz(z) / H0)**-1
                    * 86400 * 365 * 1e9)

        def msolve(m, z):
            return (AMz(z) * (m / tdynz(z)) * (m / Mzvir(z))**zetaMz(z)
                    / (self.Hz(z) * (1 + z)))

        x1, w1 = hermgauss(N_herm)
        x1 = x1.reshape(N_herm, 1)
        w1 = w1.reshape(N_herm, 1)

        for iz, zacc_i in enumerate(zdist):
            ma     = self.Mvir_from_M200(ma200 * Msolar, zacc_i) / Msolar
            Oz     = self.Omegaz(pOmega, zacc_i)
            zcalc  = np.linspace(zacc_i, redshift, 100)
            sol    = odeint(msolve, ma, zcalc)
            m0     = sol[-1]

            c200sub = self.conc200(ma200 * Msolar, zacc_i)
            rvirsub = (3 * ma * Msolar
                       / (4 * np.pi * rhocrit0 * self.g(zacc_i) * self.Delc(Oz - 1)))**(1./3.)
            r200sub = (3 * ma200 * Msolar
                       / (4 * np.pi * rhocrit0 * self.g(zacc_i) * 200))**(1./3.)
            c_mz   = c200sub * rvirsub / r200sub

            log10c_sub = np.sqrt(2) * sigmalogc * x1 + np.log10(c_mz)
            c_sub      = 10.**log10c_sub
            rs_acc[iz] = rvirsub / c_sub
            rhos_acc[iz] = ma * Msolar / (4 * np.pi * rs_acc[iz]**3 * self.fc(c_sub))

            if profile_change:
                rmax_acc = rs_acc[iz] * 2.163
                Vmax_acc = np.sqrt(rhos_acc[iz] * 4 * np.pi * G / 4.625) * rs_acc[iz]
                Vmax_z0  = Vmax_acc * (2**0.4 * (m0/ma)**0.3 * (1 + m0/ma)**-0.4)
                rmax_z0  = rmax_acc * (2**-0.3 * (m0/ma)**0.4 * (1 + m0/ma)**0.3)
                rs_z0[iz]   = rmax_z0 / 2.163
                rhos_z0[iz] = (4.625 / (4 * np.pi * G)) * (Vmax_z0 / rs_z0[iz])**2
            else:
                rs_z0[iz]   = rs_acc[iz]
                rhos_z0[iz] = rhos_acc[iz]

            ctemp = np.linspace(0, 100, 1000)
            ftemp = interp1d(self.fc(ctemp), ctemp, fill_value='extrapolate')
            ct_z0[iz]   = ftemp(m0 * Msolar / (4 * np.pi * rhos_z0[iz] * rs_z0[iz]**3))
            survive[iz] = (ct_z0[iz] > 0.77).astype(float)
            m0_mat[iz]  = m0[np.newaxis, :]

        Na = self.Na_calc(ma, zdist, M0, z0=0, N_herm=N_hermNa, Nrand=1000,
                          sigmafac=sigmafac)
        Na_total = integrate.simpson(integrate.simpson(Na, x=np.log(ma)), x=np.log(1 + zdist))
        weight   = Na / (1. + zdist.reshape(len(zdist), 1))
        weight   = weight / np.sum(weight) * Na_total
        weight   = weight.reshape(len(zdist), 1, N_ma) * w1 / np.sqrt(np.pi)

        N_flat = len(zdist) * N_herm * N_ma
        z_acc_out   = (zdist.reshape(len(zdist), 1, 1) * np.ones((1, N_herm, N_ma))).reshape(N_flat)
        ma200_out   = (ma200 * np.ones((len(zdist), N_herm, 1))).reshape(N_flat)
        m0_out      = m0_mat.reshape(N_flat)
        rs_acc_out  = rs_acc.reshape(N_flat)
        rhos_acc_out = rhos_acc.reshape(N_flat)
        rs_z0_out   = rs_z0.reshape(N_flat)
        rhos_z0_out = rhos_z0.reshape(N_flat)
        ct_z0_out   = ct_z0.reshape(N_flat)
        weight_out  = weight.reshape(N_flat)
        survive_out = (survive == 1).reshape(N_flat)

        return (ma200_out, z_acc_out,
                rs_acc_out / kpc,  rhos_acc_out / (Msolar / pc**3),
                m0_out,
                rs_z0_out / kpc,   rhos_z0_out / (Msolar / pc**3),
                ct_z0_out, weight_out, survive_out)
