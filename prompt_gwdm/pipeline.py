"""glow_pipeline.py
Complete GW lensing pipeline — no FIONA dependency.

Uses GLoW lens objects (Psi_NFW, Psi_SIS, Psi_offcenterNFW, CombinedLens)
for both Fermat-potential image finding (scipy.optimize.root) and F(f)
computation (It_SingleContour_C / It_MultiContour_C + Fw_FFT_C).

Unit convention throughout: SI (meters, kg, seconds) — same as SASHIMI internals.

Public API
----------
MacroLens               — host NFW + SIS BCG + heavy subhalos, image finding
MicroLens               — light subhalos near image, WO/GO split
WaveOpticsMicroLens     — F(f) via GLoW It_SingleContour_C pipeline
WDMMicroLens            — MicroLens + WDM mass-function suppression + prompt cusps
WDMWaveOpticsMicroLens  — WaveOpticsMicroLens + proper cusp-NFW lensing (Delos 2025)
WDMWaveOpticsMicroLensV2 — WDMWaveOpticsMicroLens + It_MultiContour_C fallback
"""
import astropy.units as _u
import numpy as np
from astropy.cosmology import Planck18 as _cosmo
from scipy import optimize

from . import sashimi_c

_sh    = sashimi_c.subhalo_properties()
_sh.Hz = 1.0 / _sh.s

from glow.freq_domain_c import Fw_FFT_C
from glow.lenses import CombinedLens, Psi_Ext, Psi_NFW, Psi_offcenterNFW, Psi_SIS
from glow.time_domain_c import It_SingleContour_C

try:
    # Only needed by the GLoW contour path (build_lens_glow). The brute-force
    # solver builds its own psi(u) tables, so stock GLoW is sufficient.
    from glow.lenses import Psi_offcenterCuspNFW
except ImportError:                                   # pragma: no cover
    Psi_offcenterCuspNFW = None

from .wdm import c_WDM_ratio, cusp_A_array, f_WDM

# ── NFW convergence helper ────────────────────────────────────────────────────

def _kappa_nfw(u):

    if u < 1.0:
        return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(1.0-u*u)*np.arctanh(np.sqrt((1.0-u)/(1.0+u))))
    elif u > 1.0:
        return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(u*u-1.0)*np.arctan(np.sqrt((u-1.0)/(1.0+u))))
    else:
        return 1.0/3.0


# ── Cusp-NFW table builder ────────────────────────────────────────────────────

def _compute_cuspnfw_tables(rhos, rs, cusp_A, Sigma_cr, xi0, n_pts=150):
    """Compute dimensionless ψ, α, dα/du tables for one cusp-NFW WO subhalo.

    Density profile (Delos 2025):
        ρ(r) = ρ_s √(y²+x) / (x^{3/2}(1+x)²),  x=r/r_s,  y=A/(ρ_s r_s^{3/2})

    Returns four 1-D arrays (each of length n_pts) in GLoW dimensionless units
    (impact parameter u = R/xi0):
        u_arr, psi_arr, alpha_arr, dalpha_arr
    """
    from scipy.integrate import cumulative_trapezoid, quad

    y_par = cusp_A / (rhos * rs**1.5)   # dimensionless cusp parameter
    xs    = rs / xi0                     # NFW scale radius in Fresnel units

    # κ(u=1) > 1 means the cusp pushes the effective Einstein radius above the
    # Fresnel scale, creating a microimage at u < 1.  GLoW's Struve-function
    # machinery then evaluates K_ν at a negative/zero argument → GSL domain
    # error cascade.  Raise so the caller falls back to plain NFW for this sub.
    def _kappa_at_u1():
        s = 1.0 / xs
        v_max = np.arcsinh(500.0 / s)
        def _ig(v, _s=s):
            x = _s * np.cosh(v)
            return np.sqrt(y_par**2 + x) / (x**0.5 * (1.0 + x)**2)
        sig, _ = quad(_ig, 0.0, v_max, limit=200, epsrel=1e-6)
        return 2.0 * rhos * rs * sig / Sigma_cr

    if _kappa_at_u1() > 1.0:
        raise ValueError(
            "cusp microimage: κ(u=1) > 1 — cusp-NFW Einstein radius exceeds "
            "Fresnel scale; GLoW Bessel-K domain error; fallback to plain NFW"
        )

    u_min = 1e-6
    u_max = 100.0
    u_arr     = np.logspace(np.log10(u_min), np.log10(u_max), n_pts)
    kappa_arr = np.empty(n_pts)

    for j, u in enumerate(u_arr):
        s = u / xs                       # = u * xi0 / rs, projected radius in units of r_s

        # Sinh substitution: t = s·sinh(v), dt = s·cosh(v) dv
        # x(v) = s·cosh(v); integrand_v bounded at v=0: g(0) ≈ √(y²+s)/(√s·(1+s)²)
        v_max = np.arcsinh(500.0 / s)

        def integrand_v(v, _s=s):
            x = _s * np.cosh(v)
            return np.sqrt(y_par**2 + x) / (x**0.5 * (1.0 + x)**2)

        Sigma_j, _ = quad(integrand_v, 0.0, v_max, limit=200, epsrel=1e-6)
        kappa_arr[j] = 2.0 * rhos * rs * Sigma_j / Sigma_cr

    if not np.all(np.isfinite(kappa_arr)):
        raise ValueError("_compute_cuspnfw_tables: kappa_arr contains NaN/Inf "
                         "(quad failed for extreme sub parameters); fallback to plain NFW")

    # α(u) = (2/u) ∫₀^u κ(u') u' du'  via cumulative trapezoid
    cum_int   = cumulative_trapezoid(kappa_arr * u_arr, u_arr, initial=0.0)
    alpha_arr = 2.0 * cum_int / (u_arr + 1e-30)

    # dα/du = 2κ(u) − α(u)/u  (exact from Leibniz rule)
    # ∝ u^{-1/2} near origin; cap at innermost table value to prevent
    # ∞ extrapolation when GLoW evaluates ddpsi_vec at u < u_arr[0].
    dalpha_arr = 2.0 * kappa_arr - alpha_arr / u_arr
    dalpha_arr = np.minimum(dalpha_arr, dalpha_arr[0])

    # ψ(u) = ∫₀^u α(u') du'
    psi_arr = cumulative_trapezoid(alpha_arr, u_arr, initial=0.0)

    return u_arr.copy(), psi_arr.copy(), alpha_arr.copy(), dalpha_arr.copy()


def _compute_nfw_psi_table(psi0, xs, u_arr):
    """ψ(u) table for plain NFW.  psi0 = 4 κ_s xs²  (GLoW convention), xs in xi0 units."""
    from scipy.integrate import cumulative_trapezoid
    kappa_s   = psi0 / (4.0 * xs**2)
    kappa_arr = np.array([kappa_s * _kappa_nfw(u / xs) for u in u_arr])
    cum       = cumulative_trapezoid(kappa_arr * u_arr, u_arr, initial=0.0)
    alpha_arr = 2.0 * cum / (u_arr + 1e-30)
    return cumulative_trapezoid(alpha_arr, u_arr, initial=0.0)


# ── GLoW-native combined-lens wrapper ─────────────────────────────────────────

class _GlowCombined:
    """Thin wrapper around GLoW CombinedLens exposing psi/dpsi_vec/ddpsi_vec.

    Exists so MacroLens.find_stationary_points can call these methods
    uniformly regardless of lens type.
    """

    def __init__(self, glow_lens):
        self._lens = glow_lens

    def psi(self, x1, x2):
        return float(self._lens.psi(float(x1), float(x2)))

    def dpsi_vec(self, x1, x2):
        d = self._lens.dpsi_vec(float(x1), float(x2))
        return float(d[0]), float(d[1])

    def ddpsi_vec(self, x1, x2):
        d = self._lens.ddpsi_vec(float(x1), float(x2))
        return float(d[0]), float(d[1]), float(d[2])

    @property
    def glow_lens(self):
        return self._lens


# ═════════════════════════════════════════════════════════════════════════════
# MacroLens
# ═════════════════════════════════════════════════════════════════════════════

class MacroLens:

    def __init__(self, M200_per_Msun, c200, z_L, z_S, y_src,
                 rng_seed=42, include_bcg=True, bcg_model='sis',
                 bcg_sigma_v_kms=300.0, include_subs=True,
                 heavy_sub_mass_frac=1.e-3, truncated_nfw=True,
                 f_Hz_min=1.e-4, f_Hz_max=1.e1, w_th_GO=1.e2):

        self.M200_per_Msun   = M200_per_Msun
        self.c200            = c200
        self.z_L             = z_L
        self.z_S             = z_S
        self.y_src           = y_src
        self.include_bcg     = include_bcg
        self.bcg_model       = bcg_model
        self.bcg_sigma_v_kms = bcg_sigma_v_kms

        self.M200    = M200_per_Msun * _sh.Msun
        self.rng     = np.random.default_rng(rng_seed)

        self.D_L  = _cosmo.angular_diameter_distance(z_L).to_value(_u.Mpc) * _sh.Mpc
        self.D_S  = _cosmo.angular_diameter_distance(z_S).to_value(_u.Mpc) * _sh.Mpc
        self.D_LS = _cosmo.angular_diameter_distance_z1z2(z_L, z_S).to_value(_u.Mpc) * _sh.Mpc
        self.d_eff = self.D_L * self.D_LS / ((1.0 + z_L) * self.D_S)

        self.R200   = np.cbrt(3.0*self.M200 / (4.0*np.pi*200.0*_sh.rhocrit(z_L)))
        self.R_s    = self.R200 / c200
        self.rho_s  = self.M200 / (4.0*np.pi*self.R_s**3*(np.log1p(c200)-c200/(1.0+c200)))

        self.Sigma_cr = _sh.c**2 / (4.0*np.pi*_sh.G*(1.0+z_L)*self.d_eff)
        self.kappa_s  = self.rho_s * self.R_s / self.Sigma_cr
        self.xi0      = self.R_s

        self.r_E_SIS  = (bcg_sigma_v_kms*_sh.km/_sh.s)**2 / (_sh.G*self.Sigma_cr)
        self.y_code   = y_src * self.r_E_SIS / self.xi0

        self.f_min    = f_Hz_min * _sh.Hz
        self.f_max    = f_Hz_max * _sh.Hz
        self.w_th_GO  = w_th_GO
        self.w_host   = 2.0*np.pi*self.f_min*self.R_s**2 / (_sh.c*self.d_eff)
        self.is_GO_host = (self.w_host >= self.w_th_GO)

        self.sh_obs = sashimi_c.subhalo_observables(
            M0_per_Msun=M200_per_Msun, redshift=z_L, M0_at_redshift=True
        )

        if include_subs:
            self.subs = self.draw_heavy_subhalos(heavy_sub_mass_frac=heavy_sub_mass_frac)
            self.Psi  = self.build_lens(subs=self.subs, truncated_nfw=truncated_nfw)
        else:
            self.Psi  = self.build_lens(subs=None)
        self.images = self.find_stationary_points(Psi=self.Psi)


    def draw_heavy_subhalos(self, heavy_sub_mass_frac=1.e-3):
        self.heavy_sub_mass_frac = heavy_sub_mass_frac
        mth = heavy_sub_mass_frac * self.M200
        _, _, _, _, m0, rs0, rhos0, ct0 = self.sh_obs.subhalo_catalog_MC(
            mth=mth, rng=self.rng
        )
        idx          = np.argsort(m0)[::-1]
        self.m_sub   = m0[idx]   * _sh.Msun
        self.rs_sub  = rs0[idx]  * _sh.kpc
        self.rhos_sub= rhos0[idx]* _sh.Msun / _sh.pc**3
        self.rt_sub  = ct0[idx]  * self.rs_sub

        self.Mvir       = _sh.Mvir_from_M200_fit(self.M200, self.z_L)
        delta_c_vir     = _sh.Delc((_sh.OmegaM*(1.+self.z_L)**3)/_sh.g(self.z_L)-1.)
        self.Rvir       = np.cbrt(3.*self.Mvir/(4.*np.pi*delta_c_vir*_sh.rhocrit(self.z_L)))

        R_grid  = np.linspace(0., self.Rvir, 4096, endpoint=True)
        n_grid  = R_grid**2 / (R_grid**2 + self.R_s**2)**1.5
        F_grid  = np.zeros_like(R_grid)
        dR      = np.diff(R_grid)
        F_grid[1:] = np.cumsum(0.5*(n_grid[1:]+n_grid[:-1])*dR)
        F_grid /= F_grid[-1]

        u         = self.rng.random(len(m0))
        r3d       = np.interp(u, F_grid, R_grid)
        cos_theta = 1. - 2.*self.rng.random(len(m0))
        sin_theta = np.sqrt(1. - cos_theta**2)
        phi       = 2.*np.pi*self.rng.random(len(m0))
        self.x1_sub = r3d*sin_theta*np.cos(phi) / self.xi0
        self.x2_sub = r3d*sin_theta*np.sin(phi) / self.xi0

        self.w_sub     = 2.*np.pi*self.f_min*self.rs_sub**2/(_sh.c*self.d_eff)
        self.is_GO_sub = (self.w_sub >= self.w_th_GO)
        self.is_WO_sub = ~self.is_GO_sub

        return {
            'm_sub':         self.m_sub,
            'rs_sub':        self.rs_sub,
            'rhos_sub':      self.rhos_sub,
            'rt_sub':        self.rt_sub,
            'x1_sub':        self.x1_sub,
            'x2_sub':        self.x2_sub,
            'x1_offset_sub': self.x1_sub,
            'x2_offset_sub': self.x2_sub,
            'is_GO_sub':     self.is_GO_sub,
            'is_WO_sub':     self.is_WO_sub,
        }


    def build_lens(self, subs=None, truncated_nfw=True):
        """Build GLoW CombinedLens in xi0 = R_s coordinates."""
        lenses = [Psi_NFW(
            p_phys={'psi0': 4.*self.kappa_s, 'xs': 1.},
            p_prec={'eps_soft': 1e-15},
        )]

        if self.include_bcg:
            if self.bcg_model.lower() == 'sis':
                sigma_v  = self.bcg_sigma_v_kms * _sh.km / _sh.s
                psi0_sis = sigma_v**2 / (_sh.G * self.Sigma_cr * self.xi0)
                lenses.append(Psi_SIS(p_phys={'psi0': psi0_sis}))
            else:
                raise ValueError("Unsupported BCG model.")

        if subs is not None and len(subs['rs_sub']) > 0:
            rs_sub      = subs['rs_sub']
            rhos_sub    = subs['rhos_sub']
            rt_sub      = subs['rt_sub']
            x1_sub      = subs['x1_sub']
            x2_sub      = subs['x2_sub']
            kappa_s_sub = rhos_sub * rs_sub / self.Sigma_cr
            xs_sub      = rs_sub / self.xi0
            xt_sub      = rt_sub / self.xi0

            for i in range(len(rs_sub)):
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        'psi0': 4.*kappa_s_sub[i]*xs_sub[i]**2,
                        'xs':   float(xs_sub[i]),
                        'xc1':  float(x1_sub[i]),
                        'xc2':  float(x2_sub[i]),
                    },
                    p_prec={'eps_soft': 1e-15},
                ))
                if truncated_nfw:
                    alpha = _kappa_nfw(rt_sub[i]/rs_sub[i]) / _kappa_nfw(1.)
                    lenses.append(Psi_offcenterNFW(
                        p_phys={
                            'psi0': -4.*kappa_s_sub[i]*alpha*xt_sub[i]**2,
                            'xs':   float(xt_sub[i]),
                            'xc1':  float(x1_sub[i]),
                            'xc2':  float(x2_sub[i]),
                        },
                        p_prec={'eps_soft': 1e-15},
                    ))

        return _GlowCombined(CombinedLens(p_phys={'lenses': lenses}))


    def find_stationary_points(self, Psi, grid_size=15, xmax=3.0, n_rings=10, n_ang=48,
                               merge_tol=1.e-4, grad_tol=1.e-6, method="hybr"):
        y_vec = np.array([self.y_code, 0.0])

        def phi(x):
            x1, x2 = x[0], x[1]
            return 0.5*((x1-y_vec[0])**2+(x2-y_vec[1])**2) - Psi.psi(x1, x2)

        def g(x):
            x1, x2 = x[0], x[1]
            d1, d2 = Psi.dpsi_vec(x1, x2)
            return np.array([x1-y_vec[0]-d1, x2-y_vec[1]-d2])

        def J(x):
            x1, x2 = x[0], x[1]
            d11, d12, d22 = Psi.ddpsi_vec(x1, x2)
            return np.array([[1.-d11, -d12], [-d12, 1.-d22]])

        seeds = []
        axis  = np.linspace(-xmax, xmax, grid_size)
        for a in axis:
            for b in axis:
                seeds.append((a, b))
        for r in np.linspace(0.05, xmax, n_rings):
            for th in np.linspace(0., 2.*np.pi, n_ang, endpoint=False):
                seeds.append((r*np.cos(th), r*np.sin(th)))
        seeds.append((0.0, 0.0))
        seeds.append((float(y_vec[0]), float(y_vec[1])))
        seeds = list(dict.fromkeys(seeds))

        xs_raw = []
        for x0 in seeds:
            sol = optimize.root(g, x0=list(x0), jac=J, method=method)
            if not sol.success:
                continue
            if not np.all(np.isfinite(sol.x)):
                continue
            if np.linalg.norm(g(sol.x)) > grad_tol:
                continue
            xs_raw.append(sol.x.copy())

        merged = []
        for x in xs_raw:
            if not any(np.linalg.norm(x - m) < merge_tol for m in merged):
                merged.append(x)

        stationary_points = []
        for x in merged:
            A = J(x)
            if not np.all(np.isfinite(A)):
                continue
            detA = float(np.linalg.det(A))
            ferm = float(phi(x))
            stationary_points.append({
                'x1_code':  float(x[0]),
                'x2_code':  float(x[1]),
                'detA':     detA,
                'fermat':   ferm,
                'grad':     float(np.linalg.norm(g(x))),
                'jacobian': A.tolist(),
            })
        stationary_points.sort(key=lambda d: d['fermat'])
        return stationary_points


# ═════════════════════════════════════════════════════════════════════════════
# MicroLens
# ═════════════════════════════════════════════════════════════════════════════

class MicroLens:

    def __init__(self, macro: MacroLens, image_index=0, light_sub_mass_frac=1.e-10,
                 epsilon_mu=1.e-2, NF=5.0, NE=5.0, g_norm="fro"):
        self.macro = macro
        self.rng   = macro.rng
        self.subs  = self.draw_light_subhalos_near_image(
            image_index=image_index, light_sub_mass_frac=light_sub_mass_frac,
            epsilon_mu=epsilon_mu, NF=NF, NE=NE, g_norm=g_norm,
        )

    def draw_light_subhalos_near_image(self, image_index=0, light_sub_mass_frac=1.e-10,
                                       epsilon_mu=1.e-2, NF=5.0, NE=5.0, g_norm="fro"):
        m0     = self.macro.sh_obs.m0
        rs0    = self.macro.sh_obs.rs0
        rhos0  = self.macro.sh_obs.rhos0
        rt0    = self.macro.sh_obs.ct0 * rs0
        weight = self.macro.sh_obs.weight

        M_host = self.macro.M200
        m_hi   = self.macro.heavy_sub_mass_frac * M_host
        m_lo   = light_sub_mass_frac * M_host

        flt     = (m0 >= m_lo) & (m0 < m_hi)
        flt_idx = np.where(flt)[0]          # original positions, for z_a / ma200 lookup
        m0     = m0[flt];    rs0   = rs0[flt]
        rhos0  = rhos0[flt]; rt0   = rt0[flt]; weight = weight[flt]

        R_F = np.sqrt(_sh.c * self.macro.d_eff / (2.*np.pi*self.macro.f_min))

        A0     = np.array(self.macro.images[image_index]['jacobian'])
        A0_inv = np.linalg.inv(A0)
        if g_norm == 'fro':
            g_img = np.linalg.norm(A0_inv, ord='fro')
        elif g_norm == 'trace':
            g_img = abs(np.trace(A0_inv))
        else:
            raise ValueError("g_norm must be 'fro' or 'trace'")

        R_PM       = np.sqrt(g_img * m0 / (np.pi * epsilon_mu * self.macro.Sigma_cr))
        R_core_eff = np.minimum(NE*rs0, rt0)
        R_near     = np.maximum.reduce([NF*R_F*np.ones_like(m0), R_PM, R_core_eff])

        x_img_code = np.array([self.macro.images[image_index]['x1_code'],
                                self.macro.images[image_index]['x2_code']])
        x_img_phys = x_img_code * self.macro.xi0
        R_img      = np.linalg.norm(x_img_phys)

        Rvir = self.macro.Rvir
        R_s  = self.macro.R_s
        zmax = np.sqrt(max(Rvir**2 - R_img**2, 0.0))
        if zmax == 0.0:
            zmax = 1.e-3 * Rvir
        a2       = R_img**2 + R_s**2
        I_z      = 2.*zmax / (a2 * np.sqrt(zmax**2 + a2))
        num_cyl  = np.pi * R_near**2 * I_z
        norm_vol = 4.*np.pi*(np.log((Rvir+np.sqrt(Rvir**2+R_s**2))/R_s)
                             - Rvir/np.sqrt(Rvir**2+R_s**2))
        weight   = weight * num_cyl / norm_vol

        mu_tot = np.sum(weight)
        N      = self.rng.poisson(mu_tot)
        probs  = weight / np.sum(weight)
        idx    = self.rng.choice(len(m0), size=N, p=probs)
        order  = np.argsort(m0[idx])[::-1]
        idx    = idx[order]

        self.m_sub      = m0[idx]
        self.rs_sub     = rs0[idx]
        self.rhos_sub   = rhos0[idx]
        self.rt_sub     = rt0[idx]
        orig            = flt_idx[idx]                   # map back to full catalog indices
        self.z_acc_sub  = self.macro.sh_obs.z_a[orig]
        self.ma200_sub  = self.macro.sh_obs.ma200[orig]  # infall mass (pre-stripping)

        u         = self.rng.random(N)
        r_floor   = 1.e-6 * self.rs_sub
        r_offset  = np.maximum(np.sqrt(u) * R_near[idx], r_floor)
        phi       = 2.*np.pi * self.rng.random(N)

        self.x1_offset_sub = r_offset * np.cos(phi) / self.macro.xi0
        self.x2_offset_sub = r_offset * np.sin(phi) / self.macro.xi0
        self.x1_sub        = x_img_code[0] + self.x1_offset_sub
        self.x2_sub        = x_img_code[1] + self.x2_offset_sub

        self.w_sub     = 2.*np.pi*self.macro.f_min*self.rs_sub**2/(_sh.c*self.macro.d_eff)
        self.is_GO_sub = (self.w_sub >= self.macro.w_th_GO)
        self.is_WO_sub = ~self.is_GO_sub

        return {
            'm_sub':         self.m_sub,
            'rs_sub':        self.rs_sub,
            'rhos_sub':      self.rhos_sub,
            'rt_sub':        self.rt_sub,
            'x1_sub':        self.x1_sub,
            'x2_sub':        self.x2_sub,
            'x1_offset_sub': self.x1_offset_sub,
            'x2_offset_sub': self.x2_offset_sub,
            'is_GO_sub':     self.is_GO_sub,
            'is_WO_sub':     self.is_WO_sub,
        }


# ═════════════════════════════════════════════════════════════════════════════
# WaveOpticsMicroLens
# ═════════════════════════════════════════════════════════════════════════════

class WaveOpticsMicroLens:

    def __init__(self, macro: MacroLens, micro: MicroLens, image_index=0, f0_Hz=1.0):
        self.macro = macro
        self.micro = micro

        keys     = micro.subs.keys() & macro.subs.keys()
        subs_all = {k: np.concatenate([macro.subs[k], micro.subs[k]]) for k in keys}
        mask_GO  = subs_all['is_GO_sub']
        mask_WO  = subs_all['is_WO_sub']

        if not macro.is_GO_host:
            raise ValueError("Host lens not in GO regime.")

        self.subs_GO = {k: subs_all[k][mask_GO] for k in keys}
        self.subs_WO = {k: subs_all[k][mask_WO] for k in keys}

        Psi_GO      = macro.build_lens(subs=self.subs_GO)
        self.images = macro.find_stationary_points(Psi=Psi_GO)

        if len(self.images) != len(macro.images):
            raise ValueError("Image count changed after adding GO subs.")

        self.f0     = f0_Hz * _sh.Hz
        t0          = 1.0 / (2.*np.pi*self.f0)
        M_Lz        = t0 * _sh.c**3 / (4.*_sh.G)
        self.xi0_WO = np.sqrt(4.*_sh.G*M_Lz*macro.d_eff / _sh.c**2)

        self.img = self.images[image_index]

        # GLoW CombinedLens for the GO macro field — used for analytical Hessian at image
        self._psi_GO_glow = self._build_glow_combined(self.subs_GO)


    def _build_glow_combined(self, subs_GO, truncated_nfw=True):
        """GLoW CombinedLens (not wrapped) for host NFW + SIS + GO subs, in xi0 coords."""
        macro  = self.macro
        lenses = [Psi_NFW(
            p_phys={'psi0': 4.*macro.kappa_s, 'xs': 1.},
            p_prec={'eps_soft': 1e-15},
        )]

        if macro.include_bcg and macro.bcg_model.lower() == 'sis':
            sigma_v  = macro.bcg_sigma_v_kms * _sh.km / _sh.s
            psi0_sis = sigma_v**2 / (_sh.G * macro.Sigma_cr * macro.xi0)
            lenses.append(Psi_SIS(p_phys={'psi0': psi0_sis}))

        if len(subs_GO['rs_sub']) > 0:
            rs_sub      = subs_GO['rs_sub']
            rhos_sub    = subs_GO['rhos_sub']
            rt_sub      = subs_GO['rt_sub']
            x1_sub      = subs_GO['x1_sub']
            x2_sub      = subs_GO['x2_sub']
            kappa_s_sub = rhos_sub * rs_sub / macro.Sigma_cr
            xs_sub      = rs_sub / macro.xi0
            xt_sub      = rt_sub / macro.xi0

            for i in range(len(rs_sub)):
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        'psi0': 4.*kappa_s_sub[i]*xs_sub[i]**2,
                        'xs':   float(xs_sub[i]),
                        'xc1':  float(x1_sub[i]),
                        'xc2':  float(x2_sub[i]),
                    },
                    p_prec={'eps_soft': 1e-15},
                ))
                if truncated_nfw:
                    alpha = _kappa_nfw(rt_sub[i]/rs_sub[i]) / _kappa_nfw(1.)
                    lenses.append(Psi_offcenterNFW(
                        p_phys={
                            'psi0': -4.*kappa_s_sub[i]*alpha*xt_sub[i]**2,
                            'xs':   float(xt_sub[i]),
                            'xc1':  float(x1_sub[i]),
                            'xc2':  float(x2_sub[i]),
                        },
                        p_prec={'eps_soft': 1e-15},
                    ))

        return CombinedLens(p_phys={'lenses': lenses})


    def build_lens_glow(self, subs, img, xi0, ext=True, truncated_nfw=True,
                        m_sub_min=None, m_sub_max=None):
        """GLoW CombinedLens in xi0_WO coordinates for the F(f) integration."""
        lenses = []

        if ext:
            x1_img = img['x1_code']
            x2_img = img['x2_code']
            d = self._psi_GO_glow.ddpsi_vec(x1_img, x2_img)
            d11, d12, d22 = float(d[0]), float(d[1]), float(d[2])
            kappa_ext  = (d11 + d22) / 2.
            gamma1_ext = (d11 - d22) / 2.
            gamma2_ext = d12
            if not (np.isfinite(kappa_ext) and np.isfinite(gamma1_ext)
                    and np.isfinite(gamma2_ext)):
                raise ValueError(
                    f"Non-finite Hessian: kappa={kappa_ext}, "
                    f"gamma1={gamma1_ext}, gamma2={gamma2_ext}"
                )
            lenses.append(Psi_Ext(p_phys={
                'kappa':  kappa_ext,
                'gamma1': gamma1_ext,
                'gamma2': gamma2_ext,
            }))

        if m_sub_min is not None or m_sub_max is not None:
            m    = subs['m_sub']
            keep = np.ones(len(m), dtype=bool)
            if m_sub_min is not None:
                keep &= (m >= m_sub_min)
            if m_sub_max is not None:
                keep &= (m <= m_sub_max)
            subs = {k: subs[k][keep] for k in subs}

        rs_sub      = subs['rs_sub']
        rhos_sub    = subs['rhos_sub']
        rt_sub      = subs['rt_sub']
        x1_sub      = subs['x1_offset_sub'] * self.macro.xi0 / xi0
        x2_sub      = subs['x2_offset_sub'] * self.macro.xi0 / xi0
        kappa_s_sub = rhos_sub * rs_sub / self.macro.Sigma_cr
        xs_sub      = rs_sub / xi0
        xt_sub      = rt_sub / xi0

        for i in range(len(rs_sub)):
            lenses.append(Psi_offcenterNFW(
                p_phys={
                    'psi0': 4.*kappa_s_sub[i]*xs_sub[i]**2,
                    'xs':   float(xs_sub[i]),
                    'xc1':  float(x1_sub[i]),
                    'xc2':  float(x2_sub[i]),
                },
                p_prec={'eps_soft': 1e-15},
            ))
            if truncated_nfw:
                alpha = _kappa_nfw(rt_sub[i]/rs_sub[i]) / _kappa_nfw(1.)
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        'psi0': -4.*kappa_s_sub[i]*alpha*xt_sub[i]**2,
                        'xs':   float(xt_sub[i]),
                        'xc1':  float(x1_sub[i]),
                        'xc2':  float(x2_sub[i]),
                    },
                    p_prec={'eps_soft': 1e-15},
                ))

        return CombinedLens(p_phys={'lenses': lenses})


    def compute_Fw(self, f_arr, f0_Hz=1.0, m_sub_min=None, m_sub_max=None,
                   truncated_nfw=True):
        Psi   = self.build_lens_glow(
            subs=self.subs_WO, img=self.img, xi0=self.xi0_WO,
            truncated_nfw=truncated_nfw,
            m_sub_min=m_sub_min, m_sub_max=m_sub_max,
        )
        w_arr = np.asarray(f_arr, dtype=float) / f0_Hz
        n_lens = len(Psi.p_phys['lenses'])

        print(f"    [Fw] It_M (nlens={n_lens})...", flush=True)
        It_M = It_SingleContour_C(Psi, y=0., p_prec={
            'tmin': 1e-4, 'tmax': 1e4, 'Nt': 20000, 'sampling': 'log', 'parallel': False})
        print("    [Fw] It_L...", flush=True)
        It_L = It_SingleContour_C(Psi, y=0., p_prec={
            'tmin': 1e-4, 'tmax': 1e6, 'Nt': 20000, 'sampling': 'log', 'parallel': False})
        print("    [Fw] Fw_M/L...", flush=True)

        Fw_M = Fw_FFT_C(It_M, {'wmin': 1e-2,   'wmax': 0.3,    'FFT method': 'multigrid',
                                'reg_stage': 2, 'window_transition': 1.5, 'parallel': False})
        Fw_L = Fw_FFT_C(It_L, {'wmin': 1e-5,   'wmax': 1.5e-2, 'FFT method': 'multigrid',
                                'reg_stage': 2, 'window_transition': 2,   'parallel': False})

        w_M, F_M, _ = Fw_M.compute()
        w_L, F_L, _ = Fw_L.compute()
        w_M = w_M[1:-1]; F_M = F_M[1:-1]

        mask_L = (w_L >= 1e-4) & (w_L <  1e-2)
        mask_M = (w_M >= 1e-2) & (w_M <= 2e-1)
        w_cat  = np.concatenate([w_L[mask_L], w_M[mask_M]])
        F_cat  = np.concatenate([F_L[mask_L],  F_M[mask_M]])
        order  = np.argsort(w_cat)
        w_cat, F_cat = w_cat[order], F_cat[order]

        Fw_re = np.interp(w_arr, w_cat, F_cat.real)
        Fw_im = np.interp(w_arr, w_cat, F_cat.imag)
        return w_arr, Fw_re + 1j*Fw_im


# ═════════════════════════════════════════════════════════════════════════════
# WDM extensions
# ═════════════════════════════════════════════════════════════════════════════

_sashimi_w_obs_cache = {}   # {(m_chi_keV, M0_Msun, z_L): SashimiWObs}


class SashimiWObs:
    """Adapter: wraps sashimi_w_planck.subhalos.rs_rhos_calc() output to the
    sashimi_c.subhalo_observables attribute API used by MicroLens.

    Stores arrays in sashimi_c internal units (Msun=1, Mpc=1) so that
    draw_light_subhalos_near_image() reads them without any conversion.

    Unit conversions from sashimi_w_planck output:
        rs   [kpc]        → Mpc=1  : divide by 1 000
        rhos [Msun/pc³]   → Msun/Mpc³ : multiply by 1e18 (1 Mpc = 1e6 pc)
        m0, ma200 [Msun]  → unchanged (Msun=1 in sashimi_c)
    """

    def __init__(self, results):
        """
        Parameters
        ----------
        results : 10-tuple from sashimi_w_planck.subhalos.rs_rhos_calc():
            (ma200 [Msun], z_acc, rs_acc [kpc], rhos_acc [Msun/pc³],
             m0 [Msun], rs_z0 [kpc], rhos_z0 [Msun/pc³],
             ct_z0, weight, survive)
        """
        (ma200, z_acc, _rs_acc_kpc, _rhos_acc_pc3,
         m0, rs_z0_kpc, rhos_z0_pc3,
         ct_z0, weight, survive) = results

        sv = np.asarray(survive, dtype=bool)

        rs_   = rs_z0_kpc[sv]   / 1e3    # kpc → Mpc=1
        rhos_ = rhos_z0_pc3[sv] * 1e18   # Msun/pc³ → Msun/Mpc³
        wt_   = weight[sv]

        # Negative weights arise when σ(M) is non-monotonic below the WDM
        # free-streaming scale (EPS formula breaks there); clip to zero.
        # Also drop entries with non-positive profile parameters.
        valid = (wt_ >= 0.0) & (rs_ > 0.0) & (rhos_ > 0.0) & np.isfinite(wt_)

        self.ma200  = ma200[sv][valid]
        self.z_a    = z_acc[sv][valid]
        self.m0     = m0[sv][valid]
        self.rs0    = rs_[valid]
        self.rhos0  = rhos_[valid]
        self.ct0    = ct_z0[sv][valid]
        self.weight = wt_[valid]

    def subhalo_catalog_MC(self, mth, rng=None):
        """MC catalog draw — matches sashimi_c.subhalo_observables.subhalo_catalog_MC return format.

        Returns (ma200, z_a, rs_a_kpc, rhos_a_pc3, m0, rs0_kpc, rhos0_pc3, ct0)
        where rs values are in kpc and rhos values in Msun/pc³ (same as sashimi_c).
        """
        ok = self.m0 > mth
        m0    = self.m0[ok];    rs0   = self.rs0[ok]
        rhos0 = self.rhos0[ok]; ct0   = self.ct0[ok]
        wt    = self.weight[ok]; ma200 = self.ma200[ok]
        z_a   = self.z_a[ok]

        mu = np.sum(wt)
        if mu == 0:
            empty = np.array([])
            return empty, empty, empty, empty, empty, empty, empty, empty
        prob = wt / mu
        if rng is None:
            rng = np.random.default_rng()
        ids = rng.choice(len(prob), size=rng.poisson(mu), p=prob)

        # Convert back to physical units matching sashimi_c return convention
        # rs: Mpc=1 → kpc (×1000);  rhos: Msun/Mpc³ → Msun/pc³ (÷1e18)
        rs_kpc   = rs0[ids]   * 1e3
        rhos_pc3 = rhos0[ids] / 1e18
        return (ma200[ids], z_a[ids],
                rs_kpc, rhos_pc3,     # accretion values (use z0 proxy)
                m0[ids],
                rs_kpc, rhos_pc3,     # z0 values
                ct0[ids])


class WDMMicroLens(MicroLens):
    """MicroLens with WDM subhalo population from SASHIMI-W (Planck 2018) + prompt cusps.

    When use_sashimi_w=True (default), the light subhalo catalog is drawn from
    sashimi_w_planck.subhalos which self-consistently applies WDM suppression to
    the merger history, concentrations (Ludlow+2016 with WDM sigma), and Jeans mass
    (Benson+2012 critical overdensity).  No CDM catalog + post-hoc Bernoulli
    suppression is used.

    When use_sashimi_w=False, falls back to the legacy CDM+Bernoulli+Bose2016 path.

    Parameters
    ----------
    m_chi_keV : float or None
        WDM particle mass in keV. None → CDM (no suppression, no cusp).
    use_sashimi_w : bool
        Use SASHIMI-W WDM catalog (default True). Ignored when m_chi_keV is None.
    """

    def __init__(self, macro: MacroLens, image_index=0, m_chi_keV=None,
                 use_sashimi_w=True,
                 light_sub_mass_frac=1.e-10, epsilon_mu=1.e-2,
                 NF=5.0, NE=5.0, g_norm="fro"):
        self.m_chi_keV     = m_chi_keV
        self._use_sashimi_w = use_sashimi_w and (m_chi_keV is not None)

        if self._use_sashimi_w:
            from .catalogs import subhalos as _SashimiWSubs
            M0_Msun = float(macro.M200)
            z_L     = float(macro.z_L)
            _cache_key = (m_chi_keV, M0_Msun, z_L)
            if _cache_key not in _sashimi_w_obs_cache:
                print(f"  [WDMMicroLens] Building SASHIMI-W catalog "
                      f"m_chi={m_chi_keV} keV, M0={M0_Msun:.2e} Msun, z_L={z_L}", flush=True)
                swp     = _SashimiWSubs(mass_wdm=m_chi_keV)
                results = swp.rs_rhos_calc(M0_Msun, redshift=z_L)
                _sashimi_w_obs_cache[_cache_key] = SashimiWObs(results)
                obs = _sashimi_w_obs_cache[_cache_key]
                print(f"  [WDMMicroLens] SASHIMI-W: {obs.m0.size} surviving subhalos "
                      f"(weighted N ≈ {obs.weight.sum():.1f})", flush=True)
            else:
                print(f"  [WDMMicroLens] SASHIMI-W cache hit "
                      f"m_chi={m_chi_keV} keV", flush=True)
            self._sashimi_w_obs = _sashimi_w_obs_cache[_cache_key]
            _orig = macro.sh_obs
            macro.sh_obs = self._sashimi_w_obs
            try:
                super().__init__(
                    macro, image_index=image_index,
                    light_sub_mass_frac=light_sub_mass_frac,
                    epsilon_mu=epsilon_mu, NF=NF, NE=NE, g_norm=g_norm,
                )
            finally:
                macro.sh_obs = _orig
        else:
            super().__init__(
                macro, image_index=image_index,
                light_sub_mass_frac=light_sub_mass_frac,
                epsilon_mu=epsilon_mu, NF=NF, NE=NE, g_norm=g_norm,
            )

    def draw_light_subhalos_near_image(self, image_index=0, light_sub_mass_frac=1.e-10,
                                       epsilon_mu=1.e-2, NF=5.0, NE=5.0, g_norm="fro"):
        subs = super().draw_light_subhalos_near_image(
            image_index=image_index,
            light_sub_mass_frac=light_sub_mass_frac,
            epsilon_mu=epsilon_mu, NF=NF, NE=NE, g_norm=g_norm,
        )
        m_chi_keV = self.m_chi_keV
        if m_chi_keV is not None and not getattr(self, '_use_sashimi_w', False):
            # Legacy path: CDM catalog + Bernoulli suppression + Bose+2016 concentration
            self._apply_wdm_suppression(m_chi_keV)
            subs = self._rebuild_subs_dict()

        N = len(self.m_sub)
        if m_chi_keV is not None:
            m_infall_Msun = self.ma200_sub / float(_sh.Msun)
            self.cusp_A   = cusp_A_array(m_infall_Msun, m_chi_keV, self.z_acc_sub)
        else:
            self.cusp_A = np.zeros(N)

        subs['cusp_A'] = self.cusp_A
        return subs

    def _apply_wdm_suppression(self, m_chi_keV):
        m_Msun = self.m_sub / float(_sh.Msun)
        p_keep = f_WDM(m_Msun, m_chi_keV)
        keep   = self.rng.random(len(self.m_sub)) < p_keep
        self.m_sub            = self.m_sub[keep]
        self.rs_sub           = self.rs_sub[keep]
        self.rhos_sub         = self.rhos_sub[keep]
        self.rt_sub           = self.rt_sub[keep]
        self.x1_sub           = self.x1_sub[keep]
        self.x2_sub           = self.x2_sub[keep]
        self.x1_offset_sub    = self.x1_offset_sub[keep]
        self.x2_offset_sub    = self.x2_offset_sub[keep]
        self.w_sub            = self.w_sub[keep]
        self.is_GO_sub        = self.is_GO_sub[keep]
        self.is_WO_sub        = self.is_WO_sub[keep]
        self.z_acc_sub        = self.z_acc_sub[keep]
        self.ma200_sub        = self.ma200_sub[keep]

        # Bose+2016 concentration correction: c_WDM < c_CDM near M_hm.
        # rs ∝ 1/c, rhos ∝ c³ (at fixed M200), so rs → rs/η, rhos → rhos×η³.
        # Tidal radius rt = ct×rs scales with rs; w_sub ∝ rs² needs recomputing.
        m_infall = self.ma200_sub / float(_sh.Msun)
        eta = c_WDM_ratio(m_infall, m_chi_keV)   # c_WDM/c_CDM ∈ (0,1]
        self.rs_sub   = self.rs_sub   / eta
        self.rhos_sub = self.rhos_sub * eta**3
        self.rt_sub   = self.rt_sub   / eta
        self.w_sub    = (2.*np.pi * self.macro.f_min * self.rs_sub**2
                         / (_sh.c * self.macro.d_eff))
        self.is_GO_sub = (self.w_sub >= self.macro.w_th_GO)
        self.is_WO_sub = ~self.is_GO_sub

    def _rebuild_subs_dict(self):
        return {
            'm_sub':         self.m_sub,
            'rs_sub':        self.rs_sub,
            'rhos_sub':      self.rhos_sub,
            'rt_sub':        self.rt_sub,
            'x1_sub':        self.x1_sub,
            'x2_sub':        self.x2_sub,
            'x1_offset_sub': self.x1_offset_sub,
            'x2_offset_sub': self.x2_offset_sub,
            'is_GO_sub':     self.is_GO_sub,
            'is_WO_sub':     self.is_WO_sub,
            'z_acc_sub':     self.z_acc_sub,
            'ma200_sub':     self.ma200_sub,
        }


class WDMWaveOpticsMicroLens(WaveOpticsMicroLens):
    """WaveOpticsMicroLens with proper prompt-cusp NFW lensing for WDM subhalos.

    Subhalos with cusp_A > 0 are lensed using Psi_offcenterCuspNFW, which
    numerically integrates the Delos (2025) cusp-NFW density profile.  CDM
    subhalos (cusp_A = 0) fall back to the standard Psi_offcenterNFW.
    """

    def __init__(self, macro: MacroLens, micro: WDMMicroLens,
                 image_index=0, f0_Hz=1.0):
        super().__init__(macro, micro, image_index=image_index, f0_Hz=f0_Hz)

        n_WO_macro = int(macro.subs['is_WO_sub'].sum())
        if 'cusp_A' in micro.subs:
            cusp_A_micro_WO = micro.subs['cusp_A'][micro.subs['is_WO_sub']]
        else:
            cusp_A_micro_WO = np.zeros(int(micro.subs['is_WO_sub'].sum()))
        self.subs_WO['cusp_A'] = np.concatenate([np.zeros(n_WO_macro),
                                                  cusp_A_micro_WO])

    def build_lens_glow(self, subs, img, xi0, ext=True, truncated_nfw=True,
                        m_sub_min=None, m_sub_max=None):
        """Like parent, but uses Psi_offcenterCuspNFW for subs with cusp_A > 0."""
        lenses = []

        if ext:
            x1_img = img['x1_code']
            x2_img = img['x2_code']
            d = self._psi_GO_glow.ddpsi_vec(x1_img, x2_img)
            d11, d12, d22 = float(d[0]), float(d[1]), float(d[2])
            kappa_ext  = (d11 + d22) / 2.
            gamma1_ext = (d11 - d22) / 2.
            gamma2_ext = d12
            if not (np.isfinite(kappa_ext) and np.isfinite(gamma1_ext)
                    and np.isfinite(gamma2_ext)):
                raise ValueError(
                    f"Non-finite Hessian: kappa={kappa_ext}, "
                    f"gamma1={gamma1_ext}, gamma2={gamma2_ext}"
                )
            lenses.append(Psi_Ext(p_phys={
                'kappa':  kappa_ext,
                'gamma1': gamma1_ext,
                'gamma2': gamma2_ext,
            }))

        if m_sub_min is not None or m_sub_max is not None:
            m    = subs['m_sub']
            keep = np.ones(len(m), dtype=bool)
            if m_sub_min is not None:
                keep &= (m >= m_sub_min)
            if m_sub_max is not None:
                keep &= (m <= m_sub_max)
            subs = {k: subs[k][keep] for k in subs}

        rs_sub      = subs['rs_sub']
        rhos_sub    = subs['rhos_sub']
        rt_sub      = subs['rt_sub']
        x1_sub      = subs['x1_offset_sub'] * self.macro.xi0 / xi0
        x2_sub      = subs['x2_offset_sub'] * self.macro.xi0 / xi0
        kappa_s_sub = rhos_sub * rs_sub / self.macro.Sigma_cr
        xs_sub      = rs_sub / xi0
        xt_sub      = rt_sub / xi0
        cusp_A_sub  = subs.get('cusp_A', np.zeros(len(rs_sub)))

        for i in range(len(rs_sub)):
            cusp_A = float(cusp_A_sub[i])
            use_cusp = False
            if cusp_A > 0.0:
                try:
                    cusp_A_SI = cusp_A * _sh.Msun / _sh.kpc**1.5
                    u_arr, psi_arr, alpha_arr, dalpha_arr = _compute_cuspnfw_tables(
                        float(rhos_sub[i]), float(rs_sub[i]), cusp_A_SI,
                        self.macro.Sigma_cr, xi0,
                    )
                    lenses.append(Psi_offcenterCuspNFW(p_phys={
                        'u_arr':     u_arr,
                        'psi_arr':   psi_arr,
                        'alpha_arr': alpha_arr,
                        'dalpha_arr': dalpha_arr,
                        'xc1': float(x1_sub[i]),
                        'xc2': float(x2_sub[i]),
                    }))
                    use_cusp = True
                except ValueError as _e:
                    xs_i = float(rs_sub[i]) / xi0
                    print(f"  sub {i}: cusp fallback (xs={xs_i:.1f}): {_e}", flush=True)
            if not use_cusp and float(xs_sub[i]) > 0.0:
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        'psi0': 4.*kappa_s_sub[i]*xs_sub[i]**2,
                        'xs':   float(xs_sub[i]),
                        'xc1':  float(x1_sub[i]),
                        'xc2':  float(x2_sub[i]),
                    },
                    p_prec={'eps_soft': 1e-15},
                ))
            # rt_sub = 0 for fully-stripped halos → xt = 0 → K_ν(0) GSL domain error.
            if truncated_nfw and float(xt_sub[i]) > 0.0:
                alpha_t = _kappa_nfw(rt_sub[i]/rs_sub[i]) / _kappa_nfw(1.)
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        'psi0': -4.*kappa_s_sub[i]*alpha_t*xt_sub[i]**2,
                        'xs':   float(xt_sub[i]),
                        'xc1':  float(x1_sub[i]),
                        'xc2':  float(x2_sub[i]),
                    },
                    p_prec={'eps_soft': 1e-15},
                ))

        return CombinedLens(p_phys={'lenses': lenses})


# ── V2: It_MultiContour_C fallback ────────────────────────────────────────────

class BruteForce2DWaveOpticsMicroLens(WDMWaveOpticsMicroLens):
    """Direct 2D Fresnel-grid F(f) — no GLoW contour integrators.

    F(w) = (w/2πi) ∫∫ W(x) exp(iw τ(x)) d²x
    τ(x) = ½|x|² − ψ_ext(x) − Σᵢ ψ_sub_i(|x − xc_i|)

    Evaluated on an n_grid × n_grid cell-centred grid spanning ±hw_fresnel
    in xi0_WO units.  Gaussian window W = exp(−|x|²/(2σ²)), σ = sqrt(α/w),
    suppresses aliased outer cells at high f.  ψ_ext is the quadratic macro
    approximation.  Each WO subhalo contributes via a 1-D ψ(u) table.
    Cusp-NFW subs use _compute_cuspnfw_tables; plain-NFW uses
    _compute_nfw_psi_table.
    """

    def __init__(self, macro: MacroLens, micro: WDMMicroLens,
                 image_index=0, f0_Hz=1.0,
                 n_grid=2048, hw_fresnel=600.0,
                 alpha_window=25.0, sigma_max_frac_hw=0.45,
                 analytic_baseline=True, normalization=None,
                 r_max_WO=None):
        super().__init__(macro, micro, image_index=image_index, f0_Hz=f0_Hz)
        self.n_grid     = n_grid
        self.hw_fresnel = hw_fresnel
        self.alpha_window = alpha_window
        self.sigma_max_frac_hw = sigma_max_frac_hw
        self.analytic_baseline = analytic_baseline
        self.r_max_WO   = r_max_WO
        if normalization is None:
            normalization = 'ratio' if analytic_baseline else 'raw'
        self.normalization = str(normalization).lower()
        if self.normalization not in ('ratio', 'differential', 'raw'):
            raise ValueError(
                f"Unknown 2D normalization mode: {self.normalization}"
            )

    # ── ψ table builder ──────────────────────────────────────────────────────

    def _build_sub_psi_tables(self, subs, xi0,
                               m_sub_min=None, m_sub_max=None,
                               truncated_nfw=True):
        """Return list of dicts {u_arr, psi_arr, xc1, xc2, sign} for 2D interp."""
        if m_sub_min is not None or m_sub_max is not None:
            m    = subs['m_sub']
            keep = np.ones(len(m), dtype=bool)
            if m_sub_min is not None:
                keep &= (m >= m_sub_min)
            if m_sub_max is not None:
                keep &= (m <= m_sub_max)
            subs = {k: subs[k][keep] for k in subs}

        rs_sub      = subs['rs_sub']
        rhos_sub    = subs['rhos_sub']
        rt_sub      = subs['rt_sub']
        x1_sub      = subs['x1_offset_sub'] * self.macro.xi0 / xi0
        x2_sub      = subs['x2_offset_sub'] * self.macro.xi0 / xi0
        kappa_s_sub = rhos_sub * rs_sub / self.macro.Sigma_cr
        xs_sub      = rs_sub / xi0
        xt_sub      = rt_sub / xi0
        cusp_A_sub  = subs.get('cusp_A', np.zeros(len(rs_sub)))

        u_base = np.logspace(-6, np.log10(200.0), 250)
        tables = []

        for i in range(len(rs_sub)):
            cusp_A = float(cusp_A_sub[i])
            xc1    = float(x1_sub[i])
            xc2    = float(x2_sub[i])
            psi0_i = 4.0 * float(kappa_s_sub[i]) * float(xs_sub[i])**2
            xs_i   = float(xs_sub[i])

            # ── main subhalo ──────────────────────────────────────────────
            use_cusp = False
            if cusp_A > 0.0:
                try:
                    cusp_A_SI = cusp_A * _sh.Msun / _sh.kpc**1.5
                    u_c, psi_c, _, _ = _compute_cuspnfw_tables(
                        float(rhos_sub[i]), float(rs_sub[i]), cusp_A_SI,
                        self.macro.Sigma_cr, xi0,
                    )
                    tables.append({'u_arr': u_c, 'psi_arr': psi_c,
                                   'xc1': xc1, 'xc2': xc2, 'sign': +1.0})
                    use_cusp = True
                except ValueError:
                    pass

            if not use_cusp:
                psi_n = _compute_nfw_psi_table(psi0_i, xs_i, u_base)
                tables.append({'u_arr': u_base.copy(), 'psi_arr': psi_n,
                               'xc1': xc1, 'xc2': xc2, 'sign': +1.0})

            # ── truncation (negative NFW at tidal radius) ─────────────────
            # Match the GLoW-side guard: fully stripped halos have xt=0 and
            # should not add a truncation counter-term.
            if truncated_nfw and float(xt_sub[i]) > 0.0:
                alpha_t = _kappa_nfw(float(rt_sub[i]) / float(rs_sub[i])) / _kappa_nfw(1.)
                psi0_t  = 4.0 * float(kappa_s_sub[i]) * alpha_t * float(xt_sub[i])**2
                xt_i    = float(xt_sub[i])
                psi_t   = _compute_nfw_psi_table(psi0_t, xt_i, u_base)
                tables.append({'u_arr': u_base.copy(), 'psi_arr': psi_t,
                               'xc1': xc1, 'xc2': xc2, 'sign': -1.0})

        # Remove the constant large-radius phase of each component so the
        # residual subhalo phase vanishes at the box boundary.
        for tbl in tables:
            tbl['psi_arr'] = tbl['psi_arr'] - tbl['psi_arr'][-1]

        return tables

    # ── main compute ─────────────────────────────────────────────────────────

    def compute_Fw(self, f_arr, f0_Hz=1.0, m_sub_min=None, m_sub_max=None,
                   truncated_nfw=True):
        xi0  = self.xi0_WO
        img  = self.img
        subs = self.subs_WO

        # ── macro Psi_Ext: κ, γ from Hessian at image ──────────────────────
        x1_img = img['x1_code']
        x2_img = img['x2_code']
        d      = self._psi_GO_glow.ddpsi_vec(x1_img, x2_img)
        d11, d12, d22 = float(d[0]), float(d[1]), float(d[2])
        kappa  = (d11 + d22) / 2.0
        gamma1 = (d11 - d22) / 2.0
        gamma2 = d12

        # ── build ψ tables ─────────────────────────────────────────────────
        n_WO = int(len(subs['rs_sub']))
        print(f"    [Fw2D] building ψ tables ({n_WO} WO subs)...", flush=True)
        sub_tables = self._build_sub_psi_tables(
            subs, xi0,
            m_sub_min=m_sub_min, m_sub_max=m_sub_max,
            truncated_nfw=truncated_nfw,
        )

        # ── 2D grid (cell-centred, ±hw_fresnel in xi0_WO) ──────────────────
        hw  = self.hw_fresnel
        ng  = self.n_grid
        dx  = 2.0 * hw / ng
        cv  = np.linspace(-hw + dx / 2.0, hw - dx / 2.0, ng)
        x1g, x2g = np.meshgrid(cv, cv, indexing='ij')
        r2g = x1g**2 + x2g**2

        # ψ_ext: quadratic external field
        psi_ext_grid = (kappa  * (x1g**2 + x2g**2) / 2.0
                        + gamma1 * (x1g**2 - x2g**2) / 2.0
                        + gamma2 * x1g * x2g)
        psi_sub_grid = np.zeros_like(psi_ext_grid)

        # ψ_subs: radially-symmetric tables interpolated onto 2D grid
        _r_max = self.r_max_WO
        for tbl in sub_tables:
            if _r_max is not None and np.sqrt(tbl['xc1']**2 + tbl['xc2']**2) > _r_max:
                continue
            u_2d  = np.sqrt((x1g - tbl['xc1'])**2 + (x2g - tbl['xc2'])**2)
            psi_s = np.interp(u_2d.ravel(),
                              tbl['u_arr'], tbl['psi_arr'],
                              left=tbl['psi_arr'][0],
                              right=tbl['psi_arr'][-1])
            psi_sub_grid += tbl['sign'] * psi_s.reshape(ng, ng)

        # Zero ψ_sub at the image centre so the numerator phase-reference matches
        # the denominator (F0_num has τ₀(0)=0; without this, the ratio drifts by
        # exp(−iw·ψ_sub(0)) → systematic arg-F slope).  |F| is unaffected.
        _ic = ng // 2
        psi_sub_grid -= 0.25 * (psi_sub_grid[_ic-1, _ic-1] + psi_sub_grid[_ic-1, _ic]
                                 + psi_sub_grid[_ic, _ic-1] + psi_sub_grid[_ic, _ic])

        tau0 = 0.5 * r2g - psi_ext_grid
        tau = tau0 - psi_sub_grid
        if self.normalization == 'raw':
            tau -= tau.min()

        dA = dx * dx

        # ── F(w) loop ──────────────────────────────────────────────────────
        _ALPHA = float(self.alpha_window)
        _NORM  = np.sqrt(1.0 + _ALPHA**2) / _ALPHA
        _SIGMA_MAX = float(self.sigma_max_frac_hw) * hw

        w_arr = np.asarray(f_arr, dtype=float) / f0_Hz
        print(f"    [Fw2D] integrating {len(w_arr)} freqs "
              f"on {ng}×{ng} grid (hw={hw}, dx={dx:.3f}, α={_ALPHA})...", flush=True)

        a = 1.0 - kappa - gamma1
        b = gamma2
        c = 1.0 - kappa + gamma1
        det_A = a * c - b * b
        F0_GO = 1.0 / np.sqrt(abs(det_A))

        F_arr = np.empty(len(w_arr), dtype=complex)
        for k, w in enumerate(w_arr):
            sigma = np.sqrt(_ALPHA / w)
            if np.isfinite(_SIGMA_MAX) and _SIGMA_MAX > 0.0:
                sigma = min(sigma, _SIGMA_MAX)
            sigma2 = sigma * sigma
            W      = np.exp(-r2g / (2.0 * sigma2))
            phase0 = np.exp(1j * w * tau0)
            pref = (w / (2.0 * np.pi * 1j)) * dA * _NORM
            if self.normalization == 'ratio':
                # F = F0_GO * (F_full_num / F0_num)
                #
                # F0_GO = 1/sqrt(|det A|) = geometric-optics magnification of
                # the positive image.  The macro lens is always GO across the
                # LISA band, so this is the correct frequency-independent
                # baseline.  Using the windowed analytic formula instead biases
                # |F| at low f because the Gaussian window (σ = sqrt(α/w)) is
                # wide there and the window term 1/σ² competes with iw·a in
                # det_s, producing a spurious ~25% ramp across the band.
                #
                # F_full_num / F0_num isolates the sub WO correction: the
                # window and finite-box effects cancel in the ratio since subs
                # are always located well inside the window (|xc| << σ at all f).
                F0_num = pref * np.sum(W * phase0)
                F_full_num = pref * np.sum(W * phase0 * np.exp(-1j * w * psi_sub_grid))
                if np.isfinite(F0_num.real) and np.isfinite(F0_num.imag) and abs(F0_num) > 1e-30:
                    F_arr[k] = F0_GO * (F_full_num / F0_num)
                else:
                    F_arr[k] = F0_GO
            elif self.normalization == 'differential':
                dF_num = pref * np.sum(
                    W * phase0 * (np.exp(-1j * w * psi_sub_grid) - 1.0)
                )
                F_arr[k] = F0_GO + dF_num
            else:
                s = np.sum(W * np.exp(1j * w * tau))
                F_arr[k] = pref * s

        return w_arr, F_arr

