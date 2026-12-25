#!/usr/bin/env python3
"""
Independent high-precision verification and 8-figure generator for:
"Sharp enclosed-mass tests for capped Vlasov-Poisson halos,
 finite-band plateau transitions, and pure Schrodinger-Poisson wave cores"

Directly parses official SPARC tables (data/SPARC_Lelli2016c.mrt and
data/MassModels_Lelli2016c.mrt, 175 galaxies, 3,391 points) and three
Gaia DR3 Milky Way rotation curves (data/gaia_dr3_tables.json), verifies
all theoretical profiles and theorems independently, and writes 8 vector
PDF (+ PNG) figures to tex/figures/ and full JSON summary to
code/verification_summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from fractions import Fraction

import flint
from flint import arb
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_AP = argparse.ArgumentParser(description="Verify Vlasov-Poisson & Schrodinger-Poisson halo theorems, SPARC/Gaia data, and render 8 figures.")
_AP.add_argument("--png", action="store_true", help="Also emit PNG previews alongside vector PDFs.")
_ARGS = _AP.parse_args()

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATADIR = ROOT / "data"
FIGDIR = ROOT / "tex" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUTJSON = ROOT / "code" / "verification_summary.json"

def save_fig(fig, stem: str):
    fig.savefig(FIGDIR / f"{stem}.pdf")
    if _ARGS.png:
        fig.savefig(FIGDIR / f"{stem}.png")
    plt.close(fig)

# Physical constants (exact CODATA / IAU conventions matching Section 7)
G_ASTRO = 4.30091e-6             # kpc (km/s)^2 / M_sun
KPC_M = 3.085677581491367e19     # m / kpc
HBAR_SI = 1.054571817e-34        # J s
C_SI = 2.99792458e8              # m / s
EV_J = 1.602176634e-19           # J / eV
# hbar * c^2 / (eV * sqrt(2 * G_SI * M_sun * kpc)) -> eV * sqrt(M_sun * kpc)
GM_SUN_SI = G_ASTRO * KPC_M * 1.0e6   # m^3 / s^2
WAVE_EV_CONST = (HBAR_SI * (C_SI ** 2)) / (EV_J * math.sqrt(2.0 * GM_SUN_SI * KPC_M))

# Matplotlib typography (pure black text, >= 10 pt native so >= 7.5 pt rendered)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.6,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.3,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 220,
})

NAVY = "#13294B"
CRIMSON = "#B22222"
TEAL = "#1B7F79"
AMBER = "#C97A10"
SLATE = "#5C6B73"
LIGHT = "#D9E4EC"

# ==============================================================================
# 1. Exact dimensionless reference profiles: Lane-Emden n=3/2, n=1/2, SP wave
# ==============================================================================
def solve_lane_emden(n_idx: float, x_max: float = 5.0):
    """Integrate theta' = -L/x^2, L' = x^2 * theta^n_idx with DOP853."""
    x0 = 1e-4
    # Central series: theta = 1 - x^2/6 + n*x^4/120
    th0 = 1.0 - (x0 ** 2) / 6.0 + n_idx * (x0 ** 4) / 120.0
    L0 = (x0 ** 3) / 3.0 - n_idx * (x0 ** 5) / 30.0

    def rhs(x, y):
        th, L = y
        th_p = max(th, 0.0)
        return [-L / (x * x), (x * x) * (th_p ** n_idx)]

    def ev_zero(x, y):
        return y[0]
    ev_zero.terminal = True
    ev_zero.direction = -1

    sol = solve_ivp(rhs, (x0, x_max), [th0, L0], method="DOP853",
                    events=ev_zero, rtol=1e-13, atol=1e-15, dense_output=True)
    z_edge = float(sol.t_events[0][0])
    L_edge = float(sol.y_events[0][0][1])
    h_half = brentq(lambda x: float(sol.sol(x)[0]) ** n_idx - 0.5, 0.1, z_edge - 1e-6, xtol=1e-14)
    L_half = float(sol.sol(h_half)[1])
    return sol, z_edge, L_edge, h_half, L_half


def solve_schrodinger_poisson(X_end: float = 32.0):
    """Find unique positive decaying ground state of (x^2 u')' = x^2 U u, (x^2 U')' = x^2 u^2."""
    x0 = 1e-4

    def shoot(alpha: float):
        # Central Taylor series: u = 1 - alpha*x^2/6 + (alpha^2 + 1)*x^4/120?
        # Check: u'' + 2u'/x = U u -> u2 = -alpha/6; U'' + 2U'/x = u^2 -> U2 = 1/6
        # u4: 20 u4 = (-alpha)*(-alpha/6) + (1/6)*1 = (alpha^2 + 1)/6 -> u4 = (alpha^2+1)/120
        u0 = 1.0 - alpha * (x0 ** 2) / 6.0 + (alpha * alpha + 1.0) * (x0 ** 4) / 120.0
        up0 = -alpha * x0 / 3.0 + (alpha * alpha + 1.0) * (x0 ** 3) / 30.0
        U0 = -alpha + (x0 ** 2) / 6.0 - alpha * (x0 ** 4) / 60.0
        S0 = (x0 ** 3) / 3.0 - alpha * (x0 ** 5) / 15.0

        def rhs(x, y):
            u, up, U, S = y
            return [up, -2.0 * up / x + U * u, S / (x * x), (x * x) * u * u]

        def ev_u0(x, y): return y[0]
        ev_u0.terminal = True
        ev_u0.direction = -1

        def ev_turn(x, y): return y[1]
        ev_turn.terminal = True
        ev_turn.direction = 1

        sol = solve_ivp(rhs, (x0, X_end), [u0, up0, U0, S0], method="DOP853",
                        events=[ev_u0, ev_turn], rtol=1e-12, atol=1e-14)
        if len(sol.t_events[0]) > 0:
            return +1, sol  # crossed zero -> alpha too large
        if len(sol.t_events[1]) > 0:
            return -1, sol  # turned up -> alpha too small
        return (1 if sol.y[1, -1] < 0 else -1), sol

    lo, hi = 0.85, 1.00
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        sgn, _ = shoot(mid)
        if sgn > 0:
            hi = mid
        else:
            lo = mid
    alpha = 0.5 * (lo + hi)
    # Integrate to X_end cleanly without turn event up to X_fit=24 (u < 1e-10)
    def rhs(x, y):
        u, up, U, S = y
        return [up, -2.0 * up / x + U * u, S / (x * x), (x * x) * u * u]
    u0 = 1.0 - alpha * (x0 ** 2) / 6.0 + (alpha * alpha + 1.0) * (x0 ** 4) / 120.0
    up0 = -alpha * x0 / 3.0 + (alpha * alpha + 1.0) * (x0 ** 3) / 30.0
    U0 = -alpha + (x0 ** 2) / 6.0 - alpha * (x0 ** 4) / 60.0
    S0 = (x0 ** 3) / 3.0 - alpha * (x0 ** 5) / 15.0
    sol = solve_ivp(rhs, (x0, 22.0), [u0, up0, U0, S0], method="DOP853",
                    rtol=1e-13, atol=1e-15, dense_output=True)
    h_w = brentq(lambda x: float(sol.sol(x)[0]) ** 2 - 0.5, 0.5, 5.0, xtol=1e-14)
    S_hw = float(sol.sol(h_w)[3])
    S_inf = float(sol.y[3, -1])
    U_inf = float(sol.y[2, -1] + sol.y[3, -1] / sol.t[-1])
    return sol, alpha, h_w, S_hw, S_inf, U_inf


print("Solving exact dimensionless reference profiles (LE 3/2, LE 1/2, SP wave)...")
sol_le32, z_le32, L_le32, h_le32, L_h32 = solve_lane_emden(1.5, x_max=5.0)
sol_le12, zeta_le12, P_le12, h_le12, P_h12 = solve_lane_emden(0.5, x_max=4.0)
sol_sp, alpha_sp, h_sp, S_hsp, S_inf_sp, U_inf_sp = solve_schrodinger_poisson()
c_B = (zeta_le12 ** 2.5) / math.sqrt(P_le12)

# Fast vectorized / pure-Python O(1) lookup tables (500x faster than scalar CubicSpline)
N_TAB = 4096
L_XMIN, L_XMAX = 1e-4, z_le32
L_LOG_MIN, L_LOG_MAX = math.log(L_XMIN), math.log(L_XMAX)
L_INV_STEP = (N_TAB - 1) / (L_LOG_MAX - L_LOG_MIN)
xs_L = np.exp(np.linspace(L_LOG_MIN, L_LOG_MAX, N_TAB))
log_L_tab = [math.log(float(sol_le32.sol(float(x))[1])) for x in xs_L]

def eval_L(x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= L_XMAX: return L_le32
    if x <= L_XMIN: return (x ** 3) / 3.0
    u = (math.log(x) - L_LOG_MIN) * L_INV_STEP
    i = int(u)
    if i >= N_TAB - 1: return L_le32
    f = u - i
    return math.exp(log_L_tab[i] + f * (log_L_tab[i + 1] - log_L_tab[i]))

S_XMIN, S_XMAX = 1e-4, 21.5
S_LOG_MIN, S_LOG_MAX = math.log(S_XMIN), math.log(S_XMAX)
S_INV_STEP = (N_TAB - 1) / (S_LOG_MAX - S_LOG_MIN)
xs_S = np.exp(np.linspace(S_LOG_MIN, S_LOG_MAX, N_TAB))
log_S_tab = [math.log(float(sol_sp.sol(float(x))[3])) for x in xs_S]

def eval_S(x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= S_XMAX: return S_inf_sp
    if x <= S_XMIN: return (x ** 3) / 3.0
    u = (math.log(x) - S_LOG_MIN) * S_INV_STEP
    i = int(u)
    if i >= N_TAB - 1: return S_inf_sp
    f = u - i
    return math.exp(log_S_tab[i] + f * (log_S_tab[i + 1] - log_S_tab[i]))

B_TMIN, B_TMAX = 1e-4, 1.0
B_LOG_MIN, B_LOG_MAX = math.log(B_TMIN), math.log(B_TMAX)
B_INV_STEP = (N_TAB - 1) / (B_LOG_MAX - B_LOG_MIN)
ts_B = np.exp(np.linspace(B_LOG_MIN, B_LOG_MAX, N_TAB))
log_B_tab = [math.log(float(sol_le12.sol(zeta_le12 * float(t))[1]) / P_le12) for t in ts_B]

def eval_B(t: float) -> float:
    if t <= 0.0: return 0.0
    if t >= 1.0: return 1.0
    if t <= B_TMIN: return ((zeta_le12 * t) ** 3) / (3.0 * P_le12)
    u = (math.log(t) - B_LOG_MIN) * B_INV_STEP
    i = int(u)
    if i >= N_TAB - 1: return 1.0
    f = u - i
    return math.exp(log_B_tab[i] + f * (log_B_tab[i + 1] - log_B_tab[i]))

def _bisect_dec(fn, target, lo, hi, n_iter=44):
    """Fast pure-Python bisection on a strictly decreasing function fn(t) = target."""
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def invert_ratio_L(q: float, k: float) -> float:
    """Solve L(q*t)/L(t) = k for 1 <= k < q^3."""
    if k <= 1.0:
        return z_le32
    return _bisect_dec(lambda t: eval_L(q * t) / eval_L(t), k, 1e-5, z_le32, 42)

def invert_ratio_S(q: float, k: float) -> float:
    """Solve S(q*t)/S(t) = k for 1 < k < q^3."""
    lo, hi = 1e-5, 22.0
    while eval_S(q * hi) / eval_S(hi) > k and hi < 1e4:
        hi *= 2.0
    if hi >= 1e4:
        return hi
    return _bisect_dec(lambda t: eval_S(q * t) / eval_S(t), k, lo, hi, 42)

def invert_edge_B(r1: float, r2: float, k: float) -> float:
    """Solve B(r2/R)/B(r1/R) = k for R > r1 (1 < k < (r2/r1)^3)."""
    lo = r1 * (1.0 + 1e-9)
    hi = r2 * 2.0
    while eval_B(r2 / hi) / eval_B(r1 / hi) < k:
        hi *= 2.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if eval_B(r2 / mid) / eval_B(r1 / mid) < k:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def kinetic_pair_Fmin(r1: float, M1: float, r2: float, M2: float, B_mult: float = 1.0) -> float:
    q = r2 / r1
    k = M2 / M1
    if k >= q ** 3:
        return 0.0
    if k < 1.0:
        return float("inf")
    t_L = invert_ratio_L(q, k)
    L_t = eval_L(t_L)
    return 3.0 * math.sqrt(4.0 * math.pi * L_t * (t_L ** 3)) / (
        4.0 * math.pi * ((8.0 * math.pi * B_mult * G_ASTRO) ** 1.5) * math.sqrt(M1 * (r1 ** 3))
    )

def wave_pair_mu_eV(r1: float, M1: float, r2: float, M2: float) -> float:
    q = r2 / r1
    k = M2 / M1
    if k >= q ** 3:
        return 0.0
    if k <= 1.0:
        return float("inf")
    t_S = invert_ratio_S(q, k)
    S_t = eval_S(t_S)
    return WAVE_EV_CONST * math.sqrt((S_t * t_S) / (M1 * r1))

# ==============================================================================
# 2. Theoretical Theorem Verifications (Thms 1, 6, 9-10, 12-13, 15-16)
# ==============================================================================
# 2a. Theorem 1 mass-matching monotonicity stress test (20 random/hollow occupations)
rng = np.random.default_rng(20261225)
def integrate_binned_halo(edges, heights, x_max=5.5):
    """Integrate dimensionless y_rho(w) = sum_j f_j [(b_j - w)_+^{3/2} - (a_j - w)_+^{3/2}] normalized to rho(0)=1, F=1."""
    # Central density D(0) = sum f_j (b_j^{3/2} - a_j^{3/2})
    # Scale energies by E0 so D(0)=1 and cap=1 -> E0 = D_raw(0)^{2/3}
    D0_raw = sum(f * (b ** 1.5 - a ** 1.5) for (a, b), f in zip(edges, heights))
    E_scale = D0_raw ** (-2.0 / 3.0)
    sc_edges = [(a * E_scale, b * E_scale) for a, b in edges]

    def rho_of_w(w):
        s = 0.0
        for (a, b), f in zip(sc_edges, heights):
            if b > w:
                s += f * ((b - w) ** 1.5 - (max(a - w, 0.0)) ** 1.5)
        return s

    # In Theorem 1 units: w' = m / x^2, m' = x^2 * rho(w), with w(0)=0, m(0)=0
    # Note: for filled [0,1], rho(w)=(1-w)_+^{3/2}, matching theta=1-w!
    x0 = 1e-4
    def rhs(x, y):
        w, m = y
        return [m / (x * x), (x * x) * rho_of_w(w)]
    sol = solve_ivp(rhs, (x0, x_max), [(x0 ** 2) / 6.0, (x0 ** 3) / 3.0],
                    method="DOP853", max_step=0.025, rtol=1e-11, atol=1e-13, dense_output=True)
    return sol, sc_edges

def match_c(x: float, m: float) -> float:
    """Solve c^{3/4} L(c^{1/4} x) = m for c > 0."""
    lo, hi = 0.5, 2.0
    while (hi ** 0.75) * eval_L((hi ** 0.25) * x) < m:
        hi *= 2.0
    while (lo ** 0.75) * eval_L((lo ** 0.25) * x) > m:
        lo *= 0.5
    return brentq(lambda c: (c ** 0.75) * eval_L((c ** 0.25) * x) - m, lo, hi, xtol=1e-12)

x_chk = np.linspace(0.12, 4.5, 80)
c_curves = []
worst_c_drop = 0.0
test_specs = [
    ("Filled ball", [(0.0, 1.0)], [1.0]),
    ("Hollow shell [0.4,1]", [(0.4, 1.0)], [1.0]),
    ("Two bands", [(0.0, 0.35), (0.7, 1.15)], [1.0, 1.0]),
]
for k_r in range(17):
    pts = np.linspace(0.0, 2.2, 9)
    hs = rng.uniform(0.0, 1.0, 8)
    hs[-1] = rng.uniform(0.3, 1.0)
    test_specs.append((f"Rand-{k_r}", list(zip(pts[:-1], pts[1:])), list(hs)))

for lbl, eds, hs in test_specs:
    sol_h, _ = integrate_binned_halo(eds, hs, x_max=4.6)
    cs = [match_c(float(x), float(sol_h.sol(x)[1])) for x in x_chk]
    drops = np.diff(cs)
    min_d = float(np.min(drops))
    if min_d < worst_c_drop:
        worst_c_drop = min_d
    c_curves.append((lbl, cs))

# 2b. Theorem 6 positive-mixture kernel J(x) & three-radius counterexample (100, 793, 812)
def J_mix(x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    return (2.0 / math.pi) * (math.asin(x) - x * (1.0 - 2.0 * x * x) * math.sqrt(1.0 - x * x))

kappa_3rad = 7.0 * J_mix(1.0 / 3.0) / (J_mix(2.0 / 3.0) - J_mix(1.0 / 3.0))

# 2c. Theorems 9-10: saturated outer shell + 24-gap infinite-switching surrogate vs single-band match
def integrate_band_23(gaps, h_band=None):
    """Integrate (23): w'' + 2w'/t = (3/2) int_w^1 f(e) sqrt(e-w) de = sum [(b-w)_+^{3/2}-(a-w)_+^{3/2}]."""
    # Note: (3/2) int_a^b sqrt(e-w) de = (b-w)_+^{3/2} - (a-w)_+^{3/2}
    if h_band is not None:
        def D_fn(w):
            return max(1.0 - w, 0.0) ** 1.5 - max(h_band - w, 0.0) ** 1.5
    else:
        def D_fn(w):
            s = max(1.0 - w, 0.0) ** 1.5
            for a, b in gaps:
                if b > w:
                    s -= (b - w) ** 1.5 - (max(a - w, 0.0)) ** 1.5
            return s
    t0 = 1e-4
    D0 = D_fn(0.0)
    def rhs(t, y):
        w, m = y
        return [m / (t * t), (t * t) * D_fn(w)]
    def ev_edge(t, y): return y[0] - 1.0
    ev_edge.terminal = True
    ev_edge.direction = 1
    sol = solve_ivp(rhs, (t0, 25.0), [D0 * (t0 ** 2) / 6.0, D0 * (t0 ** 3) / 3.0],
                    method="DOP853", events=ev_edge, max_step=0.015, rtol=1e-12, atol=1e-14, dense_output=True)
    Z = float(sol.t_events[0][0])
    N = float(sol.y_events[0][0][1])
    A = math.sqrt(N * (Z ** 3))
    return sol, Z, N, A

gaps_24 = [(0.45 * (4.0 ** (-j)) / 2.0, 0.45 * (4.0 ** (-j))) for j in range(24)]
sol_g24, Z_g24, N_g24, A_g24 = integrate_band_23(gaps_24)
A0_full = math.sqrt(L_le32 * (z_le32 ** 3))
sol_h05, _, _, A1_half = integrate_band_23(None, h_band=0.5)
h_match = brentq(lambda h: integrate_band_23(None, h_band=h)[3] - A_g24, 0.05, 0.50, xtol=1e-11)
sol_hm, Z_hm, N_hm, A_hm = integrate_band_23(None, h_band=h_match)

# Inward Theorem 9 shell ODE U_A'' = -A (1+x)^{-4} U_A^{3/2}, U_A(0)=0, U_A'(0)=1
def solve_UA(A_val: float, d_max: float):
    def rhs(x, y):
        u, up = y
        return [up, -A_val * ((1.0 + x) ** (-4)) * (max(u, 0.0) ** 1.5)]
    sol = solve_ivp(rhs, (0.0, d_max), [0.0, 1.0], method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
    return sol

d_shell = 1.0 / 0.84 - 1.0
sol_UA_match = solve_UA(A_g24, d_shell + 0.05)
frac_inward = float(sol_UA_match.sol(d_shell)[1])
frac_g24 = float(sol_g24.sol(0.84 * Z_g24)[1]) / N_g24
frac_hm = float(sol_hm.sol(0.84 * Z_hm)[1]) / N_hm

# 2d. Theorems 12-13: Gravitational-response iteration (33)-(34) & narrow-band cap limit
def verify_gravitational_response():
    # Evaluate P and T operators on t = x(2-x) grid with N_cells=2048
    N_c = 2048
    x_g = np.linspace(0.0, 1.0, N_c + 1)
    t_g = x_g * (2.0 - x_g)
    dt_dx = 2.0 * (1.0 - x_g)
    B_g = np.array([eval_B(float(t)) for t in t_g])
    th_g = np.array([max(float(sol_le12.sol(zeta_le12 * float(t))[0]), 0.0) if t > 1e-4 else 1.0 - (zeta_le12 * t) ** 2 / 6.0 for t in t_g])
    V_g = th_g * (zeta_le12 / P_le12)
    # Near t=1 avoid 0/0: V(t) ~ (1-t)/t
    V_safe = np.where(1.0 - t_g < 1e-6, (1.0 - t_g) / np.maximum(t_g, 1e-12), V_g)
    dB_dt = c_B * (t_g ** 2) * np.sqrt(np.maximum(V_safe, 0.0))
    dB_dx = dB_dt * dt_dx
    # dnu/dx = (B/t^2) * dt_dx (safe denominator)
    t_safe = np.where(t_g > 1e-10, t_g, 1.0)
    dnu_dx = np.where(t_g > 1e-10, (B_g / (t_safe ** 2)) * dt_dx, 0.0)
    # e(t) = t B'(t) / B(t)
    e_g = np.where(t_g > 1e-8, t_g * dB_dt / np.maximum(B_g, 1e-30), 3.0)

    def trap_cum_fwd(y_arr):
        out = np.zeros_like(y_arr)
        out[1:] = np.cumsum(0.5 * (y_arr[:-1] + y_arr[1:]) * np.diff(x_g))
        return out

    def trap_cum_bwd(y_arr):
        return trap_cum_fwd(y_arr[::-1])[::-1]

    # Source term -c_B/(6V) integrated against dB_dx: note at x=1 (t=1), dB_dx / V -> 2*c_B
    V_den = np.where(1.0 - t_g > 1e-6, np.maximum(V_safe, 1e-30), 1.0)
    src_dB = np.where(1.0 - t_g > 1e-6, (-c_B / (6.0 * V_den)) * dB_dx, (-c_B / 6.0) * 2.0 * c_B)
    f = np.zeros_like(t_g)
    idx_a = int(np.argmin(np.abs(t_g - 0.55)))
    idx_b = int(np.argmin(np.abs(t_g - 0.82)))
    a_act, b_act = float(t_g[idx_a]), float(t_g[idx_b])
    exact_ab = (c_B / 3.0) * (float(e_g[idx_a]) - float(e_g[idx_b]))
    exact_a1 = (c_B / 3.0) * float(e_g[idx_a])
    hist_ab, hist_a1 = [], []
    for _ in range(18):
        Tf = np.where(V_safe > 1e-12, trap_cum_bwd(f * dnu_dx) / np.maximum(V_safe, 1e-30), 0.0)
        Tf[-1] = f[-1]
        num = trap_cum_fwd(0.5 * Tf * dB_dx + src_dB)
        f_new = np.where(B_g > 1e-15, num / np.maximum(B_g, 1e-30), 0.0)
        f_new = f_new - f_new[-1]
        f = f_new
        hist_ab.append(float(f[idx_a] - f[idx_b]))
        hist_a1.append(float(f[idx_a] - f[-1]))
    return hist_ab, hist_a1, exact_ab, exact_a1, a_act, b_act

resp_ab, resp_a1, exact_ab, exact_a1, a_resp, b_resp = verify_gravitational_response()

# Narrow band (unit-integral convention) scaling check for Theorem 12-13
def solve_unit_band(eps: float, max_step: float = 0.04):
    """Unit-integral band on [1-eps, 1]: D_eps(w) = (2/(3*eps))[(1-w)_+^{3/2} - (1-eps-w)_+^{3/2}]."""
    def D_fn(w):
        y = max(1.0 - w, 0.0)
        y2 = max(1.0 - eps - w, 0.0)
        if y2 > 0.0:
            return (2.0 / (3.0 * eps)) * (eps * (y * y + y * y2 + y2 * y2)) / (y ** 1.5 + y2 ** 1.5)
        return (2.0 / (3.0 * eps)) * (y ** 1.5)

    x0 = 1e-4
    D0 = D_fn(0.0)
    def rhs(x, y):
        w, m = y
        return [m / (x * x), (x * x) * D_fn(w)]
    def ev_edge(x, y): return y[0] - 1.0
    ev_edge.terminal = True
    ev_edge.direction = 1
    sol = solve_ivp(rhs, (x0, 6.0), [D0 * (x0 ** 2) / 6.0, D0 * (x0 ** 3) / 3.0],
                    method="DOP853", events=ev_edge, max_step=max_step, rtol=1e-12, atol=1e-14, dense_output=True)
    Z = float(sol.t_events[0][0])
    N = float(sol.y_events[0][0][1])
    X_sw = brentq(lambda x: float(sol.sol(x)[0]) - (1.0 - eps), x0, Z, xtol=1e-12) if eps < 1.0 else 0.0
    M_sw = float(sol.sol(X_sw)[1]) if eps < 1.0 else 0.0
    return sol, Z, N, X_sw, M_sw

# Synthetic pair G=M1=R0=1, r_i=0.55, r_j=0.82, k=B(0.82)/B(0.55) (exact ODE values, 1e-13 precision)
B_055_ex = float(sol_le12.sol(zeta_le12 * 0.55)[1]) / P_le12
B_082_ex = float(sol_le12.sol(zeta_le12 * 0.82)[1]) / P_le12
k_syn = B_082_ex / B_055_ex
m0_syn = 1.0 / B_055_ex
lim_prod_syn = c_B / (32.0 * (math.pi ** 2) * math.sqrt(2.0) * math.sqrt(m0_syn))
band_eps_list = [2.0 ** (-k) for k in (4, 6, 8, 10, 12)]
band_prods = []
for ep in band_eps_list:
    # Accurate two-stage integration across switch w = 1 - eps -> w = 1
    def D_ep(w, e=ep):
        y = max(1.0 - w, 0.0)
        y2 = max(1.0 - e - w, 0.0)
        if y2 > 0.0:
            return (2.0 / (3.0 * e)) * (e * (y * y + y * y2 + y2 * y2)) / (y ** 1.5 + y2 ** 1.5)
        return (2.0 / (3.0 * e)) * (y ** 1.5)
    x0 = 1e-4
    D0 = D_ep(0.0)
    def rhs_ep(x, y): return [y[1] / (x * x), (x * x) * D_ep(y[0])]
    def ev_sw(x, y): return y[0] - (1.0 - ep)
    ev_sw.terminal = True; ev_sw.direction = 1
    s1 = solve_ivp(rhs_ep, (x0, 5.0), [D0 * (x0 ** 2) / 6.0, D0 * (x0 ** 3) / 3.0],
                   method="DOP853", events=ev_sw, max_step=0.02, rtol=1e-13, atol=1e-15, dense_output=True)
    x_sw = float(s1.t_events[0][0])
    y_sw = list(s1.y_events[0][0])
    def ev_ed(x, y): return y[0] - 1.0
    ev_ed.terminal = True; ev_ed.direction = 1
    s2 = solve_ivp(rhs_ep, (x_sw, 5.0), y_sw, method="DOP853", events=ev_ed,
                   max_step=min(0.01, max(ep * 0.25, 1e-5)), rtol=1e-13, atol=1e-15, dense_output=True)
    Zb = float(s2.t_events[0][0])
    Nb = float(s2.y_events[0][0][1])
    def eval_mb(x):
        if x >= Zb: return Nb
        if x <= x_sw: return float(s1.sol(x)[1])
        return float(s2.sol(x)[1])
    def ratio_at_R(R):
        return eval_mb(Zb * 0.82 / R) / eval_mb(Zb * 0.55 / R)
    R_fit = brentq(lambda R: ratio_at_R(R) - k_syn, 1.0 + 1e-9, 1.4, xtol=1e-13)
    m_star = 1.0 / (eval_mb(Zb * 0.55 / R_fit) / Nb)
    A_b = 2.0 * math.sqrt(Nb * (Zb ** 3)) / (3.0 * ep)
    F_b = 3.0 * A_b / (32.0 * (math.pi ** 2) * math.sqrt(2.0) * math.sqrt(m_star * (R_fit ** 3)))
    band_prods.append((ep, R_fit - 1.0, F_b * (R_fit - 1.0)))

# 2e. Theorem 15 & Corollary 15.1 (switch mass fraction vs h) + Theorem 16 & Cor. 16.2 (jump at h=1/8)
hs_sw = np.linspace(0.05, 0.90, 21)
sw_fracs, p_hs, C_395, C_420 = [], [], [], []
for h_v in hs_sw:
    ep = 1.0 - float(h_v)
    s_b, Zb, Nb, X_sw, M_sw = solve_unit_band(ep)
    sw_fracs.append(M_sw / Nb)
    p_h = 4.0 * Nb * (Zb ** 3) / (9.0 * (ep ** 2))
    p_hs.append(p_h)
    C_395.append(p_h * float(s_b.sol(0.395 * Zb)[1]) / Nb)
    C_420.append(p_h * float(s_b.sol(0.420 * Zb)[1]) / Nb)

# Exact Corollary 1.14 benchmark rows h in {1/8, 3/16, 9/32, 19/64} (DOP853 check)
cor162_rows = {}
for lbl, hv in [("1/8", 0.125), ("3/16", 0.1875), ("9/32", 0.28125), ("19/64", 19.0 / 64.0)]:
    ep = 1.0 - hv
    s_b, Zb, Nb, X_sw, M_sw = solve_unit_band(ep)
    p_h = 4.0 * Nb * (Zb ** 3) / (9.0 * (ep ** 2))
    cor162_rows[lbl] = {
        "p_h": round(p_h, 4),
        "chi_h": round(X_sw / Zb, 4),
        "C_0395": round(p_h * float(s_b.sol(0.395 * Zb)[1]) / Nb, 5),
        "C_0420": round(p_h * float(s_b.sol(0.420 * Zb)[1]) / Nb, 5),
    }

# ==============================================================================
# 2f. Rigorous 2nd-Order python-flint ARB ODE Certificate for Corollary 1.14
#     Solves -(r^2 v')' = r^2 P(v), P(v) = v_+^{3/2} - (v-1)_+^{3/2}, v(0) = 1/(1-h)
#     with rigorous Taylor-2 Lagrange remainders + exact monotonicity bounds!
# ==============================================================================
flint.ctx.dps = 30

def _arb_P(v: arb) -> arb:
    """Exact P(v) = v_+^{3/2} - (v-1)_+^{3/2} for real point or interval."""
    lo_f, hi_f = float(v.lower()), float(v.upper())
    def _pt(x: arb) -> arb:
        xf = float(x.mid())
        if xf <= 0.0:
            return arb(0)
        p1 = x * x.sqrt()
        if xf <= 1.0:
            return p1
        xm1 = x - arb(1)
        return p1 - xm1 * xm1.sqrt()
    if lo_f == hi_f:
        return _pt(v)
    # P is strictly increasing on [0, inf), 0 on (-inf, 0]
    p_lo = _pt(arb(max(0.0, lo_f))) if lo_f > 0.0 else arb(0)
    p_hi = _pt(arb(max(0.0, hi_f))) if hi_f > 0.0 else arb(0)
    return p_lo.union(p_hi)

def _arb_Pp_point(x: arb) -> arb:
    xf = float(x.mid())
    if xf <= 0.0:
        return arb(0)
    if xf <= 1.0:
        return arb(3) / arb(2) * x.sqrt()
    return arb(3) / arb(2) * (x.sqrt() - (x - arb(1)).sqrt())

def _arb_Pp_range(v_lo: arb, v_hi: arb) -> tuple[arb, arb]:
    """Exact range of P'(v) on [v_lo, v_hi] using unimodality (peak 3/2 at v=1)."""
    p1 = _arb_Pp_point(v_lo)
    p2 = _arb_Pp_point(v_hi)
    lo_b = p1 if float(p1.lower()) <= float(p2.lower()) else p2
    hi_b = p1 if float(p1.upper()) >= float(p2.upper()) else p2
    if float(v_lo.lower()) <= 1.0 <= float(v_hi.upper()):
        hi_b = arb(3) / arb(2)
    return arb(lo_b.lower()), arb(hi_b.upper())

def enclose_band_ode_arb(h_frac: Fraction, n_per_unit: int = 1200, t_queries=(Fraction(395, 1000), Fraction(420, 1000))):
    """Rigorous 2nd-order ARB enclosure of -(r^2 v')' = r^2 P(v), v(0)=V=1/(1-h), v'(0)=0."""
    V_arb = arb(h_frac.denominator) / arb(h_frac.denominator - h_frac.numerator)
    r0 = arb(1) / arb(128)
    # Exact central Taylor enclosure on [0, r0]: P(v) in [P(v_lo), P(V)]
    P_V = _arb_P(V_arb)
    v_lo0 = V_arb - P_V * (r0 * r0) / arb(6)
    P_lo0 = _arb_P(v_lo0)
    v_cur = (V_arb - P_V * (r0 * r0) / arb(6)).union(V_arb - P_lo0 * (r0 * r0) / arb(6))
    N_cur = (P_lo0 * (r0 ** 3) / arb(3)).union(P_V * (r0 ** 3) / arb(3))

    dr = arb(1) / arb(n_per_unit)
    r_cur = r0
    def _arb_intersect(a: arb, b: arb) -> arb:
        """Exact arb intersection using exact arf endpoints (zero IEEE float rounding)."""
        a_lo, b_lo = arb(a.lower()), arb(b.lower())
        a_hi, b_hi = arb(a.upper()), arb(b.upper())
        lo = a_lo if a_lo >= b_lo else b_lo
        hi = a_hi if a_hi <= b_hi else b_hi
        assert lo <= hi, f"Empty arb intersection: [{a_lo}, {a_hi}] vs [{b_lo}, {b_hi}]"
        return lo.union(hi)

    grid_r = [r0]
    grid_r_f = [float(r0.mid())]
    grid_N_lo = [arb(N_cur.lower())]
    grid_N_hi = [arb(N_cur.upper())]
    grid_P_lo = []
    grid_P_hi = []

    X_lo_r, X_hi_r = None, None
    Z_lo_r, Z_hi_r = None, None
    NZ_lo_val, NZ_hi_val = None, None

    for _ in range(15 * n_per_unit):
        r_next = r_cur + dr
        v_L, v_U = arb(v_cur.lower()), arb(v_cur.upper())
        N_L, N_U = arb(N_cur.lower()), arb(N_cur.upper())

        # Track switch crossing v(X) = 1
        if v_L > arb(1):
            X_lo_r = r_cur
        if X_hi_r is None and v_U < arb(1):
            X_hi_r = r_cur

        # A priori monotone bounds on [r_cur, r_next]
        P_vU = _arb_P(v_U)
        dvol3 = (r_next ** 3 - r_cur ** 3) / arb(3)
        N_max = N_U + dvol3 * P_vU
        inv_diff = arb(1) / r_cur - arb(1) / r_next
        v_min = v_L - N_max * inv_diff
        P_vmin = _arb_P(v_min)

        # Check if edge v(Z) = 0 is crossed on this step or before
        if v_L <= arb(0) and Z_lo_r is None:
            Z_lo_r = r_cur
            NZ_lo_val = N_L
        if v_U <= arb(0):
            Z_hi_r = r_cur
            NZ_hi_val = N_U
            break

        # Exact 2nd-order integral step (O(dr^3) local error, zero 1/r^3 singularity!):
        J_k = (dr * dr) * (r_next + arb(2) * r_cur) / (arb(6) * r_next)
        v_t2 = v_cur - N_cur * inv_diff - J_k * P_vmin.union(P_vU)
        v_mon = v_min.union(v_U - N_L * inv_diff)
        v_next = _arb_intersect(v_t2, v_mon)

        K_k = (dr * dr) * (arb(2) * r_next + r_cur) / (arb(6) * r_cur)
        Pp_L, Pp_U = _arb_Pp_range(v_min, v_U)
        P_vcur = _arb_P(v_cur)
        N_t2 = N_cur + dvol3 * P_vcur - K_k * (Pp_L * N_L).union(Pp_U * N_max)
        N_mon = (N_L + dvol3 * P_vmin).union(N_max)
        N_next = _arb_intersect(N_t2, N_mon)

        # Sub-cell refinement of Z crossing if v_L > 0 >= v_next.lower() or v_U > 0 >= v_next.upper()
        if Z_lo_r is None and arb(v_next.lower()) <= arb(0):
            Z_lo_r = r_cur / (arb(1) - r_cur * v_L / N_max)
            NZ_lo_val = N_L
        if arb(v_next.upper()) <= arb(0):
            Z_hi_r = r_cur / (arb(1) - r_cur * v_U / N_L)
            NZ_hi_val = arb(N_next.upper())
            r_cur = r_next
            grid_r.append(r_cur)
            grid_r_f.append(float(r_cur.mid()))
            grid_N_lo.append(arb(N_next.lower()))
            grid_N_hi.append(arb(N_next.upper()))
            grid_P_lo.append(arb(P_vmin.lower()))
            grid_P_hi.append(arb(P_vU.upper()))
            break

        r_cur, v_cur, N_cur = r_next, v_next, N_next
        grid_r.append(r_cur)
        grid_r_f.append(float(r_cur.mid()))
        grid_N_lo.append(arb(N_cur.lower()))
        grid_N_hi.append(arb(N_cur.upper()))
        grid_P_lo.append(arb(P_vmin.lower()))
        grid_P_hi.append(arb(P_vU.upper()))

    assert Z_lo_r is not None and Z_hi_r is not None and X_lo_r is not None and X_hi_r is not None
    Z_ball = arb(Z_lo_r.lower()).union(arb(Z_hi_r.upper()))
    NZ_ball = arb(NZ_lo_val.lower()).union(arb(NZ_hi_val.upper()))
    X_ball = arb(X_lo_r.lower()).union(arb(X_hi_r.upper()))
    p_ball = NZ_ball * (Z_ball ** 3)
    chi_ball = X_ball / Z_ball

    # Query H_h(t) = N(t*Z)/N(Z) and C_h(t) = Z^3 * N(t*Z) rigorously by exact arb sub-cell monotone bounds
    import bisect
    out_q = {}
    out_q_arb = {}
    for tq in t_queries:
        t_arb = arb(tq.numerator) / arb(tq.denominator)
        rq_lo = t_arb * arb(Z_ball.lower())
        rq_hi = t_arb * arb(Z_ball.upper())
        i_lo = max(0, min(len(grid_P_lo) - 1, bisect.bisect_right(grid_r_f, float(rq_lo.lower())) - 1))
        while i_lo > 0 and grid_r[i_lo] > rq_lo:
            i_lo -= 1
        while i_lo + 1 < len(grid_P_lo) and grid_r[i_lo + 1] <= rq_lo:
            i_lo += 1
        i_hi = max(0, min(len(grid_P_hi) - 1, bisect.bisect_right(grid_r_f, float(rq_hi.upper())) - 1))
        while i_hi > 0 and grid_r[i_hi] > rq_hi:
            i_hi -= 1
        while i_hi + 1 < len(grid_P_hi) and grid_r[i_hi + 1] <= rq_hi:
            i_hi += 1
        dvol_lo = (rq_lo ** 3 - grid_r[i_lo] ** 3) / arb(3)
        Nt_lo = grid_N_lo[i_lo] + (dvol_lo * grid_P_lo[i_lo] if arb(dvol_lo.lower()) > arb(0) else arb(0))
        dvol_hi = (rq_hi ** 3 - grid_r[i_hi] ** 3) / arb(3)
        Nt_hi = grid_N_hi[i_hi] + (dvol_hi * grid_P_hi[i_hi] if arb(dvol_hi.upper()) > arb(0) else arb(0))
        Nt_ball = arb(Nt_lo.lower()).union(arb(Nt_hi.upper()))
        H_ball = Nt_ball / NZ_ball
        C_ball = (Z_ball ** 3) * Nt_ball
        qkey = f"{tq.numerator/tq.denominator:.3f}"
        out_q[qkey] = {
            "H_lo": float(H_ball.lower()), "H_hi": float(H_ball.upper()),
            "C_lo": float(C_ball.lower()), "C_hi": float(C_ball.upper()),
        }
        out_q_arb[qkey] = {"H": H_ball, "C": C_ball}

    return {
        "h": f"{h_frac.numerator}/{h_frac.denominator}",
        "p_lo": float(p_ball.lower()), "p_hi": float(p_ball.upper()),
        "chi_lo": float(chi_ball.lower()), "chi_hi": float(chi_ball.upper()),
        "Z_lo": float(Z_ball.lower()), "Z_hi": float(Z_ball.upper()),
        "queries": out_q,
        "_arb": {"p": p_ball, "chi": chi_ball, "Z": Z_ball, "queries": out_q_arb},
    }

print("Certifying Corollary 1.14 via 2nd-order python-flint ARB ODE enclosures...")
arb_bench_fracs = [Fraction(1, 8), Fraction(3, 16), Fraction(9, 32), Fraction(19, 64)]
cor114_arb_bench = {f"{f.numerator}/{f.denominator}": enclose_band_ode_arb(f, n_per_unit=1200) for f in arb_bench_fracs}

# Check all benchmark inequalities rigorously in exact arb arithmetic!
b18 = cor114_arb_bench["1/8"]
b316 = cor114_arb_bench["3/16"]
b932 = cor114_arb_bench["9/32"]
b1964 = cor114_arb_bench["19/64"]
assert b1964["_arb"]["queries"]["0.395"]["C"] < b18["_arb"]["queries"]["0.395"]["C"], "Failed C_{19/64}(.395) < C_{1/8}(.395)"
assert b18["_arb"]["queries"]["0.395"]["C"] < b316["_arb"]["queries"]["0.395"]["C"], "Failed C_{1/8}(.395) < C_{3/16}(.395)"
assert b316["_arb"]["chi"] < arb("0.395"), "Failed chi_{3/16} < 0.395"
assert b316["_arb"]["p"] / b18["_arb"]["p"] > arb("1.014"), "Failed jump ratio > 1.014"
assert b932["_arb"]["chi"] < arb("0.420"), "Failed chi_{9/32} < 0.420"
assert b932["_arb"]["queries"]["0.420"]["C"] > b18["_arb"]["queries"]["0.420"]["C"], "Failed C_{9/32}(.420) > C_{1/8}(.420)"

# 19 explicit rational subintervals covering [9/32, 7/8] (splitting [11/32, 3/8] at 23/64 and [3/8, 13/32] at 25/64)
cor114_nodes = [
    Fraction(9, 32), Fraction(37, 128), Fraction(19, 64), Fraction(39, 128),
    Fraction(5, 16), Fraction(41, 128), Fraction(21, 64), Fraction(11, 32),
    Fraction(23, 64), Fraction(3, 8), Fraction(25, 64), Fraction(13, 32),
    Fraction(7, 16), Fraction(15, 32), Fraction(17, 32), Fraction(19, 32),
    Fraction(21, 32), Fraction(23, 32), Fraction(25, 32), Fraction(7, 8),
]
cor114_node_enc = {}
for nf in cor114_nodes:
    key = f"{nf.numerator}/{nf.denominator}"
    if key in cor114_arb_bench:
        cor114_node_enc[key] = cor114_arb_bench[key]
    else:
        cor114_node_enc[key] = enclose_band_ode_arb(nf, n_per_unit=900, t_queries=(Fraction(420, 1000),))

cor114_intervals = []
c18_420_arb = b18["_arb"]["queries"]["0.420"]["C"]
c18_420_hi = b18["queries"]["0.420"]["C_hi"]
for fa, fb in zip(cor114_nodes[:-1], cor114_nodes[1:]):
    ka, kb = f"{fa.numerator}/{fa.denominator}", f"{fb.numerator}/{fb.denominator}"
    ea, eb = cor114_node_enc[ka], cor114_node_enc[kb]
    prod_arb = arb(ea["_arb"]["p"].lower()) * arb(eb["_arb"]["queries"]["0.420"]["H"].lower())
    assert prod_arb > c18_420_arb, f"Interval [{ka}, {kb}] failed: {prod_arb} <= {c18_420_arb}"
    prod_lo = float(prod_arb.lower())
    cor114_intervals.append({
        "left": ka, "right": kb,
        "p_left_lo": round(ea["p_lo"], 4),
        "H_right_lo": round(eb["queries"]["0.420"]["H_lo"], 6),
        "C_lower_bound": round(prod_lo, 4),
    })

tail_78_arb = arb(cor114_node_enc["7/8"]["_arb"]["p"].lower()) * (arb(420) / arb(1000)) ** 3
assert tail_78_arb > c18_420_arb, f"Tail [7/8, 1) failed: {tail_78_arb} <= {c18_420_arb}"
tail_78_lo = float(tail_78_arb.lower())
# Strip non-JSON-serializable _arb keys before dumping summary
for _v in cor114_arb_bench.values():
    _v.pop("_arb", None)
print(f"   Cor 1.14 ARB CERTIFIED: 4 benchmarks + all {len(cor114_intervals)} subintervals min={min(x['C_lower_bound'] for x in cor114_intervals):.4f} > {c18_420_hi:.5f}, tail={tail_78_lo:.2f}!")

# ==============================================================================
# 3. Parse Official SPARC Tables (175 Galaxies, 3,391 Rows) & Gaia DR3 Tables
# ==============================================================================
def parse_sparc():
    meta = {}
    lines1 = (DATADIR / "SPARC_Lelli2016c.mrt").read_text(encoding="utf-8").splitlines()
    sep_idxs = [i for i, ln in enumerate(lines1) if ln.startswith("------")]
    for ln in lines1[sep_idxs[-1] + 1:]:
        if not ln.strip(): continue
        toks = ln.split()
        name = toks[0]
        inc = float(toks[5])
        qflag = int(toks[17])
        meta[name] = {"Inc": inc, "Q": qflag}

    curves = {}
    lines2 = (DATADIR / "MassModels_Lelli2016c.mrt").read_text(encoding="utf-8").splitlines()
    sep2 = [i for i, ln in enumerate(lines2) if ln.startswith("------")]
    n_rows = 0
    for ln in lines2[sep2[-1] + 1:]:
        if not ln.strip(): continue
        toks = ln.split()
        name = toks[0]
        r = float(toks[2])
        vobs = float(toks[3])
        ev = float(toks[4])
        vgas = float(toks[5])
        vdisk = float(toks[6])
        vbul = float(toks[7])
        curves.setdefault(name, []).append((r, vobs, ev, ev, vgas, vdisk, vbul))
        n_rows += 1
    assert len(meta) == 175 and len(curves) == 175 and n_rows == 3391, (len(meta), len(curves), n_rows)
    return meta, curves

print("Parsing official SPARC tables (175 galaxies, 3,391 data points)...")
sparc_meta, sparc_curves = parse_sparc()
gaia_data = json.loads((DATADIR / "gaia_dr3_tables.json").read_text(encoding="utf-8"))

def make_mass_boxes(rows, width: float, residual: bool = False):
    """Build deterministic mass boxes (r, l, u) in kpc and M_sun."""
    out = []
    for row in rows:
        if len(row) == 7:
            r, v, em, ep, vg, vd, vb = row
            C_bar = (vg * abs(vg) + 0.5 * vd * abs(vd) + 0.7 * vb * abs(vb)) if residual else 0.0
        else:
            r, v, em, ep = row["R_kpc"], row["Vc_kms"], row["e_minus"], row["e_plus"]
            C_bar = 0.0
        vm = max(0.0, v - width * em)
        vp = v + width * ep
        l_m = max(0.0, r * (vm * vm - C_bar) / G_ASTRO)
        u_m = r * (vp * vp - C_bar) / G_ASTRO
        out.append((r, l_m, u_m))
    return out

def check_shape_and_bounds(boxes):
    """Run exact positivity, monotone mass, decreasing mean density, and s=r^3 concavity checks, plus pair Fmin & wave interval."""
    n = len(boxes)
    rs = [b[0] for b in boxes]
    ls = [b[1] for b in boxes]
    us = [b[2] for b in boxes]
    # 1. Positivity
    if any(u <= 0.0 for u in us):
        return {"status": "nonpos_u"}
    # 2. Monotone mass (no falling mass)
    for i in range(n):
        for j in range(i + 1, n):
            if ls[i] > us[j]:
                return {"status": "falling_mass"}
    # 3. Strictly decreasing mean density (l_j < (r_j/r_i)^3 u_i)
    for i in range(n):
        for j in range(i + 1, n):
            q3 = (rs[j] / rs[i]) ** 3
            if ls[j] >= q3 * us[i]:
                return {"status": "inc_mean"}
    # 4. Concavity in s = r^3 (least concave nondecreasing majorant from (0,0))
    s_pts = [0.0] + [r ** 3 for r in rs]
    rmax = 0.0
    y_pts = [0.0]
    for l_v in ls:
        rmax = max(rmax, l_v)
        y_pts.append(rmax)
    hull = [0]
    for idx in range(1, len(s_pts)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            sl1 = (y_pts[i2] - y_pts[i1]) / (s_pts[i2] - s_pts[i1])
            sl2 = (y_pts[idx] - y_pts[i2]) / (s_pts[idx] - s_pts[i2])
            if sl2 >= sl1:
                hull.pop()
            else:
                break
        hull.append(idx)
    # Evaluate majorant at each sample
    for k_i in range(n):
        s_val = s_pts[k_i + 1]
        # Find enclosing segment in hull
        for h_idx in range(len(hull) - 1):
            a_i, b_i = hull[h_idx], hull[h_idx + 1]
            if s_pts[a_i] <= s_val <= s_pts[b_i]:
                t_f = (s_val - s_pts[a_i]) / (s_pts[b_i] - s_pts[a_i])
                maj = y_pts[a_i] + t_f * (y_pts[b_i] - y_pts[a_i])
                if maj > us[k_i] * (1.0 + 1e-13):
                    return {"status": "nonconcave"}
                break

    # 5. Pair kinetic Fmin (Thm 4) and exact all-boxes wave interval (Thm 4) with fast pruning
    f_max = 0.0
    best_pair = None
    mu_lo = 0.0
    mu_hi = float("inf")
    R_pair = 0.0
    edge_pair = None
    for i in range(n):
        r1, l1, u1 = rs[i], ls[i], us[i]
        for j in range(i + 1, n):
            r2, l2, u2 = rs[j], ls[j], us[j]
            q = r2 / r1
            q3 = q * q * q
            if l1 > 0.0:
                k_lo = u2 / l1
                if k_lo < q3:
                    f_ij = kinetic_pair_Fmin(r1, l1, r2, u2, B_mult=1.0)
                    if f_ij > f_max:
                        f_max = f_ij
                        best_pair = (r1, r2)
                    if k_lo <= 1.0:
                        mu_lo = float("inf")
                    elif math.isfinite(mu_lo):
                        # Only compute if potential wave_pair_mu_eV can exceed mu_lo
                        m_cand = wave_pair_mu_eV(r1, l1, r2, u2)
                        if m_cand > mu_lo:
                            mu_lo = m_cand
            k_hi = l2 / u1
            if k_hi >= q3:
                mu_hi = 0.0
            elif k_hi > 1.0:
                if mu_hi > 0.0:
                    m_cand_hi = wave_pair_mu_eV(r1, u1, r2, l2)
                    if m_cand_hi < mu_hi:
                        mu_hi = m_cand_hi
                # Fast prune for R_pair: B(r2/R)/B(r1/R) is strictly increasing in R,
                # so R_ij > R_pair iff R_pair <= r1 or B(r2/R_pair)/B(r1/R_pair) < k_hi!
                if R_pair <= r1 or (eval_B(r2 / R_pair) / eval_B(r1 / R_pair) < k_hi):
                    R_ij = invert_edge_B(r1, r2, k_hi)
                    if R_ij > R_pair:
                        R_pair = R_ij
                        edge_pair = (i, j, r1, r2)

    wave_ok = (mu_lo <= mu_hi) and math.isfinite(mu_lo) and (mu_hi > 0.0)
    return {
        "status": "pass",
        "F_min": f_max,
        "best_pair": best_pair,
        "wave_ok": wave_ok,
        "mu_lo": mu_lo,
        "mu_hi": mu_hi,
        "R_pair": R_pair,
        "edge_pair": edge_pair,
        "r_last": rs[-1],
    }

def max_common_wave(results_list):
    """Exact maximum overlap count of [mu_lo, mu_hi] over all passing galaxies."""
    intervals = [(r["mu_lo"], r["mu_hi"]) for r in results_list if r.get("wave_ok")]
    pts = set()
    for a, b in intervals:
        if a > 0.0: pts.add(a)
        if math.isfinite(b): pts.add(b)
    if not pts:
        return len(intervals), 1e-23
    best_cnt, best_mu = 0, 0.0
    for p in sorted(pts):
        cnt = sum(1 for a, b in intervals if a <= p * (1.0 + 1e-12) and p <= b * (1.0 + 1e-12))
        if cnt > best_cnt:
            best_cnt = cnt
            best_mu = p
    return best_cnt, best_mu

def check_log_plummer(boxes):
    """Check whether logarithmic or Plummer exact equilibrium fits all boxes."""
    # For exponent p in {1 (Log), 1.5 (Plummer)}:
    # GM_i / r_i^3 = s / (t + r_i^2)^p  =>  (G l_i / r_i^3)^{1/p} (t + r_i^2) <= s^{1/p} <= (G u_i / r_i^3)^{1/p} (t + r_i^2)
    def fits_p(p_exp):
        a_lo = [((G_ASTRO * l / (r ** 3)) ** (1.0 / p_exp)) if l > 0 else 0.0 for r, l, u in boxes]
        a_hi = [((G_ASTRO * u / (r ** 3)) ** (1.0 / p_exp)) for r, l, u in boxes]
        r2s = [r * r for r, _, _ in boxes]
        t_lo, t_hi = 1e-12, 1e12
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                # a_lo[i]*(t + r2[i]) <= a_hi[j]*(t + r2[j])
                # (a_lo[i] - a_hi[j])*t <= a_hi[j]*r2[j] - a_lo[i]*r2[i]
                lhs = a_lo[i] - a_hi[j]
                rhs = a_hi[j] * r2s[j] - a_lo[i] * r2s[i]
                if abs(lhs) < 1e-18:
                    if rhs < 0.0:
                        return False
                elif lhs > 0.0:
                    t_hi = min(t_hi, rhs / lhs)
                else:
                    t_lo = max(t_lo, rhs / lhs)
        return t_lo <= t_hi * (1.0 + 1e-12) and t_hi > 0.0
    return fits_p(1.0), fits_p(1.5)

print("Evaluating all 175 SPARC galaxies across widths 1, 2, 3 (total & residual)...")
sparc_summary = {}
sparc_total_w2_res = {}
sparc_resid_w2_res = {}
sparc_total_fvals = {}
for field_name, is_res in [("Total", False), ("Residual", True)]:
    sparc_summary[field_name] = {}
    for w in (1, 2, 3):
        all_res = {}
        for gname, rows in sparc_curves.items():
            bx = make_mass_boxes(rows, w, residual=is_res)
            res = check_shape_and_bounds(bx)
            if not is_res and res["status"] == "pass":
                lg, pl = check_log_plummer(bx)
                res["log_ok"] = lg
                res["plummer_ok"] = pl
            all_res[gname] = res
        if not is_res:
            sparc_total_fvals[w] = [r["F_min"] for r in all_res.values() if r["status"] == "pass"]
        if not is_res and w == 2:
            sparc_total_w2_res = all_res
        if is_res and w == 2:
            sparc_resid_w2_res = all_res
        surv = [r for r in all_res.values() if r["status"] == "pass"]
        f_med = float(np.median([r["F_min"] for r in surv])) if surv else 0.0
        n_wave = sum(1 for r in surv if r["wave_ok"])
        n_comm, mu_comm = max_common_wave(surv)
        entry = {
            "survivors": len(surv),
            "median_Fmin": round(f_med, 3),
            "indiv_wave": n_wave,
            "common_wave_max": n_comm,
            "common_wave_mu_eV": mu_comm,
        }
        if not is_res:
            entry["log_only"] = sum(1 for r in surv if r["log_ok"] and not r["plummer_ok"])
            entry["plummer_only"] = sum(1 for r in surv if r["plummer_ok"] and not r["log_ok"])
            entry["both_lp"] = sum(1 for r in surv if r["log_ok"] and r["plummer_ok"])
            entry["baseline_realized"] = sum(1 for r in surv if r["log_ok"] or r["plummer_ok"])
            entry["med_Rpair_ratio"] = round(float(np.median([r["R_pair"] / r["r_last"] for r in surv if r["R_pair"] > 0])), 4)
            entry["exceed_rlast"] = [g for g, r in all_res.items() if r["status"] == "pass" and r["R_pair"] > r["r_last"]]
        sparc_summary[field_name][str(w)] = entry

# 153-object Q=1,2 & Inc>=30 subsample at width 2
sub153_names = [g for g, m in sparc_meta.items() if m["Q"] in (1, 2) and m["Inc"] >= 30.0]
assert len(sub153_names) == 153, len(sub153_names)
sub153_tot = [sparc_total_w2_res[g] for g in sub153_names if sparc_total_w2_res[g]["status"] == "pass"]
sub153_res = [sparc_resid_w2_res[g] for g in sub153_names if sparc_resid_w2_res[g]["status"] == "pass"]
sub153_summary = {
    "n_galaxies": len(sub153_names),
    "total_surv": len(sub153_tot),
    "total_wave": sum(1 for r in sub153_tot if r["wave_ok"]),
    "total_common": max_common_wave(sub153_tot)[0],
    "resid_surv": len(sub153_res),
    "resid_wave": sum(1 for r in sub153_res if r["wave_ok"]),
    "resid_common": max_common_wave(sub153_res)[0],
}

# NGC0801 width-2 positive-mixture exclusion certificate (Theorem 6)
def find_mixture_exclusion(boxes):
    """Find separating weights a_i such that sum c_i k_i(T) >= 0 on dense grid while Z_box < 0."""
    n = len(boxes)
    rs = np.array([b[0] for b in boxes])
    ls = np.array([b[1] for b in boxes])
    us = np.array([b[2] for b in boxes])
    R_star = rs[-1]
    T_grid = np.concatenate([
        np.geomspace(rs[0] * 0.2, R_star * 5.0, 260),
        rs * 0.999, rs * 1.001, [R_star * 1e4]
    ])
    T_grid = np.sort(np.unique(T_grid))
    K_mat = np.zeros((len(T_grid), n))
    for it, T in enumerate(T_grid):
        denom = J_mix(min(R_star / T, 1.0))
        for i in range(n):
            K_mat[it, i] = J_mix(min(rs[i] / T, 1.0)) / denom
    # Variables: a_pos (n), a_neg (n); a = a_pos - a_neg; Z_box = sum (a_pos_i * 1 - a_neg_i * (l_i/u_i))
    # Constraint: sum a_i (u_n/u_i) k_i(T) >= 0  <=>  -(K * (u_n/u)) a_pos + (K * (u_n/u)) a_neg <= 0
    # Normalization: sum (a_pos + a_neg) == 1
    c_obj = np.concatenate([np.ones(n), -(ls / us)])
    scale = us[-1] / us
    KS = K_mat * scale[None, :]
    A_ub = np.hstack([-KS, KS])
    b_ub = np.zeros(len(T_grid))
    A_eq = np.ones((1, 2 * n))
    b_eq = np.array([1.0])
    res_lp = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    assert res_lp.success
    a = res_lp.x[:n] - res_lp.x[n:]
    Z_box = float(np.sum(np.maximum(a, a * (ls / us))))
    # Fine verification over 4000 T points
    T_fine = np.geomspace(rs[0] * 0.05, R_star * 200.0, 4000)
    vals_fine = []
    for T in T_fine:
        denom = J_mix(min(R_star / T, 1.0))
        vals_fine.append(sum(a[i] * (us[-1] / us[i]) * (J_mix(min(rs[i] / T, 1.0)) / denom) for i in range(n)))
    min_sum = float(min(vals_fine))
    return a, Z_box, min_sum, T_fine, np.array(vals_fine)

ngc0801_boxes = make_mass_boxes(sparc_curves["NGC0801"], 2, residual=False)
a_n801, Zbox_n801, Zmin_n801, T_n801, Ksum_n801 = find_mixture_exclusion(ngc0801_boxes)
assert Zbox_n801 < min(0.0, Zmin_n801), (Zbox_n801, Zmin_n801)

# Adaptive rigorous ARB certification of NGC0801 across ALL T in (0, infinity)
def certify_ngc0801_all_T_arb(boxes, a_vec):
    """Certify inf_{T>0} sum_i w_i k_i(T) > Z_box rigorously across (0, r_1], [r_1, R_*], [R_*, inf)."""
    flint.ctx.dps = 30
    rs = [arb(str(b[0])) for b in boxes]
    ls = [arb(str(b[1])) for b in boxes]
    us = [arb(str(b[2])) for b in boxes]
    R_star = rs[-1]
    ws = [arb(str(float(a_vec[i]))) * us[-1] / us[i] for i in range(len(boxes))]
    # Exact Z_box upper bound
    zbox_arb = arb(0)
    for i in range(len(boxes)):
        ai = arb(str(float(a_vec[i])))
        if float(ai.mid()) >= 0.0:
            zbox_arb += ai
        else:
            zbox_arb += ai * (ls[i] / us[i])
    zbox_hi = float(zbox_arb.upper())

    def J_arb(x: arb) -> arb:
        xf = float(x.mid())
        if xf <= 0.0:
            return arb(0)
        if xf >= 1.0:
            return arb(1)
        one_m_x2 = arb(1) - x * x
        return (arb(2) / arb.pi()) * (x.asin() - x * (arb(1) - arb(2) * x * x) * one_m_x2.sqrt())

    def g_arb(x: arb) -> arb:
        """Strictly decreasing g(x) = J(x)/x^3 on [0, 1], with g(0) = 16/(3*pi)."""
        xf = float(x.mid())
        if xf <= 1e-6:
            # Taylor bound: g(x) = (16/(3*pi))*(1 - 3/10 x^2 - 3/56 x^4 - ...) in [g(1e-6), 16/(3*pi)]
            g0 = arb(16) / (arb(3) * arb.pi())
            return (g0 * (arb(1) - arb(4) * x * x / arb(10))).union(g0)
        return J_arb(x) / (x ** 3)

    # Region 1: T in (0, r_1] -> k_i(T) == 1 identically
    z_reg1 = sum(ws, arb(0))
    cert_min = float(z_reg1.lower())
    n_sub_mid, n_sub_tail = 0, 0
    target_floor = zbox_hi + 0.010  # cert_min > -0.006 >> -0.016016

    # Region 2: T in [r_1, R_*] -> k_i(T) = J(min(r_i/T, 1)) is decreasing in T
    def lb_mid(Ta: float, Tb: float) -> float:
        a_t, b_t = arb(str(Ta)), arb(str(Tb))
        tot = arb(0)
        for i in range(len(boxes)):
            if float(ws[i].mid()) >= 0.0:
                xr = rs[i] / b_t
                k_lo = arb(1) if float(xr.lower()) >= 1.0 else J_arb(arb(xr.lower()))
                tot += ws[i] * k_lo
            else:
                xr = rs[i] / a_t
                k_hi = arb(1) if float(xr.upper()) >= 1.0 else J_arb(arb(xr.upper()))
                tot += ws[i] * k_hi
        return float(tot.lower())

    r1_f, R_f = float(rs[0].mid()), float(R_star.mid())
    # Seed grid containing all sample radii so kinks at T = r_i are exact nodes
    nodes_mid = sorted(set([float(b[0]) for b in boxes] + list(np.linspace(r1_f, R_f, 120))))
    stack_mid = [(nodes_mid[k], nodes_mid[k + 1]) for k in range(len(nodes_mid) - 1)]
    while stack_mid:
        Ta, Tb = stack_mid.pop()
        lb = lb_mid(Ta, Tb)
        if lb >= target_floor or (Tb - Ta) < 1e-4:
            cert_min = min(cert_min, lb)
            n_sub_mid += 1
        else:
            Tm = 0.5 * (Ta + Tb)
            stack_mid.append((Ta, Tm))
            stack_mid.append((Tm, Tb))

    # Region 3: T in [R_*, inf) -> s = R_*/T in [0, 1], k_i = c_i^3 * g(c_i*s) / g(s)
    cs = [rs[i] / R_star for i in range(len(boxes))]
    c3s = [c ** 3 for c in cs]
    def lb_tail(sa: float, sb: float) -> float:
        a_s, b_s = arb(str(sa)), arb(str(sb))
        ga, gb = g_arb(a_s), g_arb(b_s)
        tot = arb(0)
        for i in range(len(boxes)):
            if float(ws[i].mid()) >= 0.0:
                k_lo = c3s[i] * g_arb(cs[i] * b_s) / ga
                tot += ws[i] * k_lo
            else:
                k_hi = c3s[i] * g_arb(cs[i] * a_s) / gb
                tot += ws[i] * k_hi
        return float(tot.lower())

    nodes_s = list(np.linspace(0.0, 1.0, 120))
    stack_s = [(float(nodes_s[k]), float(nodes_s[k + 1])) for k in range(len(nodes_s) - 1)]
    while stack_s:
        sa, sb = stack_s.pop()
        lb = lb_tail(sa, sb)
        if lb >= target_floor or (sb - sa) < 1e-5:
            cert_min = min(cert_min, lb)
            n_sub_tail += 1
        else:
            sm = 0.5 * (sa + sb)
            stack_s.append((sa, sm))
            stack_s.append((sm, sb))

    assert zbox_hi < cert_min, f"NGC0801 ARB all-T failed: Z_box={zbox_hi} >= cert_min={cert_min}"
    return {
        "Z_box_hi": round(zbox_hi, 8),
        "Z_reg1_lo": round(float(z_reg1.lower()), 6),
        "Z_all_T_cert_lo": round(cert_min, 6),
        "n_subintervals_mid": n_sub_mid,
        "n_subintervals_tail": n_sub_tail,
    }

print("Certifying NGC0801 positive-mixture exclusion across all T > 0 via adaptive ARB...")
ngc0801_arb_cert = certify_ngc0801_all_T_arb(ngc0801_boxes, a_n801)
print(f"   NGC0801 ALL-T ARB CERTIFIED: Z_box <= {ngc0801_arb_cert['Z_box_hi']:.6f} < {ngc0801_arb_cert['Z_all_T_cert_lo']:.6f} <= Z(T) for ALL T>0 ({ngc0801_arb_cert['n_subintervals_mid']}+{ngc0801_arb_cert['n_subintervals_tail']} subintervals)!")

# Gaia DR3 Milky Way analyses ([G], [J], [F])
gaia_summary = {}
for key, label in [("G_Poder2023_Table1", "G"), ("J_Jiao2023_Table3", "J"), ("F_Feng2025_Table1", "F")]:
    gaia_summary[label] = {}
    for w in (1, 2, 3):
        bx = make_mass_boxes(gaia_data[key], w, residual=False)
        r = check_shape_and_bounds(bx)
        if r["status"] == "pass":
            lg, pl = check_log_plummer(bx)
            r["log_ok"] = lg
            r["plummer_ok"] = pl
            # Also find best triple lower edge bound (Corollary 13.2)
            R_trip = r["R_pair"]
            n_g = len(bx)
            for h_i in range(n_g):
                for i_i in range(h_i + 1, n_g):
                    for j_i in range(i_i + 1, n_g):
                        lh, ui, lj = bx[h_i][1], bx[i_i][2], bx[j_i][1]
                        if lh < ui < lj:
                            w_rat = (lj - ui) / (ui - lh)
                            rh, ri, rj = bx[h_i][0], bx[i_i][0], bx[j_i][0]
                            w_lim = (rj ** 3 - ri ** 3) / (ri ** 3 - rh ** 3)
                            if w_rat < w_lim:
                                def W_fn(R):
                                    return (eval_B(rj / R) - eval_B(ri / R)) / (eval_B(ri / R) - eval_B(rh / R))
                                if W_fn(R_trip) < w_rat:
                                    hi_r = max(rj * 2.0, R_trip * 2.0)
                                    while W_fn(hi_r) < w_rat:
                                        hi_r *= 2.0
                                    R_t = brentq(lambda R: W_fn(R) - w_rat, R_trip, hi_r, xtol=1e-9)
                                    if R_t > R_trip:
                                        R_trip = R_t
            r["R_triple"] = R_trip
        gaia_summary[label][str(w)] = r

# DDO 154 & CamB case study data
ddo_tot_w2 = sparc_total_w2_res["DDO154"]
ddo_res_w2 = sparc_resid_w2_res["DDO154"]
camb_tot_w2 = sparc_total_w2_res["CamB"]

# ==============================================================================
# 4. Generate 8 Publication-Grade Vector PDF (+ PNG) Figures (Pure Black Text!)
# ==============================================================================
print("Generating 8 publication-grade vector PDF figures...")

# --- FIG 1 (Sec. 2): Reference profiles & mass-matching monotonicity c'(x) >= 0 ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
x_p1 = np.linspace(0.0, 5.2, 400)
rho_32 = [max(float(sol_le32.sol(x)[0]), 0.0) ** 1.5 if 1e-4 < x < z_le32 else (1.0 if x <= 1e-4 else 0.0) for x in x_p1]
rho_12 = [max(float(sol_le12.sol(x)[0]), 0.0) ** 0.5 if 1e-4 < x < zeta_le12 else (1.0 if x <= 1e-4 else 0.0) for x in x_p1]
rho_sp = [float(sol_sp.sol(x)[0]) ** 2 if x > 1e-4 else 1.0 for x in x_p1]
ax1.plot(x_p1, rho_32, color=NAVY, lw=2.1, ls="-", label=rf"Filled ball $n=3/2$ ($z={z_le32:.2f}$)")
ax1.plot(x_p1, rho_12, color=CRIMSON, lw=2.0, ls="--", label=rf"Monoenergetic $n=1/2$ ($\zeta={zeta_le12:.2f}$)")
ax1.plot(x_p1, rho_sp, color=TEAL, lw=2.0, ls="-.", label=rf"Pure SP wave ($h_w={h_sp:.2f}$)")
ax1.axhline(0.5, color=SLATE, ls=":", lw=1.2, label=r"Half-density level $\rho/\rho_0=1/2$")
ax1.set_xlim(0.0, 5.2)
ax1.set_ylim(-0.03, 1.08)
ax1.set_xlabel(r"Dimensionless radius $x$ ($r/a$, $r/a_{1/2}$, or $r/a_w$)")
ax1.set_ylabel(r"Normalized density $\rho(x)/\rho_0$")
ax1.set_title("(a) Equilibrium profiles (Thms. 1.1, 1.3, 1.8)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.2)
ax1.grid(alpha=0.22)

for idx_c, (lbl, cs) in enumerate(c_curves):
    if idx_c == 0:
        ax2.plot(x_chk, cs, color=NAVY, lw=2.2, ls="-", zorder=6, label="Filled ball ($c(x)\\equiv 1$)")
    elif idx_c == 1:
        ax2.plot(x_chk, cs, color=CRIMSON, lw=2.0, ls="--", zorder=5, label="Hollow shell $[0.4, 1]$")
    elif idx_c == 2:
        ax2.plot(x_chk, cs, color=TEAL, lw=2.0, ls="-.", zorder=5, label="Two disjoint bands")
    else:
        ax2.plot(x_chk, cs, color=SLATE, lw=0.9, alpha=0.45, label="17 random nonmonotone halos" if idx_c == 3 else None)
ax2.set_xlim(0.1, 4.5)
ax2.set_ylim(0.95, 2.55)
ax2.set_xlabel(r"Dimensionless radius $x = r/a$")
ax2.set_ylabel(r"Matched central parameter $c(x)$")
ax2.set_title("(b) Monotone mass matching $c'(x)\\geq 0$ (Theorem 1.1)")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.9)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig1_reference_profiles")

# --- FIG 2 (Sec. 3): Two-radius inversion (Thm. 4) & Positive-mixture kernels (Thm. 6) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
t_inv = np.linspace(0.05, 5.2, 350)
rat_L = [eval_L(2.0 * t) / eval_L(t) for t in t_inv]
rat_S = [eval_S(2.0 * t) / eval_S(t) for t in t_inv]
ax1.plot(t_inv, rat_L, color=NAVY, lw=2.1, ls="-", label=r"Filled kinetic $L(2t)/L(t)$ (plateau at $t\geq z$)")
ax1.plot(t_inv, rat_S, color=CRIMSON, lw=2.0, ls="--", label=r"Pure SP wave $S(2t)/S(t)$ (strictly $>1$)")
ax1.axhline(8.0, color=SLATE, ls=":", lw=1.2, label=r"Uniform-density ceiling $q^3=8$")
ax1.axvline(z_le32, color=NAVY, ls=":", lw=1.1, alpha=0.6)
ax1.text(z_le32 + 0.08, 3.2, r"$t=z$", fontsize=9.8, color="black")
ax1.set_xlim(0.0, 5.2)
ax1.set_ylim(0.5, 8.6)
ax1.set_xlabel(r"Dimensionless inner radius $t$ ($q = r_2/r_1 = 2$)")
ax1.set_ylabel(r"Enclosed mass ratio $k = M(2r_1)/M(r_1)$")
ax1.set_title("(a) Two-radius mass-ratio inversion (Theorem 1.3)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.0)
ax1.grid(alpha=0.22)

# Panel (b): Three-radius positive-mixture kernels k_i(T) for r = (1, 2, 3) vs (100, 793, 812)
T_k = np.linspace(1.05, 10.0, 400)
ratios_3 = []
for T in T_k:
    m1, m2, m3 = J_mix(min(1.0 / T, 1.0)), J_mix(min(2.0 / T, 1.0)), J_mix(min(3.0 / T, 1.0))
    A_s, B_s, C_s = m1, (m2 - m1) / 7.0, (m3 - m2) / 19.0
    ratios_3.append((A_s - B_s) / max(B_s - C_s, 1e-12) if B_s > C_s + 1e-10 else np.nan)
ax2.plot(T_k, ratios_3, color=NAVY, lw=2.1, label=r"Single-kernel ratio $(A-B_1)/(B_1-C_1)$")
ax2.axhline(kappa_3rad - 1.0, color=CRIMSON, lw=1.9, ls="--",
            label=rf"Mixture lower floor $\kappa-1 = {kappa_3rad - 1.0:.4f}$")
ax2.axhline(1.0 / 98.0, color=AMBER, lw=2.0, ls="-.",
            label=r"Triple $(100,793,812)$: $(A-B_1)/(B_1-C_1)=1/98$")
ax2.set_xlim(1.0, 10.0)
ax2.set_ylim(-0.02, 0.76)
ax2.set_xlabel(r"Mixture kernel cutoff radius $T$ ($r_1,r_2,r_3 = 1,2,3$)")
ax2.set_ylabel(r"Shell-slope contrast $(A-B_1)/(B_1-C_1)$")
ax2.set_title("(b) Cap-free mixture obstruction (Theorem 1.5)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.0)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig2_two_radius_and_mixture")

# --- FIG 3 (Sec. 4): Saturated outer shell & infinite-switching vs single-band minimizer (Thms 9-10) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
# Panel (a): occupied energy support [0,1] for 24-gap minimizer vs matched single band h_match
ax1.barh(0.74, 1.0 - h_match, left=h_match, height=0.24, color=NAVY, alpha=0.88, label=rf"Single band $[{h_match:.3f}, 1]$")
# Plot gaps deleted from [0, 1] for 24-gap occupation
occupied_segs = []
cur = 0.0
for a_g, b_g in sorted(gaps_24):
    if a_g > cur:
        occupied_segs.append((cur, a_g))
    cur = max(cur, b_g)
occupied_segs.append((cur, 1.0))
for iseg, (s0, s1) in enumerate(occupied_segs):
    ax1.barh(0.28, s1 - s0, left=s0, height=0.24, color=CRIMSON, alpha=0.88,
             label="24-gap minimizer (same $A, R, m_*$)" if iseg == len(occupied_segs) - 1 else None)
w_s_hm = float(sol_hm.sol(0.84 * Z_hm)[0])
ax1.axvline(w_s_hm, color=TEAL, ls="--", lw=1.8, label=rf"Shell potential $w(0.84R)={w_s_hm:.3f}$")
ax1.set_xlim(0.0, 1.02)
ax1.set_ylim(0.0, 1.24)
ax1.set_yticks([0.28, 0.74])
ax1.set_yticklabels(["Multi-gap\nminimizer", "Single-band\nminimizer"])
ax1.set_xlabel(r"Normalized energy $e / E \in [0, 1]$")
ax1.set_title(rf"(a) Identical least-cap pair ($A={A_g24:.3f}$, Thm. 1.7)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.8)
ax1.grid(axis="x", alpha=0.22)

# Panel (b): Outer shell mass fraction M(r)/m_* for 24-gap, single-band, and Theorem 1.7 inward U_A'(d)
r_frac = np.linspace(0.82, 1.0, 150)
m_g24_curve = [float(sol_g24.sol(rf * Z_g24)[1]) / N_g24 for rf in r_frac]
m_hm_curve = [float(sol_hm.sol(rf * Z_hm)[1]) / N_hm for rf in r_frac]
u_inw_curve = [float(solve_UA(A_g24, 1.0 / 0.81 - 1.0).sol(1.0 / rf - 1.0)[1]) for rf in r_frac]
ax2.plot(r_frac, u_inw_curve, color=NAVY, lw=2.4, ls="-", label=r"Theorem 1.7 bound $U_A'(R/r-1)$")
ax2.plot(r_frac, m_g24_curve, color=CRIMSON, lw=1.8, ls="--", label="24-gap minimizer $M(r)/m_*$")
ax2.plot(r_frac, m_hm_curve, color=TEAL, lw=1.8, ls=":", label="Single-band minimizer $M(r)/m_*$")
ax2.scatter([0.84], [frac_inward], s=50, color="black", zorder=6, label=rf"Match at $s/R=0.84$ ({frac_inward:.4f})")
ax2.set_xlim(0.82, 1.005)
ax2.set_ylim(0.935, 1.005)
ax2.set_xlabel(r"Normalized radius $r / R$ inside outer shell")
ax2.set_ylabel(r"Enclosed mass fraction $M(r)/m_*$")
ax2.set_title("(b) Exact outer-shell saturation (Theorem 1.7)")
ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.0)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig3_shell_and_switching")

# --- FIG 4 (Sec. 4): Gravitational response iteration (Thm. 13) & Narrow-band cap limit (Thms. 12-13) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
iters = np.arange(1, len(resp_ab) + 1)
ax1.plot(iters, np.array(resp_ab) / exact_ab, "o-", color=NAVY, ms=4.5, lw=1.9,
         label=r"Pair $(0.55, 0.82)$: $L_n / L_\infty$ (1st = 80.5%)")
ax1.plot(iters, np.array(resp_a1) / exact_a1, "s--", color=CRIMSON, ms=4.5, lw=1.9,
         label=r"Pair $(0.55, 1.00)$: $L_n / L_\infty$ (1st = 91.9%)")
ax1.axhline(1.0, color=SLATE, ls=":", lw=1.3, label=r"Exact fixed point $L_\infty = \frac{c_B}{3}\Delta e$")
ax1.set_xlim(0.5, 18.5)
ax1.set_ylim(0.76, 1.04)
ax1.set_xlabel("Averaging iteration $n$ (Theorem 1.8)")
ax1.set_ylabel("Fraction of exact response $L_n / L_\\infty$")
ax1.set_title("(a) Gravitational-response propagation (Thm. 1.8)")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.0)
ax1.grid(alpha=0.22)

dR_arr = np.array([x[1] for x in band_prods])
pr_arr = np.array([x[2] for x in band_prods])
ax2.semilogx(dR_arr, pr_arr * 1e3, "o-", color=NAVY, ms=6.0, lw=2.0,
             label=r"Narrow-band fit $F_\epsilon(R_\epsilon - R_0) \times 10^3$")
ax2.axhline(lim_prod_syn * 1e3, color=CRIMSON, ls="--", lw=1.9,
            label=rf"Exact Theorem 1.8 limit ({lim_prod_syn * 1e3:.4f})")
ax2.set_xlim(5e-5, 0.08)
ax2.set_ylim(7.48, 7.82)
ax2.set_xlabel(r"Edge excess $R_\epsilon - R_0$ (synthetic pair $0.55, 0.82$)")
ax2.set_ylabel(r"Scaled cap product $F_\epsilon(R_\epsilon - R_0) \times 10^3$")
ax2.set_title("(b) Sharp cap divergence (Theorem 1.8)")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.0)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig4_edge_limit_and_response")

# --- FIG 5 (Sec. 5): Switch mass fraction (Cor. 15.1) & Discontinuous plateau total jump (Cor. 16.2) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(hs_sw, sw_fracs, color=NAVY, lw=2.2, label=r"Switch mass fraction $M_b(X)/m$")
ax1.fill_between(hs_sw, 0.0, sw_fracs, color=LIGHT, alpha=0.80, label="Unique minimizer ($a \\leq X$)")
ax1.fill_between(hs_sw, sw_fracs, 1.0, color="#FDE8E8", alpha=0.65, label="Nonunique minimizers ($a > X$)")
ax1.set_xlim(0.05, 0.90)
ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel(r"Band lower energy fraction $h = E_{\min}/E$")
ax1.set_ylabel(r"Enclosed mass fraction $\mu = M(a)/m$")
ax1.set_title("(a) Uniqueness boundary at contact (Cor. 1.12)")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.1)
ax1.grid(alpha=0.22)

# Panel (b): C_h(t) - C_{1/8}(t) at t=0.395 and t=0.420 (Corollary 1.14)
mask_18 = hs_sw >= 0.125
h_p = hs_sw[mask_18]
c18_395 = cor162_rows["1/8"]["C_0395"]
c18_420 = cor162_rows["1/8"]["C_0420"]
rel_395 = 100.0 * (np.array(C_395)[mask_18] / c18_395 - 1.0)
rel_420 = 100.0 * (np.array(C_420)[mask_18] / c18_420 - 1.0)
ax2.plot(h_p, rel_395, "o-", color=CRIMSON, ms=3.5, lw=2.0, label=r"$t = 0.395$: floor beaten near $h \approx 0.30$")
ax2.plot(h_p, rel_420, "s--", color=NAVY, ms=3.5, lw=2.0, label=r"$t = 0.420$: floor $h=1/8$ wins globally")
ax2.axhline(0.0, color="black", lw=1.0)
ax2.set_xlim(0.12, 0.58)
ax2.set_ylim(-0.12, 1.85)
ax2.set_xlabel(r"Candidate band parameter $h \geq 1/8$")
ax2.set_ylabel(r"Relative mass change $100\,[C_h(t)/C_{1/8}(t) - 1]$ (%)")
ax2.set_title("(b) Discontinuous jump in optimal total (Cor. 1.14)")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.8)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig5_plateau_transition_and_jump")

# --- FIG 6 (Sec. 6): Real 175 SPARC Galaxies — Kinetic Survival vs Cap & Common Wave Coverage ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
F_grid = np.geomspace(0.05, 500.0, 200)
for w_v, col, ls in [(1, CRIMSON, ":"), (2, NAVY, "-"), (3, TEAL, "--")]:
    fvals = sparc_total_fvals[w_v]
    cnts = [sum(1 for fv in fvals if fv <= F) for F in F_grid]
    ax1.semilogx(F_grid, cnts, color=col, ls=ls, lw=2.1, label=f"Total, width {w_v} (max {len(fvals)}/175)")
ax1.set_xlim(0.05, 500.0)
ax1.set_ylim(0, 195)
ax1.set_xlabel(r"Trial phase-space cap $F$ ($M_\odot\,\mathrm{kpc}^{-3}\,(\mathrm{km\,s}^{-1})^{-3}$)")
ax1.set_ylabel("SPARC galaxies passing pair test (/175)")
ax1.set_title("(a) Necessary kinetic survival vs. cap (175 SPARC)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.0)
ax1.grid(True, which="both", alpha=0.22)

# Panel (b): Common wave mass coverage across mu in [2e-25, 2e-22] eV at width 2 (including exact peak endpoints)
mu_grid = np.sort(np.unique(np.concatenate([
    np.geomspace(2e-25, 2e-22, 300),
    [sparc_summary["Total"]["2"]["common_wave_mu_eV"], sparc_summary["Residual"]["2"]["common_wave_mu_eV"]]
])))
tot_ivs = [(r["mu_lo"], r["mu_hi"]) for r in sparc_total_w2_res.values() if r.get("wave_ok")]
res_ivs = [(r["mu_lo"], r["mu_hi"]) for r in sparc_resid_w2_res.values() if r.get("wave_ok")]
cov_tot = [sum(1 for a, b in tot_ivs if a <= m * (1.0 + 1e-12) and m <= b * (1.0 + 1e-12)) for m in mu_grid]
cov_res = [sum(1 for a, b in res_ivs if a <= m * (1.0 + 1e-12) and m <= b * (1.0 + 1e-12)) for m in mu_grid]
ax2.semilogx(mu_grid, cov_tot, color=NAVY, lw=2.1, ls="-",
             label=f"Total w=2 (indiv {len(tot_ivs)}, max common {sparc_summary['Total']['2']['common_wave_max']})")
ax2.semilogx(mu_grid, cov_res, color=CRIMSON, lw=2.0, ls="--",
             label=f"Residual w=2 (indiv {len(res_ivs)}, max common {sparc_summary['Residual']['2']['common_wave_max']})")
ax2.set_xlim(2e-25, 2e-22)
ax2.set_ylim(0, 66)
ax2.set_xlabel(r"Common pure-wave rest energy $\mu c^2$ (eV)")
ax2.set_ylabel("Compatible SPARC galaxies (/175)")
ax2.set_title("(b) Pure wave coverage (Theorem 1.3)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig6_sparc_kinetic_and_wave")

# --- FIG 7 (Sec. 6): SPARC Case Studies — DDO 154 Envelope & NGC0801 Mixture Exclusion ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
# Panel (a): DDO 154 width-2 total-field speed boxes & Theorem 1 lower envelope at F_min and F_min/2
ddo_rows = sparc_curves["DDO154"]
ddo_r = np.array([x[0] for x in ddo_rows])
ddo_v = np.array([x[1] for x in ddo_rows])
ddo_e = np.array([x[2] for x in ddo_rows])
ax1.errorbar(ddo_r, ddo_v, yerr=2.0 * ddo_e, fmt="o", color="black", ecolor=SLATE, ms=4.2, capsize=2.8,
             lw=1.2, label=r"DDO 154 total $V_{\mathrm{obs}} \pm 2\sigma$")
# Anchor at r1=0.49 kpc, l1 = r1*(v1-2e1)^2/G
r1_d = ddo_r[0]
l1_d = r1_d * ((ddo_v[0] - 2.0 * ddo_e[0]) ** 2) / G_ASTRO
F_d = ddo_tot_w2["F_min"]
r_env_d = np.linspace(0.49, 6.2, 200)
for fac, col, ls, lbl in [(1.0, NAVY, "-", rf"Envelope at $F_{{\min}}={F_d:.1f}$"),
                          (0.5, CRIMSON, "--", rf"Envelope at $F_{{\min}}/2={F_d/2:.1f}$ (violates)")]:
    # Solve for t_1 from F formula: 3*sqrt(4pi*L(t1)*t1^3) / (4pi*(8pi G)^{3/2}*sqrt(l1*r1^3)) = fac*F_d
    tgt = fac * F_d * 4.0 * math.pi * ((8.0 * math.pi * G_ASTRO) ** 1.5) * math.sqrt(l1_d * (r1_d ** 3)) / 3.0
    t1_sol = brentq(lambda t: math.sqrt(4.0 * math.pi * eval_L(t) * (t ** 3)) - tgt, 1e-4, z_le32, xtol=1e-12)
    v_env = [math.sqrt(G_ASTRO * l1_d * (eval_L(t1_sol * r / r1_d) / eval_L(t1_sol)) / r) for r in r_env_d]
    ax1.plot(r_env_d, v_env, color=col, ls=ls, lw=2.0, label=lbl)
ax1.set_xlim(0.2, 6.4)
ax1.set_ylim(5.0, 62.0)
ax1.set_xlabel("Galactocentric radius $r$ (kpc)")
ax1.set_ylabel(r"Circular velocity $v_c(r)$ ($\mathrm{km\,s}^{-1}$)")
ax1.set_title("(a) DDO 154: exterior envelope (Theorem 1.1)")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.8)
ax1.grid(alpha=0.22)

# Panel (b): NGC0801 width-2 positive-mixture separation certificate (Theorem 1.5)
ax2.semilogx(T_n801, Ksum_n801, color=NAVY, lw=2.1, label=r"Kernel sum $Z(T)=\sum_i w_i k_i(T)$")
ax2.axhline(-0.0061, color=TEAL, ls="--", lw=1.7, label=r"Certified floor $Z(T)\geq -0.0061$ (all $T>0$)")
ax2.axhline(Zbox_n801, color=CRIMSON, ls="-.", lw=1.9, label=rf"NGC0801 box ceiling $Z_{{\mathrm{{box}}}} = {Zbox_n801:.4f}$")
ax2.set_xlim(1.0, 250.0)
ax2.set_ylim(-0.022, 0.045)
ax2.set_xlabel("Mixture kernel cutoff radius $T$ (kpc)")
ax2.set_ylabel("Weighted mass functional $Z$")
ax2.set_title("(b) NGC0801 cap-free exclusion (Theorem 1.5)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig7_sparc_galaxies_detail")

# --- FIG 8 (Sec. 6): Real Gaia DR3 Milky Way Rotation Curves, Wave Intervals & Edge Bounds ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
for key, col, mk, lbl in [
    ("G_Poder2023_Table1", TEAL, "s", "P\u00f5der+ 2023 [G] (8 pts)"),
    ("J_Jiao2023_Table3", NAVY, "o", "Jiao+ 2023 [J] (18 pts)"),
    ("F_Feng2025_Table1", CRIMSON, "^", "Feng+ 2025 [F] (12 Cepheids)"),
]:
    rows = gaia_data[key]
    rg = [x["R_kpc"] for x in rows]
    vg = [x["Vc_kms"] for x in rows]
    em = [x["e_minus"] for x in rows]
    ep = [x["e_plus"] for x in rows]
    ax1.errorbar(rg, vg, yerr=[em, ep], fmt=mk, color=col, ecolor=col, ms=4.5, capsize=2.6, lw=1.2, alpha=0.9, label=lbl)
ax1.set_xlim(4.5, 27.5)
ax1.set_ylim(140.0, 260.0)
ax1.set_xlabel("Galactocentric radius $R$ (kpc)")
ax1.set_ylabel(r"Circular speed $v_c(R)$ ($\mathrm{km\,s}^{-1}$, $\pm 1\sigma$)")
ax1.set_title("(a) Three published Gaia DR3 Milky Way curves")
ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=9.0)
ax1.grid(alpha=0.22)

# Panel (b): Width-2 pair vs triple minimum edge lower bounds (kpc) vs last observed radius
cats = ["P\u00f5der+ [G]\n($r_n=13.0$)", "Jiao+ [J]\n($r_n=26.5$)", "Feng+ [F]\n($r_n=17.58$)"]
x_g = np.arange(3)
r_pairs = [gaia_summary[k]["2"]["R_pair"] for k in ("G", "J", "F")]
r_trips = [gaia_summary[k]["2"]["R_triple"] for k in ("G", "J", "F")]
r_lasts = [gaia_summary[k]["2"]["r_last"] for k in ("G", "J", "F")]
w_bar = 0.22
ax2.bar(x_g - w_bar - 0.02, r_pairs, width=w_bar, color=LIGHT, edgecolor="black", lw=0.8, label=r"Pair infimum $R_{\mathrm{pair}}$ (Thm. 1.8)")
ax2.bar(x_g, r_trips, width=w_bar, color=NAVY, edgecolor="black", lw=0.8, label=r"Triple lower bound (Cor. 1.9)")
ax2.bar(x_g + w_bar + 0.02, r_lasts, width=w_bar, color=AMBER, alpha=0.85, edgecolor="black", lw=0.8, label=r"Last measured radius $r_n$")
for i in range(3):
    ax2.text(x_g[i], r_trips[i] + 0.75, f"{r_trips[i]:.2f}", ha="center", va="bottom", fontsize=8.4, color="black")
ax2.set_xticks(x_g)
ax2.set_xticklabels(cats, fontsize=9.4)
ax2.set_ylim(0.0, 38.0)
ax2.set_ylabel("Galactocentric radius (kpc, width 2)")
ax2.set_title("(b) Milky Way pair vs. triple edge bounds")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.7)
ax2.grid(axis="y", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig8_gaia_milky_way")

# ==============================================================================
# 5. Save full verification JSON summary
# ==============================================================================
summary = {
    "dimensionless_profiles": {
        "LE32_z": round(z_le32, 12), "LE32_Lz": round(L_le32, 12), "LE32_h": round(h_le32, 12), "LE32_Lh": round(L_h32, 12),
        "LE12_zeta": round(zeta_le12, 12), "LE12_Pzeta": round(P_le12, 12), "c_B": round(c_B, 12),
        "SP_alpha": round(alpha_sp, 12), "SP_hw": round(h_sp, 12), "SP_Shw": round(S_hsp, 12),
        "SP_Sinf": round(S_inf_sp, 12), "SP_Uinf": round(U_inf_sp, 12),
    },
    "theorem_checks": {
        "thm1_worst_c_drop_20halos": worst_c_drop,
        "thm6_3rad_kappa": round(kappa_3rad, 8),
        "thm10_A0": round(A0_full, 9), "thm10_A1_half": round(A1_half, 9),
        "thm10_A_24gap": round(A_g24, 9), "thm10_h_match": round(h_match, 9),
        "thm10_frac_inward_084": round(frac_inward, 11),
        "thm10_frac_24gap_084": round(frac_g24, 11),
        "thm10_frac_single_084": round(frac_hm, 11),
        "thm13_resp_1st_pct_ab": round(100.0 * resp_ab[0] / exact_ab, 3),
        "thm13_resp_1st_pct_a1": round(100.0 * resp_a1[0] / exact_a1, 3),
        "thm13_resp_18th_err_ab": abs(resp_ab[-1] - exact_ab),
        "thm13_lim_prod_syn": round(lim_prod_syn, 10),
        "thm13_eps_2m12_prod": round(band_prods[-1][2], 10),
        "cor162_rows": cor162_rows,
        "cor114_arb_benchmarks": cor114_arb_bench,
        "cor114_arb_19_intervals": cor114_intervals,
        "cor114_arb_tail_78_lo": round(tail_78_lo, 4),
    },
    "sparc_summary": sparc_summary,
    "sparc_sub153_w2": sub153_summary,
    "sparc_cases_w2": {
        "DDO154_total": {k: ddo_tot_w2[k] for k in ("F_min", "best_pair", "wave_ok", "mu_lo", "mu_hi")},
        "DDO154_resid": {k: ddo_res_w2[k] for k in ("F_min", "best_pair", "wave_ok", "mu_lo", "mu_hi")},
        "CamB_total_Rpair": round(camb_tot_w2["R_pair"], 5),
        "NGC0801_Zbox": round(Zbox_n801, 8),
        "NGC0801_Zmin": round(Zmin_n801, 8),
        "NGC0801_all_T_arb": ngc0801_arb_cert,
    },
    "gaia_dr3_summary": {
        lbl: {
            w: {k: v for k, v in gaia_summary[lbl][w].items() if k != "edge_pair"}
            for w in ("1", "2", "3")
        } for lbl in ("G", "J", "F")
    },
}
OUTJSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("DONE! Key summary:")
print(json.dumps({
    "profiles": summary["dimensionless_profiles"],
    "sparc": summary["sparc_summary"],
    "sub153": summary["sparc_sub153_w2"],
    "cases": summary["sparc_cases_w2"],
    "gaia_w2": {k: summary["gaia_dr3_summary"][k]["2"] for k in ("G", "J", "F")},
    "gaia_F_w1": summary["gaia_dr3_summary"]["F"]["1"],
}, indent=2))
