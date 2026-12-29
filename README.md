# Sharp Enclosed-Mass Bounds, Finite-Band Plateau Transitions, and Pure-Wave Inversion for Self-Gravitating Dark-Matter Halos

**Zenodo Preprint:** DOI [10.5281/zenodo.25629367](https://doi.org/10.5281/zenodo.25629367) — [Zenodo Record 25629367](https://zenodo.org/record/25629367)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; work done while in research partnership with Axia / BRAG Research Partnership)

## Overview

This repository contains the complete LaTeX source, compiled PDF, 8 vector PDF figures, independent numerical verification code, and primary observational data tables for the paper:

> **Sharp enclosed-mass bounds, finite-band plateau transitions, and pure-wave inversion for self-gravitating dark-matter halos**

We develop an unconditional enclosed-mass comparison and inverse theory for spherical stationary Vlasov--Poisson halos with arbitrary measurable energy phase density $0 \le F_* \le F$ (including optional continuous radial force multipliers $1 \le b(r) \le B$) and for isolated stationary Schr\"odinger--Poisson pure-wave ground states.

### Main Mathematical Results

1. **Monotone Mass Matching & Quantitative $2/9$ Rigidity (Theorem 1.1):** Matching the filled Lane--Emden index-$3/2$ sphere to a general halo's enclosed mass at each radius defines a nondecreasing central parameter $c(x)$, simultaneously minimizing every exterior mass and gravitational field, sharpening core bounds ($R \ge h a$, $F^2 \Sigma_0 R^5 \ge 9 h^6 / [16\pi^2 (8\pi BG)^3]$), and yielding quantitative $2/9$ filling rigidity in the local non-filled mass fraction $\eta$.
2. **Pressure Packing, Virial Identity, & Outer Dispersion Decoupling (Theorem 1.2):** Sharp packing bound $\rho/\sigma^3 \le \frac{4\pi}{3} 5^{3/2} F$ and proof that arbitrary asymptotic outer dispersion $\sigma_\infty > 0$ leaves all core infima unchanged.
3. **Pure-Wave Shape & Exact Two-Radius Inversion (Theorem 1.3):** Uniqueness and strict log-slope monotonicity of the isolated Schr\"odinger--Poisson ground state, closed-form two-radius kinetic cap $F_{\min}$ and pure-wave particle mass $\mu$, and finite-box intersection equivalence.
4. **Finite-Observation Inverse Theory, Mixture Obstruction, & Switching (Theorems 1.4--1.7):** Bounded-support finite-band $\{0,F\}$-replacement, dyadic forward-Euler grid criterion, a cap-independent positive-mixture obstruction excluding concave triples such as $(100,793,812)$, vacuum-edge preservation and plateau compactness, sharp outer-shell comparison, and an explicit infinitely switching least-cap minimizer coexisting with a single-band minimizer.
5. **Index-$1/2$ Minimal Edge, Sharp Cap Divergence, & Occupation Stability (Theorems 1.8--1.10, Corollary 1.9):** Exact index-$1/2$ minimal-edge threshold $R_0$, sharp inverse-distance divergence $(R - R_0) F_{\mathrm{edge}}(R) \to c_B / (32\pi^2\sqrt{2}\,G\sqrt{G m_0 R_0})$, unique single-band optimality at small edge excess, and sharp $\sqrt{2\eta_{\mathrm{cap}}}$ $L^1$ occupation stability.
6. **Complete Plateau Branch & Discontinuous Free-Total Jump (Theorems 1.11, 1.13; Corollaries 1.12, 1.14):** Simultaneous interior minimization by the terminal band, unique-to-nonunique transition at energy-band contact $R_c$, single radial threshold $T_{b_{\mathrm{fl}}}$, and discontinuous jump in optimal free plateau total mass ($0.395 < T_{1/8} < 0.420$).

### Direct Confrontation with Real Galactic Data

Using the official SPARC catalog (Lelli, McGaugh & Schombert 2016, 175 galaxies, 3,391 rows) and three published Gaia DR3 Milky Way rotation curves (P\~oder et al. 2023, Jiao et al. 2023, Feng et al. 2025):
- **SPARC kinetic & pure-wave sweep:** Across widths $w=1,2,3$, $156/175$, $172/175$, and $174/175$ total-mass curves pass the necessary pair test (median $F_{\min} = 11.138, 3.785, 1.841\,M_\odot\,\mathrm{kpc}^{-3}\,(\mathrm{km\,s}^{-1})^{-3}$), while pure-wave compatibility reaches only $39/175$, $75/175$, and $98/175$ individually and at most $13$, $35$, and $58$ galaxies at any single common particle mass $\mu$.
- **Exact case studies:** DDO 154 ($F_{\min} = 26.374$, total-curve pure wave excluded, baryonic-subtracted residual narrow window $[1.784, 1.801]\times 10^{-23}\,\mathrm{eV}$), NGC0801 cap-free isolated-halo exclusion ($Z_{\mathrm{box}} = -0.01602 < -0.00601 \le \inf Z$), CamB ($R_{\mathrm{pair}} = 1.51351\,\mathrm{kpc}$), and the three Gaia DR3 Milky Way curves (`[G]`, `[J]`, `[F]`).

## Repository Layout

- `tex/main.tex` — Complete self-contained LaTeX manuscript (with full linked Table of Notation at the end).
- [`tex/main.pdf`](tex/main.pdf) — Compiled manuscript PDF.
- `tex/figures/` — All 8 vector PDF figures generated directly by `code/verify_and_plot.py`:
  1. `fig1_reference_profiles.pdf` — Equilibrium density profiles and monotone mass matching $c(x)$.
  2. `fig2_two_radius_and_mixture.pdf` — Two-radius mass-ratio inversion and cap-free mixture floor.
  3. `fig3_shell_and_switching.pdf` — Identical least-cap single-band vs. 24-gap minimizers and outer-shell saturation.
  4. `fig4_edge_limit_and_response.pdf` — Gravitational-response iteration and sharp $(R_\varepsilon - R_0)F_\varepsilon$ divergence.
  5. `fig5_plateau_transition_and_jump.pdf` — Contact uniqueness boundary and discontinuous free-total jump.
  6. `fig6_sparc_kinetic_and_wave.pdf` — SPARC 175-galaxy kinetic cap survival and common pure-wave coverage.
  7. `fig7_sparc_galaxies_detail.pdf` — DDO 154 exterior velocity envelope and NGC0801 cap-free exclusion.
  8. `fig8_gaia_milky_way.pdf` — Three published Gaia DR3 Milky Way curves and pair/triple edge bounds.
- `code/verify_and_plot.py` — Independent verification script reproducing every dimensionless constant, exact ODE solve, SPARC 175-galaxy sweep, Gaia DR3 table evaluation, and all 8 figures.
- `data/SPARC_Lelli2016c.mrt`, `data/MassModels_Lelli2016c.mrt` — Official SPARC master and mass-model tables (Lelli, McGaugh & Schombert 2016).
- `data/gaia_dr3_tables.json` — Verbatim published rotation-curve tables extracted directly from P\~oder et al. (2023), Jiao et al. (2023), and Feng et al. (2025).
- `data/verification_summary.json` — Machine-readable output of `code/verify_and_plot.py`.

## Reproducibility

```bash
python code/verify_and_plot.py
cd tex
pdflatex main.tex
pdflatex main.tex
pdflatex main.tex
```

## Funding & Acknowledgements

The research presented in this paper was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation program (grant agreement No. 101041711). It was also supported by the Simons Foundation as part of the Collaboration on the Mathematical and Scientific Foundations of Deep Learning, by Convex Nexus Capital, by the Israel Science Foundation (grant number 2258/19 and ISF Grant 4101/25), and by Axia through the BRAG Research Partnership. Computational resources were provided in part by Google Cloud through its education credits program (credit 530550103). This work was carried out within the Math Brain program (`yspennstate/math-brain-public`) and the Brain framework (`yspennstate/brain-framework-public`).
