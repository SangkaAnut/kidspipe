# Scientific Specification & Pipeline Architecture

This document describes the physics, mathematical formulation, numerical methods, and software mapping of `kidspipe`, a pure-Python (`NumPy` + `SciPy` + `Numba` + `CAMB`) implementation of the KiDS cosmic-shear pipeline for KV450 ($\xi_\pm$ and COSEBIs) and KiDS-Legacy DR5 (COSEBIs).

---

## Contents

1. [Pipeline Overview & Global Conventions](#1-pipeline-overview--global-conventions)
2. [Cosmological Background & Matter Power Spectrum](#2-cosmological-background--matter-power-spectrum)
3. [Redshift Distributions, Lensing Kernels & Intrinsic Alignments](#3-redshift-distributions-lensing-kernels--intrinsic-alignments)
4. [Limber Projection & Two-Point Shear Observables](#4-limber-projection--two-point-shear-observables)
5. [Likelihood, Systematics, Priors & Inference](#5-likelihood-systematics-priors--inference)
6. [Module Map (`src/kidspipe/`)](#6-module-map-srckidspipe)

---

## 1. Pipeline Overview & Global Conventions

The forward model maps a 14-dimensional parameter vector $\boldsymbol{\theta}$ (for KV450) through three cached physical stages to a 195-point binned shear correlation vector $\boldsymbol{\mu}(\boldsymbol{\theta})$ (or a 75/300-point COSEBIs vector $E_n$) and evaluates a Gaussian log-likelihood $\ln \mathcal{L}(\boldsymbol{\theta})$:

```mermaid
flowchart LR
    P["Parameters (theta)"] --> S1["Stage 1: Background & Linear P_lin(k, z)"]
    S1 --> S2["Stage 2: Non-Linear P_nl(k, z) & High-k Extension"]
    S2 --> S3["Stage 3: n_i(z) Shifts, IA, Limber C_ell & Hankel / COSEBIs"]
    S3 --> L["Gaussian Likelihood & Priors -> ln P(theta)"]
```

### Units and Conventions

| Symbol | Meaning | Units |
|---|---|---|
| $h$ | Dimensionless Hubble parameter $H_0 / (100\,\mathrm{km\,s^{-1}\,Mpc^{-1}})$ | dimensionless |
| $k$ | Comoving wavenumber (denoted $k_h = k/h$ in power-spectrum tables) | $h\,\mathrm{Mpc}^{-1}$ |
| $P(k, z)$ | Total-matter 3D power spectrum (CDM + baryons + massive neutrinos) | $(h^{-1}\,\mathrm{Mpc})^3$ |
| $\chi(z)$ | Radial comoving distance | $h^{-1}\,\mathrm{Mpc}$ |
| $\Omega_m$ | Total matter density parameter $(\omega_b + \omega_c + \omega_\nu)/h^2$ | dimensionless |
| $s$ | Lensing prefactor $s = \frac{3}{2}\,\Omega_m\,\left(\frac{100}{c}\right)^2$, $c = 299792.458\,\mathrm{km\,s^{-1}}$ | $(h\,\mathrm{Mpc}^{-1})^2$ |
| $\ell$ | Angular multipole ($\nu = \ell + \frac{1}{2}$ in Limber evaluation) | dimensionless |
| $\theta$ | Angular separation (radians internally; arcminutes at data/I/O boundaries) | $\mathrm{rad}$ / $\mathrm{arcmin}$ |

All redshift arrays are stored in ascending order in `float64`.

---

## 2. Cosmological Background & Matter Power Spectrum

### 2.1 Background Cosmology

The baseline model is flat $\Lambda$CDM ($w = -1$, $w_a = 0$, $\Omega_K = 0$) with one massive neutrino eigenstate of total mass $\sum m_\nu = 0.06\,\mathrm{eV}$ and standard effective relativistic species ($N_{\mathrm{eff}} = 3.044$ in CAMB 1.5.8/2.x; $T_{\mathrm{CMB}} = 2.7255\,\mathrm{K}$). The dimensionless expansion rate is

$$E(z)^2 = \left(\frac{H(z)}{H_0}\right)^2 = (\Omega_c + \Omega_b)(1+z)^3 + \Omega_\nu(z) + (\Omega_\gamma + \Omega_{\nu,\mathrm{massless}})(1+z)^4 + \Omega_\Lambda,$$

where $\Omega_\nu(z)$ evolves smoothly from relativistic at high redshift to $\omega_\nu / h^2\,(1+z)^3$ at late times via the exact Fermi–Dirac phase-space integral, and $\Omega_m = (\omega_b + \omega_c + \omega_\nu)/h^2$. Radial comoving distance is

$$\chi(z) = \frac{c}{100} \int_0^z \frac{\mathrm{d}z'}{E(z')} \quad [h^{-1}\,\mathrm{Mpc}].$$

The pipeline provides both CAMB background distances (6000 uniform nodes on $z \in [0, 6]$) and a stand-alone Numba solver (`theory/background.py`) tuned to $m_\nu = 0.06\,\mathrm{eV}$.

### 2.2 Linear Matter Power Spectrum & Transfer Emulator

From the primordial scalar spectrum

$$\mathcal{P}_{\mathcal{R}}(k) = A_s \left(\frac{k}{k_p}\right)^{n_s - 1}, \qquad A_s = 10^{-10}\exp(\ln 10^{10} A_s), \qquad k_p = 0.05\,\mathrm{Mpc}^{-1},$$

the linear total-matter power spectrum is

$$P_{\mathrm{lin}}(k, z) = \frac{2\pi^2}{k^3}\,\mathcal{P}_{\mathcal{R}}(k)\,T_{\mathrm{tot}}(k, z)^2, \qquad P_h(k_h, z) = h^3\,P_{\mathrm{lin}}(k = h k_h, z).$$

CAMB runs in `mode='transfer'` (`WantCls=False`, `DoLensing=False`, reionisation off) on a 150-node redshift grid (100 uniform steps $\Delta z = 0.02$ on $[0, 2)$ and 50 nodes on $[2, 6]$) and `kmax = 20 Mpc^-1` (padded internally by CAMB to $21\,\mathrm{Mpc}^{-1}$, giving $\sim 194\text{–}197$ $k$-nodes). Because $P_{\mathrm{lin}} \propto A_s (k/k_p)^{n_s - 1}$ is exact for fixed $(\omega_c, \omega_b, h)$, transfer functions are cached on $(\omega_c, \omega_b, h)$ and rescaled analytically when $A_s$ or $n_s$ varies.

Derived clustering amplitude summaries are computed at $z = 0$ from the total-matter linear spectrum with a spherical top-hat window $W_{\mathrm{th}}(x) = 3(\sin x - x\cos x)/x^3$:

$$\sigma^2(R, z) = \int \mathrm{d}\ln k\;\frac{k^3 P_{\mathrm{lin}}(k, z)}{2\pi^2}\,W_{\mathrm{th}}^2(kR), \qquad S_8 = \sigma_8 \left(\frac{\Omega_m}{0.3}\right)^{1/2},$$

where $\sigma_8 = \sigma(8\,h^{-1}\,\mathrm{Mpc}, 0)$.

**Optional PCA Transfer Emulator (`linear_backend='emulator'`):** Emulates the linear total- and cold-matter transfer tables on a fixed $(169 \times 199)$ $(z, k)$ grid using PCA + polynomial/Gaussian-process regression over the box $\omega_c \in [0.03, 0.34]$, $\omega_b \in [0.019, 0.026]$, $h \in [0.64, 0.82]$ at $m_\nu = 0.06\,\mathrm{eV}$, with exact $A_s / n_s$ rescaling and a cubic Hermite $\sigma_8$ operator. Requests outside the training box fall back automatically to exact CAMB.

### 2.3 Non-Linear Matter Power Spectrum (HMcode) & High-$k$ Extension

- **KV450 (HMcode-2016):** Uses Mead et al. (2016) with a one-parameter baryon-feedback relation:

  $$\eta_0 = 0.98 - 0.12\,A_{\mathrm{baryon}}.$$

  The non-linear power combines two-halo and one-halo terms:

  $$P_{\mathrm{HM}}(k, z)^\alpha = P_{2\mathrm{h}}(k, z)^\alpha + P_{1\mathrm{h}}(k, z)^\alpha,$$

  where $P_{2\mathrm{h}}(k) = P_{\mathrm{lin}}(k)[1 - f\tanh^2(k\sigma_v/\sqrt{f})]$ accounts for large-scale damping and $P_{1\mathrm{h}}(k)$ integrates over the Sheth–Tormen halo mass function $g(\nu)$ and NFW profile transform $W(\nu^\eta k; R_v, c)$ with concentration $c(M, z) \propto A_{\mathrm{baryon}}$ and halo bloating $\eta = \eta_0 - 0.3\,\sigma_8(z)$. `kidspipe` implements a stand-alone deterministic Numba HMcode-2016 kernel (`theory/hmcode.py`, default) as well as CAMB's native `'mead'` backend (`pnl_backend='camb'`).
- **KiDS-Legacy DR5 (HMcode-2020 with feedback):** Uses CAMB's `mead2020_feedback` parameterised by $\log_{10}(T_{\mathrm{AGN}}/\mathrm{K})$.

Both $P_{\mathrm{lin}}$ and $P_{\mathrm{nl}}$ are extended per redshift from the last CAMB node ($k_{\max} \approx 21/h$) to $k_h = 500\,h\,\mathrm{Mpc}^{-1}$ across 199 log-uniform nodes using a log-log linear fit to the last 3 wavenumber points.

---

## 3. Redshift Distributions, Lensing Kernels & Intrinsic Alignments

### 3.1 Tomographic Redshift Distributions & Photo-$z$ Shifts

- **KV450:** Five tomographic source bins ($0.1 < z_B \le 0.3, \dots, 0.9 < z_B \le 1.2$) loaded from the DIR histograms (`data/kv450/nofz/`), shifted by half a bin width ($+0.025$) to bin centres with $(z=0, n=0)$ prepended (121 nodes on $z \in [0, 5.975]$). Photo-$z$ calibration uncertainties shift each bin additively via linear interpolation and renormalisation:

  $$n'_i(z) = \frac{n_i(z - \Delta z_i)}{\int \mathrm{d}z'\,n_i(z' - \Delta z_i)},$$

  with zero padding outside the support.
- **KiDS-Legacy DR5:** Six tomographic bins loaded from `KiDS_Legacy_cosebis.fits` (`Z_MID` nodes, no half-bin shift) and shifted via cubic spline interpolation.

### 3.2 Lensing & Intrinsic-Alignment Kernels

In a flat universe, the weak-lensing efficiency kernel $W_i(\chi)$ for tomographic bin $i$ is

$$W_i(\chi) = \frac{\chi}{a(\chi)} \int_{z(\chi)}^{z_{\max}} \mathrm{d}z'\, n_i(z') \left[1 - \frac{\chi}{\chi(z')}\right] = \frac{\chi}{a(\chi)}\left[A_i(z) - \chi B_i(z)\right],$$

where $A_i(z) = \int_z^{z_{\max}} n_i(z')\,\mathrm{d}z'$ and $B_i(z) = \int_z^{z_{\max}} [n_i(z')/\chi(z')]\,\mathrm{d}z'$ are evaluated in $\mathcal{O}(N)$ by reverse cumulative trapezoid integration. The radial density kernel is $n_i(\chi) = n_i(z)\,\mathrm{d}z/\mathrm{d}\chi = n_i(z)\,H(z)/c$ (with $H/c$ in $h\,\mathrm{Mpc}^{-1}$).

Intrinsic alignments follow the non-linear alignment (NLA) model:

$$F_i(z) = -A_{\mathrm{IA}, i}\,\frac{C_1 \rho_{\mathrm{crit}}\,\Omega_m}{D(z)}, \qquad C_1 \rho_{\mathrm{crit}} = 0.0138731, \qquad D(z) = \sqrt{\frac{P_{\mathrm{nl}}(k_{\mathrm{small}}, z)}{P_{\mathrm{nl}}(k_{\mathrm{small}}, 0)}},$$

where $k_{\mathrm{small}}$ is the lowest $k$-grid node.
- In **KV450**, a single redshift-independent amplitude $A_{\mathrm{IA}, i} = A_{\mathrm{IA}}$ applies to all 5 bins.
- In **KiDS-Legacy DR5**, each bin has a galaxy-population-dependent amplitude (Wright et al. 2025, Eq. 11):

  $$A_{\mathrm{IA}, i} = a\,f_{r, i}\left(\frac{M_i}{10^{13.5}\,M_\odot}\right)^\beta,$$

  where $f_{r,i}$ is the red-galaxy fraction and $M_i = 10^{\log_{10} M_{\mathrm{mean}, i}}$ is the mean halo mass of bin $i$.

Combining gravitational lensing ($\mathrm{G}$) and intrinsic alignment ($\mathrm{I}$) into one effective weight per bin,

$$q_i(\chi) = s\,W_i(\chi) + F_i(z(\chi))\,n_i(\chi),$$

automatically captures $\mathrm{GG} + \mathrm{GI} + \mathrm{IG} + \mathrm{II}$ in a single integral per pair.

---

## 4. Limber Projection & Two-Point Shear Observables

### 4.1 Angular Power Spectra ($C_\ell$)

Under the flat-sky Limber approximation with $\nu = \ell + \frac{1}{2}$, the convergence-like E-mode angular power spectrum for tomographic pair $(i, j)$ is

$$C_{ij}(\ell) = \int_0^{\chi_{\max}} \mathrm{d}\chi\;\frac{q_i(\chi)\,q_j(\chi)}{\chi^2}\,P_{\mathrm{nl}}\!\left(k = \frac{\ell + 1/2}{\chi},\, z(\chi)\right).$$

`theory/limber.py` tabulates $Q(\ell, \chi_m) = P_{\mathrm{nl}}((\ell + \frac{1}{2})/\chi_m, z_m)$ once per cosmology on 400 log-spaced multipoles ($\ell \in [0.1, 5\times 10^5]$ for KV450; $\ell \in [1, 10^5]$ for KiDS-Legacy COSEBIs) and 2000 integration nodes (zero outside $k \in [k_{\min}, 500\,h\,\mathrm{Mpc}^{-1}]$), reducing all 15 (KV450) or 21 (DR5) tomographic pairs to a single matrix contraction.

### 4.2 Real-Space Shear Correlation Functions ($\xi_\pm$)

The shear two-point correlation functions are Hankel transforms of $C_{ij}(\ell)$:

$$\xi_+^{ij}(\theta) = \frac{1}{2\pi}\int_0^\infty \mathrm{d}\ell\;\ell\,C_{ij}(\ell)\,J_0(\ell\theta), \qquad \xi_-^{ij}(\theta) = \frac{1}{2\pi}\int_0^\infty \mathrm{d}\ell\;\ell\,C_{ij}(\ell)\,J_4(\ell\theta).$$

For KV450, 9 logarithmic angular bins span $\theta \in [0.5', 300']$ with edges $\theta_b = 0.5' \times 600^{b/9}$ ($b = 0, \dots, 9$). Two numerical modes are supported in `theory/hankel.py`:
- **`fast` (default):** Precomputes a single linear operator mapping $C_{ij}(\ell)$ directly to exact bin-averaged theory values,

  $$\bar{\xi}_\pm^{ij}(b) = \frac{\int_{\theta_b}^{\theta_{b+1}} \mathrm{d}\theta\;\theta\,\xi_\pm^{ij}(\theta)}{\int_{\theta_b}^{\theta_{b+1}} \mathrm{d}\theta\;\theta}.$$

- **`kcap`:** Reproduces the 1024-point `nicaea` FFTLog transform on $\ell \in [10^{-4}, 5\times 10^6]$ with $\theta$-weighted trapezoid averaging over interior nodes (differs from `fast` by $\sim 0.03\text{–}0.04$ in $\chi^2$ near the KV450 best fit).

### 4.3 COSEBIs ($E_n, B_n$)

COSEBIs (Complete Orthogonal Sets of E/B-Integrals) compress $\xi_\pm(\theta)$ on a finite interval $[\theta_{\min}, \theta_{\max}]$ into discrete E- and B-mode coefficients with zero E/B leakage:

$$E_n^{ij} = \frac{1}{2}\int_{\theta_{\min}}^{\theta_{\max}} \mathrm{d}\theta\;\theta \left[ T_{+n}(\theta)\,\xi_+^{ij}(\theta) + T_{-n}(\theta)\,\xi_-^{ij}(\theta) \right] = \frac{1}{2\pi}\int_0^\infty \mathrm{d}\ell\;\ell\,W_n(\ell)\,C_{ij}(\ell),$$

$$B_n^{ij} = \frac{1}{2}\int_{\theta_{\min}}^{\theta_{\max}} \mathrm{d}\theta\;\theta \left[ T_{+n}(\theta)\,\xi_+^{ij}(\theta) - T_{-n}(\theta)\,\xi_-^{ij}(\theta) \right],$$

where $T_{+n}(z)$ are degree-$(n+1)$ orthonormal polynomials in $z = \ln(\theta/\theta_{\min})$ satisfying $\int \mathrm{d}\theta\,T_{+n}T_{+m} = (\theta_{\max} - \theta_{\min})\delta_{nm}$ and $\int \mathrm{d}z\,e^{2z}T_{+n} = \int \mathrm{d}z\,e^{4z}T_{+n} = 0$, $T_{-n}(z)$ is related analytically by

$$T_{-n}(z) = T_{+n}(z) + 4\int_0^z \mathrm{d}y\;T_{+n}(y)\left[e^{2(y-z)} - 3e^{4(y-z)}\right],$$

and $W_n(\ell) = \int_{\theta_{\min}}^{\theta_{\max}} \mathrm{d}\theta\;\theta\,T_{+n}(\theta)\,J_0(\ell\theta)$.
- **Theory prediction (`theory/cosebis.py`):** Computed as a precomputed linear operator on $C_{ij}(\ell)$ over $\ell \in [1, 10^4/\theta_{\max}]$ (KV450 $[0.5', 300']$) or $\ell \in [1, 10^5]$ (KiDS-Legacy $[2', 300']$, using high-precision `mpmath`-regenerated filter roots and normalisations).
- **Data measurement (`measure/xi2cosebis.py`):** Integrates 1000-bin TreeCorr $\xi_\pm$ measurements using exact bin-edge weighting ($\int_{\theta_k}^{\theta_{k+1}} \theta\,T_{\pm n}(\theta)\,\mathrm{d}\theta$) in radians.

---

## 5. Likelihood, Systematics, Priors & Inference

### 5.1 KV450 $\xi_\pm$ Systematics, Cuts & Likelihood

For each tomographic pair $(a, b)$:
- **Multiplicative shear bias ($m$-bias):** Fixed per-bin calibration $m = (-0.0128, -0.0104, -0.0114, +0.0072, +0.0061)$ divides the measured data vector:

  $$d_{ab} = \frac{\xi^{\mathrm{obs}}_{ab}}{(1 + m_a)(1 + m_b)}.$$

- **Additive shear bias ($c$-term):** Modelled on the theory side with nuisance parameters $(\delta_c, A_c)$ and the measured 9-bin additive template $(c_+, c_-)$ (`KV450_ALL_c12_treecorr.out`):

  $$\mu_{+,ab}[b] = \bar{\xi}_{+,ab}[b] + \delta_c^2 + A_c^2\,c_+[b], \qquad \mu_{-,ab}[b] = \bar{\xi}_{-,ab}[b] + A_c^2\,c_-[b].$$

- **Scale cuts & ordering:** Bins are ordered pair-major in MontePython convention $(1,1), (2,1), \dots, (5,5)$ with $[\xi_+, \xi_-]$. Dropping $\xi_+$ bins $\{8, 9\}$ ($\theta > 72.4'$) and $\xi_-$ bins $\{1, 2, 3\}$ ($\theta < 4.2'$) leaves $7 + 6 = 13$ points per pair, for $15 \times 13 = 195$ total data points. The cut $195 \times 195$ analytic covariance matrix $\mathbf{C}$ is inverted via Cholesky decomposition:

  $$\chi^2(\boldsymbol{\theta}) = (\mathbf{d} - \boldsymbol{\mu}(\boldsymbol{\theta}))^\mathsf{T} \mathbf{C}^{-1} (\mathbf{d} - \boldsymbol{\mu}(\boldsymbol{\theta})), \qquad \ln \mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{2}\chi^2(\boldsymbol{\theta}).$$

### 5.2 KV450 Priors (`src/kidspipe/params.py`)

All 14 varied parameters have hard box bounds; parameters with Gaussian priors are truncated to those bounds:

| Parameter | Lower | Start | Upper | Prior |
|---|---|---|---|---|
| `omch2` ($\omega_c$) | $0.01$ | $0.10$ | $0.99$ | Flat |
| `ombh2` ($\omega_b$) | $0.019$ | $0.022$ | $0.026$ | Flat |
| `h` | $0.64$ | $0.70$ | $0.82$ | Flat |
| `n_s` | $0.7$ | $1.09$ | $1.3$ | Flat |
| `ln_1e10_A_s` | $1.7$ | $3.09$ | $5.0$ | Flat |
| `A_baryon` | $2.0$ | $3.0$ | $3.13$ | Flat |
| `A_IA` | $-6.0$ | $0.0$ | $6.0$ | Flat |
| `delta_c` | $-6\times 10^{-4}$ | $0.0$ | $6\times 10^{-4}$ | $\mathcal{N}(0,\;2\times 10^{-4})$ truncated |
| `A_c` | $0.62$ | $1.13$ | $1.4$ | $\mathcal{N}(1.01,\;0.13)$ truncated |
| `dz1`..`dz5` | $-0.1$ | $0.0$ | $0.1$ | $\mathcal{N}(0, \sigma_i)$, $\sigma = (0.039, 0.023, 0.026, 0.012, 0.011)$ truncated |

### 5.3 KiDS-Legacy DR5 COSEBIs Likelihood

For KiDS-Legacy validation (`src/kidspipe/legacy/`), the data vector consists of modes $n = 1\text{–}6$ across 21 tomographic pairs ($126$ points) from `KiDS_Legacy_cosebis.fits`. The published covariance already incorporates multiplicative shear-bias uncertainty, so no external $(1+m_i)(1+m_j)$ division or additive $c$-term is applied.

### 5.4 Inference & Post-Processing (`src/kidspipe/inference/`)

- **MAP & Hessian (`maxlike.py`):** Multi-start bounded L-BFGS-B with optional derivative-free polish (Powell / Nelder–Mead) and finite-difference Hessian covariance.
- **Blocked MCMC (`mcmc.py`):** Adaptive-during-burn-in Metropolis sampling exploiting the 3-tier cache hierarchy (`slow` cosmology block, `medium` amplitude/tilt/baryon block, `fast` IA/nuisance block) with fixed proposals during production so chains remain exact Markov chains; plus affine-invariant ensemble sampling.
- **Nested Sampling (`nested.py`):** `nautilus` and `dynesty` wrappers using exact inverse-CDF `prior_transform` and optional vectorised batch evaluation (`vectorized=True`).

---

## 6. Module Map (`src/kidspipe/`)

| Module | Scientific Role |
|---|---|
| `params.py` | 14-D KV450 parameter definitions, bounds, truncated-Gaussian priors, `prior_transform` |
| `theory/background.py` | Numba flat-$\Lambda$CDM background solver ($E(z)$, $\chi(z)$, $\Omega_m$, $\omega_\nu$) |
| `theory/linear.py` | CAMB `transfer` wrapper with `(omch2, ombh2, h)` caching & $A_s / n_s$ rescaling |
| `theory/emulator.py` | Optional PCA linear-transfer emulator with exact-CAMB out-of-box fallback |
| `theory/hmcode.py` | Deterministic Numba HMcode-2016 non-linear $P_{\mathrm{nl}}(k, z)$ |
| `theory/nonlinear.py` | Non-linear dispatcher (`hmcode` / CAMB `mead`) and $k_h \le 500$ extension |
| `theory/nz.py` | KV450 $n_i(z)$ loading and additive photo-$z$ shift |
| `theory/limber.py` | Lensing kernels $W_i$, NLA factor $F(z)$, tabulated Limber $C_{ij}(\ell)$ |
| `theory/hankel.py` | `fast` bin-averaged operator & `kcap` FFTLog $C_\ell \to \xi_\pm$ |
| `theory/cosebis.py` | COSEBIs $E_n$ filters $T_{\pm n}$, $W_n(\ell)$, and $C_\ell \to E_n$ projection |
| `theory/model.py` | `CosmicShearModel` (staged scalar caching & deduplicated `mu_batch`) |
| `likelihood/data.py`, `gauss.py`, `cosebis.py` | Data/covariance loading, cuts, $m/c$ corrections, Cholesky $\chi^2$ |
| `inference/` | `Posterior`, `find_map`, `blocked_metropolis`, `ensemble`, `nested`, `chains` |
| `legacy/` | KiDS-Legacy DR5 COSEBIs model (`mead2020_feedback`, per-bin IA, cubic $n(z)$) |
| `measure/` | DR5 FITS bin extraction, TreeCorr $\xi_\pm$ measurement, `xi2cosebis`, pair counter |
| `api.py`, `cli.py`, `paths.py`, `mpi.py` | High-level builders, CLI entrypoints, path resolution, MPI pool |
