# KV450 Cosmic-Shear Analysis: Results

Scientific results for the KiDS KV450 cosmic-shear analysis ($\xi_\pm$ and COSEBIs $E_n$) produced with `kidspipe`, stored under `runs/kv450_final/` and `runs/cosebis/` (`scripts/run_kv450_*.py`, `scripts/cosebis_*.py`).

Unless stated otherwise, runs use the PCA transfer emulator (`linear_backend='emulator'`, box $\omega_c \in [0.03, 0.34]$, $\omega_b \in [0.019, 0.026]$, $h \in [0.64, 0.82]$), HMcode-2016 non-linear power, `fast` exact bin-averaged Hankel projection, the 150-node redshift grid, $m$-bias and $c$-term systematics enabled, and the 14-parameter KV450 prior (`195` data points, `181` degrees of freedom for $\xi_\pm$). Published KV450 values (Hildebrandt et al. 2020, A&A 633, A69) are cited for external comparison.

## Contents

1. [Executive Summary](#1-executive-summary)
2. [Global Maximum a Posteriori (MAP) & Degeneracy Profiles](#2-global-maximum-a-posteriori-map--degeneracy-profiles)
3. [Converged $\xi_\pm$ Posterior (Blocked MCMC)](#3-converged-xi_pm-posterior-blocked-mcmc)
4. [Nested-Sampling Cross-Check (`nautilus`)](#4-nested-sampling-cross-check-nautilus)
5. [Systematic & Numerical Sensitivity](#5-systematic--numerical-sensitivity)
6. [KV450 COSEBIs ($E_n$) Validation & Posterior](#6-kv450-cosebis-e_n-validation--posterior)
7. [Reproduce](#7-reproduce)

---

## 1. Executive Summary

- **Flat likelihood plateau:** 36 multi-start L-BFGS-B optimisations all converge into a single narrow valley ($\chi^2 \in [181.9, 182.9]$) with no secondary mode. The global MAP ($\chi^2 = 181.874$) sits on three hard prior boundaries ($\omega_b = 0.019$, $h = 0.82$, $A_{\mathrm{baryon}} = 2.0$, with $\ln 10^{10} A_s = 4.923$ near the upper bound $5.0$); $\chi^2$ varies by only $1.3$ across $\ln(10^{10} A_s) \in [2, 5]$.
- **Converged $\xi_\pm$ posterior:** 14 blocked-Metropolis chains ($272{,}840$ post-burn samples, $\max \hat{R} = 1.017$, $\min \mathrm{ESS} = 1{,}626$) yield

  $$S_8 = 0.7358 \pm 0.0374,$$

  independently confirmed by `nautilus` nested sampling ($S_8 = 0.7354 \pm 0.0376$; all 17 marginal means within $0.036\sigma$).
- **Agreement with published KV450:** Matches Hildebrandt et al. (2020) ($S_8 = 0.737^{+0.040}_{-0.036}$, $\Omega_m \approx 0.256$, $A_{\mathrm{IA}} = 0.98 \pm 0.69$, $A_{\mathrm{baryon}} = 2.48$) within $\le 0.08\sigma$. Individual parameters ($\sigma_8, \Omega_m, \omega_c, \omega_b, h, \ln 10^{10} A_s$) are prior-volume shaped along the $\sigma_8\text{–}\Omega_m$ degeneracy.
- **Emulator exactness:** All $272{,}840$ posterior samples lie inside the emulator box ($0$ fallbacks), and exact CAMB re-evaluation of 200 posterior draws shifts $\ln\mathcal{L}$ by at most $1.1\times 10^{-3}$.
- **COSEBIs consistency:** On KV450 $E_n$ (5 modes, 75 points), COSEBIs-only MCMC ($S_8 = 0.7296 \pm 0.0361$) and importance reweighting ($S_8 = 0.7293 \pm 0.0343$) agree with $\xi_\pm$ within $-0.16\sigma$.

---

## 2. Global Maximum a Posteriori (MAP) & Degeneracy Profiles

### Procedure & Best Fit

1. **Explore:** 36 starts (`scan`, `start`, `test`, plus random draws) optimised via bounded L-BFGS-B on the 41-node $z$-grid (`runs/kv450_final/map_explore.json`), reaching $\chi^2 \in [181.890, 182.864]$ along the same valley ($S_8 \in [0.769, 0.783]$, $\Omega_m \in [0.110, 0.195]$, $\sigma_8 \in [1.0, 1.3]$).
2. **Polish & exact CAMB check:** Top candidates polished on the 150-node grid with Powell (`map_starts.json`, `map_best.json`) and verified with exact CAMB (`linear_backend='camb'`).

| Quantity | Value |
|---|---|
| Data $\chi^2$ at MAP (195 points) | **`181.874`** ($\ln\mathcal{L} = -90.937$, $\ln P = -63.969$) |
| Total $\chi^2 + \chi^2_{\mathrm{prior,nuisance}}$ | `182.230` (nuisance prior $\chi^2 = 0.356$) |
| Exact CAMB check at MAP | `181.8742` (emulator `181.8741`) |
| Published KV450 ML $\chi^2$ *(external)* | `180.6` |
| Derived $(\sigma_8,\; \Omega_m,\; S_8)$ at MAP | `1.294`, `0.110`, `0.783` |

MAP parameters (`*` denotes a hard prior boundary):

| $\omega_c$ | $\omega_b$ | $h$ | $n_s$ | $\ln 10^{10} A_s$ | $A_{\mathrm{baryon}}$ | $A_{\mathrm{IA}}$ | $\delta_c$ | $A_c$ | $\Delta z_1..\Delta z_5$ |
|---|---|---|---|---|---|---|---|---|---|
| `0.0542` | **`0.01900*`** | **`0.8200*`** | `1.143` | `4.923` | **`2.000*`** | `0.750` | `0` | `1.023` | `-0.0020, 0.0116, -0.0074, -0.0010, 0.0002` |

At the MAP (exact CAMB, `chi2_split.json`), $\xi_+$ contributes $\chi^2 = 101.85$ (105 points) and $\xi_-$ contributes $80.02$ (90 points), compared to a null-model $\chi^2 = 269.30$. Unconstrained maximum likelihood without Gaussian nuisance priors (`run_kv450_ml.py`) reaches $\chi^2 = 177.33$, but at unphysical nuisance shifts ($\Delta z_5 = -0.1$, $\Delta z_4 = -0.089$, $A_c = 1.4$, $A_{\mathrm{IA}} = 2.8$, prior $\chi^2 = 162.1$).

### $\ln(10^{10} A_s)$ and $S_8$ Profiles (`profile.json`)

| $\ln(10^{10} A_s)$ | 2.0 | 2.4 | 2.8 | 3.2 | 3.6 | 4.0 | 4.4 | 4.8 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|
| Data $\chi^2$ | 183.16 | 182.93 | 182.68 | 182.44 | 182.22 | 182.04 | 181.93 | 181.875 | 181.877 |
| $S_8$ | 0.741 | 0.754 | 0.765 | 0.772 | 0.778 | 0.781 | 0.783 | 0.783 | 0.783 |
| $\Omega_m$ | 0.330 | 0.277 | 0.235 | 0.201 | 0.173 | 0.150 | 0.130 | 0.114 | 0.107 |

Profile in $S_8$ (with $\Delta\chi^2 = 1$ interval $S_8 = 0.783^{+0.039}_{-0.063}$, i.e. $[0.720, 0.822]$):

| $S_8$ | 0.55 | 0.60 | 0.65 | 0.70 | 0.725 | 0.75 | 0.775 | 0.80 | 0.825 | 0.85 | 0.875 | 0.90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $\chi^2$ | 207.27 | 196.68 | 188.42 | 183.67 | 182.74 | 182.31 | 181.96 | 182.01 | 183.01 | 185.00 | 187.93 | 191.95 |

---

## 3. Converged $\xi_\pm$ Posterior (Blocked MCMC)

### Sampling & Convergence (`combined_prod1_prod2/analysis.json`)

Six adaptive pilot chains ($1500$ burn $+ 1500$ cycles) provided the frozen conditional block proposal covariance for two production ensembles (`prod1`: 6 chains $\times 15{,}000\text{–}16{,}600$ cycles; `prod2`: 8 chains $\times 22{,}400\text{–}25{,}000$ cycles; 600 tuning cycles + first 5% discarded), yielding **272,840 production samples** (`0` out-of-box fallbacks).

- **Split $\hat{R}$:** $\max \hat{R} = 1.017$ ($h, \sigma_8$), $1.016$ ($\ln 10^{10} A_s$), $1.015$ ($\Omega_m$), $1.013$ ($\omega_c$), $1.002$ ($S_8$), and $\le 1.006$ for all remaining parameters (rank-normalised $\max \hat{R} = 1.018$).
- **Effective Sample Size (ESS):** $\min \mathrm{ESS} = 1{,}626$ ($\ln 10^{10} A_s$), $1{,}700$ ($\sigma_8$), $16{,}513$ ($S_8$), and $\ge 44{,}000$ for fast nuisance parameters.
- **Exact-CAMB verification:** Across 200 thinned samples (`exact_check_prod1_prod2.json`), $\Delta\ln\mathcal{L} = \ln\mathcal{L}_{\mathrm{emu}} - \ln\mathcal{L}_{\mathrm{CAMB}}$ has mean $+7\times 10^{-5}$, std $2.1\times 10^{-4}$, and $\max |\Delta\ln\mathcal{L}| = 1.1\times 10^{-3}$.

### Marginal Posteriors (272,840 Samples)

| Parameter | Mean | Std | Median | 68% Equal-Tail | 1D HPD 68% | PJ-HPD 68% | $\hat{R}$ | ESS |
|---|---|---|---|---|---|---|---|---|
| `omch2` | 0.1176 | 0.0495 | 0.1089 | 0.0655, 0.1733 | 0.0475, 0.1417 | 0.0394, 0.2736 | 1.013 | 1717 |
| `ombh2` | 0.02236 | 0.00201 | 0.02230 | 0.02002, 0.02475 | 0.01902, 0.02358 | 0.019, 0.026 | 1.006 | 2455 |
| `h` | 0.7449 | 0.0498 | 0.7508 | 0.6858, 0.8001 | 0.7203, 0.82 | 0.64, 0.82 | 1.017 | 1771 |
| `n_s` | 1.025 | 0.141 | 1.028 | 0.871, 1.178 | 0.880, 1.186 | 0.70, 1.30 | 1.005 | 4979 |
| `ln_1e10_A_s` | 3.180 | 0.933 | 3.119 | 2.108, 4.280 | 1.7, 3.701 | 1.7, 5.0 | 1.016 | 1626 |
| `A_baryon` | 2.507 | 0.320 | 2.479 | 2.145, 2.889 | 2.0, 2.682 | 2.0, 3.13 | 1.001 | 14136 |
| `A_IA` | 0.924 | 0.733 | 0.938 | 0.215, 1.633 | 0.251, 1.667 | -1.882, 3.445 | 1.001 | 44115 |
| `delta_c` ($\times 10^{-4}$) | 0.0028 | 1.98 | 0.0047 | -1.99, 2.00 | -1.97, 2.02 | -5.85, 5.89 | 1.000 | 78339 |
| `A_c` | 1.025 | 0.129 | 1.025 | 0.895, 1.154 | 0.895, 1.154 | 0.636, 1.399 | 1.000 | 78284 |
| `dz1` | 0.0060 | 0.0360 | 0.0067 | -0.0306, 0.0426 | -0.0297, 0.0434 | -0.0998, 0.1000 | 1.000 | 66335 |
| `dz2` | 0.0101 | 0.0209 | 0.0102 | -0.0105, 0.0309 | -0.0100, 0.0313 | -0.0531, 0.0721 | 1.000 | 74948 |
| `dz3` | -0.0110 | 0.0215 | -0.0110 | -0.0323, 0.0102 | -0.0325, 0.0100 | -0.0786, 0.0549 | 1.000 | 70250 |
| `dz4` | -0.0016 | 0.0118 | -0.0016 | -0.0133, 0.0102 | -0.0134, 0.0100 | -0.0367, 0.0356 | 1.000 | 75947 |
| `dz5` | 0.0008 | 0.0109 | 0.0008 | -0.0100, 0.0116 | -0.0099, 0.0117 | -0.0319, 0.0353 | 1.000 | 77002 |
| **`sigma8`** | 0.840 | 0.168 | 0.826 | 0.654, 1.030 | 0.599, 0.957 | 0.505, 1.354 | 1.017 | 1700 |
| **`Omega_m`** | 0.2557 | 0.0929 | 0.2405 | 0.158, 0.360 | 0.124, 0.305 | 0.105, 0.593 | 1.015 | 1827 |
| **`S8`** | **0.7358** | **0.0374** | **0.7369** | **0.6988, 0.7728** | **0.7009, 0.7746** | 0.607, 0.871 | 1.002 | 16513 |

Additional summary statistics: $S_8$ 95% equal-tail $[0.6595, 0.8061]$, 95% HPD $[0.6615, 0.8078]$, posterior mean $\chi^2 = 186.92 \pm 2.74$ (min sample $\chi^2 = 180.38$). Notice the **projection (prior-volume) shift**: the marginal mean $S_8 = 0.736$ sits $0.047$ ($1.3\sigma$) below the profile-likelihood optimum $S_8 = 0.783$ because prior volume shrinks toward the high-$\sigma_8$ / low-$\Omega_m$ corner ($\mathrm{corr}(\sigma_8, \Omega_m) = -0.93$).

### Comparison with Published KV450 Values

| Parameter | `kidspipe` (mean $\pm$ std) | Hildebrandt et al. (2020) *(external)* | Difference |
|---|---|---|---|
| $S_8$ | $0.7358 \pm 0.0374$ | $0.737^{+0.040}_{-0.036}$ | $-0.0012$ ($0.03\sigma$) |
| $\Omega_m$ | $0.256 \pm 0.093$ | $\sim 0.256$ | $0.000$ |
| $A_{\mathrm{IA}}$ | $0.92 \pm 0.73$ | $0.98 \pm 0.69$ | $-0.06$ ($0.08\sigma$) |
| $A_{\mathrm{baryon}}$ | $2.507 \pm 0.320$ | $2.48$ | $+0.03$ |

---

## 4. Nested-Sampling Cross-Check (`nautilus`)

Independent verification using `nautilus` (`scripts/run_kv450_nested.py`, 8 workers, emulator box-truncated prior on $\omega_c \in [0.03, 0.34]$; $\ln Z_{\mathrm{full}} = \ln Z_{\mathrm{box}} + \ln(0.31/0.98) = \ln Z_{\mathrm{box}} - 1.151$ assuming negligible mass outside the box):

| Run | $z$-Grid | $n_{\mathrm{live}}$ | Calls | ESS | $\ln Z$ (box) | $\ln Z$ (full prior) | $S_8$ (mean $\pm$ std) | Wall Time |
|---|---|---|---|---|---|---|---|---|
| `nautilus1` | 41 nodes | 400 | 9,464 | 3,094 | -98.851 | -100.002 | $0.7318 \pm 0.0414$ | 249 s |
| `nautilus2` | 41 nodes | 2000 | 41,184 | 16,882 | -98.497 | -99.648 | $0.7363 \pm 0.0375$ | 1012 s |
| `nautilus3` | **150 nodes** | 2000 | 41,080 | 16,638 | **-98.510** | **-99.661** | **$0.7354 \pm 0.0376$** | 1436 s |

Across all 17 quantities, `nautilus3` agrees with the blocked-MCMC posterior means to $\le 0.036\sigma$ and standard deviations to within $0.973\text{–}1.010\times$.

---

## 5. Systematic & Numerical Sensitivity

Sensitivity of MAP $\chi^2$ and posterior $S_8$ (short blocked-MCMC chains for physical variants; importance reweighting of 500 posterior samples for numerical variants):

| Variant | Best $\chi^2$ | $\Delta\chi^2$ vs Baseline | $S_8$ (mean $\pm$ std) | $\Delta S_8$ (MC err) |
|---|---|---|---|---|
| Baseline (`A_baryon`, `A_IA` free, `m`-corr on, `hmcode`, `fast`, 150-$z$) | 181.889 | 0 | $0.7358 \pm 0.0374$ | 0 |
| $A_{\mathrm{baryon}} = 2.0$ fixed | 181.889 | 0.000 | $0.7455 \pm 0.0401$ | **+0.0097** (0.0014) |
| $A_{\mathrm{baryon}} = 3.13$ fixed | 182.844 | +0.955 | $0.7217 \pm 0.0346$ | **-0.0141** (0.0007) |
| $A_{\mathrm{IA}} = 0$ fixed | 182.590 | +0.701 | $0.7271 \pm 0.0357$ | **-0.0087** (0.0012) |
| $m$-bias correction off | 177.890 | -3.999 *(data changed)* | $0.7416 \pm 0.0369$ | **+0.0058** (0.0011) |
| CAMB `mead` + exact CAMB linear | 181.878 | +0.004 | $0.7378$ vs $0.7379$ | -0.0001 |
| `kcap` Hankel fidelity | 181.897 | +0.008 | $0.7374$ vs $0.7379$ | -0.0005 |
| 41-node $z$-grid | 181.890 | +0.001 | $0.7379$ vs $0.7379$ | -0.00001 |

Numerical modelling variations (`camb mead`, `kcap` Hankel, 41-node $z$-grid) shift $S_8$ by $< 0.001$ ($< 3\%$ of $\sigma_{S_8}$). Astrophysical/systematic assumptions ($A_{\mathrm{baryon}}, A_{\mathrm{IA}}, m$-bias) shift $S_8$ by up to $0.014$ ($0.38\sigma$).

---

## 6. KV450 COSEBIs ($E_n$) Validation & Posterior

`src/kidspipe/theory/cosebis.py` and `src/kidspipe/likelihood/cosebis.py` were validated on KV450 COSEBIs $E_n$ across 15 tomographic pairs and up to 20 modes ($\theta \in [0.5', 300']$; outputs in `runs/cosebis/`, diagnostic figures in `plots/cosebis_*.png`):

### Filter & Numerical Validation

| Check | Result |
|---|---|
| $T_{+n}$ vs tabulated `Tplus` ($0.5'\text{–}100'$, $n = 1,2,5,10,20$) | $\le 5.5\times 10^{-16}$ of peak |
| $T_{-n}$ vs `mpmath` quadrature ($n = 2, 5$) | `4e-14` abs (`4e-9`..`1.4e-5` vs tabulated `Tminus`) |
| Orthonormality ($0.5'\text{–}300'$, 20 modes) | `2.8e-7` rel (`6.4e-8` for modes 1–5) |
| $E_n(C_\ell)$ vs $E_n(\xi_\pm)$ (15 pairs $\times$ 20 modes) | $\max 2.0\times 10^{-4}\,\sigma_{\mathrm{data}}$ (modes 1–5: $\le 1.8\times 10^{-4}$ rel) |
| Pure-E $B_n / E_n$ leakage | `3e-9` ($n=1$), `3e-7` ($n=5$), `4e-5` ($n=9$), `~4e-4` ($n=11\text{–}12$) |
| $E_n$ $\chi^2$ at $\xi_\pm$ MAP (`m`-corrected) | `71.15` for 75 pts (5 modes, $p = 0.60$); `293.5` for 300 pts (20 modes, $p = 0.60$) |

### COSEBIs-Only Posterior ($n = 1\text{–}5$, 75 Points)

- **Blocked MCMC** (`scripts/cosebis_mcmc.py`, 10 chains $\times$ 500 post-burn cycles restricted to emulator box): $S_8 = 0.7296 \pm 0.0361$ ($68\%$: $[0.694, 0.766]$; note short chains give $\hat{R}(S_8) = 1.054$).
- **Importance reweighting** of $4{,}023$ thinned $\xi_\pm$ chain samples ($\mathrm{ESS} = 1{,}137$, $\mathrm{corr}(\ln\mathcal{L}_{\mathrm{COSEBIs}}, \ln\mathcal{L}_{\xi}) = 0.82$): **$S_8 = 0.7293 \pm 0.0343$**, a shift of $-0.006$ ($-0.16\sigma_{\xi}$) relative to $\xi_\pm$.

Diagnostic plots in `plots/`:
- `cosebis_01_filters.png` ($T_{\pm n}$ filters), `cosebis_02_Wn.png` ($W_n(\ell)$ convergence), `cosebis_03_routes.png` ($E_n(C_\ell)$ vs $E_n(\xi)$)
- `cosebis_04_data_vs_model.png`, `cosebis_04b_data_vs_model_20modes.png`, `cosebis_04c_residuals.png`
- `cosebis_05_covariance.png`, `cosebis_06_posterior.png`, `cosebis_07_chi2_samples.png`

---

## 7. Reproduce

```bash
# KV450 xi+/- global MAP, profiles, and ML
python3 scripts/run_kv450_map.py --stage explore --starts 36 --workers 13
python3 scripts/run_kv450_map.py --stage polish --top 3 --workers 3 --polish powell
python3 scripts/run_kv450_mapbest.py
python3 scripts/run_kv450_exact.py map
python3 scripts/run_kv450_chi2split.py
python3 scripts/run_kv450_profile.py --workers 12
python3 scripts/run_kv450_ml.py --workers 6

# KV450 xi+/- MCMC and analysis
python3 scripts/run_kv450_mcmc.py pilot --tag pilot1 --chains 6 --burn 1500 --cycles 1500 --starts runs/kv450_final/starts.json
python3 scripts/run_kv450_mcmc.py prod --tag prod1 --pilot pilot1 --chains 6 --minutes 80  --tune 600 --seed 21
python3 scripts/run_kv450_mcmc.py prod --tag prod2 --pilot pilot1 --chains 8 --minutes 110 --tune 600 --seed 22
python3 scripts/run_kv450_analyze.py prod1,prod2 --burn-frac 0.05
python3 scripts/run_kv450_exact.py chain prod1,prod2 200
python3 scripts/run_kv450_report.py

# KV450 xi+/- nested sampling & systematic sensitivity
python3 scripts/run_kv450_nested.py --workers 8 --z-grid reduced --n-live 2000 --n-eff 8000 --tag nautilus2 --seed 12
python3 scripts/run_kv450_nested.py --workers 8 --z-grid spec    --n-live 2000 --n-eff 8000 --tag nautilus3 --seed 13
python3 scripts/run_kv450_sens.py --variants abar2,abar313,aia0,nomcorr,baseline,reduced,kcap --workers 3 --cycles 4000 --burn 1000 --chains 3 --map-file map_best.json
python3 scripts/run_kv450_reweight.py --tags prod1,prod2 --variants kcap,reduced,camb_mead --n 500 --workers 6

# KV450 COSEBIs validation & MCMC
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python3 scripts/cosebis_validate.py main
COSEBIS_WALL=1500 python3 scripts/cosebis_mcmc.py 5 10 10000 1500 n5
python3 scripts/cosebis_validate.py post
pytest -q tests/test_cosebis.py
```
