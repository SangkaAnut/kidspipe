# KiDS-Legacy COSEBIs Validation

Validation of `src/kidspipe/legacy` against the official KiDS-Legacy (DR5) cosmic-shear COSEBIs release (Wright et al. 2025, A&A 703, A158, arXiv:2503.19441): data vector and covariance (`data/kids_legacy/KiDS_Legacy_cosebis.fits`) and the official `nautilus` posterior chain (`official_cosebis/output_nautilus_cosebis_Fiducial.txt`, $18{,}720$ rows, $17{,}704$ finite-likelihood rows, $n_{\mathrm{eff}} = 10{,}593$, where $\ln\mathcal{L} = \ln P - \ln\pi = -\chi^2/2$).

Summary outputs reside in `runs/legacy_val/` (`summary.json`, `chi2.npz`, `ia_scale_diag.json`, `timing_t{1,4}.json`).

## Contents

- [Summary Verdict](#summary-verdict)
- [1. Sample-by-Sample $\chi^2$ Comparison](#1-sample-by-sample-chi2-comparison)
- [2. Official Best-Posterior Sample & $B_n$ Null Test](#2-official-best-posterior-sample--b_n-null-test)
- [3. Importance Reweighting of the Official Chain](#3-importance-reweighting-of-the-official-chain)
- [4. Filters, IA Contributions & Model Conventions](#4-filters-ia-contributions--model-conventions)
- [5. Timing & Caveats](#5-timing--caveats)
- [6. Reproduce](#6-reproduce)

---

## Summary Verdict

- **Best-posterior point:** $\chi^2_{\mathrm{ours}} = 127.23$ vs $\chi^2_{\mathrm{official}} = 127.29$ ($126$ data points: $21$ pairs $\times$ modes $1\text{–}6$).
- **Chain-wide agreement:** Across $3{,}509$ official chain samples ($150$ top-posterior + $3{,}402$ unique posterior-weighted draws), $\chi^2_{\mathrm{ours}} - \chi^2_{\mathrm{official}}$ has **mean $-0.26$, std $0.79$, correlation $0.972$** (top 150: mean $-0.13$, std $0.40$, $\max |\Delta\chi^2| = 1.23$).
- **Cosmological impact:** Importance reweighting the official chain with $\exp(\ln\mathcal{L}_{\mathrm{ours}} - \ln\mathcal{L}_{\mathrm{official}})$ shifts $S_8$ by only **$+0.0014$** ($0.8128 \to 0.8142$; $< 0.1\sigma$), $\sigma_8$ by $-0.0065$, and $\Omega_m$ by $+0.007$ with $69\%$ effective sample size retention.

---

## 1. Sample-by-Sample $\chi^2$ Comparison

Plot: [`plots/legacy_01_chi2_vs_official.png`](../plots/legacy_01_chi2_vs_official.png)

| Sample Set | $N$ | Mean $(\chi^2_{\mathrm{ours}} - \chi^2_{\mathrm{off}})$ | Std | Max Abs | 95% Abs | Frac $|\Delta| < 0.5$ | Frac $|\Delta| < 1$ | Corr |
|---|---|---|---|---|---|---|---|---|
| All evaluated | 3509 | -0.263 | 0.793 | 6.66 | 1.80 | 0.62 | 0.85 | 0.972 |
| Top-150 posterior | 150 | -0.129 | 0.399 | 1.23 | 0.82 | 0.79 | 0.97 | 0.968 |
| Weighted draws (unique) | 3402 | -0.267 | 0.802 | 6.66 | 1.83 | 0.61 | 0.85 | 0.971 |

Official $\chi^2$ values span $124.9\text{–}153.8$, with zero failed evaluations. CAMB $\sigma_8$ agrees with the official chain values to $+4.9\times 10^{-4}$ mean relative difference ($\mathrm{std} = 3.7\times 10^{-4}$), uncorrelated with $\Delta\chi^2$ ($\mathrm{corr} = -0.0006$).

Spearman correlation of $\Delta\chi^2$ with chain parameters shows the largest correlation with $\log_{10} M_{\mathrm{mean}, 1}$ ($-0.60$; $M_2$ similar), $S_8$ ($-0.27$), $a$ ($-0.25$), and $\beta$ ($+0.22$), with mean $\Delta\chi^2 = -0.24$ for $\log_{10} M_1 \in [11, 12)$ ($n=3434$) vs $-1.9$ for $[12, 12.5)$ ($n=49$). A global IA-amplitude scaling diagnostic (`scripts/legacy_ia_scale_diag.py`, 200 draws) shows that scaling $A_i$ by $s \approx 1.2$ removes the $-0.3$ mean offset without reducing the `0.9` scatter, leaving the baseline physical IA model unchanged.

---

## 2. Official Best-Posterior Sample & $B_n$ Null Test

Plots: [`plots/legacy_02_En_data_vs_model.png`](../plots/legacy_02_En_data_vs_model.png), [`plots/legacy_02b_residuals_Bmodes.png`](../plots/legacy_02b_residuals_Bmodes.png)

- **Row 17608 fit:** $\chi^2_{\mathrm{ours}} = 127.23$, $\chi^2_{\mathrm{official}} = 127.29$, $\chi^2/126 = 1.010$ ($\mathrm{PTE} = 0.45$); whitened residuals have mean $+0.11$ and std $1.00$. Largest per-pair $\chi^2$ (6 modes each): $2\times 6$ ($19.5$), $1\times 3$ ($15.7$), $2\times 2$ ($14.3$), $2\times 5$ ($8.3$), $4\times 4$ ($8.2$).
- **$B_n$ null test (data/covariance consistency):** $\chi^2(B_n = 0)$ for modes $1\text{–}6$ ($126$ pts) is **$151.1$ ($\mathrm{PTE} = 0.064$)**; for all $20$ modes ($420$ pts), $459.3$ ($\mathrm{PTE} = 0.090$). The $E_n\text{–}B_n$ cross-covariance block is zero.

---

## 3. Importance Reweighting of the Official Chain

Plot: [`plots/legacy_03_S8_official_vs_ours.png`](../plots/legacy_03_S8_official_vs_ours.png)

Reweighting $4{,}000$ posterior draws ($3{,}402$ unique rows) by $\exp(\ln\mathcal{L}_{\mathrm{ours}} - \ln\mathcal{L}_{\mathrm{official}})$ yields effective sample size $2{,}030 / 2{,}936$ ($69\%$):

| Quantity | Official (Full Chain) | Official (3,402 Draws) | Reweighted (`kidspipe`) | Shift (Bootstrap Err) |
|---|---|---|---|---|
| $S_8$ | $0.8128 \pm 0.0187$ | $0.8127 \pm 0.0186$ | $0.8142 \pm 0.0186$ | $+0.0015\;(0.0002)$ |
| $\Omega_m$ | $0.3311 \pm 0.0557$ | $0.3303 \pm 0.0562$ | $0.3382 \pm 0.0582$ | $+0.0079\;(0.0008)$ |
| $\sigma_8$ | $0.7842 \pm 0.0785$ | $0.7852 \pm 0.0792$ | $0.7777 \pm 0.0794$ | $-0.0075\;(0.0009)$ |

The reweighted median $S_8$ is $0.8149^{+0.0177}_{-0.0192}$ (official chain: $0.8135^{+0.0174}_{-0.0191}$; published Wright et al. 2025 fiducial COSEBIs: $0.815^{+0.016}_{-0.021}$).

---

## 4. Filters, IA Contributions & Model Conventions

- **Filters (`plots/legacy_04_filters.png`):** $T_{\pm n}(\theta)$ ($\theta \in [2', 300']$) and $\ell\,W_n(\ell)$ ($n = 1\text{–}6$) use `mpmath`-regenerated roots and normalisations, orthonormal to $2.6\times 10^{-15}$ off-diagonal.
- **IA decomposition (`plots/legacy_05_contributions.png`):** At the best-posterior sample ($a = 5.77$, $\beta = 0.44$, $A_i = [0.118, 0.307, 0.440, 0.678, 0.657, 0.100]$), intrinsic alignments are negative (GI-dominated) across all 126 points (`-2%` to `-8%` at mode 1). Switching IA off raises $\chi^2$ from $127.2$ to $129.6$.
- **KiDS-Legacy model conventions (`src/kidspipe/legacy/`):**
  - **Non-linear power:** CAMB `mead2020_feedback` with `HMCode_logT_AGN`, $\sum m_\nu = 0.06\,\mathrm{eV}$ (`normal` hierarchy), $k_{\max} = 10\,h\,\mathrm{Mpc}^{-1}$ extended log-log to $500\,h\,\mathrm{Mpc}^{-1}$, 150-node $z$-grid.
  - **Redshift distributions:** $n_i(z - \mathrm{bias}_i)$ via precomputed cubic splines on `Z_MID` nodes (no half-bin shift), renormalised.
  - **Intrinsic alignments:** Per-bin NLA amplitude $A_i = a\,f_{r,i}\,(M_i / 10^{13.5}\,M_\odot)^\beta$ with $M_i = 10^{\log_{10} M_{\mathrm{mean}, i}}$ and growth factor $D(z) = \sqrt{P_{\mathrm{nl}}(k_{\min}, z)/P_{\mathrm{nl}}(k_{\min}, 0)}$.
  - **Observable & likelihood:** COSEBIs $E_n$ ($n = 1\text{–}6$) integrated over $\ell \in [1, 10^5]$, $\theta \in [2', 300']$, $21$ pairs ($\mathrm{BIN}_1 \le \mathrm{BIN}_2$, pair-major, mode-fastest) against the $126\times 126$ `COVMAT` $E_n$ sub-block (which already includes $m$-bias uncertainty; no $m$-division or $c$-term). Note: the chain column `A_S` stores $\ln(10^{10} A_s)$.

---

## 5. Timing & Caveats

- **Evaluation speed (`runs/legacy_val/timing_t{1,4}.json`):** Full $E_n$ evaluation at a new cosmology takes **1.31 s (4 threads)** / 3.53 s (1 thread), dominated by CAMB `mead2020_feedback`. Nuisance-only updates (cached cosmology) take `~28 ms` (4 threads) / `~75 ms` (1 thread), and applying the $E_n$ operator takes `~5 μs`.
- **Caveats:** A residual $\Delta\chi^2$ scatter of $0.79$ ($\max 6.66$) and mean offset $-0.26$ remain against the official chain (which used the `CosmoPower` emulator, whereas `kidspipe.legacy` uses exact CAMB, plus minor differences in $\ell$-grid resolution and IA/growth conventions). For reweighting, $\sigma_8$ and $\Omega_m$ values are taken directly from the official chain columns.

---

## 6. Reproduce

```bash
# Official release files read from $KIDSPIPE_OFFICIAL (default data/kids_legacy)
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python3 scripts/legacy_validate.py eval --workers 10   # ~37 min, resumable -> runs/legacy_val/chi2.npz
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python3 scripts/legacy_validate.py plots                # figures + runs/legacy_val/summary.json
OMP_NUM_THREADS=4 python3 scripts/legacy_validate.py timing
OMP_NUM_THREADS=1 python3 scripts/legacy_validate.py timing
OMP_NUM_THREADS=4 python3 scripts/legacy_ia_scale_diag.py 200                                 # optional IA-scale diagnostic
```
