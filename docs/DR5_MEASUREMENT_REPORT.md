# KiDS-Legacy (DR5) Cosmic-Shear Measurement Report

Measurement and validation of the cosmic-shear two-point correlation functions $\xi_\pm(\theta)$ and COSEBIs modes $(E_n, B_n)$ from the public KiDS-Legacy (DR5) gold shear catalogue ($40{,}894{,}394$ galaxies across 6 tomographic bins, 21 pairs).

## Contents

1. [Data Products & Overview](#1-data-products--overview)
2. [Summary of Verification Checks](#2-summary-of-verification-checks)
3. [Catalogue Selection, $n_{\mathrm{eff}}$ & $\sigma_e$](#3-catalogue-selection-n_mathrmeff--sigma_e)
4. [Measurement & Integration Conventions](#4-measurement--integration-conventions)
5. [Results & Diagnostic Figures](#5-results--diagnostic-figures)
6. [Exact (`bin_slop = 0`) vs `bin_slop = 1.5` Analysis](#6-exact-bin_slop--0-vs-bin_slop--15-analysis)
7. [Known Caveats & Open Questions](#7-known-caveats--open-questions)
8. [Reproduction & MPI Execution](#8-reproduction--mpi-execution)

---

## 1. Data Products & Overview

Two full 21-pair products ($1000$ log-spaced angular bins in $\theta \in [2', 300']$ plus COSEBIs $E_n, B_n$ for $n = 1\text{–}20$) are built from the public DR5 shear catalogue (`KiDS_Legacy_NS_unblind_final.fits`):

- **Release-matched product (`bin_slop = 1.5`):** `runs/dr5_measure/product/dr5_xipm_cosebis_binslop1p5.npz` (built from `runs/dr5_measure/xi_unordered/b1.5/Bin{I}_Bin{J}.npz`). Uses TreeCorr 5.1.4 with `bin_slop = 1.5`, `angle_slop = 0.1` (TreeCorr default), unordered pair counting, catalogue `weight`, unflipped `(e1, e2)`, and `float64` positions. Matches the official KiDS-Legacy release's `bin_slop = 1.5` setting (Wright et al. 2025, Sect. 2.5.1).
- **Exact product (`bin_slop = 0`):** `runs/dr5_measure/product_exact/dr5_xipm_cosebis_exact.npz` (assembled from `runs/dr5_measure/xi_chunked/`, 16 RA strips, $4{,}656$ chunk-pairs, `bin_slop = 0`, `angle_slop = 0`, `float64` positions). Eliminates TreeCorr bin-approximation scatter; total runtime 39.3 h at 20 threads.

### Reference Datasets Used in Comparisons

| Label | Source | Notes |
|---|---|---|
| **`ours`** | `kidspipe` measurement (TreeCorr 5.1.4) | Stored in `runs/dr5_measure/product/` (`bin_slop = 1.5`) or `product_exact/` (`bin_slop = 0`) |
| **Official FITS** | `KiDS_Legacy_xipm.fits` & `KiDS_Legacy_cosebis.fits` | Official 9-bin $m$-corrected $\xi_\pm$ (`COVMAT` $378\times 378$) and 20-mode $E_n, B_n$ (`COVMAT` $840\times 840$) |
| **Official ASCII** | `XI_KiDS_Legacy_NScomb_nBins_6_Bin{i}_Bin{j}.ascii` | 1000-bin $m$-uncorrected TreeCorr files shipped with the release; carries an undocumented $\sim 0.85$ amplitude scaling relative to the FITS release (Section 4.5) |

---

## 2. Summary of Verification Checks

| Check | Result | Target / Criterion | Status |
|---|---|---|---|
| **Selection / $n_{\mathrm{eff}}$ / $\sigma_e$** | Counts match Wright et al. (2025) Table 1 `Ngold` exactly; $n_{\mathrm{eff}}$ ratio $0.9964\text{–}0.9999$; $\sigma_e$ ratio $0.9993\text{–}1.0000$ | Agree to within a few percent | **PASS** |
| **Shear sign convention** | Unflipped `(e1, e2)` gives GGL $\gamma_t$ $\mathrm{S/N} = +8.6$ ($+15.6$ in re-run); flipped variants collapse or invert | Validated against data | **PASS** |
| **A1b (fine-bin residual structure)** | 20-bin boxcar-smoothed residual $\max = 0.787$ over 42 curves; common scale $A_p$ PTE $= 0.889$ ($\xi_+$), $0.496$ ($\xi_-$) | Boxcar $\le 1.03$, $\mathrm{PTE} > 0.01$ | **PASS** |
| **A3 (9-bin vs official FITS)** | $\max |\Delta\xi|/\sigma_{\mathrm{off}}$: $\xi_+$ **$0.0528$** (`Bin5_Bin6`), $\xi_-$ **$0.0438$** (`Bin6_Bin6`); joint $\chi^2 = 0.0609 / 378$ | $\max |\Delta\xi|/\sigma < 0.1$ ($m$-corrected) | **PASS** |
| **A4 (independent pair counter)** | 1° disc subsample ($\theta \le 60'$, `bin_slop = 0`): pair counts within `0.99996–1.00002`; $\xi_+$ within $0.031\sigma$; $\xi_-$ within $0.052\sigma$ (with mirror-frame `flip_g2`) | Numerical cross-check | **PASS** (subsample) |
| **B2 ($E_n, B_n$ vs official FITS)** | Modes $1\text{–}6$ ($126$ pts): $\chi^2(E_n) = 0.0242$ ($\max 0.0408\sigma$), $\chi^2(B_n) = 0.0223$ ($\max 0.0437\sigma$). Modes $1\text{–}20$ ($420$ pts): $\chi^2(E_n) = 0.0698$ ($\max 0.0455\sigma$), $\chi^2(B_n) = 0.0780$ ($\max 0.0602\sigma$) | Consistency check | **PASS** |
| **B3 ($B_n$ null test)** | Modes $1\text{–}6$: $\chi^2 = 150.88$ ($\mathrm{PTE} = 0.0648$) vs official $151.06$ ($0.0635$). Modes $1\text{–}20$: $458.80$ ($0.0930$) vs official $459.33$ ($0.0902$) | Reproduce official null PTEs | **PASS** |
| **D (legacy model $\chi^2$ at best fit)** | Row 17608, $E_n$ modes $1\text{–}6$: $\chi^2 = 127.516$ (`bin_slop = 1.5`), $127.709$ (exact) vs $127.234$ (official FITS) | Compare with $127.23$ | **DONE** |
| **Exact (`bin_slop = 0`) vs `bin_slop = 1.5`** | 9-bin diff $\le 0.148\sigma$ (joint $\chi^2 = 1.06/378$); $E_n$ $1\text{–}6$ diff $\le 0.31\sigma$, $1\text{–}20$ $\le 0.61\sigma$ | Diagnostic comparison | **DONE** |

---

## 3. Catalogue Selection, $n_{\mathrm{eff}}$ & $\sigma_e$

The public catalogue (`KiDS_Legacy_NS_unblind_final.fits`, $40{,}894{,}394$ galaxies) already includes upstream gold/quality selection cuts; `scripts/dr5_extract.py` extracts `RAJ2000, DECJ2000, PATCH, TOMOBIN, e1, e2, weight` in `float64` across `1 <= TOMOBIN <= 6` (0 rejected rows).

Using the effective shear area $A_{\mathrm{eff}} = 967.4\,\mathrm{deg}^2$ (Wright et al. 2025, Table 1) and Joachimi et al. (2021, Eq. C.9) for $\sigma_e$:

$$\sigma_{e, i}^2 = \frac{1}{2(1 + m_i)^2}\,\frac{\sum w^2 (e_1^2 + e_2^2)}{\sum w^2},$$

per-bin counts, effective densities, and shape noise match the published release:

| Bin | Rows ($= \mathrm{Ngold}$) | North | South | $n_{\mathrm{eff}}$ (ours) [$\mathrm{arcmin}^{-2}$] | $n_{\mathrm{eff}}$ (paper) | Ratio | $\sigma_e / \mathrm{SIG\_E}$ |
|---|---|---|---|---|---|---|---|
| 1 | 7,416,371 | 3,739,144 | 3,677,227 | 1.7698 | 1.77 | 0.9999 | 1.0000 |
| 2 | 7,359,911 | 3,836,083 | 3,523,828 | 1.6494 | 1.65 | 0.9997 | 0.9999 |
| 3 | 6,799,681 | 3,500,212 | 3,299,469 | 1.4974 | 1.50 | 0.9982 | 0.9995 |
| 4 | 6,880,432 | 3,413,330 | 3,467,102 | 1.4578 | 1.46 | 0.9985 | 0.9997 |
| 5 | 6,477,538 | 3,145,694 | 3,331,844 | 1.3451 | 1.35 | 0.9964 | 0.9994 |
| 6 | 5,960,461 | 2,836,700 | 3,123,761 | 1.0682 | 1.07 | 0.9983 | 0.9993 |
| **Total** | **40,894,394** | | | | | | |

---

## 4. Measurement & Integration Conventions

### 4.1 Shear Sign (`flip_g1 = flip_g2 = False`)

TreeCorr consumes `(e1, e2)` as stored in the FITS catalogue. Galaxy–galaxy lensing between bin-1 lenses and bin-6 sources across 15 log bins ($1'\text{–}100'$) confirms the physical sign: unflipped `(e1, e2)` yields $\gamma_t = (+2.15 \pm 0.25)\times 10^{-3}$ ($\mathrm{S/N} = +8.6$; $+15.6$ in an independent re-run) with $\gamma_\times$ consistent with zero, whereas flipping $e_2$ or $e_1$ collapses or inverts the signal.

### 4.2 Multiplicative Bias ($m$-Correction)

Catalogue ellipticities are $c$-corrected but $m$-uncorrected, whereas the published FITS data vectors (`KiDS_Legacy_xipm.fits`, `KiDS_Legacy_cosebis.fits`) are $m$-corrected. Raw measurements are divided by $(1 + m_i)(1 + m_j)$ using Wright et al. (2025) Table 1 values:

$$m = (-2.3,\; -1.6,\; -1.1,\; +2.0,\; +3.0,\; +4.5) \times 10^{-2}.$$

Without this correction, 14 of 21 pairs exceed the $0.1\sigma$ A3 threshold (up to $0.92\sigma$). Both raw (`xip_raw`, `xim_raw`) and $m$-corrected (`xip`, `xim`) arrays are stored in the product `.npz`.

### 4.3 Angular Binning & Precision

- **Fine binning:** $1000$ log-spaced bins across $[2', 300']$ (`sep_units='arcmin'`). `r_nom` matches the official ASCII geometric centres to $5\times 10^{-13}$.
- **9-bin rebinning:** Log-spaced edges in $[2', 300']$, `npairs`-weighted average matching the official FITS binning.
- **Coordinate precision:** Galaxy `(RA, Dec)` must be stored in **`float64`** (`float32` introduces up to $0.055''$ rounding error, adding $0.10\text{–}0.15\sigma$ rms fine-bin noise).

### 4.4 COSEBIs Integration Rule

COSEBIs $E_n, B_n$ are integrated from the $m$-corrected 1000-bin $\xi_\pm$ using `kidspipe.measure.xi2cosebis.e_from_xi_binned(scheme='edges', unit='rad')` with `mpmath`-regenerated $T_{\pm n}$ filters for $[2', 300']$ and $\theta$ in radians. Trapezoidal integration in $\theta$ is strongly disfavoured ($13.6\sigma$ discrepancy in check B1).

### 4.5 Official ASCII `npairs` & Amplitude Notes

The official fine-binned ASCII files contain a continuous, non-integer `npairs` column (`crosses` ratio $1.40\text{–}1.42$, `autos` $0.70\text{–}0.71$ relative to exact integer unordered pair counts, while `sum(weight)` agrees within $0.3\%$ after accounting for ordered vs unordered auto-pair counting) and carry an undocumented global amplitude factor $\sim 0.85$ relative to the published FITS data vector. Because of this, A1 was validated via fine-bin residual structure (`A1b-noise`) and amplitude accuracy is anchored directly to the official FITS release via check A3.

---

## 5. Results & Diagnostic Figures

### 5.1 $\xi_\pm$ on the 9 Official Bins (A3)

![xi+ and xi- on 9 bins for 21 pairs, ours versus the official FITS, with Delta/sigma strips](../plots/dr5_01_xipm_vs_official.png)

*Figure 1 (`plots/dr5_01_xipm_vs_official.png`):* $\theta\xi_+$ (blue circles) and $\theta\xi_-$ (vermilion squares) across all 21 pairs (`bin_slop = 1.5`, filled) compared to the official FITS release (open markers with $\sqrt{\mathrm{diag}(\mathbf{C})}$ error bars). Bottom strips show $\Delta/\sigma$ against the $\pm 0.1\sigma$ band; maxima are `0.0528` ($\xi_+$) and `0.0438` ($\xi_-$).

![The six auto pairs on a larger scale](../plots/dr5_autos_b1p5.png)

*Figure 1b (`plots/dr5_autos_b1p5.png`):* Enlarged view of the six auto-correlation pairs (`Bin1_Bin1`–`Bin6_Bin6`).

### 5.2 Counts & Weights

![Ratios of weights and pair counts](../plots/dr5_02_npairs_weights_ratio.png)

*Figure 2 (`plots/dr5_02_npairs_weights_ratio.png`):* Per-pair fine-bin ratios of `weight` ($\sim 0.50$ for autos due to ordered vs unordered counting; $\sim 1.00$ for crosses) and `npairs` against the official ASCII.

### 5.3 COSEBIs ($E_n, B_n$) & $B$-Mode Null Test

![E_n for 21 pairs, ours versus official](../plots/dr5_03_En_vs_official.png)

*Figure 3a (`plots/dr5_03_En_vs_official.png`):* $E_n$ modes $1\text{–}20$ across 21 pairs (`ours` vs official FITS; shaded region marks the $n \le 6$ cosmological analysis range).

![B_n for 21 pairs, ours versus official](../plots/dr5_03b_Bn_vs_official.png)

*Figure 3b (`plots/dr5_03b_Bn_vs_official.png`):* $B_n$ modes $1\text{–}20$ compared against the official $B_n$ covariance block.

![Integration check B1 against measurement check B2](../plots/dr5_04_integration_vs_measurement.png)

*Figure 4 (`plots/dr5_04_integration_vs_measurement.png`):* Per-pair $E_n$ residuals relative to the official FITS vector for B1 (integrating the official ASCII $\xi_\pm$) vs B2 (integrating our measured $\xi_\pm$, $\max 0.046\sigma$, rms $0.015\sigma$).

![B_n/sigma heatmaps and chi-square null curves](../plots/dr5_05_Bn_null.png)

*Figure 5 (`plots/dr5_05_Bn_null.png`):* $B_n / \sigma$ heatmaps and $\chi^2$ null test: for 126 points ($n \le 6$), $\chi^2_{\mathrm{ours}} = 150.9$ ($\mathrm{PTE} = 0.065$) vs $\chi^2_{\mathrm{official}} = 151.1$ ($\mathrm{PTE} = 0.064$); for 420 points ($n \le 20$), $458.8$ ($0.093$) vs $459.3$ ($0.090$).

### 5.4 Independent Pair-Counter Cross-Check (A4)

![Independent pair counter versus TreeCorr on a subsample](../plots/dr5_06_estimator_crosscheck.png)

*Figure 6 (`plots/dr5_06_estimator_crosscheck.png`):* Direct brute-force counter (`kidspipe.measure.paircount`) vs TreeCorr 5.1.4 (`bin_slop = 0`) on a $\sim 1^\circ$ disc ($\theta \le 60'$, 100 log bins, pairs `6-6` and `1-6`): counts agree to `0.99996–1.00002`, $\xi_+$ to $\le 0.031\sigma$, and $\xi_-$ to $\le 0.052\sigma$ (when accounting for the helper's mirror frame via `flip_g2`).

---

## 6. Exact (`bin_slop = 0`) vs `bin_slop = 1.5` Analysis

Running TreeCorr at `bin_slop = 0`, `angle_slop = 0` across all 21 pairs ($4{,}656$ chunk-pairs via `scripts/dr5_measure_xi_chunked.py`) quantifies the impact of `bin_slop = 1.5`:

- **$\xi_\pm$ (9 official bins):** Exact minus `bin_slop = 1.5` shifts individual bins by up to $0.141\sigma$ ($\xi_+$) and $0.148\sigma$ ($\xi_-$), with a joint difference $\chi^2 = 1.06 / 378$ and zero mean shift over the 1000 fine bins. Against the official FITS release (which used `bin_slop = 1.5`), exact $\xi_\pm$ differs by up to $0.151\sigma$ ($\xi_+$) and $0.174\sigma$ ($\xi_-$).
- **COSEBIs ($E_n, B_n$):** Exact minus `bin_slop = 1.5` shifts $E_n$ by up to $0.31\sigma$ (modes $1\text{–}6$) and $0.61\sigma$ (modes $1\text{–}20$). Angular decomposition shows that the outermost 5 fine bins ($292.6'\text{–}300'$) drive most of this sensitivity because the COSEBI filter kernels $T_{\pm n}$ respond $17\text{–}374\times$ more strongly per unit $\Delta\xi$ near $\theta_{\max} = 300'$ than at median angles. Below $100'$, exact vs `bin_slop = 1.5` differs by at most $0.050\sigma$ across all modes and pairs.
- **Cosmology & $B_n$ impact:** At the release best-posterior row, $E_n$ ($n = 1\text{–}6$) $\chi^2 = 127.709$ (exact) vs $127.516$ (`bin_slop = 1.5`) and $127.234$ (official FITS). The exact $B_n$ null gives $\mathrm{PTE} = 0.057$ (126 pts) and $0.101$ (420 pts).

Diagnostic plots in `plots/`: [`dr5_exact_vs_b1p5.png`](../plots/dr5_exact_vs_b1p5.png) (Figure 7), [`dr5_08_xipm_exact_vs_official.png`](../plots/dr5_08_xipm_exact_vs_official.png) (Figure 8), [`dr5_09_En_exact.png`](../plots/dr5_09_En_exact.png) / [`dr5_09b_Bn_exact.png`](../plots/dr5_09b_Bn_exact.png) (Figures 9a/9b).

---

## 7. Known Caveats & Open Questions

- **TreeCorr version:** The official KiDS-Legacy release ran TreeCorr 4.2.3 whereas `kidspipe` ran TreeCorr 5.1.4 (at production binning, TreeCorr 5's default `angle_slop = 0.1` shifts `Bin6_Bin6` $\xi_-$ by $\le 0.0006\sigma$ relative to `0`).
- **Gate power:** Among checks A1–A3, only A3 ($\max |\Delta\xi|/\sigma < 0.1$) is sensitive to a common amplitude error ($\sim 1\%$ resolution), because the official covariance includes shared cosmic variance.
- **Not measured:** Separate North/South split measurements, band powers, PSF-leakage nulls, and $\xi_\times$ inclusion in the summary `.npz` (stored per pair in `xi_unordered/b1.5/*.npz` as `xip_im`/`xim_im`, rms/$\sqrt{\mathrm{var}\xi} \in [0.97, 1.04]$).

---

## 8. Reproduction & MPI Execution

Download `KiDS_Legacy_NS_unblind_final.fits` to `$KIDSPIPE_DR5_CATALOGUE` (see [data/README.md](../data/README.md)), set `$KIDSPIPE_DR5_WORK` (per-bin extracts, ~1.6 GB) and `$KIDSPIPE_RUNS`, and run **one process per tomographic pair** (peak RSS ~2.5 GB for autos, ~4.5–5.0 GB for crosses):

```bash
export PYTHONPATH=$PWD/src
export OMP_NUM_THREADS=20 PYTHONUNBUFFERED=1

# End-to-end resumable orchestrator (supports --max-hours budget and --mmap)
python3 scripts/dr5_chain.py status --mmap
python3 scripts/dr5_chain.py all --mmap --max-hours 11
```

Or run individual stages directly:

```bash
# 1. Extract float64 per-bin catalogues and verify
python3 scripts/dr5_extract.py
python3 scripts/dr5_extract_check_f64.py

# 2. Measure all 21 pairs (bin_slop = 1.5, one process per pair)
for p in 1-1 1-2 1-3 1-4 1-5 1-6 2-2 2-3 2-4 2-5 2-6 3-3 3-4 3-5 3-6 4-4 4-5 4-6 5-5 5-6 6-6; do
  python3 scripts/dr5_measure_xi_unordered.py run --pairs $p --bin-slop 1.5 --threads 20 || break
done

# 3. Evaluate, build product, run step D and plots
python3 scripts/dr5_measure_xi_unordered.py eval --pairs all --bin-slop 1.5
python3 scripts/dr5_make_product.py make
python3 scripts/dr5_make_product.py stepd
python3 scripts/dr5_make_plots.py plots

# 4. Optional exact (bin_slop = 0) chunked measurement (serial or MPI)
python3 scripts/dr5_measure_xi_chunked.py --all --nchunks 16 --threads 20 --bin-slop 0 --angle-slop 0 --mmap
# Or over MPI ranks (e.g. 2 workers x 8 threads):
mpirun -n 3 -x PYTHONPATH -x OMP_NUM_THREADS=8 python3 scripts/dr5_measure_xi_chunked.py \
       --all --mpi --nchunks 16 --threads 8 --bin-slop 0 --angle-slop 0
python3 scripts/dr5_measure_xi_chunked.py --assemble --nchunks 16
python3 scripts/dr5_make_exact_product.py
python3 scripts/dr5_plot_exact_vs_b1p5.py
python3 scripts/dr5_plot_exact_values.py
```

See [scripts/README.md](../scripts/README.md) for the complete script reference and [USAGE.md](USAGE.md#mpi-execution) for cluster MPI details.
