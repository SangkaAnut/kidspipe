# Performance & Accuracy Benchmarks

Baseline single-evaluation timings, stage breakdowns, thread scaling, accuracy decomposition, emulator verification, and expected sampling costs for `kidspipe`. Measured with Python 3.12, NumPy 1.26, Numba 0.59.1, and CAMB 1.5.8 on a 22-core workstation (`runs/bench_t4.json`, `runs/bench_t1.json`, `runs/bench_thread_scan_ii.json`, `runs/bench_thread_scan_iii.json`). Additional Track B1–B5/C1 vectorised batch and kernel optimisations merged on `main` are summarised in the [repository README](../README.md#performance-optimisations--hardening-tracks-b1b5-c1).

## Contents

1. [Cost per Move](#1-cost-per-move)
2. [Stage Breakdown & Thread Scaling](#2-stage-breakdown--thread-scaling)
3. [Accuracy Cost per Approximation](#3-accuracy-cost-per-approximation)
4. [Transfer Emulator Verification](#4-transfer-emulator-verification)
5. [Expected Full-Run Costs](#5-expected-full-run-costs)
6. [Start-Up, Memory & Caveats](#6-start-up-memory--caveats)
7. [Reproduce](#7-reproduce)

---

## 1. Cost per Move

Timings are median wall-clock durations (ms) of `CosmicShearModel.mu` with warm JIT caches and fresh parameter moves (no cache hits; likelihood evaluation adds `~0.03–0.2 ms`):

- **Fast move:** `A_IA`, `dz1..5` (recomputes only $C_\ell$ and Hankel binning).
- **Medium move:** `ln_1e10_A_s`, `A_baryon` (exact $P_{\mathrm{lin}}$ rescale, new $P_{\mathrm{nl}}$, Limber power table).
- **Slow single / slow block:** one of `(omch2, ombh2, h)` or all of `(omch2, ombh2, h, n_s)` jointly.

Configurations:
- **(i)** `kcap` fidelity (FFTLog Hankel + node-trapezoid) + CAMB `mead` (faithful reference).
- **(ii)** `fast` bin-averaged Hankel + Numba HMcode + exact CAMB transfer.
- **(iii)** Configuration (ii) + PCA transfer emulator (`linear_backend='emulator'`).
- **(iv)** Configuration (iii) on the 41-node redshift grid (`z_grid='reduced'`).
- **(v)** Configuration (ii) on the 41-node redshift grid (no emulator).

### 4 Threads per Process (`runs/bench_t4.json`)

| Config | Cold (min / median) | Fast (`A_IA`, `dz`) | Medium (`lnAs`, `A_baryon`) | `n_s` | Slow Single | Slow Block |
|---|---|---|---|---|---|---|
| **(i)** `kcap` + CAMB `mead` | 1026 / 1059 | 1.8 | 480 | 517 | 1033 | 1096 |
| **(ii)** `fast` + HMcode + CAMB | 554 / 560 | 1.1 | 25.9 | 27.2 | 579 | 582 |
| **(iii)** **(ii)** + emulator | 32.8 / 34.0 | 1.2 | 25.8 | 25.8 | 30.5 | 35.5 |
| **(iv)** **(iii)** + 41 $z$-nodes | 20.4 / 21.5 | 1.1 | 11.9 | 14.0 | 16.7 | 23.4 |
| **(v)** **(ii)** + 41 $z$-nodes (CAMB) | 537 / 543 | 1.1 | 12.2 | 13.1 | 553 | 554 |

### 1 Thread per Process (`runs/bench_t1.json`, Multi-Worker Pool Regime)

| Config | Cold (min / median) | Fast | Medium | `n_s` | Slow Single | Slow Block |
|---|---|---|---|---|---|---|
| **(i)** | 2852 / 2862 | 2.3 | 965 | 985 | 2901 | 2863 |
| **(ii)** | 1903 / 1933 | 1.3 | 65.1 | 66.1 | 1928 | 1932 |
| **(iii)** | 73.3 / 76.0 | 1.4 | 63.7 | 65.7 | 71.1 | 76.3 |
| **(iv)** | 37.4 / 39.2 | 1.4 | 27.5 | 27.5 | 33.4 | 39.0 |
| **(v)** | 1846 / 1858 | 1.5 | 27.1 | 26.9 | 1866 | 1859 |

Key takeaways:
- Stand-alone Numba HMcode cuts medium moves from `480 ms` (CAMB `mead`) to `25.9 ms` at 4 threads.
- The transfer emulator reduces slow-block cost by `16x` at 4 threads (`35.5 ms` vs `582 ms`) and `25x` at 1 thread (`76.3 ms` vs `1932 ms`).
- With the emulator enabled, HMcode (`~75%` of slow/medium cost) and Limber table lookup (`~13–20%`) dominate over the linear stage (`~10–12 ms` at 1 thread before Track B3 Numba background optimisation).

---

## 2. Stage Breakdown & Thread Scaling

`CosmicShearModel.timing()` decomposes evaluations into `linear`, `pnl`, `limber_power`, `limber_cl`, and `hankel`. In the baseline configuration:
- Without the emulator, CAMB transfer evolution accounts for `> 90%` of any slow move.
- With the emulator, HMcode accounts for `~75%` of slow/medium moves, Limber table interpolation `~13–20%`, $C_\ell$ contraction `~3–5%`, and Hankel + likelihood `< 1%`.

### Thread Scaling (`runs/bench_thread_scan_{ii,iii}.json`, ms)

| Threads | (ii) Slow Block | Speedup vs 1t | (ii) Medium | (iii) Slow Block | (iii) Medium | (iii) Fast |
|---|---|---|---|---|---|---|
| 1 | 1960 | 1.0x | 65.5 | 77.5 | 65.4 | 1.5 |
| 2 | 1008 | 1.9x | 36.6 | 46.5 | 36.3 | 1.3 |
| 4 | 557 | 3.5x | 21.4 | 34.8 | 20.8 | 1.3 |
| 8 | 392 | 5.0x | 20.4 | 33.1 | 16.2 | 1.5 |
| 16 | 317 | 6.2x | 14.8 | 45.6 | 12.7 | 1.7 |

- CAMB scales sub-linearly (`88%` efficiency at 4 threads, `39%` at 16 threads); throughput per core is highest with **1 thread per chain/worker**.
- The emulated slow block saturates around 4–8 threads (`33–35 ms`); use **2–4 threads** for single-process emulator runs and **1 thread per worker** in parallel sampler pools.
- Across 8 single-thread CAMB workers, pool throughput efficiency is `~70%` due to memory bandwidth and SMT sharing.

---

## 3. Accuracy Cost per Approximation

Evaluated across 20 Sobol test points ($\omega_c \in [0.04, 0.30]$, $S_8 \sim \mathcal{U}(0.65, 0.85)$, $\chi^2 \in [184.6, 372.7]$), using `kcap` + CAMB `mead` **(i)** as the baseline reference. Entries report `max |Δχ²| / rms / mean Δχ²`:

| Step | Change | All 20 Points | $\chi^2 < 230$ (16 pts) | Character |
|---|---|---|---|---|
| **1** | `kcap` $\to$ `fast` bin-averaged Hankel (CAMB `mead` fixed) | `1.16 / 0.37 / -0.24` | `0.35 / 0.17 / -0.13` | Deliberate exact bin-averaging choice |
| **2** | CAMB `mead` $\to$ Numba HMcode (`kcap` binning) | `0.22 / 0.069 / -0.040` | `0.12 / 0.039 / -0.021` | Re-implementation difference |
| **2'** | CAMB `mead` $\to$ Numba HMcode (`fast` binning) | `0.21 / 0.068 / -0.039` | `0.12 / 0.039 / -0.021` | Same difference independent of binning |
| **3** | CAMB transfer $\to$ PCA emulator (**iii** minus **ii**) | `0.0073 / 0.0022 / -0.0004` | `0.0018 / 0.0007 / -0.0001` | Emulator approximation |
| **4** | 150 $\to$ 41 $z$-nodes (**iv** minus **iii**) | `0.073 / 0.021 / +0.012` | `0.021 / 0.008 / +0.005` | Reduced redshift grid |
| **Total** | **(i) $\to$ (iii)** (`fast` + HMcode + emulator) | `1.39 / 0.44 / -0.28` | `0.41 / 0.20 / -0.15` | Dominated (`~85–90%`) by step 1 binning |

---

## 4. Transfer Emulator Verification

The emulator (`data/emulator/transfer_emulator_v1.npz` for CAMB 1.5.8; `transfer_emulator_v1_camb2.npz` for CAMB 2.0.5) covers $\omega_c \in [0.03, 0.34]$, $\omega_b \in [0.019, 0.026]$, $h \in [0.64, 0.82]$ at $m_\nu = 0.06\,\mathrm{eV}$, trained on 1435 dense CAMB runs ($40$ nodes per $\ln k$). Requests outside the box fall back automatically to exact CAMB with bitwise-identical output.

### End-to-End Pipeline Parity (30 In-Box Points, $\chi^2 \in [185.9, 303.7]$)

| Quantity (Emulator minus Exact CAMB) | Value |
|---|---|
| `max |Δχ²|` / rms / mean | **`0.0040`** / `0.0016` / `-0.0008` |
| Max relative difference in $\boldsymbol{\mu}$ (195 points) | `1.4e-4` (median per-point max `4.0e-5`) |
| Max $|\Delta\mu| / \sqrt{C_{ii}}$ | `2.7e-4` |
| Reference: dense CAMB minus default-sampling CAMB | `max |Δχ²| = 0.013` (3x larger than emulator error) |

### Linear $P(k, z)$ Relative Error ($k_h < 10\,h\,\mathrm{Mpc}^{-1}$, $z \le 3$, 20 Out-of-Sample Points)

| Reference | Max | Worst-Point p99 | Worst-Point Median | Share $< 5\times 10^{-4}$ |
|---|---|---|---|---|
| **Dense-sampling CAMB** (40 nodes/$\ln k$) | **`1.30e-3`** | `3.1e-4` | `1.5e-5` | `99.5%` |
| Default-sampling CAMB | `6.5e-3` | `5.2e-3` | `2.1e-5` | `93.3%` |

The `6.5e-3` peak difference against default-sampling CAMB occurs only at BAO scales ($k_h \approx 0.45\text{–}0.60$) in the low-$\omega_c$ / high-$\omega_b$ corner due to spline aliasing of CAMB's coarse native $k$-nodes (against dense CAMB truth, the emulator agrees to $\le 1.0\times 10^{-3}$ there).

---

## 5. Expected Full-Run Costs

### Blocked-Metropolis MCMC

Default cycle schedule (`1 slow + 2 medium + 6 fast = 9` evaluations per cycle; per chain):

| Config | 4t ms / cycle | 4t ($10^4$ cycles) | 4t ($2.5\times 10^4$ cycles) | 1t ms / cycle | 1t ($10^4$ cycles) | 1t ($2.5\times 10^4$ cycles) |
|---|---|---|---|---|---|---|
| **(i)** | `2067` | `5.7 h` | `14.4 h` | `4806` | `13.4 h` | `33.4 h` |
| **(ii)** | `641` | `1.8 h` | `4.5 h` | `2070` | `5.8 h` | `14.4 h` |
| **(iii)** | `94.1` | **`15.7 min`** | **`39.2 min`** | `212` | `35.4 min` | `88.5 min` |
| **(iv)** | `53.8` | `9.0 min` | `22.4 min` | `102.6` | `17.1 min` | `42.8 min` |

Because medium moves (`26 ms`) are nearly as expensive as emulated slow moves (`35.5 ms`), setting `--rep-medium 0` or `1` further reduces cycle time (`43` or `69 ms/cycle` at 4 threads).

### Nested Sampling & Estimated Gain vs `kcap`

Every nested-sampling call evaluates a new cosmology (`1` slow-block cost). For $10^6$ likelihood evaluations across 20 single-thread workers (assuming `~70%` pool efficiency), projected wall times are ~57 h **(i)**, ~38 h **(ii)**, **~1.5 h (iii)**, and ~0.8 h **(iv)**—noting that on the full KV450 prior (`omch2` $\in [0.01, 0.99]$), `~68%` of prior volume lies outside the emulator box (`[0.03, 0.34]`) and triggers exact CAMB until live points contract inside the box.

Compared to a traditional `kcap` / CosmoSIS pipeline (which lacks fast/slow parameter caching and runs CAMB + adaptive QAG Limber + FFTLog on every move, $\sim 1.1\text{–}4\,\mathrm{s}$ per call), `kidspipe` speeds up nuisance-only moves by $\sim 900\text{–}2500\times$ via staged caching, medium moves by $\sim 40\text{–}110\times$ via Numba HMcode, and emulated cosmology moves by $\sim 30\text{–}85\times$.

---

## 6. Start-Up, Memory & Caveats

- **Cold JIT compilation:** Empty Numba disk cache takes `~10–15 s` on first `mu` call; subsequent runs load cached machine code from `__pycache__` (or `$NUMBA_CACHE_DIR`) in `~0.5 s`.
- **Memory footprint:** `~150 MB` after import, `~170 MB` after loading the 9.9 MB emulator artefact, `~250–310 MB` RSS per active MCMC worker process.
- **CLI vs API emulator access:** The transfer emulator is enabled via the Python API (`api.build_model(linear_backend="emulator")`) or `scripts/run_kv450_nested.py --vectorized`; `python3 -m kidspipe` CLI subcommands default to exact CAMB.
- **Timing tests:** Wall-clock assertions carry the `timing` pytest marker and run automatically only on $\ge 16$-core hosts or with `KIDSPIPE_TIMING_TESTS=1`.

---

## 7. Reproduce

```bash
export OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python3 benchmarks/bench_pipeline.py --threads 4 --moves 30 --no-acc --out runs/bench_t4.json
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python3 benchmarks/bench_pipeline.py --threads 1 --moves 30 --no-acc --out runs/bench_t1.json
python3 benchmarks/bench_pipeline.py --threads-scan 1 2 4 8 16 --moves 25 --cfg-scan iii
python3 benchmarks/bench_pipeline.py --mcmc runs/bench_t4.json
python3 benchmarks/bench_pipeline.py --configs i ii iii iv v vi vii --acc-only --n-acc 20 --out runs/acc_decomp.json
```
