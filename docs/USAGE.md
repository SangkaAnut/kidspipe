# kidspipe Usage Guide

All commands run from the repository root with `kidspipe` installed (`pip install -e '.[all]'`) or with `PYTHONPATH=$PWD/src`. The `kidspipe` console script is equivalent to `python3 -m kidspipe`. Input and output paths can be overridden via environment variables (`KIDSPIPE_DATA`, `KIDSPIPE_RUNS`, `KIDSPIPE_OFFICIAL`, `KIDSPIPE_DR5_WORK`, `KIDSPIPE_DR5_CATALOGUE`, `KIDSPIPE_EMULATOR`, `KIDSPIPE_PLOTS`, defined in [`src/kidspipe/paths.py`](../src/kidspipe/paths.py)).

## Contents

- [Environment & Global Options](#environment--global-options)
- [Parameter Vector & Presets](#parameter-vector--presets)
- [CLI Commands (`check`, `loglike`, `map`, `mcmc`, `nested`, `bench`)](#cli-commands)
- [MPI Execution](#mpi-execution)
- [Python API (Scalar & Vectorised Batch)](#python-api)
- [Tests & DR5 Measurement Chain](#tests--dr5-measurement-chain)

---

## Environment & Global Options

```bash
export PYTHONPATH=$PWD/src          # only needed if not installed via pip install -e .
export OMP_NUM_THREADS=4            # CAMB OpenMP threads per process (CLI defaults to min(4, ncpu))
export NUMBA_NUM_THREADS=4          # Numba threads (Numba ignores OMP_NUM_THREADS; CLI sets it automatically, Python API does not)
export OPENBLAS_NUM_THREADS=1       # prevents OpenBLAS small-matrix oversubscription on many-core hosts
python3 -m kidspipe --help
python3 -m kidspipe <command> --help
```

Every command accepts the model options below, a deterministic `--seed`, and `--out DIR` (default `$KIDSPIPE_RUNS/<name>/`, where `--name` defaults to the command name):

| Option | Meaning |
|---|---|
| `--backend hmcode\|camb` | Non-linear $P(k, z)$: stand-alone Numba HMcode-2016 (default) or CAMB `mead` |
| `--fidelity fast\|kcap` | `fast`: exact bin-averaged Hankel operator (default). `kcap`: FFTLog Hankel + node-trapezoid binning |
| `--z-grid spec\|reduced` | 150-node (default) or 41-node $P(k, z)$ redshift grid |
| `--n-ell`, `--n-nodes` | Multipole nodes (`400`) and Limber integration nodes (`2000`) |
| `--threads N` | CAMB/Numba threads in this process (default `min(4, ncpu)`) |
| `--no-mcorr`, `--no-cterm` | Disable $m$-bias correction or $c$-term template (sensitivity studies only) |

---

## Parameter Vector & Presets

The 14 varied KV450 parameters (`kidspipe.params.PARAM_NAMES`) are ordered as:

`omch2, ombh2, h, n_s, ln_1e10_A_s, A_baryon, A_IA, delta_c, A_c, dz1, dz2, dz3, dz4, dz5`

Fixed cosmology: flat $\Lambda$CDM ($w = -1$, $\Omega_K = 0$), $\sum m_\nu = 0.06\,\mathrm{eV}$ (1 massive neutrino), CAMB default $N_{\mathrm{eff}}$ and $T_{\mathrm{CMB}}$. See [SCIENCE.md](SCIENCE.md#52-kv450-priors-srckidspipeparamspy) for exact bounds and priors.

A parameter point can be specified by `--preset` (`test`, `scan`, `start`), `--theta-file FILE`, and `--set NAME=VALUE` (in increasing priority). `FILE` can be JSON (`{"omch2": 0.12, ...}`, a 14-element list, or a `kidspipe map` output) or ini-like text (`name = value`, `#`/`;` comments); omitted entries fall back to the preset.

- **`test`**: `omch2=0.1, ombh2=0.022, h=0.7, n_s=0.96, ln_1e10_A_s=3.0, A_baryon=2.0`, zero IA/shifts, `A_c=1, delta_c=0` (reference anchor $\chi^2 = 196.06$).
- **`scan`**: `omch2=0.12, ombh2=0.0222, h=0.7, n_s=0.97, ln_1e10_A_s=2.8, A_baryon=3.13` (amplitude-scan point near $\chi^2 \approx 188.7$).
- **`start`**: Fiducial KV450 sampler starting point (`params.START`).

---

## CLI Commands

### `check`: self-test

```bash
python3 -m kidspipe check [--scan] [--camb] [--tol 0.5]
```

Builds the model (first run compiles/caches Numba kernels: $\sim 1\,\mathrm{s}$ warm, $\sim 10\,\mathrm{s}$ cold), verifies $\chi^2$ at the `test` cosmology against `196.06` (default tolerance `0.5`), checks derived $(\sigma_8, \Omega_m, S_8)$, verifies `A_c`/`delta_c` and out-of-bounds/`NaN` handling (`-inf`), and prints timings. `--scan` adds the amplitude-scan checks (tolerance `1.0`); `--camb` cross-checks against the CAMB non-linear backend. Exit status `0` indicates all checks passed.

### `loglike`: single-point evaluation

```bash
python3 -m kidspipe loglike                                  # test cosmology
python3 -m kidspipe loglike --preset scan --set A_IA=1 --json-stdout
python3 -m kidspipe loglike --theta-file mypoint.json --out runs/mypoint --mu
```

Prints $\chi^2$ (195 data points), $\ln \mathcal{L}$, normalised $\ln \pi$, $\ln P(\boldsymbol{\theta})$, and $(\sigma_8, \Omega_m, S_8)$. `--mu` writes the pure 195-element binned theory vector to `mu.txt` (before likelihood-level $c$-term and $m$-bias terms). Exit status `2` if outside the prior box.

### `map`: maximum a posteriori + Hessian

```bash
python3 -m kidspipe map --starts 4 --workers 4 --worker-threads 4 --name map
```

Runs multi-start bounded L-BFGS-B with optional derivative-free polish (`--polish none|nelder-mead|powell|both`), followed by a finite-difference Hessian covariance at the best optimum. Starts use `scan`, `start`, and random prior draws, writing `map.json` (parameters, $\chi^2$, $\ln P$, derived parameters, Hessian covariance, per-start results). `--workers N` parallelises starts across worker processes.

> **Cost note:** Finite-difference gradients vary `omch2`, `ombh2`, and `h`, each requiring a CAMB transfer solve ($\sim 0.6\text{–}0.8\,\mathrm{s}$ at 4 threads, $\sim 2\text{–}3\,\mathrm{s}$ at 1 thread), so one gradient step costs $\sim 2\text{–}8\,\mathrm{s}$. Budget `--maxiter`, `--rounds`, and `--starts` accordingly.

### `mcmc`: posterior sampling

```bash
# 4 parallel blocked-Metropolis chains started at the MAP
python3 -m kidspipe mcmc --map runs/map/map.json --chains 4 --workers 4 --worker-threads 4 \
        --burn 300 --cycles 2000 --name kv450_chains

# Affine-invariant ensemble sampler across a worker pool
python3 -m kidspipe mcmc --method ensemble --walkers 36 --steps 300 --workers 18 --name kv450_ens
```

- **Blocked Metropolis:** Each cycle performs 1 joint update of the 6 cosmological parameters `(omch2, ombh2, h, n_s, ln_1e10_A_s, A_baryon)` (one CAMB solve), `--rep-medium` (default `2`) updates of `(n_s, ln_1e10_A_s, A_baryon)` (exact $P_{\mathrm{lin}}$ rescale + HMcode), and `--rep-fast` (default `6`) updates of the 8 fast parameters `(A_IA, delta_c, A_c, dz1..5)`. `--separate-slow` isolates `(omch2, ombh2, h)` into its own block. Proposals adapt only during burn-in (discarded from `chain.npz`), preserving exact Markovianity in production. `--map` initialises chains at the MAP with Hessian proposal covariance unless the MAP sits on a prior boundary (overridable via `--force-hessian`).
- **Outputs** (`runs/<name>/`): `chain.npz` and `chain.txt` (14 parameters, `sigma8`, `omega_m`, `S8`, `log_post`), per-chain `chain_c<i>.npz/.txt`, `summary_blocked.txt` (means, quantiles, 1D HPD, projected joint HPD), and `mcmc_summary.json` (acceptance rates, split $\hat{R}$, ESS, per-move timings). Load chains via `kidspipe.inference.chains.load_chain("runs/<name>/chain")`.

### `nested`: `nautilus` / `dynesty`

```bash
python3 -m kidspipe nested --sampler nautilus --nlive 500 --n-eff 2000 --workers 20 --name nested
python3 -m kidspipe nested --sampler dynesty --nlive 500 --dlogz 0.5 --workers 20
```

Writes weighted samples (`chain.npz/.txt` with `weights`, `log_like`, `log_post`), `summary.txt`, and `nested_summary.json` ($\ln Z$ using normalised priors). Every live-point evaluation visits a new cosmology, so cost per call equals one slow-block evaluation. Use `--workers`, `--max-calls`, `--timeout`, and `--checkpoint` (`nautilus.hdf5` resumable state) to manage long runs.

> **Emulator note:** The CLI uses exact CAMB (`linear_backend='camb'`). For emulator-accelerated batched nested sampling, use the Python API or [`scripts/run_kv450_nested.py`](../scripts/run_kv450_nested.py) with `--vectorized`.

### `bench`: stage timings

```bash
python3 -m kidspipe bench [--workers 8 --worker-threads 1]
```

Perturbs one parameter at a time and reports mean wall-clock cost per move split by stage (`linear`, `pnl`, `limber_power`, `limber_cl`, `hankel`), likelihood cost, and slow/medium/fast block averages. With `--workers`, also benchmarks parallel pool throughput.

---

## MPI Execution

Commands supporting `--workers` (`map`, `mcmc`, `nested`, `bench`) also support distributed execution via `--mpi` (`src/kidspipe/mpi.py`, `mpi4py.futures`, requiring $N \ge 3$ ranks: rank 0 schedules, ranks $1\dots N-1$ are workers with `--worker-threads` threads each):

```bash
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1
mpirun -n 9 -x PYTHONPATH -x OMP_NUM_THREADS python3 -m kidspipe nested --sampler nautilus --mpi --worker-threads 1
mpirun -n 5 -x PYTHONPATH -x OMP_NUM_THREADS python3 -m kidspipe map --starts 4 --mpi
```

- `--workers` is ignored under `--mpi`; worker count is $N - 1$. Results match the local process pool for the same worker count and seed.
- Keep $N \times \text{--worker-threads}$ within available cores. Running under `mpirun -n >1` without `--mpi` is refused.
- Batch scripts with `--mpi` support:

```bash
mpirun -n 11 -x PYTHONPATH python3 scripts/legacy_validate.py eval --mpi
mpirun -n 7  -x PYTHONPATH python3 scripts/run_kv450_reweight.py --mpi --variants kcap,reduced
mpirun -n 3  -x PYTHONPATH python3 scripts/dr5_measure_xi_chunked.py --all --mpi --nchunks 16 --threads 10 --bin-slop 0 --angle-slop 0
```

The DR5 chunked driver dispatches chunk-pairs of one tomographic pair at a time (heaviest first) and writes atomically via temporary files so restarts skip completed chunk-pairs. Each worker holds ~2.5 GB (auto pair) to ~5 GB (cross pair) in RAM.

---

## Python API

```python
import numpy as np
from kidspipe import api, params
from kidspipe.inference.nested import make_nested_functions

# Scalar evaluation (default CAMB backend)
post = api.build_posterior()                      # Posterior(.model, .likelihood, .recorder)
th = api.preset("test")                           # 14-parameter vector
print(post.log_post(th), post.log_like(th))       # -inf outside prior box
ln_p, ln_l, drv = api.log_post_with_derived(post, th)
mu = post.model.mu(th)                            # (195,) pure theory vector

# Vectorised batch evaluation with transfer emulator + Numba background + HMcode
emu_post = api.build_posterior(api.build_model(linear_backend="emulator"))
thetas = params.prior_transform(np.random.default_rng(0).uniform(size=(64, 14)))
ll_batch = emu_post.log_like_batch(thetas)
ll_fn, pt_fn, ndim = make_nested_functions(emu_post, vectorized=True)

# Samplers and chain utilities
from kidspipe.inference import find_map, blocked_metropolis, load_chain, summary_table
```

`api.build_posterior(model=None, likelihood=None, **model_kw)` accepts custom `CosmicShearModel` or `GaussianLikelihood` instances, and `api.derived_columns(post, samples)` computes `(sigma8, omega_m, S8)` for chain post-processing with caching and CAMB fallback.

---

## Tests & DR5 Measurement Chain

Run the test suite from the repository root:

```bash
pytest -q -m "not slow"         # fast unit + end-to-end tests
pytest -q tests/test_e2e.py     # includes slow nested-sampler smoke tests
```

Tests marked `timing` assert wall-clock speed and run only when `KIDSPIPE_TIMING_TESTS=1` is set or on hosts with $\ge 16$ cores.

For the KiDS-Legacy DR5 shear-catalogue measurement chain (`scripts/dr5_*.py`), see [scripts/README.md](../scripts/README.md) and [DR5_MEASUREMENT_REPORT.md](DR5_MEASUREMENT_REPORT.md#6-reproduction).
