# Running kidspipe in Google Colab

`kidspipe` is structured to be cloned into a Google Colab runtime and executed end-to-end (KV450 inference, COSEBIs and KiDS-Legacy validation, and the resumable DR5 shear-catalogue measurement chain). Because Colab disks are ephemeral (~12 h free tier, up to ~24 h on Pro), all long-running stages persist checkpoints and outputs to Google Drive.

The notebooks are maintained via [`notebooks/build_notebooks.py`](../notebooks/build_notebooks.py), [`scripts/colab/setup_env.py`](../scripts/colab/setup_env.py), and [`scripts/dr5_chain.py`](../scripts/dr5_chain.py).

| Notebook | Purpose | Estimated Runtime (2 vCPU Free / 8 vCPU Pro) |
|---|---|---|
| [`notebooks/00_setup_and_tests.ipynb`](../notebooks/00_setup_and_tests.ipynb) | Clone, install, Drive mount, `kidspipe check`, `pytest -m 'not slow'` | 30–60 min / 10–20 min |
| [`notebooks/01_kv450_inference.ipynb`](../notebooks/01_kv450_inference.ipynb) | Quick CLI demos; full `run_kv450_*` chain (`quick` or `documented` profile) | Demos: minutes; `quick`: 2–3 h; `documented`: ~24 h / ~9 h |
| [`notebooks/02_cosebis_and_legacy.ipynb`](../notebooks/02_cosebis_and_legacy.ipynb) | COSEBIs validation, COSEBIs MCMC, reweighting, KiDS-Legacy `eval` & plots | ~5 h / ~1.5 h |
| [`notebooks/03_dr5_measurement.ipynb`](../notebooks/03_dr5_measurement.ipynb) | Download DR5 catalogue, extract bins, `bin_slop = 1.5` & exact measurements, plots | `measure`: ~63 h / ~16 h; `exact`: ~390 h / ~98 h |
| [`notebooks/04_dr5_exact_colab_cli.ipynb`](../notebooks/04_dr5_exact_colab_cli.ipynb) | Colab CLI workflow for resumable DR5 exact ($\mathrm{bin\_slop} = 0$) continuation | Multi-session (`--max-hours` budgeted) |

*(Estimates scale linearly from 22-core workstation timings; `scripts/dr5_chain.py status` recalibrates DR5 estimates dynamically from your runtime's measured speed.)*

---

## 1. One-Time Preparation

### 1.1 Repository Access (`GH_TOKEN` Secret for Private Forks)

If cloning a private repository:
1. On GitHub, create a **Fine-grained Personal Access Token** scoped only to your repository with **Contents: Read-only** permission.
2. In Colab's **Secrets** panel (key icon), add `GH_TOKEN` and toggle **Notebook access** on for each notebook.
3. Set `GITHUB_REPO = "owner/name"` in the setup cell.

The setup cell passes `GH_TOKEN` via an HTTP header (`git -c http.extraheader=...`) so it is never written to `.git/config`. Alternatively, upload a repository zip to `MyDrive/kidspipe/kidspipe_repo.zip` and the setup cell will unpack it to `/content/kidspipe`.

### 1.2 Google Drive Layout

The setup cell mounts Google Drive at `/content/drive` and creates `MyDrive/kidspipe/{runs,dr5_work,plots,numba_cache}`. The full DR5 chain uses ~2.2 GB on Drive (KV450/COSEBIs/Legacy runs require only tens of MB).

---

## 2. Session Setup & Environment Variables

Run the **"1. Session setup"** cell at the start of every Colab session. It mounts Drive, clones/updates `/content/kidspipe`, runs `scripts/colab/setup_env.py` (installing `.[all]` if needed and pinning source `mtime`s for the Numba cache), and sets `WORKERS = os.cpu_count()`.

| Variable | Colab Setup Value | Purpose |
|---|---|---|
| `KIDSPIPE_RUNS` | `/content/drive/MyDrive/kidspipe/runs` | Persistent run outputs (shipped `runs/` remains a read-only fallback) |
| `KIDSPIPE_DR5_WORK` | `/content/drive/MyDrive/kidspipe/dr5_work` | Extracted DR5 per-bin files (`bin0.npz`..`bin5.npz`, ~1.6 GB) |
| `KIDSPIPE_DR5_CATALOGUE` | `/content/dr5/KiDS_Legacy_NS_unblind_final.fits` | 16.4 GB public FITS catalogue (local disk only) |
| `KIDSPIPE_PLOTS` | `/content/drive/MyDrive/kidspipe/plots` | Generated figures |
| `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` | `os.cpu_count()` | Thread count (overridden to `1` per worker in pool runs) |
| `HDF5_USE_FILE_LOCKING` | `FALSE` | Required for `nautilus.hdf5` checkpoints on Drive FUSE mounts |
| `NUMBA_CACHE_DIR` | `/content/drive/MyDrive/kidspipe/numba_cache` | Persistent compiled Numba kernels |

> **Shell pitfall:** If opening a Colab terminal without running the setup cell, `KIDSPIPE_RUNS` defaults to the clone's `runs/` (which already contains shipped reference outputs). Run `eval "$(python scripts/colab/setup_env.py --print-env)"` first in any standalone terminal.

---

## 3. Notebook Execution Order & Resumability

1. **`00_setup_and_tests.ipynb`**: Smoke-test the environment once (`kidspipe check`, fast `pytest`).
2. **`01_kv450_inference.ipynb`**: Part A runs fast CLI demos; Part B runs either `PROFILE = "quick"` (`runs_quick`) or `"documented"` (matching [RESULTS.md](RESULTS.md#6-reproduce)).
3. **`02_cosebis_and_legacy.ipynb`**: Runs independently (reads KV450 results from Drive if present, otherwise falls back to shipped `runs/`).
4. **`03_dr5_measurement.ipynb`** / **`04_dr5_exact_colab_cli.ipynb`**: Independent DR5 measurement pipeline.

Stage markers (`<runs>/stages/<name>.done`) make notebooks 01 and 02 resumable across sessions. Note that `run_kv450_mcmc.py prod` runs as an uninterrupted block (~4 h for `prod1`, ~7 h for `prod2` on 2 vCPUs; ~1.3 h / ~1.8 h on 8 vCPUs) and restarts tuning if interrupted.

---

## 4. Resource Budgets

| Resource | Colab Free | Colab Pro / High-RAM |
|---|---|---|
| vCPUs / RAM | 2 vCPUs, 12.7 GB | ~8 vCPUs, ~51 GB |
| Session limit | ~12 h | up to ~24 h |
| Local disk | ~100 GB | ~100 GB |

- **RAM:** KV450, COSEBIs, and Legacy workers use ~310 MB per process. The DR5 pipeline processes **one tomographic pair per subprocess** (2.3–2.6 GB RSS for auto pairs, 4.4–5.0 GB RSS for cross pairs), fitting comfortably within 12.7 GB.
- **Local disk & Drive I/O:** Keep the 16.4 GB FITS catalogue (and optional `--delete-gz` for the 7.2 GB `.gz` download) on `/content/dr5/` local disk. For repeated DR5 pair runs, pass `--work-cache /content/dr5_work_local` to cache the `bin*.npz` extracts locally once per session instead of streaming over Drive FUSE.

---

## 5. DR5 Orchestrator (`scripts/dr5_chain.py`)

```bash
python scripts/dr5_chain.py status                      # progress & estimated remaining hours
python scripts/dr5_chain.py download [--delete-gz]      # resumable curl -C -, verifies NAXIS2 = 40,894,394
python scripts/dr5_chain.py extract                     # float64 bin0..5.npz in $KIDSPIPE_DR5_WORK
python scripts/dr5_chain.py measure --max-hours 11      # bin_slop = 1.5; one process per pair
python scripts/dr5_chain.py eval && python scripts/dr5_chain.py product && python scripts/dr5_chain.py plots
python scripts/dr5_chain.py exact --max-hours 11        # bin_slop = 0, angle_slop = 0, 16 chunks (resumable)
python scripts/dr5_chain.py assemble && python scripts/dr5_chain.py exact-product && python scripts/dr5_chain.py plots
python scripts/dr5_chain.py compare                     # compare against shipped reference products
python scripts/dr5_chain.py all --max-hours 11 [--no-exact]
```

- **Idempotent & atomic:** Completed pairs/chunks are skipped on restart; outputs write via `.part` files and atomic rename.
- **Time-budgeted exit codes:** `0` complete, `75` budget reached (`--max-hours`, safe to re-run in the next session), `1` failure, `130` interrupted. Create `<runs>/dr5_measure/chain_STOP` to stop cleanly between pairs.
- **Detached execution:** Use `scripts/colab/setup_env.launch(cmd, log)` and `tail(log)` to run multi-hour jobs detached from browser tab state, and `stop(p)` to terminate the full process group cleanly.
- **Data acknowledgement:** When using the KiDS-Legacy DR5 catalogue, acknowledge KiDS and cite Wright et al. (2024, A&A 686, A170) and the KiDS-Legacy release papers listed at <https://kids.strw.leidenuniv.nl/DR5/legacy_wl.php>.

---

## 6. Comparing Results & Troubleshooting

`dr5_chain.py compare` compares your measured pair files and derived COSEBIs products in `$KIDSPIPE_RUNS` against the shipped reference outputs without overwriting them; see [DR5_MEASUREMENT_REPORT.md](DR5_MEASUREMENT_REPORT.md) for the physical agreement criteria.

| Symptom | Cause & Fix |
|---|---|
| First call takes 10–40 s every session | Cold Numba cache; ensure the setup cell runs (`NUMBA_CACHE_DIR` on Drive, clone kept at `/content/kidspipe`). |
| Import errors after `pip install` | Do not install conflicting `numpy` versions; restart the Colab runtime and re-run the setup cell. |
| DR5 pair killed (`exit -9` / `137`) | Out of memory (~5 GB needed for cross pairs); restart runtime, run setup cell, and resume. |
| `status` shows all pairs done immediately | `KIDSPIPE_RUNS` is unset and pointing at shipped `runs/`; run the setup cell. |
| `timing` tests skipped | `timing` tests require $\ge 16$ cores or `KIDSPIPE_TIMING_TESTS=1`; this is expected on Colab. |
| No `mpi4py` / `mpirun` | MPI is optional (`[mpi]` extra) and unnecessary on a single Colab VM; use `--workers`. |
