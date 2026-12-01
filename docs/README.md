# kidspipe Documentation

Documentation for `kidspipe`, a pure-Python cosmic-shear inference and measurement pipeline for KiDS KV450 and KiDS-Legacy (DR5).

---

## Science & Results

| Document | Description |
|---|---|
| [SCIENCE.md](SCIENCE.md) | Mathematical specification, physical model (CAMB, HMcode-2016/2020, NLA intrinsic alignments, Limber projection, Hankel $\xi_\pm$, COSEBIs $E_n / B_n$), priors, and module map |
| [RESULTS.md](RESULTS.md) | KV450 cosmic-shear $\xi_\pm$ and COSEBIs ($E_n$) inference results: MAP, blocked-Metropolis MCMC, `nautilus` nested sampling, and systematic sensitivity |
| [KIDS_LEGACY_VALIDATION.md](KIDS_LEGACY_VALIDATION.md) | Validation of `kidspipe.legacy` COSEBIs ($E_n$ modes 1–6) against the official KiDS-Legacy release and MCMC/nested chains |
| [DR5_MEASUREMENT_REPORT.md](DR5_MEASUREMENT_REPORT.md) | Measurement of $\xi_\pm$ and COSEBIs ($E_n, B_n$) from the 40.9M-galaxy KiDS-Legacy (DR5) shear catalogue (`bin_slop = 1.5` and exact `bin_slop = 0`), shear conventions, and verification checks |
| [PIPELINE_ARCHITECTURE_COMPARISON.pdf](PIPELINE_ARCHITECTURE_COMPARISON.pdf) | Technical report comparing `kidspipe` against `kcap` / CosmoSIS ([LaTeX source](PIPELINE_ARCHITECTURE_COMPARISON.tex), [figures](figs/)) |

---

## Usage & Operations

| Document | Description |
|---|---|
| [USAGE.md](USAGE.md) | CLI commands (`check`, `loglike`, `map`, `mcmc`, `nested`, `bench`), parameter vector, MPI execution, and Python API |
| [COLAB.md](COLAB.md) | Running `kidspipe` on Google Colab with Google Drive persistence and resumable DR5 stages |
| [COMPATIBILITY.md](COMPATIBILITY.md) | Supported Python, NumPy, Numba, and CAMB versions, numerical differences across CAMB 1.x/2.x, and BLAS thread configuration |
| [PERFORMANCE.md](PERFORMANCE.md) | Per-move cost breakdown, thread scaling, emulator accuracy budgets, memory footprint, and expected sampling runtimes |

---

## Related Guides

- [Repository README](../README.md) — installation, quick start, capabilities, and data sources
- [data/README.md](../data/README.md) — shipped KV450, COSEBIs, KiDS-Legacy, and emulator datasets
- [scripts/README.md](../scripts/README.md) — driver scripts for KV450 chains, Legacy validation, and DR5 catalogue processing
- [runs/dr5_maps/README.md](../runs/dr5_maps/README.md) — DR5 weak-lensing HEALPix map summaries (`nside` 128, 256, 1024)
