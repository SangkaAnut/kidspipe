"""Regression and leak test suite for Prompt 12 (Pick C1):
1. Batch cache view detachment (`.base is None`, `pinned_base_bytes == logical_bytes`), `_QT_POOL` recycling, and `_wc` LRU.
2. `_QT_BATCH_POOL` buffer reuse across consecutive `mu_batch` calls and `_clear_limber_caches()` cleanup.
3. Python 3.11 AST syntax across all `src/` and `scripts/` `.py` files + `kidspipe --help` and `kidspipe mcmc` CLI smoke.
4. `DerivedRecorder` LRU eviction, `max_entries=0` no-op, single-call `compute_batch` in `columns()`, `NaN` fallback, and `build_posterior(..., recorder_max=64)`.
5. Non-multiple `n_burn` exact blended covariance, `n_burn=0` safety, and divisible-burn invariance (with optional `/tmp/kidspipe_p12_golden.npz` check).
6. `Posterior` cache-aware rejected-slow-move classification, `log_like` memoization, and `reset_stats()`.
7. `LegacyCosebisModel` precomputed `_nz_splines` parity with fresh `CubicSpline`.
8. `scripts/dr5_chain.py` prune-aware `expected_active_chunk_pairs`, `chunk_progress`, `bins_present(mmap=True)`, `status`, `exact`, and `assemble` (both `manifest.json` and `chunk_caps.json`-only states).
9. Zero `ResourceWarning`s and constant `/proc/self/fd` count across 20 calls to `chains.load_chain`, `a1check.load_null`, and `dr5_measure_xi_unordered.load_ours`.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import types
import warnings

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

from kidspipe import api, params
from kidspipe._compat import trapezoid
from kidspipe.inference import chains, mcmc
from kidspipe.inference.posterior import ParamBlocks, Posterior, SimpleParams
from kidspipe.legacy.data import N_BIN as LEGACY_N_BIN
from kidspipe.legacy.model import LegacyCosebisModel, LegacyOptions
from kidspipe.likelihood.gauss import GaussianLikelihood
from kidspipe.measure import a1check
from kidspipe.params import PARAM_NAMES
from kidspipe.theory import limber as limber_mod
from kidspipe.theory.model import CosmicShearModel

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_NPZ = Path("/tmp/kidspipe_p12_golden.npz")
_IDX = {n: i for i, n in enumerate(PARAM_NAMES)}


def _python_env() -> dict[str, str]:
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("NUMBA_NUM_THREADS", "4")
    return env


def _load_script_module(mod_name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None, f"Could not load spec for {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _in_box_sobol_thetas(n: int = 24, seed: int = 19) -> np.ndarray:
    """Deterministic in-box, in-bounds 14-D Sobol draws with omch2 in [0.04, 0.30]."""
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    sob = qmc.Sobol(d=14, scramble=True, seed=seed).random_base2(m=m)[:n]
    th = params.prior_transform(sob)
    th[:, 0] = 0.04 + (0.30 - 0.04) * sob[:, 0]
    return th


def _array_retention_bytes(arrays: list[np.ndarray]) -> tuple[int, int, int]:
    """Return ``(logical_bytes, pinned_base_bytes, n_views_with_base)`` for a list of arrays."""
    logical = 0
    n_views = 0
    roots: dict[int, int] = {}
    for arr in arrays:
        logical += int(arr.nbytes)
        if arr.base is not None:
            n_views += 1
        root = arr
        while isinstance(root.base, np.ndarray):
            root = root.base
        roots[id(root)] = int(root.nbytes)
    return logical, sum(roots.values()), n_views


def _assert_emu_cache_detached(backend) -> None:
    assert len(backend._emu_cache) > 0
    assert len(backend._emu_cache) <= backend.cache_size
    all_arrays: list[np.ndarray] = []
    for entry in backend._emu_cache.values():
        entry_arrays = [entry.pk_ref, entry.pk_cb_ref, entry.s8.integ, entry.chi, entry.ez]
        for arr in entry_arrays:
            assert isinstance(arr, np.ndarray)
            assert arr.base is None, f"cached _EmuEntry array still pins a base of {getattr(arr.base, 'nbytes', '?')} B"
        logical, pinned, n_views = _array_retention_bytes(entry_arrays)
        assert n_views == 0
        assert pinned == logical
        all_arrays.extend(entry_arrays)
    logical_all, pinned_all, n_views_all = _array_retention_bytes(all_arrays)
    assert n_views_all == 0
    assert pinned_all == logical_all


def _assert_stage2_detached(model: CosmicShearModel) -> None:
    assert len(model._stage2) > 0
    assert len(model._stage2) <= model._cache_size
    all_arrays: list[np.ndarray] = []
    for lim, _der in model._stage2.values():
        entry_arrays = [
            lim._zf,
            lim._chif,
            lim.z,
            lim.chi,
            lim.dchidz,
            lim.w,
            lim.inv_chi,
            lim.D,
            lim.Qt,
        ]
        for arr in entry_arrays:
            assert isinstance(arr, np.ndarray)
            assert arr.base is None, f"cached Limber array still pins a base of {getattr(arr.base, 'nbytes', '?')} B"
        logical, pinned, n_views = _array_retention_bytes(entry_arrays)
        assert n_views == 0
        assert pinned == logical
        all_arrays.extend(entry_arrays)
    logical_all, pinned_all, n_views_all = _array_retention_bytes(all_arrays)
    assert n_views_all == 0
    assert pinned_all == logical_all


# =============================================================================================
# 1. Batch cache view detachment, _QT_POOL recycling, and _wc LRU
# =============================================================================================
def test_batch_cache_view_detachment_qt_pool_and_wc_lru():
    limber_mod._clear_limber_caches()
    try:
        thetas = _in_box_sobol_thetas(24, seed=19)
        model = CosmicShearModel(
            fidelity="fast",
            pnl_backend="hmcode",
            z_grid="spec",
            linear_backend="emulator",
            nthreads=4,
            cache_size=4,
        )
        assert model.linear.cache_size < 16
        assert model._cache_size == 4

        # First batch larger than both linear.cache_size (8) and model._cache_size (4)
        mu1 = model.mu_batch(thetas[:16])
        assert mu1.shape == (16, 195)
        _assert_emu_cache_detached(model.linear)
        _assert_stage2_detached(model)

        # Second batch of fresh cosmologies evicts all 4 previous _stage2 entries -> recycles Qt into _QT_POOL
        mu2 = model.mu_batch(thetas[16:24])
        assert mu2.shape == (8, 195)
        gc.collect()
        assert len(limber_mod._QT_POOL) > 0, "evicted _stage2 Limber entries did not recycle Qt into _QT_POOL"
        _assert_emu_cache_detached(model.linear)
        _assert_stage2_detached(model)

        # Verify CosmicShearModel._wc is an OrderedDict LRU capped at 64 (never cleared to 0)
        assert isinstance(model._wc, OrderedDict)
        model._wc.clear()
        base = thetas[23].copy()  # already MRU in _stage2 -> fast stage-2 hits only
        dz_idx = _IDX["dz1"]

        def _row_with_dz(k: int) -> np.ndarray:
            r = base.copy()
            r[dz_idx] = -0.02 + 5e-4 * k
            return r

        def _dz_key(r: np.ndarray) -> tuple[float, ...]:
            return tuple(float(r[_IDX[f"dz{i}"]]) for i in range(1, 6))

        rows_64 = np.stack([_row_with_dz(k) for k in range(64)])
        model.mu_batch(rows_64)
        assert len(model._wc) == 64

        # Touch key 0 via scalar mu() so it moves to MRU end and survives subsequent evictions
        key0 = _dz_key(rows_64[0])
        key1 = _dz_key(rows_64[1])
        model.mu(rows_64[0])
        assert list(model._wc.keys())[-1] == key0

        rows_extra = np.stack([_row_with_dz(k) for k in range(64, 70)])
        model.mu_batch(rows_extra)
        assert len(model._wc) == 64, "model._wc must stay capped at 64 via LRU eviction rather than clearing to 0"
        assert key0 in model._wc, "recently accessed dz key should be retained by LRU"
        assert key1 not in model._wc, "least-recently-used dz key should be evicted"
        assert _dz_key(rows_extra[-1]) in model._wc
    finally:
        limber_mod._clear_limber_caches()


# =============================================================================================
# 2. _QT_BATCH_POOL buffer reuse & cleanup
# =============================================================================================
def test_qt_batch_pool_reuse_and_cleanup():
    limber_mod._clear_limber_caches()
    assert len(limber_mod._QT_BATCH_POOL) == 0
    try:
        thetas = _in_box_sobol_thetas(12, seed=29)
        model = CosmicShearModel(
            fidelity="fast",
            pnl_backend="hmcode",
            z_grid="reduced",
            n_ell=100,
            n_nodes=300,
            linear_backend="emulator",
            nthreads=4,
            cache_size=2,
        )

        model.mu_batch(thetas[:4], limber_block_size=4)
        assert len(limber_mod._QT_BATCH_POOL) >= 1
        pooled_buf = limber_mod._QT_BATCH_POOL[-1]
        pooled_id = id(pooled_buf)
        pooled_shape = pooled_buf.shape
        assert pooled_buf.base is None
        assert pooled_shape == (4, 300, 100)
        del pooled_buf

        # Second call on fresh misses of same size must reuse the exact pooled buffer object
        model.mu_batch(thetas[4:8], limber_block_size=4)
        assert len(limber_mod._QT_BATCH_POOL) >= 1
        assert id(limber_mod._QT_BATCH_POOL[-1]) == pooled_id
        assert limber_mod._QT_BATCH_POOL[-1].shape == pooled_shape

        # Third call on smaller batch of fresh misses also reuses the same pooled buffer
        model.mu_batch(thetas[8:10], limber_block_size=4)
        assert len(limber_mod._QT_BATCH_POOL) >= 1
        assert id(limber_mod._QT_BATCH_POOL[-1]) == pooled_id
    finally:
        limber_mod._clear_limber_caches()
    assert len(limber_mod._QT_BATCH_POOL) == 0


# =============================================================================================
# 3. Python 3.11 AST syntax & CLI smoke tests
# =============================================================================================
def test_ast_parse_all_python_sources():
    py_files = sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")))
    assert len(py_files) >= 50
    errors: list[tuple[str, str]] = []
    for path in py_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append((str(path.relative_to(ROOT)), repr(exc)))
    assert not errors, f"Syntax errors detected: {errors}"


def test_cli_help_and_mcmc_smoke(tmp_path):
    env = _python_env()
    help_proc = subprocess.run(
        [sys.executable, "-m", "kidspipe", "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert help_proc.returncode == 0, help_proc.stdout + help_proc.stderr
    assert "mcmc" in help_proc.stdout

    out_dir = tmp_path / "mcmc_smoke"
    mcmc_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kidspipe",
            "mcmc",
            "--method",
            "blocked",
            "--z-grid",
            "reduced",
            "--n-ell",
            "100",
            "--n-nodes",
            "300",
            "--cycles",
            "2",
            "--burn",
            "1",
            "--chains",
            "1",
            "--workers",
            "1",
            "--rep-medium",
            "1",
            "--rep-fast",
            "1",
            "--seed",
            "5",
            "--out",
            str(out_dir),
            "--quiet",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert mcmc_proc.returncode == 0, mcmc_proc.stdout + mcmc_proc.stderr
    assert (out_dir / "chain.npz").is_file()
    assert (out_dir / "chain.txt").is_file()
    assert (out_dir / "mcmc_summary.json").is_file()


# =============================================================================================
# 4. DerivedRecorder LRU + batched columns() + NaN fallback + build_posterior(recorder_max=64)
# =============================================================================================
class _SpyLinear:
    def __init__(self) -> None:
        self.scalar_calls = 0
        self.batch_calls = 0
        self.last_batch_len = 0

    @staticmethod
    def _eval_one(omch2: float, ombh2: float, h: float, n_s: float, ln_as: float):
        if omch2 <= 0.0 or not math.isfinite(omch2):
            raise ValueError(f"invalid omch2={omch2}")
        omega_m = (omch2 + ombh2) / (h * h)
        sigma8 = 0.7 + 0.1 * (ln_as - 3.0) + 0.05 * (n_s - 0.96) + 0.2 * omch2
        s8 = sigma8 * math.sqrt(omega_m / 0.3)
        return types.SimpleNamespace(sigma8_0=float(sigma8), omega_m=float(omega_m), S8=float(s8))

    def compute(self, omch2, ombh2, h, n_s, ln_as):
        self.scalar_calls += 1
        return self._eval_one(float(omch2), float(ombh2), float(h), float(n_s), float(ln_as))

    def compute_batch(self, arr):
        self.batch_calls += 1
        pts = np.atleast_2d(np.asarray(arr, dtype=np.float64))
        self.last_batch_len = len(pts)
        return [self._eval_one(*row[:5]) for row in pts]


class _SpyModel:
    def __init__(self) -> None:
        self.linear = _SpyLinear()
        self._tls = threading.local()
        self.last_derived: dict[str, float] = {}

    def mu(self, theta):
        th = np.asarray(theta, dtype=np.float64)
        lin = self.linear._eval_one(*th[:5])
        self.last_derived = {"sigma8": lin.sigma8_0, "omega_m": lin.omega_m, "S8": lin.S8}
        return np.zeros(195, dtype=np.float64)

    def mu_batch(self, thetas):
        th = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        ders = []
        for row in th:
            lin = self.linear._eval_one(*row[:5])
            ders.append({"sigma8": lin.sigma8_0, "omega_m": lin.omega_m, "S8": lin.S8})
        self.last_derived = ders[-1]
        self._tls.last_derived_batch = ders
        return np.zeros((len(th), 195), dtype=np.float64)


def test_derived_recorder_lru_batch_columns_nan_fallback_and_build_posterior():
    stub = _SpyModel()
    rec = api.DerivedRecorder(stub, max_entries=5)
    assert isinstance(rec.table, OrderedDict)

    def _theta(k: int, omch2: float | None = None) -> np.ndarray:
        t = api.preset("test").copy()
        t[0] = (0.10 + 0.01 * k) if omch2 is None else omch2
        return t

    pts = [_theta(k) for k in range(6)]
    for p in pts[:5]:
        rec.mu(p)
    assert len(rec.table) == 5

    # Hit pts[0] -> move_to_end so pts[1] becomes the oldest entry to be evicted
    k0 = api.DerivedRecorder._key(pts[0])
    k1 = api.DerivedRecorder._key(pts[1])
    k5 = api.DerivedRecorder._key(pts[5])
    d0 = rec.lookup(pts[0])
    assert np.isfinite(d0["S8"])
    assert list(rec.table.keys())[-1] == k0

    rec.mu(pts[5])
    assert len(rec.table) == 5
    assert k0 in rec.table
    assert k5 in rec.table
    assert k1 not in rec.table

    # max_entries=0 must be a pure no-op on storage
    rec_zero = api.DerivedRecorder(stub, max_entries=0)
    rec_zero.mu(pts[0])
    rec_zero.lookup(pts[1])
    assert len(rec_zero.table) == 0

    # columns(): deduplicate rows, hit cache for cached row, invoke compute_batch ONCE for missing rows
    stub_b = _SpyModel()
    rec_b = api.DerivedRecorder(stub_b, max_entries=10)
    rec_b.mu(pts[0])  # cached
    stub_b.linear.scalar_calls = 0
    stub_b.linear.batch_calls = 0

    batch_rows = np.stack([pts[0], pts[1], pts[2], pts[1], pts[3], pts[2]])
    cols = rec_b.columns(batch_rows)
    assert cols.shape == (6, 3)
    assert stub_b.linear.batch_calls == 1
    assert stub_b.linear.last_batch_len == 3
    assert stub_b.linear.scalar_calls == 0
    np.testing.assert_array_equal(cols[1], cols[3])
    np.testing.assert_array_equal(cols[2], cols[5])
    for i, row in enumerate(batch_rows):
        ref = stub_b.linear._eval_one(*row[:5])
        np.testing.assert_allclose(cols[i], [ref.sigma8_0, ref.omega_m, ref.S8], rtol=0.0, atol=1e-15)

    # Empty input returns (0, 3)
    empty_cols = rec_b.columns(np.empty((0, 14)))
    assert empty_cols.shape == (0, 3)

    # NaN fallback when compute_batch raises on an invalid/out-of-range row
    stub_err = _SpyModel()
    rec_err = api.DerivedRecorder(stub_err, max_entries=10)
    bad_row = _theta(99, omch2=-0.5)
    mixed = np.stack([pts[0], bad_row, pts[1]])
    cols_mixed = rec_err.columns(mixed)
    assert stub_err.linear.batch_calls == 1
    assert stub_err.linear.scalar_calls == 3  # per-key fallback via lookup()
    assert rec_err.last_error is not None
    assert np.all(np.isfinite(cols_mixed[0]))
    assert np.all(np.isnan(cols_mixed[1]))
    assert np.all(np.isfinite(cols_mixed[2]))

    # build_posterior forwards recorder_max
    post = api.build_posterior(model=stub, likelihood=GaussianLikelihood(), recorder_max=64)
    assert post.recorder is not None
    assert post.recorder.max_entries == 64


# =============================================================================================
# 5. Non-multiple n_burn exact blended covariance, n_burn=0, & divisible-burn invariance
# =============================================================================================
def _toy_4d_gaussian():
    cov_true = np.array(
        [
            [1.0, 0.3, -0.1, 0.05],
            [0.3, 0.8, 0.2, -0.1],
            [-0.1, 0.2, 0.6, 0.15],
            [0.05, -0.1, 0.15, 0.5],
        ],
        dtype=np.float64,
    )
    prec_true = np.linalg.inv(cov_true)
    mean_true = np.array([0.2, -0.3, 0.5, -0.1], dtype=np.float64)

    def toy_lp(x: np.ndarray) -> float:
        d = x - mean_true
        return -0.5 * float(d @ prec_true @ d)

    x0 = np.zeros(4, dtype=np.float64)
    cov0 = 0.25 * np.eye(4, dtype=np.float64)
    sched = [(np.array([0, 1]), 1), (np.array([2, 3]), 3)]
    return toy_lp, x0, cov0, sched


def _welford_blended_cov(x0: np.ndarray, burn_samples: np.ndarray, cov0: np.ndarray, w: float) -> np.ndarray:
    pts = [np.asarray(x0, dtype=np.float64)] + [np.asarray(row, dtype=np.float64) for row in burn_samples]
    d = len(x0)
    mean = np.zeros(d, dtype=np.float64)
    m2 = np.zeros((d, d), dtype=np.float64)
    n = 0
    for pt in pts:
        n += 1
        dx = pt - mean
        mean += dx / n
        m2 += np.outer(dx, pt - mean)
    c_emp = m2 / max(n - 1, 1)
    return (w * cov0 + n * c_emp) / (w + n)


def test_mcmc_non_multiple_burn_exact_cov_zero_burn_and_golden():
    toy_lp, x0, cov0, sched = _toy_4d_gaussian()
    w = 100.0

    # Non-multiple n_burn = 35, adapt_every = 25 -> exact 36-point Welford blended covariance
    res_am = mcmc.adaptive_metropolis(
        toy_lp, x0, n_steps=20, n_burn=35, cov0=cov0, seed=13, adapt_every=25, cov_prior_weight=w
    )
    assert res_am.burn_samples.shape == (35, 4)
    assert res_am.samples.shape == (20, 4)
    exp_am_cov = _welford_blended_cov(x0, res_am.burn_samples, cov0, w)
    np.testing.assert_allclose(res_am.cov, exp_am_cov, rtol=0.0, atol=1e-14)

    res_bm = mcmc.blocked_metropolis(
        toy_lp, x0, sched, n_cycles=20, n_burn_cycles=35, cov0=cov0, seed=13, adapt_every=25, cov_prior_weight=w
    )
    assert res_bm.burn_samples.shape == (35, 4)
    assert res_bm.samples.shape == (20, 4)
    exp_bm_cov = _welford_blended_cov(x0, res_bm.burn_samples, cov0, w)
    np.testing.assert_allclose(res_bm.cov, exp_bm_cov, rtol=0.0, atol=1e-14)

    # Zero burn-in works cleanly for both samplers (and leaves proposal cov at cov0)
    res_am0 = mcmc.adaptive_metropolis(toy_lp, x0, n_steps=15, n_burn=0, cov0=cov0, seed=17, adapt_every=25)
    assert res_am0.burn_samples.shape == (0, 4) and res_am0.samples.shape == (15, 4)
    np.testing.assert_array_equal(res_am0.cov, cov0)

    res_bm0 = mcmc.blocked_metropolis(toy_lp, x0, sched, n_cycles=15, n_burn_cycles=0, cov0=cov0, seed=17, adapt_every=25)
    assert res_bm0.burn_samples.shape == (0, 4) and res_bm0.samples.shape == (15, 4)
    np.testing.assert_array_equal(res_bm0.cov, cov0)

    # Divisible-burn determinism (n_burn = 50, adapt_every = 25, seed = 7) & optional golden bit-identity
    res_am_50 = mcmc.adaptive_metropolis(toy_lp, x0, n_steps=100, n_burn=50, cov0=cov0, seed=7, adapt_every=25)
    res_am_50_dup = mcmc.adaptive_metropolis(toy_lp, x0, n_steps=100, n_burn=50, cov0=cov0, seed=7, adapt_every=25)
    np.testing.assert_array_equal(res_am_50.samples, res_am_50_dup.samples)
    np.testing.assert_array_equal(res_am_50.cov, res_am_50_dup.cov)

    res_bm_50 = mcmc.blocked_metropolis(toy_lp, x0, sched, n_cycles=60, n_burn_cycles=50, cov0=cov0, seed=7, adapt_every=25)
    res_bm_50_dup = mcmc.blocked_metropolis(toy_lp, x0, sched, n_cycles=60, n_burn_cycles=50, cov0=cov0, seed=7, adapt_every=25)
    np.testing.assert_array_equal(res_bm_50.samples, res_bm_50_dup.samples)
    np.testing.assert_array_equal(res_bm_50.cov, res_bm_50_dup.cov)

    if GOLDEN_NPZ.is_file():
        with np.load(GOLDEN_NPZ) as g:
            np.testing.assert_array_equal(res_am_50.samples, g["am_samples"])
            np.testing.assert_array_equal(res_am_50.cov, g["am_cov"])
            np.testing.assert_array_equal(res_bm_50.samples, g["bm_samples"])
            np.testing.assert_array_equal(res_bm_50.cov, g["bm_cov"])


# =============================================================================================
# 6. Posterior cache-aware rejected-slow-move classification & log_like memoization
# =============================================================================================
class _CountingBlockModel:
    def __init__(self, slow_cache: int = 4, s2_cache: int = 4) -> None:
        self.linear = types.SimpleNamespace(cache_size=slow_cache)
        self._cache_size = s2_cache
        self.calls = 0

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.asarray(theta, dtype=np.float64)


def test_posterior_cache_aware_move_classification_and_log_like_memo():
    names = ["s0", "s1", "m0", "m1", "f0", "f1"]
    p = SimpleParams(names, [[-5.0, 5.0]] * len(names))
    blocks = ParamBlocks.from_names(names, slow=["s0", "s1"], medium=["m0", "m1"], fast=["f0", "f1"])
    model = _CountingBlockModel(slow_cache=4, s2_cache=4)
    post = Posterior(model, lambda mu: -0.5 * float(np.sum(mu ** 2)), p, blocks=blocks, memo=True)

    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y_rej = np.array([1.2, -0.4, 0.0, 0.0, 0.0, 0.0])   # rejected slow move
    x0_fast = np.array([0.0, 0.0, 0.0, 0.0, 0.5, -0.5])  # fast move from x0 after rejected slow move
    x0_med = np.array([0.0, 0.0, 0.3, -0.2, 0.5, -0.5])  # medium move with cached slow coords

    assert np.isfinite(post.log_like(x0))
    assert np.isfinite(post.log_like(y_rej))
    assert np.isfinite(post.log_like(x0_fast))
    assert post.stats.by_kind_n["slow"] == 2
    assert post.stats.by_kind_n["fast"] == 1

    assert np.isfinite(post.log_like(x0_med))
    assert post.stats.by_kind_n["medium"] == 1

    # Consecutive log_like(x0) memoization
    post.reset_stats()
    model.calls = 0
    ll1 = post.log_like(x0)
    assert model.calls == 1
    assert post.stats.n_memo_hits == 0

    ll2 = post.log_like(x0)
    assert ll2 == ll1
    assert model.calls == 1
    assert post.stats.n_memo_hits == 1

    # eval(x0) immediately after log_like(x0) reuses _memo_like_val without re-calling model
    lp3, ll3 = post.eval(x0)
    assert ll3 == ll1
    assert np.isfinite(lp3)
    assert model.calls == 1
    assert post.stats.n_memo_hits == 2

    # reset_stats() clears all recent caches, memos, and counters
    post.reset_stats()
    assert len(post._recent_slow) == 0
    assert len(post._recent_s2) == 0
    assert post._memo_like_theta is None
    assert post._memo_like_val is None
    assert post._memo_theta is None
    assert post._memo_val is None
    assert post.stats.n_memo_hits == 0
    assert post.stats.n_like == 0


# =============================================================================================
# 7. LegacyCosebisModel precomputed _nz_splines parity
# =============================================================================================
def test_legacy_cosebis_precomputed_nz_splines_parity(tmp_path):
    opts_cubic = LegacyOptions(nz_interp="cubic", n_modes=1, n_ell=16, ell_max=500.0, lmax_int=500.0)
    model = LegacyCosebisModel(options=opts_cubic, nthreads=1, cache_dir=tmp_path / "cache_cubic")
    assert model._nz_splines is not None
    assert len(model._nz_splines) == LEGACY_N_BIN
    assert all(isinstance(sp, CubicSpline) for sp in model._nz_splines)

    z = model.z_nz
    for dz in (
        np.zeros(LEGACY_N_BIN, dtype=np.float64),
        np.array([0.012, -0.018, 0.009, -0.007, 0.015, -0.011], dtype=np.float64),
    ):
        got = model.shifted_nz(dz)
        ref = np.empty_like(model.nz0)
        for i in range(LEGACY_N_BIN):
            zq = z - opts_cubic.dz_sign * dz[i]
            v = CubicSpline(z, model.nz0[i])(zq)
            v = np.where((zq >= z[0]) & (zq <= z[-1]), v, 0.0)
            ref[i] = v / trapezoid(v, z)
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-15)

    opts_lin = LegacyOptions(nz_interp="linear", n_modes=1, n_ell=16, ell_max=500.0, lmax_int=500.0)
    model_lin = LegacyCosebisModel(options=opts_lin, nthreads=1, cache_dir=tmp_path / "cache_lin", filters=model.filters)
    assert model_lin._nz_splines is None


# =============================================================================================
# 8. scripts/dr5_chain.py prune-aware status, exact, and assemble
# =============================================================================================
def _write_synthetic_chunk(path: Path, *, fold: float = 1.0, nbins: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    r_nom = np.geomspace(2.5, 250.0, nbins)
    np.savez(
        path,
        r_nom=r_nom,
        meanr=r_nom.copy(),
        xip=np.full(nbins, 1.0e-5, dtype=np.float64),
        xim=np.full(nbins, 2.0e-6, dtype=np.float64),
        xip_im=np.zeros(nbins, dtype=np.float64),
        xim_im=np.zeros(nbins, dtype=np.float64),
        varxi=np.full(nbins, 1.0e-12, dtype=np.float64),
        npairs=np.full(nbins, 100.0, dtype=np.float64),
        weight=np.full(nbins, 50.0, dtype=np.float64),
        fold=np.float64(fold),
        bin_slop=np.float64(0.0),
        angle_slop=np.float64(0.0),
    )


def _populate_pruned_tree(runs_dir: Path, dr5_chain, *, mode: str, nchunks: int = 2) -> Path:
    """Create a 21-pair pruned chunk tree where only diagonal chunk-pairs (0,0) and (1,1) are active."""
    chunks_root = runs_dir / "dr5_measure" / "xi_chunked"
    chunks_root.mkdir(parents=True, exist_ok=True)
    azp: dict[str, list[list[int]]] = {}
    for p in dr5_chain.PAIRS:
        name = dr5_chain.pname(p)
        pdir = chunks_root / "chunks" / name
        _write_synthetic_chunk(pdir / "c00_00.npz", fold=1.0)
        _write_synthetic_chunk(pdir / "c01_01.npz", fold=1.0)
        azp[name] = [[0, 1]] if p[0] == p[1] else [[0, 1], [1, 0]]

    if mode == "manifest":
        (chunks_root / "manifest.json").write_text(
            json.dumps({"nchunks": nchunks, "nbins": 4, "analytically_zero_pairs": azp}, indent=2)
        )
    elif mode == "caps_only":
        # Antipodal caps (separation pi >> 5 deg): (0,1) and (1,0) are analytically zero
        caps = [
            {"chunk": 0, "centre": [1.0, 0.0, 0.0], "radius_rad": 0.01, "nobj": 100, "empty": False},
            {"chunk": 1, "centre": [-1.0, 0.0, 0.0], "radius_rad": 0.01, "nobj": 100, "empty": False},
        ]
        payload = {
            "version": 1,
            "nchunks": nchunks,
            "bins": {str(b): {"nobj": 200, "caps": caps} for b in range(1, dr5_chain.NBIN + 1)},
        }
        (chunks_root / "chunk_caps.json").write_text(json.dumps(payload, indent=2))
    else:
        raise ValueError(f"unknown mode: {mode}")
    return chunks_root


def test_dr5_chain_prune_aware_status_exact_and_assemble(tmp_path):
    dr5_chain = _load_script_module("dr5_chain_test_mod", "scripts/dr5_chain.py")
    env = _python_env()
    script = str(ROOT / "scripts" / "dr5_chain.py")

    # Verify bins_present(..., mmap=True) accepts bin{k}/ra.npy without bin{k}.npz
    mmap_work = tmp_path / "mmap_work"
    for b in range(dr5_chain.NBIN):
        d = mmap_work / f"bin{b}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "ra.npy", np.array([1.0, 2.0], dtype=np.float64))
    assert dr5_chain.bins_present(mmap_work, mmap=False) == []
    assert dr5_chain.bins_present(mmap_work, mmap=True) == [1, 2, 3, 4, 5, 6]

    for mode in ("manifest", "caps_only"):
        runs_dir = tmp_path / f"runs_{mode}"
        work_dir = tmp_path / f"work_{mode}"
        work_dir.mkdir(parents=True, exist_ok=True)
        cat_path = tmp_path / f"missing_{mode}.fits"
        chunks_root = _populate_pruned_tree(runs_dir, dr5_chain, mode=mode, nchunks=2)

        # Direct API checks: expected_active_chunk_pairs & chunk_progress
        args = dr5_chain.build_parser().parse_args(
            ["status", "--runs-dir", str(runs_dir), "--work-dir", str(work_dir), "--catalogue", str(cat_path), "--nchunks", "2"]
        )
        cfg = dr5_chain.Cfg(args)
        for p in dr5_chain.PAIRS:
            assert dr5_chain.expected_active_chunk_pairs(cfg, p) == {(0, 0), (1, 1)}
            n_done, n_exp, frac, complete = dr5_chain.chunk_progress(cfg, p)
            assert (n_done, n_exp, frac, complete) == (2, 2, 1.0, True)

        # With --no-prune, pruned tree must appear incomplete (2/3 for auto, 2/4 for cross)
        args_np = dr5_chain.build_parser().parse_args(
            ["status", "--runs-dir", str(runs_dir), "--work-dir", str(work_dir), "--catalogue", str(cat_path), "--nchunks", "2", "--no-prune"]
        )
        cfg_np = dr5_chain.Cfg(args_np)
        assert dr5_chain.expected_active_chunk_pairs(cfg_np, (1, 1)) is None
        nd_np, nexp_np, _fr_np, comp_np = dr5_chain.chunk_progress(cfg_np, (1, 1))
        assert (nd_np, nexp_np, comp_np) == (2, 3, False)

        common_cli = [
            "--runs-dir",
            str(runs_dir),
            "--work-dir",
            str(work_dir),
            "--catalogue",
            str(cat_path),
            "--nchunks",
            "2",
        ]

        # status --json
        st_proc = subprocess.run(
            [sys.executable, script, "status", *common_cli, "--json"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert st_proc.returncode == 0, st_proc.stdout + st_proc.stderr
        summary = json.loads(st_proc.stdout.strip().splitlines()[-1])
        assert summary["exact_done"] == 21

        # exact: all 21 pairs already complete -> exits 0 without spawning measurement work
        ex_proc = subprocess.run(
            [sys.executable, script, "exact", *common_cli],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert ex_proc.returncode == 0, ex_proc.stdout + ex_proc.stderr
        assert "21/21 pairs complete, 0 to do" in ex_proc.stdout

        # assemble: passes completeness gate and exits 0 (and produces 21 assembled npz files when manifest present)
        asm_proc = subprocess.run(
            [sys.executable, script, "assemble", *common_cli],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert asm_proc.returncode == 0, asm_proc.stdout + asm_proc.stderr
        assert "still incomplete" not in asm_proc.stderr
        if mode == "manifest":
            asm_dir = chunks_root / "assembled" / "ns"
            assert (asm_dir / "index.json").is_file()
            for p in dr5_chain.PAIRS:
                assert (asm_dir / f"{dr5_chain.pname(p)}.npz").is_file()


# =============================================================================================
# 9. Zero ResourceWarnings & constant /proc/self/fd count across 20 NPZ loads
# =============================================================================================
def test_npz_loaders_zero_resource_warnings_and_constant_fd_count(tmp_path):
    unordered_mod = _load_script_module("dr5_unordered_test_mod", "scripts/dr5_measure_xi_unordered.py")

    # Synthetic chain npz
    chain_obj = chains.Chain(
        samples=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64),
        names=("a", "b"),
        weights=np.array([0.2, 0.3, 0.5], dtype=np.float64),
        log_post=np.array([-1.0, -0.5, -0.2], dtype=np.float64),
        log_like=np.array([-0.8, -0.3, -0.1], dtype=np.float64),
        meta={"source": "unit_test"},
    )
    chain_npz, _ = chains.save_chain(tmp_path / "toy_chain", chain_obj)

    # Synthetic null npz
    null_path = tmp_path / "toy_null.npz"
    a1check.save_null(
        null_path,
        {
            "sortedD": np.linspace(0.0, 1.0, 12, dtype=np.float64).reshape(4, 3),
            "method": "max",
            "size": 0.01,
            "thr": {"fisher": 1.25, "minp": 0.05},
        },
    )

    # Synthetic unordered xi npz
    xi_path = tmp_path / "toy_xi.npz"
    np.savez(
        xi_path,
        r_nom=np.array([5.0, 10.0, 20.0], dtype=np.float64),
        xip=np.array([1e-5, 5e-6, 2e-6], dtype=np.float64),
        xim=np.array([2e-6, 1e-6, 5e-7], dtype=np.float64),
        npairs=np.array([100.0, 200.0, 300.0], dtype=np.float64),
        weight=np.array([50.0, 100.0, 150.0], dtype=np.float64),
        pairing=np.array("unordered"),
    )

    has_proc_fd = os.path.isdir("/proc/self/fd")
    gc.collect()
    fd_before = len(os.listdir("/proc/self/fd")) if has_proc_fd else None

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        kept = []
        for _ in range(20):
            c = chains.load_chain(chain_npz)
            n = a1check.load_null(null_path)
            o, ordered = unordered_mod.load_ours(xi_path)
            assert c.samples.shape == (3, 2)
            assert n["method"] == "max" and n["sortedD"].shape == (4, 3)
            assert ordered is False and o["xip"].shape == (3,)
            kept.append((c, n, o))

        # Check FD count BEFORE releasing returned objects or running gc.collect()
        if has_proc_fd:
            fd_during = len(os.listdir("/proc/self/fd"))
            assert fd_during == fd_before, f"FD leak detected during 20x loads: {fd_before} -> {fd_during}"

        del kept
        gc.collect()

        if has_proc_fd:
            fd_after = len(os.listdir("/proc/self/fd"))
            assert fd_after == fd_before, f"FD count drifted after gc: {fd_before} -> {fd_after}"
