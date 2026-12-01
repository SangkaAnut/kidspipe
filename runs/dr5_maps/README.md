# DR5 HEALPix maps

Maps of the KiDS-Legacy (DR5) shear catalogue on HEALPix grids, made by `scripts/dr5_healpix_maps.py` in kidspipe
(<https://github.com/SangkaAnut/kidspipe>). `docs/MAPS.md` gives the method, the validation and the results; this file describes the files.

Made on 2026-11-30 (code as of commit b181a83) with numpy 1.26.4 and healpy 1.18.0; TreeCorr 5.1.4 only for the cross-checks stored in the
tangential-shear JSON.

## Folders

| folder | pixel size | role | aperture radii | kappa smoothing (FWHM) | gamma_t profile | maps on disk |
|---|---|---|---|---|---|---|
| `nside256/` | 13.7' | default | 45, 90, 180' | 30' | 30-180', 6 bins | 65 MB |
| `nside128/` | 27.5' | coarse option | 90, 180' | 60' | 60-360', 6 bins | 15 MB |
| `nside1024/` | 3.4' | reference for cluster scales | 6, 12.5, 25, 45' | 10' | 2-60', 8 bins | 1.1 GB |

The pixel size is the square root of the pixel area. At nside 256 and 128 the scales follow from it: aperture radius >= 3 pixels, FWHM >= 2
pixels, and profiles from 2 pixels out to 6 times that. The nside 1024 scales were set by hand.

Only the JSON summaries are in git. The `.npz` and `.fits` maps are not; they are in the archives below, or can be made again (last section).

## Archives

One gzipped tarball per folder: `dr5_maps_nside256.tar.gz`, `dr5_maps_nside128.tar.gz`, `dr5_maps_nside1024.tar.gz`. Each holds
`dr5_maps/README.md` (this file) and `dr5_maps/nside<N>/`, so it unpacks into the repository layout. `SHA256SUMS` lists their checksums.

```bash
cd runs/dr5_maps && sha256sum -c SHA256SUMS && cd -     # check
tar -xzf dr5_maps_nside256.tar.gz -C runs/               # from the repository root: restores runs/dr5_maps/nside256/
```

## Conventions (all files)

* HEALPix RING ordering, equatorial coordinates (J2000). Partial sky: only pixels holding at least one galaxy are stored, and `pix` (npz) or
  `PIXEL` (FITS) gives their indices.
* Map labels: `1` to `6` are the tomographic bins; `1-6` and `3-6` are the bins combined.
* Shear `g = g1 + i g2` is in the catalogue frame (KiDS and TreeCorr: x = West, y = North). For healpy's spin-2 transforms use `q = -g1, u = +g2`.
* The shear is corrected for multiplicative bias: `g = sum(w e) / sum(w (1 + m))`, with m per bin = -0.023, -0.016, -0.011, 0.020, 0.030, 0.045
  (m_gold, Wright et al. 2025).
* Tangential shear: `gamma_t + i gamma_x = g exp(-2 i beta)`, where beta is the bearing at the pixel of the great circle to the centre, from North
  through East. gamma_t > 0 around a mass.
* Noise realisations: 10 per map. Each one rotates every galaxy's ellipticity by its own random angle (seed `[20261130, bin]`) and keeps
  positions, weights and |e|.
* Angles are in arcmin unless a name says otherwise. Empty radial bins are `null` in the JSON.

## Files

| file | driver step | what it is |
|---|---|---|
| `shear_bin<L>.npz`, `.fits` | `shear` (A) | per-pixel shear and its variance, L = 1 ... 6, 1-6, 3-6 |
| `shear_summary.json` | `shear` | per map: galaxies, pixels, area, galaxies per pixel, n_eff, median sigma(g), mean shear |
| `tangential_bin3-6.npz`, `.json` | `tangential` (B) | gamma_t and gamma_x around A1689, A1835 and A2744 (bins 3-6) |
| `aperture_bin<L>_t<theta>.npz`, `.fits` | `aperture` (C) | aperture mass M_ap (E) and M_x (B) at every pixel, L = 1-6, 3-6 |
| `aperture_summary.json` | `aperture` | S/N statistics, peak counts, B-mode checks, top peaks, cluster S/N |
| `kappa_bin<L>_fwhm<F>.npz`, `.fits` | `kappa` (C) | Kaiser-Squires convergence kappa_E and kappa_B, L = 1-6, 3-6 |
| `kappa_summary_fwhm<F>.json` | `kappa` | std of kappa_E and kappa_B against the noise realisations |

The FITS files carry the maps without noise realisations. Read them with `healpy.read_map(f, field=None)`, which returns full-sky arrays with
`hp.UNSEEN` outside the footprint (the `PIXEL` column is consumed by healpy).

### A. Shear maps: `shear_bin<L>`

The npz stores sums, so maps of different bins add exactly, and `ShearMap.degrade` gives exact maps at a lower nside.

| npz key | meaning |
|---|---|
| `nside`, `pix` | resolution and pixel indices |
| `n` | galaxies per pixel |
| `sw`, `sww` | sum w, sum w^2 |
| `swr` | sum w (1 + m), the shear response |
| `swe` | sum w (e1 + i e2), complex |
| `swwee` | sum w^2 (e1^2 + e2^2) / 2 |
| `noise` | (10, npix) complex64: sum w e_rotated, one row per realisation |
| `meta` | JSON string: label, bins, m, n_noise, seed, path of the source extract |

Derived: `g = swe / swr`, `Var(g1) = Var(g2) = swwee / swr^2`, noise shear `noise / swr`.

FITS columns: `G1`, `G2`, `VAR` (per component), `WEIGHT` (sum w), `RESP` (sum w (1 + m)), `NGAL`. The header records the frame (`FRAME`,
`HPFRAME`), the m correction (`MCORR`) and the bins (`BINS`).

### B. Tangential shear: `tangential_bin3-6`

Centres (J2000, deg): A1689 (197.87492, -1.34086), A1835 (210.25838, 2.87862), A2744 (3.58125, -30.38861); sources in docs/MAPS.md section 4.3.

* **npz**, for each centre `<C>`, the pixels within the outer radius: `<C>_pix`, `<C>_theta` (distance to the centre), `<C>_gt`, `<C>_gx`, `<C>_var`
  (per-component variance).
* **json**: `map`, `nside`, `rmin`, `rmax`, `nbins`, and per centre: `ra`, `dec`, `z`, `edges_arcmin`, `meanr_arcmin`, `gt`, `gx`, `sigma` (shape
  noise, independent pixels), `sigma_noise` (scatter over the realisations), `npix` per bin; a 1/theta fit (`sis_amp_arcmin`, `sis_amp_err`,
  `snr_gt_sis`, `snr_gx_sis`); the gamma_x null test (`chi2_gx`, `dof`, `pte_gx`); and TreeCorr on the pixel centres and on the galaxies
  (`treecorr_pixel_centres`, `treecorr_galaxies`).

Runs with `--centre` write `tangential_bin3-6_<tag>.*` next to these.

### C. Aperture mass: `aperture_bin<L>_t<theta>`

Schneider et al. (1998) polynomial filter of radius theta. Every occupied pixel is an aperture centre.

| npz key | FITS column | meaning |
|---|---|---|
| `pix` | `PIXEL` | aperture centres |
| `map` | `MAP` | M_ap (E mode) |
| `mx` | `MX` | M_x (B mode) |
| `sigma` | `SIGMA` | shape-noise error of each |
| | `SNR` | MAP / SIGMA |
| `coverage` | `COVERAGE` | filter-weighted fraction of the aperture holding galaxies |
| `noise_map`, `noise_mx` | | (10, npix) float32, the same for the noise realisations |
| `theta_ap_arcmin`, `nside` | | |

M_ap is unbiased only where coverage = 1; all summaries cut at coverage >= 0.9. In `aperture_summary.json`, per map
(`bin<L>_t<theta>`):

* `snr_map`, `snr_mx`, `snr_noise`: mean, std, skew and the fractions above +3 and below -3 of the pixel S/N (noise: mean over the realisations);
  `snr_noise_std_spread` is the scatter of the noise std.
* `peaks_map`, `peaks_mx`, `peaks_noise_mean`, `peaks_noise_std`: local maxima with S/N above 2, 3, 4 and 5.
* `bmode_checks`: the same std values for coverage >= 0.9, 0.97, 0.99, 0.999 and for KiDS-N and KiDS-S separately.
* `top_peaks`: the highest peaks (ra, dec, S/N, coverage, and the cluster if one lies within about a pixel).
* `clusters`: S/N at each cluster centre and the highest S/N within `search_radius_arcmin` of it (one pixel, at least 5').

### C. Convergence: `kappa_bin<L>_fwhm<F>`

Kaiser-Squires on the sphere with zero shear in empty pixels, Gaussian smoothing of FWHM F, l_max = 2 nside. Values on the occupied pixels.

| npz key | FITS column | meaning |
|---|---|---|
| `kappa_E`, `kappa_B` | `KAPPA_E`, `KAPPA_B` | convergence, E and B mode |
| `mask_smooth` | `MASK_SMOOTH` | occupancy mask smoothed the same way; use `>= 0.9` for the interior |
| `fwhm_arcmin`, `lmax` | | |

## Reading the files

```python
import numpy as np, healpy as hp
from kidspipe import maps                                    # PYTHONPATH=src, or pip install -e .

sm = maps.ShearMap.load("runs/dr5_maps/nside256/shear_bin1-6.npz")
g, var = sm.g, sm.var                                        # on the pixels sm.pix
q, u = maps.to_healpix_frame(g)                              # for healpy / NaMaster spin-2 fields

z = np.load("runs/dr5_maps/nside256/aperture_bin1-6_t45.npz")  # needs numpy only
ok = z["coverage"] >= 0.9
snr = z["map"][ok] / z["sigma"][ok]

m, mx, sigma, snr_full, cov = hp.read_map("runs/dr5_maps/nside256/aperture_bin1-6_t45.fits", field=None)
```

## Before using them

* **Clusters need fine pixels.** Beyond 30' (nside 256) the three clusters give gamma_t S/N 2.9, 3.1 and 0.4; over 2-60' at nside 1024 they give
  12.0, 9.0 and 5.6. Use `nside1024/` for cluster profiles. In the 45' aperture map at nside 256, A1689 (S/N 6.3) and A1835 (4.8) still stand out.
* **Aperture noise depends on nside.** Pixels are weighted by area, so sparse pixels at mask edges add noise: the median sigma at 45' (bins 1-6) is
  0.00155 at nside 256 and 0.00205 at nside 1024. Compare S/N across resolutions with care.
* **M_x has more variance than the noise realisations**, e.g. 8.3 +- 1.4 % at 45' (nside 256), about a sixth of the M_ap excess, at every
  resolution. It is a property of the catalogue, with no covariance or p-value here; treat M_x peaks and kappa_B as the noise floor
  (docs/MAPS.md section 4.5).
* **Kappa maps mix E and B** at the survey edges. They are for pictures and cross-checks; use M_ap for numbers.

## Making them again

From the repository root, with the per-bin DR5 extract in place (`scripts/dr5_extract.py`) and healpy installed:

```bash
python scripts/dr5_healpix_maps.py all                                      # nside256 and the plots/maps_*.png figures (40 s, 1.6 GB RAM)
for s in shear tangential aperture kappa; do python scripts/dr5_healpix_maps.py $s --nside 128; done
python scripts/dr5_healpix_maps.py shear --nside 1024                       # nside1024 reference, about 3 min
python scripts/dr5_healpix_maps.py tangential --nside 1024 --rmin 2 --rmax 60 --nbins 8
python scripts/dr5_healpix_maps.py aperture --nside 1024 --theta 6,12.5,25,45
python scripts/dr5_healpix_maps.py kappa --nside 1024 --fwhm 10
```

Outputs go to `$KIDSPIPE_RUNS/dr5_maps/nside<N>/` (default `runs/`). The noise seeds are fixed, so a rerun gives the same noise realisations.

## Acknowledgement

The maps are derived from the KiDS-Legacy (DR5) shear catalogue. Acknowledge KiDS and cite Wright et al. 2024 (A&A 686, A170) and the
KiDS-Legacy papers (`README.md` of the repository, "Acknowledging KiDS").
