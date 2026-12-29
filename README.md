# carbon_boss_payne

Measures [C/Fe] from SDSS BOSS/SEGUE spectra. A neural-network emulator of synthetic spectra is evaluated in JAX and
fitted with priors on Teff, logg, [Fe/H] and [alpha/Fe] (for example from MINESweeper). It needs only numpy, jax and
astropy; PyTorch is not required.

**Status: preliminary.** On synthetic spectra the fit has little bias and its errors are right to about 10%. On real stars the scatter
is several times larger than `cfe_err`. Read [Accuracy](#accuracy) before using the numbers.

## Install

    pip install "git+https://github.com/alexji/carbon_boss_payne.git"

The repository is private, so git needs your GitHub credentials. Python >= 3.9. On old systems (glibc 2.17, e.g.
CentOS 7) the newest jax has no wheels; these versions work with Python 3.12
(jax 0.4.30 with numpy 1.26 is also tested; newer jax than 0.7.0 is not):

    pip install --only-binary=:all: jax==0.7.0 jaxlib==0.7.0 numpy==2.2.6 astropy

**Model file.** The network weights are not in the repository. Copy one of these files to your machine:

| File | Network | Size | Time per star | Use |
|---|---|---|---|---|
| `boss_v2_w1000_d3.npz` | 3 layers of 1000 | 117 MB | 1.3 s | **recommended**; smallest emulator error |
| `boss_v2_w300_d4.npz` | 4 layers of 300 | 34 MB | 0.7 s | faster; [C/Fe] nearly as good |
| `desi_v1_payne.npz` | older set of 3x2000 networks | 351 MB | 8 s | only for comparison; smaller label range |

Then pass its path or set

    export CARBON_BOSS_PAYNE_MODEL=/path/to/boss_v2_w1000_d3.npz

## Example

```python
from carbon_boss_payne import Emulator, Fitter, read_boss

fitter = Fitter(Emulator("boss_v2_w1000_d3.npz"))        # or Emulator() with the environment variable
spec = read_boss("spec-1234-56789-0001.fits")
r = fitter.fit(spec, labels=(4850, 1.9, -2.4, 0.35),  # Teff, logg, [Fe/H], [alpha/Fe]
               errors=(60, 0.10, 0.08, 0.05), rv=-112.0)
print(r["cfe"], r["cfe_lo"], r["cfe_hi"], r["is_upper_limit"], r["extrapolated"])
wave, data, model = fitter.best_model(spec, r, rv=-112.0)   # for plotting
```

Create one `Fitter` and reuse it: the first fit includes the JAX compilation.

## Command line

    carbon-boss-payne input.csv output.csv --model boss_v2_w1000_d3.npz --nproc 8

`input.csv` needs the columns `path,teff,logg,feh,afe,e_teff,e_logg,e_feh,e_afe,rv`; others are ignored. Each worker is
pinned to its own CPU core (`--threads` for more cores per worker; Linux only). A star that fails gets a message in the
`error` column and does not stop the run.

## Input requirements

- Wavelengths in **vacuum** A, as in SDSS files. Convert air wavelengths first.
- `rv` in km/s, positive = receding, in the frame of the wavelengths (barycentric for SDSS coadds). It is refined in
  the fit with a 10 km/s prior.
- `read_boss` reads HDU 1 of `spec-*.fits`: `flux, loglam, ivar`, and if present `and_mask, wdisp`. `wdisp` gives the
  line-spread function; without it R = 1900 is assumed.
- For other data pass a dict with `wave, flux, ivar, sigma_v` (Gaussian LSF sigma in km/s, at most 130).

## Method

The emulator predicts the normalized spectrum at R = 10,000 from Teff, logg, [Fe/H], [alpha/Fe], [C/Fe], [Ba/Fe]. It is
Doppler shifted and convolved to the instrumental resolution, removing the model's own resolution in quadrature.
At each [C/Fe] on a grid, the other labels and the velocity are optimized under Gaussian priors, with the continuum (an
order-16 polynomial) solved linearly. The grid is refined around the minimum. The chi^2 profile, divided by the reduced
chi^2 if that exceeds 1, gives the interval under a flat prior on [C/Fe].

Defaults: 4000-5750 A, 4120-4220 A (CN) and 5570-5590 A (sky line) masked, 0.5% model error added to the noise, and
minimum prior widths of 75 K, 0.15, 0.10 and 0.08. [Ba/Fe] has a prior of 0.0 +/- 0.7.

The continuum order was raised from 8 to 16 after the recovery test (tried with a 3x1000 network). With a wavy continuum, order 8 gave errors two times
too small at S/N 50; order 16 fixes that, and costs about 10% in precision if the continuum is smooth. The input-label
errors, model error and CN mask make little difference in that test. It cannot test the CN mask properly, because the
synthetic spectra have [N/Fe] = 0; the mask stays for that reason.

## Output columns

| Column | Meaning |
|---|---|
| `cfe` | best-fit [C/Fe] |
| `cfe_lo`, `cfe_hi`, `cfe_err` | 16th and 84th percentiles, and half their difference |
| `cfe_ul95`, `cfe_ll95` | 95% upper and lower limits |
| `is_upper_limit` | the lowest [C/Fe] of the model is not excluded at 2 sigma: use `cfe_ul95`, not `cfe` |
| `is_lower_limit` | the highest [C/Fe] of the model is not excluded at 2 sigma: use `cfe_ll95` |
| `extrapolated`, `cfe_ceiling` | `cfe_hi` exceeds the training-grid limit `cfe_ceiling`; see below |
| `chi2`, `dof`, `snr` | fit quality, and median S/N per pixel in the fitted range |
| `rv`, `fit_Teff`, ... `fit_BaFe` | values at the best fit; mostly set by the priors |
| `input_outside_grid` | an input label is outside the model range; the fit clips it to the edge |
| `converged` | the optimizer converged at the best fit |

If both limit flags are set, the spectrum does not constrain carbon. `Fitter.fit` also returns the chi^2 profile
(`cfe_grid`, `chi2_grid`).

## Limitations

- **Training range.** The `boss_v2` models cover Teff 3500-8000 K, logg -0.5 to 5.5, [Fe/H] -4 to 0.5 and [alpha/Fe] -0.4 to
  0.8. Their grid contains [C/Fe] from -1 up to +2 for [Fe/H] > -2, up to -[Fe/H] below that, and up to +3 at [Fe/H] < -3.
  (`desi_v1_payne.npz`: Teff above 4000 K, and only up to +1 for [Fe/H] > -1.) Above the limit the network
  extrapolates and `extrapolated` is set. Do not use those values without checking the fit.
- The model atmospheres are not carbon-enhanced, which matters most for cool stars with high [C/Fe]. No real star below 4000 K
  has been tested.
- The synthetic spectra are 1D LTE with [N/Fe] = 0. CN is masked near 4215 A because real nitrogen abundances vary.
- [C/Fe] depends on the input stellar parameters; errors in them beyond the quoted priors are not included.
- `cfe_err` covers noise, continuum and the input-label priors. It does **not** cover errors of the synthetic spectra or of
  the stellar-parameter scale, which dominate for real stars.
- Upper limits assume a flat prior on [C/Fe]. They fail more often for the rare weak-lined stars with [C/Fe] > 2.
- Times per star are for one 2.4 GHz core, plus about 7 s of compilation per worker.

## Accuracy

### Synthetic spectra, `boss_v2_w1000_d3.npz`

600 held-out grid spectra (not emulator output, not used for training or model selection) from each of two sets, with BOSS
pixels and resolution, a wavy continuum, and input labels perturbed by 100 K, 0.2, 0.1 and 0.1. "Old" is the original grid;
"new" is the extension (Teff < 4000 K, and high [C/Fe] at [Fe/H] > -2). Stars flagged as limits are excluded from the
offset, scatter, error and pull columns.

| Set | S/N per pixel | Median offset | Scatter | Median `cfe_err` | Pull width | 95% upper limits that hold |
|---|---|---|---|---|---|---|
| old | 10 | +0.02 | 0.13 | 0.14 | 0.93 | 97% |
| old | 20 | +0.01 | 0.09 | 0.09 | 1.01 | 95% |
| old | 50 | +0.00 | 0.05 | 0.04 | 1.04 | 97% |
| new | 10 | -0.00 | 0.08 | 0.09 | 0.90 | 98% |
| new | 20 | -0.00 | 0.05 | 0.05 | 0.96 | 90% |
| new | 50 | -0.00 | 0.03 | 0.02 | 1.10 | 76% |

- In the new regions the older `desi_v1_payne.npz` has a scatter of 0.15 at S/N 50, 9 times its `cfe_err`: do not use it there.
- Upper limits in the new set hold less often than 95%, but there are few of them (17 at S/N 50).
- At S/N 50 the errors are up to 40% too small in some bins (for example [C/Fe] 0.5-1 in the new set).
- Mean absolute emulator error over all wavelengths, untouched test spectra: 0.05% (old set), 0.15% (new set), 0.24% below
  4000 K. For `boss_v2_w300_d4.npz`: 0.07%, 0.18%, 0.27%.

![Recovery test](validation/results/v2_w1000_d3_ext/recovery.png)

### Synthetic spectra, older `desi_v1_payne.npz`

`desi_v1_payne.npz`, 500 held-out grid spectra (not emulator output) with BOSS pixels and resolution, a wavy continuum, and
input labels perturbed by 100 K, 0.2, 0.1 and 0.1. These spectra were not used for training, but the held-out set they come
from was used to choose this network. Stars flagged as limits are excluded from the first four columns.

| S/N per pixel | Median offset | Scatter | Median `cfe_err` | Pull width | 95% upper limits that hold |
|---|---|---|---|---|---|
| 10 | +0.02 | 0.13 | 0.13 | 0.94 | 97% |
| 20 | +0.01 | 0.09 | 0.09 | 1.01 | 95% |
| 50 | +0.00 | 0.05 | 0.04 | 1.11 | 96% |

- Stars whose carbon features are too weak to measure (Delta chi^2 < 4) are flagged as upper limits 88-89% of the time. Stars
  with clear features (Delta chi^2 > 9) are wrongly flagged 0.5-2% of the time.
- At true [C/Fe] < 0 and S/N 10 the measured stars are biased by +0.06, because the lowest values become limits.
- For stars flagged as upper limits with true [C/Fe] > 2, only about 60% of the limits hold (very few stars).

Results by [Fe/H], Teff and [C/Fe] are in `validation/results/`. To repeat the test (the spectra are not in this repository):

    python validation/mock_recovery.py boss_v2_w1000_d3.npz STORE --out results --nproc 28

![Recovery test](validation/results/recovery.png)

### Real stars

334 SDSS spectra with published [C/Fe] and MINESweeper parameters. Fitted minus published value, for stars not flagged as
limits; scatter is 1.48 x MAD. The three networks agree, so the choice of network does not limit the accuracy.

| Reference | Stars | `boss_v2_w1000_d3` | `boss_v2_w300_d4` | `desi_v1_payne` |
|---|---|---|---|---|
| APOGEE/GALAH | 102 | -0.03, 0.17 | -0.03, 0.17 | -0.03, 0.17 |
| High resolution | 56 | +0.27, 0.18 | +0.26, 0.17 | +0.26, 0.18 |
| Medium resolution | 116-118 | -0.20, 0.23 | -0.22, 0.24 | -0.20, 0.22 |

(Each entry: median, scatter.) The rest of this section is for `desi_v1_payne`; the `boss_v2` numbers are nearly the same. With
`boss_v2_w1000_d3`, a cut at [C/Fe] > 0.7 recovers 16 of 19 carbon-enhanced stars, and 11 of 151 others are above it.
"Order 8" below is version 0.1, "order 16" is the current default.

| Reference | Stars (order 8 / 16) | Median, order 8 | Scatter, order 8 | Median, order 16 | Scatter, order 16 |
|---|---|---|---|---|---|
| APOGEE/GALAH | 102 / 102 | -0.00 | 0.17 | -0.03 | 0.17 |
| High resolution | 54 / 56 | +0.24 | 0.18 | +0.26 | 0.18 |
| Medium resolution | 97 / 116 | -0.26 | 0.25 | -0.20 | 0.22 |

- **The scatter is about 4 times `cfe_err`** (order 16, high-resolution, compilation and APOGEE/GALAH references together).
  The published values have errors too. The synthetic test shows a scatter of only 0.05 at S/N 50, and two different
  networks agree to 0.02 on these same real stars, so noise and the emulator are not the cause. What remains is mismatch
  between synthetic and real spectra, differences in stellar parameters, and errors of the published values. As a rough
  guide, assume a total error of 0.2 dex.
- The high-resolution offset follows the Teff difference between MINESweeper and the reference (+0.1 dex per +100 K; about
  +0.1 at equal Teff). It looks largely like a difference of temperature scale and has not been corrected.
- Most medium-resolution references are from one catalogue that is known to run about 0.2 high.
- Few of these stars are carbon-enhanced with high-resolution references. With [C/Fe] > 0.7 as the cut (medium-resolution
  references excluded), 17 of 20 such stars are recovered and 12 of 151 others are above the cut.
- 23 of the 28 upper limits with medium-resolution references are below the published value. Those references were selected
  to have high [C/Fe], so this is partly selection, but it is not explained fully.
- Reduced chi^2 is about 0.4-0.5 at [Fe/H] < -1.5, probably because the listed noise is too high or correlated between
  pixels (the 0.5% model error is too small to cause it), and about 2 at [Fe/H] > -0.7, where the synthetic spectra fit worse.

## Tests

    pip install pytest && pytest

The tests use a small synthetic network and take about a minute. With `CARBON_BOSS_PAYNE_MODEL` set, one fit with the
real model is included. `validation/mock_recovery.py` also needs matplotlib.
