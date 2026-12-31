# carbon_boss_payne

Measures [C/Fe], and optionally [Fe/H], [alpha/Fe] and [Ba/Fe], from SDSS BOSS/SEGUE spectra. A neural-network emulator of synthetic spectra is evaluated in JAX and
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

### Other abundances

`element` is `"C"` (default), `"Fe"`, `"alpha"` or `"Ba"`. Each gives a best value, interval and limits in the same way as carbon.
The carbon fit supplies the initial model (labels, velocity and continuum). `vary` then sets what is refitted:

- `vary="all"` (default): at each abundance on the grid, all other labels, the velocity and the continuum are optimized again.
  The error includes their uncertainty. **Use this one for errors and limits.**
- `vary="abundance"`: everything except the abundance stays at the initial model, continuum included. Faster, but the
  errors assume that the initial model is exact. For C, Fe and alpha they are much too small; see [Accuracy](#other-abundances-1).

```python
c = fitter.fit(spec, labels, errors, rv=rv)
ba = fitter.fit(spec, labels, errors, rv=rv, element="Ba", vary="all", initial=c["model"])
print(ba["bafe"], ba["bafe_err"], ba["bafe_ul95"], ba["is_upper_limit"])
```

The names are `feh`, `afe` and `bafe` in place of `cfe`. Without `initial` the carbon fit is run first. `initial` can also be your own
dict with `Teff, logg, FeH, aFe, CFe, BaFe, rv`; the continuum is then fitted once to that model.

The measured abundance has a flat prior over the model range, so your input [Fe/H] or [alpha/Fe] is not a prior on it in its own fit
(with `vary="abundance"` it still influences the initial model). While Fe, alpha or Ba is measured, [C/Fe] has a
prior of 0 +/- 1 (`Fitter(cfe_prior=...)`). [alpha/Fe], [C/Fe] and [Ba/Fe] are relative to iron, so a fit of Fe moves all metals together.

### [alpha/Fe] from Mg b only

`element="alpha"` with the default fitter uses every line from 4000 to 5750 A, including the CH band, which depends on [alpha/Fe] through oxygen.
`Fitter.mgb` measures it from the Mg b triplet alone:

1. An order-5 continuum is refitted to 5050-5450 A **without** 5150-5200 A, using the initial model. Its uncertainty is carried into the result
   (`fix_continuum=True` turns that off; it makes little difference).
2. [alpha/Fe] is fitted to 5150-5200 A only (rest frame, vacuum), with the usual priors on the other labels.

**Optional: errors from the data.** If the listed errors are too large, results turn into limits too easily. With `Fitter.mgb(emulator, measure_noise=True)`
(command line: `--measure-noise`) the scatter of the continuum pixels about the model sets one scale factor for the listed errors, applied to the
continuum and the Mg b fit. It includes an allowance for correlated pixels, lies between 0.3 and 1 (errors are never increased) and is returned as
`noise_scale` (`mgb_noise_scale` in the output file; 1 when the option is off).

```python
emulator = Emulator("boss_v2_w1000_d3.npz"); fitter, mgb = Fitter(emulator), Fitter.mgb(emulator)     # or Fitter.mgb(emulator, measure_noise=True)
c = fitter.fit(spec, labels, errors, rv=rv)              # carbon fit = starting point
m = mgb.fit(spec, labels, errors, rv=rv, element="alpha", initial=c["model"])
print(m["afe"], m["afe_err"], m["afe_ul95"], m["is_upper_limit"], m["is_lower_limit"])
x = mgb.fit(spec, labels, errors, rv=rv, element="alpha", initial=c["model"], vary="abundance")      # only [alpha/Fe] varies
```

**Optional: vary only [alpha/Fe].** With `vary="abundance"` (command line: `--elements Mgbfix`, columns `mgbfix*`; can be combined with `Mgb`) the other labels, the
velocity and the continuum stay at the initial model. It takes about 0.07 s per star instead of 0.24 s, after the carbon fit (1.1 s). Its errors are conditional
on the initial model and too small as total errors; see the accuracy section.

## Command line

    carbon-boss-payne input.csv output.csv --model boss_v2_w1000_d3.npz --nproc 8

`input.csv` needs the columns `path,teff,logg,feh,afe,e_teff,e_logg,e_feh,e_afe,rv`; others are ignored. Each worker is
pinned to its own CPU core (`--threads` for more cores per worker; Linux only). A star that fails gets a message in the
`error` column and does not stop the run.

Add `--elements C Fe alpha Ba Mgb Mgbfix` for more abundances and `--vary abundance` for the second option. `--measure-noise` applies to `Mgb` and `Mgbfix` only. Carbon columns keep the names below.
The others are `feh*`, `afe*`, `bafe*`, `mgb*` (Mg b only), `mgbfix*` (Mg b only, everything else fixed), each with its own flags and fit quality, e.g. `bafe_is_upper_limit`, `bafe_chi2`, `bafe_fit_Teff`.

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
chi^2 if that exceeds 1, gives the interval under a flat prior on [C/Fe]. Other abundances work the same way with their own label on the grid.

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

### Other abundances

Synthetic spectra, as above (`boss_v2_w1000_d3.npz`, "old" set, 600 spectra). Pull width should be 1; larger means the errors are too small.

| Abundance | S/N | Measured (no limit) | Scatter, `all` | Pull width, `all` | Scatter, `abundance` | Pull width, `abundance` |
|---|---|---|---|---|---|---|
| C | 20 | 413 | 0.09 | 1.01 | 0.10 | 2.9 |
| C | 50 | 480 | 0.05 | 1.04 | 0.05 | 3.3 |
| Fe | 20 | 537 | 0.09 | 0.99 | 0.06 | 3.9 |
| Fe | 50 | 568 | 0.04 | 1.03 | 0.04 | 5.2 |
| alpha | 20 | 298 | 0.07 | 1.06 | 0.07 | 1.8 |
| alpha | 50 | 446 | 0.04 | 0.99 | 0.04 | 2.0 |
| Ba | 20 | 102 | 0.24 | 0.90 | 0.24 | 0.98 |
| Ba | 50 | 272 | 0.21 | 0.99 | 0.23 | 1.03 |

- With `vary="all"`, 93-98% of the 95% upper limits hold in this set for Fe, alpha and Ba. In the "new" set the pull widths are 0.9-1.2.
- With `vary="abundance"`, pull widths are 3-10 in the "new" set for C, Fe and alpha. The scatter is similar or smaller, because the initial model
  uses the input [Fe/H] and [alpha/Fe]. Barium lines are weak and nearly independent of the rest, so both options agree.
- Barium is usually a limit: only 17% of the spectra at S/N 20 and 45% at S/N 50 give a measurement. Measured values at low S/N are
  biased high (+0.09 at S/N 20), because the low ones become limits.
- [alpha/Fe] is measured in half of the spectra at S/N 20; at [Fe/H] < -3 it is rarely constrained. The model range is only -0.4 to 0.8, so an
  "upper limit" can also be a real low value near -0.4.

Real stars: 666 spectra (617 from SEGUE with S/N > 20), `vary="all"`, fitted minus published value for stars not flagged as limits.

| Abundance | Reference | Stars | Median | Scatter | Median error |
|---|---|---|---|---|---|
| Fe | APOGEE | 576 | -0.11 | 0.14 | 0.03 |
| Fe | GALAH | 39 | -0.24 | 0.07 | 0.03 |
| Fe | SAGA | 52 | +0.09 | 0.13 | 0.09 |
| alpha | APOGEE | 573 | +0.08 | 0.06 | 0.03 |
| alpha | GALAH ([Mg/Fe]) | 38 | +0.07 | 0.09 | 0.02 |
| alpha | SAGA (mean of Mg, Ca, Ti) | 34 | +0.10 | 0.19 | 0.12 |
| Ba | GALAH | 37 | +0.28 | 0.11 | 0.23 |
| Ba | SAGA | 9 | +0.18 | 0.40 | 0.47 |

- **[Fe/H] is too low for metal-rich stars**: -0.19 against APOGEE at [Fe/H] > -1, -0.05 at -2 to -1, +0.04 below -2. The input MINESweeper values
  agree better with APOGEE (+0.02, scatter 0.11), so use this fit as a check rather than a replacement.
- As for carbon, the formal errors do not cover the difference between synthetic and real spectra: for Fe the scatter is 4 times the error.
- Few real stars test barium, mostly metal-rich ones from GALAH, and it comes out about 0.3 high. The offset has not been corrected. All 12 SAGA stars with
  a fitted upper limit have published values below it.

#### Mg b only

`Fitter.mgb` with `measure_noise=True`, `vary="all"`, started from the carbon fit (as in the command line). Details: `validation/results/mgb/summary.txt`.

Synthetic spectra: 400 held-out spectra with -3.6 < [Fe/H] < -1, limits included.

| [Fe/H] | S/N per pixel | Median `mgb_err` | Scatter | No constraint (both limit flags) | True value inside `mgb_ll95`-`mgb_ul95` (90% expected) |
|---|---|---|---|---|---|
| -3.6 to -2.5 | 20 | 0.35 | 0.43 | 62% | 91% |
| -3.6 to -2.5 | 40 | 0.27 | 0.30 | 27% | 89% |
| -3.6 to -2.5 | 80 | 0.19 | 0.18 | 5% | 90% |
| -2.5 to -1 | 20 | 0.28 | 0.33 | 30% | 92% |
| -2.5 to -1 | 40 | 0.20 | 0.19 | 8% | 92% |
| -2.5 to -1 | 80 | 0.14 | 0.12 | 1% | 92% |

Real stars against published [Mg/Fe], limits included, after subtracting the median APOGEE offset of -0.07:

| Reference | Stars | Median `mgb_err` | Median | Scatter | No constraint | Published value inside the 90% interval |
|---|---|---|---|---|---|---|
| APOGEE, -1.5 < [Fe/H] < -1 | 73 | 0.13 | +0.02 | 0.13 | 0 | 95% |
| APOGEE, [Fe/H] < -1.5 | 58 | 0.15 | -0.02 | 0.14 | 0 | 86% |
| High resolution, [Fe/H] >= -2.5 | 9 | 0.22 | +0.04 | 0.19 | 0 | 100% |
| High resolution, [Fe/H] < -2.5 | 48 | 0.26 | +0.19 | 0.29 | 15 | 90% |

- **Below [Fe/H] = -2.5 the values are unbiased only to about 0.2 and follow the published ones poorly from star to star.** Check the limit flags.
- Why a visible line gives a weak constraint: at [Fe/H] = -3 (5100 K giant, BOSS resolution) a full dex in [Mg/Fe] changes the equivalent widths by 54 mA of 303
  (the line near 5169 A, mostly iron), 87 of 186 (5174 A) and 162 of 199 (5185 A).
- Continuum placement matters: with the other labels fixed, a 2% error in the surrounding continuum moved [alpha/Fe] by 0.2-0.6 in two real spectra.
- Effect of `measure_noise` on the 48 high-resolution stars below -2.5: median error 0.33 without, 0.26 with; no constraint 28 without, 15 with; limit on one side only
  19 without, 29 with; no flag 1 without, 4 with. Most stay flagged because the model stops at [alpha/Fe] = +0.8, within 2 sigma of typical values.
- **Only [alpha/Fe] varied (`Mgbfix`), same stars and settings.** Each entry: `Mgb` / `Mgbfix`; real stars after subtracting each version's own median APOGEE offset,
  which is -0.07 / **+0.18**:

  | Sample | Median error | Scatter | True or published value inside the 90% interval |
  |---|---|---|---|
  | Synthetic, [Fe/H] < -2.5, S/N 40 | 0.27 / 0.20 | 0.30 / 0.28 | 89% / 78% |
  | Synthetic, [Fe/H] > -2.5, S/N 40 | 0.20 / 0.11 | 0.19 / 0.16 | 92% / 76% |
  | APOGEE, -1.5 < [Fe/H] < -1 | 0.13 / 0.05 | 0.13 / 0.10 | 95% / 63% |
  | APOGEE, [Fe/H] < -1.5 | 0.15 / 0.06 | 0.14 / 0.10 | 86% / 69% |
  | High resolution, [Fe/H] < -2.5 | 0.26 / 0.16 | 0.29 / 0.27 | 90% / 75% |

  In the last sample 20 of 48 stars end at the edge of the model range, against 8 with `Mgb`. Without the offset correction the published value is inside
  the interval for only 11-26% of the APOGEE stars.
- The listed errors of the SDSS-V spectra tested here are too large: median `noise_scale` 0.61. For SEGUE it is about 0.85-0.95.

To repeat the synthetic test of C, Fe, alpha and Ba (it does not include the Mg b fit): `python validation/abundance_recovery.py boss_v2_w1000_d3.npz STORE --out results --nproc 26`. Full tables
are in `validation/results/abundances_*`.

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

The tests use a small synthetic network and take about two minutes. With `CARBON_BOSS_PAYNE_MODEL` set, one fit with the
real model is included. `validation/mock_recovery.py` also needs matplotlib.
