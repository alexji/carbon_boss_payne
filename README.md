# carbon_boss_payne

Measures [C/Fe] from SDSS BOSS/SEGUE spectra. A neural-network emulator of synthetic spectra is evaluated in JAX and
fitted with priors on Teff, logg, [Fe/H] and [alpha/Fe] (for example from MINESweeper). It needs only numpy, jax and
astropy; PyTorch is not required.

**Status: version 0.1, preliminary.** The code passes its tests, but the accuracy of [C/Fe] has not yet been measured on
independent synthetic spectra or on real stars. See [Accuracy](#accuracy).

## Install

    pip install "git+https://github.com/alexji/carbon_payne.git"

The repository is private, so git needs your GitHub credentials. Python >= 3.9. On old systems (glibc 2.17, e.g.
CentOS 7) the newest jax has no wheels; this combination works with Python 3.12:

    pip install --only-binary=:all: jax==0.7.0 jaxlib==0.7.0 numpy==2.2.6 astropy

**Model file.** The network weights (`desi_v1_payne.npz`, 351 MB) are not in the repository. Copy the file to your
machine, then pass its path or set

    export CARBON_BOSS_PAYNE_MODEL=/path/to/desi_v1_payne.npz

## Example

```python
from carbon_boss_payne import Emulator, Fitter, read_boss

fitter = Fitter(Emulator("desi_v1_payne.npz"))        # or Emulator() with the environment variable
spec = read_boss("spec-1234-56789-0001.fits")
r = fitter.fit(spec, labels=(4850, 1.9, -2.4, 0.35),  # Teff, logg, [Fe/H], [alpha/Fe]
               errors=(60, 0.10, 0.08, 0.05), rv=-112.0)
print(r["cfe"], r["cfe_lo"], r["cfe_hi"], r["is_upper_limit"], r["extrapolated"])
wave, data, model = fitter.best_model(spec, r, rv=-112.0)   # for plotting
```

Create one `Fitter` and reuse it: the first fit includes the JAX compilation.

## Command line

    carbon-boss-payne input.csv output.csv --model desi_v1_payne.npz --nproc 8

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
order-8 polynomial) solved linearly. The grid is refined around the minimum. The chi^2 profile, divided by the reduced
chi^2 if that exceeds 1, gives the interval under a flat prior on [C/Fe].

Defaults: 4000-5750 A, 4120-4220 A (CN) and 5570-5590 A (sky line) masked, 0.5% model error added to the noise, and
minimum prior widths of 75 K, 0.15, 0.10 and 0.08. [Ba/Fe] has a prior of 0.0 +/- 0.7. These defaults have not been tuned.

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

- **Training range.** The current model (`desi_v1_payne.npz`) covers Teff 4000-8000 K, logg -0.5 to 5.5, [Fe/H] -4 to 0.5,
  [alpha/Fe] -0.4 to 0.8. Its grid only contains [C/Fe] up to clip(-[Fe/H], 1, 3): +1 for [Fe/H] > -1, +2 at
  [Fe/H] = -2, +3 at [Fe/H] < -3. Above that the network extrapolates and `extrapolated` is set. Do not use those values
  without checking the fit.
- The synthetic spectra are 1D LTE with [N/Fe] = 0. CN is masked near 4215 A because real nitrogen abundances vary.
- [C/Fe] depends on the input stellar parameters; errors in them beyond the quoted priors are not included.
- `cfe_err` does not include systematic errors of the synthetic spectra.
- The current networks are large: about 40 s of CPU time per star (6 test spectra, one core per worker, on a shared node).

## Accuracy

**To be filled in.** Recovery tests on held-out synthetic spectra and comparisons with published [C/Fe] are not done yet.

## Tests

    pip install pytest && pytest

The tests use a small synthetic network and take about a minute. With `CARBON_BOSS_PAYNE_MODEL` set, one fit with the
real model is included.
