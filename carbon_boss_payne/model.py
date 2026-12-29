"""Neural-network emulator: 6 labels -> continuum-normalized spectrum at R=10,000 on a uniform ln(vacuum wavelength) grid."""
import copy
import os
import numpy as np
import jax
import jax.numpy as jnp

LABELS = ("Teff", "logg", "FeH", "aFe", "CFe", "BaFe")
C_KMS = 299792.458
FWHM = 2.3548200450309493
ENV = "CARBON_BOSS_PAYNE_MODEL"


def find_model(path=None):
    """Path of the model file: the argument, or else the environment variable CARBON_BOSS_PAYNE_MODEL."""
    p = path or os.environ.get(ENV)
    if not p:
        raise FileNotFoundError(f"no model file given: pass a path (CLI: --model) or set the environment variable {ENV}. "
                                "The network weights are distributed separately from this package.")
    p = os.path.expanduser(str(p))
    if not os.path.isfile(p):
        raise FileNotFoundError(f"model file not found: {p} (from {'the path given' if path else ENV})")
    return p


class Emulator:
    """Weights come from a plain .npz (no pickles), in one of two formats sharing `wave`, `lo`, `hi`, `act`, `R`:

    one network:       depth, W0, b0, ..., W{depth}, b{depth}  (last = output layer)
    several networks:  nnet, and for each j: n{j}_depth, n{j}_W{i}, n{j}_b{i}, n{j}_start = first index of `wave` it
                       predicts. Applied in order; later networks overwrite earlier ones.
    Optional `cfe_ceiling`="v1": the training grid only covers [C/Fe] <= clip(-[Fe/H], 1, 3).
    wrange=(lo, hi) in vacuum A keeps only that part of the spectrum, and only the networks needed for it.
    """

    def __init__(self, path=None, wrange=None):
        with np.load(find_model(path), allow_pickle=False) as d:
            wave = np.asarray(d["wave"], float)
            a, b = (0, len(wave)) if wrange is None else np.searchsorted(wave, wrange)
            if b - a < 2:
                raise ValueError(f"the model covers {wave[0]:.0f}-{wave[-1]:.0f} A, not {wrange}")
            multi = "nnet" in d.files
            self.nets, self.starts, covered = [], [], np.zeros(b - a, bool)
            for j in range(int(d["nnet"]) if multi else 1):
                pre = f"n{j}_" if multi else ""
                n, start = int(d[pre + "depth"]), int(d[pre + "start"]) if multi else 0
                bias = d[f"{pre}b{n}"]
                r0, r1 = max(a, start) - start, min(b, start + len(bias)) - start      # output rows inside the window
                if r1 <= r0:
                    continue
                f32 = lambda v: jnp.asarray(np.asarray(v, "float32"))
                layers = [(f32(d[f"{pre}W{i}"]), f32(d[f"{pre}b{i}"])) for i in range(n)]
                layers.append((f32(d[f"{pre}W{n}"][r0:r1]), f32(bias[r0:r1])))
                self.nets.append(layers); self.starts.append(start + r0 - a)
                covered[start + r0 - a:start + r1 - a] = True
            if not covered.all():
                raise ValueError(f"{(~covered).sum()} model pixels are not predicted by any network")
            self.wave = wave[a:b]
            self.lo, self.hi = np.asarray(d["lo"], float), np.asarray(d["hi"], float)
            self.R, self.act = float(d["R"]), str(d["act"])
            self.ceiling = str(d["cfe_ceiling"]) if "cfe_ceiling" in d.files else ""
        if self.act not in ("silu", "lrelu"):
            raise ValueError(f"unknown activation {self.act!r}")
        if self.ceiling not in ("", "none", "v1"):
            raise ValueError(f"unknown cfe_ceiling {self.ceiling!r}")
        self._set_grid()

    def _set_grid(self):
        self.lnw0 = float(np.log(self.wave[0]))
        self.dln = float((np.log(self.wave[-1]) - self.lnw0) / (len(self.wave) - 1))

    def restrict(self, lo, hi):
        """Copy of this emulator limited to lo-hi (vacuum A), without the networks that are not needed there."""
        a, b = np.searchsorted(self.wave, (lo, hi)); new = copy.copy(self); new.nets, new.starts = [], []
        if b - a < 2:
            raise ValueError(f"the model covers {self.wave[0]:.0f}-{self.wave[-1]:.0f} A, not {lo:.0f}-{hi:.0f} A")
        for start, layers in zip(self.starts, self.nets):
            W, c = layers[-1]; r0, r1 = max(a - start, 0), min(b - start, len(c))
            if r1 > r0:
                new.nets.append(layers[:-1] + [(W[r0:r1], c[r0:r1])]); new.starts.append(start + r0 - a)
        new.wave = self.wave[a:b]; new._set_grid()
        return new

    def cfe_ceiling(self, feh):
        """Highest [C/Fe] covered by the training grid at this [Fe/H]; above it the networks extrapolate."""
        return float(min(self.hi[4], np.clip(-feh, 1.0, 3.0))) if self.ceiling == "v1" else float(self.hi[4])

    # weights are passed explicitly by the fitter, so that jit does not embed them in the program as constants
    def evaluate(self, nets, labels):
        x = ((jnp.asarray(labels) - self.lo) / (self.hi - self.lo) - 0.5).astype("float32")
        f = jax.nn.silu if self.act == "silu" else (lambda z: jax.nn.leaky_relu(z, 0.01))
        out = jnp.zeros(len(self.wave), "float32")
        for start, layers in zip(self.starts, nets):
            h = x
            for W, b in layers[:-1]:
                h = f(W @ h + b)
            W, b = layers[-1]
            out = out.at[start:start + b.shape[0]].set(W @ h + b)
        return out

    def __call__(self, labels):
        """Physical labels (Teff, logg, FeH, aFe, CFe, BaFe) -> normalized flux on `self.wave`."""
        return self.evaluate(self.nets, labels)

    def half_width(self, sigma_v_max, nsig=4.0):
        """Kernel half-width in model pixels needed for an LSF of sigma_v_max km/s."""
        return int(np.ceil(nsig * sigma_v_max / C_KMS / self.dln)) + 1

    def observe(self, flux, wave_obs, rv, sigma_v, nhalf):
        """Doppler shift (km/s), convolve to the instrumental LSF and sample at wave_obs (vacuum A).

        sigma_v: total instrumental Gaussian sigma in km/s per observed pixel; the model's own R=10,000 is removed
        in quadrature. nhalf must be static (see half_width).
        """
        pos = (jnp.log(wave_obs) - jnp.log1p(rv / C_KMS) - self.lnw0) / self.dln
        i0 = jnp.round(jax.lax.stop_gradient(pos)).astype(int)
        k = i0[:, None] + jnp.arange(-nhalf, nhalf + 1)
        var = (jnp.broadcast_to(sigma_v, pos.shape) / C_KMS / self.dln) ** 2 - (1 / self.R / FWHM / self.dln) ** 2
        w = jnp.exp(-0.5 * (k - pos[:, None]) ** 2 / jnp.maximum(var, 0.25)[:, None])
        return (w * flux[jnp.clip(k, 0, flux.shape[0] - 1)]).sum(1) / w.sum(1)
