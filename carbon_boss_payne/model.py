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
    Optional `cfe_ceiling`: the training grid only covers [C/Fe] <= clip(-[Fe/H], 1, 3) ("v1") or the larger of that
    and 2 ("v2").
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
                f32 = lambda v: np.asarray(v, "float32")
                layers = [(f32(d[f"{pre}W{i}"]), f32(d[f"{pre}b{i}"])) for i in range(n)]
                layers.append((f32(d[f"{pre}W{n}"][r0:r1]), f32(bias[r0:r1])))
                self.nets.append(layers); self.starts.append(start + r0 - a)
                covered[start + r0 - a:start + r1 - a] = True
            if not covered.all():
                raise ValueError(f"{(~covered).sum()} model pixels are not predicted by any network")
            self.wave = wave[a:b]
            # rows overwritten by a later network are zeroed, so that the spectrum is the plain sum of all networks
            free = np.ones(b - a, bool)
            for start, layers in reversed(list(zip(self.starts, self.nets))):
                W, c = layers[-1]; keep = free[start:start + len(c)].copy(); free[start:start + len(c)] = False
                layers[-1] = (W * keep[:, None], c * keep)
            self.nets = [[(jnp.asarray(W), jnp.asarray(c)) for W, c in layers] for layers in self.nets]
            self.lo, self.hi = np.asarray(d["lo"], float), np.asarray(d["hi"], float)
            self.R, self.act = float(d["R"]), str(d["act"])
            self.ceiling = str(d["cfe_ceiling"]) if "cfe_ceiling" in d.files else ""
        if self.act not in ("silu", "lrelu"):
            raise ValueError(f"unknown activation {self.act!r}")
        if self.ceiling not in ("", "none", "v1", "v2"):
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

    def coarsen(self, factor, sigma_v):
        """Copy smoothed to a total Gaussian sigma of sigma_v km/s and sampled every `factor` pixels.

        The output layer is linear, so smoothing its weights smooths every predicted spectrum.
        """
        s = np.sqrt((sigma_v / C_KMS) ** 2 - (1 / self.R / FWHM) ** 2) / self.dln                 # in pixels
        n = int(np.ceil(5 * s)); g = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2); npix = len(self.wave)
        centers = np.arange(0, npix, factor); norm = np.zeros(len(centers))
        for t, v in zip(range(-n, n + 1), g): norm += v * ((centers + t >= 0) & (centers + t < npix))
        new = copy.copy(self); new.nets, new.starts = [], []
        for start, layers in zip(self.starts, self.nets):
            W, c = (np.asarray(a) for a in layers[-1]); m = len(c)
            i0, i1 = np.searchsorted(centers, (start - n, start + m + n)); k = centers[i0:i1] - start
            W2, c2 = np.zeros((len(k), W.shape[1]), "float32"), np.zeros(len(k))
            for t, v in zip(range(-n, n + 1), g):
                ok = (k + t >= 0) & (k + t < m)
                W2[ok] += np.float32(v) * W[k[ok] + t]; c2[ok] += v * c[k[ok] + t]
            W2 /= norm[i0:i1, None]; c2 /= norm[i0:i1]
            new.nets.append(layers[:-1] + [(jnp.asarray(W2, "float32"), jnp.asarray(c2, "float32"))]); new.starts.append(int(i0))
        new.wave = self.wave[centers]; new.R = C_KMS / FWHM / sigma_v; new._set_grid()
        return new

    def cfe_ceiling(self, feh):
        """Highest [C/Fe] covered by the training grid at this [Fe/H]; above it the networks extrapolate."""
        if self.ceiling not in ("v1", "v2"):
            return float(self.hi[4])
        return float(min(self.hi[4], max(np.clip(-feh, 1.0, 3.0), 2.0 if self.ceiling == "v2" else 1.0)))

    # weights are passed explicitly by the fitter, so that jit does not embed them in the program as constants
    def evaluate(self, nets, labels):
        return self.evaluate_jac(nets, jnp.asarray(labels)[None], False)[0][0]

    def evaluate_jac(self, nets, labels, jac=True):
        """labels (n, 6) -> flux (n, npix), and its derivatives (n, 6, npix) per unit of each label."""
        scale = 1 / (self.hi - self.lo); n = labels.shape[0]
        x = ((labels - self.lo) * scale - 0.5).astype("float32")
        if self.act == "silu":
            def act(z): s = jax.nn.sigmoid(z); return z * s, s * (1 + z * (1 - s))
        else:
            def act(z): s = jnp.where(z > 0, 1.0, 0.01).astype(z.dtype); return z * s, s
        out = jnp.zeros((n, len(self.wave)), "float32"); dout = jnp.zeros((n, 6, len(self.wave)), "float32")
        for start, layers in zip(self.starts, nets):
            h = x; d = jnp.broadcast_to(jnp.diag(jnp.asarray(scale, "float32")), (n, 6, 6)).reshape(6 * n, 6)
            for i, (W, b) in enumerate(layers):
                h = h @ W.T + b
                if jac: d = d @ W.T
                if i < len(layers) - 1:
                    h, s = act(h)
                    if jac: d = (d.reshape(n, 6, -1) * s[:, None]).reshape(6 * n, -1)
            sl = slice(start, start + h.shape[1])
            out = out.at[:, sl].add(h)
            if jac: dout = dout.at[:, :, sl].add(d.reshape(n, 6, -1))
        return out, dout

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
        k, w = self._kernel(wave_obs, rv, sigma_v, nhalf)[:2]
        return (w * flux[k]).sum(1)

    def _kernel(self, wave_obs, rv, sigma_v, nhalf):
        """Model pixels (nobs, 2 nhalf + 1), their normalized weights, and the derivative of the weights with rv."""
        pos = (jnp.log(wave_obs) - jnp.log1p(rv / C_KMS) - self.lnw0) / self.dln
        i0 = jnp.round(pos).astype(int); t = jnp.arange(-nhalf, nhalf + 1)
        var = (jnp.broadcast_to(sigma_v, pos.shape) / C_KMS / self.dln) ** 2 - (1 / self.R / FWHM / self.dln) ** 2
        var = jnp.maximum(var, 0.25).astype("float32")[:, None]; u = t.astype("float32") - (pos - i0).astype("float32")[:, None]
        w = jnp.exp(-0.5 * u ** 2 / var); w = w / w.sum(1, keepdims=True)
        g = u / var; dw = w * (g - (w * g).sum(1, keepdims=True)) * jnp.asarray(-1 / (C_KMS + rv) / self.dln, "float32")
        return jnp.clip(i0[:, None] + t, 0, len(self.wave) - 1), w, dw
