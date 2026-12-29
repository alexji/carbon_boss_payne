"""[C/Fe] from one spectrum, with priors on the other labels (e.g. from MINESweeper).

For every [C/Fe] on a grid (coarse over the full range, then refined around the minimum), the remaining labels and the radial velocity are optimized under Gaussian priors, and the
continuum polynomial is solved linearly at every step. The resulting profile chi^2([C/Fe]) gives the estimate, its
(possibly asymmetric) interval, and upper/lower limits. It handles weak or double-peaked solutions that a single
gradient fit would miss.
"""
import numpy as np
import jax
import jax.numpy as jnp
from .model import C_KMS

NUIS = np.array([0, 1, 2, 3, 5])             # all labels but [C/Fe]
STEP = np.array([100., 0.2, 0.1, 0.1, 0.3, 10.])   # parameter units used by the optimizer (last = RV km/s)

# CN bands are masked by default: the training grid has [N/Fe]=0, so CN strength would bias carbon in N-rich stars.
CN_MASK = ((4120., 4220.),)
SKY_MASK = ((5570., 5590.),)                 # observed frame


class Fitter:
    def __init__(self, emulator, wrange=(4000., 5750.), mask=CN_MASK, sky=SKY_MASK, order=8, cfe=None,
                 model_err=0.005, niter=20, ba_prior=(0.0, 0.7), sigma_v_max=130.):
        self.wrange, self.mask, self.sky = tuple(wrange), tuple(mask), tuple(sky)
        # 1% margin = 3000 km/s for the Doppler shift and the LSF wings
        self.emu = emulator = emulator.restrict(wrange[0] * 0.99, wrange[1] * 1.01)
        self.order, self.model_err, self.niter, self.ba_prior = order, model_err, niter, ba_prior
        lo, hi = emulator.lo[4], emulator.hi[4]
        self.cfe = np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.2 - 1e-6)) + 1) if cfe is None else np.asarray(cfe, float)
        if len(self.cfe) < 4 or self.cfe[0] < lo - 1e-6 or self.cfe[-1] > hi + 1e-6:
            raise ValueError(f"cfe needs at least 4 values inside the model range [{lo:g}, {hi:g}]")
        self.nhalf = emulator.half_width(sigma_v_max); self.sigma_v_max = sigma_v_max
        # arrays are padded to one length: SDSS pixel grids differ by a pixel or so, and JAX recompiles for new shapes
        self.npad = 64 * int(np.ceil((np.log10(wrange[1] / wrange[0]) / 1e-4 + 2) / 64))
        self.ncompile = 0
        self._profile = jax.jit(self._all)

    # --- core -----------------------------------------------------------------------------------------------------
    def _all(self, nets, cfe, q0, *a):
        self.ncompile += 1                   # Python side effect: runs only when JAX traces, i.e. compiles
        return jax.vmap(lambda c, q: self._one(nets, c, q, *a))(cfe, q0)

    def _model(self, nets, p, cfe, wave, sigv):
        # keep labels inside the training box: outside it the network extrapolates
        lab = jnp.clip(p[:5], self.emu.lo[NUIS], self.emu.hi[NUIS])
        lab = jnp.stack([lab[0], lab[1], lab[2], lab[3], cfe, lab[4]])
        return self.emu.observe(self.emu.evaluate(nets, lab), wave, p[5], sigv, self.nhalf)

    @staticmethod
    def _continuum(m, flux, w, B):
        M = (w * m)[:, None] * B
        c = jnp.linalg.solve(M.T @ M + 1e-9 * jnp.eye(B.shape[1]), M.T @ (w * flux))
        return M, c

    def _one(self, nets, cfe, q0, mu, isig, wave, flux, w, sigv, B):
        def res(q):
            M, c = self._continuum(self._model(nets, mu + q * STEP, cfe, wave, sigv), flux, w, B)
            return jnp.concatenate([w * flux - M @ c, q * STEP * isig])
        both = lambda q: (res(q), jax.jacfwd(res)(q))

        def step(s):                         # Levenberg-Marquardt
            n, q, lam, r, J, _ = s
            H = J.T @ J
            dq = -jnp.linalg.solve(H + lam * jnp.diag(jnp.diag(H) + 1e-8), J.T @ r)
            rl = r + J @ dq; expected = r @ r - rl @ rl
            rn, Jn = both(q + dq); ok = rn @ rn < r @ r
            # converged when the linear model promises less than 0.05 in chi^2, or no step helps (float32 noise)
            done = (expected < 0.05) & (lam < 1) | (lam > 1e4)
            return n + 1, jnp.where(ok, q + dq, q), jnp.where(ok, lam * 0.1, lam * 10.0), jnp.where(ok, rn, r), jnp.where(ok, Jn, J), done
        r0, J0 = both(q0)
        n, q, _, r, _, done = jax.lax.while_loop(lambda s: ~s[5] & (s[0] < self.niter), step, (0, q0, 1e-2, r0, J0, False))
        return r @ r, q, done, n

    def _scan(self, *a):
        """Profile on the coarse grid, then zoom in on the minimum until the grid resolves its width."""
        x, chi2, q, done, nit = np.zeros(0), np.zeros(0), np.zeros((0, 6)), np.zeros(0, bool), 0
        new, q0, m = self.cfe, np.zeros((len(self.cfe), 6)), len(self.cfe)
        for level in range(4):
            c2, qq, dd, nn = map(np.asarray, self._profile(self.emu.nets, new, q0, *a))
            if not np.all(np.isfinite(c2)):
                raise ValueError("the fit did not give a finite chi^2")
            x, k = np.unique(np.concatenate([x, new]), return_index=True)
            chi2, q, done = np.concatenate([chi2, c2])[k], np.concatenate([q, qq])[k], np.concatenate([done, dd])[k]
            nit += int(nn.max()); d = chi2 - chi2.min(); near = np.where(d < 9)[0]
            lo, hi = max(near[0] - 1, 0), min(near[-1] + 1, len(x) - 1)
            # resolved: neighbours around the minimum differ by little in chi^2, so linear interpolation is accurate
            if np.abs(np.diff(chi2[lo:hi + 1]))[(np.minimum(d[lo:hi], d[lo + 1:hi + 1]) < 4)].max() < 2.5:
                break
            new = np.linspace(x[lo], x[hi], m + 2)[1:-1]
            q0 = np.stack([np.interp(new, x, q[:, j]) for j in range(6)], 1)
        return x, chi2, q, done, nit

    # --- user interface -------------------------------------------------------------------------------------------
    def prepare(self, spec, rv):
        """Window, mask, scale and pad a spectrum -> wave, flux, weight (0 = unused), LSF sigma, continuum basis."""
        wave = np.asarray(spec["wave"], float); f = np.asarray(spec["flux"], float); iv = np.asarray(spec["ivar"], float)
        sigv = np.broadcast_to(np.asarray(spec["sigma_v"], float), wave.shape)
        s = (wave > self.wrange[0]) & (wave < self.wrange[1])
        wave, f, iv, sigv = wave[s], f[s], iv[s], sigv[s]
        rest = wave / (1 + rv / C_KMS)
        good = (iv > 0) & np.isfinite(iv) & np.isfinite(f) & np.isfinite(sigv)
        good &= (rest > self.emu.wave[0] * 1.002) & (rest < self.emu.wave[-1] * 0.998)
        for lo, hi in self.mask: good &= ~((rest > lo) & (rest < hi))
        for lo, hi in self.sky: good &= ~((wave > lo) & (wave < hi))
        if good.sum() < 200:
            raise ValueError(f"only {int(good.sum())} usable pixels")
        if sigv[good].max() > self.sigma_v_max:
            raise ValueError(f"LSF sigma {sigv[good].max():.0f} km/s exceeds sigma_v_max={self.sigma_v_max}")
        med = np.median(f[good])
        if not med > 0:
            raise ValueError("median flux is not positive")
        f = np.where(good, f, 0.0) / med
        var = 1 / np.where(good, iv * med ** 2, 1.0) + self.model_err ** 2
        w = np.where(good, 1 / np.sqrt(var), 0.0)
        x = 2 * (wave - self.wrange[0]) / (self.wrange[1] - self.wrange[0]) - 1
        B = np.polynomial.legendre.legvander(x, self.order)
        n = len(wave); npad = max(self.npad, 64 * int(np.ceil(n / 64))) - n
        pad = lambda a, v: np.concatenate([a, np.full((npad,) + a.shape[1:], v)])
        return [pad(wave, wave[-1]), pad(f, 0.0), pad(w, 0.0), pad(np.where(good, sigv, 60.0), 60.0), pad(B, 0.0)]

    def fit(self, spec, labels, errors, rv=0.0, rv_err=10.0, floors=(75., 0.15, 0.10, 0.08)):
        """labels, errors: (Teff, logg, FeH, aFe) and 1-sigma uncertainties; `floors` are added in quadrature.

        Returns a dict: cfe (best fit), cfe_lo, cfe_hi (68%), cfe_err, cfe_ul95, cfe_ll95, is_upper_limit,
        is_lower_limit, extrapolated, chi2, dof, snr, the optimized labels, flags, and the profile (cfe_grid, chi2_grid).
        """
        labels, errors = np.asarray(labels, float), np.asarray(errors, float)
        if not (np.all(np.isfinite(labels)) and np.all(np.isfinite(errors)) and np.isfinite(rv)):
            raise ValueError("non-finite input labels, errors or rv")
        lo, hi = self.emu.lo, self.emu.hi
        mu = np.r_[labels, self.ba_prior[0], rv]
        isig = 1 / np.r_[np.hypot(errors, floors), self.ba_prior[1], rv_err]
        wave, f, w, sigv, B = self.prepare(spec, rv)
        x, chi2, q, done, nit = self._scan(mu, isig, wave, f, w, sigv, B)
        used = w > 0; dof = int(used.sum()) - B.shape[1] - 1
        out = summarize(x, chi2, max(1.0, chi2.min() / dof))
        i = int(np.argmin(chi2)); p = mu + q[i] * STEP; p[:5] = np.clip(p[:5], lo[NUIS], hi[NUIS])
        noise = np.sqrt(np.maximum(1 / w[used] ** 2 - self.model_err ** 2, 1e-12))
        ceiling = self.emu.cfe_ceiling(p[2])
        out.update(chi2=float(chi2[i]), dof=dof, snr=float(np.median(f[used] / noise)),
                   labels=dict(zip(("Teff", "logg", "FeH", "aFe", "BaFe"), map(float, p[:5]))), rv=float(p[5]),
                   input_outside_grid=bool(np.any((labels < lo[:4]) | (labels > hi[:4]))),
                   cfe_ceiling=ceiling, extrapolated=bool(out["cfe_hi"] > ceiling + 1e-6 and ceiling < hi[4] - 1e-6),
                   converged=bool(done[i]), niter=nit, cfe_grid=x, chi2_grid=chi2)
        return out

    def best_model(self, spec, result, rv):
        """-> wave, data, model (continuum included) for plotting, with masked pixels as NaN data."""
        wave, f, w, sigv, B = self.prepare(spec, rv)
        p = np.r_[[result["labels"][k] for k in ("Teff", "logg", "FeH", "aFe", "BaFe")], result["rv"]]
        m = self._model(self.emu.nets, p, result["cfe"], wave, sigv)
        c = self._continuum(m, f, w, B)[1]
        n = int((np.diff(wave) > 0).sum()) + 1                                      # drop the padding
        return wave[:n], np.where(w > 0, f, np.nan)[:n], np.asarray(m * (B @ c))[:n]


def summarize(cfe, chi2, scale=1.0):
    """Posterior summary (flat prior on [C/Fe] over the grid) of a chi^2 profile; chi^2 is divided by `scale`.

    chi^2 is interpolated linearly: a polynomial can undershoot next to a steep rise and invent a minimum.
    """
    x = np.unique(np.concatenate([np.linspace(cfe[0], cfe[-1], 4001)] + [np.linspace(a, b, 9) for a, b in zip(cfe[:-1], cfe[1:])]))
    c = np.interp(x, cfe, chi2)
    L = np.exp(-0.5 * (c - c.min()) / scale)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (L[1:] + L[:-1]) * np.diff(x))]); cdf /= cdf[-1]
    q = lambda v: float(np.interp(v, cdf, x))
    k = int(np.argmin(chi2)); best = float(cfe[k])
    if 0 < k < len(cfe) - 1:                  # vertex of the parabola through the lowest point and its neighbours
        a, b = np.polyfit(cfe[k - 1:k + 2] - best, chi2[k - 1:k + 2], 2)[:2]
        if a > 0:
            best += float(np.clip(-b / (2 * a), 0.5 * (cfe[k - 1] - cfe[k]), 0.5 * (cfe[k + 1] - cfe[k])))
    lo, hi = q(0.16), q(0.84)
    return dict(cfe=best, cfe_lo=lo, cfe_hi=hi, cfe_err=0.5 * (hi - lo), cfe_ul95=q(0.95), cfe_ll95=q(0.05),
                # a limit = the grid edge is not excluded at 2 sigma
                is_upper_limit=bool(L[0] > np.exp(-2)), is_lower_limit=bool(L[-1] > np.exp(-2)))
