"""One abundance ([C/Fe], [Fe/H], [alpha/Fe] or [Ba/Fe]) from one spectrum, with priors on the other labels (e.g. from
MINESweeper).

chi^2 is computed on a grid of the abundance (coarse over the full range, then refined around the minimum). The profile
gives the estimate, its (possibly asymmetric) interval, and upper/lower limits. It handles weak or double-peaked
solutions that a single gradient fit would miss. At every grid value, either
  vary="all":        the other labels and the radial velocity are optimized under Gaussian priors, and the continuum
                     polynomial is solved linearly at every step, or
  vary="abundance":  everything else, continuum included, stays at an initial model.
"""
import numpy as np
import jax
import jax.numpy as jnp
from .model import C_KMS, FWHM, LABELS

# element -> (index of its label, name of its output columns)
ELEMENTS = {"C": (4, "cfe"), "Fe": (2, "feh"), "alpha": (3, "afe"), "Ba": (5, "bafe")}
STEPS = np.array([100., 0.2, 0.1, 0.1, 0.2, 0.3, 10.])   # parameter units used by the optimizer (last = RV km/s)
others = lambda j: np.delete(np.arange(6), j)            # the labels optimized while label j is on the grid

# CN bands are masked by default: the training grid has [N/Fe]=0, so CN strength would bias carbon in N-rich stars.
CN_MASK = ((4120., 4220.),)
SKY_MASK = ((5570., 5590.),)                 # observed frame
MGB_RANGE, MGB_WINDOW = (5050., 5450.), (5150., 5200.)     # local continuum; Mg b triplet (rest frame)


class Fitter:
    def __init__(self, emulator, wrange=(4000., 5750.), mask=CN_MASK, sky=SKY_MASK, order=16, cfe=None, grids=None,
                 model_err=0.005, niter=20, ba_prior=(0.0, 0.7), cfe_prior=(0.0, 1.0), sigma_v_max=130., sigma_v_min=45.,
                 window=None, fix_continuum=False, measure_noise=False):
        """cfe: coarse grid of [C/Fe]; grids: the same for any element, e.g. {"Ba": values}. Default: every 0.2 dex.
        ba_prior, cfe_prior: mean and sigma for [Ba/Fe] and [C/Fe] while another abundance is measured.
        window: (lo, hi) in the rest frame. Only these pixels are fitted. The other pixels of wrange set the continuum: it is
            refitted to them with the initial model, and its uncertainty enters the fit unless fix_continuum=True.
        measure_noise: with a window, reduce the listed noise if the other pixels scatter less about the model than it says
            (output noise_scale, 0.3 to 1; never increased)."""
        if measure_noise and not window: raise ValueError("measure_noise needs a window, e.g. Fitter.mgb(emulator, measure_noise=True)")
        self.window, self.fix_continuum, self.measure_noise = window, fix_continuum, measure_noise
        self.nextra = order + 1 if window else 0          # rows added to the data for the continuum, see _local
        self.wrange, self.mask, self.sky = tuple(wrange), tuple(mask), tuple(sky)
        # 1% margin = 3000 km/s for the Doppler shift and the LSF wings
        emulator = emulator.restrict(wrange[0] * 0.99, wrange[1] * 1.01)
        # Smooth the model part of the way to the instrumental resolution and use wider pixels: same result, less work.
        # The rest of the LSF keeps a sigma of at least one wide pixel, which samples it accurately.
        f = int(sigma_v_min / np.sqrt(2) / C_KMS / emulator.dln); s = np.sqrt(sigma_v_min ** 2 - (f * emulator.dln * C_KMS) ** 2)
        if f > 1 and s > 1.2 * C_KMS / emulator.R / FWHM:
            emulator = emulator.coarsen(f, s)
        self.emu = emulator; self.sigma_v_min = sigma_v_min
        self.order, self.model_err, self.niter, self.ba_prior, self.cfe_prior = order, model_err, niter, ba_prior, cfe_prior
        given = dict(grids or {})
        if cfe is not None: given["C"] = cfe
        if set(given) - set(ELEMENTS):
            raise ValueError(f"unknown element in grids; choose from {', '.join(ELEMENTS)}")
        self.grids = {}
        for el, (j, key) in ELEMENTS.items():
            lo, hi = emulator.lo[j], emulator.hi[j]
            g = np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.2 - 1e-6)) + 1) if el not in given else np.asarray(given[el], float)
            if len(g) < 4 or g[0] < lo - 1e-6 or g[-1] > hi + 1e-6 or np.any(np.diff(g) <= 0):
                raise ValueError(f"the {key} grid needs at least 4 increasing values inside the model range [{lo:g}, {hi:g}]")
            self.grids[el] = g
        self.cfe = self.grids["C"]
        self.nhalf = emulator.half_width(sigma_v_max); self.sigma_v_max = sigma_v_max
        # arrays are padded to one length: SDSS pixel grids differ by a pixel or so, and JAX recompiles for new shapes
        self.npad = 64 * int(np.ceil((np.log10(wrange[1] / wrange[0]) / 1e-4 + 2) / 64))
        self.ncompile = 0
        self._profile = jax.jit(self._all, static_argnums=0)
        self._profile_fixed = jax.jit(self._fixed, static_argnums=0)

    @classmethod
    def mgb(cls, emulator, **kwargs):
        """Fitter for [alpha/Fe] from the Mg b triplet, 5150-5200 A, after refitting an order-5 continuum to the rest of
        5050-5450 A. Use element="alpha". measure_noise=True also rescales the listed errors to the scatter found there."""
        return cls(emulator, **{"wrange": MGB_RANGE, "order": 5, "window": MGB_WINDOW, **kwargs})

    # --- core -----------------------------------------------------------------------------------------------------
    def _model(self, nets, p, val, wave, sigv, j=4):
        """Spectra (n, npix) for n values `val` of label j and parameter sets p = (the 5 other labels, rv), and
        derivatives with p (n, 6, npix)."""
        NUIS = others(j)
        # keep labels inside the training box: outside it the network extrapolates
        lab = jnp.clip(p[:, :5], self.emu.lo[NUIS], self.emu.hi[NUIS])
        flux, dflux = self.emu.evaluate_jac(nets, jnp.insert(lab, j, val, axis=1))

        def observe(f, df, rv):
            k, w, dw = self.emu._kernel(wave, rv, sigv, self.nhalf); f = f[k]
            return (w * f).sum(1), jnp.concatenate([jnp.einsum("ij,ijl->li", w, df.T[k]), (dw * f).sum(1)[None]])
        m, dm = jax.vmap(observe)(flux, dflux[:, NUIS], p[:, 5])
        return m.astype("float64"), dm.astype("float64")

    @staticmethod
    def _continuum(m, flux, w, B):
        M = (w * m)[:, None] * B
        c = jnp.linalg.solve(M.T @ M + 1e-9 * jnp.eye(B.shape[1]), M.T @ (w * flux))
        return M, c

    def _pin(self, m, value):
        """Set the model in the added continuum rows (the last ones), where it does not depend on the labels."""
        return m.at[..., m.shape[-1] - self.nextra:].set(value) if self.nextra else m

    def _local(self, p, rv, wave, flux, w, sigv, B):
        """Keep only the window, and add rows that hold the continuum at its fit to the other pixels (model p).

        That fit gives coefficients c0 with inverse covariance G = R'R; the rows R c = R c0 add (c-c0)'G(c-c0) to chi^2."""
        rest = wave / (1 + rv / C_KMS); inside = (rest > self.window[0]) & (rest < self.window[1])
        nin, nout = int((inside & (w > 0)).sum()), int((~inside & (w > 0)).sum())
        if nin < 20 or nout < 50: raise ValueError(f"only {nin} usable pixels in the window and {nout} around it")
        m = np.asarray(self._model(self.emu.nets, np.delete(p, 4)[None], p[4:5], wave, sigv)[0][0])
        def continuum(w):
            M = (np.where(inside, 0.0, w) * m)[:, None] * B; G = M.T @ M + 1e-9 * np.eye(B.shape[1])
            return G, np.linalg.solve(G, M.T @ (w * flux))
        G, c0 = continuum(w); scale = 1.0
        if self.measure_noise:
            var = 1 / np.where(w > 0, w, 1.0) ** 2 - self.model_err ** 2; use = (w > 0) & ~inside
            z = np.where(use, (flux - m * (B @ c0)) / np.sqrt(np.maximum(var, 1e-12)), 0.0)
            s2 = (z ** 2).sum() / (nout - B.shape[1])
            # resampled pixels are correlated: noise averaged over a line is larger than the pixel scatter suggests
            rho = sum((z[l:] * z[:-l]).sum() / max((use[l:] & use[:-l]).sum(), 1) for l in (1, 2, 3)) / ((z ** 2).sum() / nout)
            scale = float(np.clip(np.sqrt(s2 * np.clip(1 + 2 * rho, 1.0, 3.0)), 0.3, 1.0))
            w = np.where(w > 0, 1 / np.sqrt(var * scale ** 2 + self.model_err ** 2), 0.0); G, c0 = continuum(w)
        R = np.linalg.cholesky(G).T * (1e3 if self.fix_continuum else 1.0)
        n = self.nextra; add = lambda a, v: np.concatenate([a, np.full(n, v)])
        return [add(wave, wave[-1]), np.r_[flux, R @ c0], add(np.where(inside, w, 0.0), 1.0), add(sigv, 60.0), np.r_[B, R]], nin, scale

    def _fixed(self, j, nets, val, p, wave, flux, w, sigv, B):
        """chi^2 for the values `val` of label j; p (all 6 labels, rv) and the best continuum for p stay fixed."""
        self.ncompile += 1
        q = jnp.delete(p, j)
        m = self._pin(self._model(nets, q[None], p[j][None], wave, sigv, j)[0][0], 1.0)
        wc = w.at[:len(w) - self.nextra].set(0.0) if self.nextra else w      # with a window: continuum from outside it
        cont = B @ self._continuum(m, flux, wc, B)[1]; w = self._pin(w, 0.0)
        lab = jnp.tile(p[:6], (len(val), 1)).at[:, j].set(val); f = self.emu.evaluate_jac(nets, lab, False)[0]
        k, a = self.emu._kernel(wave, p[6], sigv, self.nhalf)[:2]
        return jax.vmap(lambda y: ((w * (flux - (a * y[k]).sum(1) * cont)) ** 2).sum())(f)

    def _all(self, j, nets, val, q0, mu, isig, wave, flux, w, sigv, B):
        """Optimize the nuisance parameters q (in units of STEP) at every value `val` of label j: Levenberg-Marquardt."""
        NUIS, STEP = others(j), np.delete(STEPS, j)
        self.ncompile += 1                   # Python side effect: runs only when JAX traces, i.e. compiles
        T = STEP * isig
        big = jnp.array([1e9]); qlo = (jnp.concatenate([self.emu.lo[NUIS], -big]) - mu) / STEP
        qhi = (jnp.concatenate([self.emu.hi[NUIS], big]) - mu) / STEP; q0 = jnp.clip(q0, qlo, qhi)

        # leaky ReLU has kinks: chi^2 is rough at the level of a few tenths, and a tighter tolerance only wastes steps
        tol, lam_max = (0.05, 1e4) if self.emu.act == "silu" else (0.3, 1e2)

        def one(m, dm, q):                   # -> chi^2, gradient and Gauss-Newton matrix
            M, c = self._continuum(m, flux, w, B)
            r = w * flux - M @ c
            a = dm * (w * STEP[:, None])     # exact derivative of r, including the change of the best continuum
            u = a * (B @ c); G = M.T @ M + 1e-9 * jnp.eye(B.shape[1])
            J = jnp.linalg.solve(G, (u @ M - (a * r) @ B).T).T @ M.T - u
            return r @ r + (q * T) @ (q * T), J @ r + q * T ** 2, J @ J.T + jnp.diag(T ** 2)

        def evaluate(q):
            m, dm = self._model(nets, mu + q * STEP, val, wave, sigv, j); m, dm = self._pin(m, 1.0), self._pin(dm, 0.0)
            return jax.vmap(one)(m, dm, q)

        def step(s):
            n, q, lam, c2, g, H, old = s
            # labels sitting on the edge of the training box and pushed outwards stay fixed
            free = ~(((q <= qlo) & (g > 0)) | ((q >= qhi) & (g < 0))); gf = g * free
            Hf = H * free[:, :, None] * free[:, None, :]
            D = jax.vmap(jnp.diag)(jnp.where(free, lam[:, None] * jnp.diagonal(H, axis1=1, axis2=2), 1.0))
            dq = -jnp.linalg.solve(Hf + D, gf[..., None])[..., 0]
            gain = -(2 * (dq * gf).sum(1) + jnp.einsum("ni,nij,nj->n", dq, Hf, dq))    # expected decrease of chi^2
            qn = jnp.clip(q + dq, qlo, qhi); c2n, gn, Hn = evaluate(qn); ok = (c2n < c2) & ~old; o = ok[:, None]
            c2new = jnp.where(ok, c2n, c2)
            # finished: the linear model promises less than tol, or no step helps (float32 noise),
            # or this value is certainly excluded, so that its exact chi^2 does not matter
            done = old | ((gain < tol) & (lam < 1)) | (lam > lam_max) | ((n > 1) & (c2new - 2 * gain > c2new.min() + 60 * jnp.maximum(1.0, c2new.min() / (w > 0).sum())))
            return (n + 1, jnp.where(o, qn, q), jnp.where(ok, lam * 0.1, lam * 10.0), c2new, jnp.where(o, gn, g),
                    jnp.where(ok[:, None, None], Hn, H), done)
        n0 = len(val)
        s = jax.lax.while_loop(lambda s: (~s[6]).any() & (s[0] < self.niter), step,
                               (0, q0, jnp.full(n0, 1e-2)) + evaluate(q0) + (jnp.zeros(n0, bool),))
        return s[3], s[1], s[6], s[0]

    def _scan(self, profile, grid, start):
        """Profile on the coarse grid, then zoom in on the minimum until the grid resolves its width."""
        x, chi2, q, done, nit = np.zeros(0), np.zeros(0), np.zeros((0, 6)), np.zeros(0, bool), 0
        new, q0, m = grid, np.tile(start, (len(grid), 1)), 9        # 9 new values per refinement
        for level in range(5):
            c2, qq, dd, nn = map(np.asarray, profile(new, q0))
            if not np.all(np.isfinite(c2)):
                raise ValueError("the fit did not give a finite chi^2")
            x, k = np.unique(np.concatenate([x, new]), return_index=True)
            chi2, q, done = np.concatenate([chi2, c2])[k], np.concatenate([q, qq])[k], np.concatenate([done, dd])[k]
            nit += int(nn); d = chi2 - chi2.min(); near = np.where(d < 9)[0]
            lo, hi = max(near[0] - 1, 0), min(near[-1] + 1, len(x) - 1)
            # resolved: neighbours around the minimum differ by little in chi^2, so linear interpolation is accurate
            if np.abs(np.diff(chi2[lo:hi + 1]))[(np.minimum(d[lo:hi], d[lo + 1:hi + 1]) < 4)].max() < 2.5:
                break
            new = np.round(np.linspace(x[lo], x[hi], m + 2)[1:-1], 6)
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
        if good.sum() < 200 and not self.window:
            raise ValueError(f"only {int(good.sum())} usable pixels")
        if sigv[good].max() > self.sigma_v_max:
            raise ValueError(f"LSF sigma {sigv[good].max():.0f} km/s exceeds sigma_v_max={self.sigma_v_max}")
        if sigv[good].min() < self.sigma_v_min:
            raise ValueError(f"LSF sigma {sigv[good].min():.0f} km/s is below sigma_v_min={self.sigma_v_min}")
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

    def fit(self, spec, labels, errors, rv=0.0, rv_err=10.0, floors=(75., 0.15, 0.10, 0.08), element="C", vary="all",
            initial=None):
        """labels, errors: (Teff, logg, FeH, aFe) and 1-sigma uncertainties; `floors` are added in quadrature.

        element: "C", "Fe", "alpha" or "Ba": the abundance to measure. It has a flat prior; its own input value is ignored.
        vary: "all" re-optimizes the other labels, velocity and continuum at every abundance; "abundance" keeps them at
            the initial model, so the errors are conditional on it.
        initial: dict with Teff, logg, FeH, aFe, CFe, BaFe, rv (e.g. "model" of an earlier result for this spectrum), used
            as the fixed model or as the starting point. By default it is the result of a carbon fit with vary="all"; with
            a window, the input labels.

        Returns a dict. With KEY = cfe, feh, afe or bafe: KEY (best fit), KEY_lo, KEY_hi (68%), KEY_err, KEY_ul95, KEY_ll95,
        and the profile (KEY_grid, chi2_grid); is_upper_limit, is_lower_limit, extrapolated, chi2, dof, snr, `labels` (the
        other five), rv, flags, and `model` (all labels and rv at the best fit).
        """
        if element not in ELEMENTS: raise ValueError(f"element must be one of {', '.join(ELEMENTS)}, not {element!r}")
        if vary not in ("all", "abundance"): raise ValueError(f'vary must be "all" or "abundance", not {vary!r}')
        j, key = ELEMENTS[element]; oth = others(j); STEP = np.delete(STEPS, j)
        labels, errors = np.asarray(labels, float), np.asarray(errors, float)
        if not (np.all(np.isfinite(labels)) and np.all(np.isfinite(errors)) and np.isfinite(rv)):
            raise ValueError("non-finite input labels, errors or rv")
        lo, hi = self.emu.lo, self.emu.hi
        if initial is None and self.window:   # too little information here for a carbon fit
            initial = dict(zip(LABELS + ("rv",), (*labels, self.cfe_prior[0], self.ba_prior[0], rv)))
        if initial is None and (element != "C" or vary == "abundance"):
            initial = self.fit(spec, labels, errors, rv, rv_err, floors)["model"]
        if initial is not None:
            p0 = np.array([initial[k] for k in LABELS + ("rv",)], float)
            if not np.all(np.isfinite(p0)): raise ValueError("non-finite value in the initial model")
            p0[:6] = np.clip(p0[:6], lo, hi)
        mu = np.delete(np.r_[labels, self.cfe_prior[0], self.ba_prior[0], rv], j)
        isig = 1 / np.delete(np.r_[np.hypot(errors, floors), self.cfe_prior[1], self.ba_prior[1], rv_err], j)
        wave, f, w, sigv, B = self.prepare(spec, rv)
        if self.window: (wave, f, w, sigv, B), nin, scale = self._local(p0, rv, wave, f, w, sigv, B)
        start = np.zeros(6) if initial is None else (np.delete(p0, j) - mu) / STEP
        if vary == "all":
            run = lambda v, q0: self._profile(j, self.emu.nets, v, q0, mu, isig, wave, f, w, sigv, B)
        else:
            run = lambda v, q0: (self._profile_fixed(j, self.emu.nets, v, p0, wave, f, w, sigv, B), q0, np.ones(len(v), bool), 1)
        x, chi2, q, done, nit = self._scan(run, self.grids[element], start)
        used = w > 0
        if self.window: used[-self.nextra:] = False; dof = nin - 1
        else: dof = int(used.sum()) - B.shape[1] - 1
        out = summarize(x, chi2, max(1.0, chi2.min() / dof), key)
        i = int(np.argmin(chi2)); clip = lambda p: np.r_[np.clip(p[:5], lo[oth], hi[oth]), p[5]]
        p = clip(mu + q[i] * STEP)
        # the best fit lies between grid values, so the other parameters are interpolated to it
        full = np.insert(clip(mu + np.array([np.interp(out[key], x, c) for c in q.T]) * STEP), j, out[key])
        noise = np.sqrt(np.maximum(1 / w[used] ** 2 - self.model_err ** 2, 1e-12))
        ceiling = self.emu.cfe_ceiling(p[2] if element == "C" else full[2])
        top = out["cfe_hi"] if element == "C" else full[4]
        given = oth[oth < 4]                  # input labels that matter here
        out.update(element=element, vary=vary, chi2=float(chi2[i]), dof=dof, snr=float(np.median(f[used] / noise)),
                   labels=dict(zip((LABELS[k] for k in oth), map(float, p[:5]))), rv=float(p[5]),
                   model=dict(zip(LABELS + ("rv",), map(float, full))),
                   input_outside_grid=bool(np.any((labels < lo[:4])[given] | (labels > hi[:4])[given])),
                   cfe_ceiling=ceiling, extrapolated=bool(top > ceiling + 1e-6 and ceiling < hi[4] - 1e-6),
                   converged=bool(done[i]), niter=nit, chi2_grid=chi2)
        out[key + "_grid"] = x
        if self.window: out["noise_scale"] = scale
        return out

    def best_model(self, spec, result, rv):
        """-> wave, data, model (continuum included) for plotting, with masked pixels as NaN data. `rv` as given to fit.

        The continuum is solved again for the best fit (also for vary="abundance")."""
        wave, f, w, sigv, B = self.prepare(spec, rv)
        p = np.array([result["model"][k] for k in LABELS + ("rv",)])
        m = self._model(self.emu.nets, np.delete(p, 4)[None], p[4:5], wave, sigv)[0][0]
        c = self._continuum(m, f, w, B)[1]
        n = int((np.diff(wave) > 0).sum()) + 1                                      # drop the padding
        return wave[:n], np.where(w > 0, f, np.nan)[:n], np.asarray(m * (B @ c))[:n]


def summarize(cfe, chi2, scale=1.0, key="cfe"):
    """Posterior summary (flat prior on the abundance over the grid) of a chi^2 profile; chi^2 is divided by `scale`.

    chi^2 is interpolated linearly: a polynomial can undershoot next to a steep rise and invent a minimum.
    """
    x = np.unique(np.concatenate([np.linspace(cfe[0], cfe[-1], 4001)] + [np.linspace(a, b, 9) for a, b in zip(cfe[:-1], cfe[1:])]))
    c = np.interp(x, cfe, chi2)
    L = np.exp(-0.5 * (c - c.min()) / scale)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (L[1:] + L[:-1]) * np.diff(x))]); cdf /= cdf[-1]
    q = lambda v: float(np.interp(v, cdf, x))
    k = int(np.argmin(chi2)); best = float(cfe[k])
    if 0 < k < len(cfe) - 1:                  # vertex of a parabola through the points near the minimum
        a, b = k - 1, k + 2
        while a > 0 and chi2[a - 1] - chi2[k] < 3 * scale: a -= 1
        while b < len(cfe) and chi2[b] - chi2[k] < 3 * scale: b += 1
        h = max(best - cfe[a], cfe[b - 1] - best); c2, c1 = np.polyfit((cfe[a:b] - best) / h, chi2[a:b] - chi2[k], 2)[:2]
        if c2 > 0:
            best += float(np.clip(-c1 / (2 * c2) * h, 0.5 * (cfe[k - 1] - cfe[k]), 0.5 * (cfe[k + 1] - cfe[k])))
    lo, hi = q(0.16), q(0.84)
    return {key: best, key + "_lo": lo, key + "_hi": hi, key + "_err": 0.5 * (hi - lo), key + "_ul95": q(0.95), key + "_ll95": q(0.05),
            # a limit = the grid edge is not excluded at 2 sigma
            "is_upper_limit": bool(L[0] > np.exp(-2)), "is_lower_limit": bool(L[-1] > np.exp(-2))}
