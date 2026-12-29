"""Recovery test: fit held-out synthetic spectra (not emulator output) made to look like BOSS data.

    python validation/mock_recovery.py model.npz STORE --out results/ --nproc 28

STORE is a directory with labels.npy, part.npy, wave.npy (uniform ln vacuum A) and spec_i16.npy (R=10,000 flux x 30000).
Each spectrum is shifted, convolved here with numpy (independently of the package), sampled on 1e-4 dex pixels, given a
wavy continuum and noise, and fitted with input labels perturbed like MINESweeper errors.
Writes stars.csv (one row per fit), summary.csv, summary.txt and recovery.png. Extra dependency: matplotlib.
"""
import argparse, csv, json, os, sys, time
from multiprocessing import get_context
import numpy as np

C, FWHM = 299792.458, 2.3548200450309493
ERR = np.array([100., 0.2, 0.1, 0.1])                       # 1-sigma errors of the input labels
G = {}


def init(a, cores):
    os.sched_setaffinity(0, [cores.get()])
    from carbon_boss_payne import Emulator, Fitter
    kw = json.loads(a.fitter)
    G.update(a=a, F=Fitter(Emulator(a.model), **kw), wave=np.load(a.store + "/wave.npy"), lab=np.load(a.store + "/labels.npy"),
             spec=np.load(a.store + "/spec_i16.npy", mmap_mode="r"), fit=json.loads(a.fit))


def degrade(lnw, flux, wave, rv, R, model_R=1e4):
    """Direct numerical convolution at each observed pixel."""
    c = np.log(wave / (1 + rv / C)); s = np.sqrt((1 / R / FWHM) ** 2 - (1 / model_R / FWHM) ** 2)
    out = np.empty(len(wave))
    for i in range(len(wave)):
        j0, j1 = np.searchsorted(lnw, (c[i] - 5 * s[i], c[i] + 5 * s[i])); k = np.exp(-0.5 * ((lnw[j0:j1] - c[i]) / s[i]) ** 2)
        out[i] = k @ flux[j0:j1] / k.sum()
    return out


def delta_chi2(F, spec, truth, rv):
    """chi^2 increase if [C/Fe] is put at its lowest value with all other labels true: is carbon measurable at all?"""
    wave, f, w, sigv, B = F.prepare(spec, rv); n = F.emu.nets
    p = np.tile(np.r_[truth[[0, 1, 2, 3, 5]], rv], (2, 1)); m = np.asarray(F._model(n, p, np.array([truth[4], F.cfe[0]]), wave, sigv)[0])
    M = (w * m[1])[:, None] * B; y = w * m[0] * (B @ np.linalg.lstsq((w * m[0])[:, None] * B, w * f, rcond=None)[0])
    return float(((y - M @ np.linalg.lstsq(M, y, rcond=None)[0]) ** 2).sum())


def run(i):
    a, F, lab = G["a"], G["F"], G["lab"][i].astype(float); rng = np.random.RandomState([a.seed, i]); rows = []
    wave = 10 ** (np.arange(np.log10(3800.), np.log10(6400.), 1e-4) + rng.uniform(0, 1e-4))
    R = np.interp(wave, [3800, 6400], [1500, 2200]); rv = rng.normal(0, 120)
    f = degrade(np.log(G["wave"]), G["spec"][i] / 30000., wave, rv, R)
    x = (wave - 5000) / 1000; cont = np.exp(rng.normal(0, 0.3) * x + rng.normal(0, 0.1) * x ** 2)
    for _ in range(4): cont *= 1 + rng.normal(0, a.wiggle) * np.sin(2 * np.pi * wave / rng.uniform(300, 1500) + rng.uniform(0, 7))
    noise, dl, drv = rng.randn(len(wave)), rng.randn(4) * ERR * a.label_errors, rng.normal(0, 5)
    dl = np.where(np.isin(np.arange(4), a.perturb), dl, 0.0)
    for snr in a.snr:
        s = dict(wave=wave, flux=cont * (f + noise / snr), ivar=(snr / cont) ** 2, sigma_v=C / R / FWHM); t = time.time()
        d = dict(star=int(i), snr=snr, **{"true_" + k: v for k, v in zip(("Teff", "logg", "FeH", "aFe", "CFe", "BaFe"), lab)})
        try:
            r = F.fit(s, lab[:4] + dl, ERR, rv=rv + drv, **G["fit"])
            d.update({k: r[k] for k in ("cfe", "cfe_lo", "cfe_hi", "cfe_err", "cfe_ul95", "cfe_ll95", "is_upper_limit", "is_lower_limit",
                                        "extrapolated", "converged", "chi2", "dof", "niter")})
            d.update({"fit_" + k: v for k, v in r["labels"].items()}, fit_rv=r["rv"] - rv, seconds=time.time() - t,
                     dchi2_true=delta_chi2(F, s, lab, rv), error="", **{"in_" + k: v for k, v in zip(("Teff", "logg", "FeH", "aFe"), lab[:4] + dl)})
        except Exception as e:
            d["error"] = f"{type(e).__name__}: {e}"
        rows.append(d)
    return rows


BINS = dict(FeH=[-4, -3, -2, -1, 0.51], Teff=[3500, 4500, 5500, 6500, 8001], CFe=[-1.01, 0, 0.5, 1, 2, 3.01])


def stats(t, s):
    """Statistics of the rows selected by s."""
    det = s & ~t["is_upper_limit"] & ~t["is_lower_limit"]; d = (t["cfe"] - t["true_CFe"]); p = d / t["cfe_err"]
    weak = s & (t["dchi2_true"] < 4); lim = s & t["is_upper_limit"]; hw = lambda v: 0.5 * np.subtract(*np.percentile(v, [84, 16])) if len(v) > 4 else np.nan
    fr = lambda k, m: k[m].mean() if m.sum() > 4 else np.nan; med = lambda v: np.median(v) if len(v) > 4 else np.nan
    return dict(n=int(s.sum()), n_measured=int(det.sum()), bias=med(d[det]), scatter=hw(d[det]), median_err=med(t["cfe_err"][det]), pull_width=hw(p[det]),
                out3=fr(np.abs(p) > 3, det), n_weak=int(weak.sum()), weak_as_limit=fr(t["is_upper_limit"], weak),
                strong_as_limit=fr(t["is_upper_limit"], s & (t["dchi2_true"] > 9)), ul95_holds=fr(t["true_CFe"] <= t["cfe_ul95"], lim))


def summarize(rows, out, title=""):
    ok = [r for r in rows if not r["error"]]; t = {k: np.array([r[k] for r in ok]) for k in ok[0] if k != "error"}; res = []
    for snr in np.unique(t["snr"]):
        s = t["snr"] == snr; res.append(dict(snr=snr, bin="all", **stats(t, s)))
        for k, e in BINS.items():
            for a, b in zip(e[:-1], e[1:]): res.append(dict(snr=snr, bin=f"{k} {a:g}..{b:g}", **stats(t, s & (t["true_" + k] >= a) & (t["true_" + k] < b))))
    with open(out + "/summary.csv", "w", newline="") as f: w = csv.DictWriter(f, res[0]); w.writeheader(); w.writerows(res)
    keys = list(res[0]); txt = [title, f"{len(rows)} fits, {len(rows) - len(ok)} failed, median {np.median(t['seconds']):.2f} s per fit, converged {t['converged'].mean():.3f}",
           "bias, scatter, median_err, pull_width, out3: stars not flagged as limits. weak: Delta chi^2 (true vs lowest [C/Fe]) < 4; strong: > 9.",
           "%4s %-16s " % ("snr", "bin") + " ".join("%10s" % k[:10] for k in keys[2:])]
    txt += ["%4g %-16s " % (r["snr"], r["bin"]) + " ".join(("%10d" if isinstance(r[k], int) else "%10.3f") % r[k] for k in keys[2:]) for r in res]
    open(out + "/summary.txt", "w").write("\n".join(txt) + "\n"); print("\n".join(txt)); return res


def figure(res, out, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = ["#257de0", "#f47230", "#00b894"]; ink = "#52514e"; plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    names = dict(FeH="true [Fe/H]", Teff="true Teff (K)", CFe="true [C/Fe]"); snrs = sorted({r["snr"] for r in res})
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row", constrained_layout=True)
    for j, (k, e) in enumerate(BINS.items()):
        for n, snr in enumerate(snrs):
            r = [q for q in res if q["snr"] == snr and q["bin"].startswith(k + " ")]; x = np.arange(len(r)) + 0.16 * (n - 1); kw = dict(color=col[n % 3], label=f"S/N {snr:g}")
            ax[0, j].errorbar(x, [q["bias"] for q in r], [q["scatter"] for q in r], fmt="o", ms=6, lw=2, **kw)
            ax[1, j].plot(x, [q["pull_width"] for q in r], "o", ms=6, **kw)
        ax[0, j].axhline(0, color="#c3c2b7", lw=1, zorder=0); ax[1, j].axhline(1, color="#c3c2b7", lw=1, zorder=0); ax[1, j].set_xlabel(names[k])
        for q in ax[:, j]:
            q.set_xticks(range(len(e) - 1)); q.set_xticklabels([f"{round(a, 1):g} to {round(b, 1):g}".replace("8001", "8000") for a, b in zip(e[:-1], e[1:])], fontsize=8); q.spines[["top", "right"]].set_visible(False); q.grid(axis="y", color="#e1e0d9", lw=0.6); q.set_axisbelow(True)
    ax[0, 0].set_ylabel("fitted - true [C/Fe]\n(median, 16-84% half-range)"); ax[1, 0].set_ylabel("pull width"); ax[1, 0].set_ylim(0, None)
    fig.legend(*ax[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(title, fontsize=10); fig.savefig(out + "/recovery.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("model"); A("store"); A("--out", default="recovery"); A("--part", type=int, default=2); A("--nstar", type=int, default=1200); A("--nproc", type=int, default=1)
    A("--snr", type=float, nargs="+", default=[10, 20, 50]); A("--seed", type=int, default=1); A("--label-errors", type=float, default=1.0, help="scale of the input-label errors")
    A("--wiggle", type=float, default=0.03, help="rms amplitude of each of 4 sinusoids (period 300-1500 A) in the continuum; 0 = smooth")
    A("--perturb", type=int, nargs="*", default=[0, 1, 2, 3], help="which labels to perturb (0-3 = Teff logg FeH aFe)")
    A("--fitter", default="{}", help="JSON options for Fitter"); A("--fit", default="{}", help="JSON options for Fitter.fit"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); idx = np.where(np.load(a.store + "/part.npy") == a.part)[0]
    idx = np.sort(np.random.RandomState(a.seed).permutation(idx)[:a.nstar]); ctx = get_context("spawn"); q = ctx.Queue()
    for c in sorted(os.sched_getaffinity(0))[:a.nproc]: q.put(c)
    t0 = time.time()
    with ctx.Pool(a.nproc, init, (a, q)) as pool: rows = [r for x in pool.imap_unordered(run, idx, chunksize=2) for r in x]
    rows.sort(key=lambda r: (r["star"], r["snr"])); keys = max(rows, key=len)
    with open(a.out + "/stars.csv", "w", newline="") as f: w = csv.DictWriter(f, list(keys)); w.writeheader(); w.writerows(rows)
    title = f"{os.path.basename(a.model)}: {len(idx)} held-out synthetic spectra  fitter={a.fitter} fit={a.fit} label_errors={a.label_errors:g} perturb={a.perturb} wiggle={a.wiggle:g}"
    figure(summarize(rows, a.out, title), a.out, title); print("wall %.0f s" % (time.time() - t0))
