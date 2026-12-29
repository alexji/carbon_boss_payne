"""Recovery test for the other abundances ([Fe/H], [alpha/Fe], [Ba/Fe]) and both `vary` options, on the same held-out
synthetic spectra, noise and input errors as mock_recovery.py.

    python validation/abundance_recovery.py model.npz STORE --out results/ --nproc 26

Writes stars.csv (one row per star, S/N, element and option), summary.csv and summary.txt.
"""
import argparse, csv, os, sys, time
from multiprocessing import get_context
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mock_recovery as M

EL = dict(C=(4, "cfe"), Fe=(2, "feh"), alpha=(3, "afe"), Ba=(5, "bafe")); LAB = ("Teff", "logg", "FeH", "aFe", "CFe", "BaFe")
BINS = dict(FeH=[-4, -3, -2, -1, 0.51], Teff=[3500, 4500, 5500, 6500, 8001], CFe=[-1.01, 1, 3.01])


def run(i):
    """Make the spectra with mock_recovery (its fits are replaced) and run every element and option on them."""
    F, rows, todo = M.G["F"], [], []
    class Catch:                                              # records the arguments mock_recovery passes to the fitter
        def fit(self, *a, **k): todo.append((a, k)); raise RuntimeError
    M.G["F"] = Catch()
    try: base = M.run(i)
    finally: M.G["F"] = F
    for d, (a, k) in zip(base, todo):
        first, err = None, ""
        for el, (j, key) in EL.items():
            for vary in ("all", "abundance"):
                t = time.time()
                try:
                    r = F.fit(*a, **k, element=el, vary=vary, initial=first)
                    if first is None: first = r["model"]
                except Exception as e: err = f"{type(e).__name__}: {e}"
                if err: rows.append(dict(star=d["star"], snr=d["snr"], element=el, vary=vary, error=err)); err = ""; continue
                rows.append(dict(star=d["star"], snr=d["snr"], element=el, vary=vary, **{"true_" + n: d["true_" + n] for n in LAB}, truth=d["true_" + LAB[j]],
                    value=r[key], **{v: r[key + "_" + v] for v in ("lo", "hi", "err", "ul95", "ll95")}, **{v: r[v] for v in ("is_upper_limit", "is_lower_limit", "extrapolated", "converged")},
                    init_CFe=first["CFe"], seconds=time.time() - t, error=""))
    return rows


def stats(t, s):
    ul, ll = t["is_upper_limit"], t["is_lower_limit"]; det = s & ~ul & ~ll; d = t["value"] - t["truth"]; p = d / t["err"]
    hw = lambda v: 0.5 * np.subtract(*np.percentile(v, [84, 16])) if len(v) > 9 else np.nan; med = lambda v: np.median(v) if len(v) > 9 else np.nan
    fr = lambda k, m: k[m].mean() if m.sum() > 9 else np.nan
    return dict(n=int(s.sum()), n_measured=int(det.sum()), n_upper=int((s & ul & ~ll).sum()), n_lower=int((s & ll & ~ul).sum()), n_both=int((s & ul & ll).sum()),
                bias=med(d[det]), scatter=hw(d[det]), median_err=med(t["err"][det]), pull_width=hw(p[det]), out3=fr(np.abs(p) > 3, det),
                ul95_holds=fr(t["truth"] <= t["ul95"], s & ul), ll95_holds=fr(t["truth"] >= t["ll95"], s & ll))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("model"); A("store"); A("--out", default="abundance_recovery"); A("--part", type=int, default=2); A("--nstar", type=int, default=600); A("--nproc", type=int, default=1)
    A("--snr", type=float, nargs="+", default=[10, 20, 50]); A("--seed", type=int, default=1); A("--label-errors", type=float, default=1.0)
    A("--wiggle", type=float, default=0.03); A("--perturb", type=int, nargs="*", default=[0, 1, 2, 3]); A("--fitter", default="{}"); A("--fit", default="{}"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); idx = np.where(np.load(a.store + "/part.npy") == a.part)[0]
    idx = np.sort(np.random.RandomState(a.seed).permutation(idx)[:a.nstar]); ctx = get_context("spawn"); q = ctx.Queue()
    for c in sorted(os.sched_getaffinity(0))[:a.nproc]: q.put(c)
    with ctx.Pool(a.nproc, M.init, (a, q)) as pool: rows = [r for x in pool.imap_unordered(run, idx, chunksize=2) for r in x]
    rows.sort(key=lambda r: (r["star"], r["snr"], r["element"], r["vary"]))
    with open(a.out + "/stars.csv", "w", newline="") as f: w = csv.DictWriter(f, list(max(rows, key=len))); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if not r["error"]]; t = {k: np.array([r[k] for r in ok]) for k in ok[0] if k != "error"}; res = []
    for el in EL:
        for vary in ("all", "abundance"):
            for snr in np.unique(t["snr"]):
                s = (t["element"] == el) & (t["vary"] == vary) & (t["snr"] == snr); h = dict(element=el, vary=vary, snr=snr); res.append(dict(**h, bin="all", **stats(t, s)))
                for k, e in BINS.items():
                    for x, y in zip(e[:-1], e[1:]): res.append(dict(**h, bin=f"{k} {x:g}..{y:g}", **stats(t, s & (t["true_" + k] >= x) & (t["true_" + k] < y))))
    with open(a.out + "/summary.csv", "w", newline="") as f: w = csv.DictWriter(f, res[0]); w.writeheader(); w.writerows(res)
    ks = list(res[0])[4:]; txt = [f"{os.path.basename(a.model)}: {len(idx)} held-out synthetic spectra  fitter={a.fitter}  {len(rows) - len(ok)} failed fits, converged {t['converged'].mean():.4f}",
        "bias, scatter, median_err, pull_width, out3: stars not flagged as limits", "%-5s %-9s %4s %-16s " % ("elem", "vary", "snr", "bin") + " ".join("%10s" % k for k in ks)]
    txt += ["%-5s %-9s %4g %-16s " % (r["element"], r["vary"], r["snr"], r["bin"]) + " ".join(("%10d" if isinstance(r[k], int) else "%10.3f") % r[k] for k in ks) for r in res]
    open(a.out + "/summary.txt", "w").write("\n".join(txt) + "\n"); print("\n".join(txt))
