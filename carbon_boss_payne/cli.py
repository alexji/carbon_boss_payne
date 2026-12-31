"""Batch fits:  carbon-boss-payne input.csv output.csv --model model.npz [--nproc 8]
input.csv columns: path,teff,logg,feh,afe,e_teff,e_logg,e_feh,e_afe,rv   (extra columns are ignored; rv in km/s,
in the same frame as the wavelengths: heliocentric/barycentric for SDSS coadds).
--elements C Fe alpha Ba measures several abundances. Carbon columns have no prefix (cfe, cfe_err, is_upper_limit, chi2, ...);
the others are feh*, afe*, bafe*, with their own flags and fit quality (bafe_is_upper_limit, bafe_chi2, ...).
--elements Mgb adds mgb*: [alpha/Fe] from the Mg b triplet, 5150-5200 A, with a local continuum.
--elements Mgbfix adds mgbfix*: the same, but only [alpha/Fe] varies; everything else stays at the carbon fit.
--measure-noise reduces the listed errors in the Mgb and Mgbfix fits to the scatter around the lines (column mgb_noise_scale or mgbfix_noise_scale)."""
import argparse, csv, os
from multiprocessing import get_context

MGB_ELEMENTS = {"Mgb": "mgb", "Mgbfix": "mgbfix"}         # name -> output columns
VALUE = ["", "_lo", "_hi", "_err", "_ul95", "_ll95"]
KEYS = ["is_upper_limit", "is_lower_limit", "extrapolated", "cfe_ceiling", "chi2", "dof", "snr", "rv", "input_outside_grid",
        "converged"]
INPUT = ["path", "teff", "logg", "feh", "afe", "e_teff", "e_logg", "e_feh", "e_afe", "rv"]
FIT = MGB = OPT = None


def _init(model, cores, elements, vary, measure_noise=False):
    """Pin each worker to its own cores. JAX sizes its thread pool from the CPU affinity when it first computes."""
    global FIT, MGB, OPT
    OPT = elements, vary
    if cores is not None:
        i = cores.get(); os.sched_setaffinity(0, i)
    from . import Emulator, Fitter
    emulator = Emulator(model); FIT = Fitter(emulator)
    MGB = Fitter.mgb(emulator, measure_noise=measure_noise) if set(MGB_ELEMENTS) & set(elements) else None


def _columns(element):
    """(name in the output file, name in the result) of every column of one element."""
    from .fit import ELEMENTS, others
    from .model import LABELS
    j, key = ELEMENTS["alpha" if element in MGB_ELEMENTS else element]; name = MGB_ELEMENTS.get(element, key)
    pre = "" if element == "C" else name + "_"
    return ([(name + v, key + v) for v in VALUE] + [(pre + k, k) for k in KEYS + ["noise_scale"] * (element in MGB_ELEMENTS)], [(pre + "fit_" + LABELS[i], LABELS[i]) for i in others(j)])


def _run(row):
    from . import read_boss
    out = dict(path=row["path"], error="")
    try:
        spec, (elements, vary) = read_boss(row["path"]), OPT
        a = (spec, [float(row[k]) for k in ("teff", "logg", "feh", "afe")], [float(row["e_" + k]) for k in ("teff", "logg", "feh", "afe")])
        rv = float(row["rv"]); first = FIT.fit(*a, rv=rv)         # carbon fit = initial model for everything else
        for el in elements:
            if (el, vary) == ("C", "all"): r = first
            elif el in MGB_ELEMENTS: r = MGB.fit(*a, rv=rv, element="alpha", vary="abundance" if el == "Mgbfix" else vary, initial=first["model"])
            else: r = FIT.fit(*a, rv=rv, element=el, vary=vary, initial=first["model"])
            cols, fitted = _columns(el)
            out.update({c: r[k] for c, k in cols}); out.update({c: r["labels"][k] for c, k in fitted})
    except Exception as e:                    # recorded per star, so one bad file does not stop the batch
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def main(argv=None):
    from .model import find_model
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--model", help="network weights (.npz); default: $CARBON_BOSS_PAYNE_MODEL")
    ap.add_argument("--nproc", type=int, default=1, help="number of worker processes")
    ap.add_argument("--threads", type=int, default=1, help="CPU cores per worker (Linux)")
    ap.add_argument("--elements", nargs="+", default=["C"], choices=["C", "Fe", "alpha", "Ba", *MGB_ELEMENTS], help="abundances to measure")
    ap.add_argument("--vary", default="all", choices=["all", "abundance"],
                    help="all: refit everything at each abundance; abundance: keep the initial model and continuum fixed")
    ap.add_argument("--measure-noise", action="store_true",
                    help="Mgb and Mgbfix only: scale the listed errors down to the scatter of the pixels around the lines")
    a = ap.parse_args(argv); a.elements = list(dict.fromkeys(a.elements))
    if a.measure_noise and not set(MGB_ELEMENTS) & set(a.elements): ap.error("--measure-noise only affects the Mg b fits; add Mgb or Mgbfix to --elements")
    try:
        model = find_model(a.model)
    except FileNotFoundError as e:
        ap.error(str(e))
    with open(a.input, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [k for k in INPUT if not rows or k not in rows[0]]
    if missing:
        ap.error(f"{a.input} is empty or lacks columns: {', '.join(missing)}")
    ctx = get_context("spawn"); cores = None
    if hasattr(os, "sched_getaffinity"):
        cpu = sorted(os.sched_getaffinity(0)); n = max(1, a.threads)
        if a.nproc * n > len(cpu):
            ap.error(f"--nproc x --threads = {a.nproc * n}, but only {len(cpu)} CPU cores are available to this process")
        cores = ctx.Queue()
        for i in range(a.nproc): cores.put(cpu[i * n:(i + 1) * n])
    fields = ["path"] + [c for el in a.elements for part in _columns(el) for c, _ in part] + ["error"]
    bad = 0
    with open(a.output, "w", newline="") as f, ctx.Pool(a.nproc, _init, (model, cores, a.elements, a.vary, a.measure_noise)) as pool:
        w = csv.DictWriter(f, fields); w.writeheader()
        for r in pool.imap(_run, rows):
            bad += bool(r["error"]); w.writerow(r); f.flush()
    print(f"{len(rows)} spectra, {bad} failed (see 'error' column) -> {a.output}")


if __name__ == "__main__":
    main()
