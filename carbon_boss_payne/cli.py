"""Batch fits:  carbon-boss-payne input.csv output.csv --model model.npz [--nproc 8]
input.csv columns: path,teff,logg,feh,afe,e_teff,e_logg,e_feh,e_afe,rv   (extra columns are ignored; rv in km/s,
in the same frame as the wavelengths: heliocentric/barycentric for SDSS coadds)."""
import argparse, csv, os
from multiprocessing import get_context

KEYS = ["cfe", "cfe_lo", "cfe_hi", "cfe_err", "cfe_ul95", "cfe_ll95", "is_upper_limit", "is_lower_limit",
        "extrapolated", "cfe_ceiling", "chi2", "dof", "snr", "rv", "input_outside_grid", "converged"]
INPUT = ["path", "teff", "logg", "feh", "afe", "e_teff", "e_logg", "e_feh", "e_afe", "rv"]
FIT = None


def _init(model, cores, threads):
    """Pin each worker to its own cores. JAX sizes its thread pool from the CPU affinity when it first computes."""
    global FIT
    if cores is not None:
        i = cores.get(); os.sched_setaffinity(0, i)
    from . import Emulator, Fitter
    FIT = Fitter(Emulator(model))


def _run(row):
    from . import read_boss
    out = dict(path=row["path"], error="")
    try:
        r = FIT.fit(read_boss(row["path"]), [float(row[k]) for k in ("teff", "logg", "feh", "afe")],
                    [float(row["e_" + k]) for k in ("teff", "logg", "feh", "afe")], rv=float(row["rv"]))
        out.update({k: r[k] for k in KEYS}); out.update({"fit_" + k: v for k, v in r["labels"].items()})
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
    a = ap.parse_args(argv)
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
    fields = ["path"] + KEYS + ["fit_" + k for k in ("Teff", "logg", "FeH", "aFe", "BaFe")] + ["error"]
    bad = 0
    with open(a.output, "w", newline="") as f, ctx.Pool(a.nproc, _init, (model, cores, a.threads)) as pool:
        w = csv.DictWriter(f, fields); w.writeheader()
        for r in pool.imap(_run, rows):
            bad += bool(r["error"]); w.writerow(r); f.flush()
    print(f"{len(rows)} spectra, {bad} failed (see 'error' column) -> {a.output}")


if __name__ == "__main__":
    main()
