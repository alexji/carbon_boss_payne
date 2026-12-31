"""Fast tests on a small synthetic network (no download). If CARBON_BOSS_PAYNE_MODEL is set, the real model is fitted too."""
import csv
import os
import numpy as np
import pytest
from astropy.io import fits
from carbon_boss_payne import Emulator, Fitter, read_boss, LABELS
from carbon_boss_payne import cli
from carbon_boss_payne.fit import summarize
from carbon_boss_payne.model import C_KMS, ENV

LO = np.array([3500., -0.5, -4.0, -0.4, -1.0, -1.5]); HI = np.array([8000., 5.5, 0.5, 0.8, 3.0, 2.0])
WAVE = np.exp(np.arange(np.log(3900.), np.log(5900.), 1 / 30000.))
RNG = np.random.RandomState(0)


def synthetic(npix):
    """A smooth network whose line strengths depend on every label (dimension 6 -> 16 -> 16 -> npix)."""
    lines = np.zeros((16, npix)); w = np.linspace(0, 1, npix)
    for j in range(16):
        for c in RNG.uniform(0, 1, 12): lines[j] += 0.06 * np.exp(-0.5 * ((w - c) / 6e-4) ** 2)
    return dict(W0=RNG.normal(0, 1.2, (16, 6)), b0=RNG.normal(0, 0.5, 16), W1=RNG.normal(0, 0.5, (16, 16)),
                b1=np.full(16, 0.5), W2=-lines.T, b2=np.ones(npix))


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("m"); n = synthetic(len(WAVE)); common = dict(wave=WAVE, lo=LO, hi=HI, act="silu", R=10000.)
    np.savez(d / "one.npz", depth=2, **common, **n)
    # the same network cut into two chunks, plus a patch (third network) that overwrites 300 pixels with 0.5
    cut = len(WAVE) // 2; m = dict(nnet=3, cfe_ceiling="v1")
    for j, (a, b) in enumerate(((0, cut), (cut, len(WAVE)), (cut - 100, cut + 200))):
        for k, v in n.items(): m[f"n{j}_{k}"] = v[a:b] if k in ("W2", "b2") else v
        m[f"n{j}_depth"], m[f"n{j}_start"] = 2, a
    m["n2_W2"], m["n2_b2"] = np.zeros((300, 16), "f2"), np.full(300, 0.5, "f2")
    np.savez(d / "multi.npz", **common, **m)
    return d


def reference(n, x):
    h = (x - LO) / (HI - LO) - 0.5
    for i in range(2):
        h = n[f"W{i}"] @ h + n[f"b{i}"]; h = h / (1 + np.exp(-h))
    return n["W2"] @ h + n["b2"]


def star(emu, truth, rv=80., snr=50, seed=1, shift=0.0, sigma=62.):
    w = 10 ** np.arange(np.log10(3950.) + shift, np.log10(5850.), 1e-4)
    f = np.asarray(emu.observe(emu(np.array(truth)), w, rv, np.full(len(w), sigma), emu.half_width(130.)))
    cont = 7 * (1 + 0.3 * np.sin(w / 300)); r = np.random.RandomState(seed)
    return dict(wave=w, flux=(f + r.normal(0, 1 / snr, len(w))) * cont, ivar=(snr / cont) ** 2, sigma_v=np.full(len(w), sigma))


TRUTH = [5000., 2.0, -2.0, 0.3, 0.8, 0.2]


def test_matches_numpy(files):
    d = dict(np.load(files / "one.npz")); e = Emulator(files / "one.npz")
    for x in RNG.uniform(LO, HI, (5, 6)):
        assert np.abs(np.asarray(e(x)) - reference(d, x)).max() < 1e-5


def test_multi_network_order_and_window(files):
    one, multi = Emulator(files / "one.npz"), Emulator(files / "multi.npz"); cut = len(WAVE) // 2; x = np.array(TRUTH)
    a, b = np.array(one(x)), np.asarray(multi(x)); patch = slice(cut - 100, cut + 200)
    assert np.all(b[patch] == 0.5)
    a[patch] = 0.5; assert np.abs(a - b).max() < 1e-6
    for r in (multi.restrict(4000., 4300.), Emulator(files / "multi.npz", wrange=(4000., 4300.))):
        assert len(r.nets) == 1
        s = (multi.wave >= 4000) & (multi.wave < 4300)
        assert np.array_equal(r.wave, multi.wave[s]) and np.abs(np.asarray(r(x)) - b[s]).max() < 1e-6
    # window starting inside the patch
    r = multi.restrict(multi.wave[cut + 50], multi.wave[-1] + 1)
    assert np.abs(np.asarray(r(x)) - b[cut + 50:]).max() < 1e-6


def test_model_lookup(files, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(FileNotFoundError, match=ENV): Emulator()
    with pytest.raises(FileNotFoundError, match="not found"): Emulator("nowhere.npz")
    monkeypatch.setenv(ENV, str(files / "one.npz")); assert Emulator().act == "silu"


def test_observe_against_direct_integral(files):
    """A Gaussian line must move to longer wavelength for rv > 0 and get the width sqrt(LSF^2 + line^2 - model^2)."""
    e = Emulator(files / "one.npz"); c0, s0, sig, rv = 5000., 20., 65., 150.
    v = C_KMS * np.log(e.wave / c0); flux = 1 - 0.5 * np.exp(-0.5 * (v / s0) ** 2)
    w = 10 ** np.arange(np.log10(4970), np.log10(5030), 1e-4)
    got = 1 - np.asarray(e.observe(flux, w, rv, np.full(len(w), sig), e.half_width(130.)))
    s = np.sqrt(s0 ** 2 + sig ** 2 - (C_KMS / 1e4 / 2.35482) ** 2)
    want = 0.5 * s0 / s * np.exp(-0.5 * (C_KMS * np.log(w / (c0 * (1 + rv / C_KMS))) / s) ** 2)
    assert np.abs(got - want).max() < 1e-4


def test_fit_recovers_and_compiles_once(files):
    e = Emulator(files / "one.npz"); f = Fitter(e); pulls = []
    for k in range(6):
        r = f.fit(star(e, TRUTH, seed=k, shift=k * 1.7e-5), [5080., 2.15, -1.9, 0.25], [80., 0.15, 0.1, 0.05], rv=75.)
        assert r["converged"] and 0.8 < r["chi2"] / r["dof"] < 1.2 and abs(r["rv"] - 80) < 6
        pulls.append((r["cfe"] - TRUTH[4]) / r["cfe_err"])
    assert np.abs(np.mean(pulls)) < 1.5 and np.abs(pulls).max() < 4 and r["cfe_err"] < 0.3
    assert f.ncompile == 2                     # one shape for the coarse scan, one for the refinement
    w, d, m = f.best_model(star(e, TRUTH, seed=5), r, 75.)
    assert len(w) == len(d) == len(m) and np.nanstd(d - m) < 0.05


@pytest.mark.parametrize("element,j,key", [("Fe", 2, "feh"), ("alpha", 3, "afe"), ("Ba", 5, "bafe")])
def test_other_elements(files, element, j, key):
    e = Emulator(files / "one.npz"); f = Fitter(e); pulls = {"all": [], "abundance": []}; lab, err = [5080., 2.15, -1.9, 0.25], [80., 0.15, 0.1, 0.05]
    for k in range(5):
        s = star(e, TRUTH, seed=k); first = f.fit(s, lab, err, rv=75.); res = {}
        for vary in pulls:
            r = res[vary] = f.fit(s, lab, err, rv=75., element=element, vary=vary, initial=first["model"])
            assert r["converged"] and 0.8 < r["chi2"] / r["dof"] < 1.2 and LABELS[j] not in r["labels"] and r["model"][LABELS[j]] == r[key]
            pulls[vary].append((r[key] - TRUTH[j]) / r[key + "_err"])
        assert res["abundance"][key + "_err"] <= res["all"][key + "_err"] * 1.02
        fixed = {n: v for n, v in res["abundance"]["model"].items() if n != LABELS[j]}
        assert all(abs(v - first["model"][n]) < 1e-9 for n, v in fixed.items())
    assert np.abs(np.mean(pulls["all"])) < 1.5 and np.abs(pulls["all"]).max() < 4
    # the input value of the measured abundance has no effect, and the default initial model is the carbon fit
    lab2 = list(lab); err2 = list(err)
    if j < 4: lab2[j] += 0.2; err2[j] = 0.5
    again = f.fit(s, lab2, err2, rv=75., element=element, initial=first["model"])
    assert abs(again[key] - res["all"][key]) < 0.3 * again[key + "_err"]
    assert f.fit(s, lab, err, rv=75., element=element, vary="abundance")[key] == res["abundance"][key]


def test_fixed_model_chi2(files):
    """vary="abundance": chi^2 equals a direct calculation with the labels, velocity and continuum of the initial model."""
    e = Emulator(files / "one.npz"); f = Fitter(e); s = star(e, TRUTH); ini = dict(zip(LABELS + ("rv",), TRUTH + [80.]))
    r = f.fit(s, TRUTH[:4], [50., 0.1, 0.05, 0.05], rv=80., element="Ba", vary="abundance", initial=ini)
    wave, d, w, sig, B = f.prepare(s, 80.); obs = lambda ba: np.asarray(e.observe(e(np.array(TRUTH[:5] + [ba])), wave, 80., sig, e.half_width(130.)), float)
    m = obs(TRUTH[5]); c = B @ np.linalg.lstsq((w * m)[:, None] * B, w * d, rcond=None)[0]
    for k in (0, len(r["bafe_grid"]) // 2, -1):
        assert abs(((w * (d - obs(r["bafe_grid"][k]) * c)) ** 2).sum() / r["chi2_grid"][k] - 1) < 2e-3


def test_mgb(files):
    """Only 5150-5200 A is fitted; the rest of 5050-5450 A sets the continuum and the noise level."""
    e = Emulator(files / "one.npz"); f = Fitter.mgb(e); s = star(e, TRUTH, snr=200); a = ([5080., 2.15, -1.9, 0.25], [80., 0.15, 0.1, 0.05])
    init = dict(zip(LABELS + ("rv",), TRUTH + [80.])); fit = lambda f, s, **k: f.fit(s, *a, rv=80., element="alpha", **{"initial": init, **k})
    r = fit(f, s); rest = s["wave"] / (1 + 80. / C_KMS); inside = (rest > 5150) & (rest < 5200)
    assert r["converged"] and abs(r["afe"] - TRUTH[3]) < 4 * r["afe_err"] and -0.35 < r["afe"] < 0.75 and r["dof"] == inside.sum() - 1
    change = lambda k, c: {**s, "flux": np.where(k, s["flux"] * c, s["flux"])}
    assert fit(f, change((s["wave"] < 5050) | (s["wave"] > 5450), 0.1))["afe"] == r["afe"]         # not used at all
    c = 1 + (s["wave"] - 5250) / 1000; tilt = fit(f, {**change(True, c), "ivar": s["ivar"] / c ** 2}); assert abs(tilt["afe"] - r["afe"]) < 0.1 * r["afe_err"]
    one = [fit(f, x, vary="abundance")["afe"] for x in (s, change(~inside, 0.98))]; assert abs(one[1] - one[0]) > 0.1    # the continuum comes from outside
    fixed = fit(Fitter.mgb(e, fix_continuum=True), s); assert fixed["afe_err"] <= r["afe_err"] * 1.02
    assert np.isfinite(fit(f, s, vary="abundance")["afe"]) and np.isfinite(fit(f, s, initial=None)["afe"])
    # listed errors twice too large: found from the other pixels
    assert r["noise_scale"] == 1
    s = star(e, TRUTH, snr=50); n = Fitter.mgb(e, measure_noise=True); good, big = fit(n, s), fit(n, {**s, "ivar": np.asarray(s["ivar"]) / 4})
    assert good["noise_scale"] > 0.8 and 0.4 < big["noise_scale"] < 0.7 and big["afe_err"] < fit(f, {**s, "ivar": np.asarray(s["ivar"]) / 4})["afe_err"]
    with pytest.raises(ValueError, match="window"): fit(f, {**s, "ivar": np.where(inside, 0., s["ivar"])})


def test_bad_options(files):
    e = Emulator(files / "one.npz"); f = Fitter(e); a = (star(e, TRUTH), TRUTH[:4], [50., 0.1, 0.05, 0.05])
    with pytest.raises(ValueError, match="element"): f.fit(*a, rv=80., element="Eu")
    with pytest.raises(ValueError, match="vary"): f.fit(*a, rv=80., vary="none")
    with pytest.raises(ValueError, match="grids"): Fitter(e, grids={"Eu": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="window"): Fitter(e, measure_noise=True)
    with pytest.raises(ValueError, match="bafe"): Fitter(e, grids={"Ba": [0, 1, 2, 9]})


def test_ceiling_flag(files):
    e = Emulator(files / "multi.npz")
    assert e.cfe_ceiling(-0.2) == 1.0 and e.cfe_ceiling(-2.2) == 2.2 and e.cfe_ceiling(-3.9) == 3.0
    d = dict(np.load(files / "multi.npz")); d["cfe_ceiling"] = "v2"; np.savez(files / "v2.npz", **d); v2 = Emulator(files / "v2.npz")
    assert v2.cfe_ceiling(-0.2) == 2.0 and v2.cfe_ceiling(-2.2) == 2.2 and v2.cfe_ceiling(-3.9) == 3.0
    f = Fitter(e); lab, err = [5000., 2.0, -1.0, 0.3], [50., 0.1, 0.05, 0.05]
    assert f.fit(star(e, [5000., 2.0, -1.0, 0.3, 2.0, 0.]), lab, err, rv=80.)["extrapolated"]
    assert not f.fit(star(e, [5000., 2.0, -1.0, 0.3, 0.0, 0.]), lab, err, rv=80.)["extrapolated"]
    assert Emulator(files / "one.npz").cfe_ceiling(-1.0) == 3.0


def test_summary_and_limits():
    x = np.linspace(-1, 3, 81)
    s = summarize(x, ((x - 0.53) / 0.1) ** 2)
    assert abs(s["cfe"] - 0.53) < 1e-6 and abs(s["cfe_err"] - 0.1) < 0.005 and not (s["is_upper_limit"] or s["is_lower_limit"])
    s = summarize(x, np.where(x > 0.5, ((x - 0.5) / 0.1) ** 2, 0))           # no constraint below 0.5
    assert s["is_upper_limit"] and not s["is_lower_limit"] and 0.5 < s["cfe_ul95"] < 0.7
    s = summarize(x, np.where(x < 0.5, ((x - 0.5) / 0.1) ** 2, 0))           # no constraint above 0.5
    assert s["is_lower_limit"] and not s["is_upper_limit"]
    # a steep wall next to a shallow valley must not create a false minimum
    s = summarize(np.array([0, .2, .4, .6, .8]), np.array([30., 10., 0., 40., 9000.])); assert 0.3 < s["cfe"] < 0.5


def write_spec(path, s, mask=None):
    n = len(s["wave"]); mask = np.zeros(n, int) if mask is None else mask
    cols = [fits.Column("flux", "E", array=s["flux"]), fits.Column("loglam", "E", array=np.log10(s["wave"])),
            fits.Column("ivar", "E", array=s["ivar"]), fits.Column("and_mask", "J", array=mask),
            fits.Column("wdisp", "E", array=s["sigma_v"] / (1e-4 * np.log(10) * C_KMS))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)


def test_read_boss(files, tmp_path):
    s = star(Emulator(files / "one.npz"), TRUTH); mask = np.zeros(len(s["wave"]), int)
    mask[10], mask[20] = 1 << 23, 1 << 8                                     # BRIGHTSKY is rejected, NEARWHOPPER is not
    write_spec(tmp_path / "a.fits", s, mask); r = read_boss(tmp_path / "a.fits")
    assert r["ivar"][10] == 0 and r["ivar"][20] > 0
    assert np.abs(r["wave"] / s["wave"] - 1).max() < 2e-6 and np.allclose(r["sigma_v"], 62., atol=0.01)


def test_cli(files, tmp_path):
    e = Emulator(files / "one.npz"); write_spec(tmp_path / "a.fits", star(e, TRUTH))
    with open(tmp_path / "in.csv", "w") as f:
        f.write(",".join(cli.INPUT) + "\n")
        for name in ("a.fits", "missing.fits"): f.write(f"{tmp_path / name},5080,2.15,-1.9,0.25,80,0.15,0.1,0.05,75\n")
    cli.main([str(tmp_path / "in.csv"), str(tmp_path / "out.csv"), "--model", str(files / "one.npz")])
    r = list(csv.DictReader(open(tmp_path / "out.csv")))
    assert r[0]["error"] == "" and abs(float(r[0]["cfe"]) - 0.8) < 0.5 and "FileNotFoundError" in r[1]["error"]
    assert not any(k.startswith(("feh", "afe", "bafe")) for k in r[0])
    for vary in ("all", "abundance"):
        cli.main([str(tmp_path / "in.csv"), str(tmp_path / "o2.csv"), "--model", str(files / "one.npz"), "--elements", "Ba", "C", "Fe", "alpha", "Mgb", "Mgbfix", "--vary", vary]
                 + ["--measure-noise"])
        q = list(csv.DictReader(open(tmp_path / "o2.csv")))
        assert q[0]["error"] == "" and abs(float(q[0]["feh"]) + 2) < 0.5 and q[0]["bafe_is_upper_limit"] in ("True", "False") and all(v != "" for k, v in q[0].items() if k != "error")
        assert -0.4 <= float(q[0]["mgb"]) <= 0.8 and q[0]["mgb_is_upper_limit"] in ("True", "False") and float(q[0]["mgb_dof"]) < float(q[0]["afe_dof"]) / 3
        assert 0.3 <= float(q[0]["mgb_noise_scale"]) < 1 and q[0]["mgbfix_noise_scale"] == q[0]["mgb_noise_scale"]
        same = q[0]["mgbfix"] == q[0]["mgb"] and q[0]["mgbfix_err"] == q[0]["mgb_err"]; assert same == (vary == "abundance")
        fix = {k: v for k, v in q[0].items() if k.startswith("mgbfix")}; assert len(fix) > 20
        if vary == "all": first = fix
        else: assert fix == first                                              # Mgbfix is the same whatever --vary says
        if vary == "all": assert all(q[0][k] == r[0][k] for k in r[0])         # carbon does not depend on the other elements

    with pytest.raises(SystemExit): cli.main([str(tmp_path / "in.csv"), str(tmp_path / "o3.csv"), "--model", str(files / "one.npz"), "--measure-noise"])


@pytest.mark.skipif(not os.environ.get(ENV), reason=f"{ENV} not set")
def test_real_model_fit():
    e = Emulator(); f = Fitter(e); truth = [4800., 1.8, -2.3, 0.35, 1.0, 0.0]
    r = f.fit(star(e, truth, rv=-60.), [4880., 1.9, -2.2, 0.3], [80., 0.15, 0.1, 0.05], rv=-55.)
    assert abs(r["cfe"] - 1.0) < max(0.15, 4 * r["cfe_err"]) and abs(r["rv"] + 60) < 5 and tuple(LABELS)[4] == "CFe"


def test_coarse_model_and_derivatives(files):
    """The smoothed, wide-pixel model used by the fitter equals the full one, and its derivatives equal differences."""
    e = Emulator(files / "one.npz"); f = Fitter(e); w = 10 ** np.arange(np.log10(4010.), np.log10(5740.), 1e-4); s = np.full(len(w), 50.)
    p = np.array([5000., 2.0, -2.0, 0.3, 0.2, 80.]); cfe = np.array([0.8]); model = lambda q: np.asarray(f._model(f.emu.nets, q[None], cfe, w, s)[0][0])
    full = np.asarray(e.observe(e(np.array(TRUTH)), w, 80., s, e.half_width(130.)))
    assert len(f.emu.wave) < len(e.wave) / 2 and np.abs(model(p) - full).max() < 1e-4
    d = np.asarray(f._model(f.emu.nets, p[None], cfe, w, s)[1][0])
    for j, h in enumerate((20., 0.05, 0.03, 0.02, 0.05, 2.)):
        q = np.eye(6)[j] * h; num = (model(p + q) - model(p - q)) / (2 * h)
        assert np.abs(num - d[j]).max() < 0.03 * np.abs(num).max() + 1e-6
