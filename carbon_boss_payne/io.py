"""Read SDSS spec-*.fits files (legacy SEGUE/BOSS/eBOSS and SDSS-V) with astropy."""
import numpy as np
from astropy.io import fits
from .model import C_KMS, FWHM

LOG_PIX_KMS = 1e-4 * np.log(10) * C_KMS      # width of one SDSS 1e-4 dex pixel, 69 km/s
# SPPIXMASK bits rejected: LOWFLAT, FULLREJECT, NOSKY, BRIGHTSKY, NODATA, COMBINEREJ, BADFLUXFACTOR.
# Bits 0-12 describe the whole fiber (e.g. NEARWHOPPER, SMEARIMAGE); rejecting them would discard usable spectra.
BAD_BITS = sum(1 << b for b in (17, 18, 22, 23, 24, 25, 26))


def read_boss(path, default_R=1900.0, bad_bits=BAD_BITS):
    """-> dict(wave [vacuum A], flux, ivar, sigma_v [LSF sigma, km/s]) from the coadd in HDU 1.

    The LSF comes from WDISP (sigma in 1e-4 dex pixels) where valid, otherwise from default_R.
    Pixels with any of `bad_bits` set in AND_MASK get ivar = 0.
    """
    with fits.open(path, memmap=False) as h:
        t = h[1].data
        c = {n.upper(): n for n in t.names}
        missing = {"LOGLAM", "FLUX", "IVAR"} - set(c)
        if missing:
            raise ValueError(f"HDU 1 of {path} has no column {', '.join(sorted(missing))}")
        get = lambda n: np.array(t[c[n]], dtype=float)
        wave, flux, ivar = 10 ** get("LOGLAM"), get("FLUX"), get("IVAR")
        if "AND_MASK" in c:
            ivar[(np.array(t[c["AND_MASK"]]).astype("int64") & bad_bits) != 0] = 0
        sig = get("WDISP") * LOG_PIX_KMS if "WDISP" in c else np.zeros(len(wave))
    bad = ~(np.isfinite(sig) & (sig > 30) & (sig < 130))
    sig[bad] = C_KMS / default_R / FWHM
    ivar[~(np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0))] = 0
    return dict(wave=wave, flux=np.nan_to_num(flux), ivar=ivar, sigma_v=sig)
