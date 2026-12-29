import jax
jax.config.update("jax_enable_x64", True)   # normal equations need double precision
from .model import Emulator, LABELS          # noqa: E402
from .fit import Fitter                      # noqa: E402
from .io import read_boss                    # noqa: E402
__all__ = ["Emulator", "Fitter", "read_boss", "LABELS"]
__version__ = "0.4.0"
