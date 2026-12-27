from .model import *
from .data import *
from .nn import *
from .utils import *
from .config import *
from . import datasets
from . import plot
from . import plot as pl  # short alias: scmidas.pl.umap(...)
from .api import integrate

from importlib.metadata import PackageNotFoundError, version as _pkg_version
try:
    __version__ = _pkg_version('scmidas')
except PackageNotFoundError:
    __version__ = '0.0.0+unknown'
del PackageNotFoundError, _pkg_version

from ._gpu_check import check_gpu_compat as _check_gpu_compat
_check_gpu_compat()
del _check_gpu_compat
