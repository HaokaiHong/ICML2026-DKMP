"""Load dataset-specific optional dependencies only when requested."""
from importlib import import_module

__all__ = ["Chignolin", "HORM", "MD17", "MD22", "Molecule3D", "QM9", "rMD17"]
_MODULES = dict(Chignolin="chignolin", HORM="horm", MD17="md17", MD22="md22",
                Molecule3D="molecule3d", QM9="qm9", rMD17="rmd17")


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
