"""Shim: the Chisco loader lives in common/chisco_data.py (one copy for the whole repository).

Scripts in this folder keep using `import chisco_data as cd`; this file loads the shared module
and re-exports everything in it.
"""
import importlib.util as _iu
import sys as _sys
from pathlib import Path as _Path

_name = "common_chisco_data"
if _name not in _sys.modules:
    _spec = _iu.spec_from_file_location(_name, _Path(__file__).resolve().parents[2] / "common" / "chisco_data.py")
    _mod = _iu.module_from_spec(_spec)
    _sys.modules[_name] = _mod
    _spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_sys.modules[_name]).items() if not k.startswith("__")})
