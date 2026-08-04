# Alias shim for the flattened layout used in ManiDEM/ManiDEM/.
# The original BasisDEM code imports `gen_dem_ae`; here the module was flattened
# to `gen_dem.py`. We load that file explicitly by path (bypassing sys.path
# ordering / module-shadowing) and re-export it under the legacy name so eval
# scripts that `from gen_dem_ae import ...` keep working byte-for-byte.
import os
import sys
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGET = os.path.join(_HERE, "gen_dem.py")
_spec = importlib.util.spec_from_file_location("gen_dem", _TARGET)
_target = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_target)
sys.modules[__name__] = _target
