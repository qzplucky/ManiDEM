# Alias shim for the flattened layout used in ManiDEM/ManiDEM/.
# The original BasisDEM code imports `model_ae`; here the module was flattened
# to `model.py`. We load that file explicitly by path (bypassing sys.path
# ordering / module-shadowing) and re-export it under the legacy name so eval
# scripts that `from model_ae import ...` keep working byte-for-byte.
import os
import sys
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGET = os.path.join(_HERE, "model.py")
_spec = importlib.util.spec_from_file_location("model", _TARGET)
_target = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_target)
sys.modules[__name__] = _target
