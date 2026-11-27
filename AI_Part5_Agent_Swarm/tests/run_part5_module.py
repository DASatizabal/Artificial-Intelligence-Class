import importlib.util
from conftest import ROOT
spec = importlib.util.spec_from_file_location("run_part5", ROOT / "run_part5.py")
_m = importlib.util.module_from_spec(spec); spec.loader.exec_module(_m)
main = _m.main
