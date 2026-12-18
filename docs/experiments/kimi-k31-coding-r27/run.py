"""Run the r27 matrix from this experiment directory.

Keeping this tiny entry point beside the r27 test notes makes it impossible to
accidentally write logs into the installed r26 bundle. The implementation is
shared with the packaged tools directory.
"""
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[3]
if "--output" not in sys.argv:
    sys.argv += ["--output", str(Path(__file__).resolve().parent / "bench-r27")]
runpy.run_path(str(ROOT / "c" / "tools" / "bench_kimi_k31_r27.py"), run_name="__main__")
