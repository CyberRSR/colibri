"""Run the r27 matrix from this experiment directory.

Keeping this tiny entry point beside the r27 test notes makes it impossible to
accidentally write logs into the installed r26 bundle. The implementation is
shared with the packaged tools directory.
"""
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[3]
if not any(s == "--output" or s.startswith("--output=") for s in sys.argv[1:]):
    sys.argv += ["--output", str(Path(__file__).resolve().parent / "bench-r27")]
runner = ROOT / "tools" / "bench_kimi_k31_r27.py"
if not runner.is_file():
    runner = ROOT / "c" / "tools" / "bench_kimi_k31_r27.py"
if not runner.is_file():
    raise SystemExit(f"r27 runner not found beside {Path(__file__).resolve()}")
runpy.run_path(str(runner), run_name="__main__")
