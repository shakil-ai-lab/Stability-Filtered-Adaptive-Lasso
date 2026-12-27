"""Reproduce every result of the paper, in order.

    python run_all.py            # all steps
    python run_all.py 2 3        # only the benchmark and stress tests

Set SFAL_JOBS to limit parallel workers (default: all cores).
"""
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

STEPS = {
    "0": ("verify data generator", None),
    "1": ("threshold tuning on development data", "01_tune_threshold.py"),
    "2": ("benchmark (Table 1, Figures 1, 2, 4)", "02_benchmark.py"),
    "3": ("stress tests (Table 2, Figure 3)", "03_stress_tests.py"),
    "4": ("semi-synthetic data (Table 3)", "04_semi_synthetic.py"),
    "5": ("real diabetes outcome", "05_real_diabetes.py"),
}


def main(selected):
    t0 = time.time()
    for key in selected:
        title, script = STEPS[key]
        print(f"\n=== Step {key}: {title} ===", flush=True)
        if script is None:
            from sfal.data import verify_benchmark
            print(f"generator reproduces all 75 benchmark files (max abs diff {verify_benchmark():.1e})")
        else:
            sys.argv = [script]          # experiment scripts parse their own arguments
            runpy.run_path(str(ROOT / "experiments" / script), run_name="__main__")
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. See results/tables and results/figures.")


if __name__ == "__main__":
    args = sys.argv[1:] or list(STEPS)
    main([a for a in args if a in STEPS])
