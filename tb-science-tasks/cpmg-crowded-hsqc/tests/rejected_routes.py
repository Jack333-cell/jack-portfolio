"""Reproduces the README rejected routes (not run by the verifier).

Routes (all with the exact dispersion analysis of solution/solve.py unless stated):
  window      cluster windows (sites within 0.8 ppm 15N / 0.10 ppm 1H), Lorentzian shapes and a
              local constant background fitted to the scan-weighted mean plane, then per-plane
              linear amplitudes in each window;
  window_lin  the same with a local constant + linear (15N, 1H) background;
  cr          reference whole-plane extraction, Carver-Richards closed form instead of the exact
              Bloch-McConnell propagator.
Datasets: the shipped data and seeds 9000-9003 (as in tests/calibrate.py) for the two window
routes; the shipped data for cr. Run from the task folder:
    python3 tests/rejected_routes.py [work_dir]
Each route run takes 3-6 min.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_data as g  # noqa: E402
from score import score  # noqa: E402

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("calibration_runs")
SHIPPED = HERE.parent / "environment" / "data"
ROUTES = [("window", dict(EXTRACT_VARIANT="window"), ["shipped", 9000, 9001, 9002, 9003]),
          ("window_lin", dict(EXTRACT_VARIANT="window_lin"), ["shipped", 9000, 9001, 9002, 9003]),
          ("cr", dict(CPMG_VARIANT="cr"), ["shipped"])]

if __name__ == "__main__":
    ratios = g.true_ratios()
    WORK.mkdir(parents=True, exist_ok=True)
    for name, env, sets in ROUTES:
        for ds in sets:
            d = SHIPPED if ds == "shipped" else WORK / f"seed{ds}"
            if ds != "shipped" and not (d / "planes.csv").exists():
                g.write(d, seed=ds, ratios=ratios)
            out = WORK / f"{name}_{ds}.json"
            if not out.exists():
                subprocess.run([sys.executable, str(HERE / "solve_variants.py"), str(d), str(out)],
                               capture_output=True,
                               env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", **env))
            try:
                r = score(json.loads(out.read_text()))
                print(f"{name:10s} {str(ds):8s} failed checks {r['failed']:2d}  {r['summary']}", flush=True)
            except Exception as exc:  # a route can crash on a dataset
                print(f"{name:10s} {str(ds):8s} no valid output ({exc})", flush=True)
