"""Reproduces the README calibration (not run by the verifier).

20 further noise realisations: the expected intensities of the shipped system with fresh noise,
baselines and offsets from seeds 9000-9019 (generate_data.write(seed=9000 + s)). The shipped data
use seed 20261027. Each realisation is solved with solution/solve.py (threads pinned to 1) and
scored against the generator truth. Run from the task folder:
    python3 tests/calibrate.py [work_dir] [n_workers]
Takes about 3 min per realisation per worker.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_data as g  # noqa: E402
from score import score  # noqa: E402

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("calibration_runs")
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SEEDS = [9000 + s for s in range(20)]
SOLVER = HERE.parent / "solution" / "solve.py"


def run(seed):
    d = WORK / f"seed{seed}"
    if not (d / "planes.csv").exists():
        g.write(d, seed=seed, ratios=RATIOS)
    out = d / "out.json"
    if not out.exists():
        subprocess.run([sys.executable, str(SOLVER), str(d), str(out)], capture_output=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    return seed, json.loads(out.read_text())


if __name__ == "__main__":
    RATIOS = g.true_ratios()
    WORK.mkdir(parents=True, exist_ok=True)
    errs, ok = {}, 0
    with ThreadPoolExecutor(NW) as ex:
        for seed, res in ex.map(run, SEEDS):
            r = score(res)
            ok += r["failed"] == 0
            print(f"seed {seed}: failed checks {r['failed']}", flush=True)
            for k, v in r["errors"].items():
                errs.setdefault(k, []).append(v)
    print(f"reward 1 on {ok}/{len(SEEDS)} realisations")
    for k, v in sorted(errs.items()):
        v = np.array(v)
        unit = "ppm" if k.startswith("dw") else "%"
        print(f"{k:10s} bias {v.mean():+.4f} sd {v.std(ddof=1):.4f} worst {np.abs(v).max():.4f} "
              f"|bias|+5sd {abs(v.mean()) + 5 * v.std(ddof=1):.4f} {unit}")
