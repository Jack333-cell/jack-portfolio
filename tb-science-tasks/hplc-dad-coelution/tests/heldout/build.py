"""Write the grading sequences into /grading at verifier-image build time:
the shipped sequence (seed 20261103, as in /app/data) and the three held-out ones.
No answer file is written next to the data."""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/grading")
key = json.loads((here.parent / "expected.json").read_text())
cases = json.loads((here / "cases.json").read_text())
cases = {"shipped": {"seed": 20261103, "truth": {
    "assay_A_percent": key["assay_A_percent"]["value"], "B_percent": key["impurity_B_percent"]["value"],
    "C_percent": key["impurity_C_percent"]["value"],
    "D_percent": key["impurity_D_percent"]["value"] if key["impurity_D_present"] else 0.0}}, **cases}
dest.mkdir(parents=True, exist_ok=True)
for name, c in cases.items():
    tfile = dest / f".{name}_truth.json"
    tfile.write_text(json.dumps(c["truth"]))
    subprocess.run([sys.executable, str(here.parent / "make_sequence.py"), str(dest / name / "data"),
                    str(c["seed"]), str(tfile)], check=True)
    tfile.unlink()
print("grading sequences:", ", ".join(cases))
