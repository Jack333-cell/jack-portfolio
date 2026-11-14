"""Generate the grading lots into /grading when the verifier image is built: the shipped lot
(seed 20261105, identical to /app/data) and three further lots of the same method.
Truth values stay in /tests (expected.json, heldout/cases.json); no answer file is written
next to the data."""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/grading")
key = json.loads((here.parent / "expected.json").read_text())
cases = json.loads((here / "cases.json").read_text())
shipped = {"paracetamol": key["paracetamol_mass_fraction_pct"]["value"],
           "chloroacetanilide": key["chloroacetanilide_mass_fraction_pct"]["value"],
           "aminophenol": key["aminophenol_mass_fraction_pct"]["value"],
           "acetic_acid": key["acetic_acid_mass_fraction_pct"]["value"], "D1": 10.0, "T1_IS": 3.12}
cases = {"shipped": {"seed": 20261105, "truth": shipped}, **cases}
dest.mkdir(parents=True, exist_ok=True)
for name, c in cases.items():
    tfile = dest / f".{name}_truth.json"
    tfile.write_text(json.dumps(c["truth"]))
    subprocess.run([sys.executable, str(here.parent / "generate_data.py"), str(dest / name / "data"),
                    str(c["seed"]), str(tfile)], check=True, stdout=subprocess.DEVNULL)
    tfile.unlink()
print("grading lots:", ", ".join(cases))
