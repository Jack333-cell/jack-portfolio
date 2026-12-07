"""Generate the grading titrations into /grading when the verifier image is built: the shipped
titration (seed 1, as in /root/data) and the held-out ones of tests/heldout/cases.json.
No answer file is written next to the data."""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/grading")
cases = json.loads((here / "cases.json").read_text())
dest.mkdir(parents=True, exist_ok=True)
gen = str(here.parent / "generate_data.py")
subprocess.run([sys.executable, gen, str(dest / "shipped" / "data"), "1"], check=True)
for name, c in cases.items():
    cfile = dest / f".{name}.json"
    cfile.write_text(json.dumps(c))
    subprocess.run([sys.executable, gen, str(dest / name / "data"), str(c["seed"]), str(cfile)], check=True)
    cfile.unlink()
print("grading titrations:", ", ".join(["shipped"] + list(cases)))
