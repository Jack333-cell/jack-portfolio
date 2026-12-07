"""Build the graded lots inside the verifier image (run once at image build).

Writes /grading/<lot>/data (world-readable raw files) and /grading/truth/<lot>.json (root only).
The shipped lot is regenerated from its seed and must be byte-identical to /app/data.
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import generate_data as G

LOTS = {"shipped": 20261106, "H1": 9101, "H2": 9102, "H3": 9103}
SHIPPED_SHA256 = {
    "freespace_he.csv": "695e25b5435b78f0a549475c8c96de061234ddf8569254f2e1931152d23b1d54",
    "n2_adsorption_summary.csv": "a95e2afe7cc23b46973e600c8c69762ab63adfa270479c0cb649a84f2fca4e93",
    "sample.txt": "139379b2598ecc89969e6c0971a24539370a14868ffc6276bccbc1e60a42e9af",
}

def main(root="/grading"):
    os.makedirs(os.path.join(root, "truth"), exist_ok=True)
    os.chmod(os.path.join(root, "truth"), 0o700)
    for lot, seed in LOTS.items():
        d = os.path.join(root, lot, "data")
        truth, _ = G.write(seed, d, lot)
        truth = {k: float(v) for k, v in truth.items() if k != "sample_mass_g"}
        tp = os.path.join(root, "truth", f"{lot}.json")
        with open(tp, "w") as fh:
            json.dump(truth, fh, indent=2)
        os.chmod(tp, 0o600)
        for dirpath, dirs, files in os.walk(os.path.join(root, lot)):
            os.chmod(dirpath, 0o755)
            for f in files:
                os.chmod(os.path.join(dirpath, f), 0o644)
    for name, digest in SHIPPED_SHA256.items():
        got = hashlib.sha256(open(os.path.join(root, "shipped", "data", name), "rb").read()).hexdigest()
        if got != digest:
            raise SystemExit(f"shipped lot not reproduced: {name} {got}")
    print("graded lots built:", ", ".join(LOTS))

if __name__ == "__main__":
    main(*sys.argv[1:])
