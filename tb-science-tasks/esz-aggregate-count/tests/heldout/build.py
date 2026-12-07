"""Build the graded lots inside the verifier image (run once at image build).

Writes /grading/<lot>/data (world-readable raw files) and /grading/truth/<lot>.json (root only).
The shipped lot is regenerated from its seed and must be byte-identical to /app/data.
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import generate_data as G

LOTS = {"shipped": 20261108, "H1": 9201, "H2": 9202, "H3": 9203}
SHIPPED_DIGEST = "774d6c24467a392aa7e1b61bcda91669f7039f1401f2d2832c164ef2f6929e8c"

def tree_digest(d):
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, d).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()

def main(root="/grading"):
    os.makedirs(os.path.join(root, "truth"), exist_ok=True)
    os.chmod(os.path.join(root, "truth"), 0o700)
    for lot, seed in LOTS.items():
        d = os.path.join(root, lot, "data")
        truth, _ = G.write(seed, d, lot)
        tp = os.path.join(root, "truth", f"{lot}.json")
        with open(tp, "w") as fh:
            json.dump(truth, fh, indent=2)
        os.chmod(tp, 0o600)
        for dirpath, dirs, files in os.walk(os.path.join(root, lot)):
            os.chmod(dirpath, 0o755)
            for f in files:
                os.chmod(os.path.join(dirpath, f), 0o644)
    # the shipped measurement is also placed at /app/data, the path the program must handle
    import shutil
    app = os.environ.get("APP_DATA", "/app/data")
    shutil.rmtree(app, ignore_errors=True)
    shutil.copytree(os.path.join(root, "shipped", "data"), app)
    for dirpath, dirs, files in os.walk(os.path.dirname(app)):
        os.chmod(dirpath, 0o755)
        for f in files:
            os.chmod(os.path.join(dirpath, f), 0o644)
    got = tree_digest(os.path.join(root, "shipped", "data"))
    if got != SHIPPED_DIGEST:
        raise SystemExit(f"shipped lot not reproduced: {got}")
    print("graded lots built:", ", ".join(LOTS))

if __name__ == "__main__":
    main(*sys.argv[1:])
