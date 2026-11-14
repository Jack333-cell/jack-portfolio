"""Build the graded recordings into /grading when the verifier image is made.

/grading/cases/<case>/data  holds the raw files the program reads (world-readable);
/grading/truth.json         holds the true values (root-only).

The shipped recording is regenerated from its seed so that the program is graded on the same
data as /app/data. Integrity is mandatory: the SHA-256 digest of every regenerated file must
equal the digest of the corresponding file shipped to the agent (shipped_sha256.json), and the
two file sets must be identical. Any difference aborts the build with a non-zero exit status,
after listing every mismatching, missing or unexpected file with both digests, so a verifier
image whose shipped case differs from /app/data cannot be produced.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402

CASES = {"shipped": 20261107, "H1": 7411, "H2": 7412, "H3": 7413}
LOT_OF = {"shipped": "shipped", "H1": "H1", "H2": "H2", "H3": "H3"}
REF_DIGESTS = os.path.join(HERE, "shipped_sha256.json")


class IntegrityError(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_shipped(data_dir, ref_path=REF_DIGESTS):
    """Compare every regenerated file with the shipped digests; raise IntegrityError on any
    difference. Returns the per-file report."""
    with open(ref_path) as f:
        ref = json.load(f)
    if not ref:
        raise IntegrityError(f"{ref_path} lists no files")
    present = sorted(n for n in os.listdir(data_dir) if not n.startswith("_"))
    report, bad = [], []
    for name in sorted(set(ref) | set(present)):
        exp = ref.get(name)
        got = sha256(os.path.join(data_dir, name)) if name in present else None
        status = "ok" if (exp is not None and got == exp) else (
            "missing" if got is None else "unexpected" if exp is None else "MISMATCH")
        report.append((name, status, exp, got))
        if status != "ok":
            bad.append(name)
    for name, status, exp, got in report:
        print(f"  integrity {status:10s} {name:14s} expected {exp} regenerated {got}", flush=True)
    if bad:
        raise IntegrityError(f"regenerated shipped recording differs from /app/data in {len(bad)} "
                             f"file(s): {', '.join(bad)}")
    print(f"shipped recording identical to /app/data: all {len(ref)} files match", flush=True)
    return report


def main(root):
    truth = {}
    for case, seed in CASES.items():
        d = os.path.join(root, "cases", case, "data")
        os.makedirs(d, exist_ok=True)
        r = gen.generate(gen.LOTS[LOT_OF[case]], seed, d)
        truth[case] = r["truth"]
        print(case, seed, r["truth"], flush=True)
        if case == "shipped":
            verify_shipped(d)          # abort before anything else is built
    with open(os.path.join(root, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    os.chmod(os.path.join(root, "truth.json"), 0o600)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except IntegrityError as exc:
        print(f"VERIFIER BUILD ABORTED: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
