"""Run once at verifier-image build: unpack the four graded measurement days from cases/case_<set>.json
(each maps a relative path to the file's text) to /grading/<set>/data, world-readable so the
unprivileged runner can read them, and check that the shipped set is byte-identical to
environment/data (digest recorded in shipped_sha256.txt)."""
import hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def tree_digest(d):
    h = hashlib.sha256()
    for root, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, d).encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def main(root="/grading"):
    for name in ("shipped", "H1", "H2", "H3"):
        dst = os.path.join(root, name, "data")
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        with open(os.path.join(HERE, "cases", f"case_{name}.json")) as fh:
            files = json.load(fh)["files"]
        for rel, text in files.items():
            path = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", newline="") as out:
                out.write(text)
        for dirpath, dirs, files in os.walk(os.path.join(root, name)):
            os.chmod(dirpath, 0o755)
            for f in files:
                os.chmod(os.path.join(dirpath, f), 0o644)
    os.chmod(root, 0o755)
    want = open(os.path.join(HERE, "shipped_sha256.txt")).read().strip()
    got = tree_digest(os.path.join(root, "shipped", "data"))
    if got != want:
        raise SystemExit(f"shipped set differs from environment/data: {got}")
    print("graded sets staged")


if __name__ == "__main__":
    main(*sys.argv[1:])
