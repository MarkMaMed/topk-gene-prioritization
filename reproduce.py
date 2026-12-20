"""Check the archived inputs and run an offline replication in a clean copy."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def verify_files():
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for row in records:
        digest, name = row.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink() or not path.is_file():
            raise SystemExit(f"Invalid or missing file: {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise SystemExit(f"Unexpected file contents: {name}")
    print(f"Verified {len(records)} tracked files.", flush=True)
    return [row.split("  ", 1)[1] for row in records]


def run(cwd, *args):
    cmd = [sys.executable, "-B", *map(str, args)]
    print(">", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def check_release(names):
    """Check exactly the files selected for the initial commit or an unpacked release."""
    expected = set(names) | {"SHA256SUMS"}
    if (ROOT / ".git").exists():
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT)

        staged = git("ls-files", "--cached", "-z").decode("utf-8").split("\0")
        actual = set(filter(None, staged))
        if git("ls-files", "-u"):
            raise SystemExit("Unresolved merge in the Git index.")
        if subprocess.run(["git", "diff", "--quiet", "--"], cwd=ROOT).returncode:
            raise SystemExit("The working tree differs from the staged files. Review the differences.")
        # Check the exact staged bytes, including any changes made by Git filters.
        entries = git("ls-files", "--stage", "-z").decode("utf-8").split("\0")
        indexed = {}
        for entry in filter(None, entries):
            attrs, path = entry.split("\t", 1)
            mode, oid, stage = attrs.split()
            if mode not in ("100644", "100755") or stage != "0":
                raise SystemExit("Only ordinary files can be included in the release.")
            indexed[path] = oid
        if actual == expected:
            import io
            items = sorted(expected)
            packet = ("\n".join(indexed[item] for item in items) + "\n").encode("ascii")
            stream = io.BytesIO(subprocess.check_output(["git", "cat-file", "--batch"], input=packet, cwd=ROOT))
            for item in items:
                _, kind, size = stream.readline().split()
                if kind != b"blob" or stream.read(int(size)) != (ROOT / item).read_bytes() or stream.read(1) != b"\n":
                    raise SystemExit(f"Git changed the bytes of {item}")
    else:
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != expected:
        raise SystemExit(f"Release file list differs. Missing {len(expected - actual)}, extra {len(actual - expected)}. "
                         "Inspect git status or check a clean unpacked copy before publishing.")
    print(f"PASS: release inventory matches ({len(expected)} files).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Run the small diagnostic subset only.")
    mode.add_argument("--check-only", action="store_true", help="Check file integrity without running the analysis.")
    mode.add_argument("--release-check", action="store_true", help="Check the staged Git inventory or a pristine folder.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs",
                        help="Destination for a new, uniquely named run directory.")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        raise SystemExit("Use Python 3.11+ with assertions enabled.")
    names = verify_files()
    if args.release_check:
        check_release(names)
        return
    if args.check_only:
        return
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    os.environ.pop("PYTHONOPTIMIZE", None)
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    with tempfile.TemporaryDirectory(prefix="repro_") as scratch:
        stage = Path(scratch)
        os.environ["MPLCONFIGDIR"] = str(stage / "mplconfig")
        os.environ["XDG_CACHE_HOME"] = str(stage / "cache")
        for name in names:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        out = stage / "_results"
        out.mkdir()
        replay(stage, out, args.quick)
        dest = Path(tempfile.mkdtemp(prefix="quick_" if args.quick else "full_", dir=dest))
        shutil.copytree(out, dest, dirs_exist_ok=True)
    print("PASS. Results:", dest)


def replay(stage, out, quick):
    import json
    run(stage / "toolkit", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    run(stage / "toolkit", "examples/demo_budget_audit.py")
    run(stage, "plot/prepare.py", "results")
    values = stage / "plot/values.json"
    parsed = json.loads(values.read_text(encoding="utf-8"))
    assert len(parsed["external"]) == 10 and len(parsed["sweep"]) == 12
    shutil.copyfile(values, out / "values.json")
    if quick:
        return
    run(stage, "code/tables.py")
    run(stage, "plot/render.py")
    tables = out / "tables"
    assert len(list(tables.glob("*.tex"))) == 11
    for name in ("fig1_hero", "fig2_external"):
        assert (out / "figures" / (name + ".pdf")).read_bytes().startswith(b"%PDF")
    expected = json.loads((stage / 'expected.json').read_text(encoding='utf-8'))
    assert set(expected) == {p.name for p in tables.glob('*.tex')} | {'values.json'}
    for name, digest in expected.items():
        src = values if name == 'values.json' else tables / name
        data = src.read_text(encoding='utf-8-sig').encode('utf-8')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Generated table or figure input differs from the reference: {name}')
    report = {"tables": sorted(p.name for p in tables.glob("*.tex")),
              "verification": "Matched table fragments and figure input values. See PAPER_MAP.md."}
    (out / "paper_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("PASS: table text and plot values matched the manuscript sources.")
    print("PASS: 11 table fragments and 2 figures.")


if __name__ == "__main__":
    main()
