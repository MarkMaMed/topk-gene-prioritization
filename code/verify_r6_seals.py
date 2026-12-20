"""Self-contained cryptographic seal verifier for Paper08 R6 (P1-04).

Uses explicit RuntimeError (never `assert`, which can be stripped by `python -O`).
Verifies:
  1. Protocol file against protocol_seal.sha256 and pre_outcome_seal.json.
  2. Source H5AD archive SHA-256 digests against input_manifest.json.
  3. Complete required set of staged input & prediction files at canonical paths.
  4. Optional code & Suite I checkpoint provenance hashes if recorded in seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_seal(
    r6_root: Path,
    seal_rel: str = "r6plan/pre_outcome_seal.json",
    manifest_rel: str = "ext_stage/input_manifest.json",
    proto_seal_rel: str = "r6plan/protocol_seal.sha256",
    check_source_h5ad: bool = True,
) -> dict:
    seal_path = r6_root / seal_rel
    manifest_path = r6_root / manifest_rel
    proto_seal_path = r6_root / proto_seal_rel

    for req_p in (seal_path, manifest_path, proto_seal_path):
        if not req_p.exists():
            raise RuntimeError(f"Required seal artifact missing: {req_p}")

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify protocol file against BOTH protocol_seal.sha256 and pre_outcome_seal.json
    proto_line = proto_seal_path.read_text(encoding="utf-8").strip().splitlines()[0]
    parts = proto_line.split()
    if len(parts) < 3:
        raise RuntimeError(f"Malformed protocol_seal.sha256 line: {proto_line!r}")
    sealed_proto_hash = parts[1].lower()
    proto_fname = parts[2]
    proto_path = r6_root / "r6plan" / proto_fname
    if not proto_path.exists():
        raise RuntimeError(f"Protocol file missing: {proto_path}")
    actual_proto_hash = sha256_file(proto_path)
    if actual_proto_hash != sealed_proto_hash:
        raise RuntimeError(f"Protocol SHA-256 mismatch vs protocol_seal.sha256: {actual_proto_hash} != {sealed_proto_hash}")
    if actual_proto_hash != seal.get("protocol_sha256", "").lower():
        raise RuntimeError(f"Protocol SHA-256 mismatch vs {seal_rel}")

    # 2. Verify canonical staged files (explicit required set, canonical relative paths)
    expected_files = seal.get("canonical_files")
    if expected_files is None:
        # Backward compatibility with legacy flat seal format
        expected_files = {}
        stage_dir = seal.get("stage_dir", "ext_stage")
        for fn, digest in seal.get("files", {}).items():
            rel = f"{stage_dir}/{fn}" if fn.endswith("_inputs.npz") else f"{stage_dir}/preds/{fn}"
            expected_files[rel] = digest

    expected_count = seal.get("expected_file_count", len(expected_files))
    if len(expected_files) != expected_count:
        raise RuntimeError(f"Expected {expected_count} sealed files, found {len(expected_files)} entries.")

    verified_count = 0
    for rel_path, expected_digest in sorted(expected_files.items()):
        fp = r6_root / rel_path
        if not fp.exists():
            raise RuntimeError(f"Missing sealed file at canonical path: {fp}")
        actual = sha256_file(fp)
        if actual != expected_digest.lower():
            raise RuntimeError(f"SHA-256 mismatch for {rel_path}: {actual} != {expected_digest}")
        verified_count += 1

    # 3. Verify input_manifest consistency and optional source H5AD archive hashes
    source_verified = []
    for study, sinfo in manifest.get("studies", {}).items():
        if check_source_h5ad:
            src_fp = Path(sinfo["source_file"])
            if not src_fp.is_absolute():
                src_fp = r6_root / src_fp
            if not src_fp.exists():
                raise RuntimeError(f"Source H5AD archive missing for {study}: {src_fp}")
            actual_src = sha256_file(src_fp)
            if actual_src != sinfo["source_sha256"].lower():
                raise RuntimeError(f"Source H5AD SHA-256 mismatch for {study}: {actual_src} != {sinfo['source_sha256']}")
            source_verified.append(study)

    # 4. Verify Suite I checkpoints and script hashes if recorded in seal
    extra_verified = 0
    for section_key in ("checkpoint_hashes", "code_hashes"):
        for rel_path, expected_digest in sorted(seal.get(section_key, {}).items()):
            fp = r6_root / rel_path
            if not fp.exists():
                raise RuntimeError(f"Missing provenance file ({section_key}): {fp}")
            actual = sha256_file(fp)
            if actual != expected_digest.lower():
                raise RuntimeError(f"Provenance SHA-256 mismatch for {rel_path}")
            extra_verified += 1

    return {
        "protocol_sha256": actual_proto_hash,
        "sealed_files_verified": verified_count,
        "source_archives_verified": source_verified,
        "provenance_files_verified": extra_verified,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--seal", default="r6plan/pre_outcome_seal.json")
    ap.add_argument("--manifest", default="ext_stage/input_manifest.json")
    ap.add_argument("--proto-seal", default="r6plan/protocol_seal.sha256")
    ap.add_argument("--skip-source-h5ad", action="store_true")
    args = ap.parse_args()
    res = verify_seal(
        args.r6_root,
        seal_rel=args.seal,
        manifest_rel=args.manifest,
        proto_seal_rel=args.proto_seal,
        check_source_h5ad=not args.skip_source_h5ad,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
