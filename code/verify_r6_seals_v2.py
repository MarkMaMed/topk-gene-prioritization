"""Hardened cryptographic seal verifier for Paper08 R6 (Round 3 verification).

Uses explicit RuntimeError (never `assert`, which can be stripped by `python -O`).
Independently constructs the mandatory per-study canonical file inventory (1 inputs +
5 Suite F + 5 Suite I = 11 files per study), rejects empty study inventories or empty
manifests, cross-checks `inputs_npz_sha256` between seal and input_manifest, verifies
source H5AD archive digests when present, and verifies all recorded checkpoint and
historical code provenance hashes (including the original sealed `verify_r6_seals.py`).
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
    required_studies: list[str] | None = None,
    min_canonical_files: int = 11,
) -> dict:
    seal_path = r6_root / seal_rel
    manifest_path = r6_root / manifest_rel
    proto_seal_path = r6_root / proto_seal_rel

    for req_p in (seal_path, manifest_path, proto_seal_path):
        if not req_p.exists():
            raise RuntimeError(f"Required seal artifact missing: {req_p}")

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify protocol file against BOTH protocol_seal.sha256 and seal JSON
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

    # 2. Construct mandatory expected canonical file inventory independently (never accept empty seals!)
    expected_files = seal.get("canonical_files")
    if expected_files is None:
        expected_files = {}
        stage_dir = seal.get("stage_dir", "ext_stage")
        for fn, digest in seal.get("files", {}).items():
            rel = f"{stage_dir}/{fn}" if fn.endswith("_inputs.npz") else f"{stage_dir}/preds/{fn}"
            expected_files[rel] = digest

    studies_req = list(required_studies) if required_studies is not None else list(seal.get("studies", []))
    if not studies_req:
        studies_req = list(manifest.get("studies", {}).keys())
    if not studies_req:
        raise RuntimeError("Seal verification rejected: empty study inventory (no studies declared).")

    stage_dir = seal.get("stage_dir", "ext_stage")
    mandatory_rels = []
    for st in studies_req:
        mandatory_rels.append(f"{stage_dir}/{st}_inputs.npz")
        for suite in ("suiteF", "suiteI"):
            for sd in (11, 23, 37, 53, 71):
                mandatory_rels.append(f"{stage_dir}/preds/{st}_{suite}_{sd}.npz")
    missing_mandatory = [r for r in mandatory_rels if r not in expected_files]
    if missing_mandatory:
        raise RuntimeError(f"Seal missing mandatory study files ({len(missing_mandatory)}): {missing_mandatory[:5]}")

    if len(expected_files) < max(min_canonical_files, len(mandatory_rels)):
        raise RuntimeError(f"Expected >= {max(min_canonical_files, len(mandatory_rels))} sealed files, found {len(expected_files)}.")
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

    # 3. Verify input_manifest consistency (and source H5AD archive hashes when required)
    manifest_studies = manifest.get("studies", {})
    if not manifest_studies:
        raise RuntimeError("Seal verification rejected: empty studies dict in input_manifest.json.")
    for st in studies_req:
        if st not in manifest_studies:
            raise RuntimeError(f"Required study '{st}' missing from {manifest_rel}.")

    source_verified = []
    for study in studies_req:
        sinfo = manifest_studies[study]
        inp_rel = f"{stage_dir}/{study}_inputs.npz"
        if sinfo.get("inputs_npz_sha256", "").lower() != expected_files[inp_rel].lower():
            raise RuntimeError(f"Input archive digest mismatch between seal and manifest for {study}")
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
                raise RuntimeError(f"Provenance SHA-256 mismatch for {rel_path}: {actual} != {expected_digest}")
            extra_verified += 1

    return {
        "protocol_sha256": actual_proto_hash,
        "manifest_sha256": sha256_file(manifest_path),
        "seal_sha256": sha256_file(seal_path),
        "studies_verified": studies_req,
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
    ap.add_argument("--required-studies", nargs="*", default=None)
    ap.add_argument("--skip-source-h5ad", action="store_true")
    args = ap.parse_args()
    res = verify_seal(
        args.r6_root,
        seal_rel=args.seal,
        manifest_rel=args.manifest,
        proto_seal_rel=args.proto_seal,
        check_source_h5ad=not args.skip_source_h5ad,
        required_studies=args.required_studies,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
