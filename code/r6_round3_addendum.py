"""Extended Verification Addendum for Discovery-Aligned Virtual-Cell Evaluation.

Executes five targeted server-side analyses using authenticated pre-outcome seals,
raw H5AD archives, and frozen prediction caches (writes to results/r6_round3_addendum.json):

  Block 1 (Cryptographic Provenance & Live Outcome Authentication):
    - Runs verify_r6_seals_v2 on Norman19-Raw, Sci-Plex3-Raw, and PerturBench seals
      (with check_source_h5ad=True and explicit required_studies).
    - Runs synthetic empty-seal and partial-seal rejection tests (must raise RuntimeError).
    - Authenticates HDF5 storage encodings (CSR vs CSC), outcome cache SHA-256 digests,
      Norman HGNC alias lookups, and live 5,000-test SciPy MWU + 101-row BH verification
      directly against raw NormanWeissman2019_filtered.h5ad and cached norman19_raw_calls.npz.

  Block 2 (Sci-Plex3-Raw Chemical-Identity Sensitivity):
    - Audits Sci-Plex3-Raw chemical identity (ChEMBL IDs, H5AD metadata for Ruxolitinib /
      S-Ruxolitinib / ENMD-2076, count of distinct ChEMBL clusters + 33 unmapped entries).
    - Re-runs isolated S->E k=10 and full-cohort Tahoe transfer sensitivity under:
        (a) ChEMBL-ID-grouped resplit (162 operational clusters -> 81 S / 81 E),
        (b) strict exclusion of all 4 duplicate-ChEMBL entries (160 drugs -> 79 S / 81 E),
        (c) exclusion of the cross-split Ruxolitinib pair only (162 drugs -> 81 S / 81 E).

  Block 3 (De-confounded Matched Preprocessing Ablation on Norman19-Raw):
    - Holds exact 101 unseen perturbations, 11,855 K562 controls, frozen 5-seed predictions,
      and exact 50 S / 51 E split fixed across four nested conditions:
        (A) Raw full-transcriptome baseline (5,802 genes, 33,694-gene lib, BH over 5,802),
        (B) Subset evaluation mask only on raw 5,802-gene calls (1,486 PerturBench intersection genes),
        (C) Subset BH family over 1,486 genes (full 33,694-gene lib held fixed),
        (D) Subset BH family over 1,486 genes + 5,289 raw-matched PerturBench panel library denominator.

  Block 4 (5-Seed Sci-Plex3-Raw Context & Permutation Diagnostic):
    - 5-seed Sci-Plex3-Raw context-susceptibility & within-line drug-identity permutation
      diagnostic (200 draws per seed) explicitly including Row BS (R) alongside N, O, H, B, M,
      and four distinct-backbone Suite I models (RidgeGlobal, KernelRet, BCEMLP, PosWtMLP)
      across all 5 seeds (11, 23, 37, 53, 71).

  Block 5 (Symmetric Calibrate-All-Before-Brier-Selection & AP/Jaccard Audit):
    - Fits BOTH platt2_S and logit_logn3_S strictly on S for EVERY candidate model in:
        Tahoe 50/50 (F-9, F-2), Norman19-Raw (F-9, F-4, I-5), Sci-Plex3-Raw (F-9, F-4, I-5).
    - Exports complete before/after Brier, P@10, AP, max_row_p10_shift, max_row_ap_shift,
      and top-10 gene-set Jaccard (mean/min) for asymmetric calibration interventions.
    - Evaluates symmetric "Calibrate-All-on-S -> Select-by-Brier" vs. "Select-by-P@10 -> Calibrate"
      on held-out E with paired cluster-bootstrap 95% CIs for extra hits/10 and delta Brier.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R2 = BASE / "revision_20261215_r2"
R4 = BASE / "revision_20261215_r4"
R5 = BASE / "revision_20261215_r5"
R6 = BASE / "revision_20261215_r6"
RAW_STAGE = R6 / "raw_ext_stage"
RAW_PDIR = RAW_STAGE / "preds"
EXT_STAGE = R6 / "ext_stage"
OUT = R6 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R6 / "toolkit"))
sys.path.insert(0, str(R6 / "code"))
sys.path.insert(0, str(R5 / "shared_code"))

from vc_budget_eval import evaluate_panel, isolated_selection_audit, row_rank_profile
from vc_budget_eval.selection import _paired_group_bootstrap_ci
from verify_r6_seals_v2 import sha256_file, verify_seal
from r6_raw_step3_calls_and_audit import (
    LOCKED_SEED,
    SEEDS,
    apply_calibrator,
    bh_adjust,
    encode_mwu,
    fit_monotone_calibrator_on_S,
    load_full_lib_and_matched_log1p,
    read_h5_str,
)
from diagnostics import structural

TAHOE_LINES = ["CVCL_0459", "CVCL_1239", "CVCL_1094", "CVCL_1577", "CVCL_1547", "CVCL_0480"]
F_KEYS = list("OHRLIFMNB")
I_KEYS = ["RidgeGlobal", "RidgeRowBS", "KernelRet", "BCEMLP", "PosWtMLP"]


def _equal_strata_weights(n: int, strata: np.ndarray | None) -> np.ndarray:
    if strata is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    u, inv, cnt = np.unique(strata, return_inverse=True, return_counts=True)
    return 1.0 / (len(u) * cnt[inv].astype(np.float64))


def _load_raw_suite_preds(label: str, valid: np.ndarray):
    f_preds, i_preds = [], []
    for sd in SEEDS:
        zf = np.load(RAW_PDIR / f"{label}_suiteF_{sd}.npz", allow_pickle=False)
        pf = {k: zf[k].astype(np.float64) for k in zf.files}
        o_p = pf["O"]
        o_m = o_p[:, valid].mean(axis=1, keepdims=True)
        pf["H"] = 0.75 * o_p + 0.25 * o_m
        pf["F"] = np.broadcast_to(o_m, o_p.shape).copy()
        pf["I"] = np.broadcast_to(pf["I"], o_p.shape).copy()
        f_preds.append(pf)

        zi = np.load(RAW_PDIR / f"{label}_suiteI_{sd}.npz", allow_pickle=False)
        pi = {k: zi[k].astype(np.float64) for k in zi.files}
        i_preds.append(pi)
    return f_preds, i_preds


def _fast_row_brier_p10_ap_top10(p_mat: np.ndarray, y_mat: np.ndarray, mask: np.ndarray):
    """Exact tie-aware row Brier, P@10, AP, and deterministic top-10 gene index set."""
    n = p_mat.shape[0]
    brier = np.empty(n, dtype=np.float64)
    p10 = np.empty(n, dtype=np.float64)
    ap = np.empty(n, dtype=np.float64)
    top10_sets: list[set[int]] = []
    boundary_tied = 0
    for i in range(n):
        m = mask[i]
        pv = p_mat[i, m].astype(np.float64)
        yv = y_mat[i, m].astype(np.float64)
        g = pv.size
        brier[i] = float(np.mean((pv - yv) ** 2))
        order = np.argsort(-pv, kind="mergesort")
        a = pv[order]
        yo = yv[order]
        if g > 10 and a[9] == a[10]:
            boundary_tied += 1
        top10_sets.append(set(order[: min(10, g)].tolist()))
        ends = np.flatnonzero(np.concatenate([a[1:] != a[:-1], [True]])) if g > 1 else np.array([0], dtype=np.int64)
        y_int = yo.astype(np.int64)
        cum_int = np.cumsum(y_int)
        blk_cum = cum_int[ends]
        blk_pos = np.diff(blk_cum, prepend=0)
        blk_sz = np.diff(ends, prepend=-1)
        k_pos = int(blk_cum[-1])
        if k_pos == 0:
            ap[i] = 0.0
        else:
            ap[i] = float(np.dot(blk_pos, blk_cum / (ends + 1.0)) / k_pos)
        # Exact tie-aware P@10
        idx_blk = int(np.searchsorted(ends, 9, side="left"))
        blk_start = 0 if idx_blk == 0 else int(ends[idx_blk - 1]) + 1
        prev_cum = 0 if idx_blk == 0 else int(blk_cum[idx_blk - 1])
        pos_in_blk = 10 - blk_start
        h10 = prev_cum + (float(blk_pos[idx_blk]) * pos_in_blk) / float(blk_sz[idx_blk])
        p10[i] = h10 / 10.0
    return brier, p10, ap, top10_sets, boundary_tied


# =====================================================================
# BLOCK 1: Cryptographic seal, storage encoding, HGNC aliases & live SciPy
# =====================================================================
def run_block1_provenance_and_scipy() -> dict:
    print("\n=== BLOCK 1: Cryptographic Seal v2, Storage Encoding, HGNC Aliases & Live Norman SciPy ===", flush=True)
    v_norman = verify_seal(
        R6,
        seal_rel="r6plan/raw_seal_norman19.json",
        manifest_rel="raw_ext_stage/input_manifest.json",
        proto_seal_rel="r6plan/raw_protocol_seal.sha256",
        check_source_h5ad=True,
        required_studies=["norman19_raw"],
    )
    v_sciplex = verify_seal(
        R6,
        seal_rel="r6plan/raw_seal_sciplex3.json",
        manifest_rel="raw_ext_stage/input_manifest.json",
        proto_seal_rel="r6plan/raw_protocol_seal.sha256",
        check_source_h5ad=True,
        required_studies=["sciplex3_raw"],
    )
    v_pb = verify_seal(
        R6,
        seal_rel="r6plan/pre_outcome_seal.json",
        manifest_rel="ext_stage/input_manifest.json",
        proto_seal_rel="r6plan/protocol_seal.sha256",
        check_source_h5ad=True,
        required_studies=["norman19", "sciplex3"],
    )
    print(f"  [Seal v2 PASSED] Norman={v_norman['sealed_files_verified']} files, SciPlex3={v_sciplex['sealed_files_verified']} files, PerturBench={v_pb['sealed_files_verified']} files", flush=True)

    # Synthetic empty-seal rejection test
    empty_rejection = {}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "r6plan").mkdir()
        (tp / "raw_ext_stage").mkdir()
        proto_bytes = (R6 / "r6plan/external_raw_protocol.txt").read_bytes()
        (tp / "r6plan/external_raw_protocol.txt").write_bytes(proto_bytes)
        (tp / "r6plan/raw_protocol_seal.sha256").write_bytes((R6 / "r6plan/raw_protocol_seal.sha256").read_bytes())
        proto_h = hashlib.sha256(proto_bytes).hexdigest()
        (tp / "r6plan/empty_seal.json").write_text(json.dumps({
            "protocol_sha256": proto_h, "stage_dir": "raw_ext_stage",
            "expected_file_count": 0, "studies": [], "canonical_files": {},
        }))
        (tp / "raw_ext_stage/empty_manifest.json").write_text(json.dumps({"studies": {}}))
        try:
            verify_seal(tp, seal_rel="r6plan/empty_seal.json", manifest_rel="raw_ext_stage/empty_manifest.json",
                        proto_seal_rel="r6plan/raw_protocol_seal.sha256", check_source_h5ad=False)
            raise AssertionError("Empty seal was not rejected!")
        except RuntimeError as exc:
            empty_rejection["empty_seal_rejected"] = True
            empty_rejection["empty_seal_error"] = str(exc)

        (tp / "r6plan/partial_seal.json").write_text(json.dumps({
            "protocol_sha256": proto_h, "stage_dir": "raw_ext_stage",
            "expected_file_count": 1, "studies": ["norman19_raw"],
            "canonical_files": {"raw_ext_stage/norman19_raw_inputs.npz": "0" * 64},
        }))
        try:
            verify_seal(tp, seal_rel="r6plan/partial_seal.json", manifest_rel="raw_ext_stage/empty_manifest.json",
                        proto_seal_rel="r6plan/raw_protocol_seal.sha256", check_source_h5ad=False)
            raise AssertionError("Partial seal was not rejected!")
        except RuntimeError as exc:
            empty_rejection["partial_seal_rejected"] = True
            empty_rejection["partial_seal_error"] = str(exc)

    # HDF5 storage encodings + authenticated outcome cache & manifest digests
    encodings = {}
    for nm, rel in [
        ("norman19_raw_h5ad", "data/NormanWeissman2019_filtered.h5ad"),
        ("sciplex3_raw_h5ad", "data/SrivatsanTrapnell2020_sciplex3.h5ad"),
    ]:
        with h5py.File(R6 / rel, "r") as f:
            x_g = f["X"]
            enc = x_g.attrs.get("encoding-type", "dense")
            if isinstance(enc, (bytes, np.bytes_)):
                enc = enc.decode("utf-8")
            shp = tuple(int(v) for v in x_g.attrs.get("shape", x_g.shape if hasattr(x_g, "shape") else ()))
            encodings[nm] = {"encoding_type": str(enc), "shape": list(shp), "sha256": sha256_file(R6 / rel)}

    artifact_digests = {
        "raw_input_manifest.json": sha256_file(RAW_STAGE / "input_manifest.json"),
        "perturbench_input_manifest.json": sha256_file(EXT_STAGE / "input_manifest.json"),
        "norman19_raw_calls.npz": sha256_file(RAW_STAGE / "norman19_raw_calls.npz"),
        "sciplex3_raw_calls.npz": sha256_file(RAW_STAGE / "sciplex3_raw_calls.npz"),
        "verify_r6_seals_v2.py": sha256_file(R6 / "code/verify_r6_seals_v2.py"),
    }

    # Programmatic HGNC alias verification for the 4 Norman19 candidate aliases against BOTH source axis & Replogle source perturbations
    a_meta = np.load(R2 / "metadata/A.npz", allow_pickle=False)
    a_genes = set(g.upper() for g in a_meta["genes"].astype(str).tolist())
    sys.path.insert(0, str(R2 / "shared_code"))
    from vc_track3_xdataset import ReplogleBundle
    rep = ReplogleBundle(include_depmap=False)
    rep_src_perts = {rep.id_to_pert[int(k)].upper() for k in rep.pert_ids[np.r_[a_meta["fit"], a_meta["cal"]]]}
    with h5py.File(R6 / "data/NormanWeissman2019_filtered.h5ad", "r") as f:
        norman_vars = set(g.upper() for g in read_h5_str(f["var"]["gene_name" if "gene_name" in f["var"] else "_index"]).tolist())
        if "_index" in f["var"]:
            norman_vars |= set(g.upper() for g in read_h5_str(f["var"]["_index"]).tolist())
    alias_checks = {}
    for old_sym, hgnc_sym in [
        ("C19ORF26", "CBARP"),
        ("C3ORF72", "FOXL2NB"),
        ("ELMSAN1", "MIDEAS"),
        ("KIAA1804", "MAP3K21"),
    ]:
        alias_checks[f"{old_sym}->{hgnc_sym}"] = {
            "old_in_source_axis": old_sym in a_genes,
            "hgnc_in_source_axis": hgnc_sym in a_genes,
            "old_in_source_perts": old_sym in rep_src_perts,
            "hgnc_in_source_perts": hgnc_sym in rep_src_perts,
            "old_in_norman_var": old_sym in norman_vars,
            "hgnc_in_norman_var": hgnc_sym in norman_vars,
        }

    # Live independent Norman19-Raw SciPy MWU/BH authentication directly from raw H5AD
    inp_n = np.load(RAW_STAGE / "norman19_raw_inputs.npz", allow_pickle=False)
    cached_y = np.load(RAW_STAGE / "norman19_raw_calls.npz", allow_pickle=False)["y"]
    names_n = inp_n["names"].tolist()
    valid_n = inp_n["valid"]
    raw_idx_n = inp_n["raw_index"]
    with h5py.File(R6 / "data/NormanWeissman2019_filtered.h5ad", "r") as f:
        pert = read_h5_str(f["obs"]["perturbation"])
        nperts = read_h5_str(f["obs"]["nperts"])
        is_ctrl = (pert == "control") | (nperts == "0")
        is_elig = (nperts == "1") & np.isin(pert, names_n)
        keep = is_ctrl | is_elig
        x_lg, lib = load_full_lib_and_matched_log1p(f, keep, raw_idx_n)
        pert_k = pert[keep]
        ctrl_k = is_ctrl[keep] & (lib > 0)
    c_idx = np.flatnonzero(ctrl_k)
    mwu_fn = encode_mwu(x_lg, c_idx)
    y_recomp = np.zeros((len(names_n), len(valid_n)), dtype=bool)
    p_mat = np.ones((len(names_n), int(valid_n.sum())), dtype=np.float64)
    q_mat = np.ones((len(names_n), int(valid_n.sum())), dtype=np.float64)
    for i, nm in enumerate(names_n):
        t_idx = np.flatnonzero((pert_k == nm) & (~ctrl_k) & (lib > 0))
        if len(t_idx) != int(inp_n["t_counts"][i]):
            raise RuntimeError(f"Norman19-Raw treated count mismatch for {nm}: {len(t_idx)} vs {inp_n['t_counts'][i]}")
        p = mwu_fn(t_idx)
        q = bh_adjust(p)
        p_mat[i] = p
        q_mat[i] = q
        y_recomp[i, valid_n] = q < 0.05

    exact_cache_match = bool(np.array_equal(y_recomp, cached_y))
    if not exact_cache_match:
        raise RuntimeError("Live Norman19-Raw call recomputation did NOT match cached norman19_raw_calls.npz!")

    rng_v = np.random.default_rng(12345)
    chk_rows = rng_v.choice(len(names_n), 25, replace=False)
    chk_genes = rng_v.choice(int(valid_n.sum()), 200, replace=False)
    x_c_sub = x_lg[c_idx][:, chk_genes].toarray()
    max_p_err = 0.0
    n_tests = 0
    for r in chk_rows:
        t_idx = np.flatnonzero((pert_k == names_n[r]) & (~ctrl_k) & (lib > 0))
        x_t_sub = x_lg[t_idx][:, chk_genes].toarray()
        for jj, g_id in enumerate(chk_genes):
            u_c, u_t = x_c_sub[:, jj], x_t_sub[:, jj]
            if np.all(u_c == u_c[0]) and np.all(u_t == u_c[0]):
                sp = 1.0
            else:
                sp = float(stats.mannwhitneyu(u_t, u_c, alternative="two-sided", use_continuity=False, method="asymptotic").pvalue)
            max_p_err = max(max_p_err, abs(sp - float(p_mat[r, g_id])))
            n_tests += 1
    max_bh_err = max(float(np.max(np.abs(stats.false_discovery_control(p_mat[r], method="bh") - q_mat[r]))) for r in range(len(names_n)))
    print(f"  [Live Norman19 SciPy Auth] exact_cache_match={exact_cache_match}, tests={n_tests}, max_p_err={max_p_err:.2e}, max_bh_err={max_bh_err:.2e}", flush=True)
    print(f"  [H5AD Encodings] {encodings}", flush=True)
    print(f"  [HGNC Alias Checks] {alias_checks}", flush=True)

    return {
        "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seal_v2_norman19_raw": v_norman,
        "seal_v2_sciplex3_raw": v_sciplex,
        "seal_v2_perturbench": v_pb,
        "synthetic_empty_seal_rejection": empty_rejection,
        "h5ad_storage_encodings": encodings,
        "authenticated_digests": artifact_digests,
        "norman_hgnc_alias_checks": alias_checks,
        "live_norman19_scipy_authentication": {
            "exact_bit_match_vs_cached_calls": exact_cache_match,
            "scipy_mwu_tests_checked": n_tests,
            "bh_rows_checked": len(names_n),
            "scipy_max_p_err": max_p_err,
            "scipy_max_bh_err": max_bh_err,
        },
        # Return raw p_mat & c_idx helper metadata not serialized (we separate them below)
    }


# =====================================================================
# BLOCK 2: Chemical-Identity Sensitivity on Sci-Plex3-Raw
# =====================================================================
def run_block2_sciplex3_chembl_sensitivity() -> dict:
    print("\n=== BLOCK 2: Sci-Plex3-Raw ChEMBL Chemical-Identity Sensitivity ===", flush=True)
    man = pd.read_csv(OUT / "sciplex3_raw_drug_manifest.csv")
    ret = man[man["status"] == "retained"].copy()
    ret["chembl_clean"] = ret["chembl_id"].fillna("").astype(str).str.strip()
    has_chembl = ret["chembl_clean"] != ""
    n_ret = len(ret)
    n_with_chembl = int(has_chembl.sum())
    n_unmapped = int((~has_chembl).sum())

    # Union-find over semicolon-split ChEMBL tokens so any shared token merges chemical entities!
    tok_to_rows: dict[str, list[int]] = {}
    for pos_i, cid_str in enumerate(ret["chembl_clean"].tolist()):
        if not cid_str:
            continue
        for tok in [t.strip() for t in cid_str.split(";") if t.strip()]:
            tok_to_rows.setdefault(tok, []).append(pos_i)

    parent = list(range(n_ret))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for rlist in tok_to_rows.values():
        for other in rlist[1:]:
            union(rlist[0], other)

    clusters: dict[int, list[int]] = {}
    for pos_i in range(n_ret):
        clusters.setdefault(find(pos_i), []).append(pos_i)

    dup_groups = {}
    ret_reset = ret.reset_index(drop=True)
    for root, members in clusters.items():
        if len(members) > 1:
            cids = sorted({t.strip() for idx_m in members for t in ret_reset.loc[idx_m, "chembl_clean"].split(";") if t.strip()})
            key = ";".join(cids)
            dup_groups[key] = ret_reset.loc[members, ["raw_drug_name", "normalized_name", "chembl_clean", "split"]].to_dict(orient="records")

    n_distinct_chembl_clusters = sum(1 for members in clusters.values() if ret_reset.loc[members[0], "chembl_clean"] != "")
    n_total_clusters = len(clusters)

    # Map each raw_drug_name to its canonical entity cluster ID
    name_to_entity: dict[str, str] = {}
    for root, members in clusters.items():
        cids = sorted({t.strip() for idx_m in members for t in ret_reset.loc[idx_m, "chembl_clean"].split(";") if t.strip()})
        ent_id = f"CHEMBL:{';'.join(cids)}" if cids else f"NAME:{ret_reset.loc[members[0], 'normalized_name']}"
        for idx_m in members:
            name_to_entity[ret_reset.loc[idx_m, "raw_drug_name"]] = ent_id

    # Inspect H5AD obs metadata for duplicate-ChEMBL drugs (catalog_number, pathway, target, smiles, etc.)
    dup_names = {rec["raw_drug_name"] for recs in dup_groups.values() for rec in recs}
    obs_meta_dup = {}
    with h5py.File(R6 / "data/SrivatsanTrapnell2020_sciplex3.h5ad", "r") as f:
        obs_keys = list(f["obs"].keys())
        pert_arr = read_h5_str(f["obs"]["perturbation"])
        interesting_cols = [c for c in obs_keys if any(k in c.lower() for k in ("chembl", "product", "catalog", "smiles", "cas", "target", "pathway", "pubchem", "inchi", "vehicle", "pert"))]
        col_data = {}
        for c in interesting_cols:
            try:
                col_data[c] = read_h5_str(f["obs"][c])
            except Exception:
                pass
        for nm in sorted(dup_names):
            ixs = np.flatnonzero(pert_arr == nm)
            rec = {"n_cells_all_doses": int(len(ixs))}
            for c, arr in col_data.items():
                uvals = sorted(set(arr[ixs].tolist()))
                rec[c] = uvals[:5]
            obs_meta_dup[nm] = rec

    print(f"  Retained={n_ret}, with_ChEMBL={n_with_chembl}, distinct_ChEMBL_clusters={n_distinct_chembl_clusters}, unmapped={n_unmapped}, total_clusters={n_total_clusters}, dup_groups={list(dup_groups.keys())}", flush=True)

    # Load frozen Sci-Plex3-Raw inputs, calls, and 5-seed predictions
    inp = np.load(RAW_STAGE / "sciplex3_raw_inputs.npz", allow_pickle=False)
    y_mat = np.load(RAW_STAGE / "sciplex3_raw_calls.npz", allow_pickle=False)["y"]
    valid = inp["valid"]
    names = inp["names"]
    strata = inp["strata"]
    orig_sel = inp["select_mask"]
    mask_2d = np.broadcast_to(valid[None, :], y_mat.shape)
    f_preds, i_preds = _load_raw_suite_preds("sciplex3_raw", valid)

    # Precompute 5-seed row-level metrics ONCE across all 492 rows
    def build_row_metrics(preds_list, keys):
        acc = {m: {k: np.zeros(len(names), dtype=np.float64) for k in ("brier", "ap", "P@10")} for m in keys}
        for pdict in preds_list:
            rep = evaluate_panel({k: pdict[k] for k in keys}, y_mat, masks=mask_2d, budgets=(10,), check_probability_bounds=True)
            for m in keys:
                for k in ("brier", "ap", "P@10"):
                    acc[m][k] += rep["per_row"][m][k] / len(SEEDS)
        return acc

    f_rows = build_row_metrics(f_preds, F_KEYS)
    i_rows = build_row_metrics(i_preds, I_KEYS)

    def run_variant(tag: str, row_keep: np.ndarray, g_ids: np.ndarray, sel_m: np.ndarray) -> dict:
        idx = np.flatnonzero(row_keep)
        st_sub = strata[idx]
        g_sub = g_ids[idx]
        sm_sub = sel_m[idx]
        sub_f = {m: {k: v[idx] for k, v in d.items()} for m, d in f_rows.items()}
        sub_i = {m: {k: v[idx] for k, v in d.items()} for m, d in i_rows.items()}
        pools = [
            ("F-9", sub_f, F_KEYS),
            ("F-4", sub_f, ["O", "M", "N", "B"]),
            ("F-2", sub_f, ["O", "B"]),
            ("I-5", sub_i, I_KEYS),
            ("I-4", sub_i, ["RidgeGlobal", "KernelRet", "BCEMLP", "PosWtMLP"]),
        ]
        out_p = {}
        for pname, rdict, cands in pools:
            aud = isolated_selection_audit(
                rdict, group_ids=g_sub, select_mask=sm_sub, candidate_models=cands,
                budget_k=10, strata=st_sub, n_boot=50000, seed=LOCKED_SEED, alpha=0.05,
            )
            aud6 = isolated_selection_audit(
                rdict, group_ids=g_sub, select_mask=sm_sub, candidate_models=cands,
                budget_k=10, strata=st_sub, n_boot=50000, seed=LOCKED_SEED, alpha=0.05 / 6.0,
            )
            out_p[pname] = {
                "selected_by_brier": aud.selected_by_brier,
                "selected_by_ap": aud.selected_by_ap,
                "selected_by_pk": aud.selected_by_pk,
                "extra_hits_pk_vs_brier": aud.extra_hits_pk_vs_brier,
                "ci95_pk_vs_brier": list(aud.ci_pk_vs_brier),
                "ci_bonf6_pk_vs_brier": list(aud6.ci_pk_vs_brier),
                "delta_brier_pk_vs_brier": aud.delta_brier_pk_vs_brier,
                "ci95_delta_brier": list(aud.ci_delta_brier),
                "jointly_supported_reversal_on_E": aud.jointly_supported_reversal_on_E,
            }
        w_full = _equal_strata_weights(len(idx), st_sub)
        tr = {}
        for tname, mp, mb in [("Attention_vs_RowBS", "N", "R"), ("DirectMLP_vs_Operator", "B", "O")]:
            dh = 10.0 * (sub_f[mp]["P@10"] - sub_f[mb]["P@10"])
            db = sub_f[mp]["brier"] - sub_f[mb]["brier"]
            tr[tname] = {
                "extra_hits_at_10": float(np.dot(w_full, dh)),
                "ci95_extra_hits": list(_paired_group_bootstrap_ci(dh, g_sub, st_sub, n_boot=50000, seed=LOCKED_SEED)),
                "delta_brier": float(np.dot(w_full, db)),
            }
        res = {
            "n_rows": int(len(idx)),
            "n_clusters": int(len(np.unique(g_sub))),
            "n_select_clusters": int(len(np.unique(g_sub[sm_sub]))),
            "n_eval_clusters": int(len(np.unique(g_sub[~sm_sub]))),
            "pools_k10": out_p,
            "tahoe_transfers": tr,
        }
        print(
            f"  [{tag}] clusters={res['n_clusters']} ({res['n_select_clusters']}/{res['n_eval_clusters']}) | "
            f"F-9={out_p['F-9']['selected_by_brier']}->{out_p['F-9']['selected_by_pk']} {out_p['F-9']['extra_hits_pk_vs_brier']:+.3f} {np.round(out_p['F-9']['ci95_pk_vs_brier'],3).tolist()} | "
            f"F-4={out_p['F-4']['selected_by_brier']}->{out_p['F-4']['selected_by_pk']} {out_p['F-4']['extra_hits_pk_vs_brier']:+.3f} | "
            f"I-5={out_p['I-5']['selected_by_brier']}->{out_p['I-5']['selected_by_pk']} {out_p['I-5']['extra_hits_pk_vs_brier']:+.3f} {np.round(out_p['I-5']['ci95_pk_vs_brier'],3).tolist()}",
            flush=True,
        )
        return res

    # Variant 2a: ChEMBL-ID-grouped resplit (union-find over ChEMBL tokens + unmapped names)
    entity_ids = np.array([name_to_entity[nm] for nm in names], dtype=object)
    uniq_ent = sorted(set(entity_ids.tolist()), key=lambda x: hashlib.sha256(f"Paper08-R6-RAW-CHEMBL|{x}".encode()).hexdigest())
    sel_ent = set(uniq_ent[: len(uniq_ent) // 2])
    sel_chembl = np.array([e in sel_ent for e in entity_ids], dtype=bool)
    res_grouped = run_variant("chembl_grouped_resplit", np.ones(len(names), dtype=bool), entity_ids, sel_chembl)

    # Variant 2b: Strict exclusion of ALL duplicate-ChEMBL entries (original split preserved)
    keep_160 = np.array([nm not in dup_names for nm in names], dtype=bool)
    res_excl4 = run_variant("strict_exclude_4_duplicate_chembl", keep_160, names, orig_sel)

    # Variant 2c: Exclude ONLY the cross-split Ruxolitinib pair (original split preserved)
    rux_names = {r["raw_drug_name"] for r in dup_groups.get("CHEMBL1789941", [])}
    keep_162 = np.array([nm not in rux_names for nm in names], dtype=bool)
    res_excl_rux = run_variant("exclude_cross_split_ruxolitinib_pair", keep_162, names, orig_sel)

    return {
        "retained_drug_entries": n_ret,
        "entries_with_chembl_id": n_with_chembl,
        "distinct_chembl_clusters": n_distinct_chembl_clusters,
        "entries_without_chembl_id": n_unmapped,
        "independent_chembl_plus_unmapped_clusters": n_total_clusters,
        "duplicate_chembl_groups": dup_groups,
        "h5ad_obs_metadata_for_duplicates": obs_meta_dup,
        "sensitivity_variants": {
            "chembl_grouped_resplit_162": res_grouped,
            "strict_exclude_4_duplicate_chembl_160": res_excl4,
            "exclude_cross_split_ruxolitinib_pair_162": res_excl_rux,
        },
    }


# =====================================================================
# BLOCK 3: Matched Preprocessing Ablation on Norman19-Raw
# =====================================================================
def run_block3_matched_norman19_ablation() -> dict:
    print("\n=== BLOCK 3: Matched Preprocessing Ablation on Norman19-Raw ===", flush=True)
    inp_raw = np.load(RAW_STAGE / "norman19_raw_inputs.npz", allow_pickle=False)
    y_raw = np.load(RAW_STAGE / "norman19_raw_calls.npz", allow_pickle=False)["y"]
    inp_pb = np.load(EXT_STAGE / "norman19_inputs.npz", allow_pickle=False)

    names = inp_raw["names"].tolist()
    group_ids = inp_raw["group_ids"]
    select_mask = inp_raw["select_mask"]
    valid_raw = inp_raw["valid"]           # 5,802 on 6,020-gene A.npz axis
    valid_pb = inp_pb["valid"]             # 1,538 on 6,020-gene A.npz axis
    valid_inter = valid_raw & valid_pb     # exact intersection on A.npz axis
    sub_in_raw = valid_inter[valid_raw]    # boolean selector inside the 5,802 raw matched genes
    print(f"  Raw valid={int(valid_raw.sum())}, PB valid={int(valid_pb.sum())}, Intersection={int(valid_inter.sum())}", flush=True)

    # Identify PerturBench's 5,575 genes inside NormanWeissman2019_filtered.h5ad (33,694 genes)
    with h5py.File(BASE / "data/perturbench/norman19_processed.h5ad", "r") as f_pb:
        var_g = f_pb["var"]
        idx_key = var_g.attrs.get("_index", "_index")
        if isinstance(idx_key, (bytes, np.bytes_)):
            idx_key = idx_key.decode("utf-8")
        if idx_key not in var_g:
            idx_key = next(k for k in var_g.keys() if k in ("gene_name", "gene_symbol", "_index", "index", "var_names"))
        pb_var_idx = read_h5_str(var_g[idx_key])
        pb_set_upper = {s.upper() for s in pb_var_idx.tolist()}
        for alt_k in ("gene_name", "gene_symbol", "gene_id", "ensembl_id"):
            if alt_k in var_g:
                pb_set_upper |= {s.upper() for s in read_h5_str(var_g[alt_k]).tolist()}
        pb_n_vars = len(pb_var_idx)

    raw_idx_5802 = inp_raw["raw_index"]
    raw_idx_sub = raw_idx_5802[sub_in_raw]

    with h5py.File(R6 / "data/NormanWeissman2019_filtered.h5ad", "r") as f:
        pert = read_h5_str(f["obs"]["perturbation"])
        nperts = read_h5_str(f["obs"]["nperts"])
        is_ctrl = (pert == "control") | (nperts == "0")
        is_elig = (nperts == "1") & np.isin(pert, names)
        keep = is_ctrl | is_elig
        raw_var_idx = read_h5_str(f["var"]["_index"])
        raw_var_gn = read_h5_str(f["var"]["gene_name"]) if "gene_name" in f["var"] else raw_var_idx
        pb_panel_col_mask = np.array(
            [(a.upper() in pb_set_upper) or (b.upper() in pb_set_upper) for a, b in zip(raw_var_idx, raw_var_gn)],
            dtype=bool,
        )
        n_pb_cols_matched = int(pb_panel_col_mask.sum())
        print(f"  PerturBench panel vars={pb_n_vars}, matched columns in raw 33,694 matrix={n_pb_cols_matched}", flush=True)

        # Load full-library log1p(CP10k) on the 5,802 matched genes
        x_lg_full, lib_full = load_full_lib_and_matched_log1p(f, keep, raw_idx_5802)
        pert_k = pert[keep]
        ctrl_k_raw = is_ctrl[keep]

        # Also compute 5,289-gene raw-matched PerturBench subset library denominator on the EXACT SAME kept cells!
        x_grp = f["X"]
        enc = x_grp.attrs.get("encoding-type", "csr_matrix")
        if isinstance(enc, (bytes, np.bytes_)):
            enc = enc.decode("utf-8")
        shp = tuple(int(v) for v in x_grp.attrs["shape"])
        keep_idx = np.flatnonzero(keep)
        if enc == "csr_matrix":
            indptr = x_grp["indptr"][:]
            sub_lib = np.zeros(len(keep_idx), dtype=np.float64)
            sub_col_lut = np.full(shp[1], -1, dtype=np.int64)
            sub_col_lut[raw_idx_sub] = np.arange(len(raw_idx_sub), dtype=np.int64)
            rows_d, cols_d, vals_d = [], [], []
            for r_out, r_orig in enumerate(keep_idx):
                s0, s1 = int(indptr[r_orig]), int(indptr[r_orig + 1])
                if s1 == s0:
                    continue
                ci = x_grp["indices"][s0:s1]
                da = x_grp["data"][s0:s1].astype(np.float64)
                sub_lib[r_out] = float(da[pb_panel_col_mask[ci]].sum())
                jj = sub_col_lut[ci]
                hit = jj >= 0
                if np.any(hit):
                    n_h = int(hit.sum())
                    rows_d.append(np.full(n_h, r_out, dtype=np.int64))
                    cols_d.append(jj[hit])
                    vals_d.append(da[hit])
            x_raw_sub = sparse.csr_matrix(
                (np.concatenate(vals_d), (np.concatenate(rows_d), np.concatenate(cols_d))),
                shape=(len(keep_idx), len(raw_idx_sub)),
            )
        else:
            # CSC path
            indptr = x_grp["indptr"][:]
            idx_ds, dat_ds = x_grp["indices"], x_grp["data"]
            keep_pos = np.full(shp[0], -1, dtype=np.int64)
            keep_pos[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
            sub_lib = np.zeros(len(keep_idx), dtype=np.float64)
            sub_col_map = {int(c): j for j, c in enumerate(raw_idx_sub)}
            cols_rows, cols_j, cols_v = [], [], []
            for c_id in np.flatnonzero(pb_panel_col_mask | np.isin(np.arange(shp[1]), raw_idx_sub)):
                s0, s1 = int(indptr[c_id]), int(indptr[c_id + 1])
                if s1 == s0:
                    continue
                ri = idx_ds[s0:s1]
                kp = keep_pos[ri]
                m = kp >= 0
                if not np.any(m):
                    continue
                kp_m = kp[m]
                dv = dat_ds[s0:s1][m].astype(np.float64)
                if pb_panel_col_mask[c_id]:
                    np.add.at(sub_lib, kp_m, dv)
                j = sub_col_map.get(int(c_id))
                if j is not None:
                    cols_rows.append(kp_m)
                    cols_j.append(np.full(len(kp_m), j, dtype=np.int64))
                    cols_v.append(dv)
            x_raw_sub = sparse.csr_matrix(
                (np.concatenate(cols_v), (np.concatenate(cols_rows), np.concatenate(cols_j))),
                shape=(len(keep_idx), len(raw_idx_sub)),
            )

    # Normalize x_raw_sub by sub_lib -> log1p(CP10k_sublib)
    x_lg_sublib = x_raw_sub.copy()
    nz_rows = np.repeat(np.arange(x_lg_sublib.shape[0]), np.diff(x_lg_sublib.indptr))
    x_lg_sublib.data = np.log1p(10000.0 * x_lg_sublib.data / np.maximum(sub_lib[nz_rows], 1.0))

    # Compute Condition C (full-lib MWU on 1,486 subset, BH over 1,486) and Condition D (sub-lib MWU on 1,486, BH over 1,486)
    c_idx_full = np.flatnonzero(ctrl_k_raw & (lib_full > 0))
    c_idx_sub = np.flatnonzero(ctrl_k_raw & (sub_lib > 0))
    mwu_full_sub = encode_mwu(x_lg_full[:, sub_in_raw].tocsr(), c_idx_full)
    mwu_sublib = encode_mwu(x_lg_sublib, c_idx_sub)

    y_cond_C = np.zeros_like(y_raw, dtype=bool)
    y_cond_D = np.zeros_like(y_raw, dtype=bool)
    for i, nm in enumerate(names):
        t_f = np.flatnonzero((pert_k == nm) & (~ctrl_k_raw) & (lib_full > 0))
        t_s = np.flatnonzero((pert_k == nm) & (~ctrl_k_raw) & (sub_lib > 0))
        y_cond_C[i, valid_inter] = bh_adjust(mwu_full_sub(t_f)) < 0.05
        y_cond_D[i, valid_inter] = bh_adjust(mwu_sublib(t_s)) < 0.05

    f_preds, i_preds = _load_raw_suite_preds("norman19_raw", valid_raw)
    # Note: for H and F in Suite F, keep the EXACT frozen predictions (already using valid_raw row mean!)
    # Evaluating the EXACT SAME frozen prediction arrays on different masks/calls isolates preprocessing 100%!

    def eval_condition(cname: str, y_c: np.ndarray, eval_mask_1d: np.ndarray) -> dict:
        m2d = np.broadcast_to(eval_mask_1d[None, :], y_c.shape)
        f_rows = {m: {k: np.zeros(len(names)) for k in ("brier", "ap", "P@10")} for m in F_KEYS}
        i_rows = {m: {k: np.zeros(len(names)) for k in ("brier", "ap", "P@10")} for m in I_KEYS}
        for pf in f_preds:
            rep = evaluate_panel({k: pf[k] for k in F_KEYS}, y_c, masks=m2d, budgets=(10,), check_probability_bounds=True)
            for m in F_KEYS:
                for k in ("brier", "ap", "P@10"):
                    f_rows[m][k] += rep["per_row"][m][k] / len(SEEDS)
        for pi in i_preds:
            rep = evaluate_panel({k: pi[k] for k in I_KEYS}, y_c, masks=m2d, budgets=(10,), check_probability_bounds=True)
            for m in I_KEYS:
                for k in ("brier", "ap", "P@10"):
                    i_rows[m][k] += rep["per_row"][m][k] / len(SEEDS)

        pools = {}
        for pname, rdict, cands in [("F-9", f_rows, F_KEYS), ("F-4", f_rows, ["O", "M", "N", "B"]), ("I-5", i_rows, I_KEYS)]:
            aud = isolated_selection_audit(
                rdict, group_ids=group_ids, select_mask=select_mask, candidate_models=cands,
                budget_k=10, strata=None, n_boot=50000, seed=LOCKED_SEED, alpha=0.05,
            )
            pools[pname] = {
                "selected_by_brier": aud.selected_by_brier,
                "selected_by_ap": aud.selected_by_ap,
                "selected_by_pk": aud.selected_by_pk,
                "extra_hits_pk_vs_brier": aud.extra_hits_pk_vs_brier,
                "ci95_pk_vs_brier": list(aud.ci_pk_vs_brier),
                "delta_brier_pk_vs_brier": aud.delta_brier_pk_vs_brier,
                "ci95_delta_brier": list(aud.ci_delta_brier),
                "jointly_supported_reversal_on_E": aud.jointly_supported_reversal_on_E,
            }
        tr = {}
        for tname, mp, mb in [("Attention_vs_RowBS", "N", "R"), ("DirectMLP_vs_Operator", "B", "O")]:
            dh = 10.0 * (f_rows[mp]["P@10"] - f_rows[mb]["P@10"])
            db = f_rows[mp]["brier"] - f_rows[mb]["brier"]
            tr[tname] = {
                "extra_hits_at_10": float(np.mean(dh)),
                "ci95_extra_hits": list(_paired_group_bootstrap_ci(dh, group_ids, None, n_boot=50000, seed=LOCKED_SEED)),
                "delta_brier": float(np.mean(db)),
            }
        pos_pct = float(100.0 * y_c[:, eval_mask_1d].mean())
        med_k = float(np.median(y_c[:, eval_mask_1d].sum(axis=1)))
        empty_r = int((y_c[:, eval_mask_1d].sum(axis=1) == 0).sum())
        res = {
            "G_eval": int(eval_mask_1d.sum()),
            "pos_rate_pct": pos_pct,
            "median_K": med_k,
            "empty_rows": empty_r,
            "pools_k10": pools,
            "tahoe_transfers_full101": tr,
        }
        print(
            f"  [{cname}] G={res['G_eval']}, pos={pos_pct:.2f}%, medK={med_k:.1f} | "
            f"F-9={pools['F-9']['selected_by_brier']}->{pools['F-9']['selected_by_pk']} {pools['F-9']['extra_hits_pk_vs_brier']:+.3f} | "
            f"I-5={pools['I-5']['selected_by_brier']}->{pools['I-5']['selected_by_pk']} {pools['I-5']['extra_hits_pk_vs_brier']:+.3f} | "
            f"Tr(N-R)={tr['Attention_vs_RowBS']['extra_hits_at_10']:+.3f}, Tr(B-O)={tr['DirectMLP_vs_Operator']['extra_hits_at_10']:+.3f}",
            flush=True,
        )
        return res

    return {
        "fixed_design": {
            "n_perturbations": len(names),
            "n_controls": int(len(c_idx_full)),
            "n_select": int(select_mask.sum()),
            "n_eval": int((~select_mask).sum()),
            "perturbench_panel_vars": pb_n_vars,
            "perturbench_panel_matched_in_raw": n_pb_cols_matched,
            "eval_gene_intersection": int(valid_inter.sum()),
        },
        "A_raw_full_5802": eval_condition("A_raw_full_5802", y_raw, valid_raw),
        "B_subset_mask_only_raw_calls": eval_condition("B_subset_mask_only_raw_calls", y_raw, valid_inter),
        "C_subset_bh_full_lib": eval_condition("C_subset_bh_full_lib", y_cond_C, valid_inter),
        "D_subset_bh_subset_lib": eval_condition("D_subset_bh_subset_lib", y_cond_D, valid_inter),
    }


# =====================================================================
# BLOCK 4: 5-Seed Sci-Plex3-Raw Context & Permutation Diagnostic (incl. R)
# =====================================================================
def run_block4_sciplex3_5seed_permutation() -> dict:
    print("\n=== BLOCK 4: 5-Seed Sci-Plex3-Raw Context & Permutation Diagnostic (Incl. Row BS) ===", flush=True)
    inp = np.load(RAW_STAGE / "sciplex3_raw_inputs.npz", allow_pickle=False)
    y_mat = np.load(RAW_STAGE / "sciplex3_raw_calls.npz", allow_pickle=False)["y"]
    valid = inp["valid"]
    strata = inp["strata"]
    select_mask = inp["select_mask"]
    eval_idx = np.flatnonzero(~select_mask)
    lines = sorted(set(strata.tolist()))
    f_preds, i_preds = _load_raw_suite_preds("sciplex3_raw", valid)

    # Distinct top-20 rankings per cell line across all 5 seeds
    distinct_5s = {}
    for m_list, preds in [(F_KEYS, f_preds), (I_KEYS, i_preds)]:
        for m in m_list:
            per_sd = {}
            for sd, pdict in zip(SEEDS, preds):
                per_sd[str(sd)] = {
                    ln: len({tuple(np.argsort(-pdict[m][i, valid], kind="mergesort")[:20].tolist()) for i in np.flatnonzero(strata == ln)})
                    for ln in lines
                }
            all_vals = [v for d in per_sd.values() for v in d.values()]
            distinct_5s[m] = {"per_seed": per_sd, "min_across_seeds_lines": int(min(all_vals)), "max_across_seeds_lines": int(max(all_vals))}

    # Fast precomputed tie-aware P@10 matrix: for each model & seed, for each (pred_row, label_row) within same line
    # Actually we only need 200 permutations across 82 rows per line x 3 lines = 49,200 fast evaluations -> use rank-top10 vectorization!
    def eval_perm_for_model(m_name: str, seed_mats: list[np.ndarray]) -> dict:
        # Precompute per-seed, per-line (82x82) P@10 matrix? 82x82=6,724 pairs per line x 3 = 20,172 -> faster than 200*246=49,200 AND exact!
        per_seed_obs = []
        per_seed_perm_mean = []
        per_seed_lift_pp = []
        per_seed_pval = []
        # Also store 200-draw coupled 5-seed ensemble permutation draws
        ens_perm_draws = np.zeros(200, dtype=np.float64)
        for s_i, (sd, sp) in enumerate(zip(SEEDS, seed_mats)):
            # Precompute top-10 exact hit matrix for each line using sorted thresholds
            line_mat = {}
            obs_lines = []
            for ln in lines:
                ix_e = np.flatnonzero((~select_mask) & (strata == ln))
                n_e = len(ix_e)
                y_sub = y_mat[ix_e][:, valid]  # (82, 5793) bool
                mat = np.empty((n_e, n_e), dtype=np.float64)
                for a_i, ri in enumerate(ix_e):
                    pv = sp[ri, valid]
                    allp = np.sort(pv)
                    thr = allp[-10]
                    gt_mask = pv > thr
                    eq_mask = pv == thr
                    a1 = int(gt_mask.sum())
                    n_eq = int(eq_mask.sum())
                    w_eq = (10 - a1) / float(n_eq)
                    # Vectorized across ALL 82 label rows at once!
                    hits = y_sub[:, gt_mask].sum(axis=1) + w_eq * y_sub[:, eq_mask].sum(axis=1)
                    mat[a_i] = hits / 10.0
                line_mat[ln] = mat
                obs_lines.append(float(np.mean(np.diag(mat))))
            obs_sd = float(np.mean(obs_lines))
            rng_p = np.random.default_rng(2026121602)  # exact coupled permutation draws across seeds
            draws = np.zeros(200, dtype=np.float64)
            for d_i in range(200):
                tot = 0.0
                for ln in lines:
                    mat = line_mat[ln]
                    n_e = mat.shape[0]
                    shuf = rng_p.permutation(n_e)
                    tot += float(np.mean(mat[shuf, np.arange(n_e)]))
                draws[d_i] = tot / len(lines)
            ens_perm_draws += draws / len(SEEDS)
            per_seed_obs.append(obs_sd)
            per_seed_perm_mean.append(float(draws.mean()))
            per_seed_lift_pp.append(float(100.0 * (obs_sd - draws.mean())))
            per_seed_pval.append(float((np.sum(draws >= obs_sd - 1e-12) + 1) / 201.0))

        obs_5s = float(np.mean(per_seed_obs))
        perm_5s = float(ens_perm_draws.mean())
        lift_5s = float(100.0 * (obs_5s - perm_5s))
        pval_5s = float((np.sum(ens_perm_draws >= obs_5s - 1e-12) + 1) / 201.0)
        print(
            f"  [5s-Perm {m_name:12s}] obs={obs_5s*100:.2f}%, perm={perm_5s*100:.2f}%, lift={lift_5s:+.2f} pp (seeds {min(per_seed_lift_pp):+.2f}..{max(per_seed_lift_pp):+.2f}), p={pval_5s:.3f}",
            flush=True,
        )
        return {
            "observed_P10_E_5seed": obs_5s,
            "permuted_P10_mean_5seed": perm_5s,
            "drug_specific_lift_pp_5seed": lift_5s,
            "perm_pvalue_5seed": pval_5s,
            "per_seed_lift_pp": {str(sd): v for sd, v in zip(SEEDS, per_seed_lift_pp)},
            "per_seed_obs_P10": {str(sd): v for sd, v in zip(SEEDS, per_seed_obs)},
        }

    perm_models = [
        ("N", [d["N"] for d in f_preds]),
        ("R", [d["R"] for d in f_preds]),
        ("O", [d["O"] for d in f_preds]),
        ("H", [d["H"] for d in f_preds]),
        ("B", [d["B"] for d in f_preds]),
        ("M", [d["M"] for d in f_preds]),
        ("RidgeGlobal", [d["RidgeGlobal"] for d in i_preds]),
        ("KernelRet", [d["KernelRet"] for d in i_preds]),
        ("BCEMLP", [d["BCEMLP"] for d in i_preds]),
        ("PosWtMLP", [d["PosWtMLP"] for d in i_preds]),
    ]
    perm_5s = {mn: eval_perm_for_model(mn, mats) for mn, mats in perm_models}
    return {
        "distinct_top20_rankings_per_line_5seed": distinct_5s,
        "within_line_drug_permutation_5seed_200draws": perm_5s,
    }


# =====================================================================
# BLOCK 5: Symmetric Calibrate-All-on-S + Complete AP / Top-10 Jaccard
# =====================================================================
def _eval_raw_study_symmetric_calibration(label: str) -> dict:
    print(f"\n  --- Block 5 ({label}): Symmetric Calibrate-All + AP/Jaccard ---", flush=True)
    inp = np.load(RAW_STAGE / f"{label}_inputs.npz", allow_pickle=False)
    y_mat = np.load(RAW_STAGE / f"{label}_calls.npz", allow_pickle=False)["y"]
    valid = inp["valid"]
    group_ids = inp["group_ids"]
    select_mask = inp["select_mask"]
    strata = inp["strata"] if len(set(inp["strata"].tolist())) > 1 else None
    n_eff = inp["n"].astype(np.float64)
    logn = np.log(np.maximum(n_eff, 1.0) / 99.00990099)
    mask_2d = np.broadcast_to(valid[None, :], y_mat.shape)
    sel_idx = np.flatnonzero(select_mask)
    eval_idx = np.flatnonzero(~select_mask)
    w_s = _equal_strata_weights(len(sel_idx), None if strata is None else strata[sel_idx])
    w_e = _equal_strata_weights(len(eval_idx), None if strata is None else strata[eval_idx])
    g_e = group_ids[eval_idx]
    st_e = None if strata is None else strata[eval_idx]

    f_preds, i_preds = _load_raw_suite_preds(label, valid)

    def run_suite_cal(preds_list, keys):
        # Compute raw + platt2_S + logit_logn3_S metrics on BOTH S and E for EVERY model in keys!
        modes = ("raw", "platt2_S", "logit_logn3_S")
        res_S = {md: {m: {k: np.zeros(len(sel_idx)) for k in ("brier", "p10", "ap")} for m in keys} for md in modes}
        res_E = {md: {m: {k: np.zeros(len(eval_idx)) for k in ("brier", "p10", "ap")} for m in keys} for md in modes}
        diag = {md: {m: {"max_p10_shift": 0.0, "max_ap_shift": 0.0, "jacc_sum": 0.0, "jacc_min": 1.0, "n_rows": 0, "tie_bdy_raw": 0, "tie_bdy_cal": 0} for m in keys} for md in ("platt2_S", "logit_logn3_S")}

        for sdict in preds_list:
            for m in keys:
                p_raw = sdict[m]
                bS, p10S, apS, _, _ = _fast_row_brier_p10_ap_top10(p_raw[sel_idx], y_mat[sel_idx], mask_2d[sel_idx])
                bE, p10E, apE, top10_raw, tb_raw = _fast_row_brier_p10_ap_top10(p_raw[eval_idx], y_mat[eval_idx], mask_2d[eval_idx])
                res_S["raw"][m]["brier"] += bS / len(SEEDS)
                res_S["raw"][m]["p10"] += p10S / len(SEEDS)
                res_S["raw"][m]["ap"] += apS / len(SEEDS)
                res_E["raw"][m]["brier"] += bE / len(SEEDS)
                res_E["raw"][m]["p10"] += p10E / len(SEEDS)
                res_E["raw"][m]["ap"] += apE / len(SEEDS)

                for cname, use_ln in [("platt2_S", False), ("logit_logn3_S", True)]:
                    coef = fit_monotone_calibrator_on_S(p_raw[sel_idx], logn[sel_idx], y_mat[sel_idx], mask_2d[sel_idx], use_ln)
                    p_cal_S = apply_calibrator(p_raw[sel_idx], logn[sel_idx], coef)
                    p_cal_E = apply_calibrator(p_raw[eval_idx], logn[eval_idx], coef)
                    cbS, cp10S, capS, _, _ = _fast_row_brier_p10_ap_top10(p_cal_S, y_mat[sel_idx], mask_2d[sel_idx])
                    cbE, cp10E, capE, top10_cal, tb_cal = _fast_row_brier_p10_ap_top10(p_cal_E, y_mat[eval_idx], mask_2d[eval_idx])
                    res_S[cname][m]["brier"] += cbS / len(SEEDS)
                    res_S[cname][m]["p10"] += cp10S / len(SEEDS)
                    res_S[cname][m]["ap"] += capS / len(SEEDS)
                    res_E[cname][m]["brier"] += cbE / len(SEEDS)
                    res_E[cname][m]["p10"] += cp10E / len(SEEDS)
                    res_E[cname][m]["ap"] += capE / len(SEEDS)
                    d = diag[cname][m]
                    d["max_p10_shift"] = max(d["max_p10_shift"], float(np.max(np.abs(cp10E - p10E))))
                    d["max_ap_shift"] = max(d["max_ap_shift"], float(np.max(np.abs(capE - apE))))
                    d["tie_bdy_raw"] += tb_raw
                    d["tie_bdy_cal"] += tb_cal
                    for s_r, s_c in zip(top10_raw, top10_cal):
                        jac = len(s_r & s_c) / float(len(s_r | s_c))
                        d["jacc_sum"] += jac
                        d["jacc_min"] = min(d["jacc_min"], jac)
                        d["n_rows"] += 1
        return res_S, res_E, diag

    fS, fE, fDiag = run_suite_cal(f_preds, F_KEYS)
    iS, iE, iDiag = run_suite_cal(i_preds, I_KEYS)

    pools_out = {}
    for pname, rS, rE, dG, cands in [
        ("F-9", fS, fE, fDiag, F_KEYS),
        ("F-4", fS, fE, fDiag, ["O", "M", "N", "B"]),
        ("I-5", iS, iE, iDiag, I_KEYS),
    ]:
        m_brier_raw = min(cands, key=lambda m: float(np.dot(w_s, rS["raw"][m]["brier"])))
        m_p10_raw = max(cands, key=lambda m: float(np.dot(w_s, rS["raw"][m]["p10"])))
        p_res = {"raw_brier_winner_S": m_brier_raw, "raw_p10_winner_S": m_p10_raw, "calibrators": {}}
        for cname in ("platt2_S", "logit_logn3_S"):
            # Symmetric: pick best calibrated Brier on S across ALL candidates
            sel_cal_brier_by_m = {m: float(np.dot(w_s, rS[cname][m]["brier"])) for m in cands}
            eval_cal_brier_by_m = {m: float(np.dot(w_e, rE[cname][m]["brier"])) for m in cands}
            m_brier_cal = min(cands, key=lambda m: sel_cal_brier_by_m[m])

            # Compare Procedure A (Select by P@10 -> calibrate m_p10_raw) vs Procedure B (Calibrate all -> select by Brier m_brier_cal)
            diff_hits_A_vs_B = 10.0 * (rE[cname][m_p10_raw]["p10"] - rE[cname][m_brier_cal]["p10"])
            diff_brier_A_vs_B = rE[cname][m_p10_raw]["brier"] - rE[cname][m_brier_cal]["brier"]
            ci_hits_AB = _paired_group_bootstrap_ci(diff_hits_A_vs_B, g_e, st_e, n_boot=20000, seed=LOCKED_SEED)
            ci_brier_AB = _paired_group_bootstrap_ci(diff_brier_A_vs_B, g_e, st_e, n_boot=20000, seed=LOCKED_SEED)

            # Also compare Procedure B (Calibrate all -> Brier) vs Frozen Raw Brier winner (m_brier_raw)
            diff_hits_B_vs_rawB = 10.0 * (rE[cname][m_brier_cal]["p10"] - rE["raw"][m_brier_raw]["p10"])
            ci_hits_Braw = _paired_group_bootstrap_ci(diff_hits_B_vs_rawB, g_e, st_e, n_boot=20000, seed=LOCKED_SEED)

            # Asymmetric diagnostics for m_p10_raw (with AP and top-10 Jaccard!)
            dm = dG[cname][m_p10_raw]
            diff_b_asym_vs_mB = rE[cname][m_p10_raw]["brier"] - rE["raw"][m_brier_raw]["brier"]
            ci_b_asym_vs_mB = _paired_group_bootstrap_ci(diff_b_asym_vs_mB, g_e, st_e, n_boot=20000, seed=LOCKED_SEED)

            p_res["calibrators"][cname] = {
                "asymmetric_p10_winner_diagnostics": {
                    "target_model": m_p10_raw,
                    "brier_before": float(np.dot(w_e, rE["raw"][m_p10_raw]["brier"])),
                    "brier_after": float(np.dot(w_e, rE[cname][m_p10_raw]["brier"])),
                    "brier_m_brier_raw": float(np.dot(w_e, rE["raw"][m_brier_raw]["brier"])),
                    "delta_brier_vs_m_brier_raw": float(np.dot(w_e, diff_b_asym_vs_mB)),
                    "ci95_vs_m_brier_raw": list(ci_b_asym_vs_mB),
                    "P10_before": float(np.dot(w_e, rE["raw"][m_p10_raw]["p10"])),
                    "P10_after": float(np.dot(w_e, rE[cname][m_p10_raw]["p10"])),
                    "AP_before": float(np.dot(w_e, rE["raw"][m_p10_raw]["ap"])),
                    "AP_after": float(np.dot(w_e, rE[cname][m_p10_raw]["ap"])),
                    "max_row_p10_shift": dm["max_p10_shift"],
                    "max_row_ap_shift": dm["max_ap_shift"],
                    "top10_jaccard_mean": dm["jacc_sum"] / max(dm["n_rows"], 1),
                    "top10_jaccard_min": dm["jacc_min"],
                    "boundary_tied_rows_raw": dm["tie_bdy_raw"],
                    "boundary_tied_rows_cal": dm["tie_bdy_cal"],
                },
                "symmetric_calibrate_all_then_brier_select": {
                    "selected_by_cal_brier_S": m_brier_cal,
                    "matches_p10_winner": (m_brier_cal == m_p10_raw),
                    "sel_cal_brier_by_model": sel_cal_brier_by_m,
                    "eval_cal_brier_by_model": eval_cal_brier_by_m,
                    "extra_hits_p10cal_vs_calAllBrier": float(np.dot(w_e, diff_hits_A_vs_B)),
                    "ci95_extra_hits_p10cal_vs_calAllBrier": list(ci_hits_AB),
                    "delta_brier_p10cal_vs_calAllBrier": float(np.dot(w_e, diff_brier_A_vs_B)),
                    "ci95_delta_brier_p10cal_vs_calAllBrier": list(ci_brier_AB),
                    "extra_hits_calAllBrier_vs_rawBrier": float(np.dot(w_e, diff_hits_B_vs_rawB)),
                    "ci95_extra_hits_calAllBrier_vs_rawBrier": list(ci_hits_Braw),
                },
            }
            sym = p_res["calibrators"][cname]["symmetric_calibrate_all_then_brier_select"]
            asy = p_res["calibrators"][cname]["asymmetric_p10_winner_diagnostics"]
            print(
                f"    [{label} {pname} {cname}] raw(B={m_brier_raw}, P10={m_p10_raw}) -> calAll_Brier={m_brier_cal} | "
                f"Hits(P10cal - CalAllB)={sym['extra_hits_p10cal_vs_calAllBrier']:+.3f} {np.round(sym['ci95_extra_hits_p10cal_vs_calAllBrier'],3).tolist()} | "
                f"dB(P10cal - CalAllB)={sym['delta_brier_p10cal_vs_calAllBrier']*1e3:+.2f}e-3 | "
                f"AP {asy['AP_before']*100:.2f}%->{asy['AP_after']*100:.2f}% (max_dAP={asy['max_row_ap_shift']:.1e}), Jaccard={asy['top10_jaccard_mean']:.4f} (min {asy['top10_jaccard_min']:.4f})",
                flush=True,
            )
        pools_out[pname] = p_res
    return pools_out


def _eval_tahoe_symmetric_calibration() -> dict:
    print("\n  --- Block 5 (Tahoe 50/50): Symmetric Calibrate-All + AP/Jaccard ---", flush=True)
    ix = pd.read_csv(R5 / "r4/study_index.csv")
    coeff = pd.read_csv(R5 / "r4/coefficients.csv", float_precision="round_trip")
    samp = np.load(R5 / "r4/source_sample.npz")
    b0 = float(np.load(R2 / "metadata/A.npz")["default"])

    c_order = sorted(range(379), key=lambda c: hashlib.sha256(f"Tahoe-R6-Split|{c}".encode()).hexdigest())
    sel_comps = set(c_order[:189])

    lines_data = {}
    s_groups_all, s_strata_all = [], []
    e_groups_all, e_strata_all = [], []
    for ln in TAHOE_LINES:
        sub = ix[ix["panel"] == ln].reset_index(drop=True)
        idx = sub["idx"].to_numpy()
        perts = sub["compound"].to_numpy()
        n_vec = sub["n"].to_numpy(dtype=np.float64)
        logn = np.log(n_vec / b0)
        axis = np.load(R4 / "panel" / f"{ln}_ids.npz")["axis"]
        fdr = np.load(R4 / "panel/fdr.npy", mmap_mode="r")[idx][:, axis].copy()
        tested = np.load(R4 / "panel/tested.npy", mmap_mode="r")[idx][:, axis].copy()
        dp = np.load(R4 / "panel/delta_p.npy", mmap_mode="r")[idx][:, axis].copy()
        mask = tested & np.isfinite(fdr) & np.isfinite(dp)
        y_mat = (fdr < 0.05) & mask
        sm = np.array([int(c) in sel_comps for c in perts], dtype=bool)
        lines_data[ln] = {"idx": idx, "perts": perts, "n_vec": n_vec, "logn": logn, "mask": mask, "y_mat": y_mat, "sel_mask": sm}
        s_groups_all.append(perts[sm])
        s_strata_all.append(np.full(int(sm.sum()), ln, dtype=object))
        e_groups_all.append(perts[~sm])
        e_strata_all.append(np.full(int((~sm).sum()), ln, dtype=object))

    s_strata = np.concatenate(s_strata_all)
    e_groups = np.concatenate(e_groups_all)
    e_strata = np.concatenate(e_strata_all)
    w_s = _equal_strata_weights(len(s_strata), s_strata)
    w_e = _equal_strata_weights(len(e_strata), e_strata)
    n_s_tot, n_e_tot = len(s_strata), len(e_strata)

    modes = ("raw", "platt2_S", "logit_logn3_S")
    res_S = {md: {m: {k: np.zeros(n_s_tot) for k in ("brier", "p10", "ap")} for m in F_KEYS} for md in modes}
    res_E = {md: {m: {k: np.zeros(n_e_tot) for k in ("brier", "p10", "ap")} for m in F_KEYS} for md in modes}
    diag = {md: {m: {"max_p10_shift": 0.0, "max_ap_shift": 0.0, "jacc_sum": 0.0, "jacc_min": 1.0, "n_rows": 0, "tie_bdy_raw": 0, "tie_bdy_cal": 0} for m in F_KEYS} for md in ("platt2_S", "logit_logn3_S")}

    for sd in SEEDS:
        ref_c = samp[f"A{sd}ref"]
        cnt_c = samp[f"A{sd}cnt"]
        row_u = coeff[(coeff.seed == sd) & (coeff["head"] == "A") & (coeff.col == "cal_nr") & (coeff.loss == "Brier")].iloc[0]

        line_mats = {}
        s_probs = {m: [] for m in F_KEYS}
        s_logn, s_y, s_mask = [], [], []
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            op_p, ev = structural(np.load(R4 / "panel" / f"{ln}_{sd}.npz"), ld["n_vec"])
            extra = np.load(R5 / "stage/pred" / f"{ln}_{sd}.npz")
            ln_col = ld["logn"][:, None]
            o_m = np.array([op_p[i, ld["mask"][i]].mean() for i in range(len(ld["n_vec"]))], dtype=np.float64)[:, None]
            mats = {
                "O": op_p.astype(np.float64),
                "H": (0.75 * op_p + 0.25 * o_m).astype(np.float64),
                "R": expit(row_u.intercept + row_u.score * ev + row_u.logn * ln_col).clip(1e-7, 1.0 - 1e-7),
                "L": expit(ref_c[0] + ref_c[1] * ev + ref_c[2] * ln_col).clip(1e-7, 1.0 - 1e-7),
                "I": np.broadcast_to(expit(cnt_c[0] + cnt_c[2] * ln_col).clip(1e-7, 1.0 - 1e-7), op_p.shape).copy(),
                "F": np.broadcast_to(o_m.clip(1e-7, 1.0 - 1e-7), op_p.shape).copy(),
                "M": extra["M"].astype(np.float64),
                "N": extra["N"].astype(np.float64),
                "B": extra["B"].astype(np.float64),
            }
            line_mats[ln] = mats
            sm = ld["sel_mask"]
            for m in F_KEYS:
                s_probs[m].append(mats[m][sm])
            s_logn.append(ld["logn"][sm])
            s_y.append(ld["y_mat"][sm])
            s_mask.append(ld["mask"][sm])

        # Fit monotone calibrators strictly on S (equal-line 40k/line = 240k entries) for ALL 9 models!
        coefs = {}
        for m in F_KEYS:
            z_parts, y_parts, ln_parts = [], [], []
            rng_sub = np.random.default_rng(1000 + sd)
            for li in range(len(TAHOE_LINES)):
                pm_l, ym_l, mm_l, lnl = s_probs[m][li], s_y[li], s_mask[li], s_logn[li]
                zf = logit(np.clip(pm_l[mm_l], 1e-7, 1.0 - 1e-7))
                yf = ym_l[mm_l].astype(np.float64)
                lnf = np.broadcast_to(lnl[:, None], pm_l.shape)[mm_l]
                ix_s = rng_sub.choice(len(yf), min(40000, len(yf)), replace=False)
                z_parts.append(zf[ix_s])
                y_parts.append(yf[ix_s])
                ln_parts.append(lnf[ix_s])
            z_all, y_all, ln_all = np.concatenate(z_parts), np.concatenate(y_parts), np.concatenate(ln_parts)
            mu, sd_z = float(z_all.mean()), float(z_all.std()) + 1e-8
            zs = (z_all - mu) / sd_z
            for cname, use_ln in [("platt2_S", False), ("logit_logn3_S", True)]:
                if use_ln:
                    X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs, ln_all]))
                    bounds, x0 = [(None, None), (1e-6, None), (None, None)], np.array([0.0, 1.0, 0.0])
                else:
                    X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs]))
                    bounds, x0 = [(None, None), (1e-6, None)], np.array([0.0, 1.0])
                def _obj(v):
                    lin = np.clip(v @ X, -30.0, 30.0)
                    pr = expit(lin)
                    err = pr - y_all
                    return float(np.mean(err * err)), (X @ (2.0 * err * pr * (1.0 - pr))) / len(y_all)
                opt = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-13})
                v = opt.x.copy()
                v[0] -= mu * v[1] / sd_z
                v[1] /= sd_z
                coefs[(m, cname)] = np.array([v[0], v[1], 0.0 if not use_ln else v[2]], dtype=np.float64)

        # Evaluate raw and calibrated models on BOTH S and E across all 6 lines
        pos_s = pos_e = 0
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            sm = ld["sel_mask"]
            em = ~sm
            ns, ne = int(sm.sum()), int(em.sum())
            yS, mS, lnS = ld["y_mat"][sm], ld["mask"][sm], ld["logn"][sm]
            yE, mE, lnE = ld["y_mat"][em], ld["mask"][em], ld["logn"][em]
            for m in F_KEYS:
                pS_raw, pE_raw = line_mats[ln][m][sm], line_mats[ln][m][em]
                bS, p10S, apS, _, _ = _fast_row_brier_p10_ap_top10(pS_raw, yS, mS)
                bE, p10E, apE, top10_raw, tb_raw = _fast_row_brier_p10_ap_top10(pE_raw, yE, mE)
                res_S["raw"][m]["brier"][pos_s:pos_s+ns] += bS / len(SEEDS)
                res_S["raw"][m]["p10"][pos_s:pos_s+ns] += p10S / len(SEEDS)
                res_S["raw"][m]["ap"][pos_s:pos_s+ns] += apS / len(SEEDS)
                res_E["raw"][m]["brier"][pos_e:pos_e+ne] += bE / len(SEEDS)
                res_E["raw"][m]["p10"][pos_e:pos_e+ne] += p10E / len(SEEDS)
                res_E["raw"][m]["ap"][pos_e:pos_e+ne] += apE / len(SEEDS)
                for cname in ("platt2_S", "logit_logn3_S"):
                    pS_cal = apply_calibrator(pS_raw, lnS, coefs[(m, cname)])
                    pE_cal = apply_calibrator(pE_raw, lnE, coefs[(m, cname)])
                    cbS, cp10S, capS, _, _ = _fast_row_brier_p10_ap_top10(pS_cal, yS, mS)
                    cbE, cp10E, capE, top10_cal, tb_cal = _fast_row_brier_p10_ap_top10(pE_cal, yE, mE)
                    res_S[cname][m]["brier"][pos_s:pos_s+ns] += cbS / len(SEEDS)
                    res_S[cname][m]["p10"][pos_s:pos_s+ns] += cp10S / len(SEEDS)
                    res_S[cname][m]["ap"][pos_s:pos_s+ns] += capS / len(SEEDS)
                    res_E[cname][m]["brier"][pos_e:pos_e+ne] += cbE / len(SEEDS)
                    res_E[cname][m]["p10"][pos_e:pos_e+ne] += cp10E / len(SEEDS)
                    res_E[cname][m]["ap"][pos_e:pos_e+ne] += capE / len(SEEDS)
                    d = diag[cname][m]
                    d["max_p10_shift"] = max(d["max_p10_shift"], float(np.max(np.abs(cp10E - p10E))))
                    d["max_ap_shift"] = max(d["max_ap_shift"], float(np.max(np.abs(capE - apE))))
                    d["tie_bdy_raw"] += tb_raw
                    d["tie_bdy_cal"] += tb_cal
                    for s_r, s_c in zip(top10_raw, top10_cal):
                        jac = len(s_r & s_c) / float(len(s_r | s_c))
                        d["jacc_sum"] += jac
                        d["jacc_min"] = min(d["jacc_min"], jac)
                        d["n_rows"] += 1
            pos_s += ns
            pos_e += ne
        print(f"    Tahoe seed {sd} calibrated across all 9 models", flush=True)

    out_t = {}
    for pname, cands in [("F-9", F_KEYS), ("F-2", ["O", "B"])]:
        m_brier_raw = min(cands, key=lambda m: float(np.dot(w_s, res_S["raw"][m]["brier"])))
        m_p10_raw = max(cands, key=lambda m: float(np.dot(w_s, res_S["raw"][m]["p10"])))
        p_res = {"raw_brier_winner_S": m_brier_raw, "raw_p10_winner_S": m_p10_raw, "calibrators": {}}
        for cname in ("platt2_S", "logit_logn3_S"):
            sel_cal_brier_by_m = {m: float(np.dot(w_s, res_S[cname][m]["brier"])) for m in cands}
            eval_cal_brier_by_m = {m: float(np.dot(w_e, res_E[cname][m]["brier"])) for m in cands}
            m_brier_cal = min(cands, key=lambda m: sel_cal_brier_by_m[m])

            diff_hits_AB = 10.0 * (res_E[cname][m_p10_raw]["p10"] - res_E[cname][m_brier_cal]["p10"])
            diff_brier_AB = res_E[cname][m_p10_raw]["brier"] - res_E[cname][m_brier_cal]["brier"]
            ci_hits_AB = _paired_group_bootstrap_ci(diff_hits_AB, e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)
            ci_brier_AB = _paired_group_bootstrap_ci(diff_brier_AB, e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)
            diff_hits_Braw = 10.0 * (res_E[cname][m_brier_cal]["p10"] - res_E["raw"][m_brier_raw]["p10"])
            ci_hits_Braw = _paired_group_bootstrap_ci(diff_hits_Braw, e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)

            dm = diag[cname][m_p10_raw]
            diff_b_asym_vs_mB = res_E[cname][m_p10_raw]["brier"] - res_E["raw"][m_brier_raw]["brier"]
            ci_b_asym_vs_mB = _paired_group_bootstrap_ci(diff_b_asym_vs_mB, e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)

            p_res["calibrators"][cname] = {
                "asymmetric_p10_winner_diagnostics": {
                    "target_model": m_p10_raw,
                    "brier_before": float(np.dot(w_e, res_E["raw"][m_p10_raw]["brier"])),
                    "brier_after": float(np.dot(w_e, res_E[cname][m_p10_raw]["brier"])),
                    "brier_m_brier_raw": float(np.dot(w_e, res_E["raw"][m_brier_raw]["brier"])),
                    "delta_brier_vs_m_brier_raw": float(np.dot(w_e, diff_b_asym_vs_mB)),
                    "ci95_vs_m_brier_raw": list(ci_b_asym_vs_mB),
                    "P10_before": float(np.dot(w_e, res_E["raw"][m_p10_raw]["p10"])),
                    "P10_after": float(np.dot(w_e, res_E[cname][m_p10_raw]["p10"])),
                    "AP_before": float(np.dot(w_e, res_E["raw"][m_p10_raw]["ap"])),
                    "AP_after": float(np.dot(w_e, res_E[cname][m_p10_raw]["ap"])),
                    "max_row_p10_shift": dm["max_p10_shift"],
                    "max_row_ap_shift": dm["max_ap_shift"],
                    "top10_jaccard_mean": dm["jacc_sum"] / max(dm["n_rows"], 1),
                    "top10_jaccard_min": dm["jacc_min"],
                    "boundary_tied_rows_raw": dm["tie_bdy_raw"],
                    "boundary_tied_rows_cal": dm["tie_bdy_cal"],
                },
                "symmetric_calibrate_all_then_brier_select": {
                    "selected_by_cal_brier_S": m_brier_cal,
                    "matches_p10_winner": (m_brier_cal == m_p10_raw),
                    "sel_cal_brier_by_model": sel_cal_brier_by_m,
                    "eval_cal_brier_by_model": eval_cal_brier_by_m,
                    "extra_hits_p10cal_vs_calAllBrier": float(np.dot(w_e, diff_hits_AB)),
                    "ci95_extra_hits_p10cal_vs_calAllBrier": list(ci_hits_AB),
                    "delta_brier_p10cal_vs_calAllBrier": float(np.dot(w_e, diff_brier_AB)),
                    "ci95_delta_brier_p10cal_vs_calAllBrier": list(ci_brier_AB),
                    "extra_hits_calAllBrier_vs_rawBrier": float(np.dot(w_e, diff_hits_Braw)),
                    "ci95_extra_hits_calAllBrier_vs_rawBrier": list(ci_hits_Braw),
                },
            }
            sym = p_res["calibrators"][cname]["symmetric_calibrate_all_then_brier_select"]
            asy = p_res["calibrators"][cname]["asymmetric_p10_winner_diagnostics"]
            print(
                f"    [Tahoe {pname} {cname}] raw(B={m_brier_raw}, P10={m_p10_raw}) -> calAll_Brier={m_brier_cal} | "
                f"Hits(P10cal - CalAllB)={sym['extra_hits_p10cal_vs_calAllBrier']:+.3f} {np.round(sym['ci95_extra_hits_p10cal_vs_calAllBrier'],3).tolist()} | "
                f"dB(P10cal - CalAllB)={sym['delta_brier_p10cal_vs_calAllBrier']*1e3:+.2f}e-3 | "
                f"AP {asy['AP_before']*100:.2f}%->{asy['AP_after']*100:.2f}% (max_dAP={asy['max_row_ap_shift']:.1e}), Jaccard={asy['top10_jaccard_mean']:.4f} (min {asy['top10_jaccard_min']:.4f})",
                flush=True,
            )
        out_t[pname] = p_res
    return out_t


def clean_obsolete_tahoe_f2_key() -> bool:
    """Remove obsolete wrongly-oriented Tahoe F-2 key from r6_perturbench_reconciled.json."""
    fp = OUT / "r6_perturbench_reconciled.json"
    if not fp.exists():
        return False
    d = json.loads(fp.read_text(encoding="utf-8"))
    tcal = d.get("tahoe_5050_calibration_intervention", {})
    if "F-2" in tcal and "F-2_P10winner_B_vs_O" in tcal:
        del tcal["F-2"]
        fp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        print("  [Cleaned obsolete wrongly-oriented Tahoe 'F-2' key from r6_perturbench_reconciled.json]", flush=True)
        return True
    return False


def main() -> None:
    t0 = time.time()
    out = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "block1_provenance_and_scipy": run_block1_provenance_and_scipy(),
        "block2_sciplex3_chembl_sensitivity": run_block2_sciplex3_chembl_sensitivity(),
        "block3_norman19_matched_ablation": run_block3_matched_norman19_ablation(),
        "block4_sciplex3_5seed_permutation": run_block4_sciplex3_5seed_permutation(),
        "block5_symmetric_calibration_and_ap_jaccard": {
            "norman19_raw": _eval_raw_study_symmetric_calibration("norman19_raw"),
            "sciplex3_raw": _eval_raw_study_symmetric_calibration("sciplex3_raw"),
            "tahoe_5050": _eval_tahoe_symmetric_calibration(),
        },
        "cleaned_obsolete_tahoe_f2_key": clean_obsolete_tahoe_f2_key(),
    }
    dst = OUT / "r6_round3_addendum.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[{time.time()-t0:.1f}s] ALL 5 ROUND-3 ADDENDUM BLOCKS COMPLETE -> {dst}", flush=True)


if __name__ == "__main__":
    main()
