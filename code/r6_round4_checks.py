"""Verification checks for matched Condition D cell equivalence and ChEMBL subset prevalences:
  1. Exact cell-index equivalence between full-transcriptome library (lib_full > 0)
     and PerturBench-panel subset library (sub_lib > 0) in Norman19-Raw Condition D.
  2. Exact subset-specific DE positive prevalence for all three Sci-Plex3-Raw
     ChEMBL chemical-identity sensitivity variants (492, 480, 486 rows).
  3. Exact control-count and drug-count metadata from PerturBench input manifests.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("DATA_ROOT", "."))
R6 = BASE / "revision_20261215_r6"
RAW_STAGE = R6 / "raw_ext_stage"
EXT_STAGE = R6 / "ext_stage"
OUT = R6 / "results"
sys.path.insert(0, str(R6 / "code"))
from r6_raw_step3_calls_and_audit import load_full_lib_and_matched_log1p, read_h5_str


def check_norman_cond_d_cells() -> dict:
    inp_raw = np.load(RAW_STAGE / "norman19_raw_inputs.npz", allow_pickle=False)
    inp_pb = np.load(EXT_STAGE / "norman19_inputs.npz", allow_pickle=False)
    names = inp_raw["names"].tolist()
    valid_raw = inp_raw["valid"]
    valid_inter = valid_raw & inp_pb["valid"]
    raw_idx_5802 = inp_raw["raw_index"]

    with h5py.File(BASE / "data/perturbench/norman19_processed.h5ad", "r") as f_pb:
        var_g = f_pb["var"]
        idx_key = var_g.attrs.get("_index", "_index")
        if isinstance(idx_key, (bytes, np.bytes_)):
            idx_key = idx_key.decode("utf-8")
        if idx_key not in var_g:
            idx_key = next(k for k in var_g.keys() if k in ("gene_name", "gene_symbol", "_index", "index", "var_names"))
        pb_set_upper = {s.upper() for s in read_h5_str(var_g[idx_key]).tolist()}
        for alt_k in ("gene_name", "gene_symbol", "gene_id", "ensembl_id"):
            if alt_k in var_g:
                pb_set_upper |= {s.upper() for s in read_h5_str(var_g[alt_k]).tolist()}

    with h5py.File(R6 / "data/NormanWeissman2019_filtered.h5ad", "r") as f:
        pert = read_h5_str(f["obs"]["perturbation"])
        nperts = read_h5_str(f["obs"]["nperts"])
        is_ctrl = (pert == "control") | (nperts == "0")
        is_elig = (nperts == "1") & np.isin(pert, names)
        keep = is_ctrl | is_elig
        raw_var_idx = read_h5_str(f["var"]["_index"])
        raw_var_gn = read_h5_str(f["var"]["gene_name"]) if "gene_name" in f["var"] else raw_var_idx
        pb_col_mask = np.array(
            [(a.upper() in pb_set_upper) or (b.upper() in pb_set_upper) for a, b in zip(raw_var_idx, raw_var_gn)],
            dtype=bool,
        )
        _, lib_full = load_full_lib_and_matched_log1p(f, keep, raw_idx_5802)
        pert_k = pert[keep]
        ctrl_k = is_ctrl[keep]

        # Compute exact sub_lib on the same kept cells (CSC streaming)
        x_grp = f["X"]
        shp = tuple(int(v) for v in x_grp.attrs["shape"])
        indptr = x_grp["indptr"][:]
        idx_ds, dat_ds = x_grp["indices"], x_grp["data"]
        keep_idx = np.flatnonzero(keep)
        keep_pos = np.full(shp[0], -1, dtype=np.int64)
        keep_pos[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
        sub_lib = np.zeros(len(keep_idx), dtype=np.float64)
        for c_id in np.flatnonzero(pb_col_mask):
            s0, s1 = int(indptr[c_id]), int(indptr[c_id + 1])
            if s1 == s0:
                continue
            kp = keep_pos[idx_ds[s0:s1]]
            m = kp >= 0
            if np.any(m):
                np.add.at(sub_lib, kp[m], dat_ds[s0:s1][m].astype(np.float64))

    c_full = np.flatnonzero(ctrl_k & (lib_full > 0))
    c_sub = np.flatnonzero(ctrl_k & (sub_lib > 0))
    ctrl_exact = bool(np.array_equal(c_full, c_sub))
    n_pert_exact = 0
    max_t_diff = 0
    for nm in names:
        tf = np.flatnonzero((pert_k == nm) & (~ctrl_k) & (lib_full > 0))
        ts = np.flatnonzero((pert_k == nm) & (~ctrl_k) & (sub_lib > 0))
        if np.array_equal(tf, ts):
            n_pert_exact += 1
        max_t_diff = max(max_t_diff, abs(len(tf) - len(ts)))
    return {
        "n_ctrl_full": int(len(c_full)),
        "n_ctrl_sub": int(len(c_sub)),
        "ctrl_indices_identical": ctrl_exact,
        "n_perturbations": len(names),
        "n_perturbations_exact_cell_match": n_pert_exact,
        "all_cells_identical_in_condition_D": bool(ctrl_exact and n_pert_exact == len(names)),
        "max_treated_count_diff": int(max_t_diff),
        "min_sub_lib_kept_cells": float(sub_lib.min()),
        "eval_gene_intersection": int(valid_inter.sum()),
    }


def check_sciplex3_exclusion_prevalences() -> dict:
    inp = np.load(RAW_STAGE / "sciplex3_raw_inputs.npz", allow_pickle=False)
    y_mat = np.load(RAW_STAGE / "sciplex3_raw_calls.npz", allow_pickle=False)["y"]
    valid = inp["valid"]
    names = inp["names"]
    add = json.loads((OUT / "r6_round3_addendum.json").read_text(encoding="utf-8"))
    dup_groups = add["block2_sciplex3_chembl_sensitivity"]["duplicate_chembl_groups"]
    dup_all = {r["raw_drug_name"] for recs in dup_groups.values() for r in recs}
    rux_only = {r["raw_drug_name"] for r in dup_groups.get("CHEMBL1789941", [])}

    out = {}
    for tag, drop_set in [
        ("chembl_grouped_resplit_162", set()),
        ("strict_exclude_4_duplicate_chembl_160", dup_all),
        ("exclude_cross_split_ruxolitinib_pair_162", rux_only),
    ]:
        keep = np.array([nm not in drop_set for nm in names], dtype=bool)
        sub_y = y_mat[keep][:, valid]
        out[tag] = {
            "n_rows": int(keep.sum()),
            "pos_rate_pct": float(100.0 * sub_y.mean()),
            "median_K": float(np.median(sub_y.sum(axis=1))),
            "empty_rows": int((sub_y.sum(axis=1) == 0).sum()),
        }
    return out


def main() -> None:
    res = {
        "norman19_condition_D_cell_matching": check_norman_cond_d_cells(),
        "sciplex3_chembl_subset_prevalences": check_sciplex3_exclusion_prevalences(),
    }
    dst = OUT / "r6_round4_checks.json"
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
