"""Raw Full-Transcriptome External Pipeline — Step 3 (Post-Seal Outcome Reconstruction & Locked Audit).

1. Verifies cryptographic pre-outcome seal strictly via verify_seal() (explicit RuntimeError).
2. Reconstructs DE calls from full-transcriptome raw counts using full-transcriptome
   library normalization to 10,000 followed strictly by log1p(CP10k), two-sided
   asymptotic Mann-Whitney U (tie-corrected, no continuity correction), BH FDR < 0.05
   over the uniquely matched source-axis genes.
3. Cross-checks MWU p-values and BH q-values against SciPy (< 1e-10).
4. Runs COMPLETE locked evaluation using EXACT seed = 20261216 (ZERO offset):
   - All 5 candidate pools (F-9, F-4, F-2, I-5, I-4) & all 5 budgets (5, 10, 20, 50, 100)
   - Nominal 95% CIs + 6-primary-comparison Bonferroni CIs (alpha = 0.05/6) at k=10
   - Complete P@k-Brier, AP-Brier, P@k-AP, Delta B CIs
   - Matched 5-seed Prop 2.2 on BOTH S and E (signed/abs A_<=10, A_>10, weight share)
   - Isolated S -> E monotone calibration intervention (platt2_S, logit_logn3_S, clipping shift)
   - Post-hoc 100-split stability diagnostic
   - Sci-Plex3-Raw context-susceptibility & 200-draw permutation diagnostics
   - Direct Tahoe winner transfer on full unseen Raw cohort
"""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse, special, stats
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R6 = BASE / "revision_20261215_r6"
STAGE = R6 / "raw_ext_stage"
PDIR = STAGE / "preds"
OUT = R6 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R6 / "toolkit"))
sys.path.insert(0, str(R6 / "code"))
from vc_budget_eval import (
    decompose_brier_pair,
    evaluate_panel,
    isolated_selection_audit,
    row_rank_profile,
)
from vc_budget_eval.selection import _paired_group_bootstrap_ci
from verify_r6_seals import verify_seal

SEEDS = (11, 23, 37, 53, 71)
BUDGETS = (5, 10, 20, 50, 100)
LOCKED_SEED = 20261216


def read_h5_str(item) -> np.ndarray:
    def _to_str(arr):
        return np.array([v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr], dtype=object)
    if isinstance(item, h5py.Group) and "categories" in item and "codes" in item:
        cats = _to_str(item["categories"][:])
        codes = item["codes"][:]
        levels = np.append(cats, "")
        return levels[np.where(codes >= 0, codes, len(cats))].astype(str)
    return _to_str(item[:]).astype(str)


def encode_mwu(x: sparse.csr_matrix, control: np.ndarray):
    a = x.tocsc()
    codes = np.empty(a.nnz, dtype=np.int32)
    columns = np.empty(a.nnz, dtype=np.int32)
    at = 0
    for j, (s, e) in enumerate(zip(a.indptr[:-1], a.indptr[1:])):
        levels, c = np.unique(a.data[s:e], return_inverse=True)
        columns[at : at + len(levels)] = j
        codes[s:e] = c + at
        at += len(levels)
    columns = columns[:at].copy()
    y = sparse.csc_matrix((codes, a.indices, a.indptr), shape=a.shape).tocsr()
    base = y[control]
    per = np.bincount(base.data, minlength=at).astype(np.float64)
    g = x.shape[1]
    nz = np.bincount(base.indices, minlength=g).astype(np.float64)
    zeros = len(control) - nz
    lt = (np.cumsum(per) - per) - np.r_[0.0, np.cumsum(nz)[:-1]][columns] + zeros[columns]
    gain = lt + 0.5 * per
    tie = np.bincount(columns, per**3 - per, minlength=g)

    def test(idx: np.ndarray):
        n0, n1 = len(control), len(idx)
        n_tot = n0 + n1
        sub = y[idx]
        ids, cnt = np.unique(sub.data, return_counts=True)
        cnt = cnt.astype(np.float64)
        groups = columns[ids]
        z1 = n1 - np.bincount(groups, cnt, minlength=g)
        u_stat = np.bincount(groups, gain[ids] * cnt, minlength=g) + 0.5 * zeros * z1
        all_n = cnt + per[ids]
        zt = zeros + z1
        ties = tie + np.bincount(groups, all_n**3 - per[ids] ** 3 - cnt, minlength=g) + zt**3 - zt
        den = n0 * n1 / 12.0 * ((n_tot + 1.0) - ties / (n_tot * (n_tot - 1.0)))
        z_val = np.divide(u_stat - 0.5 * n0 * n1, np.sqrt(np.maximum(den, 0.0)), out=np.zeros(g), where=den > 0)
        return 2.0 * special.ndtr(-np.abs(z_val))

    return test


def bh_adjust(p: np.ndarray) -> np.ndarray:
    i = np.argsort(p)
    raw = p[i] * (len(i) / np.arange(1, len(i) + 1))
    q = np.empty(len(p), dtype=np.float64)
    q[i] = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    return q


def load_full_lib_and_matched_log1p(
    h5_file: h5py.File,
    keep_cells_mask: np.ndarray,
    raw_idx: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Compute exact full-transcriptome library size for kept cells, slice matched genes,
    and return sparse CSR log1p(CP10k) matrix for kept cells plus full library vector.
    Memory-safe for both CSR and CSC full-transcriptome matrices!
    """
    grp = h5_file["X"]
    enc = grp.attrs.get("encoding-type", "csr_matrix")
    if isinstance(enc, bytes):
        enc = enc.decode()
    shape = tuple(int(v) for v in grp.attrs["shape"])
    n_cells, n_genes = shape
    kept_idx = np.flatnonzero(keep_cells_mask)
    n_kept = len(kept_idx)
    kept_pos = np.full(n_cells, -1, dtype=np.int32)
    kept_pos[kept_idx] = np.arange(n_kept, dtype=np.int32)

    col_to_mpos = np.full(n_genes, -1, dtype=np.int32)
    col_to_mpos[raw_idx] = np.arange(len(raw_idx), dtype=np.int32)

    indptr = grp["indptr"][:]
    data_ds = grp["data"]
    indices_ds = grp["indices"]

    lib = np.zeros(n_kept, dtype=np.float64)

    if enc == "csc_matrix":
        coo_r, coo_c, coo_d = [], [], []
        blk = 2048
        for c0 in range(0, n_genes, blk):
            c1 = min(n_genes, c0 + blk)
            s0, s1 = int(indptr[c0]), int(indptr[c1])
            if s0 == s1:
                continue
            r_blk = indices_ds[s0:s1]
            kp = kept_pos[r_blk]
            is_k = kp >= 0
            if not np.any(is_k):
                continue
            d_blk = data_ds[s0:s1][is_k].astype(np.float64)
            kp_k = kp[is_k]
            np.add.at(lib, kp_k, d_blk)
            col_lens = np.diff(indptr[c0 : c1 + 1])
            col_ids = np.repeat(np.arange(c0, c1, dtype=np.int32), col_lens)[is_k]
            mpos = col_to_mpos[col_ids]
            keep_g = mpos >= 0
            if np.any(keep_g):
                coo_r.append(kp_k[keep_g])
                coo_c.append(mpos[keep_g])
                coo_d.append(d_blk[keep_g])
        x_mat = sparse.coo_matrix(
            (np.concatenate(coo_d), (np.concatenate(coo_r), np.concatenate(coo_c))),
            shape=(n_kept, len(raw_idx)),
        ).tocsr()
    elif enc == "csr_matrix":
        # Stream row chunks
        rows_data, rows_idx = [], []
        new_indptr = [0]
        blk = 8192
        for r0 in range(0, n_cells, blk):
            r1 = min(n_cells, r0 + blk)
            if not np.any(keep_cells_mask[r0:r1]):
                continue
            s0, s1 = int(indptr[r0]), int(indptr[r1])
            d_blk = data_ds[s0:s1]
            ix_blk = indices_ds[s0:s1]
            for r in range(r0, r1):
                kp = kept_pos[r]
                if kp < 0:
                    continue
                rs = int(indptr[r]) - s0
                re = int(indptr[r + 1]) - s0
                dr = d_blk[rs:re].astype(np.float64)
                ir = ix_blk[rs:re]
                lib[kp] = float(dr.sum())
                mpos = col_to_mpos[ir]
                kg = mpos >= 0
                rows_data.append(dr[kg])
                rows_idx.append(mpos[kg])
                new_indptr.append(new_indptr[-1] + int(kg.sum()))
        x_mat = sparse.csr_matrix(
            (np.concatenate(rows_data), np.concatenate(rows_idx), np.array(new_indptr, dtype=np.int64)),
            shape=(n_kept, len(raw_idx)),
        )
    else:
        raise RuntimeError(f"Unsupported encoding {enc}")

    if not np.all(lib > 0):
        print(f"  [Note] Filtering {(lib <= 0).sum()} zero-library cells during post-seal normalization", flush=True)
    pos_lib = np.maximum(lib, 1.0)
    x_mat.data = np.log1p((10000.0 * x_mat.data) / np.repeat(pos_lib, np.diff(x_mat.indptr)))
    return x_mat, lib


def reconstruct_norman19_raw_calls(inp: dict) -> tuple[np.ndarray, dict]:
    h5_path = R6 / "data/NormanWeissman2019_filtered.h5ad"
    names = inp["names"].tolist()
    valid = inp["valid"]
    raw_idx = inp["raw_index"]
    name_set = set(names)

    with h5py.File(h5_path, "r") as f:
        pert = read_h5_str(f["obs"]["perturbation"])
        nperts = read_h5_str(f["obs"]["nperts"])
        is_ctrl = (pert == "control") | (nperts == "0")
        is_elig = (nperts == "1") & np.isin(pert, list(name_set))
        keep_mask = is_ctrl | is_elig
        x_lg, lib = load_full_lib_and_matched_log1p(f, keep_mask, raw_idx)
        pert_k = pert[keep_mask]
        ctrl_k = is_ctrl[keep_mask] & (lib > 0)

    c_idx = np.flatnonzero(ctrl_k)
    mwu = encode_mwu(x_lg, c_idx)

    y_mat = np.zeros((len(names), len(valid)), dtype=bool)
    p_mat = np.ones((len(names), int(valid.sum())), dtype=np.float64)
    q_mat = np.ones((len(names), int(valid.sum())), dtype=np.float64)
    for i, nm in enumerate(names):
        t_idx = np.flatnonzero((pert_k == nm) & (~ctrl_k) & (lib > 0))
        if len(t_idx) != int(inp["t_counts"][i]):
            raise RuntimeError(f"Norman19-Raw treated count mismatch for {nm}: {len(t_idx)} vs {inp['t_counts'][i]}")
        p = mwu(t_idx)
        q = bh_adjust(p)
        p_mat[i] = p
        q_mat[i] = q
        y_mat[i, valid] = q < 0.05

    # Independent SciPy cross-check across 20 rows x 250 genes = 5,000 gene tests + ALL 101 BH vectors
    rng_v = np.random.default_rng(12345)
    chk_rows = rng_v.choice(len(names), min(20, len(names)), replace=False)
    chk_genes = rng_v.choice(int(valid.sum()), min(250, int(valid.sum())), replace=False)
    x_c_sub = x_lg[c_idx][:, chk_genes].toarray()
    max_p_err = 0.0
    max_q_err = 0.0
    for r in chk_rows:
        t_idx = np.flatnonzero((pert_k == names[r]) & (~ctrl_k) & (lib > 0))
        x_t_sub = x_lg[t_idx][:, chk_genes].toarray()
        for jj, g_id in enumerate(chk_genes):
            u_c, u_t = x_c_sub[:, jj], x_t_sub[:, jj]
            if np.all(u_c == u_c[0]) and np.all(u_t == u_c[0]):
                sp = 1.0
            else:
                sp = float(stats.mannwhitneyu(u_t, u_c, alternative="two-sided", use_continuity=False, method="asymptotic").pvalue)
            max_p_err = max(max_p_err, abs(sp - float(p_mat[r, g_id])))
    for r in range(len(names)):
        sq = stats.false_discovery_control(p_mat[r], method="bh")
        max_q_err = max(max_q_err, float(np.max(np.abs(sq - q_mat[r]))))
    if max_p_err > 1e-10 or max_q_err > 1e-10:
        raise RuntimeError(f"SciPy MWU/BH check failed: max_p_err={max_p_err}, max_q_err={max_q_err}")

    np.savez(STAGE / "norman19_raw_calls.npz", y=y_mat, valid=valid)
    info = {
        "n_rows": int(len(names)),
        "G_measured": int(valid.sum()),
        "mean_pos_rate_pct": float(100.0 * y_mat[:, valid].mean()),
        "median_K": float(np.median(y_mat[:, valid].sum(axis=1))),
        "empty_rows": int((y_mat[:, valid].sum(axis=1) == 0).sum()),
        "scipy_mwu_tests_checked": int(len(chk_rows) * len(chk_genes)),
        "scipy_max_p_err": max_p_err,
        "scipy_max_bh_err": max_q_err,
    }
    print(f"[Norman19-Raw Calls Reconstructed & SciPy Verified] {info}", flush=True)
    return y_mat, info


def fit_monotone_calibrator_on_S(probs_S: np.ndarray, logn_S: np.ndarray, y_S: np.ndarray, mask_S: np.ndarray, use_logn: bool) -> np.ndarray:
    p_flat = np.clip(probs_S[mask_S], 1e-7, 1.0 - 1e-7)
    z_flat = logit(p_flat)
    y_flat = y_S[mask_S].astype(np.float64)
    ln_flat = np.broadcast_to(logn_S[:, None], probs_S.shape)[mask_S]
    if len(y_flat) > 250000:
        ix = np.random.default_rng(0).choice(len(y_flat), 250000, replace=False)
        z_flat, y_flat, ln_flat = z_flat[ix], y_flat[ix], ln_flat[ix]
    mu, sd = float(z_flat.mean()), float(z_flat.std()) + 1e-8
    zs = (z_flat - mu) / sd
    if use_logn:
        X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs, ln_flat]))
        bounds = [(None, None), (1e-6, None), (None, None)]
        x0 = np.array([0.0, 1.0, 0.0])
    else:
        X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs]))
        bounds = [(None, None), (1e-6, None)]
        x0 = np.array([0.0, 1.0])
    def brier_obj(v):
        lin = np.clip(v @ X, -30.0, 30.0)
        pr = expit(lin)
        err = pr - y_flat
        return float(np.mean(err * err)), (X @ (2.0 * err * pr * (1.0 - pr))) / len(y_flat)
    opt = minimize(brier_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-13})
    v = opt.x.copy()
    v[0] -= mu * v[1] / sd
    v[1] /= sd
    return np.array([v[0], v[1], 0.0 if not use_logn else v[2]], dtype=np.float64)


def apply_calibrator(probs: np.ndarray, logn: np.ndarray, coef: np.ndarray) -> np.ndarray:
    z = logit(np.clip(probs, 1e-7, 1.0 - 1e-7))
    lin = np.clip(coef[0] + coef[1] * z + coef[2] * logn[:, None], -30.0, 30.0)
    return expit(lin).clip(1e-7, 1.0 - 1e-7)


def compute_5seed_prop22(preds_by_seed, y_mat, valid, row_indices, strata, m_p, m_q) -> dict:
    if strata is None:
        w = np.full(len(row_indices), 1.0 / len(row_indices), dtype=np.float64)
    else:
        st_sub = strata[row_indices]
        uniq, inv, cnt = np.unique(st_sub, return_inverse=True, return_counts=True)
        w = 1.0 / (len(uniq) * cnt[inv].astype(np.float64))
    acc = {k: 0.0 for k in ("dB", "dR", "S", "A", "A_le_10", "A_gt_10", "absA_le_10", "absA_tot", "cross", "share_le_10")}
    max_abel = 0.0
    n_seeds = len(preds_by_seed)
    for sdict in preds_by_seed:
        pm, qm = sdict[m_p], sdict[m_q]
        sh_w = 0.0
        sh_w_sum = 0.0
        for wi, ri in zip(w, row_indices):
            dec = decompose_brier_pair(pm[ri], qm[ri], y_mat[ri], mask=valid)
            max_abel = max(max_abel, dec.abel_abs_error)
            acc["dB"] += wi * dec.delta_brier / n_seeds
            acc["dR"] += wi * dec.delta_rate / n_seeds
            acc["S"] += wi * dec.spread_shape / n_seeds
            acc["A"] += wi * dec.order_term / n_seeds
            acc["A_le_10"] += wi * float(dec.budget_contributions[:10].sum()) / n_seeds
            acc["A_gt_10"] += wi * float(dec.budget_contributions[10:].sum()) / n_seeds
            acc["absA_le_10"] += wi * float(np.abs(dec.budget_contributions[:10]).sum()) / n_seeds
            acc["absA_tot"] += wi * float(np.abs(dec.budget_contributions).sum()) / n_seeds
            if dec.crossing_status == "strict_crossing":
                acc["cross"] += wi * 100.0 / n_seeds
            wtot = float(dec.budget_weights.sum())
            if wtot > 0.0:
                sh_w += wi * float(dec.budget_weights[:10].sum() / wtot)
                sh_w_sum += wi
        if sh_w_sum > 0.0:
            acc["share_le_10"] += (100.0 * sh_w / sh_w_sum) / n_seeds
    return {
        "delta_brier_5seed": acc["dB"],
        "delta_rate_5seed": acc["dR"],
        "spread_shape_5seed": acc["S"],
        "order_term_5seed": acc["A"],
        "order_contrib_le_10": acc["A_le_10"],
        "order_contrib_gt_10": acc["A_gt_10"],
        "abs_contrib_le_10_pct": 100.0 * acc["absA_le_10"] / max(acc["absA_tot"], 1e-15),
        "top10_weight_share_pct": acc["share_le_10"],
        "crossing_pct_5seed": acc["cross"],
        "max_abel_err": max_abel,
    }


def evaluate_raw_study(label: str, y_mat: np.ndarray, inp: dict, calls_info: dict) -> dict:
    group_ids = inp["group_ids"]
    select_mask = inp["select_mask"]
    strata = inp["strata"] if len(set(inp["strata"].tolist())) > 1 else None
    valid = inp["valid"]
    n_eff = inp["n"].astype(np.float64)
    logn = np.log(np.maximum(n_eff, 1.0) / 99.00990099)
    mask_2d = np.broadcast_to(valid[None, :], y_mat.shape)

    f_keys = list("OHRLIFMNB")
    i_keys = ["RidgeGlobal", "RidgeRowBS", "KernelRet", "BCEMLP", "PosWtMLP"]

    def load_suite(suite_tag: str, keys: list[str], add_derived: bool):
        per_seed_preds = []
        acc = {m: {k: np.zeros(len(group_ids), dtype=np.float64) for k in ("brier", "R", "C", "ap", "ece", *[f"P@{b}" for b in BUDGETS])} for m in keys}
        for sd in SEEDS:
            z = np.load(PDIR / f"{label}_{suite_tag}_{sd}.npz", allow_pickle=False)
            pdict = {k: z[k].astype(np.float64) for k in z.files}
            if add_derived:
                o_p = pdict["O"]
                o_m = o_p[:, valid].mean(axis=1, keepdims=True)
                pdict["H"] = 0.75 * o_p + 0.25 * o_m
                pdict["F"] = np.broadcast_to(o_m, o_p.shape).copy()
                pdict["I"] = np.broadcast_to(pdict["I"], o_p.shape).copy()
            per_seed_preds.append(pdict)
            rep = evaluate_panel({k: pdict[k] for k in keys}, y_mat, masks=mask_2d, budgets=BUDGETS, check_probability_bounds=True)
            for m in keys:
                pr = rep["per_row"][m]
                acc[m]["brier"] += pr["brier"] / len(SEEDS)
                acc[m]["R"] += pr["rate_error"] / len(SEEDS)
                acc[m]["C"] += pr["centered_error"] / len(SEEDS)
                acc[m]["ap"] += pr["ap"] / len(SEEDS)
                acc[m]["ece"] += pr["ece"] / len(SEEDS)
                for b in BUDGETS:
                    acc[m][f"P@{b}"] += pr[f"P@{b}"] / len(SEEDS)
        return per_seed_preds, acc

    f_preds, f_rows = load_suite("suiteF", f_keys, True)
    i_preds, i_rows = load_suite("suiteI", i_keys, False)

    # Full-cohort weighted summary
    if strata is None:
        w_full = np.full(len(group_ids), 1.0 / len(group_ids))
    else:
        u_f, inv_f, cnt_f = np.unique(strata, return_inverse=True, return_counts=True)
        w_full = 1.0 / (len(u_f) * cnt_f[inv_f])

    def summarize_full(rdict, keys):
        return {
            m: {fld: float(np.dot(w_full, rdict[m][fld])) for fld in ("brier", "R", "C", "ap", "ece", *[f"P@{b}" for b in BUDGETS])}
            for m in keys
        }

    pools = [
        ("F-9", f_preds, f_rows, f_keys, True),
        ("F-4", f_preds, f_rows, ["O", "M", "N", "B"], True),
        ("F-2", f_preds, f_rows, ["O", "B"], False),
        ("I-5", i_preds, i_rows, i_keys, True),
        ("I-4", i_preds, i_rows, ["RidgeGlobal", "KernelRet", "BCEMLP", "PosWtMLP"], False),
    ]

    sel_idx = np.flatnonzero(select_mask)
    eval_idx = np.flatnonzero(~select_mask)
    if strata is None:
        w_e = np.full(len(eval_idx), 1.0 / len(eval_idx))
    else:
        u_s, inv_s, cnt_s = np.unique(strata[eval_idx], return_inverse=True, return_counts=True)
        w_e = 1.0 / (len(u_s) * cnt_s[inv_s])

    iso_out = {}
    for pname, spreds, rdict, cands, is_primary in pools:
        p_out = {"by_budget": {}, "stability_100splits": {}}
        for bk in BUDGETS:
            alpha = 0.05 if bk == 10 else (0.05 / 4.0)
            aud = isolated_selection_audit(
                rdict, group_ids=group_ids, select_mask=select_mask, candidate_models=cands,
                budget_k=bk, strata=strata, n_boot=50000, seed=LOCKED_SEED, alpha=alpha,
            )
            entry = {
                "alpha": alpha,
                "confidence_level": aud.confidence_level,
                "selected_by_brier": aud.selected_by_brier,
                "selected_by_ap": aud.selected_by_ap,
                "selected_by_pk": aud.selected_by_pk,
                "selected_id_differs": aud.selected_id_differs,
                "strict_preference_disagreement_on_S": aud.strict_preference_disagreement_on_S,
                "ranking_equivalent_on_S": aud.ranking_equivalent_on_S,
                "hit_loss_sign": aud.hit_loss_sign,
                "jointly_supported_reversal_on_E": aud.jointly_supported_reversal_on_E,
                "extra_hits_pk_vs_brier": aud.extra_hits_pk_vs_brier,
                "ci_pk_vs_brier": list(aud.ci_pk_vs_brier),
                "extra_hits_ap_vs_brier": aud.extra_hits_ap_vs_brier,
                "ci_ap_vs_brier": list(aud.ci_ap_vs_brier),
                "extra_hits_pk_vs_ap": aud.extra_hits_pk_vs_ap,
                "ci_pk_vs_ap": list(aud.ci_pk_vs_ap),
                "delta_brier_pk_vs_brier": aud.delta_brier_pk_vs_brier,
                "ci_delta_brier": list(aud.ci_delta_brier),
                "sel_brier_by_model": aud.sel_brier_by_model,
                "sel_pk_by_model": aud.sel_pk_by_model,
                "eval_brier_by_model": aud.eval_brier_by_model,
                "eval_pk_by_model": aud.eval_pk_by_model,
            }
            if bk == 10 and is_primary:
                aud_b6 = isolated_selection_audit(
                    rdict, group_ids=group_ids, select_mask=select_mask, candidate_models=cands,
                    budget_k=10, strata=strata, n_boot=50000, seed=LOCKED_SEED, alpha=0.05 / 6.0,
                )
                entry["ci_bonf6_pk_vs_brier"] = list(aud_b6.ci_pk_vs_brier)
                entry["ci_bonf6_delta_brier"] = list(aud_b6.ci_delta_brier)
                mp, mb = aud.selected_by_pk, aud.selected_by_brier
                entry["prop22_5seed_on_S"] = compute_5seed_prop22(spreds, y_mat, valid, sel_idx, strata, mp, mb)
                entry["prop22_5seed_on_E"] = compute_5seed_prop22(spreds, y_mat, valid, eval_idx, strata, mp, mb)

                # Isolated S -> E monotone calibration intervention
                cal_res = {}
                for cal_name, use_ln in [("platt2_S", False), ("logit_logn3_S", True)]:
                    c_b = np.zeros(len(eval_idx))
                    c_r = np.zeros(len(eval_idx))
                    c_c = np.zeros(len(eval_idx))
                    c_p10 = np.zeros(len(eval_idx))
                    max_p10_shift = 0.0
                    for sdict in spreds:
                        p_raw = sdict[mp]
                        coef = fit_monotone_calibrator_on_S(p_raw[sel_idx], logn[sel_idx], y_mat[sel_idx], mask_2d[sel_idx], use_ln)
                        p_cal_E = apply_calibrator(p_raw[eval_idx], logn[eval_idx], coef)
                        for j_e, ri in enumerate(eval_idx):
                            prof_c = row_rank_profile(p_cal_E[j_e], y_mat[ri], mask=valid)
                            prof_o = row_rank_profile(p_raw[ri], y_mat[ri], mask=valid)
                            max_p10_shift = max(max_p10_shift, abs(prof_c.precision_at(10) - prof_o.precision_at(10)))
                            c_b[j_e] += prof_c.brier / len(SEEDS)
                            c_r[j_e] += prof_c.rate_error / len(SEEDS)
                            c_c[j_e] += prof_c.centered_error / len(SEEDS)
                            c_p10[j_e] += prof_c.precision_at(10) / len(SEEDS)
                    raw_b_E = rdict[mp]["brier"][eval_idx]
                    mb_b_E = rdict[mb]["brier"][eval_idx]
                    ci_vs_raw = _paired_group_bootstrap_ci(c_b - raw_b_E, group_ids[eval_idx], None if strata is None else strata[eval_idx], n_boot=20000, seed=LOCKED_SEED)
                    ci_vs_mb = _paired_group_bootstrap_ci(c_b - mb_b_E, group_ids[eval_idx], None if strata is None else strata[eval_idx], n_boot=20000, seed=LOCKED_SEED)
                    cal_res[cal_name] = {
                        "target_model": mp,
                        "brier_winner": mb,
                        "brier_before": float(np.dot(w_e, raw_b_E)),
                        "brier_after": float(np.dot(w_e, c_b)),
                        "brier_m_brier": float(np.dot(w_e, mb_b_E)),
                        "delta_brier_vs_before": float(np.dot(w_e, c_b - raw_b_E)),
                        "ci95_vs_before": list(ci_vs_raw),
                        "delta_brier_vs_m_brier": float(np.dot(w_e, c_b - mb_b_E)),
                        "ci95_vs_m_brier": list(ci_vs_mb),
                        "R_after": float(np.dot(w_e, c_r)),
                        "C_after": float(np.dot(w_e, c_c)),
                        "P10_before": float(np.dot(w_e, rdict[mp]["P@10"][eval_idx])),
                        "P10_after": float(np.dot(w_e, c_p10)),
                        "max_row_p10_clipping_shift": float(max_p10_shift),
                    }
                entry["calibration_intervention_S_to_E"] = cal_res
            p_out["by_budget"][f"k={bk}"] = entry

        # Post-hoc 100-split stability diagnostic
        uniq_g = np.unique(group_ids)
        n_half = len(uniq_g) // 2
        rng_st = np.random.default_rng(2026121601)
        pair_counts: dict[str, int] = {}
        stab_hits = []
        for _ in range(100):
            perm = rng_st.permutation(uniq_g)
            s_set = set(perm[:n_half].tolist())
            sm = np.array([g in s_set for g in group_ids], dtype=bool)
            w_s = np.full(sm.sum(), 1.0 / sm.sum()) if strata is None else (lambda u, inv, c: 1.0 / (len(u) * c[inv]))(*np.unique(strata[sm], return_inverse=True, return_counts=True))
            w_e2 = np.full((~sm).sum(), 1.0 / (~sm).sum()) if strata is None else (lambda u, inv, c: 1.0 / (len(u) * c[inv]))(*np.unique(strata[~sm], return_inverse=True, return_counts=True))
            mb_s = min(cands, key=lambda m: float(np.dot(w_s, rdict[m]["brier"][sm])))
            mp_s = max(cands, key=lambda m: float(np.dot(w_s, rdict[m]["P@10"][sm])))
            pk = f"{mb_s}->{mp_s}"
            pair_counts[pk] = pair_counts.get(pk, 0) + 1
            stab_hits.append(10.0 * float(np.dot(w_e2, rdict[mp_s]["P@10"][~sm] - rdict[mb_s]["P@10"][~sm])))
        p_out["stability_100splits"] = {
            "pair_counts_brier_to_p10": pair_counts,
            "mean_extra_hits": float(np.mean(stab_hits)),
            "median_extra_hits": float(np.median(stab_hits)),
            "iqr_extra_hits": [float(np.quantile(stab_hits, 0.25)), float(np.quantile(stab_hits, 0.75))],
            "frac_strictly_positive": float(np.mean(np.array(stab_hits) > 1e-12)),
        }
        iso_out[pname] = p_out
        if is_primary:
            e10 = p_out["by_budget"]["k=10"]
            p22E = e10["prop22_5seed_on_E"]
            cal2 = e10["calibration_intervention_S_to_E"]["platt2_S"]
            print(
                f"  [{label} {pname} k=10] {e10['selected_by_brier']}->{e10['selected_by_pk']} (AP->{e10['selected_by_ap']}): "
                f"hits={e10['extra_hits_pk_vs_brier']:+.3f} CI95={np.round(e10['ci_pk_vs_brier'],3).tolist()} "
                f"Bonf6={np.round(e10['ci_bonf6_pk_vs_brier'],3).tolist()} | "
                f"dB_E={e10['delta_brier_pk_vs_brier']*1e3:+.2f} CI95={np.round([x*1e3 for x in e10['ci_delta_brier']],2).tolist()} | "
                f"5s-Prop2.2(E): dR={p22E['delta_rate_5seed']*1e3:+.2f}, S={p22E['spread_shape_5seed']*1e3:+.2f}, A={p22E['order_term_5seed']*1e3:+.2f}, Ale10={p22E['order_contrib_le_10']*1e3:+.4f}, w10={p22E['top10_weight_share_pct']:.2f}% | "
                f"Calib2(E): B {cal2['brier_before']:.4f}->{cal2['brier_after']:.4f} (vs mB {cal2['brier_m_brier']:.4f}), shift={cal2['max_row_p10_clipping_shift']:.1e}",
                flush=True,
            )

    # Cross-study Tahoe transfer check on full unseen cohort
    transfer = {}
    for pair_name, mp, mb in [("Attention_vs_RowBS", "N", "R"), ("DirectMLP_vs_Operator", "B", "O")]:
        diff_h = 10.0 * (f_rows[mp]["P@10"] - f_rows[mb]["P@10"])
        diff_b = f_rows[mp]["brier"] - f_rows[mb]["brier"]
        ci_h = _paired_group_bootstrap_ci(diff_h, group_ids, strata, n_boot=50000, seed=LOCKED_SEED)
        ci_b = _paired_group_bootstrap_ci(diff_b, group_ids, strata, n_boot=50000, seed=LOCKED_SEED)
        transfer[pair_name] = {
            "extra_hits_at_10": float(np.dot(w_full, diff_h)),
            "ci95_extra_hits": list(ci_h),
            "delta_brier": float(np.dot(w_full, diff_b)),
            "ci95_delta_brier": list(ci_b),
        }
        print(f"  [{label} Tahoe-Transfer {pair_name}] hits={transfer[pair_name]['extra_hits_at_10']:+.3f} CI95={np.round(ci_h,3).tolist()} | dB={transfer[pair_name]['delta_brier']*1e3:+.2f}", flush=True)

    return {
        "calls_info": calls_info,
        "suiteF_full_summary": summarize_full(f_rows, f_keys),
        "suiteI_full_summary": summarize_full(i_rows, i_keys),
        "isolated_S_to_E": iso_out,
        "tahoe_selection_transfer_full": transfer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="norman19_raw")
    ap.add_argument("--seal-name", default="r6plan/raw_seal_norman19.json")
    args = ap.parse_args()

    t0 = time.time()
    seal_res = verify_seal(
        R6,
        seal_rel=args.seal_name,
        manifest_rel="raw_ext_stage/input_manifest.json",
        proto_seal_rel="r6plan/raw_protocol_seal.sha256",
        check_source_h5ad=True,
    )
    print(f"[RAW SEAL VERIFICATION PASSED] {seal_res}", flush=True)
    recon_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    inp = np.load(STAGE / f"{args.study}_inputs.npz", allow_pickle=False)
    if args.study == "norman19_raw":
        y_mat, calls_info = reconstruct_norman19_raw_calls(inp)
    else:
        raise NotImplementedError(args.study)

    study_res = evaluate_raw_study(args.study, y_mat, inp, calls_info)
    out = {
        "study": args.study,
        "seal_verification": seal_res,
        "outcome_reconstruction_start_utc": recon_start,
        "outcome_reconstruction_complete_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "result": study_res,
    }
    out_p = OUT / f"r6_{args.study}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[{time.time()-t0:.1f}s] SAVED {out_p}!")


if __name__ == "__main__":
    main()
