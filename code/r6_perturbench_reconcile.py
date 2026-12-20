"""Complete reconciliation on PerturBench Norman19 & Sci-Plex3 (sensitivity cohorts) + Tahoe 50/50 calibration intervention.

Writes ALL outputs under ./results/.
"""
from __future__ import annotations

import os

import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, special, stats
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R4 = BASE / "revision_20261215_r4"
R5 = BASE / "revision_20261215_r5"
R6 = BASE / "revision_20261215_r6"
STAGE = R6 / "ext_stage"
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
        return 2.0 * special.ndtr(-np.abs(z_val)), u_stat, ties

    return test


def bh_adjust(p: np.ndarray) -> np.ndarray:
    i = np.argsort(p)
    raw = p[i] * (len(i) / np.arange(1, len(i) + 1))
    q = np.empty(len(p), dtype=np.float64)
    q[i] = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    return q


def check_log1p_vs_cp10k_mwu(label: str) -> dict:
    """Verify exact MWU/BH equivalence between CP10k and log1p(CP10k)."""
    inp = np.load(STAGE / f"{label}_inputs.npz", allow_pickle=False)
    names = inp["names"].tolist()
    strata = inp["strata"].tolist()
    valid = inp["valid"]
    raw_idx = inp["raw_index"]
    h5_path = (
        BASE / "data/perturbench/norman19_processed.h5ad"
        if label == "norman19"
        else BASE / "data/perturbench/srivatsan20_highest_dose_processed.h5ad"
    )
    with h5py.File(h5_path, "r") as f:
        grp = f["layers"]["counts"]
        shape = tuple(int(v) for v in grp.attrs["shape"])
        x_full = sparse.csr_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape)
        ctrl_flag = read_h5_str(f["obs"]["control"])
        pert_arr = read_h5_str(f["obs"]["perturbation"])
        ct_arr = read_h5_str(f["obs"]["cell_type"])

    lib = np.asarray(x_full.sum(axis=1, dtype=np.float64)).ravel()
    is_ctrl = ((ctrl_flag == "1") | (ctrl_flag == "True")) & (lib > 0)

    x_cp = x_full[:, raw_idx].astype(np.float64).tocsr()
    x_cp.data = (10000.0 * x_cp.data) / np.repeat(lib, np.diff(x_cp.indptr))
    x_lg = x_cp.copy()
    x_lg.data = np.log1p(x_lg.data)

    max_u_diff = 0.0
    max_p_diff = 0.0
    changed_ties = 0
    changed_calls = 0
    y_lg = np.zeros((len(names), len(valid)), dtype=bool)
    y_cp = np.zeros((len(names), len(valid)), dtype=bool)

    for st in sorted(set(strata)):
        st_lo = st.lower()
        c_idx = np.flatnonzero((ct_arr == st_lo) & is_ctrl)
        t_cp = encode_mwu(x_cp, c_idx)
        t_lg = encode_mwu(x_lg, c_idx)
        for i, s in enumerate(strata):
            if s != st:
                continue
            t_idx = np.flatnonzero((ct_arr == st_lo) & (pert_arr == names[i]) & (~is_ctrl) & (lib > 0))
            p1, u1, tie1 = t_cp(t_idx)
            p2, u2, tie2 = t_lg(t_idx)
            max_u_diff = max(max_u_diff, float(np.max(np.abs(u1 - u2))))
            max_p_diff = max(max_p_diff, float(np.max(np.abs(p1 - p2))))
            changed_ties += int(np.sum(tie1 != tie2))
            q1, q2 = bh_adjust(p1) < 0.05, bh_adjust(p2) < 0.05
            changed_calls += int(np.sum(q1 != q2))
            y_cp[i, valid] = q1
            y_lg[i, valid] = q2

    res = {
        "max_u_diff": max_u_diff,
        "max_p_diff": max_p_diff,
        "changed_tie_genes": changed_ties,
        "changed_bh_calls": changed_calls,
    }
    print(f"[{label} CP10k vs log1p(CP10k)] {res}", flush=True)
    return {"stats": res, "y_log1p": y_lg}


def fit_monotone_calibrator_on_S(
    probs_S: np.ndarray,
    logn_S: np.ndarray,
    y_S: np.ndarray,
    mask_S: np.ndarray,
    use_logn: bool,
) -> np.ndarray:
    """Fit strictly monotone (b >= 1e-6) logistic Brier calibrator on logit(p) strictly on S."""
    p_flat = np.clip(probs_S[mask_S], 1e-7, 1.0 - 1e-7)
    z_flat = logit(p_flat)
    y_flat = y_S[mask_S].astype(np.float64)
    ln_flat = np.broadcast_to(logn_S[:, None], probs_S.shape)[mask_S]

    # Subsample up to 250k entries deterministically if huge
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
    if not use_logn:
        return np.array([v[0], v[1], 0.0], dtype=np.float64)
    return v.astype(np.float64)


def apply_calibrator(probs: np.ndarray, logn: np.ndarray, coef: np.ndarray) -> np.ndarray:
    z = logit(np.clip(probs, 1e-7, 1.0 - 1e-7))
    lin = np.clip(coef[0] + coef[1] * z + coef[2] * logn[:, None], -30.0, 30.0)
    return expit(lin).clip(1e-7, 1.0 - 1e-7)


def compute_5seed_prop22(
    preds_by_seed: list[dict[str, np.ndarray]],
    y_mat: np.ndarray,
    valid: np.ndarray,
    row_indices: np.ndarray,
    strata: np.ndarray | None,
    m_p: str,
    m_q: str,
) -> dict:
    """Exact 5-seed matched Prop 2.2 decomposition with equal-stratum weights."""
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


def reconcile_study(label: str) -> dict:
    inp = np.load(STAGE / f"{label}_inputs.npz", allow_pickle=False)
    group_ids = inp["group_ids"]
    select_mask = inp["select_mask"]
    strata = inp["strata"] if len(set(inp["strata"].tolist())) > 1 else None
    valid = inp["valid"]
    n_eff = inp["n"].astype(np.float64)
    logn = np.log(np.maximum(n_eff, 1.0) / 99.00990099)

    # Verify CP10k vs log1p(CP10k) equivalence and compute exact log1p labels
    lg_chk = check_log1p_vs_cp10k_mwu(label)
    y_mat = lg_chk["y_log1p"]
    mask_2d = np.broadcast_to(valid[None, :], y_mat.shape)

    # Load all 5 seeds of Suite F & Suite I
    f_keys = list("OHRLIFMNB")
    i_keys = ["RidgeGlobal", "RidgeRowBS", "KernelRet", "BCEMLP", "PosWtMLP"]

    def load_suite(suite_tag: str, keys: list[str], add_derived: bool):
        per_seed_preds = []
        acc = {m: {k: np.zeros(len(group_ids), dtype=np.float64) for k in ("brier", "R", "C", "ap", *[f"P@{b}" for b in BUDGETS])} for m in keys}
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
                for b in BUDGETS:
                    acc[m][f"P@{b}"] += pr[f"P@{b}"] / len(SEEDS)
        return per_seed_preds, acc

    f_preds, f_rows = load_suite("suiteF", f_keys, True)
    i_preds, i_rows = load_suite("suiteI", i_keys, False)

    pools = [
        ("F-9", f_preds, f_rows, f_keys, True),
        ("F-4", f_preds, f_rows, ["O", "M", "N", "B"], True),
        ("F-2", f_preds, f_rows, ["O", "B"], False),
        ("I-5", i_preds, i_rows, i_keys, True),
        ("I-4", i_preds, i_rows, ["RidgeGlobal", "KernelRet", "BCEMLP", "PosWtMLP"], False),
    ]

    sel_idx = np.flatnonzero(select_mask)
    eval_idx = np.flatnonzero(~select_mask)

    reconciled_pools = {}
    for pname, spreds, rdict, cands, is_primary in pools:
        p_out = {"by_budget": {}, "stability_100splits": {}}
        for bk in BUDGETS:
            alpha = 0.05 if bk == 10 else (0.05 / 4.0)
            # Exact locked seed 20261216 (zero offset)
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
                "aggregate_pk_tied_on_S": aud.aggregate_pk_tied_on_S,
                "rowwise_pk_identical_on_S": aud.rowwise_pk_identical_on_S,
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
            # 6-primary-comparison Bonferroni sensitivity (alpha = 0.05/6, 99.17% CI)
            if bk == 10 and is_primary:
                aud_bon6 = isolated_selection_audit(
                    rdict, group_ids=group_ids, select_mask=select_mask, candidate_models=cands,
                    budget_k=10, strata=strata, n_boot=50000, seed=LOCKED_SEED, alpha=0.05 / 6.0,
                )
                entry["ci_bonf6_pk_vs_brier"] = list(aud_bon6.ci_pk_vs_brier)
                entry["ci_bonf6_delta_brier"] = list(aud_bon6.ci_delta_brier)
                # Matched 5-seed Prop 2.2 decomposition on both S and E
                mp, mb = aud.selected_by_pk, aud.selected_by_brier
                entry["prop22_5seed_on_S"] = compute_5seed_prop22(spreds, y_mat, valid, sel_idx, strata, mp, mb)
                entry["prop22_5seed_on_E"] = compute_5seed_prop22(spreds, y_mat, valid, eval_idx, strata, mp, mb)

                # Isolated S -> E monotone post-hoc calibration intervention on m_P10
                cal_res = {}
                for cal_name, use_ln in [("platt2_S", False), ("logit_logn3_S", True)]:
                    c_b = np.zeros(len(eval_idx))
                    c_r = np.zeros(len(eval_idx))
                    c_c = np.zeros(len(eval_idx))
                    c_p10 = np.zeros(len(eval_idx))
                    c_ap = np.zeros(len(eval_idx))
                    max_p10_shift = 0.0
                    for sd_i, sdict in enumerate(spreds):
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
                            c_ap[j_e] += prof_c.ap / len(SEEDS)
                    # Equal-stratum weights on E
                    if strata is None:
                        w_e = np.full(len(eval_idx), 1.0 / len(eval_idx))
                    else:
                        u_s, inv_s, cnt_s = np.unique(strata[eval_idx], return_inverse=True, return_counts=True)
                        w_e = 1.0 / (len(u_s) * cnt_s[inv_s])
                    raw_b_E = rdict[mp]["brier"][eval_idx]
                    mb_b_E = rdict[mb]["brier"][eval_idx]
                    ci_vs_raw = _paired_group_bootstrap_ci(c_b - raw_b_E, group_ids[eval_idx], None if strata is None else strata[eval_idx], n_boot=20000, seed=LOCKED_SEED)
                    ci_vs_mb = _paired_group_bootstrap_ci(c_b - mb_b_E, group_ids[eval_idx], None if strata is None else strata[eval_idx], n_boot=20000, seed=LOCKED_SEED)
                    cal_res[cal_name] = {
                        "target_model": mp,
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
                        "AP_after": float(np.dot(w_e, c_ap)),
                        "max_row_p10_clipping_shift": float(max_p10_shift),
                    }
                entry["calibration_intervention_S_to_E"] = cal_res
            p_out["by_budget"][f"k={bk}"] = entry

        # 100-split cluster-grouped selection stability diagnostic at k=10 (post-hoc)
        uniq_g = np.unique(group_ids)
        n_half = len(uniq_g) // 2
        rng_st = np.random.default_rng(2026121601)
        pair_counts: dict[str, int] = {}
        stab_hits = []
        for _ in range(100):
            perm = rng_st.permutation(uniq_g)
            s_set = set(perm[:n_half].tolist())
            sm = np.array([g in s_set for g in group_ids], dtype=bool)
            # Fast point-only selection (no inner bootstrap needed for stability frequency)
            w_s = np.full(sm.sum(), 1.0 / sm.sum()) if strata is None else (lambda u, inv, c: 1.0 / (len(u) * c[inv]))(*np.unique(strata[sm], return_inverse=True, return_counts=True))
            w_e = np.full((~sm).sum(), 1.0 / (~sm).sum()) if strata is None else (lambda u, inv, c: 1.0 / (len(u) * c[inv]))(*np.unique(strata[~sm], return_inverse=True, return_counts=True))
            mb_s = min(cands, key=lambda m: float(np.dot(w_s, rdict[m]["brier"][sm])))
            mp_s = max(cands, key=lambda m: float(np.dot(w_s, rdict[m]["P@10"][sm])))
            pk = f"{mb_s}->{mp_s}"
            pair_counts[pk] = pair_counts.get(pk, 0) + 1
            stab_hits.append(10.0 * float(np.dot(w_e, rdict[mp_s]["P@10"][~sm] - rdict[mb_s]["P@10"][~sm])))
        p_out["stability_100splits"] = {
            "pair_counts_brier_to_p10": pair_counts,
            "mean_extra_hits": float(np.mean(stab_hits)),
            "median_extra_hits": float(np.median(stab_hits)),
            "iqr_extra_hits": [float(np.quantile(stab_hits, 0.25)), float(np.quantile(stab_hits, 0.75))],
            "frac_strictly_positive": float(np.mean(np.array(stab_hits) > 1e-12)),
        }
        reconciled_pools[pname] = p_out
        if is_primary:
            e10 = p_out["by_budget"]["k=10"]
            p22E = e10["prop22_5seed_on_E"]
            cal2 = e10["calibration_intervention_S_to_E"]["platt2_S"]
            print(
                f"  [{label} {pname} k=10 LOCKED] {e10['selected_by_brier']}->{e10['selected_by_pk']}: "
                f"hits={e10['extra_hits_pk_vs_brier']:+.3f} CI95={np.round(e10['ci_pk_vs_brier'],3).tolist()} "
                f"Bonf6={np.round(e10['ci_bonf6_pk_vs_brier'],3).tolist()} | "
                f"5s-Prop2.2(E): dB={p22E['delta_brier_5seed']*1e3:+.2f} (dR={p22E['delta_rate_5seed']*1e3:+.2f}, S={p22E['spread_shape_5seed']*1e3:+.2f}, A={p22E['order_term_5seed']*1e3:+.2f}, Ale10={p22E['order_contrib_le_10']*1e3:+.4f}, w10={p22E['top10_weight_share_pct']:.2f}%) | "
                f"Calib2(E): B {cal2['brier_before']:.4f}->{cal2['brier_after']:.4f} (vs mB {cal2['brier_m_brier']:.4f}), max_P10_shift={cal2['max_row_p10_clipping_shift']:.1e}",
                flush=True,
            )

    # Sci-Plex3 context-susceptibility & drug-specificity diagnostics
    extra_diag = {}
    if label == "sciplex3":
        # 1. Distinct gene rankings per model, line, seed (seed 11)
        distinct_ranks = {}
        for m in f_keys:
            per_line = {}
            for ln in sorted(set(strata.tolist())):
                ix_ln = np.flatnonzero(strata == ln)
                sigs = {tuple(np.argsort(-f_preds[0][m][i, valid], kind="mergesort")[:20].tolist()) for i in ix_ln}
                per_line[ln] = len(sigs)
            distinct_ranks[m] = per_line
        for m in i_keys:
            per_line = {}
            for ln in sorted(set(strata.tolist())):
                ix_ln = np.flatnonzero(strata == ln)
                sigs = {tuple(np.argsort(-i_preds[0][m][i, valid], kind="mergesort")[:20].tolist()) for i in ix_ln}
                per_line[ln] = len(sigs)
            distinct_ranks[m] = per_line

        # 2. Context-only empirical frequency baseline trained strictly on S -> evaluated on E
        ctx_emp_p10 = np.zeros(len(eval_idx))
        ctx_emp_brier = np.zeros(len(eval_idx))
        for ln in sorted(set(strata.tolist())):
            s_ln = np.flatnonzero(select_mask & (strata == ln))
            e_ln_pos = [j for j, ri in enumerate(eval_idx) if strata[ri] == ln]
            freq_g = y_mat[s_ln][:, valid].mean(axis=0)
            for j in e_ln_pos:
                ri = eval_idx[j]
                prof = row_rank_profile(freq_g, y_mat[ri, valid])
                ctx_emp_p10[j] = prof.precision_at(10)
                ctx_emp_brier[j] = prof.brier
        # 3. Within-line drug permutation test on E (200 draws) for Attention (N), Operator (O), Direct MLP (B), BCEMLP
        perm_diag = {}
        rng_p = np.random.default_rng(2026121602)
        for m, sp in [("N", f_preds[0]["N"]), ("O", f_preds[0]["O"]), ("B", f_preds[0]["B"]), ("BCEMLP", i_preds[0]["BCEMLP"])]:
            obs_p10 = np.mean([row_rank_profile(sp[ri, valid], y_mat[ri, valid]).precision_at(10) for ri in eval_idx])
            perm_vals = []
            for _ in range(200):
                tot = 0.0
                for ln in sorted(set(strata.tolist())):
                    ix_e = np.flatnonzero((~select_mask) & (strata == ln))
                    shuf = rng_p.permutation(ix_e)
                    tot += np.mean([row_rank_profile(sp[p_i, valid], y_mat[y_i, valid]).precision_at(10) for p_i, y_i in zip(shuf, ix_e)])
                perm_vals.append(tot / 3.0)
            perm_diag[m] = {
                "observed_P10_E_seed11": float(obs_p10),
                "permuted_P10_mean": float(np.mean(perm_vals)),
                "drug_specific_lift_pp": float(100.0 * (obs_p10 - np.mean(perm_vals))),
            }
        extra_diag = {
            "distinct_top20_rankings_per_line_seed11": distinct_ranks,
            "context_only_empirical_S_to_E": {
                "brier_E": float(ctx_emp_brier.mean()),
                "P10_E": float(ctx_emp_p10.mean()),
            },
            "within_line_drug_permutation_200draws": perm_diag,
        }
        print(f"[Sci-Plex3 Context/Specificity] {json.dumps(extra_diag, indent=2)}", flush=True)

    return {
        "log1p_vs_cp10k_check": lg_chk["stats"],
        "pools": reconciled_pools,
        "extra_diagnostics": extra_diag,
    }


def _fast_row_brier_rc_p10(p_mat: np.ndarray, y_mat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact row-wise Brier, R, C, and tie-aware P@10 matching row_rank_profile to <1e-12."""
    n = p_mat.shape[0]
    brier = np.empty(n, dtype=np.float64)
    r_err = np.empty(n, dtype=np.float64)
    c_err = np.empty(n, dtype=np.float64)
    p10 = np.empty(n, dtype=np.float64)
    for i in range(n):
        m = mask[i]
        pv = p_mat[i, m].astype(np.float64)
        yv = y_mat[i, m].astype(np.float64)
        b = float(np.mean((pv - yv) ** 2))
        r = float((pv.mean() - yv.mean()) ** 2)
        brier[i] = b
        r_err[i] = r
        c_err[i] = b - r
        allp = np.sort(pv)
        posp = np.sort(pv[y_mat[i, m]])
        thr = allp[-10]
        a1 = allp.size - np.searchsorted(allp, thr, side="right")
        a2 = allp.size - np.searchsorted(allp, thr, side="left")
        p1 = posp.size - np.searchsorted(posp, thr, side="right")
        p2 = posp.size - np.searchsorted(posp, thr, side="left")
        p10[i] = (p1 + (p2 - p1) * (10 - a1) / (a2 - a1)) / 10.0
    return brier, r_err, c_err, p10


def run_tahoe_5050_calibration_intervention() -> dict:
    """Isolated S -> E monotone post-hoc calibration intervention on Tahoe 50/50 split.
    Fits platt2_S and logit_logn3_S strictly on the 189 S compounds for O (F-2 P@10 winner)
    and N (F-9 P@10 winner), evaluates on the 190 E compounds against raw and Brier winners (B, R).
    """
    R2 = BASE / "revision_20261215_r2"
    sys.path.insert(0, str(R5 / "shared_code"))
    from diagnostics import structural

    TAHOE_LINES = ["CVCL_0459", "CVCL_1239", "CVCL_1094", "CVCL_1577", "CVCL_1547", "CVCL_0480"]
    ix = pd.read_csv(R5 / "r4/study_index.csv")
    coeff = pd.read_csv(R5 / "r4/coefficients.csv", float_precision="round_trip")
    b0 = float(np.load(R2 / "metadata/A.npz")["default"])

    # Exact same deterministic 50/50 compound split as r6_recompute_r5_and_tahoe.py
    c_order = sorted(range(379), key=lambda c: hashlib.sha256(f"Tahoe-R6-Split|{c}".encode()).hexdigest())
    sel_comps = set(c_order[:189])

    # Load per-line metadata, y, mask, logn
    lines_data = {}
    e_groups_all = []
    e_strata_all = []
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
        lines_data[ln] = {
            "idx": idx, "perts": perts, "n_vec": n_vec, "logn": logn,
            "mask": mask, "y_mat": y_mat, "sel_mask": sm,
        }
        e_groups_all.append(perts[~sm])
        e_strata_all.append(np.full(int((~sm).sum()), ln, dtype=object))

    e_groups = np.concatenate(e_groups_all)
    e_strata = np.concatenate(e_strata_all)
    u_s, inv_s, cnt_s = np.unique(e_strata, return_inverse=True, return_counts=True)
    w_e = 1.0 / (len(u_s) * cnt_s[inv_s])
    n_e_tot = len(e_groups)

    # Accumulate 5-seed row-level metrics on E for O, N, B, R and calibrated variants
    acc = {}
    for k in ("O", "N", "B", "R", "O_platt2", "O_logn3", "N_platt2", "N_logn3"):
        acc[k] = {m: np.zeros(n_e_tot, dtype=np.float64) for m in ("brier", "R", "C", "p10")}
    max_shift = {"O_platt2": 0.0, "O_logn3": 0.0, "N_platt2": 0.0, "N_logn3": 0.0}

    for sd in SEEDS:
        # Step A: gather pooled S arrays across all 6 lines for fitting monotone calibrator on S
        s_probs = {"O": [], "N": []}
        s_logn = []
        s_y = []
        s_mask = []
        line_mats = {}
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            op_p, ev = structural(np.load(R4 / "panel" / f"{ln}_{sd}.npz"), ld["n_vec"])
            extra = np.load(R5 / "stage/pred" / f"{ln}_{sd}.npz")
            u = coeff[(coeff.seed == sd) & (coeff["head"] == "A") & (coeff.col == "cal_nr") & (coeff.loss == "Brier")].iloc[0]
            r_p = expit(u.intercept + u.score * ev + u.logn * ld["logn"][:, None]).clip(1e-7, 1.0 - 1e-7)
            line_mats[ln] = {"O": op_p, "N": extra["N"], "B": extra["B"], "R": r_p}
            sm = ld["sel_mask"]
            # Subsample evenly across lines (50k per line -> 300k total across 6 lines) for exact equal-line S fit
            for mk in ("O", "N"):
                s_probs[mk].append(line_mats[ln][mk][sm])
            s_logn.append(ld["logn"][sm])
            s_y.append(ld["y_mat"][sm])
            s_mask.append(ld["mask"][sm])

        # Fit global monotone calibrators strictly on S (equal-line stratified subsample of 240k entries)
        coefs = {}
        for mk in ("O", "N"):
            z_parts, y_parts, ln_parts = [], [], []
            rng_sub = np.random.default_rng(1000 + sd)
            for li in range(len(TAHOE_LINES)):
                pm_l, ym_l, mm_l, lnl = s_probs[mk][li], s_y[li], s_mask[li], s_logn[li]
                pf = np.clip(pm_l[mm_l], 1e-7, 1.0 - 1e-7)
                zf = logit(pf)
                yf = ym_l[mm_l].astype(np.float64)
                lnf = np.broadcast_to(lnl[:, None], pm_l.shape)[mm_l]
                ix_s = rng_sub.choice(len(yf), min(40000, len(yf)), replace=False)
                z_parts.append(zf[ix_s])
                y_parts.append(yf[ix_s])
                ln_parts.append(lnf[ix_s])
            z_all = np.concatenate(z_parts)
            y_all = np.concatenate(y_parts)
            ln_all = np.concatenate(ln_parts)
            mu, sd_z = float(z_all.mean()), float(z_all.std()) + 1e-8
            zs = (z_all - mu) / sd_z
            for cname, use_ln in [("platt2", False), ("logn3", True)]:
                if use_ln:
                    X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs, ln_all]))
                    bounds = [(None, None), (1e-6, None), (None, None)]
                    x0 = np.array([0.0, 1.0, 0.0])
                else:
                    X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs]))
                    bounds = [(None, None), (1e-6, None)]
                    x0 = np.array([0.0, 1.0])
                def _obj(v):
                    lin = np.clip(v @ X, -30.0, 30.0)
                    pr = expit(lin)
                    err = pr - y_all
                    return float(np.mean(err * err)), (X @ (2.0 * err * pr * (1.0 - pr))) / len(y_all)
                opt = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-13})
                v = opt.x.copy()
                v[0] -= mu * v[1] / sd_z
                v[1] /= sd_z
                coefs[(mk, cname)] = np.array([v[0], v[1], 0.0 if not use_ln else v[2]], dtype=np.float64)

        # Evaluate raw and calibrated models on E
        pos = 0
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            em = ~ld["sel_mask"]
            ne = int(em.sum())
            y_e, m_e, ln_e = ld["y_mat"][em], ld["mask"][em], ld["logn"][em]
            raw_p10 = {}
            for mk in ("O", "N", "B", "R"):
                b, r, c, p10 = _fast_row_brier_rc_p10(line_mats[ln][mk][em], y_e, m_e)
                raw_p10[mk] = p10
                acc[mk]["brier"][pos:pos+ne] += b / len(SEEDS)
                acc[mk]["R"][pos:pos+ne] += r / len(SEEDS)
                acc[mk]["C"][pos:pos+ne] += c / len(SEEDS)
                acc[mk]["p10"][pos:pos+ne] += p10 / len(SEEDS)
            for mk in ("O", "N"):
                for cname in ("platt2", "logn3"):
                    p_cal = apply_calibrator(line_mats[ln][mk][em], ln_e, coefs[(mk, cname)])
                    b, r, c, p10 = _fast_row_brier_rc_p10(p_cal, y_e, m_e)
                    ck = f"{mk}_{cname}"
                    max_shift[ck] = max(max_shift[ck], float(np.max(np.abs(p10 - raw_p10[mk]))))
                    acc[ck]["brier"][pos:pos+ne] += b / len(SEEDS)
                    acc[ck]["R"][pos:pos+ne] += r / len(SEEDS)
                    acc[ck]["C"][pos:pos+ne] += c / len(SEEDS)
                    acc[ck]["p10"][pos:pos+ne] += p10 / len(SEEDS)
            pos += ne

    # Summarize Tahoe F-2 (O vs B) and F-9 (N vs R)
    out_t = {}
    for pool_tag, mp, mb in [("F-2", "O", "B"), ("F-9", "N", "R")]:
        pool_res = {}
        for cname in ("platt2", "logn3"):
            ck = f"{mp}_{cname}"
            ci_raw = _paired_group_bootstrap_ci(acc[ck]["brier"] - acc[mp]["brier"], e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)
            ci_mb = _paired_group_bootstrap_ci(acc[ck]["brier"] - acc[mb]["brier"], e_groups, e_strata, n_boot=20000, seed=LOCKED_SEED)
            pool_res[f"{cname}_S"] = {
                "target_model": mp,
                "brier_winner": mb,
                "brier_before": float(np.dot(w_e, acc[mp]["brier"])),
                "brier_after": float(np.dot(w_e, acc[ck]["brier"])),
                "brier_m_brier": float(np.dot(w_e, acc[mb]["brier"])),
                "delta_brier_vs_before": float(np.dot(w_e, acc[ck]["brier"] - acc[mp]["brier"])),
                "ci95_vs_before": list(ci_raw),
                "delta_brier_vs_m_brier": float(np.dot(w_e, acc[ck]["brier"] - acc[mb]["brier"])),
                "ci95_vs_m_brier": list(ci_mb),
                "R_before": float(np.dot(w_e, acc[mp]["R"])),
                "R_after": float(np.dot(w_e, acc[ck]["R"])),
                "C_before": float(np.dot(w_e, acc[mp]["C"])),
                "C_after": float(np.dot(w_e, acc[ck]["C"])),
                "P10_before": float(np.dot(w_e, acc[mp]["p10"])),
                "P10_after": float(np.dot(w_e, acc[ck]["p10"])),
                "max_row_p10_clipping_shift": max_shift[ck],
            }
            print(
                f"[Tahoe 50/50 Calib {pool_tag} {ck}] Brier {pool_res[f'{cname}_S']['brier_before']:.4f}->{pool_res[f'{cname}_S']['brier_after']:.4f} "
                f"(vs {mb} {pool_res[f'{cname}_S']['brier_m_brier']:.4f}, diff={pool_res[f'{cname}_S']['delta_brier_vs_m_brier']:+.4f} CI95={np.round(ci_mb,4).tolist()}), "
                f"P10 {pool_res[f'{cname}_S']['P10_before']*100:.2f}%->{pool_res[f'{cname}_S']['P10_after']*100:.2f}%, max_shift={max_shift[ck]:.1e}",
                flush=True,
            )
        out_t[pool_tag] = pool_res
    return out_t


def main() -> None:
    t0 = time.time()
    seal_res = verify_seal(R6, check_source_h5ad=True)
    print(f"[SELF-CONTAINED SEAL VERIFIER PASSED] {seal_res}", flush=True)

    out = {
        "seal_verification": seal_res,
        "perturbench_sensitivity_reconciled": {
            "norman19": reconcile_study("norman19"),
            "sciplex3": reconcile_study("sciplex3"),
        },
        "tahoe_5050_calibration_intervention": run_tahoe_5050_calibration_intervention(),
    }
    (OUT / "r6_perturbench_reconciled.json").write_text(json.dumps(out, indent=2))
    print(f"\n[{time.time()-t0:.1f}s] PERTURBENCH + TAHOE CALIBRATION RECONCILIATION COMPLETE!")


if __name__ == "__main__":
    main()
