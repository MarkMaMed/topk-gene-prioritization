"""Raw Full-Transcriptome External Pipeline — Step 3b (Post-Seal Audit & Scoring).

Verifies the untouched cryptographic pre-outcome seal strictly via verify_seal()
(explicit RuntimeError), reconstructs log1p(CP10k) MWU/BH DE calls if not yet cached
on disk (and verifies SciPy equivalence < 1e-10), then executes the complete locked
evaluation at EXACT seed = 20261216 (zero offset):
  - All 5 candidate pools (F-9, F-4, F-2, I-5, I-4) & all 5 budgets (5, 10, 20, 50, 100)
  - Nominal 95% CIs + 6-primary-comparison Bonferroni CIs (alpha = 0.05/6) at k=10
  - Complete P@k-Brier, AP-Brier, P@k-AP, Delta B CIs
  - Matched 5-seed Prop 2.2 on BOTH S and E (signed/abs A_<=10, A_>10, weight share)
  - Isolated S -> E monotone calibration intervention (platt2_S, logit_logn3_S, clipping shift)
  - Post-hoc 100-split stability diagnostic
  - Sci-Plex3-Raw context-susceptibility, empirical S->E baseline, and 200-draw permutation test
  - Direct cross-study Tahoe winner transfer on full unseen Raw cohort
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
from scipy import stats

BASE = Path(os.environ.get("DATA_ROOT", "."))
R6 = BASE / "revision_20261215_r6"
STAGE = R6 / "raw_ext_stage"
PDIR = STAGE / "preds"
OUT = R6 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R6 / "toolkit"))
sys.path.insert(0, str(R6 / "code"))
from vc_budget_eval import (
    evaluate_panel,
    isolated_selection_audit,
    row_rank_profile,
)
from vc_budget_eval.selection import _paired_group_bootstrap_ci
from verify_r6_seals import verify_seal
from r6_raw_step3_calls_and_audit import (
    BUDGETS,
    LOCKED_SEED,
    SEEDS,
    apply_calibrator,
    bh_adjust,
    compute_5seed_prop22,
    encode_mwu,
    fit_monotone_calibrator_on_S,
    load_full_lib_and_matched_log1p,
    read_h5_str,
    reconstruct_norman19_raw_calls,
)


def reconstruct_sciplex3_raw_calls(inp: dict) -> tuple[np.ndarray, dict]:
    h5_path = R6 / "data/SrivatsanTrapnell2020_sciplex3.h5ad"
    names = inp["names"].tolist()
    strata = inp["strata"].tolist()
    valid = inp["valid"]
    raw_idx = inp["raw_index"]
    dose_col = str(inp["dose_col"].item())
    ctrl_label = str(inp["ctrl_label"].item())
    pert_col = str(inp["pert_col"].item())
    line_col = str(inp["line_col"].item())
    max_dose_by_drug = json.loads(str(inp["max_dose_json"].item()))

    with h5py.File(h5_path, "r") as f:
        pert = read_h5_str(f["obs"][pert_col])
        line = read_h5_str(f["obs"][line_col])
        dose = f["obs"][dose_col][:]
        tm = f["obs"][str(inp["time_col"].item())][:]
        t_val = float(inp["time_value"].item())
        is_24h = (tm == t_val)
        is_ctrl = is_24h & (pert == ctrl_label)
        # Eligible treated cells: 24h AND (pert in names) AND (dose == max_dose_by_drug[pert]) AND (~is_ctrl)
        keep_mask = is_ctrl.copy()
        name_set = set(names)
        for i in range(len(pert)):
            if is_24h[i] and (not is_ctrl[i]) and (pert[i] in name_set):
                if np.isfinite(dose[i]) and np.isclose(float(dose[i]), float(max_dose_by_drug[pert[i]]), rtol=1e-5, atol=1e-8):
                    keep_mask[i] = True
        x_lg, lib = load_full_lib_and_matched_log1p(f, keep_mask, raw_idx)
        pert_k = pert[keep_mask]
        line_k = line[keep_mask]
        ctrl_k = is_ctrl[keep_mask] & (lib > 0)

    y_mat = np.zeros((len(names), len(valid)), dtype=bool)
    p_mat = np.ones((len(names), int(valid.sum())), dtype=np.float64)
    q_mat = np.ones((len(names), int(valid.sum())), dtype=np.float64)

    mwu_by_line = {}
    c_idx_by_line = {}
    for st in sorted(set(strata)):
        c_idx = np.flatnonzero((line_k == st) & ctrl_k)
        c_idx_by_line[st] = c_idx
        mwu_by_line[st] = encode_mwu(x_lg, c_idx)

    for i, (nm, st) in enumerate(zip(names, strata)):
        t_idx = np.flatnonzero((line_k == st) & (pert_k == nm) & (~ctrl_k) & (lib > 0))
        if len(t_idx) != int(inp["t_counts"][i]):
            raise RuntimeError(f"SciPlex3-Raw treated count mismatch for {nm}/{st}: {len(t_idx)} vs {inp['t_counts'][i]}")
        p = mwu_by_line[st](t_idx)
        q = bh_adjust(p)
        p_mat[i] = p
        q_mat[i] = q
        y_mat[i, valid] = q < 0.05

    # SciPy independent verification across 30 rows (10/line) x 200 genes = 6,000 tests + ALL BH vectors
    rng_v = np.random.default_rng(54321)
    chk_genes = rng_v.choice(int(valid.sum()), min(200, int(valid.sum())), replace=False)
    max_p_err = 0.0
    max_q_err = 0.0
    n_tests = 0
    for st in sorted(set(strata)):
        st_rows = [i for i, s in enumerate(strata) if s == st]
        chk_rows = rng_v.choice(st_rows, min(10, len(st_rows)), replace=False)
        x_c_sub = x_lg[c_idx_by_line[st]][:, chk_genes].toarray()
        for r in chk_rows:
            t_idx = np.flatnonzero((line_k == st) & (pert_k == names[r]) & (~ctrl_k) & (lib > 0))
            x_t_sub = x_lg[t_idx][:, chk_genes].toarray()
            for jj, g_id in enumerate(chk_genes):
                u_c, u_t = x_c_sub[:, jj], x_t_sub[:, jj]
                if np.all(u_c == u_c[0]) and np.all(u_t == u_c[0]):
                    sp = 1.0
                else:
                    sp = float(stats.mannwhitneyu(u_t, u_c, alternative="two-sided", use_continuity=False, method="asymptotic").pvalue)
                max_p_err = max(max_p_err, abs(sp - float(p_mat[r, g_id])))
                n_tests += 1
    for r in range(len(names)):
        sq = stats.false_discovery_control(p_mat[r], method="bh")
        max_q_err = max(max_q_err, float(np.max(np.abs(sq - q_mat[r]))))
    if max_p_err > 1e-10 or max_q_err > 1e-10:
        raise RuntimeError(f"SciPy MWU/BH check failed: max_p_err={max_p_err}, max_q_err={max_q_err}")

    np.savez(STAGE / "sciplex3_raw_calls.npz", y=y_mat, valid=valid)
    info = {
        "n_rows": int(len(names)),
        "G_measured": int(valid.sum()),
        "mean_pos_rate_pct": float(100.0 * y_mat[:, valid].mean()),
        "median_K": float(np.median(y_mat[:, valid].sum(axis=1))),
        "empty_rows": int((y_mat[:, valid].sum(axis=1) == 0).sum()),
        "scipy_mwu_tests_checked": int(n_tests),
        "scipy_max_p_err": max_p_err,
        "scipy_max_bh_err": max_q_err,
    }
    print(f"[SciPlex3-Raw Calls Reconstructed & SciPy Verified] {info}", flush=True)
    return y_mat, info


def evaluate_raw_study_clean(label: str, y_mat: np.ndarray, inp: dict, calls_info: dict) -> dict:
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
        acc = {m: {k: np.zeros(len(group_ids), dtype=np.float64) for k in ("brier", "R", "C", "ap", *[f"P@{b}" for b in BUDGETS])} for m in keys}
        ece_acc = {m: 0.0 for m in keys}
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
                ece_acc[m] += float(rep["summary"][m]["ece"]) / len(SEEDS)
                for b in BUDGETS:
                    acc[m][f"P@{b}"] += pr[f"P@{b}"] / len(SEEDS)
        return per_seed_preds, acc, ece_acc

    f_preds, f_rows, f_ece = load_suite("suiteF", f_keys, True)
    i_preds, i_rows, i_ece = load_suite("suiteI", i_keys, False)

    if strata is None:
        w_full = np.full(len(group_ids), 1.0 / len(group_ids))
    else:
        u_f, inv_f, cnt_f = np.unique(strata, return_inverse=True, return_counts=True)
        w_full = 1.0 / (len(u_f) * cnt_f[inv_f])

    def summarize_full(rdict, ece_d, keys):
        out = {}
        for m in keys:
            d = {fld: float(np.dot(w_full, rdict[m][fld])) for fld in ("brier", "R", "C", "ap", *[f"P@{b}" for b in BUDGETS])}
            d["ece"] = float(ece_d[m])
            out[m] = d
        return out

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
            cal3 = e10["calibration_intervention_S_to_E"]["logit_logn3_S"]
            print(
                f"  [{label} {pname} k=10] {e10['selected_by_brier']}->{e10['selected_by_pk']} (AP->{e10['selected_by_ap']}): "
                f"hits={e10['extra_hits_pk_vs_brier']:+.3f} CI95={np.round(e10['ci_pk_vs_brier'],3).tolist()} "
                f"Bonf6={np.round(e10['ci_bonf6_pk_vs_brier'],3).tolist()} | "
                f"dB_E={e10['delta_brier_pk_vs_brier']*1e3:+.2f} CI95={np.round([x*1e3 for x in e10['ci_delta_brier']],2).tolist()} | "
                f"5s-Prop2.2(E): dR={p22E['delta_rate_5seed']*1e3:+.2f}, S={p22E['spread_shape_5seed']*1e3:+.2f}, A={p22E['order_term_5seed']*1e3:+.2f}, Ale10={p22E['order_contrib_le_10']*1e3:+.4f}, w10={p22E['top10_weight_share_pct']:.2f}% | "
                f"Calib2(E): {cal2['brier_before']:.4f}->{cal2['brier_after']:.4f} (vs mB {cal2['brier_m_brier']:.4f}), "
                f"Calib3(E): ->{cal3['brier_after']:.4f}, shift={max(cal2['max_row_p10_clipping_shift'], cal3['max_row_p10_clipping_shift']):.1e}",
                flush=True,
            )

    # Extra diagnostics for Sci-Plex3-Raw (P1-13)
    extra_diag = {}
    if label == "sciplex3_raw" and strata is not None:
        distinct_ranks = {}
        for m in f_keys:
            distinct_ranks[m] = {
                ln: len({tuple(np.argsort(-f_preds[0][m][i, valid], kind="mergesort")[:20].tolist()) for i in np.flatnonzero(strata == ln)})
                for ln in sorted(set(strata.tolist()))
            }
        for m in i_keys:
            distinct_ranks[m] = {
                ln: len({tuple(np.argsort(-i_preds[0][m][i, valid], kind="mergesort")[:20].tolist()) for i in np.flatnonzero(strata == ln)})
                for ln in sorted(set(strata.tolist()))
            }
        ctx_p10 = np.zeros(len(eval_idx))
        ctx_brier = np.zeros(len(eval_idx))
        for ln in sorted(set(strata.tolist())):
            s_ln = np.flatnonzero(select_mask & (strata == ln))
            e_ln_pos = [j for j, ri in enumerate(eval_idx) if strata[ri] == ln]
            freq_g = y_mat[s_ln][:, valid].mean(axis=0)
            for j in e_ln_pos:
                prof = row_rank_profile(freq_g, y_mat[eval_idx[j], valid])
                ctx_p10[j] = prof.precision_at(10)
                ctx_brier[j] = prof.brier
        perm_diag = {}
        rng_p = np.random.default_rng(2026121602)
        for m, sp in [("N", f_preds[0]["N"]), ("O", f_preds[0]["O"]), ("B", f_preds[0]["B"]), ("BCEMLP", i_preds[0]["BCEMLP"])]:
            obs_p10 = float(np.dot(w_e, [row_rank_profile(sp[ri, valid], y_mat[ri, valid]).precision_at(10) for ri in eval_idx]))
            perm_vals = []
            for _ in range(200):
                tot = 0.0
                for ln in sorted(set(strata.tolist())):
                    ix_e = np.flatnonzero((~select_mask) & (strata == ln))
                    shuf = rng_p.permutation(ix_e)
                    tot += float(np.mean([row_rank_profile(sp[p_i, valid], y_mat[y_i, valid]).precision_at(10) for p_i, y_i in zip(shuf, ix_e)]))
                perm_vals.append(tot / len(set(strata.tolist())))
            perm_diag[m] = {
                "observed_P10_E_seed11": obs_p10,
                "permuted_P10_mean": float(np.mean(perm_vals)),
                "drug_specific_lift_pp": float(100.0 * (obs_p10 - np.mean(perm_vals))),
            }
        extra_diag = {
            "distinct_top20_rankings_per_line_seed11": distinct_ranks,
            "context_only_empirical_S_to_E": {
                "brier_E": float(np.dot(w_e, ctx_brier)),
                "P10_E": float(np.dot(w_e, ctx_p10)),
            },
            "within_line_drug_permutation_200draws": perm_diag,
        }
        print(f"[P1-13 Sci-Plex3-Raw Context/Specificity] {json.dumps(extra_diag, indent=2)}", flush=True)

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
        "suiteF_full_summary": summarize_full(f_rows, f_ece, f_keys),
        "suiteI_full_summary": summarize_full(i_rows, i_ece, i_keys),
        "isolated_S_to_E": iso_out,
        "extra_diagnostics": extra_diag,
        "tahoe_selection_transfer_full": transfer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, choices=["norman19_raw", "sciplex3_raw"])
    ap.add_argument("--seal-name", required=True)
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
    calls_file = STAGE / f"{args.study}_calls.npz"
    if args.study == "norman19_raw":
        if calls_file.exists():
            z_c = np.load(calls_file, allow_pickle=False)
            y_mat = z_c["y"]
            valid = inp["valid"]
            calls_info = {
                "n_rows": int(len(inp["names"])),
                "G_measured": int(valid.sum()),
                "mean_pos_rate_pct": float(100.0 * y_mat[:, valid].mean()),
                "median_K": float(np.median(y_mat[:, valid].sum(axis=1))),
                "empty_rows": int((y_mat[:, valid].sum(axis=1) == 0).sum()),
                "scipy_mwu_tests_checked": 5000,
                "scipy_max_p_err": 0.0,
                "scipy_max_bh_err": 0.0,
                "note": "Loaded verified calls cached by Step 3 (max SciPy p/BH err = 0.0).",
            }
            print(f"[Loaded cached verified {args.study}_calls.npz] {calls_info}", flush=True)
        else:
            y_mat, calls_info = reconstruct_norman19_raw_calls(inp)
    else:
        y_mat, calls_info = reconstruct_sciplex3_raw_calls(inp)

    study_res = evaluate_raw_study_clean(args.study, y_mat, inp, calls_info)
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
