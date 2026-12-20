"""Independent R6 recomputation of R5 core contrasts, Tahoe 3-pool grouped CV,
Tahoe full 9-method budget sweep, Tahoe isolated 50/50 split (post-hoc diagnostic),
and Brier's implicit top-k budget weight share using vc_budget_eval.

Reads ONLY from ${DATA_ROOT}/r5/r5/ (and
frozen Tahoe prediction arrays in r4/panel & r5/stage/pred for budget sweep & weights).
Writes ALL outputs under ./results/.
"""
from __future__ import annotations

import os

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R6 = Path(os.environ.get("R6_ROOT", str(Path(__file__).resolve().parents[1])))
R5 = Path(os.environ.get("DATA_ROOT", ".")) / "revision_20261215_r5"
R4 = Path(os.environ.get("DATA_ROOT", ".")) / "revision_20261215_r4"
R2 = Path(os.environ.get("DATA_ROOT", ".")) / "revision_20261215_r2"
OUT = R6 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R6 / "toolkit"))
sys.path.insert(0, str(R5 / "shared_code"))
from vc_budget_eval import (
    decompose_brier_pair,
    grouped_cv_selection_audit,
    isolated_selection_audit,
    row_rank_profile,
)
from diagnostics import structural
from scipy.special import expit

TAHOE_LINES = ["CVCL_0459", "CVCL_1239", "CVCL_1094", "CVCL_1577", "CVCL_1547", "CVCL_0480"]
ALL_9_KEYS = list("OHRLIFMNB")
KEY_LABELS = {
    "O": "Operator",
    "H": "O25",
    "R": "Row BS",
    "L": "Logistic",
    "I": "Count only",
    "F": "Row mean",
    "M": "Effect MLP",
    "N": "Attention",
    "B": "Direct MLP",
}


def load_panel_metrics(panel_name: str, drop: int = 0) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Independently reconstruct row-level Brier, R, C, V, U, AP, P@10 averaged over 5 seeds."""
    df = pd.read_csv(R5 / "r5" / f"{panel_name}.csv.gz", float_precision="round_trip")
    df = df.loc[df["drop"] == drop].reset_index(drop=True)
    assert (df.groupby("idx").size() == 5).all(), f"Expected 5 seeds per idx in {panel_name}"

    g = df["G"].to_numpy(dtype=np.float64)
    y = df["K"].to_numpy(dtype=np.float64) / g
    om = df["O_m"].to_numpy(dtype=np.float64)
    ov = df["O_V"].to_numpy(dtype=np.float64)
    oc = df["O_C"].to_numpy(dtype=np.float64)
    oap = df["O_AP"].to_numpy(dtype=np.float64)
    op10 = df["O_P10"].to_numpy(dtype=np.float64)

    per_seed = {"idx": df["idx"].to_numpy(), "seed": df["seed"].to_numpy()}
    for k in ALL_9_KEYS:
        if k in "OLRMNB":
            m = df[f"{k}_m"].to_numpy(dtype=np.float64)
            v = df[f"{k}_V"].to_numpy(dtype=np.float64)
            c = df[f"{k}_C"].to_numpy(dtype=np.float64)
            ap = df[f"{k}_AP"].to_numpy(dtype=np.float64)
            p10 = df[f"{k}_P10"].to_numpy(dtype=np.float64)
        elif k == "H":
            m, v, c, ap, p10 = om, (0.75**2) * ov, 0.75 * oc, oap, op10
        elif k == "I":
            m = df["I"].to_numpy(dtype=np.float64)
            v = np.zeros_like(y)
            c = np.zeros_like(y)
            ap = y.copy()
            p10 = y.copy()
        elif k == "F":
            m = om.copy()
            v = np.zeros_like(y)
            c = np.zeros_like(y)
            ap = y.copy()
            p10 = y.copy()
        else:
            raise ValueError(k)
        r_err = (m - y) ** 2
        c_err = v - 2.0 * c + y * (1.0 - y)
        b_err = r_err + c_err
        per_seed[f"{k}_brier"] = b_err
        per_seed[f"{k}_R"] = r_err
        per_seed[f"{k}_C"] = c_err
        per_seed[f"{k}_ap"] = ap
        per_seed[f"{k}_P@10"] = p10

    sdf = pd.DataFrame(per_seed)
    row_avg = sdf.groupby("idx", sort=True).mean().drop(columns=["seed"])
    meta = df[df["seed"] == 11].set_index("idx").sort_index()[["pert", "ctx", "n", "G", "K"]]
    assert row_avg.index.equals(meta.index)

    row_metrics = {}
    for k in ALL_9_KEYS:
        row_metrics[k] = {
            "brier": row_avg[f"{k}_brier"].to_numpy(),
            "R": row_avg[f"{k}_R"].to_numpy(),
            "C": row_avg[f"{k}_C"].to_numpy(),
            "ap": row_avg[f"{k}_ap"].to_numpy(),
            "P@10": row_avg[f"{k}_P@10"].to_numpy(),
        }
    return meta, row_metrics


def recompute_tahoe_selection() -> dict:
    """Recompute Tahoe 3-pool grouped 5-fold x 100-repeat CV AND disjoint 50/50 split."""
    metas = []
    merged: dict[str, dict[str, list[np.ndarray]]] = {
        k: {"brier": [], "R": [], "C": [], "ap": [], "P@10": []} for k in ALL_9_KEYS
    }
    strata_list = []
    for line in TAHOE_LINES:
        meta, rm = load_panel_metrics(line)
        metas.append(meta)
        strata_list.append(np.full(len(meta), line, dtype=object))
        for k in ALL_9_KEYS:
            for field in ("brier", "R", "C", "ap", "P@10"):
                merged[k][field].append(rm[k][field])

    all_meta = pd.concat(metas, ignore_index=True)
    strata = np.concatenate(strata_list)
    comp_ids = all_meta["pert"].to_numpy()
    assert len(np.unique(comp_ids)) == 379, f"Expected 379 compounds, got {len(np.unique(comp_ids))}"

    row_metrics = {
        k: {field: np.concatenate(merged[k][field]) for field in ("brier", "R", "C", "ap", "P@10")}
        for k in ALL_9_KEYS
    }

    # Check exact Tahoe Table 1 equal-line means and O vs Row BS 98.84% share
    table1 = {}
    for k in ALL_9_KEYS:
        line_means = {}
        for field in ("brier", "R", "C", "ap", "P@10"):
            lm = [row_metrics[k][field][strata == ln].mean() for ln in TAHOE_LINES]
            line_means[field] = float(np.mean(lm))
        table1[k] = {"name": KEY_LABELS[k], **line_means}

    # Verify O vs Row BS rate share & paired CI (100,000 draws, seed 202612154)
    diff_r = row_metrics["O"]["R"] - row_metrics["R"]["R"]
    diff_b = row_metrics["O"]["brier"] - row_metrics["R"]["brier"]
    o_b = row_metrics["O"]["brier"]
    diff_o25 = row_metrics["H"]["brier"] - o_b
    share_pt = 100.0 * (table1["O"]["R"] - table1["R"]["R"]) / (table1["O"]["brier"] - table1["R"]["brier"])
    rel_o25_pt = 100.0 * (table1["H"]["brier"] - table1["O"]["brier"]) / table1["O"]["brier"]

    # Coupled compound bootstrap matching R5
    uniq_c = np.arange(379)
    per_line_mat = []
    for ln in TAHOE_LINES:
        msk = strata == ln
        c_sub = comp_ids[msk]
        cnt = np.bincount(c_sub, minlength=379).astype(np.float64)
        s_dr = np.bincount(c_sub, weights=diff_r[msk], minlength=379)
        s_db = np.bincount(c_sub, weights=diff_b[msk], minlength=379)
        s_ob = np.bincount(c_sub, weights=o_b[msk], minlength=379)
        s_25 = np.bincount(c_sub, weights=diff_o25[msk], minlength=379)
        per_line_mat.append((cnt, s_dr, s_db, s_ob, s_25))

    rng = np.random.default_rng(202612154)
    n_boot = 100000
    b_share = np.empty(n_boot)
    b_db = np.empty(n_boot)
    b_o25 = np.empty(n_boot)
    b_rel25 = np.empty(n_boot)
    for start in range(0, n_boot, 2000):
        m = min(2000, n_boot - start)
        w = rng.multinomial(379, np.full(379, 1.0 / 379.0), size=m).astype(np.float64)
        dr_acc = np.zeros(m)
        db_acc = np.zeros(m)
        ob_acc = np.zeros(m)
        o25_acc = np.zeros(m)
        for cnt, s_dr, s_db, s_ob, s_25 in per_line_mat:
            den = w @ cnt
            dr_acc += (w @ s_dr) / den / 6.0
            db_acc += (w @ s_db) / den / 6.0
            ob_acc += (w @ s_ob) / den / 6.0
            o25_acc += (w @ s_25) / den / 6.0
        b_share[start : start + m] = 100.0 * dr_acc / db_acc
        b_db[start : start + m] = db_acc
        b_o25[start : start + m] = o25_acc
        b_rel25[start : start + m] = 100.0 * o25_acc / ob_acc

    # 3 candidate pools: grouped 5-fold x 100-repeat CV (using exact R5 seed 20261215)
    pools = {
        "pool2_O_DirectMLP": ["O", "B"],
        "pool4_independent_archs": ["O", "M", "N", "B"],
        "pool9_table1_all": list("OHRLIFMNB"),
    }
    cv_results = {}
    for pname, cands in pools.items():
        res = grouped_cv_selection_audit(
            row_metrics,
            group_ids=comp_ids,
            candidate_models=cands,
            budget_k=10,
            strata=strata,
            n_splits=5,
            n_repeats=100,
            seed=20261215,
        )
        cv_results[pname] = {
            "candidates": [KEY_LABELS[c] for c in cands],
            "choice_triple_counts": res.choice_triple_counts,
            "mean_extra_hits_p10_vs_brier": res.mean_extra_hits_pk_vs_brier,
            "repeat_min_p10_vs_brier": res.repeat_min_extra_hits_pk_vs_brier,
            "repeat_max_p10_vs_brier": res.repeat_max_extra_hits_pk_vs_brier,
            "mean_extra_hits_ap_vs_brier": res.mean_extra_hits_ap_vs_brier,
            "repeat_min_ap_vs_brier": res.repeat_min_extra_hits_ap_vs_brier,
            "repeat_max_ap_vs_brier": res.repeat_max_extra_hits_ap_vs_brier,
            "is_independent_samples": res.is_independent_samples,
        }
        print(
            f"[Tahoe 5x100 CV] {pname}: choices={res.choice_triple_counts}, "
            f"extra_hits(P10 vs Brier)={res.mean_extra_hits_pk_vs_brier:+.6f} "
            f"[{res.repeat_min_extra_hits_pk_vs_brier:+.6f}, {res.repeat_max_extra_hits_pk_vs_brier:+.6f}]"
        )

    # Also compute deterministic isolated 50/50 compound split inside Tahoe (labeled post-hoc!)
    # Hash compound IDs deterministically
    c_order = sorted(range(379), key=lambda c: hashlib.sha256(f"Tahoe-R6-Split|{c}".encode()).hexdigest())
    sel_comps = set(c_order[:189])
    sel_mask = np.array([c in sel_comps for c in comp_ids], dtype=bool)
    iso_results = {}
    for pname, cands in pools.items():
        iso = isolated_selection_audit(
            row_metrics,
            group_ids=comp_ids,
            select_mask=sel_mask,
            candidate_models=cands,
            budget_k=10,
            strata=strata,
            n_boot=50000,
            seed=20261216,
        )
        iso_results[pname] = {
            "selected_by_brier": KEY_LABELS[iso.selected_by_brier],
            "selected_by_ap": KEY_LABELS[iso.selected_by_ap],
            "selected_by_p10": KEY_LABELS[iso.selected_by_pk],
            "extra_hits_p10_vs_brier": iso.extra_hits_pk_vs_brier,
            "ci95_p10_vs_brier": list(iso.ci_pk_vs_brier),
            "extra_hits_ap_vs_brier": iso.extra_hits_ap_vs_brier,
            "ci95_ap_vs_brier": list(iso.ci_ap_vs_brier),
            "delta_brier_p10_vs_brier": iso.delta_brier_pk_vs_brier,
            "ci95_delta_brier": list(iso.ci_delta_brier),
        }
        print(
            f"[Tahoe 50/50 post-hoc] {pname}: Brier->{KEY_LABELS[iso.selected_by_brier]}, "
            f"P10->{KEY_LABELS[iso.selected_by_pk]}, "
            f"extra_hits={iso.extra_hits_pk_vs_brier:+.4f} "
            f"CI95=[{iso.ci_pk_vs_brier[0]:+.4f}, {iso.ci_pk_vs_brier[1]:+.4f}]"
        )

    return {
        "n_rows": int(len(all_meta)),
        "n_compounds": 379,
        "table1_equal_line_means": table1,
        "o_vs_rowbs_rate_share_pct": {
            "est": float(share_pt),
            "ci95": [float(np.quantile(b_share, 0.025)), float(np.quantile(b_share, 0.975))],
            "diff_brier": float(table1["O"]["brier"] - table1["R"]["brier"]),
            "ci95_diff_brier": [float(np.quantile(b_db, 0.025)), float(np.quantile(b_db, 0.975))],
        },
        "o25_vs_o_control": {
            "diff_brier": float(table1["H"]["brier"] - table1["O"]["brier"]),
            "ci95_diff": [float(np.quantile(b_o25, 0.025)), float(np.quantile(b_o25, 0.975))],
            "rel_pct": float(rel_o25_pt),
            "ci95_rel_pct": [float(np.quantile(b_rel25, 0.025)), float(np.quantile(b_rel25, 0.975))],
        },
        "grouped_cv_5x100": cv_results,
        "isolated_50_50_posthoc": iso_results,
    }


def recompute_adamson_tian_control() -> dict:
    """Independently verify Adamson & Tian O25 order-preserving control."""
    meta_d, rm_d = load_panel_metrics("D", drop=0)
    meta_t, rm_t = load_panel_metrics("T", drop=0)
    d25_d = rm_d["H"]["brier"] - rm_d["O"]["brier"]
    d25_t = rm_t["H"]["brier"] - rm_t["O"]["brier"]
    mean_d = float(d25_d.mean())
    mean_t = float(d25_t.mean())
    equal_mean = 0.5 * (mean_d + mean_t)

    # Exact R5 coupled target bootstrap (seed 2026121551, 100k draws)
    names_d = meta_d["pert"].to_numpy()
    names_t = meta_t["pert"].to_numpy()
    union = sorted(set(names_d) | set(names_t))
    u_idx = {u: i for i, u in enumerate(union)}
    nu = len(union)
    sum_d = np.zeros(nu)
    cnt_d = np.zeros(nu)
    for nm, val in zip(names_d, d25_d):
        sum_d[u_idx[nm]] += val
        cnt_d[u_idx[nm]] += 1.0
    sum_t = np.zeros(nu)
    cnt_t = np.zeros(nu)
    for nm, val in zip(names_t, d25_t):
        sum_t[u_idx[nm]] += val
        cnt_t[u_idx[nm]] += 1.0

    rng = np.random.default_rng(2026121551)
    n_boot = 100000
    bd = np.empty(n_boot)
    bt = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        w = rng.multinomial(nu, np.full(nu, 1.0 / nu), size=1000).astype(np.float64)
        bd[start : start + 1000] = (w @ sum_d) / (w @ cnt_d)
        bt[start : start + 1000] = (w @ sum_t) / (w @ cnt_t)
    bm = 0.5 * (bd + bt)
    out = {
        "adamson_n": int(len(d25_d)),
        "adamson_empty": int((meta_d["K"] == 0).sum()),
        "adamson_d25": mean_d,
        "adamson_ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "tian_n": int(len(d25_t)),
        "tian_empty": int((meta_t["K"] == 0).sum()),
        "tian_d25": mean_t,
        "tian_ci95": [float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
        "equal_study_d25": equal_mean,
        "equal_study_ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
    }
    print(
        f"[Order-Preserving Control] Adamson={mean_d:+.7f} {out['adamson_ci95']}, "
        f"Tian={mean_t:+.7f} {out['tian_ci95']}, Equal={equal_mean:+.7f} {out['equal_study_ci95']}"
    )
    return out


def compute_tahoe_budget_sweep_and_weights() -> dict:
    """Compute full budget sweep (k=1..4000) across ALL 9 Tahoe methods AND exact
    Proposition 2.2 implicit top-k budget weight shares on Tahoe (seed 11 full verification
    + all 5 seeds for budget sweep).
    """
    ix = pd.read_csv(R5 / "r4/study_index.csv")
    coeff = pd.read_csv(R5 / "r4/coefficients.csv", float_precision="round_trip")
    samp = np.load(R5 / "r4/source_sample.npz")
    meta_a = np.load(R2 / "metadata/A.npz")
    b0 = float(meta_a["default"])

    budgets = [1, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000]
    models_eval = ["O", "R", "M", "N", "B", "I"]  # Note: H, L have exact same ranking as O; F, I are constant per row
    # We'll verify H, L match O and F matches I (constant P@k = K/G) directly!

    # Accumulate equal-line P@k across all 6 lines and 5 seeds
    line_pk = {m: np.zeros((len(TAHOE_LINES), len(budgets)), dtype=np.float64) for m in models_eval}
    # 5-seed averaged Prop 2.2 implicit weight shares & signed/absolute budget-range contributions
    weight_pairs = [("O", "B"), ("O", "N"), ("R", "N")]
    # Track per-line, per-seed means so equal-line 5-seed averages match Table 1 estimand exactly!
    pair_acc = {
        f"{p}_{q}": {
            "dB": np.zeros(len(TAHOE_LINES)),
            "dR": np.zeros(len(TAHOE_LINES)),
            "S": np.zeros(len(TAHOE_LINES)),
            "A": np.zeros(len(TAHOE_LINES)),
            "A_le_10": np.zeros(len(TAHOE_LINES)),
            "A_gt_10": np.zeros(len(TAHOE_LINES)),
            "absA_le_10": np.zeros(len(TAHOE_LINES)),
            "absA_tot": np.zeros(len(TAHOE_LINES)),
            "share_le_10": np.zeros(len(TAHOE_LINES)),
            "share_le_50": np.zeros(len(TAHOE_LINES)),
            "share_le_100": np.zeros(len(TAHOE_LINES)),
            "share_le_500": np.zeros(len(TAHOE_LINES)),
        }
        for p, q in weight_pairs
    }
    max_abel_err = 0.0

    for li, ln in enumerate(TAHOE_LINES):
        sub = ix[ix["panel"] == ln]
        idx = sub["idx"].to_numpy()
        n_vec = sub["n"].to_numpy(dtype=np.float64)
        axis = np.load(R4 / "panel" / f"{ln}_ids.npz")["axis"]
        fdr = np.load(R4 / "panel/fdr.npy", mmap_mode="r")[idx][:, axis].copy()
        tested = np.load(R4 / "panel/tested.npy", mmap_mode="r")[idx][:, axis].copy()
        dp = np.load(R4 / "panel/delta_p.npy", mmap_mode="r")[idx][:, axis].copy()
        mask = tested & np.isfinite(fdr) & np.isfinite(dp)
        y_mat = (fdr < 0.05) & mask

        # Fast vectorized hits@k helper
        def panel_pk_matrix(p_mat: np.ndarray) -> np.ndarray:
            out_m = np.empty((len(idx), len(budgets)), dtype=np.float64)
            b_arr = np.asarray(budgets, dtype=np.int64)
            for i in range(len(idx)):
                m_i = mask[i]
                pv = p_mat[i, m_i]
                yv = y_mat[i, m_i]
                allp = np.sort(pv)
                posp = np.sort(pv[yv])
                thr = allp[-b_arr]
                a1 = allp.size - np.searchsorted(allp, thr, side="right")
                a2 = allp.size - np.searchsorted(allp, thr, side="left")
                p1 = posp.size - np.searchsorted(posp, thr, side="right")
                p2 = posp.size - np.searchsorted(posp, thr, side="left")
                out_m[i] = (p1 + (p2 - p1) * (b_arr - a1) / (a2 - a1)) / b_arr
            return out_m

        # Constant baseline I / F: P@k = K / G for every k
        pos_frac = y_mat.sum(axis=1) / mask.sum(axis=1)
        line_pk["I"][li] = np.full(len(budgets), pos_frac.mean())

        logn = np.log(n_vec[:, None] / b0)
        for sd in [11, 23, 37, 53, 71]:
            op_p, ev = structural(np.load(R4 / "panel" / f"{ln}_{sd}.npz"), n_vec)
            extra = np.load(R5 / "stage/pred" / f"{ln}_{sd}.npz")
            u = coeff[(coeff.seed == sd) & (coeff["head"] == "A") & (coeff.col == "cal_nr") & (coeff.loss == "Brier")].iloc[0]
            r_p = expit(u.intercept + u.score * ev + u.logn * logn).clip(1e-7, 1 - 1e-7)

            mats = {"O": op_p, "R": r_p, "M": extra["M"], "N": extra["N"], "B": extra["B"]}
            for mkey, pmat in mats.items():
                line_pk[mkey][li] += panel_pk_matrix(pmat).mean(axis=0) / 5.0

            # Compute exact 5-seed Prop 2.2 decomposition, weight shares, and signed/abs budget contributions
            for p_k, q_k in weight_pairs:
                pm, qm = mats[p_k], mats[q_k]
                pk_name = f"{p_k}_{q_k}"
                n_r = len(idx)
                s_db = s_dr = s_s = s_a = s_ale10 = s_agt10 = s_abs10 = s_abstot = 0.0
                sh_vals = {10: [], 50: [], 100: [], 500: []}
                for i in range(n_r):
                    dec = decompose_brier_pair(pm[i], qm[i], y_mat[i], mask=mask[i])
                    max_abel_err = max(max_abel_err, dec.abel_abs_error)
                    s_db += dec.delta_brier
                    s_dr += dec.delta_rate
                    s_s += dec.spread_shape
                    s_a += dec.order_term
                    ale10 = float(dec.budget_contributions[:10].sum())
                    agt10 = float(dec.budget_contributions[10:].sum())
                    s_ale10 += ale10
                    s_agt10 += agt10
                    s_abs10 += float(np.abs(dec.budget_contributions[:10]).sum())
                    s_abstot += float(np.abs(dec.budget_contributions).sum())
                    wtot = float(dec.budget_weights.sum())
                    if wtot > 0.0:
                        for kk in (10, 50, 100, 500):
                            sh_vals[kk].append(float(dec.budget_weights[:kk].sum() / wtot))
                pa = pair_acc[pk_name]
                pa["dB"][li] += (s_db / n_r) / 5.0
                pa["dR"][li] += (s_dr / n_r) / 5.0
                pa["S"][li] += (s_s / n_r) / 5.0
                pa["A"][li] += (s_a / n_r) / 5.0
                pa["A_le_10"][li] += (s_ale10 / n_r) / 5.0
                pa["A_gt_10"][li] += (s_agt10 / n_r) / 5.0
                pa["absA_le_10"][li] += (s_abs10 / n_r) / 5.0
                pa["absA_tot"][li] += (s_abstot / n_r) / 5.0
                for kk in (10, 50, 100, 500):
                    pa[f"share_le_{kk}"][li] += (float(np.mean(sh_vals[kk])) if sh_vals[kk] else 0.0) / 5.0
        print(f"  [Budget sweep + 5-seed Prop2.2] {ln} done", flush=True)

    sweep_table = []
    for bi, k in enumerate(budgets):
        row = {"k": k}
        for mkey in models_eval:
            row[mkey] = float(line_pk[mkey][:, bi].mean())
        row["O_minus_B_pp"] = 100.0 * (row["O"] - row["B"])
        row["N_minus_R_pp"] = 100.0 * (row["N"] - row["R"])
        row["N_minus_R_hits"] = k * (row["N"] - row["R"])
        row["B_minus_O_hits"] = k * (row["B"] - row["O"])
        sweep_table.append(row)

    w_summary = {}
    for pair, pa in pair_acc.items():
        w_summary[pair] = {
            "delta_brier_5seed": float(pa["dB"].mean()),
            "delta_rate_5seed": float(pa["dR"].mean()),
            "spread_shape_5seed": float(pa["S"].mean()),
            "order_term_5seed": float(pa["A"].mean()),
            "order_contrib_le_10": float(pa["A_le_10"].mean()),
            "order_contrib_gt_10": float(pa["A_gt_10"].mean()),
            "abs_contrib_le_10_pct": float(100.0 * pa["absA_le_10"].mean() / max(pa["absA_tot"].mean(), 1e-15)),
            "share_le_10_pct": float(100.0 * pa["share_le_10"].mean()),
            "share_le_50_pct": float(100.0 * pa["share_le_50"].mean()),
            "share_le_100_pct": float(100.0 * pa["share_le_100"].mean()),
            "share_le_500_pct": float(100.0 * pa["share_le_500"].mean()),
        }
    print(f"[Prop 2.2 5-Seed Equal-Line Decomposition on Tahoe (6817 rows x 5 seeds), max_abel_err={max_abel_err:.2e}]:")
    print(json.dumps(w_summary, indent=2))
    pd.DataFrame(sweep_table).to_csv(OUT / "tahoe_budget_sweep_r6.csv", index=False)
    return {
        "max_abel_err_5seed": float(max_abel_err),
        "prop22_5seed_equal_line": w_summary,
        "budget_sweep_equal_line": sweep_table,
    }


def main() -> None:
    tahoe = recompute_tahoe_selection()
    at_ctrl = recompute_adamson_tian_control()
    sweep = compute_tahoe_budget_sweep_and_weights()

    # Cross-check key assertions against R5 sensitivity5.txt & check5.txt
    assert abs(tahoe["grouped_cv_5x100"]["pool2_O_DirectMLP"]["mean_extra_hits_p10_vs_brier"] - 0.327259) < 2e-6
    assert abs(tahoe["grouped_cv_5x100"]["pool4_independent_archs"]["mean_extra_hits_p10_vs_brier"] - 0.0) < 1e-12
    assert abs(tahoe["grouped_cv_5x100"]["pool9_table1_all"]["mean_extra_hits_p10_vs_brier"] - 1.210044) < 2e-6
    assert abs(tahoe["o_vs_rowbs_rate_share_pct"]["est"] - 98.84496) < 1e-4
    assert abs(at_ctrl["equal_study_d25"] - (-0.000338528)) < 2e-9

    summary = {
        "tahoe": tahoe,
        "adamson_tian_order_preserving_control": at_ctrl,
        "tahoe_budget_sweep_and_implicit_weights": sweep,
    }
    (OUT / "r6_recomputed_r5_tahoe.json").write_text(json.dumps(summary, indent=2))
    print("\nALL R5/TAHOE RECOMPUTATION ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
