"""Quick addendum: Tahoe 50/50 isolated S->E calibration intervention for F-2 P@10 winner Direct MLP (B) vs Operator (O)."""
from __future__ import annotations

import os

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R2 = BASE / "revision_20261215_r2"
R4 = BASE / "revision_20261215_r4"
R5 = BASE / "revision_20261215_r5"
R6 = BASE / "revision_20261215_r6"

sys.path.insert(0, str(R6 / "toolkit"))
sys.path.insert(0, str(R5 / "shared_code"))
sys.path.insert(0, str(R6 / "code"))
from diagnostics import structural
from vc_budget_eval.selection import _paired_group_bootstrap_ci
from r6_perturbench_reconcile import _fast_row_brier_rc_p10, apply_calibrator

SEEDS = (11, 23, 37, 53, 71)
TAHOE_LINES = ["CVCL_0459", "CVCL_1239", "CVCL_1094", "CVCL_1577", "CVCL_1547", "CVCL_0480"]


def main() -> None:
    ix = pd.read_csv(R5 / "r4/study_index.csv")
    b0 = float(np.load(R2 / "metadata/A.npz")["default"])
    c_order = sorted(range(379), key=lambda c: hashlib.sha256(f"Tahoe-R6-Split|{c}".encode()).hexdigest())
    sel_comps = set(c_order[:189])

    lines_data = {}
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
        lines_data[ln] = {"n_vec": n_vec, "logn": logn, "mask": mask, "y_mat": y_mat, "sel_mask": sm}
        e_groups_all.append(perts[~sm])
        e_strata_all.append(np.full(int((~sm).sum()), ln, dtype=object))

    e_groups = np.concatenate(e_groups_all)
    e_strata = np.concatenate(e_strata_all)
    u_s, inv_s, cnt_s = np.unique(e_strata, return_inverse=True, return_counts=True)
    w_e = 1.0 / (len(u_s) * cnt_s[inv_s])
    n_e = len(e_groups)

    acc = {k: {m: np.zeros(n_e) for m in ("brier", "R", "C", "p10")} for k in ("B", "O", "B_platt2", "B_logn3")}
    max_shift = {"B_platt2": 0.0, "B_logn3": 0.0}

    for sd in SEEDS:
        z_parts, y_parts, ln_parts = [], [], []
        rng_sub = np.random.default_rng(2000 + sd)
        line_mats = {}
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            op_p, _ = structural(np.load(R4 / "panel" / f"{ln}_{sd}.npz"), ld["n_vec"])
            b_p = np.load(R5 / "stage/pred" / f"{ln}_{sd}.npz")["B"]
            line_mats[ln] = {"O": op_p, "B": b_p}
            sm = ld["sel_mask"]
            mm = ld["mask"][sm]
            pf = np.clip(b_p[sm][mm], 1e-7, 1.0 - 1e-7)
            zf = logit(pf)
            yf = ld["y_mat"][sm][mm].astype(np.float64)
            lnf = np.broadcast_to(ld["logn"][sm][:, None], b_p[sm].shape)[mm]
            ix_s = rng_sub.choice(len(yf), min(40000, len(yf)), replace=False)
            z_parts.append(zf[ix_s]); y_parts.append(yf[ix_s]); ln_parts.append(lnf[ix_s])
        z_all, y_all, ln_all = np.concatenate(z_parts), np.concatenate(y_parts), np.concatenate(ln_parts)
        mu, sd_z = float(z_all.mean()), float(z_all.std()) + 1e-8
        zs = (z_all - mu) / sd_z
        coefs = {}
        for cname, use_ln in [("platt2", False), ("logn3", True)]:
            X = np.ascontiguousarray(np.stack([np.ones_like(zs), zs, ln_all]) if use_ln else np.stack([np.ones_like(zs), zs]))
            bounds = [(None, None), (1e-6, None), (None, None)] if use_ln else [(None, None), (1e-6, None)]
            x0 = np.array([0.0, 1.0, 0.0] if use_ln else [0.0, 1.0])
            def _obj(v):
                lin = np.clip(v @ X, -30.0, 30.0)
                pr = expit(lin); err = pr - y_all
                return float(np.mean(err * err)), (X @ (2.0 * err * pr * (1.0 - pr))) / len(y_all)
            opt = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-13})
            v = opt.x.copy(); v[0] -= mu * v[1] / sd_z; v[1] /= sd_z
            coefs[cname] = np.array([v[0], v[1], 0.0 if not use_ln else v[2]], dtype=np.float64)

        pos = 0
        for ln in TAHOE_LINES:
            ld = lines_data[ln]
            em = ~ld["sel_mask"]
            ne = int(em.sum())
            y_e, m_e, ln_e = ld["y_mat"][em], ld["mask"][em], ld["logn"][em]
            b_raw_p10 = None
            for mk in ("B", "O"):
                b, r, c, p10 = _fast_row_brier_rc_p10(line_mats[ln][mk][em], y_e, m_e)
                if mk == "B": b_raw_p10 = p10
                acc[mk]["brier"][pos:pos+ne] += b / len(SEEDS)
                acc[mk]["R"][pos:pos+ne] += r / len(SEEDS)
                acc[mk]["C"][pos:pos+ne] += c / len(SEEDS)
                acc[mk]["p10"][pos:pos+ne] += p10 / len(SEEDS)
            for cname in ("platt2", "logn3"):
                p_cal = apply_calibrator(line_mats[ln]["B"][em], ln_e, coefs[cname])
                b, r, c, p10 = _fast_row_brier_rc_p10(p_cal, y_e, m_e)
                ck = f"B_{cname}"
                max_shift[ck] = max(max_shift[ck], float(np.max(np.abs(p10 - b_raw_p10))))
                acc[ck]["brier"][pos:pos+ne] += b / len(SEEDS)
                acc[ck]["R"][pos:pos+ne] += r / len(SEEDS)
                acc[ck]["C"][pos:pos+ne] += c / len(SEEDS)
                acc[ck]["p10"][pos:pos+ne] += p10 / len(SEEDS)
            pos += ne

    res = {}
    for cname in ("platt2", "logn3"):
        ck = f"B_{cname}"
        ci_raw = _paired_group_bootstrap_ci(acc[ck]["brier"] - acc["B"]["brier"], e_groups, e_strata, n_boot=20000, seed=20261216)
        ci_o = _paired_group_bootstrap_ci(acc[ck]["brier"] - acc["O"]["brier"], e_groups, e_strata, n_boot=20000, seed=20261216)
        res[f"{cname}_S"] = {
            "target_model": "B", "brier_winner": "O",
            "brier_before": float(np.dot(w_e, acc["B"]["brier"])),
            "brier_after": float(np.dot(w_e, acc[ck]["brier"])),
            "brier_m_brier": float(np.dot(w_e, acc["O"]["brier"])),
            "delta_brier_vs_before": float(np.dot(w_e, acc[ck]["brier"] - acc["B"]["brier"])),
            "ci95_vs_before": list(ci_raw),
            "delta_brier_vs_m_brier": float(np.dot(w_e, acc[ck]["brier"] - acc["O"]["brier"])),
            "ci95_vs_m_brier": list(ci_o),
            "R_before": float(np.dot(w_e, acc["B"]["R"])),
            "R_after": float(np.dot(w_e, acc[ck]["R"])),
            "C_before": float(np.dot(w_e, acc["B"]["C"])),
            "C_after": float(np.dot(w_e, acc[ck]["C"])),
            "P10_before": float(np.dot(w_e, acc["B"]["p10"])),
            "P10_after": float(np.dot(w_e, acc[ck]["p10"])),
            "max_row_p10_clipping_shift": max_shift[ck],
        }
        print(f"[Tahoe 50/50 F-2 {ck}] Brier {res[f'{cname}_S']['brier_before']:.4f}->{res[f'{cname}_S']['brier_after']:.4f} (vs O {res[f'{cname}_S']['brier_m_brier']:.4f}, d={res[f'{cname}_S']['delta_brier_vs_m_brier']:+.4f} CI={np.round(ci_o,4).tolist()}), P10 {res[f'{cname}_S']['P10_before']*100:.2f}%->{res[f'{cname}_S']['P10_after']*100:.2f}%, shift={max_shift[ck]:.1e}")

    # Patch into r6_perturbench_reconciled.json cleanly
    p_json = R6 / "results/r6_perturbench_reconciled.json"
    d = json.loads(p_json.read_text())
    d["tahoe_5050_calibration_intervention"]["F-2_P10winner_B_vs_O"] = res
    p_json.write_text(json.dumps(d, indent=2))
    print("Patched F-2_P10winner_B_vs_O into r6_perturbench_reconciled.json!")


if __name__ == "__main__":
    main()
