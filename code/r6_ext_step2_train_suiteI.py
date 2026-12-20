"""Step 2 (Pre-Outcome, Source-Only): Train Suite I — 5 independent non-PIE
source-trained baseline models exclusively on Replogle-Nadig A.npz (fit + cal),
with zero DepMap features and zero access to any external target study.

Models:
  1. Ridge-Global : Dual L2 Ridge on |delta_p| + global source Platt (BCE, no log n)
  2. Ridge-RowBS  : Same Dual L2 Ridge + source Brier-minimizing (score, log n) logistic
  3. Kernel-Ret   : Cosine-similarity retrieval on |delta_p| + source Brier (score, log n)
  4. BCE-MLP      : 2-layer MLP (5 seeds) trained with unweighted proper BCE
  5. PosWt-MLP    : 2-layer MLP (5 seeds) trained with positive-weighted BCE (pos_weight=10)
"""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R2 = BASE / "revision_20261215_r2"
R6 = BASE / "revision_20261215_r6"
MDIR = R6 / "models_suiteI"
MDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R2 / "shared_code"))
from vc_track3_xdataset import ReplogleBundle

SEEDS = (11, 23, 37, 53, 71)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class StandaloneMLP(nn.Module):
    """Simple architecture-independent 2-layer feed-forward MLP (zero Perceiver/PIE components)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_logistic_calibrator(scores: np.ndarray, logn: np.ndarray, y: np.ndarray, use_logn: bool, loss: str) -> np.ndarray:
    """Fit 2-param (score only) or 3-param (score + logn) logistic calibrator on source cal."""
    mu, sd = float(scores.mean()), float(scores.std()) + 1e-8
    xs = (scores - mu) / sd
    if use_logn:
        X = np.ascontiguousarray(np.stack([np.ones_like(xs), xs, logn]))
    else:
        X = np.ascontiguousarray(np.stack([np.ones_like(xs), xs]))

    def bce_obj(v):
        z = v @ X
        p = expit(z)
        return float(np.mean(np.logaddexp(0.0, z) - y * z)), (X @ (p - y)) / len(y)

    opt_bce = minimize(bce_obj, np.zeros(X.shape[0]), method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-13})
    if loss == "BCE":
        v = opt_bce.x.copy()
    elif loss == "Brier":
        def brier_obj(v):
            z = v @ X
            p = expit(z)
            return float(np.mean((p - y) ** 2)), (X @ (2.0 * (p - y) * p * (1.0 - p))) / len(y)
        opt_bs = minimize(brier_obj, opt_bce.x, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-13})
        v = opt_bs.x.copy()
    else:
        raise ValueError(loss)

    # Convert back to unstandardized score scale
    v[0] -= mu * v[1] / sd
    v[1] /= sd
    if not use_logn:
        return np.array([v[0], v[1], 0.0], dtype=np.float64)
    return v.astype(np.float64)


def build_source_features(rep: ReplogleBundle, j_axis: np.ndarray, fit_idx: np.ndarray):
    def _norm_lookup(src_key: str, names: list[str]) -> np.ndarray:
        emb, k2r = rep.sources[src_key]
        rows = [emb[k2r[t]] if t in k2r else np.zeros(emb.shape[1], dtype=np.float32) for t in names]
        arr = np.stack(rows).astype(np.float32)
        return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)

    p_names = [rep.id_to_pert[int(k)] for k in rep.pert_ids]
    c_names = [rep.id_to_ctx[int(k)] for k in rep.ctx_ids]
    xp = np.concatenate([_norm_lookup(k, p_names) for k in ("esm2", "string_space", "perturbation_text")], axis=1)
    xc = _norm_lookup("context_text", c_names)

    cmean = rep.ctrl_means[:, j_axis].astype(np.float32)
    tr_cids = sorted(set(int(c) for c in rep.ctx_ids[fit_idx]))
    mu_c = cmean[tr_cids].mean(axis=0)
    sd_c = cmean[tr_cids].std(axis=0) + 1e-6
    ctrl_raw = cmean[rep.ctx_ids]
    ctrl_std = (ctrl_raw - mu_c) / sd_c
    return xp, xc, ctrl_raw, ctrl_std, mu_c, sd_c


def main() -> None:
    t0 = time.time()
    print(f"Training Suite I on device={DEVICE}", flush=True)
    a_meta = np.load(R2 / "metadata/A.npz", allow_pickle=False)
    axis = a_meta["genes"].astype(str)
    fit_idx = a_meta["fit"]
    cal_idx = a_meta["cal"]
    b0 = float(a_meta["default"])

    rep = ReplogleBundle(include_depmap=False)
    j_axis = np.asarray([rep.g2i[g] for g in axis], dtype=np.int64)
    t_n = rep.target_ncells.astype(np.float64)
    r_n = rep.ref_ncells.astype(np.float64)
    src_counts = (t_n * r_n) / np.maximum(t_n + r_n, 1.0)
    np.testing.assert_allclose(src_counts[cal_idx], a_meta["cal_nr"], rtol=1e-6, atol=1e-6)

    xp, xc, ctrl_raw, ctrl_std, mu_c, sd_c = build_source_features(rep, j_axis, fit_idx)
    logn_all = np.log(np.maximum(src_counts, 1.0) / b0).astype(np.float32)

    y_dp_abs = np.abs(rep.delta_p[:, j_axis]).astype(np.float32)
    y_de = rep.de_mask[:, j_axis].astype(np.float32)
    y_valid = rep.tested[:, j_axis].astype(bool)
    np.testing.assert_array_equal(y_de[cal_idx].astype(bool), a_meta["cal_y"])
    np.testing.assert_array_equal(y_valid[cal_idx], a_meta["cal_v"])

    # Calibration subsample (identical seed=0, 250k valid entries like R4/R5 calibration4.py)
    cal_flat_valid = np.flatnonzero(a_meta["cal_v"].ravel())
    cal_sub = np.random.default_rng(0).choice(cal_flat_valid, 250000, replace=False)
    cal_rows = cal_sub // len(axis)
    cal_y_sub = a_meta["cal_y"].ravel()[cal_sub].astype(np.float64)
    cal_logn_sub = np.log(a_meta["cal_nr"][cal_rows] / b0).astype(np.float64)

    # --- 1 & 2. Dual L2 Ridge on |delta_p| ---
    scale_ctrl = float(1.0 / np.sqrt(len(axis)))
    z_fit = np.concatenate([xp[fit_idx], xc[fit_idx], ctrl_std[fit_idx] * scale_ctrl], axis=1).astype(np.float64)
    z_cal = np.concatenate([xp[cal_idx], xc[cal_idx], ctrl_std[cal_idx] * scale_ctrl], axis=1).astype(np.float64)
    lam = 50.0
    gram = z_fit @ z_fit.T + lam * np.eye(len(fit_idx), dtype=np.float64)
    alpha_ridge = np.linalg.solve(gram, y_dp_abs[fit_idx].astype(np.float64)).astype(np.float32)
    s_ridge_cal = (z_cal.astype(np.float32) @ (z_fit.astype(np.float32).T @ alpha_ridge))
    # Wait: compute via (z_cal @ z_fit.T) @ alpha_ridge so memory stays tiny!
    s_ridge_cal = ((z_cal @ z_fit.T) @ alpha_ridge.astype(np.float64)).astype(np.float64)

    coef_ridge_global = fit_logistic_calibrator(s_ridge_cal.ravel()[cal_sub], cal_logn_sub, cal_y_sub, use_logn=False, loss="BCE")
    coef_ridge_rowbs = fit_logistic_calibrator(s_ridge_cal.ravel()[cal_sub], cal_logn_sub, cal_y_sub, use_logn=True, loss="Brier")
    print(f"[{time.time()-t0:.1f}s] Ridge-Global coef={coef_ridge_global.round(4)}, Ridge-RowBS coef={coef_ridge_rowbs.round(4)}", flush=True)

    # Save linear weight matrix W_ridge = z_fit.T @ alpha_ridge (shape D x 6020) for exact fast inference!
    w_ridge = (z_fit.T @ alpha_ridge.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(z_cal[:5].astype(np.float32) @ w_ridge, s_ridge_cal[:5], rtol=1e-4, atol=1e-4)

    # --- 3. Cosine-Similarity Kernel Retrieval ---
    xp_fit_n = xp[fit_idx] / (np.linalg.norm(xp[fit_idx], axis=1, keepdims=True) + 1e-8)
    ctrl_fit_n = ctrl_raw[fit_idx] / (np.linalg.norm(ctrl_raw[fit_idx], axis=1, keepdims=True) + 1e-8)
    xp_cal_n = xp[cal_idx] / (np.linalg.norm(xp[cal_idx], axis=1, keepdims=True) + 1e-8)
    ctrl_cal_n = ctrl_raw[cal_idx] / (np.linalg.norm(ctrl_raw[cal_idx], axis=1, keepdims=True) + 1e-8)

    sim_p = xp_cal_n @ xp_fit_n.T
    sim_c = ctrl_cal_n @ ctrl_fit_n.T
    has_p = (np.linalg.norm(xp[cal_idx], axis=1, keepdims=True) > 1e-6).astype(np.float32)
    sim = has_p * (0.7 * sim_p + 0.3 * sim_c) + (1.0 - has_p) * sim_c
    logits_k = (sim - sim.max(axis=1, keepdims=True)) / 0.15
    w_k = np.exp(logits_k)
    w_k /= w_k.sum(axis=1, keepdims=True)
    s_ret_cal = (w_k @ y_dp_abs[fit_idx]).astype(np.float64)
    coef_ret_rowbs = fit_logistic_calibrator(s_ret_cal.ravel()[cal_sub], cal_logn_sub, cal_y_sub, use_logn=True, loss="Brier")
    print(f"[{time.time()-t0:.1f}s] Kernel-Ret coef={coef_ret_rowbs.round(4)}", flush=True)

    np.savez(
        MDIR / "linear_and_kernel.npz",
        w_ridge=w_ridge,
        scale_ctrl=np.array(scale_ctrl, dtype=np.float32),
        mu_c=mu_c,
        sd_c=sd_c,
        b0=np.array(b0, dtype=np.float64),
        coef_ridge_global=coef_ridge_global,
        coef_ridge_rowbs=coef_ridge_rowbs,
        coef_ret_rowbs=coef_ret_rowbs,
        xp_fit_n=xp_fit_n.astype(np.float32),
        ctrl_fit_n=ctrl_fit_n.astype(np.float32),
        y_dp_abs_fit=y_dp_abs[fit_idx].astype(np.float32),
    )

    # --- 4 & 5. Standalone 2-Layer MLPs (BCE-MLP & PosWt-MLP, 5 seeds each) ---
    x_mlp_fit = np.concatenate([xp[fit_idx], xc[fit_idx], ctrl_std[fit_idx] * scale_ctrl, logn_all[fit_idx, None]], axis=1).astype(np.float32)
    x_mlp_cal = np.concatenate([xp[cal_idx], xc[cal_idx], ctrl_std[cal_idx] * scale_ctrl, logn_all[cal_idx, None]], axis=1).astype(np.float32)
    in_dim = x_mlp_fit.shape[1]
    out_dim = len(axis)

    xf_t = torch.from_numpy(x_mlp_fit).to(DEVICE)
    yf_t = torch.from_numpy(y_de[fit_idx]).to(DEVICE)
    vf_t = torch.from_numpy(y_valid[fit_idx].astype(np.float32)).to(DEVICE)

    xc_t = torch.from_numpy(x_mlp_cal).to(DEVICE)
    yc_t = torch.from_numpy(y_de[cal_idx]).to(DEVICE)
    vc_t = torch.from_numpy(y_valid[cal_idx].astype(np.float32)).to(DEVICE)

    train_log = {}
    for model_tag, pos_wt in [("bce_mlp", 1.0), ("poswt_mlp", 10.0)]:
        train_log[model_tag] = {}
        pw_tensor = torch.tensor([pos_wt], dtype=torch.float32, device=DEVICE)
        for sd in SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = StandaloneMLP(in_dim, out_dim, hidden=512).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
            loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw_tensor)

            best_val = float("inf")
            best_state = None
            n_fit = len(fit_idx)
            batch_sz = 128

            for epoch in range(25):
                model.train()
                perm = torch.randperm(n_fit, device=DEVICE)
                for s in range(0, n_fit, batch_sz):
                    bi = perm[s : s + batch_sz]
                    logits = model(xf_t[bi])
                    loss_mat = loss_fn(logits, yf_t[bi]) * vf_t[bi]
                    loss = loss_mat.sum() / vf_t[bi].sum().clamp(min=1.0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    val_logits = model(xc_t)
                    val_loss = (loss_fn(val_logits, yc_t) * vc_t).sum().item() / vc_t.sum().item()
                    if val_loss < best_val:
                        best_val = val_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            torch.save(best_state, MDIR / f"{model_tag}_{sd}.pt")
            train_log[model_tag][str(sd)] = {"best_cal_loss": float(best_val)}
            print(f"[{time.time()-t0:.1f}s] Saved {model_tag}_{sd}.pt (best_cal_loss={best_val:.5f})", flush=True)

    (MDIR / "suiteI_train_log.json").write_text(json.dumps(train_log, indent=2))
    print(f"[{time.time()-t0:.1f}s] SUITE I TRAINING COMPLETE!")


if __name__ == "__main__":
    main()
