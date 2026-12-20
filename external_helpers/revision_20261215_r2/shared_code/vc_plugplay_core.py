from __future__ import annotations
import os

import hashlib

import json

import math

from pathlib import Path

import numpy as np

import torch

import torch.nn as nn

from vc_metrics import exact_two_way_project

MANIFEST_PATH = (Path(os.environ.get("DATA_ROOT", ".")) / "data/frozen_meta/prospective_design_manifest.json")

LOCAL_MANIFEST_PATH = Path(os.environ.get("DATA_ROOT", ".")) / "frozen_data/prospective_design_manifest.json"

def load_prospective_design_manifest() -> dict:
    """Strictly requires the frozen external prospective_design_manifest.json (NO silent fallback!).
    Attaches its SHA-256 hex digest under `_sha256` for full audit traceability.
    """
    for p in (MANIFEST_PATH, LOCAL_MANIFEST_PATH):
        if p.exists():
            raw = p.read_bytes()
            data = json.loads(raw.decode("utf-8"))
            data["_manifest_path"] = str(p)
            data["_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
            return data
    raise FileNotFoundError(
        f"External prospective_design_manifest.json not found at {MANIFEST_PATH} or {LOCAL_MANIFEST_PATH}. "
        "Silent fallback is forbidden (P0-03 guard)."
    )

def exact_bh_tau_torch(z_abs: torch.Tensor, alpha_fdr: float = 0.05) -> torch.Tensor:
    """EXACT Benjamini-Hochberg critical Z-threshold tau_BH(row) in float64 Z-space:
      p_(k) < alpha * k / G  <=>  z_(k) > -ndtri(0.5 * alpha * k / G)
    Bit-for-bit identical (diff = 0.0!) to `bayesian_eiv_mwu_predict_np` and `scipy.stats.false_discovery_control`
    including at exact BH boundaries, with ZERO erfc/ndtr underflow even for large Z! Detached via envelope theorem.
    """
    with torch.no_grad():
        z64 = z_abs.to(dtype=torch.float64).clamp(min=0.0)
        B, G = z64.shape
        z_desc, _ = torch.sort(z64, dim=1, descending=True)
        ranks = torch.arange(1, G + 1, device=z_abs.device, dtype=torch.float64)
        q_grid = (0.5 * float(alpha_fdr) * (ranks / float(G))).clamp(min=1e-15, max=0.4999)
        z_crit = -torch.special.ndtri(q_grid)  # (G,), exact monotone decreasing critical Z-thresholds!
        passed = z_desc > z_crit.unsqueeze(0)
        k_grid = torch.where(passed, ranks.unsqueeze(0), torch.zeros((1, G), device=z_abs.device, dtype=torch.float64))
        k_est = k_grid.max(dim=1).values.clamp(min=1.0).to(dtype=torch.long)  # (B,)
        tau_bh = z_crit[k_est - 1].unsqueeze(1)  # (B, 1)
    return tau_bh.to(dtype=z_abs.dtype)

class UnifiedPlugInMeasurementModule(nn.Module):
    """THE SINGLE UNIFIED 6-SCALAR-PARAMETER PLUG-IN MODULE (P0-06 compliant!):
      - 5 physical measurement parameters: (log_au, log_ad, log_sigma_ep, log_slope, bias)
      - 1 shared basal-state interaction gate parameter: s_basal (optional; set enable_basal_gate=False to ablate!)
      - Expects ALREADY-BOUNDED rank-biserial input `raw_u` in [-1, 1] (host wrappers apply tanh BEFORE
        passing to this module!) so forward() with enable_basal_gate=False matches bayesian_eiv_mwu_predict_np
        to < 1e-13 in float64!
    """
    def __init__(
        self,
        ctrl_global_mean: np.ndarray,
        ctrl_global_std: np.ndarray,
        enable_basal_gate: bool = True,
        alpha_fdr: float = 0.05,
    ):
        super().__init__()
        self.alpha_fdr = alpha_fdr
        self.enable_basal_gate = enable_basal_gate
        self.register_buffer("ctrl_mean_ref", torch.from_numpy(ctrl_global_mean.astype(np.float32)))
        self.register_buffer("ctrl_std_ref", torch.from_numpy(np.maximum(ctrl_global_std, 0.08).astype(np.float32)))

        # Strictly 5 physical measurement parameters (direct positive parameterization matching NumPy
        # bounds bit-for-bit: ZERO log/exp round-trip error and exact sigma_ep = 0.0 representability!):
        self.au = nn.Parameter(torch.tensor(0.90))
        self.ad = nn.Parameter(torch.tensor(0.08))
        self.sigma_ep = nn.Parameter(torch.tensor(0.03))
        self.s_scale = nn.Parameter(torch.tensor(1.40))
        self.bias = nn.Parameter(torch.tensor(0.0))

        # Strictly 1 shared scalar basal-state interaction gate:
        self.s_basal = nn.Parameter(torch.tensor(0.15 if enable_basal_gate else 0.0), requires_grad=enable_basal_gate)

    def set_physical_params(self, a_u: float, a_d: float, sigma_ep: float, s_scale: float, b0: float) -> None:
        """Deterministically set the 5 physical parameters with exact bit-for-bit precision."""
        with torch.no_grad():
            self.au.fill_(min(max(float(a_u), 1e-4), 8.0))
            self.ad.fill_(min(max(float(a_d), 0.0), 8.0))
            self.sigma_ep.fill_(min(max(float(sigma_ep), 0.0), 0.35))
            self.s_scale.fill_(min(max(float(s_scale), 0.1), 6.0))
            self.bias.fill_(float(b0))

    def get_physical_params(self) -> dict[str, float]:
        return {
            "a_u": round(float(self.au.clamp(1e-4, 8.0).item()), 5),
            "a_d": round(float(self.ad.clamp(0.0, 8.0).item()), 5),
            "sigma_ep": round(float(self.sigma_ep.clamp(0.0, 0.35).item()), 5),
            "s_scale": round(float(self.s_scale.clamp(0.1, 6.0).item()), 5),
            "b0": round(float(self.bias.item()), 5),
            "s_basal": round(float(self.s_basal.clamp(-0.4, 0.6).item()), 5) if self.enable_basal_gate else 0.0,
        }

    def forward(
        self,
        raw_dp: torch.Tensor,
        raw_u: torch.Tensor,
        raw_lfc: torch.Tensor,
        alpha_dp: torch.Tensor,
        alpha_u: torch.Tensor,
        alpha_lfc: torch.Tensor,
        ctrl: torch.Tensor,
        planned_neff: torch.Tensor,
        kappa: torch.Tensor | None = None,
    ):
        # 1. Shared 1-scalar basal-state interaction gate (beta detached so host CosPDS is strictly preserved!)
        if self.enable_basal_gate:
            rel_ctrl = ((ctrl - self.ctrl_mean_ref) / self.ctrl_std_ref).clamp(-3.5, 3.5)
            sb = self.s_basal.clamp(-0.4, 0.6)
            gam_dp = sb * rel_ctrl * (raw_dp - alpha_dp).detach()
            gam_u = sb * rel_ctrl * (raw_u - alpha_u).detach()
            gam_lfc = sb * rel_ctrl * (raw_lfc - alpha_lfc).detach()
            pred_dp = raw_dp + gam_dp
            pred_u = (raw_u + gam_u).clamp(-0.999999, 0.999999)
            pred_lfc = raw_lfc + gam_lfc
        else:
            gam_dp = torch.zeros_like(raw_dp)
            pred_dp = raw_dp
            pred_u = raw_u.clamp(-0.999999, 0.999999)
            pred_lfc = raw_lfc

        # 2. Exact 5-param Bayesian EIV Structural MWU-BH Measurement Operator (identical bounds to NumPy!)
        au = self.au.clamp(1e-4, 8.0)
        ad = self.ad.clamp(0.0, 8.0)
        sig_ep = self.sigma_ep.clamp(0.0, 0.35)
        slope = self.s_scale.clamp(0.1, 6.0)

        neff = planned_neff.clamp(min=1.0)
        kap = torch.ones_like(pred_u) if kappa is None else kappa.clamp(min=1e-4)
        var_factor = 1.0 + 3.0 * (au ** 2) * neff * (kap ** 2) * (sig_ep ** 2)
        z_eff = (torch.sqrt(neff) * kap * (au * math.sqrt(3.0) * torch.abs(pred_u) + ad * torch.abs(pred_dp))) / torch.sqrt(var_factor)
        tau_bh = exact_bh_tau_torch(z_eff, alpha_fdr=self.alpha_fdr)
        de_logits = (slope * (z_eff - tau_bh) + self.bias).clamp(-30.0, 30.0)
        return de_logits, pred_lfc, pred_dp, pred_u, gam_dp

def build_design_invariant_evidence(bundle, query_idx: np.ndarray, train_idx: np.ndarray, is_train_query: bool) -> np.ndarray:
    """STRICTLY DESIGN-INVARIANT per-gene evidence features (replaces BOTH donor_de AND ctx_de with
    design-invariant rank-biserial donor_u and ctx_u!).
    """
    pert_map: dict[int, list[int]] = {}
    ctx_map: dict[int, list[int]] = {}
    for ri in train_idx:
        pert_map.setdefault(int(bundle.pert_ids[ri]), []).append(int(ri))
        ctx_map.setdefault(int(bundle.ctx_ids[ri]), []).append(int(ri))

    N, G = len(query_idx), bundle.G
    d_dp = np.zeros((N, G), dtype=np.float32)
    d_u = np.zeros((N, G), dtype=np.float32)
    hd = np.zeros((N, G), dtype=np.float32)
    c_dp = np.zeros((N, G), dtype=np.float32)
    c_u = np.zeros((N, G), dtype=np.float32)
    hc = np.zeros((N, G), dtype=np.float32)

    for j, ri in enumerate(query_idx):
        p = int(bundle.pert_ids[ri])
        c = int(bundle.ctx_ids[ri])
        dons = [r for r in pert_map.get(p, []) if (not is_train_query or r != int(ri))]
        if dons:
            d_dp[j] = bundle.delta_p[dons].mean(axis=0)
            d_u[j] = bundle.u_effect[dons].mean(axis=0)
            hd[j] = 1.0
        crows = [r for r in ctx_map.get(c, []) if (not is_train_query or r != int(ri))]
        if crows:
            c_dp[j] = bundle.delta_p[crows].mean(axis=0)
            c_u[j] = bundle.u_effect[crows].mean(axis=0)
            hc[j] = 1.0

    ctrl_rows = bundle.ctrl_means[bundle.ctx_ids[query_idx]]
    return np.stack([
        d_dp, d_u, hd,
        c_dp, c_u, hc,
        ctrl_rows, np.log1p(100.0 * np.maximum(ctrl_rows, 0.0)),
    ], axis=-1).astype(np.float32)

def build_strict_cv_two_way_and_krr(
    bundle,
    fit_idx: np.ndarray,
    query_idx: np.ndarray,
    lam: float = 12.0,
    n_folds: int = 5,
) -> dict[str, np.ndarray]:
    """STRICTLY LEAK-FREE K-fold perturbation-grouped cross-fitted two-way main effects & KRR."""
    fit_c = bundle.ctx_ids[fit_idx]
    fit_p = bundle.pert_ids[fit_idx]
    G = bundle.G

    gam_dp_f, a_dp, b_dp, _ = exact_two_way_project(bundle.delta_p[fit_idx], fit_c, fit_p)
    _, a_u, b_u, _ = exact_two_way_project(bundle.u_effect[fit_idx], fit_c, fit_p)
    lfc_f = np.nan_to_num(bundle.lfc_true[fit_idx], nan=0.0)
    _, a_lfc, b_lfc, _ = exact_two_way_project(lfc_f, fit_c, fit_p)
    de_f = bundle.de_mask[fit_idx].astype(np.float32)
    _, a_de, b_de, _ = exact_two_way_project(de_f, fit_c, fit_p)

    c_means = bundle.ctrl_means.astype(np.float64)
    c_norm = c_means / np.maximum(np.linalg.norm(c_means, axis=1, keepdims=True), 1e-8)

    def lookup_alpha(cids, adict):
        tr_c = sorted(adict.keys())
        out = np.empty((len(cids), G), dtype=np.float32)
        for j, c in enumerate(cids):
            ci = int(c)
            if ci in adict:
                out[j] = adict[ci]
            else:
                sims = np.array([float(c_norm[ci] @ c_norm[tc]) for tc in tr_c])
                w = np.exp((sims - sims.max()) / 0.15); w /= w.sum()
                out[j] = sum(wi * adict[tc] for wi, tc in zip(w, tr_c))
        return out

    def fit_krr_from_betas(b_map_dict, q_xp):
        u_p = sorted(b_map_dict["dp"].keys())
        rep_r = np.array([fit_idx[np.flatnonzero(fit_p == p)[0]] for p in u_p], dtype=np.int64)
        Kp = bundle.get_pert_knowledge(rep_r).astype(np.float64)
        K_lin = Kp @ Kp.T
        sq = np.sum(Kp ** 2, axis=1, keepdims=True)
        D2 = np.maximum(sq + sq.T - 2.0 * K_lin, 0.0)
        pos_d2 = D2[D2 > 0]
        med = max(float(np.median(pos_d2)), 1e-4) if len(pos_d2) > 0 else 1.0
        K_tr = 0.5 * K_lin + 0.5 * np.exp(-D2 / med) * np.mean(np.diag(K_lin))
        A_inv = np.linalg.inv(K_tr + lam * np.eye(len(u_p)))
        Kq_lin = q_xp @ Kp.T
        qn = np.sum(q_xp ** 2, axis=1, keepdims=True)
        Dq2 = np.maximum(qn + sq.T - 2.0 * Kq_lin, 0.0)
        K_q = 0.5 * Kq_lin + 0.5 * np.exp(-Dq2 / med) * np.mean(np.diag(K_lin))
        W = K_q @ A_inv
        return {k: (W @ np.stack([b_map_dict[k][p] for p in u_p]).astype(np.float64)).astype(np.float32) for k in b_map_dict}

    q_xp = bundle.get_pert_knowledge(query_idx).astype(np.float64)
    q_krr = fit_krr_from_betas({"dp": b_dp, "u": b_u, "lfc": b_lfc, "de": b_de}, q_xp)

    u_fit_perts = sorted(set(fit_p.tolist()))
    p_fold = {p: i % n_folds for i, p in enumerate(u_fit_perts)}
    row_fold = np.array([p_fold[int(p)] for p in fit_p], dtype=np.int64)
    fit_xp_all = bundle.get_pert_knowledge(fit_idx).astype(np.float64)

    oof_krr = {k: np.zeros((len(fit_idx), G), dtype=np.float32) for k in ("dp", "u", "lfc", "de")}
    oof_alpha = {k: np.zeros((len(fit_idx), G), dtype=np.float32) for k in ("dp", "u", "lfc", "de")}

    for fk in range(n_folds):
        val_loc = np.flatnonzero(row_fold == fk)
        tr_loc = np.flatnonzero(row_fold != fk)
        if len(val_loc) == 0 or len(tr_loc) == 0:
            continue
        tr_sub = fit_idx[tr_loc]
        _, adp_k, bdp_k, _ = exact_two_way_project(bundle.delta_p[tr_sub], bundle.ctx_ids[tr_sub], bundle.pert_ids[tr_sub])
        _, au_k, bu_k, _ = exact_two_way_project(bundle.u_effect[tr_sub], bundle.ctx_ids[tr_sub], bundle.pert_ids[tr_sub])
        _, al_k, bl_k, _ = exact_two_way_project(lfc_f[tr_loc], bundle.ctx_ids[tr_sub], bundle.pert_ids[tr_sub])
        _, ade_k, bde_k, _ = exact_two_way_project(de_f[tr_loc], bundle.ctx_ids[tr_sub], bundle.pert_ids[tr_sub])

        for k, ad in [("dp", adp_k), ("u", au_k), ("lfc", al_k), ("de", ade_k)]:
            oof_alpha[k][val_loc] = lookup_alpha(fit_c[val_loc], ad)
        pred_k = fit_krr_from_betas({"dp": bdp_k, "u": bu_k, "lfc": bl_k, "de": bde_k}, fit_xp_all[val_loc])
        for k in ("dp", "u", "lfc", "de"):
            oof_krr[k][val_loc] = pred_k[k]

    p_ctxs: dict[int, set[int]] = {}
    for c, p in zip(fit_c, fit_p):
        p_ctxs.setdefault(int(p), set()).add(int(c))
    fit_has_int = np.array([1.0 if len(p_ctxs[int(p)]) >= 2 else 0.0 for p in fit_p], dtype=np.float32)

    return {
        "fit_krr_dp": oof_krr["dp"], "fit_krr_u": oof_krr["u"], "fit_krr_lfc": oof_krr["lfc"], "fit_krr_de": oof_krr["de"],
        "fit_alpha_dp": oof_alpha["dp"], "fit_alpha_u": oof_alpha["u"], "fit_alpha_lfc": oof_alpha["lfc"], "fit_alpha_de": oof_alpha["de"],
        "fit_gamma_dp": gam_dp_f.astype(np.float32), "fit_has_int": fit_has_int,
        "q_krr_dp": q_krr["dp"], "q_krr_u": q_krr["u"], "q_krr_lfc": q_krr["lfc"], "q_krr_de": q_krr["de"],
        "q_alpha_dp": lookup_alpha(bundle.ctx_ids[query_idx], a_dp),
        "q_alpha_u": lookup_alpha(bundle.ctx_ids[query_idx], a_u),
        "q_alpha_lfc": lookup_alpha(bundle.ctx_ids[query_idx], a_lfc),
        "q_alpha_de": lookup_alpha(bundle.ctx_ids[query_idx], a_de),
    }

def batched_forward_host(fn, N: int, batch_size: int = 128) -> tuple[np.ndarray, ...]:
    """Memory-safe batched inference wrapper."""
    outs = None
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            res = fn(s, e)
            if not isinstance(res, tuple):
                res = (res,)
            np_res = [r.detach().cpu().numpy() for r in res]
            if outs is None:
                outs = [[x] for x in np_res]
            else:
                for k, x in enumerate(np_res):
                    outs[k].append(x)
    return tuple(np.concatenate(chunks, axis=0) for chunks in outs)
