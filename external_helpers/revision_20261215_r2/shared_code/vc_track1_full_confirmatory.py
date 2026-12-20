from __future__ import annotations

import numpy as np

import torch

import torch.nn as nn

from vc_plugplay_core import (
    UnifiedPlugInMeasurementModule,
    batched_forward_host,
    build_design_invariant_evidence,
    build_strict_cv_two_way_and_krr,
    load_prospective_design_manifest,
)

from vc_run_baselines_dev import (
    CompactPIEPerceiver,
    MatchedMLP,
    ReplogleBundle,
    fit_platt,
    pie_weighted_bce,
    sigmoid_np,
    stack_ev_features,
)

class PlugInHostWrapper(nn.Module):
    """Unified minimalist Plug-and-Play wrapper for MatchedMLP or CompactPIEPerceiver (EXACTLY 6 plug-in scalars!).
    Supports `use_struct_operator=False` for a strictly isolated Operator-Removal ablation that keeps
    the host backbone, design-invariant evidence, basal gate, auxiliary losses, and scheduler 100% identical!
    """
    def __init__(self, host_kind: str, pert_dim: int, ctx_dim: int, gene_text: np.ndarray,
                 ctrl_mean: np.ndarray, ctrl_std: np.ndarray, enable_basal_gate: bool = True,
                 use_struct_operator: bool = True):
        super().__init__()
        self.host_kind = host_kind
        self.use_struct_operator = use_struct_operator
        if host_kind == "mlp":
            self.host = MatchedMLP(pert_dim + ctx_dim, gene_text.shape[0], d_hid=512)
        else:
            self.host = CompactPIEPerceiver(pert_dim, ctx_dim, gene_text)
        self.plug = UnifiedPlugInMeasurementModule(ctrl_mean, ctrl_std, enable_basal_gate=enable_basal_gate)
        if not use_struct_operator:
            # Freeze the 5 measurement operator scalars and add a direct Proper-BCE logit head on latent u & delta_p!
            for p_name in ("au", "ad", "sigma_ep", "s_scale", "bias"):
                getattr(self.plug, p_name).requires_grad = False
            self.direct_de_head = nn.Linear(2, 1)

    def forward(self, xp, xc, ev_bio, alpha_dp, alpha_u, alpha_lfc, ctrl, neff, drop_ev: bool = False):
        if self.host_kind == "mlp":
            raw_u_unb, raw_lfc, raw_dp = self.host(torch.cat([xp, xc], -1), ev_bio, drop_ev=drop_ev)
        else:
            raw_u_unb, raw_lfc, raw_dp = self.host(xp, xc, ev_bio, drop_ev=drop_ev)
        # Bound host rank-biserial output to (-1, 1) BEFORE entering UnifiedPlugInMeasurementModule!
        raw_u = torch.tanh(raw_u_unb)
        de_logits, pred_lfc, pred_dp, pred_u, gam_dp = self.plug(
            raw_dp, raw_u, raw_lfc, alpha_dp, alpha_u, alpha_lfc, ctrl, neff
        )
        if not self.use_struct_operator:
            feats = torch.stack([torch.abs(pred_u), torch.abs(pred_dp)], dim=-1)
            de_logits = self.direct_de_head(feats).squeeze(-1).clamp(-30.0, 30.0)
        return de_logits, pred_lfc, pred_dp, pred_u, gam_dp
