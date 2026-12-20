from __future__ import annotations

import torch

import torch.nn as nn

from vc_metrics import (
    compute_de_metrics,
    compute_pds_and_systema,
    exact_two_way_project,
    holm_adjust,
    paired_cluster_bootstrap_and_perm,
)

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

from vc_track1_full_confirmatory import PlugInHostWrapper

class BlackBoxConcatMLP(nn.Module):
    def __init__(self, pert_dim: int, ctx_dim: int, G: int):
        super().__init__()
        self.base = MatchedMLP(pert_dim + ctx_dim + 1, G, d_hid=512)

    def forward(self, xp, xc, ev_feat, neff, drop_ev: bool = False):
        log_n = torch.log(neff.clamp(min=1.0)) / 5.0
        return self.base(torch.cat([xp, xc, log_n], dim=-1), ev_feat, drop_ev=drop_ev)
