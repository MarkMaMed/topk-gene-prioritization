from __future__ import annotations
import os

import json

from pathlib import Path

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from scipy.optimize import minimize

DATA = (Path(os.environ.get("DATA_ROOT", ".")) / "data")

class ReplogleBundle:
    def __init__(self, include_depmap: bool = False):
        pdir = DATA / "PIE_replogle_nadig_essential/preprocessed"
        mdir = DATA / "frozen_meta/replogle"
        self.meta = json.loads((pdir / "meta.json").read_text())
        self.genes = self.meta["genes"]
        self.G = len(self.genes)
        self.g2i = {g: i for i, g in enumerate(self.genes)}
        self.ctx_ids = np.load(pdir / "ctx_ids.npy")
        self.pert_ids = np.load(pdir / "pert_ids.npy")
        self.id_to_ctx = {v: k for k, v in self.meta["context_to_id"].items()}
        self.id_to_pert = {v: k for k, v in self.meta["pert_to_id"].items()}
        raw_dp = np.load(pdir / "delta_p.npy").astype(np.float32)
        self.lfc_true = np.load(pdir / "lfc_true.npy").astype(np.float32)
        self.fdr = np.load(pdir / "fdr.npy").astype(np.float32)
        raw_tested = np.load(pdir / "tested.npy").astype(bool)
        # Strict P0-09 guard: exclude any tested entry with non-finite FDR/delta_p rather than labeling it negative!
        finite_dp = np.isfinite(raw_dp)
        finite_fdr = np.isfinite(self.fdr)
        self.delta_p_valid = finite_dp
        self.n_invalid_tested_excluded = int((raw_tested & (~finite_fdr | ~finite_dp)).sum())
        self.tested = raw_tested & finite_fdr & finite_dp
        self.delta_p = np.where(finite_dp, raw_dp, 0.0).astype(np.float32)
        self.de_mask = np.where(self.tested, self.fdr < 0.05, False)
        self.ctrl_means = np.load(pdir / "ctrl_means.npy").astype(np.float32)
        if not np.all(np.isfinite(self.ctrl_means)):
            raise ValueError("Non-finite ctrl_means in ReplogleBundle!")
        raw_u = np.load(mdir / "u_effect.npy").astype(np.float32)
        if not np.all(np.isfinite(raw_u[self.tested])):
            self.n_invalid_u_tested = int((self.tested & ~np.isfinite(raw_u)).sum())
            self.tested = self.tested & np.isfinite(raw_u)
            self.de_mask = np.where(self.tested, self.fdr < 0.05, False)
        else:
            self.n_invalid_u_tested = 0
        self.u_effect = np.where(np.isfinite(raw_u), raw_u, 0.0).astype(np.float32)
        self.target_ncells = np.load(mdir / "target_ncells.npy").astype(np.int32)
        self.ref_ncells = np.load(mdir / "ref_ncells.npy").astype(np.int32)

        self.row_map = {
            (self.id_to_ctx[int(c)], self.id_to_pert[int(p)]): i
            for i, (c, p) in enumerate(zip(self.ctx_ids, self.pert_ids))
        }
        self.target_gene_idx = np.array(
            [self.g2i.get(self.id_to_pert[int(p)], -1) for p in self.pert_ids], dtype=np.int64
        )
        # Prospective context-level planned n_eff (median across each context — zero pert viability info)
        self.ctx_planned_neff = {}
        for cid, cname in self.id_to_ctx.items():
            m = self.ctx_ids == cid
            t_med = float(np.median(self.target_ncells[m]))
            r_med = float(np.median(self.ref_ncells[m]))
            self.ctx_planned_neff[cid] = (t_med * r_med) / max(t_med + r_med, 1.0)

        # Load knowledge sources
        self.include_depmap = include_depmap
        self.sources = {}
        src_names = ["esm2", "string_space", "perturbation_text", "context_text", "gene_text"]
        if include_depmap:
            src_names.append("depmap_gene_effect")
        for sn in src_names:
            sd = DATA / "PIE_sources" / sn
            sm = json.loads((sd / "meta.json").read_text())
            emb = np.load(sd / "embeddings.npy").astype(np.float32)
            k2r = {k: i for i, k in enumerate(sm["keys"])}
            self.sources[sn] = (emb, k2r)

        # Gene text matrix aligned to self.genes (G, 3072) -> L2 normalized
        gt_emb, gt_k2r = self.sources["gene_text"]
        Gmat = np.zeros((self.G, gt_emb.shape[1]), dtype=np.float32)
        for gi, g in enumerate(self.genes):
            if g in gt_k2r:
                v = gt_emb[gt_k2r[g]]
                Gmat[gi] = v / (np.linalg.norm(v) + 1e-8)
        self.gene_text_mat = Gmat

    def load_split_indices(self, jpath: Path) -> np.ndarray:
        raw = json.loads(jpath.read_text())
        idxs = []
        missing = []
        for key, perts in raw.items():
            _, _, ctx = key.partition(".")
            for p in perts:
                if (ctx, p) in self.row_map:
                    idxs.append(self.row_map[(ctx, p)])
                else:
                    missing.append((ctx, p))
        if missing:
            raise KeyError(f"Unmatched split keys in {jpath.name}: {len(missing)} (e.g. {missing[:3]})")
        return np.array(sorted(set(idxs)), dtype=np.int64)

    def get_pert_knowledge(self, row_idx: np.ndarray) -> np.ndarray:
        """L2-normalized perturbation knowledge vector (N, D_p)."""
        names = ["esm2", "string_space", "perturbation_text"]
        if self.include_depmap:
            names.append("depmap_gene_effect")
        out = []
        for ri in row_idx:
            p = self.id_to_pert[int(self.pert_ids[ri])]
            parts = []
            for sn in names:
                emb, k2r = self.sources[sn]
                if p in k2r:
                    v = emb[k2r[p]]
                    parts.append(v / (np.linalg.norm(v) + 1e-8))
                else:
                    parts.append(np.zeros(emb.shape[1], dtype=np.float32))
            out.append(np.concatenate(parts))
        return np.stack(out).astype(np.float32)

    def get_ctx_knowledge(self, row_idx: np.ndarray) -> np.ndarray:
        emb, k2r = self.sources["context_text"]
        out = []
        for ri in row_idx:
            c = self.id_to_ctx[int(self.ctx_ids[ri])]
            if c in k2r:
                v = emb[k2r[c]]
                out.append(v / (np.linalg.norm(v) + 1e-8))
            else:
                out.append(np.zeros(emb.shape[1], dtype=np.float32))
        return np.stack(out).astype(np.float32)

    def build_donor_evidence(self, query_idx: np.ndarray, train_idx: np.ndarray, is_train_query: bool) -> dict[str, np.ndarray]:
        """Strict leave-query-out train-split donor & context evidence (mirrors PIE evidence.py)."""
        pert_map: dict[int, list[int]] = {}
        ctx_map: dict[int, list[int]] = {}
        for ri in train_idx:
            pert_map.setdefault(int(self.pert_ids[ri]), []).append(int(ri))
            ctx_map.setdefault(int(self.ctx_ids[ri]), []).append(int(ri))

        N = len(query_idx)
        donor_dp = np.zeros((N, self.G), dtype=np.float32)
        donor_de = np.zeros((N, self.G), dtype=np.float32)
        donor_u = np.zeros((N, self.G), dtype=np.float32)
        donor_lfc = np.zeros((N, self.G), dtype=np.float32)
        have_donor = np.zeros(N, dtype=np.float32)
        ctx_dp = np.zeros((N, self.G), dtype=np.float32)
        ctx_de = np.zeros((N, self.G), dtype=np.float32)
        have_ctx = np.zeros(N, dtype=np.float32)

        # Precompute context sums for O(1) leave-one-out
        ctx_dp_sum = {c: self.delta_p[rows].sum(axis=0) for c, rows in ctx_map.items()}
        ctx_de_sum = {c: self.de_mask[rows].astype(np.float32).sum(axis=0) for c, rows in ctx_map.items()}
        ctx_cnt = {c: len(rows) for c, rows in ctx_map.items()}

        for j, ri in enumerate(query_idx):
            pid = int(self.pert_ids[ri])
            cid = int(self.ctx_ids[ri])
            donors = [r for r in pert_map.get(pid, []) if (not is_train_query or r != int(ri))]
            if donors:
                donor_dp[j] = self.delta_p[donors].mean(axis=0)
                donor_de[j] = self.de_mask[donors].astype(np.float32).mean(axis=0)
                donor_u[j] = self.u_effect[donors].mean(axis=0)
                donor_lfc[j] = np.nan_to_num(self.lfc_true[donors], nan=0.0).mean(axis=0)
                have_donor[j] = 1.0
            if cid in ctx_cnt:
                if is_train_query and ctx_cnt[cid] > 1:
                    ctx_dp[j] = (ctx_dp_sum[cid] - self.delta_p[ri]) / (ctx_cnt[cid] - 1)
                    ctx_de[j] = (ctx_de_sum[cid] - self.de_mask[ri].astype(np.float32)) / (ctx_cnt[cid] - 1)
                    have_ctx[j] = 1.0
                elif not is_train_query:
                    ctx_dp[j] = ctx_dp_sum[cid] / ctx_cnt[cid]
                    ctx_de[j] = ctx_de_sum[cid] / ctx_cnt[cid]
                    have_ctx[j] = 1.0

        return {
            "donor_dp": donor_dp, "donor_de": donor_de, "donor_u": donor_u, "donor_lfc": donor_lfc,
            "have_donor": have_donor, "ctx_dp": ctx_dp, "ctx_de": ctx_de, "have_ctx": have_ctx,
        }

def pie_weighted_bce(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, cap: float = 10.0) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    keep = valid.float()
    n_kept = keep.sum(dim=1, keepdim=True).clamp(min=1.0)
    k_pos = (targets * keep).sum(dim=1, keepdim=True).clamp(min=1.0)
    k_neg = ((1.0 - targets) * keep).sum(dim=1, keepdim=True).clamp(min=1.0)
    w1 = (n_kept / (2.0 * k_pos)).clamp(max=cap)
    w0 = (n_kept / (2.0 * k_neg)).clamp(max=cap)
    w = torch.where(targets > 0.5, w1, w0)
    return (loss * w * keep).sum() / keep.sum().clamp(min=1.0)

def fit_platt(val_logits: np.ndarray, val_y: np.ndarray, val_tested: np.ndarray) -> tuple[float, float]:
    z = val_logits[val_tested].astype(np.float64)
    y = val_y[val_tested].astype(np.float64)
    rng = np.random.default_rng(0)
    if len(z) > 250_000:
        sub = rng.choice(len(z), size=250_000, replace=False)
        z, y = z[sub], y[sub]
    r = minimize(
        lambda ab: float(np.mean(np.logaddexp(0.0, ab[0] * z + ab[1]) - y * (ab[0] * z + ab[1]))),
        x0=[1.0, 0.0],
        method="BFGS",
    )
    return float(r.x[0]), float(r.x[1])

def sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

class CompactPIEPerceiver(nn.Module):
    """Faithful Perceiver IO architecture matching ArcInstitute/pie/src/pie/model/pie.py:
    Source token projections -> cross-attention Encoder into latents -> self-attention Processor ->
    Gene-query Decoder (using gene_text + evidence query/output adapters) -> (de_logits, lfc, dp).
    """
    def __init__(self, pert_dim: int, ctx_dim: int, gene_text: np.ndarray, d_model: int = 192, n_latents: int = 32, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.pert_proj = nn.Sequential(nn.LayerNorm(pert_dim), nn.Linear(pert_dim, d_model, bias=False))
        self.ctx_proj = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, d_model, bias=False))
        self.type_emb = nn.Embedding(2, d_model)
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)

        self.enc_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.enc_norm1 = nn.LayerNorm(d_model)
        self.enc_ff = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

        self.proc_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])

        self.register_buffer("gene_text", torch.from_numpy(gene_text))  # (G, 3072)
        self.gene_mlp = nn.Sequential(nn.LayerNorm(gene_text.shape[1]), nn.Linear(gene_text.shape[1], d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Per-gene evidence adapter (donor_dp, donor_de, have_donor, ctx_dp, ctx_de, have_ctx, ctrl_mean, log1p(100*ctrl))
        self.ev_enc = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.LayerNorm(64))
        self.ev_q_adapter = nn.Linear(64, d_model, bias=False)
        nn.init.zeros_(self.ev_q_adapter.weight)

        self.dec_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.dec_norm = nn.LayerNorm(d_model)
        self.out_de = nn.Linear(d_model + 64, 1)
        self.out_lfc = nn.Linear(d_model + 64, 1)
        self.out_dp = nn.Linear(d_model + 64, 1)

    def forward(self, xp: torch.Tensor, xc: torch.Tensor, ev_feat: torch.Tensor, drop_ev: bool = False):
        B, G, _ = ev_feat.shape
        tp = self.pert_proj(xp).unsqueeze(1) + self.type_emb.weight[0]
        tc = self.ctx_proj(xc).unsqueeze(1) + self.type_emb.weight[1]
        kv = torch.cat([tp, tc], dim=1)  # (B, 2, D)

        z = self.latents.expand(B, -1, -1)
        z_attn, _ = self.enc_attn(self.enc_norm1(z), kv, kv, need_weights=False)
        z = z + z_attn
        z = z + self.enc_ff(z)
        for layer in self.proc_layers:
            z = layer(z)

        if drop_ev and self.training:
            keep_d = (torch.rand(B, 1, 1, device=xp.device) >= 0.25).float()
            keep_c = (torch.rand(B, 1, 1, device=xp.device) >= 0.25).float()
            ev_feat = ev_feat.clone()
            ev_feat[:, :, 0:3] *= keep_d
            ev_feat[:, :, 3:6] *= keep_c

        ef = self.ev_enc(ev_feat)  # (B, G, 64)
        gq = self.gene_mlp(self.gene_text).unsqueeze(0).expand(B, -1, -1) + self.ev_q_adapter(ef)
        dec_out, _ = self.dec_attn(self.dec_norm(gq), z, z, need_weights=False)
        h = gq + dec_out  # (B, G, D)
        cat = torch.cat([h, ef], dim=-1)
        de_logits = self.out_de(cat).squeeze(-1)
        lfc = self.out_lfc(cat).squeeze(-1)
        dp = self.out_dp(cat).squeeze(-1)
        return de_logits, lfc, dp

class MatchedMLP(nn.Module):
    def __init__(self, d_in: int, G: int, d_hid: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU(), nn.Dropout(0.15),
        )
        self.head_de = nn.Linear(d_hid, G)
        self.head_lfc = nn.Linear(d_hid, G)
        self.head_dp = nn.Linear(d_hid, G)
        self.ev_de = nn.Linear(8, 1)
        self.ev_lfc = nn.Linear(8, 1)
        self.ev_dp = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor, ev_feat: torch.Tensor, drop_ev: bool = False):
        if drop_ev and self.training:
            B = x.shape[0]
            ev_feat = ev_feat.clone()
            ev_feat[:, :, 0:3] *= (torch.rand(B, 1, 1, device=x.device) >= 0.25).float()
            ev_feat[:, :, 3:6] *= (torch.rand(B, 1, 1, device=x.device) >= 0.25).float()
        h = self.net(x)
        de = self.head_de(h) + self.ev_de(ev_feat).squeeze(-1)
        lfc = self.head_lfc(h) + self.ev_lfc(ev_feat).squeeze(-1)
        dp = self.head_dp(h) + self.ev_dp(ev_feat).squeeze(-1)
        return de, lfc, dp

def stack_ev_features(ev: dict[str, np.ndarray], ctrl_rows: np.ndarray) -> np.ndarray:
    N, G = ctrl_rows.shape
    hd = np.broadcast_to(ev["have_donor"][:, None], (N, G))
    hc = np.broadcast_to(ev["have_ctx"][:, None], (N, G))
    return np.stack([
        ev["donor_dp"], ev["donor_de"], hd,
        ev["ctx_dp"], ev["ctx_de"], hc,
        ctrl_rows, np.log1p(100.0 * np.maximum(ctrl_rows, 0.0)),
    ], axis=-1).astype(np.float32)
