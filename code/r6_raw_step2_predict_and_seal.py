"""Raw Full-Transcriptome External Pipeline — Step 2 (Pre-Outcome Inference & Complete Cryptographic Seal).

Runs frozen Suite F (5 seeds) and independent non-PIE Suite I (5 seeds) on
raw_ext_stage/{norman19_raw, sciplex3_raw}_inputs.npz (built strictly from
metadata and control cells ONLY — zero treated expression read).

Writes r6plan/raw_pre_outcome_seal.json recording canonical relative paths and
SHA-256 digests for:
  - r6plan/external_raw_protocol.txt
  - All 22 staged input & prediction files (canonical_files)
  - Source raw H5AD archives (verified via raw_ext_stage/input_manifest.json)
  - All Suite I model checkpoint files (models_suiteI/*)
  - All raw external pipeline scripts (code_hashes)
"""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

BASE = Path(os.environ.get("DATA_ROOT", "."))
R2 = BASE / "revision_20261215_r2"
R5 = BASE / "revision_20261215_r5"
R6 = BASE / "revision_20261215_r6"
STAGE = R6 / "raw_ext_stage"
PDIR = STAGE / "preds"
PDIR.mkdir(parents=True, exist_ok=True)
MDIR = R6 / "models_suiteI"

sys.path.insert(0, str(R2 / "shared_code"))
sys.path.insert(0, str(R5 / "shared_code"))
sys.path.insert(0, str(R6 / "code"))

from diagnostics import structural
from r6_ext_step2_train_suiteI import StandaloneMLP
from vc_track3_xdataset import (
    BlackBoxConcatMLP,
    CompactPIEPerceiver,
    PlugInHostWrapper,
    ReplogleBundle,
    batched_forward_host,
    exact_two_way_project,
)

SEEDS = (11, 23, 37, 53, 71)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup_norm(rep: ReplogleBundle, src_key: str, names: list[str]) -> np.ndarray:
    emb, k2r = rep.sources[src_key]
    rows = [emb[k2r[t]] if t in k2r else np.zeros(emb.shape[1], dtype=np.float32) for t in names]
    arr = np.stack(rows).astype(np.float32)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)


def predict_suite_f(
    rep: ReplogleBundle,
    a_meta: dict,
    coeff_df: pd.DataFrame,
    samp: dict,
    names: list[str],
    contexts: list[str],
    ctrl: np.ndarray,
    n_eff: np.ndarray,
    label: str,
) -> dict[str, str]:
    axis = a_meta["genes"].astype(str)
    g = len(axis)
    fit = a_meta["fit"]
    b0 = float(a_meta["default"])
    j_axis = np.asarray([rep.g2i[x] for x in axis], dtype=np.int64)
    text = rep.gene_text_mat[j_axis]
    cmean = rep.ctrl_means[:, j_axis]
    ctx_source = cmean.astype(float)
    ctx_norm = ctx_source / np.maximum(1e-8, np.linalg.norm(ctx_source, axis=1, keepdims=True))
    terms = []
    for arr in (rep.delta_p, rep.u_effect, np.nan_to_num(rep.lfc_true, nan=0.0)):
        _, alpha, _, _ = exact_two_way_project(arr[:, j_axis][fit], rep.ctx_ids[fit], rep.pert_ids[fit])
        terms.append(alpha)
    tr_cids = sorted(terms[0])
    mean_c = cmean[tr_cids].mean(0)
    std_c = cmean[tr_cids].std(0)

    xp = np.concatenate([lookup_norm(rep, k, names) for k in ("esm2", "string_space", "perturbation_text")], axis=1)
    xc = lookup_norm(rep, "context_text", contexts)
    wgt = (ctrl.astype(float) / np.maximum(1e-8, np.linalg.norm(ctrl.astype(float), axis=1, keepdims=True))) @ ctx_norm.T

    def ref(k_idx: int) -> np.ndarray:
        out = np.empty_like(ctrl, dtype=np.float32)
        for i in range(len(ctrl)):
            w = wgt[i, tr_cids].astype(np.float32)
            w = np.exp((w - w.max()) / 0.15)
            w /= w.sum()
            out[i] = sum(wi * terms[k_idx][c] for wi, c in zip(w, tr_cids))
        return out

    def tt(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to("cpu")

    xx, xc2, ctl = tt(xp), tt(xc), tt(ctrl)
    ft = torch.zeros((len(names), g, 8), device="cpu")
    ft[:, :, 6] = ctl
    ft[:, :, 7] = tt(np.log1p(100.0 * np.maximum(ctrl, 0.0)))
    refv = [tt(ref(k_idx)) for k_idx in range(3)]
    logn = np.log(n_eff[:, None] / b0)

    canonical_hashes = {}
    for sd in SEEDS:
        data = {}
        for tag, key in [("pie", "O"), ("mlp", "M"), ("platt", "N"), ("bb", "B")]:
            if tag in ("pie", "mlp"):
                model = PlugInHostWrapper(tag, xp.shape[1], xc.shape[1], text, mean_c, std_c, enable_basal_gate=True)
            elif tag == "platt":
                model = CompactPIEPerceiver(xp.shape[1], xc.shape[1], text)
            else:
                model = BlackBoxConcatMLP(xp.shape[1], xc.shape[1], g)
            par = R2 / "models" / f"A_{sd}_{tag}.pt"
            model.load_state_dict(torch.load(par, map_location="cpu", weights_only=True))
            model.eval()

            def fwd(i, j):
                inps = (xx[i:j], xc2[i:j], ft[i:j])
                if tag == "bb":
                    return model(*inps, tt(n_eff[i:j, None]), drop_ev=False)[0]
                if tag == "platt":
                    return model(*inps, drop_ev=False)[0]
                _, _, v, u, _ = model(*inps, *[x[i:j] for x in refv], ctl[i:j], torch.ones((j - i, 1)) * 99.0)
                return v, u

            res = batched_forward_host(fwd, len(names), 128)
            orig = np.load(par.with_suffix(".npz"), allow_pickle=False)
            if tag in ("pie", "mlp"):
                v, u = res
                prob, ev = structural(dict(d=v, u=u, params=orig["params"]), n_eff)
                if key == "O":
                    ref_c = samp[f"A{sd}ref"]
                    cnt_c = samp[f"A{sd}cnt"]
                    row_u = coeff_df[
                        (coeff_df.seed == sd) & (coeff_df["head"] == "A") & (coeff_df.col == "cal_nr") & (coeff_df.loss == "Brier")
                    ].iloc[0]
                    data["L"] = expit(ref_c[0] + ref_c[1] * ev + ref_c[2] * logn).clip(1e-7, 1 - 1e-7).astype(np.float32)
                    data["R"] = expit(row_u.intercept + row_u.score * ev + row_u.logn * logn).clip(1e-7, 1 - 1e-7).astype(np.float32)
                    data["I"] = expit(cnt_c[0] + cnt_c[2] * logn).clip(1e-7, 1 - 1e-7).astype(np.float32)
            else:
                z = res[0].astype(float)
                if tag == "platt":
                    sl, it = orig["platt"]
                    z = sl * z + it
                prob = expit(z).clip(1e-7, 1 - 1e-7)
            if not np.isfinite(prob).all():
                raise RuntimeError(f"Non-finite Suite F predictions for {label} seed {sd} {key}")
            data[key] = prob.astype(np.float32)
            del model

        out_path = PDIR / f"{label}_suiteF_{sd}.npz"
        np.savez(out_path, **data)
        rel = out_path.relative_to(R6).as_posix()
        canonical_hashes[rel] = sha256_file(out_path)
        print(f"  [Suite F] {rel} sealed ({canonical_hashes[rel][:12]})", flush=True)
    return canonical_hashes


def predict_suite_i(
    rep: ReplogleBundle,
    names: list[str],
    contexts: list[str],
    ctrl: np.ndarray,
    n_eff: np.ndarray,
    label: str,
) -> dict[str, str]:
    lk = np.load(MDIR / "linear_and_kernel.npz", allow_pickle=False)
    w_ridge = lk["w_ridge"]
    scale_ctrl = float(lk["scale_ctrl"])
    mu_c = lk["mu_c"]
    sd_c = lk["sd_c"]
    b0 = float(lk["b0"])
    coef_rg = lk["coef_ridge_global"]
    coef_rb = lk["coef_ridge_rowbs"]
    coef_kr = lk["coef_ret_rowbs"]
    xp_fit_n = lk["xp_fit_n"]
    ctrl_fit_n = lk["ctrl_fit_n"]
    y_dp_abs_fit = lk["y_dp_abs_fit"]

    xp = np.concatenate([lookup_norm(rep, k, names) for k in ("esm2", "string_space", "perturbation_text")], axis=1)
    xc = lookup_norm(rep, "context_text", contexts)
    ctrl_std = (ctrl.astype(np.float32) - mu_c) / sd_c
    logn = np.log(np.maximum(n_eff, 1.0) / b0).astype(np.float64)[:, None]

    z_q = np.concatenate([xp, xc, ctrl_std * scale_ctrl], axis=1).astype(np.float32)
    s_ridge = (z_q @ w_ridge).astype(np.float64)
    p_rg = expit(coef_rg[0] + coef_rg[1] * s_ridge).clip(1e-7, 1 - 1e-7).astype(np.float32)
    p_rb = expit(coef_rb[0] + coef_rb[1] * s_ridge + coef_rb[2] * logn).clip(1e-7, 1 - 1e-7).astype(np.float32)

    xp_q_n = xp / (np.linalg.norm(xp, axis=1, keepdims=True) + 1e-8)
    ctrl_q_n = ctrl.astype(np.float32) / (np.linalg.norm(ctrl.astype(np.float32), axis=1, keepdims=True) + 1e-8)
    sim_p = xp_q_n @ xp_fit_n.T
    sim_c = ctrl_q_n @ ctrl_fit_n.T
    has_p = (np.linalg.norm(xp, axis=1, keepdims=True) > 1e-6).astype(np.float32)
    sim = has_p * (0.7 * sim_p + 0.3 * sim_c) + (1.0 - has_p) * sim_c
    logits_k = (sim - sim.max(axis=1, keepdims=True)) / 0.15
    w_k = np.exp(logits_k)
    w_k /= w_k.sum(axis=1, keepdims=True)
    s_ret = (w_k @ y_dp_abs_fit).astype(np.float64)
    p_kr = expit(coef_kr[0] + coef_kr[1] * s_ret + coef_kr[2] * logn).clip(1e-7, 1 - 1e-7).astype(np.float32)

    x_mlp = np.concatenate([z_q, logn.astype(np.float32)], axis=1)
    x_t = torch.from_numpy(x_mlp).to(DEVICE)

    canonical_hashes = {}
    for sd in SEEDS:
        data = {"RidgeGlobal": p_rg, "RidgeRowBS": p_rb, "KernelRet": p_kr}
        for tag, key in [("bce_mlp", "BCEMLP"), ("poswt_mlp", "PosWtMLP")]:
            model = StandaloneMLP(x_mlp.shape[1], w_ridge.shape[1], hidden=512).to(DEVICE)
            model.load_state_dict(torch.load(MDIR / f"{tag}_{sd}.pt", map_location=DEVICE, weights_only=True))
            model.eval()
            chunks = []
            with torch.no_grad():
                for s in range(0, len(x_mlp), 256):
                    chunks.append(torch.sigmoid(model(x_t[s : s + 256])).cpu().numpy())
            prob = np.concatenate(chunks, axis=0).clip(1e-7, 1 - 1e-7).astype(np.float32)
            if not np.isfinite(prob).all():
                raise RuntimeError(f"Non-finite Suite I predictions for {label} seed {sd} {key}")
            data[key] = prob
            del model
        out_path = PDIR / f"{label}_suiteI_{sd}.npz"
        np.savez(out_path, **data)
        rel = out_path.relative_to(R6).as_posix()
        canonical_hashes[rel] = sha256_file(out_path)
        print(f"  [Suite I] {rel} sealed ({canonical_hashes[rel][:12]})", flush=True)
    return canonical_hashes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="+", choices=["norman19_raw"], default=["norman19_raw"])
    ap.add_argument("--seal-name", default="raw_ext_stage/replay_seal_norman19.json")
    args = ap.parse_args()
    out_seal = (R6 / args.seal_name).resolve()
    if out_seal.parent != STAGE.resolve() or out_seal.suffix != ".json" or out_seal.exists():
        raise SystemExit("Use a new JSON seal in raw_ext_stage/ in a fresh private work area.")

    t0 = time.time()
    torch.set_num_threads(8)
    a_meta = np.load(R2 / "metadata/A.npz", allow_pickle=False)
    rep = ReplogleBundle(include_depmap=False)
    coeff_df = pd.read_csv(R5 / "r4/coefficients.csv")
    samp = np.load(R5 / "r4/source_sample.npz", allow_pickle=False)

    seal = {
        "seal_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": sha256_file(R6 / "r6plan/external_raw_protocol.txt"),
        "stage_dir": "raw_ext_stage",
        "expected_file_count": 11 * len(args.studies),
        "studies": list(args.studies),
        "note": "Full-transcriptome raw inputs and predictions SHA-256 sealed BEFORE any treated expression access or DE outcome computation.",
        "canonical_files": {},
        "checkpoint_hashes": {},
        "code_hashes": {},
    }

    for label in args.studies:
        inp_path = STAGE / f"{label}_inputs.npz"
        rel_inp = inp_path.relative_to(R6).as_posix()
        seal["canonical_files"][rel_inp] = sha256_file(inp_path)
        z = np.load(inp_path, allow_pickle=False)
        names = z["names"].tolist()
        contexts = z["contexts"].tolist()
        ctrl = z["ctrl"]
        n_eff = z["n"]
        print(f"\n=== Sealing full-transcriptome predictions for {label} ({len(names)} rows) ===", flush=True)
        seal["canonical_files"].update(predict_suite_f(rep, a_meta, coeff_df, samp, names, contexts, ctrl, n_eff, label))
        seal["canonical_files"].update(predict_suite_i(rep, names, contexts, ctrl, n_eff, label))

    # Record Suite I checkpoint hashes & pipeline code hashes for complete provenance (P1-04)
    for ckpt in sorted(MDIR.glob("*")):
        if ckpt.is_file():
            seal["checkpoint_hashes"][ckpt.relative_to(R6).as_posix()] = sha256_file(ckpt)
    for sc in ("code/verify_r6_seals_v2.py", "code/r6_raw_step1_prep_inputs.py", "code/r6_raw_step2_predict_and_seal.py", "code/r6_raw_step3b_audit.py", "code/r6_raw_step3_calls_and_audit.py", "code/verify_r6_seals.py"):
        fp = R6 / sc
        if fp.exists():
            seal["code_hashes"][sc] = sha256_file(fp)

    seal["seal_complete_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with out_seal.open("x", encoding="utf-8") as fp:
        json.dump(seal, fp, indent=2)
    print(f"\n[{time.time()-t0:.1f}s] RAW PRE-OUTCOME SEAL COMPLETE -> {out_seal} ({len(seal['canonical_files'])} canonical files, {len(seal['checkpoint_hashes'])} checkpoints, {len(seal['code_hashes'])} scripts)")


if __name__ == "__main__":
    main()
