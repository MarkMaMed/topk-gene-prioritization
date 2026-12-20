"""Raw Full-Transcriptome External Pipeline — Step 1 (Pre-Outcome Inputs, Control-Only).

STRICT ANTI-LEAKAGE GUARANTEE:
  - Reads ONLY obs/var metadata and STRICTLY control-cell rows from the unmodified
    Zenodo scPerturb full-transcriptome H5AD archives.
  - NEVER computes on, aggregates, or stores any treated cell's expression counts.
  - Gene universe = exact unique symbol intersection between the full transcriptome
    (var[_index]) and the predetermined 6,020-gene Replogle-Nadig source axis.
  - Symmetric chemical-name normalization applied identically to Tahoe-100M and
    Sci-Plex3-Raw, writing results/sciplex3_raw_drug_manifest.csv.
"""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

BASE = Path(os.environ.get("DATA_ROOT", "."))
R2 = BASE / "revision_20261215_r2"
R4 = BASE / "revision_20261215_r4"
R6 = BASE / "revision_20261215_r6"
STAGE = R6 / "raw_ext_stage"
STAGE.mkdir(parents=True, exist_ok=True)
OUT = R6 / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R2 / "shared_code"))
from vc_track3_xdataset import ReplogleBundle

SALT_TOKENS = (
    "dihydrochloride", "hydrochloride", "dimaleate", "sesquifumarate", "hemifumarate",
    "trihydrate", "dihydrate", "monohydrate", "hemihydrate", "hydrate",
    "disodium", "mesylate", "tartrate", "citrate", "maleate", "fumarate",
    "sulfate", "sulphate", "phosphate", "sodium", "potassium", "calcium",
    "acetate", "tosylate", "besylate", "succinate", "oxalate", "nitrate",
    "bromide", "chloride", "malate", "lactate", "benzoate", "hcl",
    "free base", "salt",
)
SALT_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in SALT_TOKENS) + r")\b", re.IGNORECASE)


def normalize_drug_symmetric(name: str) -> str:
    """Symmetric chemical-name normalization applied identically to BOTH Tahoe and Sci-Plex3."""
    s = str(name).strip().lower()
    s = re.sub(r"\([^)]*\)", " ", s)  # strip parenthetical synonyms
    s = SALT_RE.sub(" ", s)            # strip common pharmaceutical salts/hydrates
    s = re.sub(r"[^a-z0-9]+", "", s)   # collapse punctuation/hyphens/spaces
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_h5_str(item) -> np.ndarray:
    def _to_str(arr):
        return np.array([v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr], dtype=object)
    if isinstance(item, h5py.Group) and "categories" in item and "codes" in item:
        cats = _to_str(item["categories"][:])
        codes = item["codes"][:]
        levels = np.append(cats, "")
        return levels[np.where(codes >= 0, codes, len(cats))].astype(str)
    return _to_str(item[:]).astype(str)


def compute_ctrl_profile_streaming(
    h5_file: h5py.File,
    ctrl_indices: np.ndarray,
    raw_idx: np.ndarray,
    valid_mask: np.ndarray,
    train_mean: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Extract full-transcriptome log1p(CP10k) control profile reading ONLY control entries.
    Handles both CSR and CSC storage in h5_file['X'] without ever accumulating treated cells.
    Returns (profile_6020, n_ctrl_positive_lib).
    """
    grp = h5_file["X"]
    enc = grp.attrs.get("encoding-type", "csr_matrix")
    if isinstance(enc, bytes):
        enc = enc.decode()
    shape = tuple(int(v) for v in grp.attrs["shape"])
    n_cells, n_genes = shape
    n_ctrl = len(ctrl_indices)
    indptr = grp["indptr"][:]
    data_ds = grp["data"]
    indices_ds = grp["indices"]

    # Map matched gene column -> position 0..len(raw_idx)-1
    col_to_mpos = np.full(n_genes, -1, dtype=np.int32)
    col_to_mpos[raw_idx] = np.arange(len(raw_idx), dtype=np.int32)

    if enc == "csr_matrix":
        rows_data = []
        rows_idx = []
        new_indptr = [0]
        ctrl_lib = np.zeros(n_ctrl, dtype=np.float64)
        for ci_pos, ci in enumerate(ctrl_indices):
            s, e = int(indptr[ci]), int(indptr[ci + 1])
            d = data_ds[s:e].astype(np.float64)
            ix = indices_ds[s:e]
            if not (np.all(np.isfinite(d)) and np.all(d >= 0) and np.all(d == np.rint(d))):
                raise RuntimeError(f"Non-integer or negative control count at cell {ci}")
            ctrl_lib[ci_pos] = float(d.sum())
            mpos = col_to_mpos[ix]
            keep_g = mpos >= 0
            rows_data.append(d[keep_g])
            rows_idx.append(mpos[keep_g])
            new_indptr.append(new_indptr[-1] + int(keep_g.sum()))
        mat = sparse.csr_matrix(
            (np.concatenate(rows_data) if rows_data else np.empty(0),
             np.concatenate(rows_idx) if rows_idx else np.empty(0, dtype=np.int32),
             np.array(new_indptr, dtype=np.int64)),
            shape=(n_ctrl, len(raw_idx)),
        )
    elif enc == "csc_matrix":
        ctrl_pos = np.full(n_cells, -1, dtype=np.int32)
        ctrl_pos[ctrl_indices] = np.arange(n_ctrl, dtype=np.int32)
        ctrl_lib = np.zeros(n_ctrl, dtype=np.float64)
        coo_r = []
        coo_c = []
        coo_d = []
        # Stream columns in chunks of 2048; immediately discard any non-control row index
        blk = 2048
        for c0 in range(0, n_genes, blk):
            c1 = min(n_genes, c0 + blk)
            s0, s1 = int(indptr[c0]), int(indptr[c1])
            if s0 == s1:
                continue
            r_blk = indices_ds[s0:s1]
            cp = ctrl_pos[r_blk]
            is_c = cp >= 0
            if not np.any(is_c):
                continue
            d_blk = data_ds[s0:s1][is_c].astype(np.float64)
            if not (np.all(np.isfinite(d_blk)) and np.all(d_blk >= 0) and np.all(d_blk == np.rint(d_blk))):
                raise RuntimeError(f"Non-integer or negative control count in columns {c0}..{c1}")
            cp_c = cp[is_c]
            np.add.at(ctrl_lib, cp_c, d_blk)
            # Identify column index for each retained control entry
            col_lens = np.diff(indptr[c0 : c1 + 1])
            col_ids = np.repeat(np.arange(c0, c1, dtype=np.int32), col_lens)[is_c]
            mpos = col_to_mpos[col_ids]
            keep_g = mpos >= 0
            if np.any(keep_g):
                coo_r.append(cp_c[keep_g])
                coo_c.append(mpos[keep_g])
                coo_d.append(d_blk[keep_g])
        mat = sparse.coo_matrix(
            (np.concatenate(coo_d), (np.concatenate(coo_r), np.concatenate(coo_c))),
            shape=(n_ctrl, len(raw_idx)),
        ).tocsr()
    else:
        raise RuntimeError(f"Unsupported X encoding: {enc}")

    keep_c = ctrl_lib > 0
    sub = mat[keep_c].tocsr()
    sub.data = np.log1p((10000.0 * sub.data) / np.repeat(ctrl_lib[keep_c], np.diff(sub.indptr)))
    prof = train_mean.copy().astype(np.float32)
    prof[valid_mask] = np.asarray(sub.mean(axis=0)).ravel().astype(np.float32)
    return prof, int(keep_c.sum())


def prep_norman19_raw(axis: np.ndarray, src_upper: set[str], train_ctrl_mean: np.ndarray) -> dict:
    h5_path = R6 / "data/NormanWeissman2019_filtered.h5ad"
    h5_sha = sha256_file(h5_path)
    with h5py.File(h5_path, "r") as f:
        pert = read_h5_str(f["obs"]["perturbation"])
        nperts = read_h5_str(f["obs"]["nperts"])
        var_genes = read_h5_str(f["var"]["_index"])

        is_ctrl = (pert == "control") | (nperts == "0")
        ctrl_cells = np.flatnonzero(is_ctrl)

        c_var = Counter(var_genes)
        c_ax = Counter(axis)
        gmap = {v: i for i, v in enumerate(var_genes) if c_var[v] == 1 and c_ax[v] == 1}
        valid_mask = np.array([g in gmap for g in axis], dtype=bool)
        raw_idx = np.array([gmap[g] for g in axis[valid_mask]], dtype=np.int64)

        is_single = (nperts == "1") & (~is_ctrl)
        pool = Counter(pert[is_single])
        # Exclude any multi-gene token and any source perturbation (case-insensitive)
        eligible = sorted([
            p for p, cnt in pool.items()
            if cnt >= 20 and "_" not in p and "+" not in p and p.upper() not in src_upper
        ])

        ctrl_prof, n_ctrl_pos = compute_ctrl_profile_streaming(f, ctrl_cells, raw_idx, valid_mask, train_ctrl_mean)

    # Deterministic SHA-256 50/50 split locked in external_raw_protocol.txt
    order = sorted(eligible, key=lambda t: hashlib.sha256(f"Paper08-R6-RAW-Norman19|{t}".encode()).hexdigest())
    n_sel = len(order) // 2
    sel_set = set(order[:n_sel])

    names = np.array(eligible, dtype=str)
    contexts = np.array(["k562"] * len(eligible), dtype=str)
    strata = np.array(["K562"] * len(eligible), dtype=str)
    group_ids = names.copy()
    select_mask = np.array([t in sel_set for t in eligible], dtype=bool)
    t_counts = np.array([pool[t] for t in eligible], dtype=np.float64)
    n_eff = (t_counts * n_ctrl_pos) / (t_counts + n_ctrl_pos)
    ctrl_mat = np.repeat(ctrl_prof[None, :], len(eligible), axis=0)

    out_npz = STAGE / "norman19_raw_inputs.npz"
    np.savez(
        out_npz,
        names=names,
        contexts=contexts,
        strata=strata,
        group_ids=group_ids,
        select_mask=select_mask,
        n=n_eff,
        t_counts=t_counts,
        c_counts=np.full(len(eligible), n_ctrl_pos, dtype=np.float64),
        ctrl=ctrl_mat,
        valid=valid_mask,
        raw_index=raw_idx,
    )
    info = {
        "source_file": h5_path.relative_to(R6).as_posix(),
        "source_sha256": h5_sha,
        "full_transcriptome_genes": int(len(var_genes)),
        "measured_genes": int(valid_mask.sum()),
        "n_rows": int(len(eligible)),
        "n_select": int(select_mask.sum()),
        "n_eval": int((~select_mask).sum()),
        "n_ctrl": int(n_ctrl_pos),
        "median_n_eff": float(np.median(n_eff)),
        "inputs_npz_sha256": sha256_file(out_npz),
    }
    print(f"[Norman19-Raw Step 1] {json.dumps(info, indent=2)}", flush=True)
    return info


def prep_sciplex3_raw(axis: np.ndarray, src_upper: set[str], train_ctrl_mean: np.ndarray) -> dict:
    """Strictly pre-outcome input preparation for SrivatsanTrapnell2020_sciplex3.h5ad (full transcriptome).
    Reads ONLY obs/var metadata and strictly 24h control-cell rows from CSR X.
    Maps predetermined 6020-gene source axis via unique Ensembl IDs (predetermined GRCh38 symbol->Ensembl map).
    Applies symmetric drug-name normalization identically to Tahoe-100M and Sci-Plex3-Raw, exporting
    results/sciplex3_raw_drug_manifest.csv.
    """
    h5_path = R6 / "data/SrivatsanTrapnell2020_sciplex3.h5ad"
    h5_sha = sha256_file(h5_path)

    # Predetermined human GRCh38 symbol -> Ensembl ID map (from CellRanger gene table, zero target expression)
    with h5py.File(R6 / "data/NormanWeissman2019_filtered.h5ad", "r") as fn:
        ref_sym = read_h5_str(fn["var"]["_index"])
        ref_ens = read_h5_str(fn["var"]["ensemble_id"])
    c_rs = Counter(ref_sym)
    sym_to_ens = {s: e.split(".")[0] for s, e in zip(ref_sym, ref_ens) if c_rs[s] == 1}

    tahoe_meta = json.loads((R4 / "panel/meta.json").read_text())
    tahoe_by_norm: dict[str, list[str]] = {}
    for k in sorted({k.rsplit("_", 1)[0].strip() for k in tahoe_meta["pert_to_id"]}):
        nk = normalize_drug_symmetric(k)
        tahoe_by_norm.setdefault(nk, []).append(k)
    src_norm = {normalize_drug_symmetric(s) for s in src_upper}

    with h5py.File(h5_path, "r") as f:
        ens_raw = np.array([e.split(".")[0] for e in read_h5_str(f["var"]["ensembl_id"])], dtype=str)
        c_var = Counter(ens_raw)
        c_ax = Counter(axis)
        emap = {e: i for i, e in enumerate(ens_raw) if c_var[e] == 1}
        valid_mask = np.array([(c_ax[g] == 1) and (g in sym_to_ens) and (sym_to_ens[g] in emap) for g in axis], dtype=bool)
        raw_idx = np.array([emap[sym_to_ens[g]] for g in axis[valid_mask]], dtype=np.int64)

        pert = read_h5_str(f["obs"]["perturbation"])
        line = read_h5_str(f["obs"]["cell_line"])
        chembl = read_h5_str(f["obs"]["chembl-ID"])
        dose = f["obs"]["dose_value"][:]
        tm = f["obs"]["time"][:]

        # Matched 24h exposure across A549, K562, MCF7
        is_24h = (tm == 24.0)
        is_ctrl = is_24h & (pert == "control")
        valid_t = is_24h & (pert != "control") & (pert != "") & np.isin(line, ["A549", "K562", "MCF7"]) & np.isfinite(dose) & (dose > 0)

        p_sub, l_sub, d_sub, ch_sub = pert[valid_t], line[valid_t], dose[valid_t], chembl[valid_t]
        max_dose: dict[str, float] = {}
        drug_chembl: dict[str, str] = {}
        for p, dv, ch in zip(p_sub, d_sub, ch_sub):
            if p not in max_dose or dv > max_dose[p]:
                max_dose[p] = float(dv)
            if p not in drug_chembl and ch:
                drug_chembl[p] = str(ch)

        counts = Counter()
        for p, ln, dv in zip(p_sub, l_sub, d_sub):
            if np.isclose(dv, max_dose[p], rtol=1e-5, atol=1e-8):
                counts[(p, ln)] += 1

        # Build complete drug manifest & apply eligibility + symmetric Tahoe/source exclusion
        all_drugs_ge20 = sorted([p for p in max_dose if all(counts[(p, ln)] >= 20 for ln in ("A549", "K562", "MCF7"))])
        eligible_drugs = []
        manifest_rows = []
        for p in sorted(max_dose.keys()):
            np_sym = normalize_drug_symmetric(p)
            c_a, c_k, c_m = counts[(p, "A549")], counts[(p, "K562")], counts[(p, "MCF7")]
            if not (c_a >= 20 and c_k >= 20 and c_m >= 20):
                status = "excluded_min_cells_lt20"
                matched_t = ""
            elif np_sym in tahoe_by_norm:
                status = "excluded_tahoe_symmetric_match"
                matched_t = "; ".join(tahoe_by_norm[np_sym])
            elif p.upper() in src_upper or np_sym in src_norm:
                status = "excluded_source_match"
                matched_t = ""
            else:
                status = "retained"
                matched_t = ""
                eligible_drugs.append(p)
            manifest_rows.append({
                "raw_drug_name": p,
                "normalized_name": np_sym,
                "chembl_id": drug_chembl.get(p, ""),
                "max_dose_nM": max_dose[p],
                "n_A549_24h": c_a,
                "n_K562_24h": c_k,
                "n_MCF7_24h": c_m,
                "status": status,
                "matched_tahoe_compounds": matched_t,
            })

        # Deterministic SHA-256 50/50 compound-grouped split locked in external_raw_protocol.txt
        order = sorted(eligible_drugs, key=lambda d: hashlib.sha256(f"Paper08-R6-RAW-SciPlex3|{d}".encode()).hexdigest())
        n_sel = len(order) // 2
        sel_set = set(order[:n_sel])
        for mr in manifest_rows:
            if mr["status"] == "retained":
                mr["split"] = "S" if mr["raw_drug_name"] in sel_set else "E"
            else:
                mr["split"] = "excluded"

        with (OUT / "sciplex3_raw_drug_manifest.csv").open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

        # Control-only profile per cell line (strictly CSR control rows ONLY!)
        ctx_key_map = {"A549": "CVCL_0023", "K562": "k562", "MCF7": ""}
        ctrl_profs = {}
        n_ctrl_by_line = {}
        for ln in ("A549", "K562", "MCF7"):
            c_idx = np.flatnonzero(is_ctrl & (line == ln))
            prof, n_pos = compute_ctrl_profile_streaming(f, c_idx, raw_idx, valid_mask, train_ctrl_mean)
            ctrl_profs[ln] = prof
            n_ctrl_by_line[ln] = n_pos

    names_l, ctx_l, strata_l, gid_l, sel_l, tcnt_l, ccnt_l, neff_l, ctrl_rows = [], [], [], [], [], [], [], [], []
    for d in eligible_drugs:
        for ln in ("A549", "K562", "MCF7"):
            tc = float(counts[(d, ln)])
            cc = float(n_ctrl_by_line[ln])
            names_l.append(d)
            ctx_l.append(ctx_key_map[ln])
            strata_l.append(ln)
            gid_l.append(d)
            sel_l.append(d in sel_set)
            tcnt_l.append(tc)
            ccnt_l.append(cc)
            neff_l.append((tc * cc) / (tc + cc))
            ctrl_rows.append(ctrl_profs[ln])

    out_npz = STAGE / "sciplex3_raw_inputs.npz"
    np.savez(
        out_npz,
        names=np.array(names_l, dtype=str),
        contexts=np.array(ctx_l, dtype=str),
        strata=np.array(strata_l, dtype=str),
        group_ids=np.array(gid_l, dtype=str),
        select_mask=np.array(sel_l, dtype=bool),
        n=np.array(neff_l, dtype=np.float64),
        t_counts=np.array(tcnt_l, dtype=np.float64),
        c_counts=np.array(ccnt_l, dtype=np.float64),
        ctrl=np.stack(ctrl_rows, axis=0).astype(np.float32),
        valid=valid_mask,
        raw_index=raw_idx,
        dose_col=np.array("dose_value"),
        ctrl_label=np.array("control"),
        pert_col=np.array("perturbation"),
        line_col=np.array("cell_line"),
        time_col=np.array("time"),
        time_value=np.array(24.0),
        max_dose_json=np.array(json.dumps({d: max_dose[d] for d in eligible_drugs})),
    )
    info = {
        "source_file": h5_path.relative_to(R6).as_posix(),
        "source_sha256": h5_sha,
        "full_transcriptome_genes": int(len(ens_raw)),
        "measured_genes": int(valid_mask.sum()),
        "n_drugs_ge20_all3": int(len(all_drugs_ge20)),
        "n_excluded_tahoe_sym": int(sum(1 for r in manifest_rows if r["status"] == "excluded_tahoe_symmetric_match")),
        "n_drugs": int(len(eligible_drugs)),
        "n_rows": int(len(names_l)),
        "n_select_drugs": int(len(sel_set)),
        "n_eval_drugs": int(len(eligible_drugs) - len(sel_set)),
        "n_ctrls_by_line_24h": n_ctrl_by_line,
        "median_n_eff": float(np.median(neff_l)),
        "inputs_npz_sha256": sha256_file(out_npz),
    }
    print(f"[Sci-Plex3-Raw Step 1] {json.dumps(info, indent=2)}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="+", choices=["sciplex3_raw"], default=["sciplex3_raw"])
    args = ap.parse_args()
    if (STAGE / "input_manifest.json").exists():
        raise SystemExit("An input manifest already exists. Use a fresh private work area for each study.")

    a_meta = np.load(R2 / "metadata/A.npz", allow_pickle=False)
    axis = a_meta["genes"].astype(str)
    fit, cal = a_meta["fit"], a_meta["cal"]
    rep = ReplogleBundle(include_depmap=False)
    src_upper = {rep.id_to_pert[int(k)].upper() for k in rep.pert_ids[np.r_[fit, cal]]}
    j_axis = np.asarray([rep.g2i[g] for g in axis])
    cmean = rep.ctrl_means[:, j_axis]
    tr_cids = sorted(set(int(c) for c in rep.ctx_ids[fit]))
    train_ctrl_mean = cmean[tr_cids].mean(axis=0).astype(np.float32)

    mpath = STAGE / "input_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {
        "utc_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Pre-outcome full-transcriptome raw input preparation. Control cells ONLY read; zero treated expression read.",
        "studies": {},
    }
    manifest["utc_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if "norman19_raw" in args.studies:
        manifest["studies"]["norman19_raw"] = prep_norman19_raw(axis, src_upper, train_ctrl_mean)
    if "sciplex3_raw" in args.studies:
        manifest["studies"]["sciplex3_raw"] = prep_sciplex3_raw(axis, src_upper, train_ctrl_mean)

    with mpath.open("x", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"Updated {mpath}")


if __name__ == "__main__":
    main()
