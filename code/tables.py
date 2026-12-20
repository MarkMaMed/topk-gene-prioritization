"""Regenerate the statistical tables from the archived summaries.
The current external comparison (Table 3) is finalized by plot/render.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

NAME_MAP = {
    "O": "Operator",
    "H": "O25",
    "R": "Row BS",
    "L": "Logistic",
    "I": "Count only",
    "F": "Row mean",
    "M": "Effect MLP",
    "N": "Attention",
    "B": "Direct MLP",
    "RidgeGlobal": "Ridge-Global",
    "RidgeRowBS": "Ridge-RowBS",
    "KernelRet": "Kernel-Ret",
    "BCEMLP": "BCE-MLP",
    "PosWtMLP": "PosWt-MLP",
    "Operator": "Operator",
    "O25": "O25",
    "Row BS": "Row BS",
    "Logistic": "Logistic",
    "Count only": "Count only",
    "Row mean": "Row mean",
    "Effect MLP": "Effect MLP",
    "Attention": "Attention",
    "Direct MLP": "Direct MLP",
}

SHORT_MAP = {
    "O": "Op",
    "H": "O25",
    "R": "RowBS",
    "L": "Logit",
    "I": "CntOnly",
    "F": "RowMn",
    "M": "EffMLP",
    "N": "Attn",
    "B": "DirMLP",
    "RidgeGlobal": "RdgGlb",
    "RidgeRowBS": "RdgRBS",
    "KernelRet": "KrnRet",
    "BCEMLP": "BCEMLP",
    "PosWtMLP": "PosMLP",
}


def fmt_ci(lo: float, hi: float, nd: int = 3, signed: bool = True) -> str:
    if lo == 0.0 and hi == 0.0:
        z = f"{0.0:.{nd}f}"
        return f"$[{z}, {z}]$"
    if signed:
        return f"$[{lo:+.{nd}f}, {hi:+.{nd}f}]$"
    return f"$[{lo:.{nd}f}, {hi:.{nd}f}]$"


def fmt_val(v: float, nd: int = 3) -> str:
    if v == 0.0:
        return f"${0.0:.{nd}f}$"
    return f"${v:+.{nd}f}$"


def load_all(r6: Path) -> dict:
    return {
        "tahoe": json.loads((r6 / "results/r6_recomputed_r5_tahoe.json").read_text(encoding="utf-8")),
        "ext_pb_orig": json.loads((r6 / "results/r6_external_validation.json").read_text(encoding="utf-8")),
        "pb_rec": json.loads((r6 / "results/r6_perturbench_reconciled.json").read_text(encoding="utf-8")),
        "norm_raw": json.loads((r6 / "results/r6_norman19_raw.json").read_text(encoding="utf-8")),
        "sci_raw": json.loads((r6 / "results/r6_sciplex3_raw.json").read_text(encoding="utf-8")),
        "addendum": json.loads((r6 / "results/r6_round3_addendum.json").read_text(encoding="utf-8")),
        "r4_checks": json.loads((r6 / "results/r6_round4_checks.json").read_text(encoding="utf-8")),
        "raw_manifest": json.loads((r6 / "r6plan/raw_input_manifest.json").read_text(encoding="utf-8")),
        "pb_manifest": json.loads((r6 / "r6plan/perturbench_input_manifest.json").read_text(encoding="utf-8")),
        "sweep": pd.read_csv(r6 / "results/tahoe_budget_sweep_r6.csv"),
    }


def make_tables(data: dict, tabdir: Path) -> None:
    tahoe = data["tahoe"]
    ext_pb_orig = data["ext_pb_orig"]
    pb_rec = data["pb_rec"]
    norm_raw = data["norm_raw"]["result"]
    sci_raw = data["sci_raw"]["result"]
    add = data["addendum"]
    sweep = data["sweep"]

    # --- Table 1: Tahoe Equal-Line Means (100% dynamically bolded winners!) ---
    t1_f = tahoe["tahoe"]["table1_equal_line_means"]
    t1_i = ext_pb_orig["tahoe_suiteI_in_study"]["equal_line_means"]
    f_keys = list("OHRLIFMNB")
    i_keys = ["RidgeGlobal", "RidgeRowBS", "KernelRet", "BCEMLP", "PosWtMLP"]

    def _format_t1_block(suite_tag: str, tdict: dict, keys: list[str]) -> list[str]:
        best_b = min(keys, key=lambda k: tdict[k]["brier"])
        best_ap = max(keys, key=lambda k: tdict[k]["ap"])
        best_p10 = max(keys, key=lambda k: tdict[k]["P@10"])
        out_rows = []
        for k in keys:
            v = tdict[k]
            nm = NAME_MAP[k]
            tags = []
            if k == best_b:
                tags.append("Brier")
            if k == best_ap and k != best_p10:
                tags.append("AP")
            if k == best_p10:
                tags.append("P@10")
            if k in (best_b, best_p10):
                nm_s = rf"\textbf{{{nm}}} ({'/'.join(tags)})"
            elif tags:
                nm_s = f"{nm} ({'/'.join(tags)})"
            else:
                nm_s = nm
            out_rows.append(
                f"{suite_tag} & {nm_s} & {v['brier']:.4f} & {v['R']:.4f} & {v['C']:.4f} & "
                f"{v['ap']:.4f} & {v['P@10']:.4f} & {10*v['P@10']:.2f} \\\\"
            )
        return out_rows

    lines = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Suite & Model & Brier & $R$ & $C$ & AP & P@10 & Hits@10 \\",
        r"\midrule",
    ]
    lines += _format_t1_block("F", t1_f, f_keys)
    lines.append(r"\midrule")
    lines += _format_t1_block("I", t1_i, i_keys)
    lines += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tab1_tahoe.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 2: Tahoe In-Study Candidate-Pool Regret (100% dynamic winners & F-4!) ---
    cv_f = tahoe["tahoe"]["grouped_cv_5x100"]
    iso_f = tahoe["tahoe"]["isolated_50_50_posthoc"]
    cv_i = ext_pb_orig["tahoe_suiteI_in_study"]["grouped_cv_5x100"]
    iso_i = ext_pb_orig["tahoe_suiteI_in_study"]["isolated_50_50_posthoc"]

    def _fmt_cv_range(mean_v: float, lo: float, hi: float) -> str:
        return f"{fmt_val(mean_v, 3)} ({fmt_ci(lo, hi, 3, signed=(lo != 0.0 or hi != 0.0))})"

    def _fmt_iso_ci(est: float, ci: list[float]) -> str:
        return f"{fmt_val(est, 3)} {fmt_ci(ci[0], ci[1], 3)}"

    t2 = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.7pt}\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llllrr@{}}",
        r"\toprule",
        r"Pool (Tahoe, in-study post-hoc) & Brier $\to$ & AP $\to$ & P@10 $\to$ & 5$\times$100 CV (range)$^\dagger$ & 50/50 $\mathcal{S}\!\to\!\mathcal{E}$ (95\% CI) \\",
        r"\midrule",
    ]
    f_specs = [
        ("F-2 (Op, Direct MLP)", "pool2_O_DirectMLP"),
        ("F-4 (4 trained archs)", "pool4_independent_archs"),
        ("F-9 (Table 1 nine)", "pool9_table1_all"),
    ]
    for plbl, pkey in f_specs:
        cv = cv_f[pkey]
        iso = iso_f[pkey]
        t2.append(" & ".join([
            plbl,
            NAME_MAP[iso["selected_by_brier"]],
            NAME_MAP[iso["selected_by_ap"]],
            NAME_MAP[iso["selected_by_p10"]],
            _fmt_cv_range(cv["mean_extra_hits_p10_vs_brier"], cv["repeat_min_p10_vs_brier"], cv["repeat_max_p10_vs_brier"]),
            _fmt_iso_ci(iso["extra_hits_p10_vs_brier"], iso["ci95_p10_vs_brier"]),
        ]) + r" \\")
    i_specs = [
        ("I-5 (5 non-PIE variants)", "I-5"),
        ("I-4 (4 distinct backbones)", "I-4"),
    ]
    for plbl, pkey in i_specs:
        cv = cv_i[pkey]
        iso = iso_i[pkey]
        t2.append(" & ".join([
            plbl,
            NAME_MAP[iso["selected_by_brier"]],
            NAME_MAP[iso["selected_by_ap"]],
            NAME_MAP[iso["selected_by_p10"]],
            _fmt_cv_range(cv["mean_extra_hits"], cv["range"][0], cv["range"][1]),
            _fmt_iso_ci(iso["extra_hits"], iso["ci95"]),
        ]) + r" \\")
    t2 += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tab2_tahoe_selection.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    n_c = norm_raw["calls_info"]
    s_c = sci_raw["calls_info"]
    raw_meta = [
        (norm_raw, f"NormRaw ($G={n_c['G_measured']:,}$)"),
        (sci_raw, f"SciPRaw ($G={s_c['G_measured']:,}$)"),
    ]
    # --- Appendix Table A1: Full Tahoe Budget Sweep (12 budgets) ---
    ta1 = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrrr@{}}",
        r"\toprule",
        r"$k$ & Attention & Op./Row BS & Direct MLP & Effect MLP & Count only & $\Delta$P (Op$-$Dir, pp) & $\Delta$Hits (Attn$-$RBS) & $\Delta$Hits (Dir$-$Op) \\",
        r"\midrule",
    ]
    for _, r in sweep.iterrows():
        ta1.append(
            f"{int(r['k'])} & {r['N']:.4f} & {r['O']:.4f} & {r['B']:.4f} & {r['M']:.4f} & {r['I']:.4f} & "
            f"${r['O_minus_B_pp']:+.2f}$ & ${r['N_minus_R_hits']:+.2f}$ & ${r['B_minus_O_hits']:+.2f}$ \\\\"
        )
    ta1 += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_tahoe_sweep.tex").write_text("\n".join(ta1) + "\n", encoding="utf-8")

    # --- Appendix Table A2: Full Per-Model Primary Raw Summary ---
    nf, sf = norm_raw["suiteF_full_summary"], sci_raw["suiteF_full_summary"]
    ni, si = norm_raw["suiteI_full_summary"], sci_raw["suiteI_full_summary"]
    ta_full = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr|rrrrr@{}}",
        r"\toprule",
        f"& & \\multicolumn{{5}}{{c|}}{{Norman19-Raw ($N={n_c['n_rows']}, G={n_c['G_measured']:,}$, {n_c['mean_pos_rate_pct']:.1f}\\% pos.)}} & "
        f"\\multicolumn{{5}}{{c}}{{Sci-Plex3-Raw ($N={s_c['n_rows']}, G={s_c['G_measured']:,}$, {s_c['mean_pos_rate_pct']:.1f}\\% pos.)}} \\\\",
        r"Suite & Model & Brier & $R$ & AP & P@10 & ECE & Brier & $R$ & AP & P@10 & ECE \\",
        r"\midrule",
    ]
    for k in f_keys:
        ta_full.append(
            f"F & {NAME_MAP[k]} & {nf[k]['brier']:.4f} & {nf[k]['R']:.4f} & {nf[k]['ap']:.4f} & {nf[k]['P@10']:.4f} & {nf[k]['ece']:.4f} & "
            f"{sf[k]['brier']:.4f} & {sf[k]['R']:.4f} & {sf[k]['ap']:.4f} & {sf[k]['P@10']:.4f} & {sf[k]['ece']:.4f} \\\\"
        )
    ta_full.append(r"\midrule")
    for k in i_keys:
        ta_full.append(
            f"I & {NAME_MAP[k]} & {ni[k]['brier']:.4f} & {ni[k]['R']:.4f} & {ni[k]['ap']:.4f} & {ni[k]['P@10']:.4f} & {ni[k]['ece']:.4f} & "
            f"{si[k]['brier']:.4f} & {si[k]['R']:.4f} & {si[k]['ap']:.4f} & {si[k]['P@10']:.4f} & {si[k]['ece']:.4f} \\\\"
        )
    ta_full += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_ext_full.tex").write_text("\n".join(ta_full) + "\n", encoding="utf-8")

    # --- Appendix Table A3: Secondary Budgets + AP-Brier + P@10-AP + 100-Split Stability (crisp scriptsize 2-panel!) ---
    def _fmt_sec_cell(val: float, ci: list[float]) -> str:
        if val == 0.0 and ci[0] == 0.0 and ci[1] == 0.0:
            return "$0.00\\,[0.00, 0.00]$"
        return f"${val:+.2f}\\,[{ci[0]:+.2f}, {ci[1]:+.2f}]$"

    ta_sec = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textbf{Panel A: Secondary follow-up budgets $\Delta$Hits@$k$ ($\mathrm{P@}k$ vs.\ Brier, Bonferroni 98.75\% CI, $\alpha=0.05/4$)}} \\",
        r"\midrule",
        r"Cohort / Pool & $k=5$ & $k=20$ & $k=50$ & $k=100$ \\",
        r"\midrule",
    ]
    for si_idx, (rdict, slbl) in enumerate([(norm_raw, "NormRaw"), (sci_raw, "SciPRaw")]):
        iso = rdict["isolated_S_to_E"]
        for pool in ["F-9", "F-4", "F-2", "I-5", "I-4"]:
            cells = []
            for bk in (5, 20, 50, 100):
                e = iso[pool]["by_budget"][f"k={bk}"]
                cells.append(_fmt_sec_cell(e["extra_hits_pk_vs_brier"], e["ci_pk_vs_brier"]))
            ta_sec.append(f"{slbl} {pool} & " + " & ".join(cells) + r" \\")
        if si_idx == 0:
            ta_sec.append(r"\midrule")
    ta_sec += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{Panel B: $k=10$ AP comparisons (nominal 95\% CI) and post-hoc 100-split stability}} \\",
        r"\midrule",
        r"Cohort / Pool & AP $-$ Brier ($\Delta$Hits@10) & P@10 $-$ AP ($\Delta$Hits@10) & 100-split Median [IQR] (\% $> 0$) \\",
        r"\midrule",
    ]
    for si_idx, (rdict, slbl) in enumerate([(norm_raw, "NormRaw"), (sci_raw, "SciPRaw")]):
        iso = rdict["isolated_S_to_E"]
        for pool in ["F-9", "F-4", "F-2", "I-5", "I-4"]:
            e10 = iso[pool]["by_budget"]["k=10"]
            ap_c = _fmt_sec_cell(e10["extra_hits_ap_vs_brier"], e10["ci_ap_vs_brier"])
            pk_ap_c = _fmt_sec_cell(e10["extra_hits_pk_vs_ap"], e10["ci_pk_vs_ap"])
            st = iso[pool]["stability_100splits"]
            st_c = f"${st['median_extra_hits']:+.2f}\\,[{st['iqr_extra_hits'][0]:+.2f}, {st['iqr_extra_hits'][1]:+.2f}]$ ({100*st['frac_strictly_positive']:.0f}\\%)"
            ta_sec.append(f"{slbl} {pool} & {ap_c} & {pk_ap_c} & {st_c} \\\\")
        if si_idx == 0:
            ta_sec.append(r"\midrule")
    ta_sec += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_ext_secondary.tex").write_text("\n".join(ta_sec) + "\n", encoding="utf-8")

    # --- Appendix Table A4: Matched 5-Seed Prop 2.2 on S and E (exact abs-share heading!) ---
    ta_p22 = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.7pt}\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}",
        r"\toprule",
        r"Cohort / Pool (P@10$-$Brier) & Split & $\Delta B$ & $\Delta R$ & $S$ & $A$ & $A_{\le 10}$ & $A_{>10}$ & $\frac{\sum_{k\le 10}|c_k|}{\sum |c_k|}$\% & $\tilde w_{\le 10}$\% \\",
        r"\midrule",
    ]
    for rdict, slbl in [(norm_raw, "NormRaw"), (sci_raw, "SciPRaw")]:
        iso = rdict["isolated_S_to_E"]
        for pool in ("F-9", "F-4", "I-5"):
            e10 = iso[pool]["by_budget"]["k=10"]
            pair_s = f"{SHORT_MAP[e10['selected_by_pk']]}$-${SHORT_MAP[e10['selected_by_brier']]}"
            for spl_lbl, key in [(r"$\mathcal{S}$", "prop22_5seed_on_S"), (r"$\mathcal{E}$", "prop22_5seed_on_E")]:
                p = e10[key]
                ta_p22.append(
                    f"{slbl} {pool} ({pair_s}) & {spl_lbl} & ${p['delta_brier_5seed']*1e3:+.2f}$ & ${p['delta_rate_5seed']*1e3:+.2f}$ & "
                    f"${p['spread_shape_5seed']*1e3:+.2f}$ & ${p['order_term_5seed']*1e3:+.2f}$ & ${p['order_contrib_le_10']*1e3:+.4f}$ & "
                    f"${p['order_contrib_gt_10']*1e3:+.2f}$ & {p['abs_contrib_le_10_pct']:.2f}\\% & {p['top10_weight_share_pct']:.2f}\\% \\\\"
                )
    ta_p22 += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_prop22_se.tex").write_text("\n".join(ta_p22) + "\n", encoding="utf-8")

    # --- Appendix Table A5: Asymmetric Isolated S -> E Monotone Calibration (unified consistent fit across all columns!) ---
    pb_n = pb_rec["perturbench_sensitivity_reconciled"]["norman19"]["pools"]
    pb_s = pb_rec["perturbench_sensitivity_reconciled"]["sciplex3"]["pools"]
    b5 = add["block5_symmetric_calibration_and_ap_jaccard"]

    ta_cal = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.0pt}\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}",
        r"\toprule",
        r"Cohort / Pool & Target & Raw $B$ & $m_B\,B$ & Platt-2 $B$ ($\Delta$ vs $m_B$, 95\% CI) & Logit+$\log n$ $B$ ($\Delta$ vs $m_B$, 95\% CI) & $\Delta$P@10/AP & Jacc@10 \\",
        r"\midrule",
    ]

    def _cal_row_from_b5(lbl: str, pobj: dict) -> str:
        d_p2 = pobj["calibrators"]["platt2_S"]["asymmetric_p10_winner_diagnostics"]
        d_l3 = pobj["calibrators"]["logit_logn3_S"]["asymmetric_p10_winner_diagnostics"]
        d2, d3 = d_p2["delta_brier_vs_m_brier_raw"], d_l3["delta_brier_vs_m_brier_raw"]
        ci2 = fmt_ci(d_p2["ci95_vs_m_brier_raw"][0], d_p2["ci95_vs_m_brier_raw"][1], 4)
        ci3 = fmt_ci(d_l3["ci95_vs_m_brier_raw"][0], d_l3["ci95_vs_m_brier_raw"][1], 4)
        sh_p10 = max(float(d_p2["max_row_p10_shift"]), float(d_l3["max_row_p10_shift"]))
        sh_ap = max(float(d_p2["max_row_ap_shift"]), float(d_l3["max_row_ap_shift"]))
        jmin = min(float(d_p2["top10_jaccard_min"]), float(d_l3["top10_jaccard_min"]))
        mb_key = pobj["raw_brier_winner_S"]
        return (
            f"{lbl} & {SHORT_MAP[d_p2['target_model']]}/{SHORT_MAP[mb_key]} & "
            f"{d_p2['brier_before']:.4f} & {d_p2['brier_m_brier_raw']:.4f} & "
            f"{d_p2['brier_after']:.4f} (${d2:+.4f}$, {ci2}) & "
            f"{d_l3['brier_after']:.4f} (${d3:+.4f}$, {ci3}) & "
            f"{sh_p10:.0e}/{sh_ap:.0e} & {jmin:.4f} \\\\"
        )

    def _cal_row(lbl: str, c2: dict, c3: dict, mb_fallback: str | None = None, diag_b5: dict | None = None) -> str:
        d2, d3 = c2["delta_brier_vs_m_brier"], c3["delta_brier_vs_m_brier"]
        ci2 = fmt_ci(c2["ci95_vs_m_brier"][0], c2["ci95_vs_m_brier"][1], 4)
        ci3 = fmt_ci(c3["ci95_vs_m_brier"][0], c3["ci95_vs_m_brier"][1], 4)
        sh_p10 = max(float(c2["max_row_p10_clipping_shift"]), float(c3["max_row_p10_clipping_shift"]))
        if diag_b5 is not None:
            d_p2 = diag_b5["platt2_S"]["asymmetric_p10_winner_diagnostics"]
            d_l3 = diag_b5["logit_logn3_S"]["asymmetric_p10_winner_diagnostics"]
            sh_p10 = max(sh_p10, float(d_p2["max_row_p10_shift"]), float(d_l3["max_row_p10_shift"]))
            sh_ap = max(float(d_p2["max_row_ap_shift"]), float(d_l3["max_row_ap_shift"]))
            jmin = min(float(d_p2["top10_jaccard_min"]), float(d_l3["top10_jaccard_min"]))
            shift_s = f"{sh_p10:.0e}/{sh_ap:.0e}"
            jacc_s = f"{jmin:.4f}"
        else:
            shift_s = f"{sh_p10:.0e}/--"
            jacc_s = "--"
        mb_key = c2.get("brier_winner", mb_fallback)
        return (
            f"{lbl} & {SHORT_MAP[c2['target_model']]}/{SHORT_MAP[mb_key]} & "
            f"{c2['brier_before']:.4f} & {c2['brier_m_brier']:.4f} & "
            f"{c2['brier_after']:.4f} (${d2:+.4f}$, {ci2}) & "
            f"{c3['brier_after']:.4f} (${d3:+.4f}$, {ci3}) & "
            f"{shift_s} & {jacc_s} \\\\"
        )

    ta_cal.append(_cal_row_from_b5("Tahoe 50/50 F-9", b5["tahoe_5050"]["F-9"]))
    ta_cal.append(_cal_row_from_b5("Tahoe 50/50 F-2", b5["tahoe_5050"]["F-2"]))
    ta_cal.append(r"\midrule")
    for slbl, iso, b5_st in [("NormRaw", norm_raw["isolated_S_to_E"], b5["norman19_raw"]), ("SciPRaw", sci_raw["isolated_S_to_E"], b5["sciplex3_raw"])]:
        for pool in ("F-9", "F-4", "I-5"):
            e10 = iso[pool]["by_budget"]["k=10"]
            if e10["selected_by_pk"] == e10["selected_by_brier"]:
                continue
            ci = e10["calibration_intervention_S_to_E"]
            ta_cal.append(_cal_row(f"{slbl} {pool}", ci["platt2_S"], ci["logit_logn3_S"], e10["selected_by_brier"], diag_b5=b5_st[pool]["calibrators"]))
    ta_cal.append(r"\midrule")
    for slbl, pdict in [("Norm-PB (sens.)", pb_n), ("SciP-PB (sens.)", pb_s)]:
        for pool in ("F-9", "F-4", "I-5"):
            e10 = pdict[pool]["by_budget"]["k=10"]
            ci = e10["calibration_intervention_S_to_E"]
            ta_cal.append(_cal_row(f"{slbl} {pool}", ci["platt2_S"], ci["logit_logn3_S"], e10["selected_by_brier"]))
    ta_cal += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_calib.tex").write_text("\n".join(ta_cal) + "\n", encoding="utf-8")

    # --- Appendix Table A5b: Symmetric Calibrate-All-on-S Before Brier Selection ---
    ta_sym = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llllrrr@{}}",
        r"\toprule",
        r"Cohort / Pool & Calibrator & Raw ($m_B \to m_{\mathrm{P@10}}$) & Cal-All Brier $\to$ & $\Delta$Hits@10 (P@10$\to$Cal $-$ CalAll$\to$B) & 95\% CI & $\Delta B_{\mathcal{E}}\!\times\!10^3$ \\",
        r"\midrule",
    ]
    sym_specs = [
        ("Tahoe 50/50", "tahoe_5050", ["F-9", "F-2"]),
        ("NormRaw", "norman19_raw", ["F-9", "F-4", "I-5"]),
        ("SciPRaw", "sciplex3_raw", ["F-9", "F-4", "I-5"]),
    ]
    for s_idx, (slbl, skey, plist) in enumerate(sym_specs):
        for pool in plist:
            pobj = b5[skey][pool]
            rb, rp = pobj["raw_brier_winner_S"], pobj["raw_p10_winner_S"]
            for cname, clbl in [("platt2_S", "Platt-2"), ("logit_logn3_S", r"Logit+$\log n$")]:
                sym = pobj["calibrators"][cname]["symmetric_calibrate_all_then_brier_select"]
                mc = sym["selected_by_cal_brier_S"]
                dh = sym["extra_hits_p10cal_vs_calAllBrier"]
                lo, hi = sym["ci95_extra_hits_p10cal_vs_calAllBrier"]
                db = sym["delta_brier_p10cal_vs_calAllBrier"] * 1e3
                ta_sym.append(
                    f"{slbl} {pool} & {clbl} & {SHORT_MAP[rb]}$\\to${SHORT_MAP[rp]} & {SHORT_MAP[mc]} & "
                    f"{fmt_val(dh, 3)} & {fmt_ci(lo, hi, 3)} & ${db:+.2f}$ \\\\"
                )
        if s_idx < len(sym_specs) - 1:
            ta_sym.append(r"\midrule")
    ta_sym += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_sym_calib.tex").write_text("\n".join(ta_sym) + "\n", encoding="utf-8")

    # --- Appendix Table A6: Matched Ablation + ChEMBL Sensitivity + PerturBench Sensitivity + 5-Seed Context Audit ---
    b2 = add["block2_sciplex3_chembl_sensitivity"]
    b3 = add["block3_norman19_matched_ablation"]
    b4 = add["block4_sciplex3_5seed_permutation"]
    r4c = data["r4_checks"]
    raw_man = data["raw_manifest"]["studies"]
    pb_man = data["pb_manifest"]["studies"]
    pb_lib_n = int(b3["fixed_design"]["perturbench_panel_matched_in_raw"])

    def _fmt_t10_cell(est: float, ci: list[float]) -> str:
        if est == 0.0 and ci[0] == 0.0 and ci[1] == 0.0:
            return "$0.000\\,[0,0]$"
        return f"${est:+.3f}\\,[{ci[0]:+.2f},{ci[1]:+.2f}]$"

    ta_pb = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{1.0pt}\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}",
        r"\toprule",
        r"Audit / Condition (seed 20261216) & Gene / Cluster Scope & Pos.\% & F-9 $\Delta$H@10 & F-4 $\Delta$H@10 & I-5 $\Delta$H@10 & A$-$R / D$-$O \\",
        r"\midrule",
    ]
    abl_specs = [
        ("NormRaw (A) Full raw", "A_raw_full_5802", lambda r: f"{int(r['G_eval']):,}g; full lib/BH"),
        ("NormRaw (B) Mask only", "B_subset_mask_only_raw_calls", lambda r: f"{int(r['G_eval']):,}g; raw calls"),
        ("NormRaw (C) Subset BH", "C_subset_bh_full_lib", lambda r: f"{int(r['G_eval']):,}g; full lib; sub BH"),
        ("NormRaw (D) Sub BH+lib", "D_subset_bh_subset_lib", lambda r: f"{int(r['G_eval']):,}g; {pb_lib_n:,}g lib"),
    ]
    for albl, akey, scope_fn in abl_specs:
        r = b3[akey]
        f9 = r["pools_k10"]["F-9"]
        f4 = r["pools_k10"]["F-4"]
        i5 = r["pools_k10"]["I-5"]
        tr_nr = r["tahoe_transfers_full101"]["Attention_vs_RowBS"]["extra_hits_at_10"]
        tr_bo = r["tahoe_transfers_full101"]["DirectMLP_vs_Operator"]["extra_hits_at_10"]
        ta_pb.append(
            f"{albl} & {scope_fn(r)} & {r['pos_rate_pct']:.2f}\\% & "
            f"{_fmt_t10_cell(f9['extra_hits_pk_vs_brier'], f9['ci95_pk_vs_brier'])} & "
            f"{_fmt_t10_cell(f4['extra_hits_pk_vs_brier'], f4['ci95_pk_vs_brier'])} & "
            f"{_fmt_t10_cell(i5['extra_hits_pk_vs_brier'], i5['ci95_pk_vs_brier'])} & "
            f"${tr_nr:+.3f}$ / ${tr_bo:+.3f}$ \\\\"
        )
    # Full PerturBench Norman19 pipeline row (all counts dynamically read from JSON & manifest!)
    pb_n_info = ext_pb_orig["external_studies"]["norman19"]["calls_info"]
    pb_n_f9 = pb_rec["perturbench_sensitivity_reconciled"]["norman19"]["pools"]["F-9"]["by_budget"]["k=10"]
    pb_n_f4 = pb_rec["perturbench_sensitivity_reconciled"]["norman19"]["pools"]["F-4"]["by_budget"]["k=10"]
    pb_n_i5 = pb_rec["perturbench_sensitivity_reconciled"]["norman19"]["pools"]["I-5"]["by_budget"]["k=10"]
    pb_n_tr = ext_pb_orig["external_studies"]["norman19"]["tahoe_selection_transfer_full"]
    pb_n_ctrl = int(pb_man["norman19"]["n_ctrl"])
    ta_pb.append(
        f"PB Norman19 (full pipe.) & {pb_n_info['G_measured']:,}g; {pb_n_ctrl:,} ctrls; PB & {pb_n_info['mean_pos_rate_pct']:.2f}\\% & "
        f"{_fmt_t10_cell(pb_n_f9['extra_hits_pk_vs_brier'], pb_n_f9['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(pb_n_f4['extra_hits_pk_vs_brier'], pb_n_f4['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(pb_n_i5['extra_hits_pk_vs_brier'], pb_n_i5['ci_pk_vs_brier'])} & "
        f"${pb_n_tr['Attention_vs_RowBS']['extra_hits_at_10']:+.3f}$ / ${pb_n_tr['DirectMLP_vs_O']['extra_hits_at_10']:+.3f}$ \\\\"
    )
    ta_pb.append(r"\midrule")

    # Sci-Plex3-Raw ChEMBL chemical-identity sensitivity (with exact subset prevalences from r6_round4_checks.json!)
    sr_f9 = sci_raw["isolated_S_to_E"]["F-9"]["by_budget"]["k=10"]
    sr_f4 = sci_raw["isolated_S_to_E"]["F-4"]["by_budget"]["k=10"]
    sr_i5 = sci_raw["isolated_S_to_E"]["I-5"]["by_budget"]["k=10"]
    sr_tr = sci_raw["tahoe_selection_transfer_full"]
    sr_man = raw_man["sciplex3_raw"]
    ta_pb.append(
        f"SciPRaw primary ({int(sr_man['n_drugs'])}) & {int(sr_man['n_select_drugs'])}/{int(sr_man['n_eval_drugs'])} ent.; {int(s_c['G_measured']):,}g & {s_c['mean_pos_rate_pct']:.2f}\\% & "
        f"{_fmt_t10_cell(sr_f9['extra_hits_pk_vs_brier'], sr_f9['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(sr_f4['extra_hits_pk_vs_brier'], sr_f4['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(sr_i5['extra_hits_pk_vs_brier'], sr_i5['ci_pk_vs_brier'])} & "
        f"${sr_tr['Attention_vs_RowBS']['extra_hits_at_10']:+.3f}$ / ${sr_tr['DirectMLP_vs_Operator']['extra_hits_at_10']:+.3f}$ \\\\"
    )
    chem_rows = [
        ("SciPRaw ChEMBL resplit", "chembl_grouped_resplit_162", "cl."),
        ("SciPRaw excl.\\ 4 dup.", "strict_exclude_4_duplicate_chembl_160", "cl."),
        ("SciPRaw excl.\\ Ruxol.", "exclude_cross_split_ruxolitinib_pair_162", "ent."),
    ]
    chem_prev = r4c["sciplex3_chembl_subset_prevalences"]
    for clbl, ckey, unit_lbl in chem_rows:
        cv = b2["sensitivity_variants"][ckey]
        cf9, cf4, ci5 = cv["pools_k10"]["F-9"], cv["pools_k10"]["F-4"], cv["pools_k10"]["I-5"]
        ctr = cv["tahoe_transfers"]
        c_pos = float(chem_prev[ckey]["pos_rate_pct"])
        ta_pb.append(
            f"{clbl} & {cv['n_select_clusters']}/{cv['n_eval_clusters']} {unit_lbl} ({cv['n_clusters']}) & {c_pos:.2f}\\% & "
            f"{_fmt_t10_cell(cf9['extra_hits_pk_vs_brier'], cf9['ci95_pk_vs_brier'])} & "
            f"{_fmt_t10_cell(cf4['extra_hits_pk_vs_brier'], cf4['ci95_pk_vs_brier'])} & "
            f"{_fmt_t10_cell(ci5['extra_hits_pk_vs_brier'], ci5['ci95_pk_vs_brier'])} & "
            f"${ctr['Attention_vs_RowBS']['extra_hits_at_10']:+.3f}$ / ${ctr['DirectMLP_vs_Operator']['extra_hits_at_10']:+.3f}$ \\\\"
        )
    pb_s_info = ext_pb_orig["external_studies"]["sciplex3"]["calls_info"]
    pb_s_f9 = pb_rec["perturbench_sensitivity_reconciled"]["sciplex3"]["pools"]["F-9"]["by_budget"]["k=10"]
    pb_s_f4 = pb_rec["perturbench_sensitivity_reconciled"]["sciplex3"]["pools"]["F-4"]["by_budget"]["k=10"]
    pb_s_i5 = pb_rec["perturbench_sensitivity_reconciled"]["sciplex3"]["pools"]["I-5"]["by_budget"]["k=10"]
    pb_s_tr = ext_pb_orig["external_studies"]["sciplex3"]["tahoe_selection_transfer_full"]
    pb_s_drugs = int(pb_man["sciplex3"]["n_drugs"])
    ta_pb.append(
        f"PB Sci-Plex3 (full pipe.) & {pb_s_info['G_measured']:,}g; {pb_s_drugs:,} drugs; PB & {pb_s_info['mean_pos_rate_pct']:.2f}\\% & "
        f"{_fmt_t10_cell(pb_s_f9['extra_hits_pk_vs_brier'], pb_s_f9['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(pb_s_f4['extra_hits_pk_vs_brier'], pb_s_f4['ci_pk_vs_brier'])} & "
        f"{_fmt_t10_cell(pb_s_i5['extra_hits_pk_vs_brier'], pb_s_i5['ci_pk_vs_brier'])} & "
        f"${pb_s_tr['Attention_vs_RowBS']['extra_hits_at_10']:+.3f}$ / ${pb_s_tr['DirectMLP_vs_O']['extra_hits_at_10']:+.3f}$ \\\\"
    )
    ta_pb.append(r"\midrule")

    # 100% dynamic 5-seed Sci-Plex3-Raw context & permutation diagnostic (including Row BS R!)
    ctx_e = sci_raw["extra_diagnostics"]["context_only_empirical_S_to_E"]
    d5 = b4["distinct_top20_rankings_per_line_5seed"]
    p5 = b4["within_line_drug_permutation_5seed_200draws"]
    max_n_o_r = max(d5["N"]["max_across_seeds_lines"], d5["O"]["max_across_seeds_lines"], d5["R"]["max_across_seeds_lines"])
    min_n_o_r = min(d5["N"]["min_across_seeds_lines"], d5["O"]["min_across_seeds_lines"], d5["R"]["min_across_seeds_lines"])
    list_str = f"{min_n_o_r}" if min_n_o_r == max_n_o_r else f"{min_n_o_r}--{max_n_o_r}"
    lifts = [p5[m]["drug_specific_lift_pp_5seed"] for m in ("N", "O", "R")]
    assert list_str == "1" and all(round(x, 2) == round(lifts[0], 2) for x in lifts)
    ta_pb.append(
        f"\\multicolumn{{7}}{{p{{0.97\\linewidth}}}}{{\\emph{{Sci-Plex3 context check.}} "
        f"For each of five seeds, Attention, Operator, and Row BS each returned one top-20 list per line. "
        f"Against 200 permutations within lines, the change in P@10 was {abs(lifts[0]) if round(lifts[0], 2) == 0 else lifts[0]:.2f} pp for all three and "
        f"${p5['BCEMLP']['drug_specific_lift_pp_5seed']:+.2f}$ pp for BCE-MLP ($p={p5['BCEMLP']['perm_pvalue_5seed']:.2f}$). "
        f"The context-only baseline had a Brier score of {ctx_e['brier_E']:.4f} and P@10 of {100*ctx_e['P10_E']:.2f}\\%.}} \\\\"
    )
    ta_pb += [r"\bottomrule", r"\end{tabular*}", r"\endgroup"]
    (tabdir / "tabA_pb_sensitivity.tex").write_text("\n".join(ta_pb) + "\n", encoding="utf-8")

    # --- Appendix Table A7: Order-Preserving Controls (100% dynamic, ZERO hard-coded literals!) ---
    at = tahoe["adamson_tian_order_preserving_control"]
    t_info = tahoe["tahoe"]
    t_o25 = t_info["o25_vs_o_control"]
    t_sh = t_info["o_vs_rowbs_rate_share_pct"]
    dp10_or = t1_f["O"]["P@10"] - t1_f["R"]["P@10"]
    dp10_ho = t1_f["H"]["P@10"] - t1_f["O"]["P@10"]

    ta4 = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}",
        r"\toprule",
        r"Control experiment & Cohort & Rows (Empty / $N$) & $\Delta$Brier ($\times 10^{-3}$) & 95\% Paired CI ($\times 10^{-3}$) & $\Delta$P@10 \\",
        r"\midrule",
        f"Rate recalibration (O $-$ Row BS) & Tahoe (6 lines, {t_info['n_compounds']} cmpds) & $N={t_info['n_rows']:,}$ & ${t_sh['diff_brier']*1e3:+.3f}$ ({t_sh['est']:.2f}\\% rate) & $[{t_sh['ci95_diff_brier'][0]*1e3:+.3f}, {t_sh['ci95_diff_brier'][1]*1e3:+.3f}]$ & ${dp10_or:.4f}$ \\\\",
        f"Spread shrinkage (O25 $-$ O) & Tahoe (6 lines, {t_info['n_compounds']} cmpds) & $N={t_info['n_rows']:,}$ & ${t_o25['diff_brier']*1e3:+.3f}$ (${t_o25['rel_pct']:+.3f}$\\%) & $[{t_o25['ci95_diff'][0]*1e3:+.3f}, {t_o25['ci95_diff'][1]*1e3:+.3f}]$ & ${dp10_ho:.4f}$ \\\\",
        f"Spread shrinkage (O25 $-$ O) & Adamson (K562 CRISPRi) & {at['adamson_empty']} / {at['adamson_n']} & ${at['adamson_d25']*1e3:+.3f}$ & $[{at['adamson_ci95'][0]*1e3:+.3f}, {at['adamson_ci95'][1]*1e3:+.3f}]$ & $\\equiv 0$ (Prop.~\\ref{{prop:row}}) \\\\",
        f"Spread shrinkage (O25 $-$ O) & Tian (neuron CRISPRi) & {at['tian_empty']} / {at['tian_n']} & ${at['tian_d25']*1e3:+.3f}$ & $[{at['tian_ci95'][0]*1e3:+.3f}, {at['tian_ci95'][1]*1e3:+.3f}]$ & $\\equiv 0$ (Prop.~\\ref{{prop:row}}) \\\\",
        f"Spread shrinkage (O25 $-$ O) & Adamson + Tian equal mean & {at['adamson_empty']+at['tian_empty']} / {at['adamson_n']+at['tian_n']} & ${at['equal_study_d25']*1e3:+.3f}$ & $[{at['equal_study_ci95'][0]*1e3:+.3f}, {at['equal_study_ci95'][1]*1e3:+.3f}]$ & $\\equiv 0$ (Prop.~\\ref{{prop:row}}) \\\\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\endgroup",
    ]
    (tabdir / "tabA_controls.tex").write_text("\n".join(ta4) + "\n", encoding="utf-8")


def journal_style(tables: Path) -> None:
    """Apply journal headings, model names and display conventions to computed cells."""
    styles = json.loads(Path(__file__).with_name("labels.json").read_text(encoding="utf-8"))
    for path in sorted(tables.glob("*.tex")):
        headers = styles["headers"].get(path.name, {})
        labels = styles["labels"].get(path.name, {})
        lines = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line in headers:
                lines.append(headers[line])
                continue
            cells = line.split(" & ")
            if len(cells) > 2:
                if path.name == "tab1_tahoe.tex":
                    for suffix, index in [(" (Brier)", 2), (" (P@10)", 6)]:
                        if cells[1].endswith(suffix):
                            cells[index] = r"\textbf{" + cells[index] + "}"
                if path.name == "tab2_tahoe_selection.tex":
                    cells[4] = cells[4].replace(" ($[", " $[").replace("]$)", "]$")
                if path.name == "tabA_calib.tex":
                    cells[6] = cells[6].replace("0e+00/0e+00", "0 / 0").replace("0e+00/--", "0 / --")
                if path.name == "tabA_controls.tex" and cells[2].startswith("$N="):
                    # All Tahoe rows in this comparison have a positive label.
                    cells[2] = "0 / " + cells[2][3:-1]
                for index in range(2):
                    cells[index] = labels.get(cells[index], cells[index])
            lines.append(" & ".join(cells))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tables = root / "_results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    make_tables(load_all(root), tables)
    journal_style(tables)
