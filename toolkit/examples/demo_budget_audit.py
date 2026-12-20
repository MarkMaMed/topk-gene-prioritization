"""End-to-end runnable example of vc_budget_eval on arbitrary model predictions.

Demonstrates:
1. Evaluating 3 arbitrary models with binary labels, masks, ties, and empty-positive rows.
2. Exact Proposition 2.2 decomposition and implicit budget weights vs. Precision@10.
3. Constructive Corollary 2.3 sign reversal on a strictly crossing row.
4. Leak-guarded isolated Selection (S) -> Evaluation (E) model-selection regret audit.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from vc_budget_eval import (
    construct_reversal_spacings,
    decompose_brier_pair,
    evaluate_panel,
    isolated_selection_audit,
)


def main() -> None:
    rng = np.random.default_rng(42)
    n_groups = 60
    rows_per_group = 2
    n_rows = n_groups * rows_per_group
    n_genes = 200

    group_ids = np.repeat(np.arange(n_groups), rows_per_group)
    strata = np.tile(["LineA", "LineB"], n_groups)

    # Arbitrary boolean valid-gene masks (approx 90% tested)
    masks = rng.random((n_rows, n_genes)) < 0.90

    # Generate binary DE labels including 10 empty-positive rows (K = 0)
    latent = rng.normal(0.0, 1.0, size=(n_rows, n_genes))
    labels = (latent > 1.25).astype(np.int64)
    labels[:10, :] = 0  # explicit empty-positive rows
    labels[~masks] = 0

    # Model A: well-calibrated row rates, good mid-rank recall, noisy top-10 (with ties)
    noise_a = rng.normal(0.0, 0.9, size=(n_rows, n_genes))
    scores_a = 1.0 / (1.0 + np.exp(-(0.85 * (latent + noise_a) - 2.1)))
    scores_a = np.round(scores_a, 2)  # deliberate ties

    # Model B: miscalibrated high row mean (worse Brier), strong top-10 concentration, noisy tail
    noise_b = rng.normal(0.0, 1.3, size=(n_rows, n_genes))
    top_signal = np.where(latent > 1.35, 2.2 * latent + 0.3 * noise_b, 0.35 * latent + noise_b)
    scores_b = 1.0 / (1.0 + np.exp(-(0.80 * top_signal - 0.5)))

    # Model C: constant per-row baseline (all ties within each row)
    scores_c = np.full((n_rows, n_genes), 0.10, dtype=np.float64)

    preds = {"Calibrated_A": scores_a, "TopRank_B": scores_b, "Constant_C": scores_c}

    report = evaluate_panel(
        preds,
        labels,
        masks=masks,
        budgets=(5, 10, 20, 50),
        reference_model="Calibrated_A",
        check_probability_bounds=True,
    )

    print("=== 1. Panel Summary ===")
    for name, s in report["summary"].items():
        print(
            f"  {name:14s} | Brier={s['brier']:.5f} (R={s['rate_error']:.5f}, C={s['centered_error']:.5f}) "
            f"| AP={s['ap']:.4f} | P@10={s['P@10']:.4f} ({s['Hits@10']:.2f} hits/10) "
            f"| ECE={s['ece']:.4f} | empty_rows={s['empty_rows']}"
        )

    print("\n=== 2. Proposition 2.2 Pairwise Decomposition (Calibrated_A minus comparator) ===")
    for comp, p in report["pairwise_vs_ref"].items():
        print(
            f"  vs {comp:12s} | dB={p['delta_brier']:+.5f} = dR({p['delta_rate']:+.5f}) "
            f"+ S({p['spread_shape']:+.5f}) + A({p['order_term']:+.5f}) "
            f"| max_abel_err={p['max_abel_abs_error']:.2e} "
            f"| crossing={p['crossing_pct']:.1f}% "
            f"| top-10 weight share={p['implicit_weight_share_le_10']*100:.1f}%"
        )

    print("\n=== 3. Constructive Corollary 2.3 Check on a Strictly Crossing Row ===")
    for i in range(10, n_rows):
        dec = decompose_brier_pair(scores_a[i], scores_b[i], labels[i], mask=masks[i])
        if dec.crossing_status == "strict_crossing":
            res = construct_reversal_spacings(scores_a[i], scores_b[i], labels[i], mask=masks[i])
            assert res is not None
            _, _, a_fav_a, a_fav_b = res
            print(
                f"  Row {i}: strict crossing (min dH={dec.min_cum_hit_diff:.2f}, max dH={dec.max_cum_hit_diff:.2f}) "
                f"-> constructive spacings yield A_favor_A={a_fav_a:+.5f} (<0) and A_favor_B={a_fav_b:+.5f} (>0)"
            )
            break

    print("\n=== 4. Leak-Guarded Isolated Selection (S -> E) Regret Audit ===")
    select_mask = group_ids < (n_groups // 2)  # 30 groups in S, 30 disjoint groups in E
    audit = isolated_selection_audit(
        report["per_row"],
        group_ids=group_ids,
        select_mask=select_mask,
        candidate_models=["Calibrated_A", "TopRank_B", "Constant_C"],
        budget_k=10,
        strata=strata,
        n_boot=5000,
        seed=20261215,
    )
    print(
        f"  Selected on S ({audit.n_select_groups} groups): "
        f"Brier -> {audit.selected_by_brier}, AP -> {audit.selected_by_ap}, P@10 -> {audit.selected_by_pk}"
    )
    print(
        f"  Held-out on E ({audit.n_eval_groups} disjoint groups): "
        f"extra hits/10 (P@10 vs Brier) = {audit.extra_hits_pk_vs_brier:+.3f}, "
        f"{int(round(100*audit.confidence_level))}% paired cluster CI = "
        f"[{audit.ci_pk_vs_brier[0]:+.3f}, {audit.ci_pk_vs_brier[1]:+.3f}]"
    )


if __name__ == "__main__":
    main()
