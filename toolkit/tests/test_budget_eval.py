"""Comprehensive unit, regression, and integration test suite for vc_budget_eval (19 tests):
exact permutation-averaged ties, empty/all-positive rows, masks, Proposition 2.2
identities, Corollary 2.3 constructive reversals (including 301-gene asymmetric,
20,000-gene untied, 20,000-gene tied dominance, 120,001-gene large-G construction,
float64 representability guards, and 200-trial dominance impossibility checks),
tie-safe ECE, strict S->E isolation, mixed-type/masked/real/complex/NaT/byte-string
group-ID guards, tie_tol validation, clipped-budget hit consistency and partial-Hits@k
schema validation, uint8 precision subtraction, aggregate vs. row-wise P@k tie
diagnostics, and end-to-end scoring-consumer integration tests on synthetic archives.
"""

from __future__ import annotations

from collections import UserList, deque
import itertools
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from vc_budget_eval import (
    construct_reversal_spacings,
    decompose_brier_pair,
    evaluate_panel,
    grouped_cv_selection_audit,
    isolated_selection_audit,
    row_rank_profile,
    tie_safe_ece_bins,
)


def _bruteforce_expected_hits(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    g = len(scores)
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    blocks = []
    start = 0
    for i in range(1, g + 1):
        if i == g or s_sorted[i] != s_sorted[start]:
            blocks.append(y_sorted[start:i].tolist())
            start = i

    block_perms = [list(itertools.permutations(b)) for b in blocks]
    all_orders = list(itertools.product(*block_perms))
    cum = np.zeros(g, dtype=np.float64)
    for combo in all_orders:
        flat = [v for part in combo for v in part]
        cum += np.cumsum(flat)
    return cum / len(all_orders)


def test_ties_match_bruteforce_permutation_expectation() -> None:
    scores = np.array([0.9, 0.7, 0.7, 0.7, 0.4, 0.4, 0.1])
    labels = np.array([1, 1, 0, 1, 0, 1, 0])
    prof = row_rank_profile(scores, labels)
    bf = _bruteforce_expected_hits(scores, labels)
    np.testing.assert_allclose(prof.cum_hits, bf, atol=1e-12)
    assert abs(prof.precision_at(2) - 5.0 / 6.0) < 1e-12
    assert abs(prof.precision_at(3) - (1.0 + 4.0 / 3.0) / 3.0) < 1e-12


def test_constant_all_tied_row() -> None:
    scores = np.full(10, 0.3)
    labels = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    prof = row_rank_profile(scores, labels)
    assert abs(prof.variance) < 1e-15
    assert abs(prof.covariance) < 1e-15
    assert abs(prof.ap - 0.3) < 1e-12
    for k in range(1, 11):
        assert abs(prof.precision_at(k) - 0.3) < 1e-12
    assert abs(prof.brier - (0.3 * 0.7)) < 1e-12


def test_empty_positive_and_all_positive_rows() -> None:
    s = np.array([0.8, 0.6, 0.4, 0.2, 0.1])
    p_empty = row_rank_profile(s, np.zeros(5))
    assert p_empty.n_pos == 0 and p_empty.ap == 0.0 and p_empty.precision_at(3) == 0.0
    assert abs(p_empty.brier - np.mean(s**2)) < 1e-12

    p_all = row_rank_profile(s, np.ones(5))
    assert p_all.n_pos == 5 and abs(p_all.ap - 1.0) < 1e-12 and abs(p_all.precision_at(3) - 1.0) < 1e-12


def test_masks_and_empty_mask_handling() -> None:
    s = np.array([0.9, np.nan, 0.5, np.inf, 0.2])
    y = np.array([1, 99, 0, -1, 1], dtype=float)
    m = np.array([True, False, True, False, True])
    prof = row_rank_profile(s, y, mask=m)
    assert prof.n_genes == 3 and prof.n_pos == 2 and abs(prof.precision_at(1) - 1.0) < 1e-12

    with pytest.raises(ValueError, match="zero valid"):
        row_rank_profile(s, y, mask=np.zeros(5, dtype=bool))

    preds = {"M1": np.array([[0.8, 0.2, 0.1], [0.5, 0.5, 0.5]])}
    ys = np.array([[1, 0, 0], [0, 1, 0]])
    ms = np.array([[True, True, True], [False, False, False]])
    with pytest.raises(ValueError, match="zero valid"):
        evaluate_panel(preds, ys, masks=ms, budgets=(2,))
    rep = evaluate_panel(preds, ys, masks=ms, budgets=(2,), allow_empty_masks=True)
    assert rep["valid_row_indices"].tolist() == [0] and rep["skipped_rows"].tolist() == [1]


def test_single_gene_and_budget_bounds() -> None:
    prof = row_rank_profile(np.array([0.4]), np.array([1.0]))
    assert prof.n_genes == 1 and prof.precision_at(1) == 1.0
    with pytest.raises(ValueError, match="exceeds valid gene count"):
        prof.precision_at(2)
    assert prof.precision_at(2, clip_budget=True) == 1.0
    with pytest.raises(ValueError, match="must be >= 1"):
        prof.precision_at(0)
    with pytest.raises(ValueError, match="must be an integer"):
        prof.precision_at(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an integer"):
        prof.precision_at(True)  # type: ignore[arg-type]

    dec = decompose_brier_pair(np.array([0.4]), np.array([0.7]), np.array([1.0]))
    assert dec.identity_abs_error < 1e-12 and dec.crossing_status == "identical"


def test_prop22_exact_identity_abel_and_contributions() -> None:
    rng = np.random.default_rng(1234)
    for trial in range(40):
        g = int(rng.integers(5, 80))
        p = rng.uniform(0.0, 1.0, size=g)
        q = rng.uniform(0.0, 1.0, size=g)
        if trial % 3 == 0:
            p = np.round(p, 1)
            q = np.round(q, 1)
        y = np.zeros(g) if trial % 7 == 0 else (np.ones(g) if trial % 11 == 0 else rng.integers(0, 2, size=g).astype(float))
        dec = decompose_brier_pair(p, q, y, check_probability_bounds=True)
        assert dec.identity_abs_error < 1e-12
        assert dec.abel_abs_error < 1e-11
        assert abs(np.sum(dec.budget_contributions) - dec.abel_order_term) < 1e-12
        assert np.all(dec.budget_weights >= -1e-15)


def test_tie_block_extremum_domain_adjoins_zero() -> None:
    """Closed-domain extremum check: adjoining k=0, G ensures min=0 and strictly positive max >= 1/G."""
    y = np.array([1, 0, 1, 0, 0], dtype=float)
    p = np.array([1.0, 1.0, 0.5, 0.0, 0.0])
    q = np.full(5, 0.4)
    dec = decompose_brier_pair(p, q, y)
    assert dec.crossing_status == "p_dominates"
    assert dec.min_cum_hit_diff == 0.0
    assert dec.max_cum_hit_diff >= 1.0 / 5.0 - 1e-12  # 0.8 >= 0.2


def test_corollary23_constructive_reversal_and_dominance_impossibility() -> None:
    y = np.array([1, 0, 0, 0, 0, 1], dtype=float)
    p = np.array([0.9, 0.5, 0.4, 0.3, 0.2, 0.1])
    q = np.array([0.8, 0.9, 0.4, 0.3, 0.2, 0.7])
    dec = decompose_brier_pair(p, q, y)
    assert dec.crossing_status == "strict_crossing"
    rev = construct_reversal_spacings(p, q, y)
    assert rev is not None
    s_p, s_q, a_p, a_q = rev
    assert np.all((s_p > 0) & (s_p < 1)) and np.all(np.diff(s_p) < 0)
    assert np.all((s_q > 0) & (s_q < 1)) and np.all(np.diff(s_q) < 0)
    assert a_p < 0.0 < a_q

    # Dominance case
    p_dom = np.array([0.9, 0.8, 0.5, 0.4, 0.3, 0.1])
    y_dom = np.array([1, 1, 0, 0, 0, 0], dtype=float)
    q_sub = np.array([0.4, 0.3, 0.9, 0.8, 0.2, 0.1])
    assert decompose_brier_pair(p_dom, q_sub, y_dom).crossing_status == "p_dominates"
    assert construct_reversal_spacings(p_dom, q_sub, y_dom) is None


def test_corollary23_regression_extreme_asymmetric_301_and_nonhalf_means() -> None:
    """Regression: g=301 asymmetric crossing across non-half base means (0.1, 0.5, 0.9)."""
    g = 301
    y = np.zeros(g, dtype=float)
    y[1] = 1.0
    y[-149:] = 1.0
    p = np.linspace(0.99, 0.01, g)
    q = np.full(g, 0.5)
    dec = decompose_brier_pair(p, q, y)
    assert dec.crossing_status == "strict_crossing"
    for mean_val in (0.1, 0.5, 0.9):
        res = construct_reversal_spacings(p, q, y, base_mean=mean_val)
        assert res is not None
        s_p, s_q, a_p, a_q = res
        assert np.all((s_p > 0.0) & (s_p < 1.0)) and np.all(np.diff(s_p) < 0.0)
        assert np.all((s_q > 0.0) & (s_q < 1.0)) and np.all(np.diff(s_q) < 0.0)
        assert abs(np.mean(s_p) - mean_val) < 1e-12
        assert abs(np.mean(s_q) - mean_val) < 1e-12
        assert a_p < 0.0 < a_q

    with pytest.raises(ValueError, match="strictly in"):
        construct_reversal_spacings(p, q, y, base_mean=0.0)
    with pytest.raises(ValueError, match="strictly in"):
        construct_reversal_spacings(p, q, y, base_mean=1.0)


def test_corollary23_regression_large_untied_20000_genes() -> None:
    """Regression: strictly ranked untied 20,000-gene extreme crossing + float64 representability guard."""
    g = 20000
    y = np.zeros(g, dtype=float)
    y[0] = 1.0
    y[10000:] = 1.0
    p = np.linspace(0.999, 0.001, g)
    # q puts index 1 (label 0) first -> H_q(1)=0 < H_p(1)=1 (+1), then puts all 10,000 positives next (-9998)
    q = np.linspace(0.001, 0.998, g)
    q[0] = 0.0001
    q[1] = 0.9999
    dec = decompose_brier_pair(p, q, y)
    assert dec.crossing_status == "strict_crossing"
    res = construct_reversal_spacings(p, q, y, base_mean=0.25)
    assert res is not None
    s_p, s_q, a_p, a_q = res
    assert np.all((s_p > 0.0) & (s_p < 1.0)) and np.all(np.diff(s_p) < 0.0)
    assert np.all((s_q > 0.0) & (s_q < 1.0)) and np.all(np.diff(s_q) < 0.0)
    assert a_p < 0.0 < a_q

    # Near-boundary base_mean where float64 cannot resolve 20,000 strictly decreasing probabilities
    with pytest.raises(ValueError, match="float64"):
        construct_reversal_spacings(p, q, y, base_mean=0.99999999)


def test_corollary23_large_120001_genes_valid_float64_construction() -> None:
    """Large-G asymmetric crossing (120,001 genes, base_mean=0.5) must succeed when float64 preserves monotonicity."""
    g = 120001
    p = np.linspace(0.99, 0.01, g)
    q = np.full(g, 0.5)
    y = np.zeros(g, dtype=float)
    y[1] = 1.0
    y[-59999:] = 1.0
    res = construct_reversal_spacings(p, q, y, base_mean=0.5)
    assert res is not None
    s_p, s_q, a_p, a_q = res
    assert np.all((s_p > 0.0) & (s_p < 1.0)) and np.all(np.diff(s_p) < 0.0)
    assert np.all((s_q > 0.0) & (s_q < 1.0)) and np.all(np.diff(s_q) < 0.0)
    assert abs(float(np.mean(s_p)) - 0.5) < 1e-12
    assert abs(float(np.mean(s_q)) - 0.5) < 1e-12
    assert a_p < 0.0 < a_q


def test_corollary23_regression_large_20000_gene_tied_dominance() -> None:
    """Regression: 20,000-gene periodic labels vs constant forecast must classify as p_dominates (never drift)."""
    g = 20000
    p = np.linspace(0.99, 0.01, g)
    q = np.full(g, 0.5)
    for mod_thresh in (3, 4):
        y = (np.arange(g) % 5 < mod_thresh).astype(float)
        dec = decompose_brier_pair(p, q, y)
        assert dec.crossing_status == "p_dominates"
        assert dec.min_cum_hit_diff == 0.0
        assert dec.max_cum_hit_diff > 0.0
        assert construct_reversal_spacings(p, q, y) is None


def test_corollary23_200_trial_random_dominance_impossibility() -> None:
    """200-trial randomized check that dominated cumulative-hit pairs never yield opposite-sign order terms."""
    rng = np.random.default_rng(20261215)
    tested = 0
    while tested < 200:
        g = int(rng.integers(12, 60))
        y = rng.integers(0, 2, size=g).astype(float)
        if y.sum() == 0 or y.sum() == g:
            continue
        # Construct p to place positives strictly ahead of q (or tied), ensuring p dominates q
        p = y + rng.uniform(0.0, 0.3, size=g)
        p = np.clip(0.05 + 0.6 * p, 0.01, 0.99)
        q = rng.uniform(0.01, 0.99, size=g)
        if tested % 4 == 0:
            q = np.full(g, float(rng.uniform(0.1, 0.9)))
        dec = decompose_brier_pair(p, q, y)
        if dec.crossing_status != "p_dominates":
            continue
        assert construct_reversal_spacings(p, q, y) is None
        # Sample 5 arbitrary strictly decreasing common rank profiles: all must have A(s) <= 0
        prof_p = row_rank_profile(p, y)
        prof_q = row_rank_profile(q, y)
        uv_diff = prof_p.expected_centered_labels - prof_q.expected_centered_labels
        for _ in range(5):
            gaps = rng.exponential(scale=1.0, size=g - 1)
            s = np.concatenate([[1.0], 1.0 - np.cumsum(gaps) / (np.sum(gaps) * 1.1)])
            a_val = float(-2.0 * np.mean((s - np.mean(s)) * uv_diff))
            assert a_val <= 1e-12
        tested += 1


def test_tie_safe_ece_invariance_and_validation() -> None:
    p = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9])
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1, 0], dtype=float)
    ece1, tab1 = tie_safe_ece_bins(p, y, n_bins=4)
    rng = np.random.default_rng(99)
    for _ in range(10):
        perm = rng.permutation(len(p))
        ece2, tab2 = tie_safe_ece_bins(p[perm], y[perm], n_bins=4)
        assert abs(ece1 - ece2) < 1e-12
        np.testing.assert_allclose(tab1, tab2, atol=1e-12)

    # n_bins=0 must raise ValueError
    with pytest.raises(ValueError, match="must be >= 1"):
        tie_safe_ece_bins(np.array([0.99]), np.array([0]), n_bins=0)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        row_rank_profile(np.array([0.2, np.nan]), np.array([0, 1]))
    with pytest.raises(ValueError, match="binary"):
        row_rank_profile(np.array([0.2, 0.8]), np.array([0, 2]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        row_rank_profile(np.array([-0.1, 0.8]), np.array([0, 1]), check_probability_bounds=True)
    # Masked arrays must be rejected at both row and panel levels (never silently reveal hidden values)
    m_p = np.ma.masked_array([[0.9, 0.2], [0.8, 0.1]], mask=[[True, False], [False, False]])
    m_y = np.ma.masked_array([[1.0, 0.0], [1.0, 0.0]], mask=[[True, False], [False, False]])
    m_mask = np.ma.masked_array([[True, True], [True, True]], mask=[[True, False], [False, False]])
    y_clean = np.array([[1.0, 0.0], [1.0, 0.0]])
    p_clean = np.array([[0.9, 0.2], [0.8, 0.1]])
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": m_p}, y_clean, budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": p_clean}, m_y, budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": p_clean}, y_clean, masks=m_mask, budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        tie_safe_ece_bins(m_p.ravel(), y_clean.ravel())
    # Nested masked values inside object ndarrays or Python sequences must also be rejected
    nested_mask = np.full((1, 2), True, dtype=object)
    nested_mask[0, 0] = np.ma.array(False, mask=True)
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": np.array([[0.9, 0.1]])}, np.array([[1, 0]]), masks=nested_mask, budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": [np.ma.array([0.9, 0.1], mask=[True, False])]}, np.array([[1, 0]]), budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": np.array([[0.9, 0.1]])}, [np.ma.array([1, 0], mask=[True, False])], budgets=(1,))
    with pytest.raises(ValueError, match="masked"):
        tie_safe_ece_bins([np.ma.array([0.9, 0.1], mask=[True, False])], np.array([1, 0]))
    # Unmasked outer object MaskedArray containing internally masked scalar must be rejected
    outer_unmasked_obj = np.ma.array(nested_mask, mask=False)
    with pytest.raises(ValueError, match="masked"):
        evaluate_panel({"M1": np.array([[0.9, 0.1]])}, np.array([[1, 0]]), masks=outer_unmasked_obj, budgets=(1,))
    # Structured scalar with object field holding hidden masked Boolean (False or True) must be rejected
    for hidden in (False, True):
        t = np.ma.array(hidden, mask=True)
        struct_masks = np.ones((1, 2), dtype=object)
        struct_masks[0, 0] = np.array((t,), dtype=[("v", object)])[()]
        with pytest.raises(ValueError, match="masked"):
            evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], masks=struct_masks, budgets=(1,))
        with pytest.raises(ValueError, match="masked"):
            row_rank_profile([0.9, 0.1], [1, 0], mask=struct_masks[0])
        # Disallowed sequence containers (deque, UserList) wrapping masked values or plain values must be rejected
        for seq_cls in (deque, UserList):
            with pytest.raises(ValueError, match="masked"):
                evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], masks=[seq_cls([t, True])], budgets=(1,))
            with pytest.raises(ValueError, match="masked"):
                evaluate_panel(
                    {"M1": [seq_cls([np.ma.array(float(hidden), mask=True), 0.1])]},
                    [[1, 0]],
                    budgets=(1,),
                )
            with pytest.raises(ValueError, match="masked"):
                tie_safe_ece_bins(seq_cls([np.ma.array([float(hidden), 0.1], mask=[True, False])]), [1, 0], n_bins=1)
            with pytest.raises(ValueError, match="unsupported"):
                evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], masks=[seq_cls([True, True])], budgets=(1,))
    # Boxed 0-D arrays (NaN, inf, None, True) inside object-array masks must be rejected before coercion
    for boxed in (np.array(np.nan), np.array(np.inf), np.array(None), np.array(True)):
        boxed_masks = np.ones((1, 2), dtype=object)
        boxed_masks[0, 0] = boxed
        with pytest.raises(ValueError):
            evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], masks=boxed_masks, budgets=(1,))
        with pytest.raises(ValueError):
            row_rank_profile([0.9, 0.1], [1, 0], mask=boxed_masks[0])
    # Non-binary / string masks, 0-D boxed ECE arrays, masked boolean/seed config flags, and temporal integer-subclass budgets
    with pytest.raises(ValueError):
        row_rank_profile([0.9, 0.1], [1, 0], mask=np.array(["False", "True"]))
    with pytest.raises(ValueError):
        row_rank_profile([0.9, 0.1], [1, 0], mask=np.array([2, 0]))
    with pytest.raises(ValueError):
        row_rank_profile([0.9, 0.1], [1, 0]).precision_at(np.timedelta64(1, "D"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="0-D"):
        tie_safe_ece_bins([np.array(0.4), np.array(0.1)], [1, 0], n_bins=1)
    with pytest.raises(ValueError, match="0-D"):
        tie_safe_ece_bins(np.array(0.4), np.array(1), n_bins=1)
    for hidden_cfg in (False, True):
        masked_flag = np.ma.array(hidden_cfg, mask=True)
        with pytest.raises(ValueError, match="masked"):
            row_rank_profile([0.9, 0.1], [1, 0]).precision_at(5, clip_budget=masked_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="masked"):
            row_rank_profile([0.9, 0.1], [1, 0], check_probability_bounds=masked_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="masked"):
            evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], budgets=(1,), allow_empty_masks=masked_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="masked"):
            evaluate_panel({"M1": [[0.9, 0.1]]}, [[1, 0]], budgets=(2,), clip_budget=masked_flag)  # type: ignore[arg-type]


def test_isolated_selection_leakage_nan_uint8_and_tie_indicators() -> None:
    """Validate cluster-ID guards (NaN/None/complex/mixed-list/bytes/NaT), uint8 safety, tie_tol, and tie indicators."""
    n_groups = 40
    g_ids = np.repeat(np.arange(n_groups), 2)
    n = len(g_ids)
    clean_mask = g_ids < 20

    # Missing / non-finite / empty group IDs MUST raise ValueError (never silently bypass leakage guard)
    nan_g = np.array([np.nan, 1.0, np.nan, 2.0, 3.0, 4.0])
    tiny_m = {
        "A": {"brier": np.full(6, 0.1), "ap": np.full(6, 0.5), "P@10": np.full(6, 0.5)},
        "B": {"brier": np.full(6, 0.2), "ap": np.full(6, 0.6), "P@10": np.full(6, 0.6)},
    }
    tiny_sel = np.array([True, True, False, False, False, False])
    with pytest.raises(ValueError, match="NaN"):
        isolated_selection_audit(tiny_m, nan_g, tiny_sel, ["A", "B"], n_boot=200)
    none_g = np.array([None, "a", None, "b", "c", "d"], dtype=object)
    with pytest.raises(ValueError, match="None"):
        isolated_selection_audit(tiny_m, none_g, tiny_sel, ["A", "B"], n_boot=200)
    cplx_g = np.array([complex(np.nan, 0.0), 1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j, 5 + 0j])
    with pytest.raises(ValueError, match="NaN"):
        isolated_selection_audit(tiny_m, cplx_g, tiny_sel, ["A", "B"], n_boot=200)
    cplx_obj = np.array([complex(1.0, np.inf), "a", "b", "c", "d", "e"], dtype=object)
    with pytest.raises(ValueError, match="NaN/inf"):
        isolated_selection_audit(tiny_m, cplx_obj, tiny_sel, ["A", "B"], n_boot=200)
    # Mixed Python lists (strings + real/complex NaN) must be rejected before string coercion
    with pytest.raises(ValueError, match="NaN/inf"):
        isolated_selection_audit(tiny_m, ["g1", float("nan"), "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200)
    with pytest.raises(ValueError, match="NaN/inf"):
        isolated_selection_audit(tiny_m, ["g1", complex(np.nan, 0.0), "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200)
    # Mixed-type Python sequences and object arrays must be rejected (preventing 1 vs 1.0 & timedelta/int bypass)
    with pytest.raises(ValueError, match="mixed identifier types"):
        isolated_selection_audit(tiny_m, [1, "A", 1.0, "B", "C", "D"], tiny_sel, ["A", "B"], n_boot=200)
    with pytest.raises(ValueError, match="mixed identifier types"):
        isolated_selection_audit(
            tiny_m, np.array([1, "A", 1.0, "B", "C", "D"], dtype=object), tiny_sel, ["A", "B"], n_boot=200
        )
    td_int_obj = np.array([1, 2, np.timedelta64(1, "D"), 3, 4, 5], dtype=object)
    with pytest.raises(ValueError, match="mixed identifier types"):
        isolated_selection_audit(tiny_m, td_int_obj, tiny_sel, ["A", "B"], n_boot=200)
    with pytest.raises(ValueError, match="mixed identifier types"):
        grouped_cv_selection_audit(tiny_m, td_int_obj, ["A", "B"], n_splits=2, n_repeats=2)
    # Missing duration identifiers (timedelta64('NaT')) in object arrays must be rejected by both APIs
    td_nat_obj = np.array(
        [np.timedelta64("NaT"), np.timedelta64(1, "D"), np.timedelta64(2, "D"), np.timedelta64(3, "D"), np.timedelta64(4, "D"), np.timedelta64(5, "D")],
        dtype=object,
    )
    with pytest.raises(ValueError, match="NaT"):
        isolated_selection_audit(tiny_m, td_nat_obj, tiny_sel, ["A", "B"], n_boot=200)
    with pytest.raises(ValueError, match="NaT"):
        grouped_cv_selection_audit(tiny_m, td_nat_obj, ["A", "B"], n_splits=2, n_repeats=2)
    # Homogeneous cross-unit duration overlap (1D == 24h) must be caught as S/E leakage
    td_ov_obj = np.array(
        [np.timedelta64(1, "D"), np.timedelta64(2, "D"), np.timedelta64(24, "h"), np.timedelta64(3, "D"), np.timedelta64(4, "D"), np.timedelta64(5, "D")],
        dtype=object,
    )
    with pytest.raises(ValueError, match="Leakage"):
        isolated_selection_audit(tiny_m, td_ov_obj, tiny_sel, ["A", "B"], n_boot=200)
    # Homogeneous int/float overlap (1 == 1.0) must be caught as S/E leakage
    with pytest.raises(ValueError, match="Leakage"):
        isolated_selection_audit(tiny_m, np.array([1, 2, 1.0, 3, 4, 5], dtype=object), tiny_sel, ["A", "B"], n_boot=200)
    # Masked NumPy arrays with masked entries (direct or nested inside object arrays) must be rejected
    masked_g = np.ma.masked_array(["g0", "g1", "g2", "g3", "g4", "g5"], mask=[True, False, False, False, False, False])
    with pytest.raises(ValueError, match="masked"):
        isolated_selection_audit(tiny_m, masked_g, tiny_sel, ["A", "B"], n_boot=200)
    nested_sel = np.array([np.ma.array(True, mask=True), True, False, False, False, False], dtype=object)
    with pytest.raises(ValueError, match="masked"):
        isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], nested_sel, ["A", "B"], n_boot=200)
    # Structured object-field masked Boolean, deque/UserList containers, and boxed 0-D arrays in select_mask
    for hidden in (False, True):
        t = np.ma.array(hidden, mask=True)
        struct_sel = np.array([True, True, False, False, False, False], dtype=object)
        struct_sel[0] = np.array((t,), dtype=[("v", object)])[()]
        with pytest.raises(ValueError, match="masked"):
            isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], struct_sel, ["A", "B"], n_boot=200)
        for seq_cls in (deque, UserList):
            with pytest.raises(ValueError, match="masked"):
                isolated_selection_audit(
                    tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], seq_cls([t, True, False, False, False, False]), ["A", "B"], n_boot=200
                )
            with pytest.raises(ValueError, match="unsupported"):
                grouped_cv_selection_audit(tiny_m, seq_cls(["g0", "g1", "g2", "g3", "g4", "g5"]), ["A", "B"], n_splits=2, n_repeats=2)
    for boxed in (np.array(np.nan), np.array(np.inf), np.array(None), np.array(True)):
        boxed_sel = np.array([True, True, False, False, False, False], dtype=object)
        boxed_sel[0] = boxed
        with pytest.raises(ValueError):
            isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], boxed_sel, ["A", "B"], n_boot=200)
    # Unitless generic timedelta64 must be rejected (prevents unit-promotion dependence)
    generic_td = np.array([np.timedelta64(1), np.timedelta64(2), np.timedelta64(3), np.timedelta64(4), np.timedelta64(5), np.timedelta64(6)])
    with pytest.raises(ValueError, match="unitless generic"):
        isolated_selection_audit(tiny_m, generic_td, tiny_sel, ["A", "B"], n_boot=200)
    # NumPy 2.x StringDType with missing sentinels (NaT / NaN / None / string na_object) must be rejected by both audit APIs
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        for na_sent in (np.timedelta64("NaT"), np.datetime64("NaT"), np.nan, None, "NA"):
            s_arr = np.array(["a", na_sent, "c", "d", "e", "f"], dtype=np.dtypes.StringDType(na_object=na_sent))
            with pytest.raises(ValueError, match="StringDType"):
                isolated_selection_audit(tiny_m, s_arr, tiny_sel, ["A", "B"], n_boot=200)
            with pytest.raises(ValueError, match="StringDType"):
                grouped_cv_selection_audit(tiny_m, s_arr, ["A", "B"], n_splits=2, n_repeats=2)
        # Valid non-missing StringDType (with or without na_object) must work identically across both APIs
        for dt in (np.dtypes.StringDType(), np.dtypes.StringDType(na_object=np.nan)):
            valid_s = np.array(["a", "b", "c", "d", "e", "f"], dtype=dt)
            aud_s = isolated_selection_audit(tiny_m, valid_s, tiny_sel, ["A", "B"], n_boot=200)
            cv_s = grouped_cv_selection_audit(tiny_m, valid_s, ["A", "B"], n_splits=2, n_repeats=2)
            assert aud_s.n_select_groups + aud_s.n_eval_groups == cv_s.n_groups == 6
        # Lossless trailing-null StringDType / list / bytes identity & cross-API parity for standalone '\x00'
        for trailing_ids in (
            np.array(["x", "y", "a", "a\x00", "b", "c"], dtype=np.dtypes.StringDType()),
            ["x", "y", "a", "a\x00", "b", "c"],
            [b"x", b"y", b"a", b"a\x00", b"b", b"c"],
        ):
            aud_tr = isolated_selection_audit(tiny_m, trailing_ids, tiny_sel, ["A", "B"], n_boot=200)
            cv_tr = grouped_cv_selection_audit(tiny_m, trailing_ids, ["A", "B"], n_splits=2, n_repeats=2)
            assert aud_tr.n_select_groups == 2 and aud_tr.n_eval_groups == 4 and cv_tr.n_groups == 6
        # Distinct 'a' (in S) vs 'a\x00' (in E) must NOT raise false leakage
        cross_tr = np.array(["a", "y", "a\x00", "b", "c", "d"], dtype=np.dtypes.StringDType())
        aud_ctr = isolated_selection_audit(tiny_m, cross_tr, tiny_sel, ["A", "B"], n_boot=200)
        assert aud_ctr.n_select_groups == 2 and aud_ctr.n_eval_groups == 4
        # Standalone '\x00' must have identical acceptance in both APIs regardless of S vs E placement
        for nul_ids in (
            np.array(["a", "b", "\x00", "d", "e", "f"], dtype=np.dtypes.StringDType()),
            np.array(["\x00", "b", "a", "d", "e", "f"], dtype=np.dtypes.StringDType()),
        ):
            aud_nul = isolated_selection_audit(tiny_m, nul_ids, tiny_sel, ["A", "B"], n_boot=200)
            cv_nul = grouped_cv_selection_audit(tiny_m, nul_ids, ["A", "B"], n_splits=2, n_repeats=2)
            assert aud_nul.n_select_groups == 2 and aud_nul.n_eval_groups == 4 and cv_nul.n_groups == 6
    # Large integer + float sequences must preserve exact identity (2**53 != 2**53 + 1) while catching 2**53 == float(2**53)
    big_num = [2**53, 2**53 + 1, 2**53 + 2, 3, 4, 5.0]
    for rep_big in (big_num, np.array(big_num, dtype=object)):
        aud_big = isolated_selection_audit(tiny_m, rep_big, tiny_sel, ["A", "B"], n_boot=200)
        cv_big = grouped_cv_selection_audit(tiny_m, rep_big, ["A", "B"], n_splits=2, n_repeats=2)
        assert aud_big.n_select_groups == 2 and aud_big.n_eval_groups == 4 and cv_big.n_groups == 6
    with pytest.raises(ValueError, match="Leakage"):
        isolated_selection_audit(tiny_m, [2**53, 2, float(2**53), 3, 4, 5], tiny_sel, ["A", "B"], n_boot=200)
    # Empty/whitespace byte-strings rejected; valid non-UTF-8 byte-strings accepted; datetime64 NaT rejected
    with pytest.raises(ValueError, match="empty byte"):
        isolated_selection_audit(tiny_m, np.array([b"", b"a", b"b", b"c", b"d", b"e"]), tiny_sel, ["A", "B"], n_boot=200)
    with pytest.raises(ValueError, match="empty byte"):
        isolated_selection_audit(tiny_m, [b"  \t", b"a", b"b", b"c", b"d", b"e"], tiny_sel, ["A", "B"], n_boot=200)
    aud_rawb = isolated_selection_audit(tiny_m, [b"\xff", b"\xfe", b"a", b"b", b"c", b"d"], tiny_sel, ["A", "B"], n_boot=200)
    assert aud_rawb.n_select_groups == 2 and aud_rawb.n_eval_groups == 4
    # Exact np.str_ scalar trailing-null identity, S/E leakage parity, and equal-stratum bootstrap weighting
    # across list, tuple, object ndarray, and fully unmasked object MaskedArray containers
    from vc_budget_eval.selection import _paired_group_bootstrap_ci

    def _wrap_containers(seq: list) -> list:
        obj_arr = np.empty(len(seq), dtype=object)
        for i, item in enumerate(seq):
            obj_arr[i] = item
        return [seq, tuple(seq), obj_arr, np.ma.array(obj_arr, mask=False)]

    # 1. np.str_('a') vs np.str_('a\x00') remain distinct groups; no false leakage across S/E
    for wrapped in _wrap_containers(["x", "y", np.str_("a"), np.str_("a\x00"), "b", "c"]):
        aud_ns = isolated_selection_audit(tiny_m, wrapped, tiny_sel, ["A", "B"], n_boot=200)
        cv_ns = grouped_cv_selection_audit(tiny_m, wrapped, ["A", "B"], n_splits=2, n_repeats=2)
        assert aud_ns.n_select_groups == 2 and aud_ns.n_eval_groups == 4 and cv_ns.n_groups == 6
    for wrapped in _wrap_containers([np.str_("a"), "y", np.str_("a\x00"), "b", "c", "d"]):
        aud_nfl = isolated_selection_audit(tiny_m, wrapped, tiny_sel, ["A", "B"], n_boot=200)
        assert aud_nfl.n_select_groups == 2 and aud_nfl.n_eval_groups == 4
    # 2. Equivalent Python str & np.str_ trailing-null IDs merge identically & raise leakage across S/E
    for eq_seq in (["a\x00", "y", np.str_("a\x00"), "b", "c", "d"], [np.str_("a\x00"), "y", "a\x00", "b", "c", "d"]):
        for wrapped in _wrap_containers(eq_seq):
            with pytest.raises(ValueError, match="Leakage"):
                isolated_selection_audit(tiny_m, wrapped, tiny_sel, ["A", "B"], n_boot=200)
            cv_eq = grouped_cv_selection_audit(tiny_m, wrapped, ["A", "B"], n_splits=2, n_repeats=2)
            assert cv_eq.n_groups == 5
    # 3. Standalone np.str_('\x00') preserves identity across S and E placements
    for nul_seq in (["a", "b", np.str_("\x00"), "d", "e", "f"], [np.str_("\x00"), "b", "a", "d", "e", "f"]):
        for wrapped in _wrap_containers(nul_seq):
            aud_sn = isolated_selection_audit(tiny_m, wrapped, tiny_sel, ["A", "B"], n_boot=200)
            cv_sn = grouped_cv_selection_audit(tiny_m, wrapped, ["A", "B"], n_splits=2, n_repeats=2)
            assert aud_sn.n_select_groups == 2 and aud_sn.n_eval_groups == 4 and cv_sn.n_groups == 6
    # 4. Equal-stratum bootstrap weighting must preserve distinct np.str_('a') vs np.str_('a\x00') -> exact [0.5, 0.5]
    boot_groups = np.repeat(np.arange(3), 3)
    boot_diffs = [0.0, 0.0, 1.0] * 3
    for wrapped_st in _wrap_containers([np.str_("a"), np.str_("a"), np.str_("a\x00")] * 3):
        lo_st, hi_st = _paired_group_bootstrap_ci(boot_diffs, boot_groups, strata=wrapped_st, n_boot=200, seed=2026)
        assert abs(lo_st - 0.5) < 1e-12 and abs(hi_st - 0.5) < 1e-12
    # 5. Extended-precision np.longdouble / np.clongdouble identifiers must be rejected (portable lossless guarantee)
    for ext_ids in (
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.longdouble),
        np.array([1.0 + 0j, 2.0 + 0j, 3.0 + 0j, 4.0 + 0j, 5.0 + 0j, 6.0 + 0j], dtype=np.clongdouble),
        [np.longdouble(i) for i in range(1, 7)],
        [np.clongdouble(i) for i in range(1, 7)],
        np.array([np.clongdouble(i) for i in range(1, 7)], dtype=object),
    ):
        with pytest.raises(ValueError, match="extended-precision"):
            isolated_selection_audit(tiny_m, ext_ids, tiny_sel, ["A", "B"], n_boot=200)
        with pytest.raises(ValueError, match="extended-precision"):
            grouped_cv_selection_audit(tiny_m, ext_ids, ["A", "B"], n_splits=2, n_repeats=2)
    # 6. StringDType with np.str_('a\x00') sentinel must NOT falsely reject valid 'a', while rejecting missing sentinels
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        dt_npstr = np.dtypes.StringDType(na_object=np.str_("a\x00"))
        valid_npstr = np.array(list("abcdef"), dtype=dt_npstr)
        aud_npstr = isolated_selection_audit(tiny_m, valid_npstr, tiny_sel, ["A", "B"], n_boot=200)
        cv_npstr = grouped_cv_selection_audit(tiny_m, valid_npstr, ["A", "B"], n_splits=2, n_repeats=2)
        assert aud_npstr.n_select_groups == 2 and aud_npstr.n_eval_groups == 4 and cv_npstr.n_groups == 6
        missing_npstr = np.array(["a", "a\x00", "c", "d", "e", "f"], dtype=dt_npstr)
        with pytest.raises(ValueError, match="StringDType"):
            isolated_selection_audit(tiny_m, missing_npstr, tiny_sel, ["A", "B"], n_boot=200)
    # 7. Masked/stateful seeds rejected; seed=None couples contrasts identically; float16 alpha metadata matches float64
    with pytest.raises(ValueError, match="masked"):
        isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200, seed=np.ma.array(2026, mask=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Stateful RNG"):
        isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200, seed=np.random.default_rng(17))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Stateful RNG"):
        isolated_selection_audit(tiny_m, ["g0", "g1", "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200, seed=np.random.PCG64(17))  # type: ignore[arg-type]
    coup_m = {
        "A": {"brier": np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]), "ap": np.array([0.1, 0.1, 0.1, 0.2, 0.3, 0.4]), "P@10": np.array([0.1, 0.1, 0.1, 0.2, 0.3, 0.4])},
        "B": {"brier": np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2]), "ap": np.array([0.9, 0.9, 0.5, 0.8, 0.4, 0.9]), "P@10": np.array([0.9, 0.9, 0.5, 0.8, 0.4, 0.9])},
    }
    aud_none = isolated_selection_audit(coup_m, ["g0", "g1", "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200, seed=None)  # type: ignore[arg-type]
    assert aud_none.ci_pk_vs_brier == aud_none.ci_ap_vs_brier
    aud_f16 = isolated_selection_audit(coup_m, ["g0", "g1", "g2", "g3", "g4", "g5"], tiny_sel, ["A", "B"], n_boot=200, alpha=np.float16(0.05))  # type: ignore[arg-type]
    assert aud_f16.alpha == float(np.float16(0.05)) and aud_f16.confidence_level == float(1.0 - float(np.float16(0.05)))
    with pytest.raises(ValueError, match="NaT"):
        isolated_selection_audit(
            tiny_m,
            np.array(["NaT", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"], dtype="datetime64[D]"),
            tiny_sel, ["A", "B"], n_boot=200,
        )

    # uint8 P@10 arrays MUST convert to float64 before subtraction (must return -10.0, NEVER +246.0)
    u8_metrics = {
        "A": {
            "brier": np.full(n, 0.1),
            "ap": np.full(n, 0.5),
            "P@10": np.where(clean_mask, np.uint8(0), np.uint8(1)).astype(np.uint8),
        },
        "B": {
            "brier": np.full(n, 0.2),
            "ap": np.full(n, 0.6),
            "P@10": np.where(clean_mask, np.uint8(1), np.uint8(0)).astype(np.uint8),
        },
    }
    res_u8 = isolated_selection_audit(u8_metrics, g_ids, clean_mask, ["A", "B"], budget_k=10, n_boot=500)
    assert res_u8.selected_by_brier == "A" and res_u8.selected_by_pk == "B"
    assert abs(res_u8.extra_hits_pk_vs_brier - (-10.0)) < 1e-12
    assert res_u8.hit_loss_sign == "negative"

    # Aggregate vs row-wise P@k tie indicators on S + backward-compatible property alias
    tie_eq = {
        "Op": {"brier": np.full(n, 0.35), "ap": np.full(n, 0.6), "P@10": np.full(n, 0.68)},
        "RowBS": {"brier": np.full(n, 0.26), "ap": np.full(n, 0.6), "P@10": np.full(n, 0.68)},
    }
    res_eq = isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "RowBS"], budget_k=10, n_boot=500)
    assert res_eq.selected_by_brier == "RowBS" and res_eq.selected_by_pk == "Op"
    assert res_eq.selected_id_differs is True
    assert res_eq.aggregate_pk_tied_on_S is True
    assert res_eq.rowwise_pk_identical_on_S is True
    assert res_eq.ranking_equivalent_on_S is True
    assert res_eq.strict_preference_disagreement_on_S is False
    assert res_eq.hit_loss_sign == "zero"
    assert res_eq.jointly_supported_reversal_on_E is False

    # Opposite row-level P@10 vectors with identical aggregate mean on S must NOT flag rowwise_pk_identical_on_S
    alt = (np.arange(n) % 2 == 0).astype(float)
    tie_agg_only = {
        "M1": {"brier": np.full(n, 0.35), "ap": np.full(n, 0.5), "P@10": alt},
        "M2": {"brier": np.full(n, 0.26), "ap": np.full(n, 0.5), "P@10": 1.0 - alt},
    }
    res_agg = isolated_selection_audit(tie_agg_only, g_ids, clean_mask, ["M1", "M2"], budget_k=10, n_boot=500)
    assert res_agg.aggregate_pk_tied_on_S is True
    assert res_agg.rowwise_pk_identical_on_S is False

    # Duplicate candidates, invalid alpha, invalid n_boot, invalid tie_tol, non-finite metric
    with pytest.raises(ValueError, match="unique"):
        isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "Op"], n_boot=500)
    with pytest.raises(ValueError, match="alpha"):
        isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "RowBS"], alpha=1.5, n_boot=500)
    with pytest.raises(ValueError, match="n_boot"):
        isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "RowBS"], n_boot=10)
    with pytest.raises(ValueError, match="tie_tol"):
        isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "RowBS"], tie_tol=-1.0, n_boot=500)
    with pytest.raises(ValueError, match="tie_tol"):
        isolated_selection_audit(tie_eq, g_ids, clean_mask, ["Op", "RowBS"], tie_tol=np.nan, n_boot=500)
    bad_m = {
        "Op": {"brier": np.r_[np.nan, np.full(n - 1, 0.35)], "ap": np.full(n, 0.6), "P@10": np.full(n, 0.68)},
        "RowBS": {"brier": np.full(n, 0.26), "ap": np.full(n, 0.6), "P@10": np.full(n, 0.68)},
    }
    with pytest.raises(ValueError, match="NaN"):
        isolated_selection_audit(bad_m, g_ids, clean_mask, ["Op", "RowBS"], n_boot=500)


def test_clipped_budget_hits_consistency_and_partial_schema_rejection() -> None:
    """Verify evaluate_panel(clip_budget=True) Hits@k consistency and reject partially populated Hits@k schemas."""
    preds = {
        "M1": np.tile(np.array([[0.9, 0.1]]), (10, 1)),
        "M2": np.tile(np.array([[0.2, 0.8]]), (10, 1)),
    }
    ys = np.tile(np.array([[1.0, 0.0]]), (10, 1))
    rep = evaluate_panel(preds, ys, budgets=(10,), clip_budget=True)
    assert abs(rep["summary"]["M1"]["Hits@10"] - 1.0) < 1e-12
    g_ids = np.arange(10)
    sel = g_ids < 5
    aud = isolated_selection_audit(rep["per_row"], g_ids, sel, ["M1", "M2"], budget_k=10, n_boot=200)
    assert abs(aud.eval_hits_by_model["M1"] - 1.0) < 1e-12
    assert abs(aud.eval_hits_by_model["M2"] - 1.0) < 1e-12
    assert abs(aud.eval_hits_by_model["M1"] - rep["summary"]["M1"]["Hits@10"]) < 1e-12
    assert abs(aud.extra_hits_pk_vs_brier - 0.0) < 1e-12
    assert aud.ranking_equivalent_on_S == aud.aggregate_pk_tied_on_S

    # Partially populated Hits@10 schema (present on M1, missing on M2) must raise ValueError
    partial_rows = {
        "M1": dict(rep["per_row"]["M1"]),
        "M2": {k: v for k, v in rep["per_row"]["M2"].items() if k != "Hits@10"},
    }
    with pytest.raises(ValueError, match="Inconsistent metric schema"):
        isolated_selection_audit(partial_rows, g_ids, sel, ["M1", "M2"], budget_k=10, n_boot=200)
    with pytest.raises(ValueError, match="Inconsistent metric schema"):
        grouped_cv_selection_audit(partial_rows, g_ids, ["M1", "M2"], budget_k=10, n_splits=2, n_repeats=2)

    # Clipped-budget consistency in grouped_cv_selection_audit
    preds_diff = {
        "BrierWin": np.tile(np.array([[0.45, 0.55]]), (10, 1)),
        "P10Win": np.tile(np.array([[0.99, 0.98]]), (10, 1)),
    }
    rep_clip = evaluate_panel(preds_diff, ys, budgets=(1, 10), clip_budget=True)
    cv_clip = grouped_cv_selection_audit(rep_clip["per_row"], g_ids, ["BrierWin", "P10Win"], budget_k=10, n_splits=2, n_repeats=3)
    assert abs(cv_clip.mean_extra_hits_pk_vs_brier - 0.0) < 1e-12
    assert abs(rep_clip["summary"]["P10Win"]["Hits@10"] - 1.0) < 1e-12


def test_real_scoring_consumer_end_to_end_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute real archived scoring consumers on synthetic prediction archives in an isolated subprocess.

    Verifies BOTH:
      1. The retired historical Step 3 script (r6_raw_step3_calls_and_audit.evaluate_raw_study)
         explicitly raises KeyError('ece') against the delivered evaluate_panel schema;
      2. The supported replay scorer (r6_raw_step3b_audit.evaluate_raw_study_clean) executes
         end-to-end through full JSON serialization for both single-stratum (Norman19-Raw)
         and multi-stratum (Sci-Plex3-Raw) synthetic archives.
    Running in a dedicated child interpreter with bytecode disabled guarantees zero parent
    sys.path/sys.modules mutation, no C-extension unload/reload corruption on subsequent
    imports or reruns, and zero workspace filesystem writes.
    """
    _ = monkeypatch
    toolkit_dir = Path(__file__).resolve().parents[1]
    code_dir = toolkit_dir.parent / "code"
    s3_path = code_dir / "r6_raw_step3_calls_and_audit.py"
    s3b_path = code_dir / "r6_raw_step3b_audit.py"
    assert s3_path.exists() and s3b_path.exists(), f"Expected sibling scoring scripts in {code_dir}"

    child_script = """
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

toolkit_dir = Path(sys.argv[1])
code_dir = Path(sys.argv[2])
tmp_dir = Path(sys.argv[3])
sys.path.insert(0, str(toolkit_dir))
sys.path.insert(0, str(code_dir))

orig_mkdir = Path.mkdir
Path.mkdir = lambda self, *a, **kw: None
try:
    spec3 = importlib.util.spec_from_file_location("_test_s3_orig", code_dir / "r6_raw_step3_calls_and_audit.py")
    assert spec3 is not None and spec3.loader is not None
    s3 = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(s3)

    spec3b = importlib.util.spec_from_file_location("_test_s3b_clean", code_dir / "r6_raw_step3b_audit.py")
    assert spec3b is not None and spec3b.loader is not None
    s3b = importlib.util.module_from_spec(spec3b)
    spec3b.loader.exec_module(s3b)
finally:
    Path.mkdir = orig_mkdir

rng = np.random.default_rng(2026)

def _make_fixture(label, n_groups, n_strata, n_genes=120):
    n_rows = n_groups * n_strata
    g_ids = np.repeat([f"G{i:02d}" for i in range(n_groups)], n_strata)
    strata = np.tile([f"L{j}" for j in range(n_strata)], n_groups)
    sel = np.repeat(np.arange(n_groups) < (n_groups // 2), n_strata)
    valid = np.ones(n_genes, dtype=bool)
    valid[-5:] = False
    y = rng.integers(0, 2, size=(n_rows, n_genes)).astype(np.uint8)
    y[:, ~valid] = 0
    y[:, :12] = 1
    y[:, 12:24] = 0

    def _rand_p(bias):
        p = np.clip(0.25 + bias * y + rng.uniform(0.0, 0.25, size=(n_rows, n_genes)), 0.01, 0.99)
        return p.astype(np.float32)

    f_npz = {
        "O": _rand_p(0.20),
        "R": _rand_p(0.22),
        "L": _rand_p(0.21),
        "I": np.full((n_rows, 1), 0.35, dtype=np.float32),
        "M": _rand_p(0.15),
        "N": _rand_p(0.35),
        "B": _rand_p(0.28),
    }
    i_npz = {
        "RidgeGlobal": _rand_p(0.18),
        "RidgeRowBS": _rand_p(0.18),
        "KernelRet": _rand_p(0.22),
        "BCEMLP": _rand_p(0.32),
        "PosWtMLP": _rand_p(0.30),
    }
    np.savez(tmp_dir / f"{label}_suiteF_11.npz", **f_npz)
    np.savez(tmp_dir / f"{label}_suiteI_11.npz", **i_npz)
    inp = {
        "group_ids": g_ids,
        "select_mask": sel,
        "strata": strata,
        "valid": valid,
        "n": np.full(n_rows, 120.0, dtype=np.float64),
    }
    calls_info = {
        "n_rows": n_rows,
        "G_measured": int(valid.sum()),
        "mean_pos_rate_pct": float(100.0 * y[:, valid].mean()),
    }
    return y, inp, calls_info

y_n, inp_n, ci_n = _make_fixture("norman19_raw", n_groups=8, n_strata=1)
s3.PDIR = tmp_dir
s3.SEEDS = [11]
got_ece_key_err = False
try:
    s3.evaluate_raw_study("norman19_raw", y_n, inp_n, ci_n)
except KeyError as exc:
    got_ece_key_err = exc.args == ("ece",)
assert got_ece_key_err, "Retired original Step 3 did not raise KeyError('ece')"

y_s, inp_s, ci_s = _make_fixture("sciplex3_raw", n_groups=8, n_strata=2)
old_iso = s3b.isolated_selection_audit
def _fast_iso(*args, **kwargs):
    kwargs["n_boot"] = 200
    return old_iso(*args, **kwargs)
s3b.PDIR = tmp_dir
s3b.SEEDS = [11]
s3b.isolated_selection_audit = _fast_iso

for lbl, y_m, inp_d, ci_d in [("norman19_raw", y_n, inp_n, ci_n), ("sciplex3_raw", y_s, inp_s, ci_s)]:
    res = s3b.evaluate_raw_study_clean(lbl, y_m, inp_d, ci_d)
    decoded = json.loads(json.dumps(res))
    assert set(decoded["isolated_S_to_E"].keys()) == {"F-9", "F-4", "F-2", "I-5", "I-4"}
    for p in ("F-9", "F-4", "F-2", "I-5", "I-4"):
        assert set(decoded["isolated_S_to_E"][p]["by_budget"].keys()) == {"k=5", "k=10", "k=20", "k=50", "k=100"}
        assert "ranking_equivalent_on_S" in decoded["isolated_S_to_E"][p]["by_budget"]["k=10"]
"""

    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["DATA_ROOT"] = str(tmp_path)
    child_env["R6_ROOT"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", child_script, str(toolkit_dir), str(code_dir), str(tmp_path)],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated integration subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    for fname in (
        "norman19_raw_suiteF_11.npz",
        "norman19_raw_suiteI_11.npz",
        "sciplex3_raw_suiteF_11.npz",
        "sciplex3_raw_suiteI_11.npz",
    ):
        assert (tmp_path / fname).exists(), f"Missing synthetic archive {fname}"


def test_strata_coupled_bootstrap_and_ties_at_k10() -> None:
    scores = np.array(
        [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]
        + [0.50] * 6
        + [0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.01]
    )
    labels = np.array([1, 1, 0, 1, 0, 0, 1] + [1, 0, 1, 1, 0, 0] + [0] * 7)
    prof = row_rank_profile(scores, labels)
    assert abs(prof.hits_at(10) - 5.5) < 1e-12
    assert abs(prof.precision_at(10) - 0.55) < 1e-12

    rng = np.random.default_rng(11)
    n_g = 30
    g_ids = np.repeat(np.arange(n_g), 2)
    strata = np.tile(["L1", "L2"], n_g)
    sel = g_ids < 15
    metrics = {
        "M1": {"brier": rng.uniform(0.08, 0.12, 2 * n_g), "ap": rng.uniform(0.3, 0.4, 2 * n_g), "P@10": rng.uniform(0.3, 0.4, 2 * n_g)},
        "M2": {"brier": rng.uniform(0.18, 0.22, 2 * n_g), "ap": rng.uniform(0.5, 0.6, 2 * n_g), "P@10": rng.uniform(0.6, 0.7, 2 * n_g)},
    }
    res = isolated_selection_audit(metrics, g_ids, sel, ["M1", "M2"], budget_k=10, strata=strata, n_boot=2000, alpha=0.0125)
    assert res.selected_by_brier == "M1" and res.selected_by_pk == "M2"
    assert abs(res.confidence_level - 0.9875) < 1e-12
    assert res.ci_pk_vs_brier[0] > 0.0
    assert res.jointly_supported_reversal_on_E is True
    cv = grouped_cv_selection_audit(metrics, g_ids, ["M1", "M2"], budget_k=10, strata=strata, n_splits=5, n_repeats=10)
    assert cv.is_independent_samples is False
