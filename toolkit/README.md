# `vc_budget_eval`: Model-Agnostic Budget-Aware Evaluation & Brier-vs-Ranking Audit Toolkit

A lightweight, dependency-minimal Python package (`numpy` only) for auditing binary differential-expression (DE) probability forecasts from **any** virtual-cell or tabular predictor under finite experimental follow-up budgets.

## What It Computes

Given arbitrary model score/probability matrices $P^{(m)} \in \mathbb{R}^{N \times G}$, binary DE labels $Y \in \{0, 1\}^{N \times G}$, and gene validity masks $M \in \{0, 1\}^{N \times G}$:

1. **Exact Uniform-Tie-Breaking Retrieval (`row_rank_profile`)**:
   - Expected cumulative hits $H(k)$ and $\mathrm{Precision}@k = H(k)/k$ under uniform tie randomization (matches exact permutation averages over tie blocks).
   - Threshold-distinct Average Precision (AP), $K$-MAE, and 15-bin tie-safe ECE (`tie_safe_ece_bins`).
   - Safe handling of empty-positive rows ($K=0$), all-positive rows ($K=G$), constant/tied scores, and masked-out genes (empty-mask rows raise `ValueError` unless explicitly skipped with `allow_empty_masks=True`).

2. **Exact Proposition 2.2 Decomposition & Corollary 2.3 Crossing Audit (`decompose_brier_pair`, `construct_reversal_spacings`)**:
   - Decomposes $\Delta B = B(p, y) - B(q, y) = \Delta R + S + A$ into row-rate error $\Delta R$, spread/shape interaction $S$, and symmetric common-distribution order term:
     $$A = -\langle a + b, u - v \rangle = -\frac{1}{G}\sum_{k=1}^{G-1} k\,(d_k - d_{k+1})\,\Delta P(k).$$
   - Cross-checks the exact Abel summation-by-parts identity (`abel_abs_error`), extracts Brier's implicit budget-weight profile $w_k = k(d_k - d_{k+1})/G$, and reports the equal-SD centered control.
   - Detects strict cumulative-hit crossings ($\min_k \Delta H(k) < 0 < \max_k \Delta H(k)$) and constructively produces valid opposite-sign common probability spacings on strictly crossing rows (`construct_reversal_spacings`).

3. **Leak-Guarded Model-Selection Regret Auditing (`isolated_selection_audit`, `grouped_cv_selection_audit`)**:
   - `isolated_selection_audit`: Strictly isolates a Selection set $\mathcal{S}$ from a Held-Out Evaluation set $\mathcal{E}$ by cluster/group identity (raising `ValueError` on any overlap), selects models by Brier, AP, and $\mathrm{Precision}@k$ solely on $\mathcal{S}$, and reports held-out extra hits per $k$ slots with paired cluster-bootstrap 95% confidence intervals strictly on $\mathcal{E}$.
   - `grouped_cv_selection_audit`: Repeated grouped $K$-fold in-study diagnostic with explicit non-independence metadata (`is_independent_samples=False`).

## Quickstart

```bash
pip install -e .
pytest -v
python examples/demo_budget_audit.py
```
