"""Core mathematical routines for tie-aware top-k retrieval, exact Brier decomposition
(Propositions 2.1 & 2.2), cumulative-hit crossing diagnostics (Corollary 2.3),
and model-agnostic panel evaluation.

Conventions
-----------
- Every row consists of G valid (unmasked) genes with binary labels y in {0, 1}.
- Ties in predicted scores are resolved uniformly in expectation: within a tie block
  of size b containing a positive labels, each position in the block carries expected
  hit mass a / b. Under this convention, expected cumulative hits H(k) and Precision@k
  = H(k) / k equal exact averages over all tie-consistent gene permutations.
- Average Precision (AP) evaluates precision at distinct score thresholds (ends of tie
  blocks), weighted by the positive mass gained at each threshold; AP = 0.0 when K = 0.
- Empty-positive rows (K = 0) and all-positive rows (K = G) are retained in panel
  averages. Rows with zero valid masked genes (G = 0) raise ValueError at the row level
  and can be explicitly skipped in panel aggregation via `allow_empty_masks=True`.
- Cumulative hit differences adjoin Delta H(0) = Delta H(G) = 0, so min_cum_hit_diff <= 0
  <= max_cum_hit_diff; every strictly positive maximum or strictly negative minimum over
  0 <= k <= G occurs at a tie-partition knot and has magnitude at least 1 / G.
"""

from __future__ import annotations

import collections
import collections.abc
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple
import numpy as np

_EXACT_NP_INT_TYPES = frozenset(
    {
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.intc,
        np.intp,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.uintc,
        np.uintp,
        np.ulonglong,
    }
)
_EXACT_NP_FLOAT_TYPES = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    }
)
_EXACT_NP_COMPLEX_TYPES = frozenset(
    {
        np.complex64,
        np.complex128,
        np.clongdouble,
    }
)
_EXACT_NP_BOOL_TYPES = frozenset({np.bool_})
_EXACT_REAL_SCALAR_TYPES = (
    frozenset({int, float, bool})
    | _EXACT_NP_INT_TYPES
    | _EXACT_NP_FLOAT_TYPES
    | _EXACT_NP_BOOL_TYPES
)


def _contains_masked_anywhere(obj: object, _seen: Optional[set] = None, _depth: int = 0) -> bool:
    """Detect masked values nested inside arbitrary containers, object arrays, or structured fields."""
    if _depth > 32:
        return False
    if obj is np.ma.masked:
        return True
    if np.ma.isMaskedArray(obj):
        if np.ma.is_masked(obj) or bool(np.any(np.ma.getmaskarray(obj))):
            return True
        return _contains_masked_anywhere(np.ma.getdata(obj), _seen, _depth + 1)
    oid = id(obj)
    if _seen is None:
        _seen = set()
    if oid in _seen:
        return False
    if isinstance(obj, np.void):
        names = obj.dtype.names
        if names:
            _seen.add(oid)
            return any(_contains_masked_anywhere(obj[f], _seen, _depth + 1) for f in names)
        return False
    if isinstance(obj, np.ndarray):
        _seen.add(oid)
        if obj.dtype.names:
            return any(_contains_masked_anywhere(obj[f], _seen, _depth + 1) for f in obj.dtype.names)
        if obj.dtype.hasobject:
            return any(_contains_masked_anywhere(elem, _seen, _depth + 1) for elem in obj.flat)
        return False
    if isinstance(obj, (list, tuple, collections.deque, collections.UserList)) or (
        isinstance(obj, collections.abc.Sequence)
        and not isinstance(obj, (str, bytes, bytearray, memoryview))
    ):
        _seen.add(oid)
        return any(_contains_masked_anywhere(elem, _seen, _depth + 1) for elem in obj)
    return False


def _unwrap_unmasked_array(obj: object, name: str) -> object:
    """Reject masked constants/arrays and unwrap fully unmasked standard MaskedArrays."""
    if obj is np.ma.masked:
        raise ValueError(f"{name} contains masked values.")
    if np.ma.isMaskedArray(obj):
        if np.ma.is_masked(obj) or bool(np.any(np.ma.getmaskarray(obj))):
            raise ValueError(f"{name} contains masked entries; pass an explicit boolean mask instead.")
        if type(obj) is not np.ma.MaskedArray:
            raise ValueError(f"{name} uses unsupported MaskedArray subclass {type(obj).__name__!r}.")
        data = np.ma.getdata(obj)
        if type(data) is not np.ndarray:
            raise ValueError(f"{name} uses unsupported array container {type(data).__name__!r}.")
        return data
    return obj


def _reject_unsupported_object(obj: object, name: str, context: str) -> None:
    """Raise ValueError for any disallowed container/element, highlighting nested masked values."""
    if _contains_masked_anywhere(obj):
        raise ValueError(
            f"{name} contains masked values inside unsupported {context} ({type(obj).__name__!r})."
        )
    raise ValueError(
        f"{name} contains unsupported {context} ({type(obj).__name__!r}); "
        "only numpy.ndarray, list, and tuple of primitive scalars are supported."
    )


def _validate_real_scalar(val: object, name: str) -> float:
    if val is np.ma.masked:
        raise ValueError(f"{name} contains masked values.")
    if val is None:
        raise ValueError(f"{name} contains None entries.")
    if type(val) in _EXACT_REAL_SCALAR_TYPES:
        try:
            return float(val)  # type: ignore[arg-type]
        except OverflowError as exc:
            raise ValueError(f"{name} contains overflowing integer value.") from exc
    _reject_unsupported_object(val, name, "element")
    raise AssertionError("unreachable")


def _convert_float64_node(obj: object, name: str, remaining_ndim: Optional[int]) -> object:
    obj = _unwrap_unmasked_array(obj, name)
    if remaining_ndim == 0:
        return _validate_real_scalar(obj, name)

    t = type(obj)
    if t is np.ndarray:
        if obj.dtype.names is not None or obj.dtype.subdtype is not None or obj.dtype.kind == "V":
            _reject_unsupported_object(obj, name, f"structured/void dtype {obj.dtype!r}")
        if remaining_ndim is not None and obj.ndim != remaining_ndim:
            raise ValueError(
                f"{name} has ndim={obj.ndim} (shape {obj.shape}), expected ndim={remaining_ndim}."
            )
        if remaining_ndim is None and obj.ndim == 0:
            _reject_unsupported_object(obj, name, "0-D ndarray")
        kind = obj.dtype.kind
        if kind in ("b", "i", "u", "f"):
            return obj.astype(np.float64, copy=False)
        if kind == "O":
            out = np.empty(obj.shape, dtype=np.float64)
            out_flat = out.ravel()
            for idx, elem in enumerate(obj.flat):
                out_flat[idx] = _validate_real_scalar(elem, name)
            return out
        raise ValueError(f"{name} has unsupported non-numeric dtype {obj.dtype!r}.")

    if t in (list, tuple):
        if len(obj) == 0:
            if remaining_ndim is None or remaining_ndim == 1:
                return np.empty((0,), dtype=np.float64)
            return np.empty((0,) + (0,) * (remaining_ndim - 1), dtype=np.float64)
        next_rem = None if remaining_ndim is None else remaining_ndim - 1
        converted = [_convert_float64_node(elem, name, next_rem) for elem in obj]
        first = converted[0]
        if isinstance(first, float):
            if not all(isinstance(c, float) for c in converted):
                raise ValueError(f"{name} has ragged nested structure.")
            return np.array(converted, dtype=np.float64)
        if not all(isinstance(c, np.ndarray) and c.shape == first.shape for c in converted):
            raise ValueError(f"{name} has ragged nested shapes.")
        return np.stack(converted, axis=0)

    if remaining_ndim is None and t in _EXACT_REAL_SCALAR_TYPES:
        return _validate_real_scalar(obj, name)

    _reject_unsupported_object(obj, name, "container/element")
    raise AssertionError("unreachable")


def _to_float64_array(
    obj: object,
    name: str,
    *,
    expected_ndim: Optional[int] = None,
    expected_shape: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Strictly convert an allowed container (ndarray, unmasked MaskedArray, list, tuple) to float64.

    Explicitly rejects masked values (top-level or nested), structured/void dtypes, boxed 0-D
    ndarrays inside object arrays or sequences, and unsupported containers (e.g., deque, UserList).
    """
    if expected_ndim is None:
        raw = _unwrap_unmasked_array(obj, name)
        if type(raw) not in (np.ndarray, list, tuple):
            _reject_unsupported_object(raw, name, "container")
        res = _convert_float64_node(raw, name, None)
    else:
        res = _convert_float64_node(obj, name, expected_ndim)
    if not isinstance(res, np.ndarray):
        raise ValueError(f"{name} must be an array-like container (ndarray, list, or tuple).")
    if expected_shape is not None and res.shape != expected_shape:
        raise ValueError(f"{name} shape {res.shape} does not match expected shape {expected_shape}.")
    return res


def _validate_bool_scalar(val: object, name: str) -> bool:
    if val is np.ma.masked:
        raise ValueError(f"{name} contains masked values.")
    if val is None:
        raise ValueError(f"{name} contains None entries.")
    t = type(val)
    if t is bool or t in _EXACT_NP_BOOL_TYPES:
        return bool(val)
    if t is int or t in _EXACT_NP_INT_TYPES:
        iv = int(val)  # type: ignore[arg-type]
        if iv == 0:
            return False
        if iv == 1:
            return True
        raise ValueError(f"{name} contains non-binary integer mask entry {val!r}.")
    if t is float or t in _EXACT_NP_FLOAT_TYPES:
        if not np.isfinite(val):  # type: ignore[arg-type]
            raise ValueError(f"{name} contains NaN/inf entries.")
        fv = float(val)  # type: ignore[arg-type]
        if fv == 0.0:
            return False
        if fv == 1.0:
            return True
        raise ValueError(f"{name} contains non-binary float mask entry {val!r}.")
    _reject_unsupported_object(val, name, "mask element")
    raise AssertionError("unreachable")


def _convert_bool_node(obj: object, name: str, remaining_ndim: int) -> object:
    obj = _unwrap_unmasked_array(obj, name)
    if remaining_ndim == 0:
        return _validate_bool_scalar(obj, name)

    t = type(obj)
    if t is np.ndarray:
        if obj.dtype.names is not None or obj.dtype.subdtype is not None or obj.dtype.kind == "V":
            _reject_unsupported_object(obj, name, f"structured/void dtype {obj.dtype!r}")
        if obj.ndim != remaining_ndim:
            raise ValueError(
                f"{name} has ndim={obj.ndim} (shape {obj.shape}), expected ndim={remaining_ndim}."
            )
        kind = obj.dtype.kind
        if kind == "b":
            return obj.astype(bool, copy=False)
        if kind in ("i", "u"):
            if not np.all((obj == 0) | (obj == 1)):
                raise ValueError(f"{name} contains non-binary integer mask entries.")
            return np.array(obj, dtype=bool)
        if kind == "f":
            if not np.all(np.isfinite(obj)):
                raise ValueError(f"{name} contains NaN/inf entries.")
            if not np.all((obj == 0.0) | (obj == 1.0)):
                raise ValueError(f"{name} contains non-binary float mask entries.")
            return np.array(obj, dtype=bool)
        if kind == "O":
            out = np.empty(obj.shape, dtype=bool)
            out_flat = out.ravel()
            for idx, elem in enumerate(obj.flat):
                out_flat[idx] = _validate_bool_scalar(elem, name)
            return out
        raise ValueError(f"{name} has unsupported mask dtype {obj.dtype!r}.")

    if t in (list, tuple):
        if len(obj) == 0:
            if remaining_ndim == 1:
                return np.empty((0,), dtype=bool)
            return np.empty((0,) + (0,) * (remaining_ndim - 1), dtype=bool)
        converted = [_convert_bool_node(elem, name, remaining_ndim - 1) for elem in obj]
        if remaining_ndim == 1:
            return np.array(converted, dtype=bool)
        first = converted[0]
        if not all(isinstance(c, np.ndarray) and c.shape == first.shape for c in converted):
            raise ValueError(f"{name} has ragged nested shapes.")
        return np.stack(converted, axis=0)

    _reject_unsupported_object(obj, name, "mask container")
    raise AssertionError("unreachable")


def _validate_bool_mask(mask: object, expected_shape: Tuple[int, ...], name: str = "mask") -> np.ndarray:
    """Validate a boolean mask via a strict container and scalar allowlist before conversion.

    Accepts numpy.ndarray (or unmasked MaskedArray), list, or tuple of boolean or binary {0, 1}
    scalars matching expected_shape. Explicitly rejects masked values (top-level or nested),
    None, NaN/inf, boxed arrays (including 0-D ndarrays), structured scalars/dtypes, and
    unsupported sequence containers (e.g., deque, UserList).
    """
    m = _convert_bool_node(mask, name, len(expected_shape))
    if not isinstance(m, np.ndarray) or m.shape != expected_shape:
        got_shape = m.shape if isinstance(m, np.ndarray) else ()
        raise ValueError(f"{name} shape {got_shape} does not match expected shape {expected_shape}.")
    return m


def _require_positive_int(val: object, name: str) -> int:
    if type(val) is not int and type(val) not in _EXACT_NP_INT_TYPES:
        if _contains_masked_anywhere(val):
            raise ValueError(f"{name} must be an integer, got masked value ({type(val).__name__!r}).")
        raise ValueError(f"{name} must be an integer, got {type(val).__name__} ({val!r}).")
    ival = int(val)  # type: ignore[arg-type]
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}.")
    return ival


def _require_bool(val: object, name: str) -> bool:
    if type(val) is bool or type(val) in _EXACT_NP_BOOL_TYPES:
        return bool(val)
    if _contains_masked_anywhere(val):
        raise ValueError(f"{name} must be a bool, got masked value ({type(val).__name__!r}).")
    raise ValueError(f"{name} must be a bool, got {type(val).__name__!r}.")


def _require_finite_real(val: object, name: str, *, non_negative: bool = False) -> float:
    if type(val) not in (int, float) and type(val) not in (_EXACT_NP_INT_TYPES | _EXACT_NP_FLOAT_TYPES):
        if _contains_masked_anywhere(val):
            raise ValueError(f"{name} must be a finite real number, got masked value ({type(val).__name__!r}).")
        raise ValueError(f"{name} must be a finite real number, got {type(val).__name__} ({val!r}).")
    fv = float(val)  # type: ignore[arg-type]
    if not np.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if non_negative and fv < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val!r}.")
    return fv


@dataclass(frozen=True)
class RowRankProfile:
    """Tie-aware score, label, and ranking summary for one perturbation-context row."""

    n_genes: int
    n_pos: int
    mean_score: float
    pos_rate: float
    variance: float
    covariance: float
    brier: float
    rate_error: float
    centered_error: float
    ap: float
    sorted_scores: np.ndarray
    sorted_centered_scores: np.ndarray
    expected_sorted_labels: np.ndarray
    expected_centered_labels: np.ndarray
    cum_hits: np.ndarray  # length G, H(k) for k = 1..G

    def precision_at(self, k: int, clip_budget: bool = False) -> float:
        """Return exact uniform-tie-breaking Precision@k = H(k) / k."""
        ki = _require_positive_int(k, "Budget k")
        cb = _require_bool(clip_budget, "clip_budget")
        if ki > self.n_genes:
            if not cb:
                raise ValueError(
                    f"Budget k={ki} exceeds valid gene count G={self.n_genes}. "
                    "Pass clip_budget=True to clamp k to G."
                )
            ki = self.n_genes
        return float(self.cum_hits[ki - 1] / ki)

    def hits_at(self, k: int, clip_budget: bool = False) -> float:
        """Return expected hits H(k) in the top-k shortlist."""
        ki = _require_positive_int(k, "Budget k")
        cb = _require_bool(clip_budget, "clip_budget")
        if ki > self.n_genes:
            if not cb:
                raise ValueError(
                    f"Budget k={ki} exceeds valid gene count G={self.n_genes}."
                )
            ki = self.n_genes
        return float(self.cum_hits[ki - 1])


@dataclass(frozen=True)
class BrierPairDecomposition:
    """Exact row-level Proposition 2.2 decomposition and Corollary 2.3 crossing audit."""

    delta_brier: float  # B(p) - B(q)
    delta_rate: float  # R(p) - R(q)
    spread_shape: float  # S: variance + shape-order interaction
    order_term: float  # A = (A_p + A_q) / 2 = -(1/G) sum k (d_k - d_{k+1}) Delta P(k)
    order_term_p_spacing: float  # A_p = -2 <a, u - v>
    order_term_q_spacing: float  # A_q = -2 <b, u - v>
    abel_order_term: float  # Direct Abel sum-by-parts recomputation of A
    abel_abs_error: float  # |order_term - abel_order_term|
    identity_abs_error: float  # |delta_brier - (delta_rate + spread_shape + order_term)|
    matched_sd_delta_brier: float  # Delta B after matching within-row SD to min(sd_p, sd_q)
    matched_sd_delta_centered: float  # Delta C after matching within-row SD
    min_cum_hit_diff: float  # min_{0 <= k <= G} (H_p(k) - H_q(k)) <= 0 (with H(0)=0, H(G)=K)
    max_cum_hit_diff: float  # max_{0 <= k <= G} (H_p(k) - H_q(k)) >= 0
    crossing_status: str  # "strict_crossing", "p_dominates", "q_dominates", "identical"
    budget_weights: np.ndarray  # length G-1: w_k = k (d_k - d_{k+1}) / G >= 0
    budget_contributions: np.ndarray  # length G-1: -w_k * Delta P(k), summing to abel_order_term


def _validate_row_inputs(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: Optional[np.ndarray] = None,
    check_probability_bounds: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    check_bounds = _require_bool(check_probability_bounds, "check_probability_bounds")
    s = _to_float64_array(scores, "scores", expected_ndim=1)
    y = _to_float64_array(labels, "labels", expected_ndim=1)
    if s.shape != y.shape:
        raise ValueError(
            f"scores and labels must be 1D arrays of equal length; got {s.shape} and {y.shape}."
        )
    if mask is not None:
        m = _validate_bool_mask(mask, s.shape, name="mask")
        s = s[m]
        y = y[m]
    if s.size == 0:
        raise ValueError("Row contains zero valid (unmasked) genes.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN or infinite values inside the valid mask.")
    if not np.all(np.isfinite(y)) or not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary {0, 1} inside the valid mask.")
    if check_bounds and (np.min(s) < 0.0 or np.max(s) > 1.0):
        raise ValueError(
            f"Probability forecasts must lie in [0, 1]; got [{np.min(s)}, {np.max(s)}]."
        )
    return s, y


def row_rank_profile(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    empty_ap: float = 0.0,
    check_probability_bounds: bool = False,
) -> RowRankProfile:
    """Compute tie-aware ranking profile and Proposition 2.1 Brier components for one row."""
    empty_ap_f = _require_finite_real(empty_ap, "empty_ap")
    check_bounds = _require_bool(check_probability_bounds, "check_probability_bounds")
    s, y = _validate_row_inputs(
        scores, labels, mask=mask, check_probability_bounds=check_bounds
    )
    g = s.size
    k_pos = int(np.sum(y))
    y_bar = float(k_pos / g)
    m_s = float(np.mean(s))

    order = np.argsort(-s, kind="mergesort")
    a = s[order]
    y_ord = y[order]

    if g == 1:
        ends = np.array([0], dtype=np.int64)
    else:
        ends = np.flatnonzero(np.concatenate([a[1:] != a[:-1], [True]]))

    y_int = y_ord.astype(np.int64)
    cum_int = np.cumsum(y_int)
    block_cum_int = cum_int[ends]
    block_pos_int = np.diff(block_cum_int, prepend=0)
    block_sizes = np.diff(ends, prepend=-1)
    block_starts = np.concatenate([[0], ends[:-1] + 1])
    block_cum_start = np.concatenate([[0], block_cum_int[:-1]])

    if k_pos == 0:
        ap_val = empty_ap_f
    else:
        prec_at_ends = block_cum_int / (ends + 1.0)
        ap_val = float(np.dot(block_pos_int, prec_at_ends) / k_pos)

    if ends.size < g:
        u_raw = np.repeat(block_pos_int / block_sizes, block_sizes)
        # Exact integer-anchored cumulative hits: eliminates float64 drift across large tie blocks
        pos_in_blk = np.arange(g, dtype=np.int64) - np.repeat(block_starts, block_sizes) + 1
        blk_sz_rep = np.repeat(block_sizes, block_sizes)
        blk_pos_rep = np.repeat(block_pos_int, block_sizes)
        blk_start_cum_rep = np.repeat(block_cum_start, block_sizes)
        cum_hits = blk_start_cum_rep.astype(np.float64) + (
            blk_pos_rep.astype(np.float64) * pos_in_blk
        ) / blk_sz_rep
    else:
        u_raw = y_ord.copy()
        cum_hits = cum_int.astype(np.float64)
    c_scores = a - m_s
    c_labels = u_raw - y_bar

    var_s = float(np.mean(c_scores * c_scores))
    cov_sy = float(np.mean(c_scores * c_labels))
    rate_err = float((m_s - y_bar) ** 2)
    centered_err = float(var_s + y_bar * (1.0 - y_bar) - 2.0 * cov_sy)
    brier = float(np.mean((s - y) ** 2))

    return RowRankProfile(
        n_genes=g,
        n_pos=k_pos,
        mean_score=m_s,
        pos_rate=y_bar,
        variance=var_s,
        covariance=cov_sy,
        brier=brier,
        rate_error=rate_err,
        centered_error=centered_err,
        ap=ap_val,
        sorted_scores=a,
        sorted_centered_scores=c_scores,
        expected_sorted_labels=u_raw,
        expected_centered_labels=c_labels,
        cum_hits=cum_hits,
    )


def decompose_brier_pair(
    p: np.ndarray,
    q: np.ndarray,
    labels: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    crossing_tol: Optional[float] = None,
    check_probability_bounds: bool = False,
) -> BrierPairDecomposition:
    """Compute exact Proposition 2.2 Brier decomposition and Corollary 2.3 crossing audit.

    Decomposes B(p, y) - B(q, y) = Delta_R + S + A, where:
      - Delta_R = (m_p - y_bar)^2 - (m_q - y_bar)^2
      - A = -<a + b, u - v> = -(1/G) sum_{k=1}^{G-1} k (d_k - d_{k+1}) (P_p(k) - P_q(k))
      - S = (V_p - V_q) - <a - b, u + v>
    with a, b the descending sorted centered scores and u, v the tie-averaged sorted
    centered labels of p and q.

    Adjoining Delta H(0) = Delta H(G) = 0 guarantees min_cum_hit_diff <= 0 <= max_cum_hit_diff,
    and every strictly positive maximum or strictly negative minimum over 0 <= k <= G occurs
    at a knot of the combined tie partition with magnitude >= 1 / G.
    """
    check_bounds = _require_bool(check_probability_bounds, "check_probability_bounds")
    tol_override = None if crossing_tol is None else _require_finite_real(crossing_tol, "crossing_tol", non_negative=True)
    prof_p = row_rank_profile(
        p, labels, mask=mask, check_probability_bounds=check_bounds
    )
    prof_q = row_rank_profile(
        q, labels, mask=mask, check_probability_bounds=check_bounds
    )
    g = prof_p.n_genes

    a = prof_p.sorted_centered_scores
    b = prof_q.sorted_centered_scores
    u = prof_p.expected_centered_labels
    v = prof_q.expected_centered_labels

    delta_b = prof_p.brier - prof_q.brier
    delta_r = prof_p.rate_error - prof_q.rate_error

    cov_p = prof_p.covariance
    cov_q = prof_q.covariance
    x1 = float(np.mean(a * v))
    x2 = float(np.mean(b * u))

    a_p = float(-2.0 * (cov_p - x1))
    a_q = float(-2.0 * (x2 - cov_q))
    order_term = 0.5 * (a_p + a_q)
    spread_shape = float((prof_p.variance - prof_q.variance) - (cov_p + x1 - x2 - cov_q))

    d = a + b
    if g == 1:
        weights = np.zeros(0, dtype=np.float64)
        contribs = np.zeros(0, dtype=np.float64)
        abel_order = 0.0
        low, high = 0.0, 0.0
    else:
        cum_diff = prof_p.cum_hits[:-1] - prof_q.cum_hits[:-1]
        gaps = np.maximum(d[:-1] - d[1:], 0.0)
        ks = np.arange(1, g, dtype=np.float64)
        weights = (ks * gaps) / g
        delta_prec = cum_diff / ks
        contribs = -weights * delta_prec
        abel_order = float(np.sum(contribs))
        low = float(min(0.0, np.min(cum_diff)))
        high = float(max(0.0, np.max(cum_diff)))

    # At tie-partition knots over 0 <= k <= G, any genuine strictly positive max or
    # strictly negative min has exact magnitude >= 1 / G; using 0.1 / G separates true
    # crossings from single-division float64 rounding cleanly even at G >= 20,000.
    tol = max(1e-12, 0.1 / g) if tol_override is None else tol_override
    if abs(low) < tol:
        low = 0.0
    if abs(high) < tol:
        high = 0.0

    if low < 0.0 and high > 0.0:
        status = "strict_crossing"
    elif high > 0.0 and low == 0.0:
        status = "p_dominates"
    elif low < 0.0 and high == 0.0:
        status = "q_dominates"
    else:
        status = "identical"

    sd_p = float(np.sqrt(max(prof_p.variance, 0.0)))
    sd_q = float(np.sqrt(max(prof_q.variance, 0.0)))
    sd_min = min(sd_p, sd_q)
    scale_p = (sd_min / sd_p) if sd_p > 0.0 else 0.0
    scale_q = (sd_min / sd_q) if sd_q > 0.0 else 0.0
    matched_c = float(2.0 * (scale_q * cov_q - scale_p * cov_p))
    matched_b = float(delta_r + matched_c)

    return BrierPairDecomposition(
        delta_brier=float(delta_b),
        delta_rate=float(delta_r),
        spread_shape=float(spread_shape),
        order_term=float(order_term),
        order_term_p_spacing=float(a_p),
        order_term_q_spacing=float(a_q),
        abel_order_term=float(abel_order),
        abel_abs_error=float(abs(order_term - abel_order)),
        identity_abs_error=float(abs(delta_b - (delta_r + spread_shape + order_term))),
        matched_sd_delta_brier=matched_b,
        matched_sd_delta_centered=matched_c,
        min_cum_hit_diff=low,
        max_cum_hit_diff=high,
        crossing_status=status,
        budget_weights=weights,
        budget_contributions=contribs,
    )


def construct_reversal_spacings(
    p: np.ndarray,
    q: np.ndarray,
    labels: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    base_mean: float = 0.5,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Constructively verify Corollary 2.3 via common rank-position probability profiles.

    Note: Corollary 2.3 operates on the expected ranked-label profiles (u, v) under
    randomized tie refinement (assigning a common strictly decreasing rank-position
    profile to both refined orderings). This class is strictly larger than deterministic
    scalar recalibration, which cannot split existing tie blocks.

    If p and q exhibit strict cumulative-hit crossing (min Delta H < 0 < max Delta H),
    adaptively chooses main jump delta = r/2 and background total mass
    eps_star = min(r/4, delta * |Delta H(k_star)| / (2 M)) where r = min(m, 1 - m)
    and M = max_k |Delta H(k)|, guaranteeing strictly decreasing profiles in (0, 1)^G
    with exact mean base_mean and opposite signs A(s_favor_p) < 0 < A(s_favor_q).
    Returns None when cumulative-hit curves do not strictly cross.
    """
    m = _require_finite_real(base_mean, "base_mean")
    if not (0.0 < m < 1.0):
        raise ValueError(f"base_mean must lie strictly in (0, 1), got {base_mean!r}.")

    dec = decompose_brier_pair(p, q, labels, mask=mask)
    if dec.crossing_status != "strict_crossing":
        return None
    prof_p = row_rank_profile(p, labels, mask=mask)
    prof_q = row_rank_profile(q, labels, mask=mask)
    g = prof_p.n_genes
    cum_diff = prof_p.cum_hits[:-1] - prof_q.cum_hits[:-1]
    k_pos_idx = int(np.argmax(cum_diff))
    k_neg_idx = int(np.argmin(cum_diff))
    h_pos = float(cum_diff[k_pos_idx])
    h_neg = float(-cum_diff[k_neg_idx])
    m_max = float(np.max(np.abs(cum_diff)))

    r = min(m, 1.0 - m)
    delta = 0.5 * r

    def _build_profile(jump_idx: int, h_star: float) -> np.ndarray:
        eps_star = min(0.25 * r, (delta * h_star) / (2.0 * m_max))
        n_other = max(g - 2, 1)
        bg_step = eps_star / n_other
        gaps = np.full(g - 1, bg_step, dtype=np.float64)
        gaps[jump_idx] = delta
        raw = np.concatenate([[0.0], -np.cumsum(gaps)])
        raw -= float(np.mean(raw))
        s = m + raw
        # Verify all mathematical conditions strictly after construction (never relying on assert
        # or overly conservative ULP pre-rejections when float64 still resolves strict monotonicity).
        if not np.all(np.diff(s) < 0.0):
            raise ValueError(
                f"Constructed profile lost strict monotonicity in float64 at base_mean={m!r}, G={g} "
                f"(background step {bg_step:.3e})."
            )
        if not (np.min(s) > 0.0 and np.max(s) < 1.0):
            raise ValueError(
                f"Constructed profile exited open interval (0, 1) in float64 at base_mean={m!r}, G={g}: "
                f"[{np.min(s)}, {np.max(s)}]."
            )
        if abs(float(np.mean(s)) - m) > 1e-12:
            raise RuntimeError("Constructed profile mean mismatch.")
        return s

    s_p = _build_profile(k_pos_idx, h_pos)
    s_q = _build_profile(k_neg_idx, h_neg)

    uv_diff = prof_p.expected_centered_labels - prof_q.expected_centered_labels
    a_val_p = float(-2.0 * np.mean((s_p - np.mean(s_p)) * uv_diff))
    a_val_q = float(-2.0 * np.mean((s_q - np.mean(s_q)) * uv_diff))
    if not (a_val_p < 0.0 and a_val_q > 0.0):
        raise RuntimeError(
            f"Constructive Corollary 2.3 failed sign verification: a_p={a_val_p}, a_q={a_val_q}."
        )
    return s_p, s_q, a_val_p, a_val_q


def tie_safe_ece_bins(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> Tuple[float, np.ndarray]:
    """Compute equal-mass tie-safe ECE with n_bins >= 1 bins (permutation-invariant)."""
    nb = _require_positive_int(n_bins, "n_bins")
    p = _to_float64_array(probs, "probs").ravel()
    y = _to_float64_array(labels, "labels").ravel()
    if p.size == 0 or p.size != y.size:
        raise ValueError("probs and labels must be non-empty arrays of equal size.")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(y)):
        raise ValueError("probs and labels must be finite.")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary {0, 1}.")

    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]

    if ps.size == 1:
        ends = np.array([0], dtype=np.int64)
    else:
        ends = np.flatnonzero(np.concatenate([ps[1:] != ps[:-1], [True]]))
    sizes = np.diff(ends, prepend=-1).astype(np.float64)
    cum_y = np.cumsum(ys)[ends]
    block_y = np.diff(cum_y, prepend=0.0)
    block_p = ps[ends] * sizes

    total = float(ps.size)
    edges = np.linspace(0.0, total, nb + 1)
    table = np.zeros((nb, 3), dtype=np.float64)

    pos = 0.0
    bin_idx = 0
    for sz, bp, by in zip(sizes, block_p, block_y):
        rem = sz
        p_rate = bp / sz
        y_rate = by / sz
        while rem > 1e-12 and bin_idx < nb:
            cap = edges[bin_idx + 1] - pos
            take = min(rem, cap)
            table[bin_idx, 0] += take
            table[bin_idx, 1] += take * p_rate
            table[bin_idx, 2] += take * y_rate
            pos += take
            rem -= take
            if pos >= edges[bin_idx + 1] - 1e-12 and bin_idx < nb - 1:
                bin_idx += 1

    ece = float(np.sum(np.abs(table[:, 1] - table[:, 2])) / total)
    return ece, table


def evaluate_panel(
    predictions: Mapping[str, np.ndarray],
    labels: np.ndarray,
    masks: Optional[np.ndarray] = None,
    *,
    budgets: Sequence[int] = (10,),
    reference_model: Optional[str] = None,
    n_ece_bins: int = 15,
    allow_empty_masks: bool = False,
    clip_budget: bool = False,
    check_probability_bounds: bool = False,
) -> Dict[str, object]:
    """Model-agnostic panel evaluator for arbitrary candidate predictions, binary labels, and masks."""
    if not predictions:
        raise ValueError("predictions dict must contain at least one model.")
    allow_empty = _require_bool(allow_empty_masks, "allow_empty_masks")
    clip_b = _require_bool(clip_budget, "clip_budget")
    check_bounds = _require_bool(check_probability_bounds, "check_probability_bounds")
    _require_positive_int(n_ece_bins, "n_ece_bins")
    if _contains_masked_anywhere(budgets):
        raise ValueError("budgets contains masked values.")
    budgets_t = tuple(_require_positive_int(k, "Budget") for k in budgets)
    if not budgets_t:
        raise ValueError("budgets must be non-empty.")

    y = _to_float64_array(labels, "labels", expected_ndim=2)
    n_rows, n_genes = y.shape
    if masks is None:
        m = np.ones((n_rows, n_genes), dtype=bool)
    else:
        m = _validate_bool_mask(masks, y.shape, name="masks")

    model_names = list(predictions.keys())
    preds_arr: Dict[str, np.ndarray] = {}
    for name in model_names:
        arr = _to_float64_array(
            predictions[name],
            f"Model '{name}' predictions",
            expected_ndim=2,
            expected_shape=y.shape,
        )
        preds_arr[name] = arr

    if reference_model is not None:
        if _contains_masked_anywhere(reference_model):
            raise ValueError("reference_model contains masked values.")
        if reference_model not in preds_arr:
            raise ValueError(f"reference_model '{reference_model}' not found in predictions.")

    valid_row_indices = []
    skipped_rows = []
    for i in range(n_rows):
        if not np.any(m[i]):
            if allow_empty:
                skipped_rows.append(i)
                continue
            raise ValueError(f"Row {i} has zero valid genes in mask.")
        valid_row_indices.append(i)

    if not valid_row_indices:
        raise ValueError("No rows with valid genes remain after applying masks.")

    n_valid = len(valid_row_indices)
    per_row: Dict[str, Dict[str, np.ndarray]] = {}
    summary: Dict[str, Dict[str, float]] = {}

    for name in model_names:
        arr = preds_arr[name]
        cols: Dict[str, np.ndarray] = {
            "G": np.zeros(n_valid, dtype=np.int64),
            "K": np.zeros(n_valid, dtype=np.int64),
            "brier": np.zeros(n_valid, dtype=np.float64),
            "rate_error": np.zeros(n_valid, dtype=np.float64),
            "centered_error": np.zeros(n_valid, dtype=np.float64),
            "variance": np.zeros(n_valid, dtype=np.float64),
            "covariance": np.zeros(n_valid, dtype=np.float64),
            "mean_score": np.zeros(n_valid, dtype=np.float64),
            "pos_rate": np.zeros(n_valid, dtype=np.float64),
            "k_mae": np.zeros(n_valid, dtype=np.float64),
            "ap": np.zeros(n_valid, dtype=np.float64),
        }
        for k in budgets_t:
            cols[f"P@{k}"] = np.zeros(n_valid, dtype=np.float64)
            cols[f"Hits@{k}"] = np.zeros(n_valid, dtype=np.float64)

        for idx_out, i in enumerate(valid_row_indices):
            prof = row_rank_profile(
                arr[i], y[i], mask=m[i], check_probability_bounds=check_bounds
            )
            cols["G"][idx_out] = prof.n_genes
            cols["K"][idx_out] = prof.n_pos
            cols["brier"][idx_out] = prof.brier
            cols["rate_error"][idx_out] = prof.rate_error
            cols["centered_error"][idx_out] = prof.centered_error
            cols["variance"][idx_out] = prof.variance
            cols["covariance"][idx_out] = prof.covariance
            cols["mean_score"][idx_out] = prof.mean_score
            cols["pos_rate"][idx_out] = prof.pos_rate
            cols["k_mae"][idx_out] = prof.n_genes * abs(prof.mean_score - prof.pos_rate)
            cols["ap"][idx_out] = prof.ap
            for k in budgets_t:
                cols[f"P@{k}"][idx_out] = prof.precision_at(k, clip_budget=clip_b)
                cols[f"Hits@{k}"][idx_out] = prof.hits_at(k, clip_budget=clip_b)

        per_row[name] = cols
        valid_mask_sub = m[valid_row_indices]
        ece_val, _ = tie_safe_ece_bins(
            arr[valid_row_indices][valid_mask_sub],
            y[valid_row_indices][valid_mask_sub],
            n_bins=n_ece_bins,
        )
        sdict = {
            "brier": float(np.mean(cols["brier"])),
            "rate_error": float(np.mean(cols["rate_error"])),
            "centered_error": float(np.mean(cols["centered_error"])),
            "k_mae": float(np.mean(cols["k_mae"])),
            "ap": float(np.mean(cols["ap"])),
            "ece": ece_val,
            "empty_rows": int(np.sum(cols["K"] == 0)),
            "all_pos_rows": int(np.sum(cols["K"] == cols["G"])),
        }
        for k in budgets_t:
            sdict[f"P@{k}"] = float(np.mean(cols[f"P@{k}"]))
            sdict[f"Hits@{k}"] = float(np.mean(cols[f"Hits@{k}"]))
        summary[name] = sdict

    pairwise: Dict[str, Dict[str, object]] = {}
    if reference_model is not None:
        ref_arr = preds_arr[reference_model]
        for name in model_names:
            if name == reference_model:
                continue
            comp_arr = preds_arr[name]
            d_b = np.zeros(n_valid, dtype=np.float64)
            d_r = np.zeros(n_valid, dtype=np.float64)
            d_s = np.zeros(n_valid, dtype=np.float64)
            d_a = np.zeros(n_valid, dtype=np.float64)
            d_eq = np.zeros(n_valid, dtype=np.float64)
            max_abel_err = 0.0
            status_counts = {"strict_crossing": 0, "p_dominates": 0, "q_dominates": 0, "identical": 0}
            w_share_top = {k: [] for k in budgets_t}
            a_le = {k: np.zeros(n_valid, dtype=np.float64) for k in budgets_t}
            a_gt = {k: np.zeros(n_valid, dtype=np.float64) for k in budgets_t}
            n_nonzero_mass = 0

            for idx_out, i in enumerate(valid_row_indices):
                dec = decompose_brier_pair(
                    ref_arr[i],
                    comp_arr[i],
                    y[i],
                    mask=m[i],
                    check_probability_bounds=check_bounds,
                )
                d_b[idx_out] = dec.delta_brier
                d_r[idx_out] = dec.delta_rate
                d_s[idx_out] = dec.spread_shape
                d_a[idx_out] = dec.order_term
                d_eq[idx_out] = dec.matched_sd_delta_brier
                max_abel_err = max(max_abel_err, dec.abel_abs_error)
                status_counts[dec.crossing_status] += 1
                wtot = float(np.sum(dec.budget_weights))
                if wtot > 0.0:
                    n_nonzero_mass += 1
                    for k in budgets_t:
                        k_cut = min(k, dec.budget_weights.size)
                        w_share_top[k].append(float(np.sum(dec.budget_weights[:k_cut]) / wtot))
                for k in budgets_t:
                    k_cut = min(k, dec.budget_contributions.size)
                    a_le[k][idx_out] = float(np.sum(dec.budget_contributions[:k_cut]))
                    a_gt[k][idx_out] = float(np.sum(dec.budget_contributions[k_cut:]))

            pdict: Dict[str, object] = {
                "delta_brier": float(np.mean(d_b)),
                "delta_rate": float(np.mean(d_r)),
                "spread_shape": float(np.mean(d_s)),
                "order_term": float(np.mean(d_a)),
                "matched_sd_delta_brier": float(np.mean(d_eq)),
                "max_abel_abs_error": float(max_abel_err),
                "crossing_pct": 100.0 * status_counts["strict_crossing"] / n_valid,
                "ref_dominates_pct": 100.0 * status_counts["p_dominates"] / n_valid,
                "comp_dominates_pct": 100.0 * status_counts["q_dominates"] / n_valid,
                "identical_pct": 100.0 * status_counts["identical"] / n_valid,
                "nonzero_weight_mass_rows": n_nonzero_mass,
                "per_row": {
                    "delta_brier": d_b,
                    "delta_rate": d_r,
                    "spread_shape": d_s,
                    "order_term": d_a,
                    "matched_sd_delta_brier": d_eq,
                },
            }
            for k in budgets_t:
                pdict[f"implicit_weight_share_le_{k}"] = (
                    float(np.mean(w_share_top[k])) if w_share_top[k] else float("nan")
                )
                pdict[f"order_contrib_le_{k}"] = float(np.mean(a_le[k]))
                pdict[f"order_contrib_gt_{k}"] = float(np.mean(a_gt[k]))
            pairwise[name] = pdict

    return {
        "valid_row_indices": np.asarray(valid_row_indices, dtype=np.int64),
        "skipped_rows": np.asarray(skipped_rows, dtype=np.int64),
        "summary": summary,
        "per_row": per_row,
        "pairwise_vs_ref": pairwise,
    }
