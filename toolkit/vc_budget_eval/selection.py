"""Budget-aware model-selection regret auditing with strict group isolation.

Provides two distinct audit modes:
1. `isolated_selection_audit`: Strictly separates a Selection set S from a disjoint
   Evaluation set E by cluster/group identity (raising ValueError on missing IDs or any
   overlap), then computes valid paired cluster-bootstrap CIs strictly on E for the
   conditional-on-S estimand theta(S) = E_E[k (P_E(m_Pk(S)) - P_E(m_B(S))) | S].
2. `grouped_cv_selection_audit`: Repeated grouped K-fold in-study selection diagnostic.
   Explicitly flags that overlapping folds are NOT independent samples and reports
   repeat-level mean/range rather than invalid naive SEs over folds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .core import (
    _EXACT_NP_BOOL_TYPES,
    _EXACT_NP_INT_TYPES,
    _contains_masked_anywhere,
    _reject_unsupported_object,
    _require_finite_real,
    _require_positive_int,
    _to_float64_array,
    _unwrap_unmasked_array,
    _validate_bool_mask,
)

# Restrict floating and complex identifier dtypes/scalars strictly to IEEE-754 formats
# representable losslessly in binary64 across all platforms (excluding extended-precision
# np.longdouble and np.clongdouble whose precision varies across architectures).
_EXACT_ID_FLOAT_TYPES = frozenset({np.float16, np.float32, np.float64})
_EXACT_ID_COMPLEX_TYPES = frozenset({np.complex64, np.complex128})


@dataclass(frozen=True)
class IsolatedSelectionResult:
    """Result of strictly isolated S -> E model-selection regret audit (conditional on S)."""

    budget_k: int
    alpha: float
    confidence_level: float
    n_select_rows: int
    n_eval_rows: int
    n_select_groups: int
    n_eval_groups: int
    selected_by_brier: str
    selected_by_ap: str
    selected_by_pk: str
    sel_brier_by_model: Dict[str, float]
    sel_ap_by_model: Dict[str, float]
    sel_pk_by_model: Dict[str, float]
    eval_brier_by_model: Dict[str, float]
    eval_ap_by_model: Dict[str, float]
    eval_pk_by_model: Dict[str, float]
    eval_hits_by_model: Dict[str, float]
    extra_hits_pk_vs_brier: float  # k * (P@k(m_pk) - P@k(m_brier)) on E
    ci_pk_vs_brier: Tuple[float, float]
    extra_hits_ap_vs_brier: float  # k * (P@k(m_ap) - P@k(m_brier)) on E
    ci_ap_vs_brier: Tuple[float, float]
    extra_hits_pk_vs_ap: float
    ci_pk_vs_ap: Tuple[float, float]
    delta_brier_pk_vs_brier: float  # B(m_pk) - B(m_brier) on E
    ci_delta_brier: Tuple[float, float]
    selected_id_differs: bool  # m_pk != m_brier
    strict_preference_disagreement_on_S: bool  # both strict Brier & strict P@k gap on S
    aggregate_pk_tied_on_S: bool  # |P@k_S(m_pk) - P@k_S(m_brier)| <= tie_tol
    rowwise_pk_identical_on_S: bool  # max_{i in S} |P@k_i(m_pk) - P@k_i(m_brier)| <= tie_tol
    hit_loss_sign: str  # "positive" | "zero" | "negative"
    jointly_supported_reversal_on_E: bool  # ci_pk_vs_brier[0] > 0 and ci_delta_brier[0] > 0

    @property
    def ranking_equivalent_on_S(self) -> bool:
        """Deprecated compatibility alias for aggregate_pk_tied_on_S (for sealed historical scripts)."""
        return self.aggregate_pk_tied_on_S


@dataclass(frozen=True)
class GroupedCVSelectionResult:
    """Result of in-study repeated grouped K-fold selection diagnostic."""

    budget_k: int
    n_splits: int
    n_repeats: int
    n_groups: int
    choice_triple_counts: Dict[str, int]
    mean_extra_hits_pk_vs_brier: float
    repeat_min_extra_hits_pk_vs_brier: float
    repeat_max_extra_hits_pk_vs_brier: float
    mean_extra_hits_ap_vs_brier: float
    repeat_min_extra_hits_ap_vs_brier: float
    repeat_max_extra_hits_ap_vs_brier: float
    is_independent_samples: bool
    caveat: str


_ATTOSECONDS_PER_UNIT: Dict[str, int] = {
    "W": 7 * 86400 * 10**18,
    "D": 86400 * 10**18,
    "h": 3600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}


def _days_from_civil(year: int, month: int, day: int) -> int:
    """Exact proleptic Gregorian days since 1970-01-01 using arbitrary-precision integers."""
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (month + (9 if month <= 2 else -3)) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _datetime64_to_exact_as(val: np.datetime64, name: str, idx: int) -> int:
    if np.isnat(val):
        raise ValueError(f"{name} contains NaT at index {idx}.")
    unit, step = np.datetime_data(val.dtype)
    if unit == "generic":
        raise ValueError(
            f"{name} contains unitless generic datetime64 at index {idx}; specify an explicit time unit."
        )
    raw_i = int(val.view(np.int64)) * int(step)
    if unit == "Y":
        return _days_from_civil(1970 + raw_i, 1, 1) * _ATTOSECONDS_PER_UNIT["D"]
    if unit == "M":
        year, m0 = divmod(raw_i, 12)
        return _days_from_civil(1970 + year, m0 + 1, 1) * _ATTOSECONDS_PER_UNIT["D"]
    return raw_i * _ATTOSECONDS_PER_UNIT[unit]


def _timedelta64_to_exact_key(val: np.timedelta64, name: str, idx: int) -> Tuple[str, int]:
    if np.isnat(val):
        raise ValueError(f"{name} contains NaT at index {idx}.")
    unit, step = np.datetime_data(val.dtype)
    if unit == "generic":
        raise ValueError(
            f"{name} contains unitless generic timedelta64 at index {idx}; specify an explicit time unit."
        )
    raw_i = int(val.view(np.int64)) * int(step)
    if unit == "Y":
        return ("cal", raw_i * 12)
    if unit == "M":
        return ("cal", raw_i)
    return ("exact", raw_i * _ATTOSECONDS_PER_UNIT[unit])


def _classify_and_key_scalar_id(val: object, name: str, idx: int) -> Tuple[str, object]:
    """Validate one scalar group/stratum identifier and return (category, exact_lossless_key).

    Uses exact type membership so np.timedelta64 (which subclasses np.integer), boxed 0-D
    ndarrays, structured scalars, MaskedConstants, and custom subclasses are cleanly separated
    or rejected. Preserves exact Python str/bytes (including trailing NULs) and exact numeric
    equality/precision (1 == 1.0 while 2**53 != 2**53 + 1).
    """
    if val is None or val is np.ma.masked:
        raise ValueError(f"{name} contains None/masked value at index {idx}.")
    t = type(val)
    if t is bool or t in _EXACT_NP_BOOL_TYPES:
        return ("bool", bool(val))
    if t is np.datetime64:
        return ("datetime", _datetime64_to_exact_as(val, name, idx))
    if t is np.timedelta64:
        return ("timedelta", _timedelta64_to_exact_key(val, name, idx))
    if t is int or t in _EXACT_NP_INT_TYPES:
        return ("number", int(val))  # type: ignore[arg-type]
    if t is np.longdouble or t is np.clongdouble:
        raise ValueError(
            f"{name} contains unsupported extended-precision identifier type {t.__name__!r} at index {idx}."
        )
    if t is float or t in _EXACT_ID_FLOAT_TYPES:
        if not np.isfinite(val):  # type: ignore[arg-type]
            raise ValueError(f"{name} contains NaN/inf at index {idx}.")
        fv = float(val)  # type: ignore[arg-type]
        return ("number", 0.0 if fv == 0.0 else fv)
    if t is complex or t in _EXACT_ID_COMPLEX_TYPES:
        if not np.isfinite(val):  # type: ignore[arg-type]
            raise ValueError(f"{name} contains NaN/inf at index {idx}.")
        re = float(val.real)  # type: ignore[attr-defined]
        im = float(val.imag)  # type: ignore[attr-defined]
        return ("complex", complex(0.0 if re == 0.0 else re, 0.0 if im == 0.0 else im))
    if t is str or t is np.str_:
        # Use str.__str__(val) for exact np.str_ scalars so NumPy's str()/item() never strips trailing '\x00'.
        sv = val if t is str else str.__str__(val)
        if sv.strip() == "":
            raise ValueError(f"{name} contains empty string at index {idx}.")
        return ("str", sv)
    if t is bytes or t is np.bytes_:
        bv = val if t is bytes else val[:]
        if bv.strip() == b"":
            raise ValueError(f"{name} contains empty byte string at index {idx}.")
        return ("bytes", bv)
    if _contains_masked_anywhere(val):
        raise ValueError(
            f"{name} contains masked values inside unsupported identifier type {t.__name__!r} at index {idx}."
        )
    raise ValueError(
        f"{name} contains unsupported identifier type {t.__name__!r} at index {idx}."
    )


def _encode_from_exact_keys(keys: List[object], category: str) -> Tuple[List[object], np.ndarray]:
    uniq_list = list(dict.fromkeys(keys))
    if category == "complex":
        uniq_sorted = sorted(uniq_list, key=lambda z: (z.real, z.imag))  # type: ignore[attr-defined]
    else:
        uniq_sorted = sorted(uniq_list)  # type: ignore[type-var]
    key_to_idx = {k: i for i, k in enumerate(uniq_sorted)}
    inv = np.fromiter((key_to_idx[k] for k in keys), dtype=np.int64, count=len(keys))
    return uniq_sorted, inv


def _encode_groups(group_ids: object, name: str = "group_ids") -> Tuple[List[object], np.ndarray]:
    """Validate 1D group/stratum identifiers losslessly and return (unique_ids, inverse_indices).

    Accepts numpy.ndarray (or unmasked MaskedArray), list, or tuple of homogeneous primitive
    identifiers. Never performs lossy fixed-width string/byte truncation (preserving trailing NULs)
    or int-to-float64 precision loss; rejects masked values (top-level or nested), unsupported
    containers (e.g., deque, UserList), structured/void dtypes, mixed identifier types, unitless
    generic temporal values, missing StringDType sentinels, None, NaN/inf, NaT, and empty/whitespace
    strings or byte strings.
    """
    raw = _unwrap_unmasked_array(group_ids, name)
    t = type(raw)

    if t in (list, tuple):
        if len(raw) == 0:
            raise ValueError(f"{name} must be a non-empty 1D array, got empty sequence.")
        cats_and_keys = [_classify_and_key_scalar_id(val, name, idx) for idx, val in enumerate(raw)]
        cats = {c for c, _ in cats_and_keys}
        if len(cats) > 1:
            raise ValueError(
                f"{name} contains mixed identifier types ({sorted(cats)}); "
                f"provide homogeneous cluster identifiers to prevent coercion-induced overlap loss."
            )
        only_cat = next(iter(cats))
        keys = [k for _, k in cats_and_keys]
        if only_cat == "timedelta" and len({k[0] for k in keys}) > 1:  # type: ignore[index]
            raise ValueError(
                f"{name} contains incompatible timedelta units (calendar vs fixed duration)."
            )
        return _encode_from_exact_keys(keys, only_cat)

    if t is not np.ndarray:
        _reject_unsupported_object(raw, name, "identifier container")

    if raw.dtype.names is not None or raw.dtype.subdtype is not None or raw.dtype.kind == "V":
        _reject_unsupported_object(raw, name, f"structured/void identifier dtype {raw.dtype!r}")
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {raw.shape}.")

    kind = raw.dtype.kind
    if kind in ("b", "i", "u"):
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind == "f":
        if raw.dtype.type not in _EXACT_ID_FLOAT_TYPES:
            raise ValueError(
                f"{name} uses unsupported extended-precision identifier dtype {raw.dtype!r}."
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} contains NaN or infinite cluster identifiers.")
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind == "c":
        if raw.dtype.type not in _EXACT_ID_COMPLEX_TYPES:
            raise ValueError(
                f"{name} uses unsupported extended-precision identifier dtype {raw.dtype!r}."
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} contains NaN or infinite cluster identifiers.")
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind in ("M", "m"):
        unit, _ = np.datetime_data(raw.dtype)
        if unit == "generic":
            raise ValueError(
                f"{name} uses unitless generic dtype {raw.dtype!r}; specify an explicit time unit."
            )
        if np.any(np.isnat(raw)):
            raise ValueError(f"{name} contains NaT cluster identifiers.")
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind == "U":
        if any(str.__str__(v).strip() == "" for v in raw):
            raise ValueError(f"{name} contains empty string cluster identifiers.")
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind == "S":
        if any(bytes(v).strip() == b"" for v in raw):
            raise ValueError(f"{name} contains empty byte string cluster identifiers.")
        uniq, inv = np.unique(raw, return_inverse=True)
        return uniq.tolist(), inv.astype(np.int64, copy=False)
    if kind == "T":
        # NumPy 2.x variable-width StringDType: check np.isnan AND iterate elements directly
        # (never .tolist(), which stringifies NaT sentinels, and never np.array(..., dtype=str),
        # which silently strips trailing '\x00' characters!). Encode losslessly from Python str.
        try:
            if np.any(np.isnan(raw)):
                raise ValueError(f"{name} contains missing StringDType sentinel values.")
        except TypeError:
            pass
        has_na_obj = hasattr(raw.dtype, "na_object")
        na_obj = raw.dtype.na_object if has_na_obj else None
        na_str = (
            (na_obj if type(na_obj) is str else str.__str__(na_obj))
            if (has_na_obj and isinstance(na_obj, str))
            else None
        )
        items: List[object] = []
        for idx, val in enumerate(raw):
            if type(val) is not str:
                raise ValueError(
                    f"{name} contains missing or non-string StringDType sentinel ({val!r}) at index {idx}."
                )
            if na_str is not None and val == na_str:
                raise ValueError(
                    f"{name} contains missing StringDType na_object sentinel ({val!r}) at index {idx}."
                )
            if val.strip() == "":
                raise ValueError(f"{name} contains empty string cluster identifier at index {idx}.")
            items.append(val)
        return _encode_from_exact_keys(items, "str")
    if kind == "O":
        cats_and_keys = [
            _classify_and_key_scalar_id(val, name, idx) for idx, val in enumerate(raw.flat)
        ]
        cats = {c for c, _ in cats_and_keys}
        if len(cats) > 1:
            raise ValueError(
                f"{name} contains mixed identifier types ({sorted(cats)}); "
                f"provide homogeneous cluster identifiers to prevent coercion-induced overlap loss."
            )
        only_cat = next(iter(cats))
        keys = [k for _, k in cats_and_keys]
        if only_cat == "timedelta" and len({k[0] for k in keys}) > 1:  # type: ignore[index]
            raise ValueError(
                f"{name} contains incompatible timedelta units (calendar vs fixed duration)."
            )
        return _encode_from_exact_keys(keys, only_cat)

    raise ValueError(f"{name} has unsupported identifier dtype {raw.dtype!r}.")


def _validate_metric_array(arr: object, n_rows: int, label: str) -> np.ndarray:
    """Convert any allowed unmasked 1D numeric array (including uint8/int) to finite float64."""
    a = _to_float64_array(arr, f"Metric '{label}'", expected_ndim=1, expected_shape=(n_rows,))
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Metric '{label}' contains NaN or infinite values.")
    return a


def _row_weights_from_strata_inv(st_inv: Optional[np.ndarray], n_rows: int) -> np.ndarray:
    if st_inv is None:
        return np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    if st_inv.shape != (n_rows,):
        raise ValueError(f"strata shape {st_inv.shape} != ({n_rows},).")
    uniq, inv, cnts = np.unique(st_inv, return_inverse=True, return_counts=True)
    return 1.0 / (len(uniq) * cnts[inv].astype(np.float64))


def _row_weights_from_strata(strata: Optional[object], n_rows: int) -> np.ndarray:
    if strata is None:
        return np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    _, st_inv = _encode_groups(strata, name="strata")
    return _row_weights_from_strata_inv(st_inv, n_rows)


def _validate_seed(seed: object) -> object:
    if seed is None:
        return None
    if _contains_masked_anywhere(seed):
        raise ValueError(f"seed contains masked values ({type(seed).__name__!r}).")
    t = type(seed)
    if t is int or t in _EXACT_NP_INT_TYPES:
        iv = int(seed)  # type: ignore[arg-type]
        if iv < 0:
            raise ValueError(f"seed must be non-negative, got {iv}.")
        return iv
    if t is np.random.SeedSequence:
        return seed
    if isinstance(seed, (np.random.BitGenerator, np.random.Generator)):
        raise ValueError(
            f"Stateful RNG object ({t.__name__!r}) is unsupported as seed; pass a reproducible "
            "non-negative integer, integer sequence, SeedSequence, or None."
        )
    if t in (list, tuple):
        if len(seed) == 0:
            raise ValueError("seed sequence must be non-empty.")
        out = []
        for elem in seed:
            if type(elem) is not int and type(elem) not in _EXACT_NP_INT_TYPES:
                raise ValueError(f"seed sequence must contain exact integers, got {type(elem).__name__!r}.")
            iv = int(elem)  # type: ignore[arg-type]
            if iv < 0:
                raise ValueError(f"seed sequence entries must be non-negative, got {iv}.")
            out.append(iv)
        return out
    raise ValueError(f"seed has unsupported type {t.__name__!r}.")


def _validate_bootstrap_params(alpha: object, n_boot: object) -> Tuple[float, int]:
    af = _require_finite_real(alpha, "alpha")
    if not (0.0 < af < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    nb = _require_positive_int(n_boot, "n_boot")
    if nb < 100:
        raise ValueError(f"n_boot must be >= 100 for percentile intervals, got {nb}.")
    return af, nb


def _paired_group_bootstrap_ci_encoded(
    diff_rows: object,
    g_inv_sub: np.ndarray,
    st_inv_sub: Optional[np.ndarray] = None,
    *,
    n_boot: int = 20000,
    seed: int = 20261215,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Paired cluster bootstrap CI on already-encoded lossless cluster/stratum inverse indices."""
    af, nb = _validate_bootstrap_params(alpha, n_boot)
    clean_seed = _validate_seed(seed)
    d = _to_float64_array(diff_rows, "diff_rows", expected_ndim=1)
    if not np.all(np.isfinite(d)):
        raise ValueError("diff_rows contains NaN or infinite values.")
    if g_inv_sub.shape != d.shape:
        raise ValueError(f"group_ids shape {g_inv_sub.shape} != diff_rows shape {d.shape}.")
    if st_inv_sub is not None and st_inv_sub.shape != d.shape:
        raise ValueError(f"strata shape {st_inv_sub.shape} != diff_rows shape {d.shape}.")

    uniq_g, g_inv = np.unique(g_inv_sub, return_inverse=True)
    n_g = len(uniq_g)
    if n_g < 2:
        raise ValueError(f"Need at least 2 clusters for bootstrap, got {n_g}.")
    if np.all(d == 0.0):
        return (0.0, 0.0)

    rng = np.random.default_rng(clean_seed)
    probs = np.full(n_g, 1.0 / n_g, dtype=np.float64)

    if st_inv_sub is None:
        g_sum = np.bincount(g_inv, weights=d, minlength=n_g).astype(np.float64)
        g_cnt = np.bincount(g_inv, minlength=n_g).astype(np.float64)
        draws = np.empty(nb, dtype=np.float64)
        batch = 2000
        for start in range(0, nb, batch):
            m = min(batch, nb - start)
            w = rng.multinomial(n_g, probs, size=m).astype(np.float64)
            draws[start : start + m] = (w @ g_sum) / (w @ g_cnt)
    else:
        uniq_s = np.unique(st_inv_sub)
        per_s = []
        for s_idx in uniq_s:
            mask = st_inv_sub == s_idx
            s_sum = np.bincount(g_inv[mask], weights=d[mask], minlength=n_g).astype(np.float64)
            s_cnt = np.bincount(g_inv[mask], minlength=n_g).astype(np.float64)
            per_s.append((s_sum, s_cnt))
        draws = np.zeros(nb, dtype=np.float64)
        batch = 2000
        for start in range(0, nb, batch):
            m = min(batch, nb - start)
            w = rng.multinomial(n_g, probs, size=m).astype(np.float64)
            acc = np.zeros(m, dtype=np.float64)
            for s_sum, s_cnt in per_s:
                denom = w @ s_cnt
                if np.any(denom <= 0.0):
                    raise RuntimeError("Zero stratum denominator in bootstrap draw.")
                acc += (w @ s_sum) / denom
            draws[start : start + m] = acc / len(per_s)

    lo, hi = np.quantile(draws, [af / 2.0, 1.0 - af / 2.0])
    return float(lo), float(hi)


def _paired_group_bootstrap_ci(
    diff_rows: np.ndarray,
    group_ids: np.ndarray,
    strata: Optional[np.ndarray] = None,
    *,
    n_boot: int = 20000,
    seed: int = 20261215,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Paired cluster bootstrap CI matching equal-stratum (or equal-row) estimand."""
    _validate_bootstrap_params(alpha, n_boot)
    _, g_inv = _encode_groups(group_ids, name="group_ids")
    st_inv = None if strata is None else _encode_groups(strata, name="strata")[1]
    return _paired_group_bootstrap_ci_encoded(
        diff_rows, g_inv, st_inv_sub=st_inv, n_boot=n_boot, seed=seed, alpha=alpha
    )


def isolated_selection_audit(
    row_metrics: Mapping[str, Mapping[str, np.ndarray]],
    group_ids: np.ndarray,
    select_mask: np.ndarray,
    candidate_models: Sequence[str],
    *,
    budget_k: int = 10,
    strata: Optional[np.ndarray] = None,
    n_boot: int = 20000,
    seed: int = 20261215,
    alpha: float = 0.05,
    tie_tol: float = 1e-12,
) -> IsolatedSelectionResult:
    """Strictly isolated S -> E model-selection regret audit with zero group leakage.

    All four paired CIs on E reuse the exact same locked bootstrap seed so every
    contrast conditions on the same multinomial cluster draws.
    """
    bk = _require_positive_int(budget_k, "budget_k")
    alpha_f, n_boot_i = _validate_bootstrap_params(alpha, n_boot)
    clean_seed = _validate_seed(seed)
    if clean_seed is None:
        # Materialize one immutable SeedSequence so all four contrasts remain strictly coupled
        clean_seed = np.random.SeedSequence()
    tie_tol_f = _require_finite_real(tie_tol, "tie_tol", non_negative=True)

    if _contains_masked_anywhere(candidate_models):
        raise ValueError("candidate_models contains masked values.")
    cands = list(candidate_models)
    if len(cands) < 2:
        raise ValueError("Need at least 2 candidate models for selection audit.")
    if len(set(cands)) != len(cands):
        raise ValueError(f"candidate_models must contain unique names; got duplicates in {cands}.")

    pk_key = f"P@{bk}"
    uniq_g, g_inv = _encode_groups(group_ids)
    n_rows = g_inv.size
    sel = _validate_bool_mask(select_mask, (n_rows,), name="select_mask")
    if not np.any(sel) or np.all(sel):
        raise ValueError("Both selection set S and evaluation set E must be non-empty.")

    sel_groups = set(g_inv[sel].tolist())
    eval_groups = set(g_inv[~sel].tolist())
    overlap = sel_groups & eval_groups
    if overlap:
        examples = sorted(map(str, [uniq_g[i] for i in sorted(overlap)[:5]]))
        raise ValueError(
            f"Leakage detected: {len(overlap)} group_ids appear in both S and E "
            f"(examples: {examples})."
        )

    hits_key = f"Hits@{bk}"
    clean_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    for m in cands:
        if m not in row_metrics:
            raise KeyError(f"Candidate model '{m}' missing from row_metrics.")
    hits_present = [m for m in cands if hits_key in row_metrics[m]]
    if 0 < len(hits_present) < len(cands):
        missing = [m for m in cands if m not in hits_present]
        raise ValueError(
            f"Inconsistent metric schema: '{hits_key}' is provided for {hits_present} "
            f"but missing for {missing}. Provide '{hits_key}' for all candidates or none."
        )
    has_hits_all = len(hits_present) == len(cands)
    for m in cands:
        clean_metrics[m] = {}
        for req in ("brier", "ap", pk_key):
            if req not in row_metrics[m]:
                raise KeyError(f"Metric '{req}' missing for model '{m}'.")
            clean_metrics[m][req] = _validate_metric_array(row_metrics[m][req], n_rows, f"{m}.{req}")
        if has_hits_all:
            clean_metrics[m][hits_key] = _validate_metric_array(row_metrics[m][hits_key], n_rows, f"{m}.{hits_key}")
        else:
            clean_metrics[m][hits_key] = float(bk) * clean_metrics[m][pk_key]

    st_inv = None
    if strata is not None:
        _, st_inv = _encode_groups(strata, name="strata")
        if st_inv.shape != (n_rows,):
            raise ValueError(f"strata shape {st_inv.shape} != ({n_rows},).")

    w_sel = _row_weights_from_strata_inv(None if st_inv is None else st_inv[sel], int(np.sum(sel)))
    w_eval = _row_weights_from_strata_inv(None if st_inv is None else st_inv[~sel], int(np.sum(~sel)))

    # Select strictly on S (float64 validated)
    sel_brier = {m: float(np.dot(w_sel, clean_metrics[m]["brier"][sel])) for m in cands}
    sel_ap = {m: float(np.dot(w_sel, clean_metrics[m]["ap"][sel])) for m in cands}
    sel_pk = {m: float(np.dot(w_sel, clean_metrics[m][pk_key][sel])) for m in cands}

    m_brier = min(cands, key=lambda m: sel_brier[m])
    m_ap = max(cands, key=lambda m: sel_ap[m])
    m_pk = max(cands, key=lambda m: sel_pk[m])

    # Evaluate strictly on E
    eval_brier = {m: float(np.dot(w_eval, clean_metrics[m]["brier"][~sel])) for m in cands}
    eval_ap = {m: float(np.dot(w_eval, clean_metrics[m]["ap"][~sel])) for m in cands}
    eval_pk = {m: float(np.dot(w_eval, clean_metrics[m][pk_key][~sel])) for m in cands}
    eval_hits = {m: float(np.dot(w_eval, clean_metrics[m][hits_key][~sel])) for m in cands}

    g_inv_eval = g_inv[~sel]
    st_inv_eval = None if st_inv is None else st_inv[~sel]

    diff_pk_b = clean_metrics[m_pk][hits_key][~sel] - clean_metrics[m_brier][hits_key][~sel]
    diff_ap_b = clean_metrics[m_ap][hits_key][~sel] - clean_metrics[m_brier][hits_key][~sel]
    diff_pk_ap = clean_metrics[m_pk][hits_key][~sel] - clean_metrics[m_ap][hits_key][~sel]
    diff_brier = clean_metrics[m_pk]["brier"][~sel] - clean_metrics[m_brier]["brier"][~sel]

    # Use the exact locked seed across coupled contrasts on E (reusing single-pass lossless encoding)
    ci_pk_b = _paired_group_bootstrap_ci_encoded(
        diff_pk_b, g_inv_eval, st_inv_sub=st_inv_eval, n_boot=n_boot_i, seed=clean_seed, alpha=alpha_f
    )
    ci_ap_b = _paired_group_bootstrap_ci_encoded(
        diff_ap_b, g_inv_eval, st_inv_sub=st_inv_eval, n_boot=n_boot_i, seed=clean_seed, alpha=alpha_f
    )
    ci_pk_ap = _paired_group_bootstrap_ci_encoded(
        diff_pk_ap, g_inv_eval, st_inv_sub=st_inv_eval, n_boot=n_boot_i, seed=clean_seed, alpha=alpha_f
    )
    ci_brier = _paired_group_bootstrap_ci_encoded(
        diff_brier, g_inv_eval, st_inv_sub=st_inv_eval, n_boot=n_boot_i, seed=clean_seed, alpha=alpha_f
    )

    est_pk_b = float(np.dot(w_eval, diff_pk_b))
    agg_pk_tied_S = abs(sel_pk[m_pk] - sel_pk[m_brier]) <= tie_tol_f
    rowwise_pk_id_S = bool(
        np.all(np.abs(clean_metrics[m_pk][pk_key][sel] - clean_metrics[m_brier][pk_key][sel]) <= tie_tol_f)
    )
    strict_disagree_S = (
        (sel_brier[m_brier] < sel_brier[m_pk] - tie_tol_f)
        and (sel_pk[m_pk] > sel_pk[m_brier] + tie_tol_f)
    )
    if est_pk_b > tie_tol_f:
        hit_sign = "positive"
    elif est_pk_b < -tie_tol_f:
        hit_sign = "negative"
    else:
        hit_sign = "zero"

    joint_rev = bool(ci_pk_b[0] > 0.0 and ci_brier[0] > 0.0)

    return IsolatedSelectionResult(
        budget_k=bk,
        alpha=alpha_f,
        confidence_level=float(1.0 - alpha_f),
        n_select_rows=int(np.sum(sel)),
        n_eval_rows=int(np.sum(~sel)),
        n_select_groups=len(sel_groups),
        n_eval_groups=len(eval_groups),
        selected_by_brier=m_brier,
        selected_by_ap=m_ap,
        selected_by_pk=m_pk,
        sel_brier_by_model=sel_brier,
        sel_ap_by_model=sel_ap,
        sel_pk_by_model=sel_pk,
        eval_brier_by_model=eval_brier,
        eval_ap_by_model=eval_ap,
        eval_pk_by_model=eval_pk,
        eval_hits_by_model=eval_hits,
        extra_hits_pk_vs_brier=est_pk_b,
        ci_pk_vs_brier=ci_pk_b,
        extra_hits_ap_vs_brier=float(np.dot(w_eval, diff_ap_b)),
        ci_ap_vs_brier=ci_ap_b,
        extra_hits_pk_vs_ap=float(np.dot(w_eval, diff_pk_ap)),
        ci_pk_vs_ap=ci_pk_ap,
        delta_brier_pk_vs_brier=float(np.dot(w_eval, diff_brier)),
        ci_delta_brier=ci_brier,
        selected_id_differs=(m_pk != m_brier),
        strict_preference_disagreement_on_S=strict_disagree_S,
        aggregate_pk_tied_on_S=agg_pk_tied_S,
        rowwise_pk_identical_on_S=rowwise_pk_id_S,
        hit_loss_sign=hit_sign,
        jointly_supported_reversal_on_E=joint_rev,
    )


def grouped_cv_selection_audit(
    row_metrics: Mapping[str, Mapping[str, np.ndarray]],
    group_ids: np.ndarray,
    candidate_models: Sequence[str],
    *,
    budget_k: int = 10,
    strata: Optional[np.ndarray] = None,
    n_splits: int = 5,
    n_repeats: int = 100,
    seed: int = 20261215,
) -> GroupedCVSelectionResult:
    """In-study repeated grouped K-fold selection-loss diagnostic."""
    bk = _require_positive_int(budget_k, "budget_k")
    ns = _require_positive_int(n_splits, "n_splits")
    nr = _require_positive_int(n_repeats, "n_repeats")
    clean_seed = _validate_seed(seed)
    if ns < 2:
        raise ValueError(f"n_splits must be >= 2, got {ns}.")

    if _contains_masked_anywhere(candidate_models):
        raise ValueError("candidate_models contains masked values.")
    cands = list(candidate_models)
    if len(cands) < 2:
        raise ValueError("Need at least 2 candidate models.")
    if len(set(cands)) != len(cands):
        raise ValueError(f"candidate_models must be unique; got {cands}.")

    pk_key = f"P@{bk}"
    hits_key = f"Hits@{bk}"
    uniq_g, g_inv = _encode_groups(group_ids)
    n_rows = g_inv.size
    n_g = len(uniq_g)
    if n_g < ns:
        raise ValueError(f"Number of groups {n_g} < n_splits {ns}.")

    for m in cands:
        if m not in row_metrics:
            raise KeyError(f"Candidate model '{m}' missing from row_metrics.")
    hits_present = [m for m in cands if hits_key in row_metrics[m]]
    if 0 < len(hits_present) < len(cands):
        missing = [m for m in cands if m not in hits_present]
        raise ValueError(
            f"Inconsistent metric schema: '{hits_key}' is provided for {hits_present} "
            f"but missing for {missing}. Provide '{hits_key}' for all candidates or none."
        )
    has_hits_all = len(hits_present) == len(cands)
    clean_m: Dict[str, Dict[str, np.ndarray]] = {}
    for m in cands:
        clean_m[m] = {
            req: _validate_metric_array(row_metrics[m][req], n_rows, f"{m}.{req}")
            for req in ("brier", "ap", pk_key)
        }
        if has_hits_all:
            clean_m[m][hits_key] = _validate_metric_array(row_metrics[m][hits_key], n_rows, f"{m}.{hits_key}")
        else:
            clean_m[m][hits_key] = float(bk) * clean_m[m][pk_key]

    if strata is None:
        st_list = [np.ones(n_rows, dtype=bool)]
    else:
        uniq_s, st_inv = _encode_groups(strata, name="strata")
        if st_inv.shape != (n_rows,):
            raise ValueError(f"strata shape {st_inv.shape} != ({n_rows},).")
        st_list = [st_inv == si for si in range(len(uniq_s))]

    n_s = len(st_list)
    n_m = len(cands)
    cnts = np.zeros((n_s, n_g), dtype=np.float64)
    b_sums = np.zeros((n_s, n_m, n_g), dtype=np.float64)
    a_sums = np.zeros((n_s, n_m, n_g), dtype=np.float64)
    p_sums = np.zeros((n_s, n_m, n_g), dtype=np.float64)
    h_sums = np.zeros((n_s, n_m, n_g), dtype=np.float64)

    for si, smask in enumerate(st_list):
        cnts[si] = np.bincount(g_inv[smask], minlength=n_g)
        for mi, m in enumerate(cands):
            b_sums[si, mi] = np.bincount(g_inv[smask], weights=clean_m[m]["brier"][smask], minlength=n_g)
            a_sums[si, mi] = np.bincount(g_inv[smask], weights=clean_m[m]["ap"][smask], minlength=n_g)
            p_sums[si, mi] = np.bincount(g_inv[smask], weights=clean_m[m][pk_key][smask], minlength=n_g)
            h_sums[si, mi] = np.bincount(g_inv[smask], weights=clean_m[m][hits_key][smask], minlength=n_g)

    tot_cnt = cnts.sum(axis=1)
    tot_b = b_sums.sum(axis=2)
    tot_a = a_sums.sum(axis=2)
    tot_p = p_sums.sum(axis=2)

    rng = np.random.default_rng(clean_seed)
    choice_counts: Dict[str, int] = {}
    rep_pk_vs_b = np.zeros(nr, dtype=np.float64)
    rep_ap_vs_b = np.zeros(nr, dtype=np.float64)

    for r in range(nr):
        perm = rng.permutation(n_g)
        fold_ids = perm % ns
        folds = [np.flatnonzero(fold_ids == k) for k in range(ns)]
        fold_pk_b = []
        fold_ap_b = []
        for te in folds:
            te_cnt = cnts[:, te].sum(axis=1)
            tr_cnt = tot_cnt - te_cnt
            if np.any(te_cnt <= 0.0) or np.any(tr_cnt <= 0.0):
                raise RuntimeError("Empty stratum encountered in a CV fold.")

            te_b = b_sums[:, :, te].sum(axis=2)
            te_a = a_sums[:, :, te].sum(axis=2)
            te_p = p_sums[:, :, te].sum(axis=2)
            te_h = h_sums[:, :, te].sum(axis=2)

            tr_b_mean = ((tot_b - te_b) / tr_cnt[:, None]).mean(axis=0)
            tr_a_mean = ((tot_a - te_a) / tr_cnt[:, None]).mean(axis=0)
            tr_p_mean = ((tot_p - te_p) / tr_cnt[:, None]).mean(axis=0)
            te_h_mean = (te_h / te_cnt[:, None]).mean(axis=0)

            ib = int(np.argmin(tr_b_mean))
            ia = int(np.argmax(tr_a_mean))
            ip = int(np.argmax(tr_p_mean))
            key = f"({cands[ib]}, {cands[ia]}, {cands[ip]})"
            choice_counts[key] = choice_counts.get(key, 0) + 1

            fold_pk_b.append(te_h_mean[ip] - te_h_mean[ib])
            fold_ap_b.append(te_h_mean[ia] - te_h_mean[ib])

        rep_pk_vs_b[r] = float(np.mean(fold_pk_b))
        rep_ap_vs_b[r] = float(np.mean(fold_ap_b))

    return GroupedCVSelectionResult(
        budget_k=bk,
        n_splits=ns,
        n_repeats=nr,
        n_groups=n_g,
        choice_triple_counts=choice_counts,
        mean_extra_hits_pk_vs_brier=float(np.mean(rep_pk_vs_b)),
        repeat_min_extra_hits_pk_vs_brier=float(np.min(rep_pk_vs_b)),
        repeat_max_extra_hits_pk_vs_brier=float(np.max(rep_pk_vs_b)),
        mean_extra_hits_ap_vs_brier=float(np.mean(rep_ap_vs_b)),
        repeat_min_extra_hits_ap_vs_brier=float(np.min(rep_ap_vs_b)),
        repeat_max_extra_hits_ap_vs_brier=float(np.max(rep_ap_vs_b)),
        is_independent_samples=False,
        caveat=(
            "Repeated K-fold splits reuse the same clusters across folds and repeats; "
            "the n_splits * n_repeats folds are NOT independent samples. Use isolated_selection_audit "
            "on a disjoint held-out set for conditional paired confidence intervals."
        ),
    )
