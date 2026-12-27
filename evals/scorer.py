"""Frozen result-set scorer. Column names and column order are ignored, the
column count must match, row order counts only when the question asks for it."""
from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from decimal import Decimal

ABS_TOL, REL_TOL = 0.01, 1e-6
MAX_PERM_SEARCH = 2000


def _norm(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, dt.datetime) and v.time() == dt.time(0):
        return v.date()
    return v


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_num(a) and _is_num(b):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, abs_tol=ABS_TOL, rel_tol=REL_TOL)
    return a == b


def _row_eq(x, y) -> bool:
    return all(map(_same, x, y))


def _cell_key(v):
    if v is None:
        return ("none",)
    if isinstance(v, bool):
        return ("bool", v)
    if _is_num(v):
        if math.isnan(v):
            return ("nan",)
        if math.isinf(v):
            return ("inf", v > 0)
        if isinstance(v, int):
            if abs(v) <= 2**53:
                return ("num", float(v))
            return ("int", v)
        return ("num", v)
    if isinstance(v, (bytes, bytearray)):
        return ("bytes", bytes(v))
    try:
        hash(v)
        return ("val", type(v).__name__, v)
    except TypeError:
        return ("repr", type(v).__name__, repr(v))


def _row_key(row: tuple) -> tuple:
    return tuple(_cell_key(v) for v in row)


def _rows_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    if ordered:
        return all(map(_row_eq, gold, pred))
    # O(n) exact multiset cancellation first; only tolerance-matching residuals remain.
    pred_counts = Counter(_row_key(r) for r in pred)
    rem_gold: list[tuple] = []
    for g in gold:
        key = _row_key(g)
        if pred_counts[key] > 0:
            pred_counts[key] -= 1
            if pred_counts[key] == 0:
                del pred_counts[key]
        else:
            rem_gold.append(g)
    if not rem_gold:
        return True
    rem_pred: list[tuple] = []
    for r in pred:
        key = _row_key(r)
        if pred_counts[key] > 0:
            pred_counts[key] -= 1
            if pred_counts[key] == 0:
                del pred_counts[key]
            rem_pred.append(r)
    for g in rem_gold:
        hit = next((i for i, r in enumerate(rem_pred) if _row_eq(g, r)), None)
        if hit is None:
            return False
        rem_pred.pop(hit)
    return True


def _col_profile(rows: list[tuple], col_idx: int) -> tuple[Counter, list[float | int]]:
    non_num: Counter = Counter()
    nums: list[float | int] = []
    for r in rows:
        v = r[col_idx]
        if _is_num(v) and not math.isnan(v) and not math.isinf(v):
            nums.append(v)
        else:
            non_num[_cell_key(v)] += 1
    nums.sort()
    return non_num, nums


def _profiles_compatible(
    g_prof: tuple[Counter, list[float | int]],
    p_prof: tuple[Counter, list[float | int]],
) -> bool:
    g_non, g_nums = g_prof
    p_non, p_nums = p_prof
    if len(g_nums) != len(p_nums) or g_non != p_non:
        return False
    return all(_same(a, b) for a, b in zip(g_nums, p_nums))


def results_match(
    gold: list[tuple],
    pred: list[tuple],
    n_gold_cols: int,
    n_pred_cols: int,
    ordered: bool,
) -> bool:
    if n_gold_cols != n_pred_cols or len(gold) != len(pred):
        return False
    if n_gold_cols == 0 or not gold:
        return True
    gold = [tuple(map(_norm, r)) for r in gold]
    pred = [tuple(map(_norm, r)) for r in pred]

    # Fast path: columns already align in order.
    if _rows_match(gold, pred, ordered):
        return True
    if n_gold_cols == 1:
        return False

    gold_profs = [_col_profile(gold, j) for j in range(n_gold_cols)]
    pred_profs = [_col_profile(pred, j) for j in range(n_pred_cols)]
    candidates: list[list[int]] = []
    for gp in gold_profs:
        cands = [i for i, pp in enumerate(pred_profs) if _profiles_compatible(gp, pp)]
        if not cands:
            return False
        candidates.append(cands)

    # Order columns by fewest candidate matches (MRV) to prune immediately.
    order = sorted(range(n_gold_cols), key=lambda j: len(candidates[j]))
    used = [False] * n_pred_cols
    mapping = [0] * n_gold_cols
    steps = 0

    def search(pos: int) -> bool:
        nonlocal steps
        if pos == n_gold_cols:
            permuted = [tuple(r[i] for i in mapping) for r in pred]
            return _rows_match(gold, permuted, ordered)
        g_idx = order[pos]
        for p_idx in candidates[g_idx]:
            if used[p_idx]:
                continue
            steps += 1
            if steps > MAX_PERM_SEARCH:
                return False
            used[p_idx] = True
            mapping[g_idx] = p_idx
            if search(pos + 1):
                return True
            used[p_idx] = False
        return False

    return search(0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))
