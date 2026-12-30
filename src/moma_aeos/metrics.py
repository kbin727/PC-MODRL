"""Multi-objective indicators and non-parametric statistical tests."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def nondominated(pts: Sequence[Tuple[float, float]] | np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return the non-dominated subset of 2-D maximization points in O(n log n)."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = arr.reshape(-1, 2)
    # Sort f1 descending, then f2 descending
    order = np.lexsort((-arr[:, 1], -arr[:, 0]))
    keep: List[int] = []
    best_f2 = -np.inf
    for idx in order:
        if arr[idx, 1] > best_f2 + eps:
            keep.append(idx)
            best_f2 = arr[idx, 1]
    out = arr[keep]
    # Return sorted ascending by f1 for clean plotting
    return out[np.argsort(out[:, 0])]


def hypervolume_2d(pts: Sequence[Tuple[float, float]] | np.ndarray, ref: Tuple[float, float] = (0.0, 0.0)) -> float:
    """Exact 2-D hypervolume for MAXIMIZATION objectives dominated above reference point ref."""
    nd = nondominated(pts)
    if len(nd) == 0:
        return 0.0
    rx, ry = ref
    nd = nd[(nd[:, 0] > rx) & (nd[:, 1] > ry)]
    if len(nd) == 0:
        return 0.0
    # nd is sorted by f1 ascending, f2 descending
    hv = 0.0
    prev_x = rx
    for x, y in nd:
        hv += (x - prev_x) * (y - ry)
        prev_x = x
    return float(hv)


def igd(ref_front: np.ndarray, approx_front: np.ndarray) -> float:
    """Inverted Generational Distance from ref_front to approx_front (smaller is better)."""
    ref = np.asarray(ref_front, dtype=np.float64).reshape(-1, 2)
    app = np.asarray(approx_front, dtype=np.float64).reshape(-1, 2)
    if len(ref) == 0 or len(app) == 0:
        return float("inf")
    dists = np.sqrt(((ref[:, None, :] - app[None, :, :]) ** 2).sum(axis=2))
    return float(np.mean(np.min(dists, axis=1)))


def r2_indicator(
    approx_front: np.ndarray,
    ref_front: np.ndarray | None = None,
    ideal: Tuple[float, float] = (1.0, 1.0),
    n_weights: int = 201,
    rho: float = 1e-3,
) -> float:
    """R2 indicator (Hansen & Jaszkiewicz, 1998) with augmented Tchebycheff utility.

    Lower (smaller gap to ideal point) is better. If ref_front is supplied,
    returns R2(approx) - R2(ref) (<= 0 means matches/beats reference).
    """
    app = np.asarray(approx_front, dtype=np.float64).reshape(-1, 2)
    if len(app) == 0:
        return 1.0
    z = np.asarray(ideal, dtype=np.float64)
    ws = np.linspace(1e-4, 1.0 - 1e-4, n_weights)

    def _u(P: np.ndarray) -> float:
        diff = z[None, :] - P  # [m, 2]
        tot = 0.0
        for w in ws:
            W = np.array([w, 1.0 - w], dtype=np.float64)
            d = W[None, :] * diff
            tot += float(np.min(np.max(d, axis=1) + rho * np.sum(d, axis=1)))
        return tot / n_weights

    val = _u(app)
    if ref_front is not None and len(ref_front) > 0:
        val -= _u(np.asarray(ref_front, dtype=np.float64).reshape(-1, 2))
    return float(val)


def spacing(pts: np.ndarray) -> float:
    """Schott's spacing metric for spread uniformity (smaller is better)."""
    nd = nondominated(pts)
    if len(nd) < 2:
        return 0.0
    dmat = np.sqrt(((nd[:, None, :] - nd[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    return float(np.sqrt(np.mean((nn - np.mean(nn)) ** 2)))


def supported_mask(front: np.ndarray, n_weights: int = 4001) -> np.ndarray:
    """Boolean mask indicating Pareto points maximizing w*f1 + (1-w)*f2 for some w in (0, 1)."""
    pts = nondominated(front)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    hit = np.zeros(len(pts), dtype=bool)
    for w in np.linspace(1e-5, 1.0 - 1e-5, n_weights):
        scores = w * pts[:, 0] + (1.0 - w) * pts[:, 1]
        hit[int(np.argmax(scores))] = True
    return hit


def wilcoxon_paired_or_onesample(x: Sequence[float], y: Sequence[float] | float) -> Tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64) if np.ndim(y) > 0 else np.full_like(xa, float(y))
    diff = xa - ya
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def dominance_counts(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> Tuple[int, int]:
    """Return (count of A points strictly dominated by B, count of B points strictly dominated by A)."""
    A = nondominated(A)
    B = nondominated(B)

    def _dom_by(P: np.ndarray, Q: np.ndarray) -> int:
        cnt = 0
        for p in P:
            if any((q[0] >= p[0] - eps and q[1] >= p[1] - eps) and (q[0] > p[0] + eps or q[1] > p[1] + eps) for q in Q):
                cnt += 1
        return cnt

    return _dom_by(A, B), _dom_by(B, A)
