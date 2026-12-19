"""Density-Adaptive Dual-View Fusion for decoded, inverse-aligned detections."""

import numpy as np

EPS = 0.001
METHODS = ("raw", "sdv", "uniform", "dadf")


def _prepare(rows):
    x = np.asarray(rows, dtype=np.float32)
    if x.shape == (0,):
        x = x.reshape(0, 6)
    if x.ndim != 2 or x.shape[1] != 6 or len(x) > 1500:
        raise ValueError("Each view must be an N x 6 array with at most 1500 rows")
    if not np.isfinite(x).all() or np.any(x[:, 2:4] < x[:, :2]):
        raise ValueError("Expected finite, ordered xyxy coordinates")
    if np.any(x[:, 4] < 0) or np.any(x[:, 4] > 1):
        raise ValueError("Confidence must be in [0, 1]")
    if np.any(x[:, 5] < 0) or np.any(x[:, 5] != np.floor(x[:, 5])):
        raise ValueError("Category IDs must be nonnegative integers")
    x = x[x[:, 4] > EPS]
    return x[np.argsort(-x[:, 4], kind="stable")]


def _overlap(a, b):
    """Aligned rows, computed in float64 even when input predictions are float32."""
    a, b = a[:, :4].astype(float), b[:, :4].astype(float)
    sides = np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])
    inter = np.maximum(sides, 0).prod(1)
    union = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter
    return inter, union


def _candidates(a, b):
    return (
        (a[:, 5, None] == b[:, 5])
        & (a[:, 0, None] < b[:, 2])
        & (a[:, 2, None] > b[:, 0])
        & (a[:, 1, None] < b[:, 3])
        & (a[:, 3, None] > b[:, 1])
    )


def _match(a, b):
    """One-to-one greedy matching. Ties retain row-major order."""
    i, j = np.nonzero(_candidates(a, b))
    inter, union = _overlap(a[i], b[j])
    iou = inter / np.maximum(union, 1e-15)
    eligible = np.flatnonzero((union > 0) & (iou >= 0.5))
    priority = iou * np.sqrt(a[i, 4].astype(float) * b[j, 4].astype(float))
    paired = np.zeros(len(a), dtype=bool)
    used = np.zeros(len(b), dtype=bool)
    chosen = []
    for k in eligible[np.argsort(-priority[eligible], kind="stable")]:
        if not paired[i[k]] and not used[j[k]]:
            chosen.append(k)
            paired[i[k]] = used[j[k]] = True

    i, j = i[chosen], j[chosen]
    p, q = a[i, 4:5].astype(float), b[j, 4:5].astype(float)
    out = a.copy()
    out[i, :4] = (p * a[i, :4] + q * b[j, :4]) / (p + q)
    out[i, 4] += b[j, 4]
    out = np.concatenate((out, b[~used]))
    # Averaging with zero halves the confidence of an unmatched box.
    out[:, 4] *= 0.5
    quality = np.full(len(out), 0.60)
    quality[i] = iou[chosen]
    return out, quality, i


def _support(x, size, matches):
    """Strongest distinct neighbour seen in both views, in original pixels."""
    gate = np.zeros(len(x))
    eligible = (size <= 10) & (x[:, 4] > EPS)
    peers = matches[(x[matches, 4] >= 0.15) & (size[matches] <= 10)]
    center = (x[:, :2].astype(float) + x[:, 2:4]) * 0.5
    i, j = np.nonzero(
        eligible[:, None]
        & (x[:, 5, None] == x[peers, 5])
        & (np.abs(center[:, 0, None] - center[peers, 0]) <= 10)
        & (np.abs(center[:, 1, None] - center[peers, 1]) <= 10)
    )
    j = peers[j]
    d = np.linalg.norm(center[i] - center[j], axis=1)
    low, high = np.minimum(size[i], size[j]), np.maximum(size[i], size[j])
    inter, union = _overlap(x[i], x[j])
    ok = (d >= 0.5 * low) & (d <= 10) & (high <= 2 * low) & (inter <= 0.25 * union)
    strength = np.clip((x[j, 4] - 0.15) / 0.35, 0, 1) * np.clip((10.0 - d) / 4, 0, 1)
    np.maximum.at(gate, i[ok], strength[ok])
    gate *= np.clip((0.85 - x[:, 4]) / 0.5, 0, 1)
    return 0.8 * gate


def _decay(x, vote):
    """A decayed box may neither lead a subsequent group nor be decayed twice."""
    out = x.copy()
    coords = x[:, :4].astype(float)
    area = (coords[:, 2:] - coords[:, :2]).prod(1)
    center = (coords[:, :2] + coords[:, 2:]) * 0.5
    i, j = np.nonzero(np.triu(_candidates(x, x), 1))
    inter, union = _overlap(x[i], x[j])
    d2 = ((center[i] - center[j]) ** 2).sum(1)
    close = (inter > 0.5 * union) & (d2 <= 0.0625 * np.minimum(area[i], area[j]))
    assigned = np.zeros(len(x), dtype=bool)
    voters = {}
    for u, v, overlap in zip(i[close], j[close], inter[close] / union[close]):
        if not assigned[u] and not assigned[v]:
            assigned[v] = True
            out[v, 4] = x[v, 4] * (1 - overlap)
            if vote:
                voters.setdefault(u, [u]).append(v)
    for lead, members in voters.items():
        p = x[members, 4].astype(float)
        out[lead, :4] = p @ x[members, :4] / p.sum()
    out = out[out[:, 4] > EPS]
    return out[np.argsort(-out[:, 4], kind="stable")]


def fuse(original, shifted, *, method="dadf", max_dets=1500):
    """Fuse one image. Each row is [x1, y1, x2, y2, confidence, category_id].

    Map both views to the same clipped image coordinates before calling.
    Returns a float32 array sorted by descending score. The top-K limit is
    applied before duplicate decay. Input arrays are never mutated.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")
    if type(max_dets) is not int or not 1 <= max_dets <= 1500:
        raise ValueError("max_dets must be an integer from 1 to 1500")
    a = _prepare(original)
    if method == "raw":
        return a[:max_dets]
    x, quality, matches = _match(a, _prepare(shifted))
    if method != "sdv":
        wh = x[:, 2:4].astype(float) - x[:, :2]
        size = np.maximum(1.0, np.sqrt(wh.prod(1)))
        factor = quality**0.65 * size / (size + 6.0)
        if method == "dadf":
            factor += (1.0 - factor) * _support(x, size, matches)
        p = x[:, 4].astype(float)
        x[:, 4] = np.where(p > EPS, EPS + (p - EPS) * factor, 0.0)
    x = x[x[:, 4] > EPS]
    keep = np.argsort(-x[:, 4], kind="stable")[:max_dets]
    return _decay(x[keep], vote=method == "sdv")
