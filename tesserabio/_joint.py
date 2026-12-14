"""Joint13 numerical kernels. Adapted from the locked research inference code."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.special import softmax


def edges(ids, xy):
    xy = np.asarray(xy, float)
    ids = np.asarray(ids)
    if (
        xy.shape != (len(ids), 2)
        or not len(ids)
        or not np.isfinite(xy).all()
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("nonfinite coordinates, empty field or repeated ID")
    n = len(ids)
    ix = np.full((n, 6), -1, np.int32)
    if n == 1:
        return ix
    t = cKDTree(xy)
    d, k = t.query(xy, k=min(n, 8))
    sel = k[:, 1:7].copy()
    ds = d[:, 1:7]
    sel[ds > 30] = -1
    ix[:, : sel.shape[1]] = sel
    tie = np.any(np.diff(d, axis=1) < 1e-9, axis=1) | (np.abs(ds - 30).min(1) < 1e-9)
    for i in np.flatnonzero(tie):
        a = np.array(t.query_ball_point(xy[i], 30 + 1e-9))
        a = a[a != i]
        dist = np.sum((xy[a] - xy[i]) ** 2, axis=1)
        j = a[np.lexsort((ids[a], dist))]
        j = j[((xy[j] - xy[i]) ** 2).sum(1) <= 900][:6]
        ix[i] = -1
        ix[i, : len(j)] = j
    return ix


def transform(x):
    if not np.isfinite(x).all():
        raise ValueError("NaN, inf or missing marker")
    return ((rankdata(x, method="average", axis=0) - 0.5) / len(x) * 2 - 1).astype("f4")


def agg(x, g):
    n = (g >= 0).sum(1)
    y = np.zeros_like(x)
    for k in g.T:
        ok = k >= 0
        y[ok] += x[k[ok]]
    return y / np.maximum(n, 1).reshape((len(n),) + (1,) * (x.ndim - 1))


ARMS = ("coupled", "private", "unit", "no20", "shuffle", "plain", "linear")
CENTRAL = ("coupled", "private")
SELF = ("plain", "unit", "linear")
NARROW = (0, 2, 4, 8)


def measured(x):
    x = np.asarray(x, dtype="f8")
    if (
        x.ndim != 2
        or x.shape[1] not in [4, 12]
        or not np.isfinite(x).all()
        or not len(x)
    ):
        raise ValueError("Expected 4 or 12 measured proteins")
    lo, md, hi, q95, q99 = np.percentile(x, [25, 50, 75, 95, 99.5], axis=0)

    def relative(gap):
        return 0.66 * np.arcsinh(
            np.clip((x - md) / np.where(gap > 0, gap, 1.0), -40, 40)
        )

    features = np.stack(
        [
            transform(x),
            relative(hi - lo),
            relative(q95 - md),
            relative(q99 - md),
            np.broadcast_to((hi - lo) / np.where(q99 > lo, q99 - lo, 1), x.shape),
        ],
        axis=1,
    ).astype("f4")
    if x.shape[1] == 4:
        z = np.zeros((len(x), 5, 12), "f4")
        z[:, :, NARROW] = features
        return z
    return features


def complete(z):
    p = (z[:, 0] + 1) * 0.5
    tail = np.clip(z[:, 3] / np.float32(0.58170656), 0, 1)
    q = p * p
    q *= q
    q *= q
    return np.concatenate(
        (z, (2 * q - 1)[:, None], tail[:, None], np.ones_like(z[:, :1])), axis=1
    ).reshape(len(z), 96)


def valid(arm, m):
    mask = np.zeros(12, "f4")
    if m == 4:
        mask[list(NARROW)] = 1.0
    elif m == 12:
        mask[:] = 1.0
    else:
        raise ValueError(m)
    if arm == "no20":
        mask[0] = 0
    return np.tile(mask, 16)


def choose_graph(g, rotation, arm):
    if arm in SELF:
        return np.full_like(g, -1)
    if arm == "shuffle":
        return np.where(g >= 0, rotation[g], -1)
    return g


def member(x, g, d, w, arm):
    linear = arm == "linear"
    if linear:
        logits = x @ w["linear.weight"].T + w["linear.bias"]
    else:
        h = np.maximum(0, x @ w["enc." + d + ".weight"].T + w["enc." + d + ".bias"])
        graph_h = g @ h if d == "0" else agg(h, g).astype("f4")
        mat = (
            w["common"] + w["left." + d] @ w["right." + d]
            if arm == "coupled"
            else w["private." + d]
        )
        h2 = np.maximum(0, np.column_stack((h, graph_h)) @ mat.T + w["bias." + d])
        logits = h2 @ w["head." + d + ".weight"].T + w["head." + d + ".bias"]
    return softmax(logits, axis=1)


def unpack(w):
    return [
        {k[2:]: x for k, x in w.items() if k.startswith(str(j) + "_")} for j in range(5)
    ]


def scores_p(z, g, rotation, w, arm, m):
    a = choose_graph(g, rotation, arm)
    v = complete(z)
    x = np.column_stack([v, agg(v, a).astype("f4")]) * valid(arm, m)
    return np.stack([member(x, a, "1", weights, arm)[:, :2] for weights in unpack(w)])


def forward(ids, x, g, w, arm):
    o = np.argsort(ids, kind="stable")
    r = o.copy()
    r[o] = np.roll(o, len(o) // 2)
    return scores_p(measured(x), g, r, w, arm, x.shape[1])


def scores_r(x, g, w, arm):
    if arm not in CENTRAL or x.shape[1] != 381:
        raise ValueError("RNA access")
    v = (x - w["mean"]) / w["scale"]
    a = np.column_stack([v, g @ v])
    return np.stack([member(a, g, "0", weights, arm) for weights in unpack(w)])
