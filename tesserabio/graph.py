"""Numerical interface for the two heads of the trained Joint13 model.

All coordinates are in micrometres. The calling code is responsible for selecting
one optical field (protein) or genuinely registered sections (RNA).
"""

from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import _joint

BASE = Path(__file__).resolve().parent
SCHEMA = json.loads((BASE / "schema.json").read_text("utf-8"))
PROTEIN = {4: ["CD20", "CD68", "CD8", "panCK"], 12: SCHEMA["columns_12"]}


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified(name):
    expected = SCHEMA["sha256"][name]
    path = (
        BASE / ("assets" if name in {"cells3d.npz", "embryo.npz"} else "weights") / name
    )
    if sha256(path) != expected:
        raise ValueError(f"Asset verification failed: {name}")
    return path


def weights(arm):
    if arm not in ("coupled", "private"):
        raise ValueError("arm must be coupled or private")
    with np.load(verified(arm + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _check_ids(ids):
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "ui"
        or not len(ids)
        or ids.min() < 0
        or ids.max() > 2**53 - 1
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Use unique, increasing, nonnegative integer cell IDs.")
    return ids.astype("i8")


def _check_coords(x, shape):
    x = np.asarray(x, dtype="f8")
    if x.shape != shape or not np.isfinite(x).all() or np.abs(x).max() > 1e6:
        raise ValueError("Invalid local physical coordinates.")
    return x


def protein(ids, xy, values, columns, arm="coupled"):
    """Score one field using matched channels in strict order. No inference of missing stains."""
    ids = _check_ids(ids)
    n, m = len(ids), len(columns)
    if not 10 <= n <= 50000 or list(columns) != PROTEIN.get(m):
        raise ValueError(
            "Expected a single 10–50000 cell field using the exact 4- or 12-marker panel."
        )
    xy = _check_coords(xy, (n, 2))
    x = np.asarray(values, dtype="f8")
    if x.shape != (n, m) or not np.isfinite(x).all() or np.abs(x).max() > 1e10:
        raise ValueError("Missing, non-finite or out-of-range marker.")
    if (np.ptp(x[:, [0, 3 if m == 4 else 8]], axis=0) == 0).any():
        raise ValueError("CD20 and the epithelial channel must both vary.")
    g = _joint.edges(ids, xy)
    valid = g >= 0
    degree = valid.sum(1)
    seeds = _joint.forward(ids, x, g, weights(arm), arm)
    b, tumor = seeds.mean(0, dtype="f8").astype("f4").astype("f8").T
    c = SCHEMA["thresholds"][str(m)][arm]
    is_b = b >= c["joint_B"]
    anchor = (tumor >= c["joint_T"]) & ~is_b
    hit = (is_b[g] & valid).sum(1)
    comp = ((b >= c["mae_B"])[g] & valid).sum(1)
    return dict(
        id=ids,
        xy=xy,
        g=g,
        degree=degree,
        probB=b,
        probT=tumor,
        sdB=seeds[:, :, 0].std(0, dtype="f8"),
        sdT=seeds[:, :, 1].std(0, dtype="f8"),
        calledB=is_b,
        calledT=anchor,
        composedB=b >= c["mae_B"],
        event=np.where(degree, anchor & (hit > 0), np.nan),
        frac=np.where(degree, hit / degree.clip(1), np.nan),
        composition=np.where(degree, comp / degree.clip(1), np.nan),
    )


def _links(xyz):
    tree = cKDTree(xyz)
    deg = tree.query_ball_point(xyz, 30.0, return_length=True) - 1
    if deg.sum() > 9000000 or deg.max() > 6000:
        raise ValueError(
            "Graph density exceeds the local inference budget. Check units."
        )
    ptr = np.r_[0, np.cumsum(deg)].astype("i4")
    idx = np.empty(ptr[-1], "i4")
    for start in range(0, len(xyz), 512):
        rows = tree.query_ball_point(xyz[start : start + 512], 30.0, return_sorted=True)
        for i, row in enumerate(rows, start):
            idx[ptr[i] : ptr[i + 1]] = [j for j in row if i != j]
    data = np.repeat(1.0 / np.maximum(1, deg).astype("f4"), deg)
    return sparse.csr_matrix((data, idx, ptr), shape=(len(xyz), len(xyz)))


def rna(ids, xyz, sections, counts, genes, arm="coupled"):
    """Infer nodes within each section. Aggregate predictions over a separate 3D radius graph."""
    ids = _check_ids(ids)
    n = len(ids)
    if n > 30000 or list(genes) != SCHEMA["genes"]:
        raise ValueError(
            "Use the exact 381-gene order, up to 30000 cells per registered region."
        )
    xyz = _check_coords(xyz, (n, 3))
    sec = np.asarray(sections)
    if sec.shape != (n,) or sec.dtype.kind not in "iu" or len(np.unique(sec)) > 256:
        raise ValueError("Expected integer section indices, at most 256 sections.")
    levels = []
    for key in np.unique(sec):
        z = xyz[sec == key, 2]
        if np.ptp(z) > 1e-7:
            raise ValueError("A section must have one physical Z coordinate.")
        levels.append(z[0])
    if len(set(levels)) != len(levels):
        raise ValueError("Separate sections need distinct Z values in a common frame.")
    x = sparse.csr_matrix(counts, dtype="f4", copy=True)
    x.sum_duplicates()
    if (
        x.shape != (n, 381)
        or not np.isfinite(x.data).all()
        or (x.data < 0).any()
        or (x.data > 1e7).any()
        or (x.data != np.floor(x.data)).any()
    ):
        raise ValueError("Expected a nonnegative integer count matrix.")
    x.data *= np.repeat(
        (1.0e4 / np.maximum(x.sum(1).A1, 1)).astype("f4"), np.diff(x.indptr)
    )
    np.log1p(x.data, out=x.data)
    z = np.empty((5, n, 9), dtype="f4")
    w = weights(arm)
    for key in np.unique(sec):
        ix = np.flatnonzero(sec == key)
        z[:, ix] = _joint.scores_r(x[ix].toarray(), _links(xyz[ix]), w, arm)
    node = z.mean(0, dtype="f8").astype("f4")
    links = _links(xyz)
    deg = np.diff(links.indptr)
    comp = np.full(node.shape, np.nan, "f4")
    for start in range(0, n, 1024):
        use = np.flatnonzero(deg[start : start + 1024]) + start
        if len(use):
            p = links.indptr
            i, j = p[use[0]], p[use[-1] + 1]
            comp[use] = (
                np.add.reduceat(
                    node[links.indices[i:j]], p[use] - i, axis=0, dtype="f8"
                )
                / deg[use, None]
            )
    return dict(
        id=ids,
        xyz=xyz,
        section=sec,
        node=node,
        spread=z.std(0, dtype="f8").astype("f4"),
        composition=comp,
        degree=deg,
        ptr=links.indptr,
        idx=links.indices,
    )
