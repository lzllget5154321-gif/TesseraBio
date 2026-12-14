"""Physical-space decoders from the microscopy workbench."""

import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed

PITCH = (1.0, 0.295, 0.295)
CONN = nd.generate_binary_structure(3, 1)


def compact(y, minimum):
    n = np.bincount(y.ravel())
    keep = n >= minimum
    keep[0] = False
    if int(keep.sum()) >= 65535:
        raise ValueError("too many objects")
    rel = np.cumsum(keep, dtype=np.uint16)
    rel[~keep] = 0
    return rel[y]


def classic(x, sp):
    from skimage import filters, morphology

    a = nd.gaussian_filter(x.astype("f4"), 0.46 / np.asarray(sp))
    if np.ptp(a) == 0:
        raise ValueError("核通道对比度不足")
    h = filters.threshold_otsu(a)
    mask = nd.binary_fill_holes(a > h)
    del a
    dist = nd.distance_transform_edt(mask, sampling=sp)
    peak = (
        morphology.h_maxima(nd.gaussian_filter(dist, 0.42 / np.asarray(sp)), 0.85)
        & mask
    )
    ids, N = nd.label(peak)
    del peak
    lab = watershed(-dist, ids, mask=mask)
    return compact(lab, 18 / np.prod(sp)), float(h)


def slices(shape, step):
    for a in range(0, shape[0], step[0]):
        for b in range(0, shape[1], step[1]):
            for c in range(0, shape[2], step[2]):
                lo = (a, b, c)
                hi = tuple(min(n, start + t) for start, t, n in zip(lo, step, shape))
                yield lo, hi


def scan(x, mode, net, step=(24, 128, 128)):
    # Common lattice: tile origin, halo, and strides multiples of four. Replicate outer image edges only.
    h = (24 if mode == "local3d" else 4, 24, 24)
    if any(t % 4 for t in step):
        raise ValueError("stride")
    size = x.shape
    prob = np.empty(size, "f4")
    prox = np.empty(size, "f4")
    for lo, hi in slices(size, step):
        n = tuple(b - a for a, b in zip(lo, hi))
        dims = tuple(((i + 3) // 4) * 4 for i in n)
        indices = [
            np.clip(np.arange(a - b, a + b + c), 0, k - 1)
            for a, b, c, k in zip(lo, h, dims, size)
        ]
        tile = x[np.ix_(*indices)]
        y = net(tile, mode, h[0])
        dest = tuple(slice(a, b) for a, b in zip(lo, hi))
        if y.shape != (dims[0], 2, dims[1] + 2 * h[1], dims[2] + 2 * h[2]):
            raise ValueError("wrong shape")
        for channel, ans in [(0, prob), (1, prox)]:
            ans[dest] = y[: n[0], channel, 24 : 24 + n[1], 24 : 24 + n[2]]
    return prob, prox


def divide(raw, barrier):
    from skimage.segmentation import watershed

    pitch = np.array(PITCH)
    support = (
        nd.gaussian_filter(raw.astype("f4") / 255.0, 1.0 / pitch, mode="nearest")
        >= 0.06
    )
    mask = support & ~barrier
    d = np.empty(mask.shape, "f4")
    for i in range(0, len(d), 6):
        a = max(0, i - 9)
        u = mask[a : i + 15]
        # distance to a zero, treating the sample boundary as closed for seeding only
        q = nd.distance_transform_edt(np.pad(u, 1), sampling=pitch)
        d[i : i + 6] = np.minimum(
            8.0, q[1 + i - a : 1 + i - a + min(6, len(d) - i), 1:-1, 1:-1]
        )
        del q
    del mask
    smooth = nd.gaussian_filter(d, 0.58 / pitch, mode="nearest")
    del d
    reg = (
        (nd.maximum_filter(smooth, size=(5, 15, 15)) == smooth)
        & (smooth >= 1.1)
        & ~barrier
        & support
    )
    k, n = nd.label(reg, structure=CONN)
    del reg
    if n >= 65534:
        raise ValueError("too many watershed peaks")
    smooth *= -1.0
    smooth[barrier] = 1.0
    labels = (
        watershed(smooth, k, connectivity=CONN, mask=support).astype("u2")
        if n
        else np.zeros(support.shape, "u2")
    )
    if np.any(labels[~support]):
        raise ValueError("outside signal")
    return labels, dict(
        markers=int(n),
        support=int(support.sum()),
        unseeded=int(np.count_nonzero(support & (labels == 0))),
        assigned=int(np.count_nonzero(labels)),
        outside=int((~support).sum()),
    )
