"""Local, calibrated ZYX volumes. These routines do not infer an unobserved channel."""

import numpy as np
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from . import _decode
from .graph import SCHEMA, verified


def example(name):
    if name not in ("cells3d", "embryo"):
        raise ValueError("Expected cells3d or embryo")
    with np.load(verified(name + ".npz"), allow_pickle=False) as data:
        return data["image"], tuple(SCHEMA[name]["spacing_zyx_um"])


def _spacing(sp):
    sp = np.asarray(sp, float)
    if (
        sp.shape != (3,)
        or not np.isfinite(sp).all()
        or np.min(sp) < 0.01
        or np.max(sp) > 100
    ):
        raise ValueError("Supply measured Z, Y, X spacing in micrometres.")
    return sp


def nuclei(stack, spacing):
    """Classical Otsu/watershed on a measured nuclear stain."""
    sp = _spacing(spacing)
    data = np.asarray(stack)
    if (
        data.ndim != 3
        or data.dtype not in (np.uint16, np.uint8)
        or min(data.shape) < 3
        or data.size > 7000000
    ):
        raise ValueError(
            "Use one ZYX nuclear channel, uint16 or uint8, up to 7 M voxels."
        )
    return _decode.classic(data, sp)


def membrane(stack, spacing):
    """Five-seed local 3D ONNX ensemble for the mouse light-sheet protocol."""
    import onnxruntime as ort

    sp = _spacing(spacing)
    x = np.asarray(stack)
    if not np.allclose(sp, _decode.PITCH, rtol=1e-6, atol=1e-8):
        raise ValueError(
            "Only the mouse embryo protocol (1, 0.295, 0.295) µm is supported."
        )
    if x.ndim != 3 or x.dtype != np.uint8 or min(x.shape) < 16 or x.size > 12000000:
        raise ValueError(
            "Use a uint8 ZYX volume, with 16 or more voxels per axis and up to 12 M voxels."
        )
    if np.ptp(x) == 0:
        raise ValueError("Insufficient contrast.")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    opt.enable_mem_pattern = False
    nets = [
        ort.InferenceSession(
            str(verified(f"local3d_{i}.onnx")),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        for i in range(5)
    ]

    def forward(tile, mode, halo):
        x = tile.astype("f4")[None, None] / 255.0
        score = None
        for net in nets:
            result = net.run(None, {"input": x})[0][0, :, halo:-halo].transpose(
                1, 0, 2, 3
            )
            if score is None:
                score = np.zeros(result.shape, "f4")
            score += result * 0.2
        return score

    score, _ = _decode.scan(x, "local3d", forward)
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1.00001:
        raise ValueError("Invalid interface response.")
    barrier = score.astype("f8") >= SCHEMA["membrane_threshold"]
    result, stats = _decode.divide(x, barrier)
    labels = result.astype("u4")
    labels[labels >= 255] += 1
    return labels, score, stats


def objects(labels, spacing):
    sp = _spacing(spacing)
    out = []
    counts = np.bincount(labels.ravel())
    for i, bounds in enumerate(nd.find_objects(labels), 1):
        if bounds is None:
            continue
        edge = any(sl.start == 0 or sl.stop == n for sl, n in zip(bounds, labels.shape))
        out.append(
            dict(
                instance=i,
                voxels=int(counts[i]),
                volume_um3=float(counts[i] * sp.prod()),
                touches_edge=edge,
            )
        )
    return out


def surface(image, labels, obj, spacing):
    """Export only observed, closed interior candidates. Coordinates start at voxel centres."""
    data = np.asarray(image)
    if data.ndim == 3:
        data = data[:, None]
    if (
        data.ndim != 4
        or data[:, 0].shape != labels.shape
        or obj < 1
        or not (labels == obj).any()
        or not np.isfinite(data).all()
    ):
        raise ValueError("Select an existing candidate in the same observed volume.")
    sp = _spacing(spacing)
    ix = nd.find_objects((labels == obj).astype("u1"), max_label=1)[0]
    if any(sl.start == 0 or sl.stop == n for sl, n in zip(ix, labels.shape)):
        raise ValueError("Candidate touches a crop boundary. Closed surface withheld.")
    window = tuple(slice(q.start - 1, q.stop + 1) for q in ix)
    coords, faces, _, _ = marching_cubes(
        (labels[window] == obj).astype("f4"), 0.5, allow_degenerate=False
    )
    zyx = coords + np.array([q.start for q in window])
    intensity = np.stack(
        [
            nd.map_coordinates(ch, zyx.T, output="f4", order=1)
            for ch in data.transpose(1, 0, 2, 3)
        ],
        axis=1,
    )
    return dict(
        xyz_um=(zyx * sp)[:, ::-1].copy(),
        faces=faces,
        zyx_float=zyx,
        intensity=intensity,
        spacing_zyx_um=sp,
    )
