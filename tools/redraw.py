"""Redraw all thirteen statistical plates and four real-microscopy plates.

Run from the source tree with the optional plotting dependencies. No remote data.
"""

from pathlib import Path
from functools import lru_cache
import argparse
import sys
import json
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap as LC, to_rgb, Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter
import matplotlib.patheffects as pe
from skimage.measure import marching_cubes
from scipy import ndimage as ndi

import math
from numba import njit
from matplotlib import font_manager

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
RESULTS = BASE / "results"
DETAILS = json.loads((RESULTS / "plot_details.json").read_text(encoding="utf8"))


def data(i, suffix="data"):
    return pd.read_csv(RESULTS / f"F{i:02d}_{suffix}.csv", encoding="utf-8-sig")


@lru_cache(maxsize=2)
def ex(key):
    from tesserabio import volume

    name = {"CLASSIC": "cells3d", "MEM3D": "embryo"}[key]
    im, sp = volume.example(name)
    if name == "cells3d":
        lab = volume.nuclei(im[:, 1], sp)[0]
    else:
        lab = volume.membrane(im, sp)[0]
        im = im[:, None]
    obj = pd.DataFrame(volume.objects(lab, sp)).rename(
        columns={"touches_edge": "boundary"}
    )
    return {"image": im, "labels": lab, "spacing": sp, "objects": obj}


def choose_font(options):
    for s in options:
        try:
            font_manager.findfont(s, fallback_to_default=False)
            return s
        except ValueError:
            pass
    raise SystemExit("Install a Chinese font, for example Noto Sans CJK SC.")


T = choose_font(
    [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK JP",
    ]
)
latin = choose_font(["Arial", "Liberation Sans", "DejaVu Sans"])
K0 = "#1a2730"
slate = "#4f626c"
steel = "#8c9ca6"
ll = "#dce4e7"
light = "#ebeff0"
blue = "#24639f"
cyan = "#00bbca"
red = "#c04c36"
orange = "#e78a2e"
gold = "#fccb57"
teal = "#008578"
purple = "#7458a0"
pink = "#c24986"
bg = "#060b10"
sky = "#70def6"
rose = "#fa79bb"
mint = "#60e9be"
wht = "#ffffff"
plt.rcParams.update(
    {
        "font.family": [latin, T],
        "font.size": 8.5,
        "axes.labelsize": 8.6,
        "axes.titlesize": 9.5,
        "axes.titlepad": 5,
        "axes.titleweight": "normal",
        "font.weight": "normal",
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": slate,
        "axes.linewidth": 0.65,
        "xtick.color": K0,
        "ytick.color": K0,
        "ytick.major.size": 2.7,
        "xtick.major.size": 2.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "text.color": K0,
        "axes.labelcolor": K0,
        "legend.fontsize": 7.7,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "image.interpolation": "nearest",
        "axes.axisbelow": True,
        "pdf.compression": 7,
        "savefig.dpi": 360,
    }
)
hot = LC.from_list("flame", ["#080c18", "#4a2368", "#b83469", "#f68048", "#ffec96"])
ice = LC.from_list("cyan", ["#060b12", "#0c3e68", "#108da8", "#64dcca", "#edffc7"])
div = LC.from_list("d", [blue, "#81b6d6", "#f8f9f5", "#e79974", "#a93228"])
seq = LC.from_list("seq", ["#f1f7f7", "#94d4c5", "#2b9889", "#174367"])
colors = [blue, red, teal, purple, orange, pink]
chrom = [
    "#5fdbe5",
    "#f6b457",
    "#b3c2fa",
    "#ec82ac",
    "#72dfac",
    "#b996e8",
    "#86b8ec",
    "#ec856a",
    "#bacd81",
    "#77c9c2",
]


def txt(x):
    return str(x).replace("−", "-")


def norm(im, q=(1, 99.8), window=None):
    a, b = np.percentile(im, q) if window is None else window
    return np.clip((im.astype("f4") - a) / (max(1e-8, b - a)), 0.0, 1.0)


def rgb(z, color):
    return z[..., None] * np.asarray(to_rgb(color), "f4")


def mix(*z):
    return np.minimum(1.0, sum(z))


def fig(h=5.4, w=7.3):
    return plt.figure(figsize=(w, h), facecolor="white")


def grid(
    f, n, m, ws=0.12, hs=0.22, left=0.057, right=0.98, top=0.93, bottom=0.05, **kw
):
    return f.add_gridspec(
        n, m, wspace=ws, hspace=hs, left=left, right=right, top=top, bottom=bottom, **kw
    )


def label(a, s, x=-0.105, y=1.022, c=K0):
    return a.text(
        x,
        y,
        s,
        transform=a.transAxes,
        fontsize=12.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=c,
        clip_on=False,
        zorder=15,
    )


def title(a, s, size=9.25, loc="center", pad=5):
    a.set_title(s, fontsize=size, pad=pad, loc=loc)


def show(a, z, name="", letter="", lx=-0.092, **kw):
    a.imshow(z, cmap="gray" if z.ndim == 2 else None, **kw)
    a.set_axis_off()
    if name:
        title(a, name)
    if letter:
        label(a, letter, x=lx)
    return a


def box(a, x, y, s, h=None, col=gold, lw=0.92):
    a.add_patch(
        Rectangle(
            (x - 0.5, y - 0.5),
            s,
            s if h is None else h,
            fc="none",
            ec=col,
            lw=lw,
            zorder=8,
        )
    )


def border(a, c=gold):
    a.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            fc="none",
            ec=c,
            transform=a.transAxes,
            clip_on=False,
            zorder=10,
            lw=1,
        )
    )


def stamp(a, s, x=0.035, y=0.955, c=wht, fs=8, ha="left"):
    a.text(
        x,
        y,
        s,
        fontsize=fs,
        color=c,
        transform=a.transAxes,
        ha=ha,
        va="top",
        path_effects=[pe.withStroke(linewidth=1.6, foreground="#020406b5")],
        zorder=12,
    )


def bar(a, span, n, unit="µm", c=wht, x=0.94, y=0.068, fs=7.0, shade=True):
    L = n / span
    assert 0.005 < L < 0.84, (span, n)
    path = [pe.withStroke(linewidth=2.9, foreground="#00000080")] if shade else []
    a.plot(
        [x - L, x],
        [y, y],
        lw=1.95,
        transform=a.transAxes,
        c=c,
        solid_capstyle="butt",
        zorder=15,
        path_effects=path,
    )
    a.text(
        x,
        y + 0.024,
        f"{n:g} {unit}",
        fontsize=fs,
        color=c,
        ha="right",
        va="bottom",
        transform=a.transAxes,
        zorder=15,
        path_effects=[pe.withStroke(linewidth=1.55, foreground="#000000ab")]
        if shade
        else [],
    )


def key(a, items, x=0.035, y=0.955, fs=7.5, gap=0.082):
    for i, (s, c) in enumerate(items):
        stamp(a, s, x, y - i * gap, c, fs)


def cbar(
    f,
    a,
    cm,
    v0,
    v1,
    name="",
    ticks=None,
    ori="vertical",
    pad=0.025,
    shrink=0.85,
    aspect=21,
    ext="neither",
    cax=None,
):
    cb = f.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(v0, v1), cmap=cm),
        ax=a,
        cax=cax,
        ticks=ticks,
        orientation=ori,
        pad=pad,
        shrink=shrink,
        aspect=aspect,
        extend=ext,
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7.2, pad=2)
    if name:
        cb.set_label(name, fontsize=8)
    return cb


def lines(a, labels, col, linewidth=0.55):
    for j in np.unique(labels):
        if j > 0:
            a.contour(
                labels == j,
                levels=[0.5],
                colors=[col],
                linewidths=linewidth,
                alpha=0.96,
            )


def legend(a, items, n=None, pos="upper right", where=None, sz=7.6, ms=5.1, **kw):
    h = [
        Line2D(
            [],
            [],
            ls="none",
            marker=m[2] if len(m) > 2 else "o",
            color=m[1],
            ms=ms,
            label=m[0],
            mew=0,
        )
        for m in items
    ]
    return a.legend(
        handles=h,
        ncol=n or len(items),
        loc=pos,
        bbox_to_anchor=where,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=1.15,
        fontsize=sz,
        borderaxespad=0,
        **kw,
    )


def faint(a, axis="y"):
    a.grid(axis=axis, color=ll, lw=0.45, zorder=-5)


def barline(f, t, c, loc):
    f.text(*loc, t, color=c, ha="center")


def finish(f, num):
    prefix = DEST / f"F{num:02d}"
    dpi = 390 if num <= 13 else 435
    f.savefig(
        prefix.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.10,
        pil_kwargs={"optimize": False},
    )
    if PDF:
        f.savefig(
            prefix.with_suffix(".pdf"),
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.10,
            metadata={"Author": "TesseraBio", "CreationDate": None, "ModDate": None},
        )
    plt.close(f)
    print(prefix, flush=True)


# Orthographic rasterization. Accumulate each vertex in physical space, z-buffer, Lambert term.
@njit(cache=False)
def draw_tri(v, f, col, out, depth):
    s = depth.shape[0]
    for a, b, c in f:
        x, y, z = v[a]
        dx, dy, dz = v[b] - v[a]
        ex, ey, ez = v[c] - v[a]
        den = dx * ey - dy * ex
        if abs(den) < 1e-10:
            continue
        for yy in range(
            max(0, math.ceil(y + min(0.0, dy, ey))),
            min(s, math.floor(y + max(0.0, dy, ey)) + 1),
        ):
            for xx in range(
                max(0, math.ceil(x + min(0.0, dx, ex))),
                min(s, math.floor(x + max(0.0, dx, ex)) + 1),
            ):
                u = ((xx - x) * ey - (yy - y) * ex) / den
                w = ((yy - y) * dx - (xx - x) * dy) / den
                if u < -1e-7 or w < -1e-7 or u + w > 1.0000001:
                    continue
                d = z + u * dz + w * ez
                if d > depth[yy, xx]:
                    depth[yy, xx] = d
                    for k in range(3):
                        out[yy, xx, k] = (
                            col[a, k] * (1 - u - w) + col[b, k] * u + col[c, k] * w
                        )


def normals(v, f):
    u = np.zeros(v.shape)
    q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(u, f[:, k], q)
    if np.sum((v - v.mean(0)) * u) < 0:
        u = -u
    for j in range(3):
        t = u[f].sum(1)
        u1 = u * 3
        for k in range(3):
            np.add.at(u1, f[:, k], t)
        u = u1 / np.maximum(np.linalg.norm(u1, axis=1)[:, None], 1e-9)
    return u


def render(mesh, angles, span, center, N=1030, background=bg, light=True):
    x, y = np.deg2rad(angles)
    r = np.array(
        [[1, 0, 0], [0, np.cos(y), -np.sin(y)], [0, np.sin(y), np.cos(y)]]
    ) @ np.array([[np.cos(x), 0, -np.sin(x)], [0, 1, 0], [np.sin(x), 0, np.cos(x)]])
    out = np.broadcast_to(np.array(to_rgb(background), "f4"), (N, N, 3)).copy()
    depth = np.full((N, N), -np.inf)
    for v, f, color, no in mesh:
        v = (v - center) @ r.T * N / span + (N - 1) * 0.5
        co = np.broadcast_to(
            np.array(to_rgb(color) if isinstance(color, str) else color), v.shape
        )
        if light:
            n = no @ r.T
            bright = np.clip(n @ np.array([-0.38, -0.48, 0.79]), 0, 1)
            co = np.minimum(
                1,
                co * (0.48 + 0.51 * bright + 0.07 * n[:, 2].clip(0))[:, None]
                + 0.115
                * np.maximum(0, n @ np.array([-0.2, -0.24, 0.949]))[:, None] ** 17,
            )
        draw_tri(v, f, co, out, depth)
    return (out.clip(0, 1) * 255 + 0.5).astype("u1")


def meshes(labels, spacing, ids, cols):
    objs = ndi.find_objects(labels)
    result = []
    for i, color in zip(ids, cols):
        sl = objs[int(i) - 1]
        q = labels[sl] == i
        v, f, *_ = marching_cubes(
            np.pad(q, 1).astype("f4"),
            level=0.5,
            spacing=spacing,
            allow_degenerate=False,
        )
        v = (v + (np.array([s.start for s in sl]) - 1) * spacing)[:, ::-1].copy()
        result.append((v, f, color, normals(v, f)))
    return result


def faceimg(a, m, ang, width, center, barlen, name, letter, size=945):
    out = render(m, ang, width, center, N=size)
    show(a, out, name, letter)
    bar(a, width, barlen)
    return a


def f01():
    t = ex("CLASSIC")
    im = t["image"]
    labels = t["labels"]
    m, n = im[33]
    assert (m[73, 112], n[73, 112], labels[33, 73, 112]) == (1361, 7635, 6)
    f = fig(5.12)
    g = grid(f, 2, 3, ws=0.085, hs=0.18, left=0.036, right=0.99, bottom=0.03, top=0.94)
    redch = "#ff65aa"
    cyanch = "#3be8ed"
    wins = [[957, 13840], [3462, 30017]]
    a = norm(m, window=wins[0])
    b = norm(n, window=wins[1])
    y, x, h = 26, 65, 94
    sl = np.s_[y : y + h, x : x + h]
    combo = mix(rgb(a, cyanch), rgb(b, redch))
    for j, (img, name) in enumerate(
        [
            (a, "膜通道"),
            (b, "核通道"),
            (combo, "双通道叠加"),
            (combo[sl], "同一区域放大"),
            (b[sl], "核候选轮廓"),
            (combo[sl], "原始体素回查"),
        ]
    ):
        ax = show(f.add_subplot(g[j // 3, j % 3]), img, name, "abcdef"[j], lx=-0.07)
        if j == 2:
            box(ax, x, y, h)
            key(ax, [("膜", cyanch), ("核", redch)], fs=8)
        if j == 3:
            border(ax)
        if j == 4:
            lines(ax, labels[33][sl], sky, 0.64)
            ax.contour(labels[33][sl] == 6, levels=[0.5], colors=[gold], linewidths=0.9)
            stamp(ax, "6", 0.52, 0.415, gold, 10.5)
        if j == 5:
            ax.plot(112 - x, 73 - y, marker="o", mec=gold, mfc="none", mew=0.9, ms=7.1)
            ax.annotate(
                "P",
                (112 - x + 1.7, 73 - y - 1.7),
                (65, 27),
                color=gold,
                weight="bold",
                path_effects=[pe.withStroke(linewidth=1.65, foreground="#111827")],
                arrowprops=dict(arrowstyle="-", color=gold, lw=0.7),
            )
        if j == 0:
            stamp(ax, "z = 33")
        bar(ax, (256 if j < 3 else h) * 0.26, 10 if j < 3 else 5)
    finish(f, 1)


def f02():
    t = ex("CLASSIC")
    im = t["image"]
    labels = t["labels"]
    from tesserabio.volume import surface

    s = surface(im, labels, 6, t["spacing"])
    v = s["xyz_um"]
    tri = s["faces"].astype("i4")
    val = s["intensity"]
    n = normals(v, tri)
    assert (
        v.shape == (8652, 3)
        and tri.shape == (17300, 3)
        and np.max(np.abs(v[:, ::-1] - s["zyx_float"] * [0.29, 0.26, 0.26])) < 1e-5
    )
    for j in range(2):
        orig = ndi.map_coordinates(im[:, j].astype(float), s["zyx_float"].T, order=1)
        assert np.max(np.abs(val[:, j] - orig)) < 0.16, (
            orig[:3],
            val[:3, j],
            np.max(np.abs(val[:, j] - orig)),
        )
    f = fig(5.63)
    g = grid(f, 2, 3, ws=0.085, hs=0.19, left=0.038, right=0.99, bottom=0.127, top=0.93)
    center = (v.max(0) + v.min(0)) / 2.0
    scale = [(1000, 8200), (5500, 15500)]
    for j in range(6):
        col = (
            "#cbdde5"
            if j % 3 == 0
            else [ice, hot][j % 3 - 1](
                norm(val[:, j % 3 - 1], window=scale[j % 3 - 1])
            )[:, :3]
        )
        a = faceimg(
            f.add_subplot(g[j // 3, j % 3]),
            [(v, tri, col, n)],
            [(0, 0), (121, -26)][j // 3],
            16.9,
            center,
            3,
            [
                "核候选 6",
                "膜信号采样",
                "核信号采样",
                "旋转视角",
                "膜信号采样",
                "核信号采样",
            ][j],
            "abcdef"[j],
        )
        if j % 3 == 0:
            stamp(a, "XY" if j == 0 else "121° / −26°", fs=7.4)
        if j >= 4:
            p = a.get_position()
            cb = f.add_axes([p.x0 + 0.009, 0.075, p.width - 0.018, 0.014])
            lo, hi = scale[j % 3 - 1]
            cbar(
                f,
                None,
                [ice, hot][j % 3 - 1],
                lo,
                hi,
                "原始灰度",
                [lo, (lo + hi) // 2, hi],
                "horizontal",
                cax=cb,
                ext="both",
            )
    assert int((labels == 6).sum()) == 37656
    finish(f, 2)


def f10():
    d = ex("MEM3D")
    q = d["image"][:, 0]
    labels = d["labels"]
    step = [1.0, 0.295, 0.295]
    t = ex("MEM3D")["objects"]
    good = t.loc[t.boundary == 0, "instance"].to_numpy()
    assert len(good) == 21 and int(labels.max()) == 96
    cols = [chrom[(int(i) * 7) % len(chrom)] for i in good]
    ms = meshes(labels, step, good, cols)
    f = fig(5.71)
    g = grid(
        f,
        2,
        3,
        ws=0.13,
        hs=0.185,
        left=0.052,
        right=0.987,
        bottom=0.05,
        top=0.932,
        width_ratios=[1, 1, 1.22],
    )
    for k, z in enumerate((24, 40)):
        for j in range(2):
            a = show(
                f.add_subplot(g[k, j]),
                norm(q[z], window=[4, 255]) * (1 if j == 0 else 0.65),
                "膜荧光" if j == 0 else "分区边界",
                "abde"[k * 2 + j],
            )
            stamp(a, f"z = {z}")
            if j:
                lines(a, labels[z], sky, 0.38)
                for i, c in zip(good, cols):
                    if (labels[z] == i).any():
                        a.contourf(
                            labels[z] == i, levels=[0.5, 1.1], colors=[c], alpha=0.48
                        )
            bar(a, 128 * 0.295, 8)
    # Render the non-square ZY slab at physical scale.
    ax = f.add_subplot(g[:, 2])
    img = render(ms, (0, 84), 76, [18.88, 18.88, 35.5], N=1710)
    out = img[:, 375:1335]
    show(ax, out, "未触边的细胞候选", "c", lx=-0.08)
    bar(ax, 76 * 960 / 1710, 10)
    finish(f, 10)


blocks = ["10–12", "13–16", "25–27"]
rs = [15, 30, 60]


def spectrum(ch, norm=False):
    return LC.from_list("custom", ch)


def zero(a, vertical=False):
    (a.axvline if vertical else a.axhline)(
        0, ls=(0, (3.0, 2)), lw=0.78, color=slate, zorder=1
    )


def compact(a, yi=True):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    if yi:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=5)


def strip(a, y, g, s, c, sz=15):
    a.scatter(g, y, s=sz, color=c, alpha=0.85, lw=0.45, ec=wht, zorder=4)


def f14():
    t = data(14)
    r = t[t.fit_points_per_section == 20000].copy()
    k = ["affine", "demons", "flow4", "stalign"]
    assert len(r) == 28
    r = r[r.method.isin(k)].sort_values(["source", "method"])
    names = ["仿射", "Demons", "Flow4", "STalign"]
    cc = [slate, teal, purple, red]
    raw = r.query('method=="affine"').raw_chamfer_um.to_numpy()
    keys = [f"{x.source}→{x.target}" for x in r.query('method=="affine"').itertuples()]
    assert len(keys) == 7 and r.heldout_n_source.eq(500).all()
    f = fig(4.07)
    g = grid(
        f,
        1,
        2,
        ws=0.255,
        hs=0.19,
        left=0.089,
        right=0.965,
        top=0.79,
        bottom=0.142,
        width_ratios=[1.16, 1],
    )
    for h, (col, lbl) in enumerate(
        [
            ("mapped_chamfer_um", "双向最近邻距离 (µm)"),
            ("roundtrip_p95_um", "往返距离 P95 (µm，对数刻度)"),
        ]
    ):
        a = f.add_subplot(g[0, h])

        y = np.arange(7)
        v0 = []
        for j, m in enumerate(k):
            v = r.loc[r.method == m, col].to_numpy()
            v0.append(v)
            a.scatter(
                v,
                y + (j - 1.5) * 0.186,
                s=18,
                marker=["s", "o", "^", "D"][j],
                c=cc[j],
                lw=0.4,
                ec=wht,
                zorder=4,
            )
        if h == 0:
            a.scatter(raw, y, s=22, marker="o", ec=steel, fc="none", lw=0.8, zorder=2)
            v0.append(raw)
            a.set(xlim=(40, 238), xticks=[50, 100, 150, 200])
        else:
            a.set_xscale("log")
            a.set(
                xlim=(6, 6600),
                xticks=[10, 30, 100, 300, 1000, 3000],
                xticklabels=["10", "30", "100", "300", "1000", "3000"],
            )
        for z in range(0, 7, 2):
            a.axhspan(z - 0.46, z + 0.46, fc="#f3f6f7", zorder=-2)
        a.set(ylim=(6.51, -0.54), yticks=y, yticklabels=keys, xlabel=lbl)
        compact(a)
        faint(a, "x")
        label(a, "ab"[h], -0.158)
        title(a, ["留出点的重叠程度", "独立反向拟合的往返误差"][h], loc="left", pad=7.5)
        if h == 0:
            handles = [
                Line2D(
                    [0],
                    [0],
                    ls="",
                    mfc="none",
                    mec=steel,
                    ms=5,
                    marker="o",
                    label="未配准",
                )
            ] + [
                Line2D([0], [0], ls="", marker=s, mfc=c, mec=c, ms=4.4, label=v)
                for s, c, v in zip("so^D", cc, names)
            ]
            f.legend(
                handles=handles,
                ncol=5,
                loc="upper center",
                bbox_to_anchor=(0.525, 0.995),
                handletextpad=0.36,
                columnspacing=2.35,
                fontsize=8.6,
            )

    finish(f, 14)


def f15():
    t = data(15)
    f = fig(4.27)
    g = grid(f, 1, 2, ws=0.255, left=0.112, right=0.963, top=0.796, bottom=0.146)
    orig = ["self", "shuffled", "same", "cross"]
    colors0 = [steel, purple, teal, red]
    names = ["自身", "打乱同层", "真实同层", "加入跨层"]
    for j in range(2):
        a = f.add_subplot(g[0, j])
        u = ["jsd", "macro9"][j]
        pos = np.arange(3)
        for i, k in enumerate(orig):
            yy = pos + (i - 1.5) * 0.172
            pp = t[t.arm == k]
            for z in pos:
                q = pp[pp.fold == z]
                sub = q[q.member != "ensemble"][u].values * (1000 if not j else 1)
                y = yy[z]
                av = q[q.member == "ensemble"][u].item() * (1000 if not j else 1)
                a.plot(
                    [min(sub), max(sub)], [y, y], color=colors0[i], lw=1.18, alpha=0.62
                )
                a.scatter(
                    sub,
                    y + np.linspace(-0.042, 0.042, 5),
                    s=9,
                    c=colors0[i],
                    ec="none",
                    alpha=0.6,
                )
                a.scatter(
                    av, y, marker="D", s=24, color=colors0[i], ec=wht, lw=0.46, zorder=6
                )
        for k in [0.5, 1.5]:
            a.axhline(k, c=ll, lw=0.6)
        a.set(
            ylim=(2.45, -0.43),
            yticks=pos,
            yticklabels=blocks,
            xlabel=["邻域组成 JSD × 1,000", "九类宏平均 F1"][j],
        )
        if j:
            a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
        a.xaxis.set_major_locator(MaxNLocator(5))
        title(
            a,
            ["邻域组成误差，越低越好", "细胞类别识别，越高越好"][j],
            loc="left",
            pad=8,
        )
        faint(a, "x")
        compact(a)
        label(a, "ab"[j], x=-0.17, y=1.026)
        if not j:
            legend(
                a,
                list(zip(names, colors0)),
                4,
                "lower center",
                (1.07, 1.168),
                sz=8.25,
                ms=6,
            )
    assert (
        len(t) == 72
        and int(t.query('member=="ensemble"&arm=="same"').nodes.sum()) == 809066
    )

    finish(f, 15)


def f16():
    t = data(16)
    a0 = (
        t.query('radius_um==30 & member!="ensemble"')
        .groupby("fold")
        .gain_jsd.apply(lambda s: int(sum(s > 0)))
        .tolist()
    )
    assert a0 == [1, 1, 3]
    f = fig(4.62)
    g = grid(
        f,
        1,
        2,
        ws=0.268,
        left=0.116,
        right=0.96,
        top=0.830,
        bottom=0.139,
        width_ratios=[1.07, 1],
    )
    for j, k in enumerate(["gain_jsd", "gain"]):
        a = f.add_subplot(g[0, j])
        zero(a, True)
        y = np.arange(9)
        for pos in y:
            fold, r = pos // 3, rs[pos % 3]
            part = t[(t.fold == fold) & (t.radius_um == r)]
            vals = 1000 * part[part.member != "ensemble"][k].to_numpy()
            ens = 1000 * part[part.member == "ensemble"][k].item()
            col = blue if ens > 0 else red
            if pos % 3 == 1:
                a.axhspan(pos - 0.44, pos + 0.44, color="#edf3f6", lw=0, zorder=-3)
            a.plot([vals.min(), vals.max()], [pos, pos], color=steel, lw=0.65)
            a.scatter(
                vals,
                pos + np.linspace(-0.18, 0.18, 5),
                s=12.8,
                c=slate,
                lw=0.45,
                ec=wht,
                zorder=3,
            )
            a.scatter(ens, pos, s=32, marker="D", c=col, lw=0.58, ec=wht, zorder=4)
            if pos in (2, 5):
                a.axhline(pos + 0.5, c=ll, lw=0.75)
        a.set(
            yticks=y,
            ylim=(8.55, -0.55),
            yticklabels=[
                (blocks[k // 3] + "     " if k % 3 == 1 else "") + str(rs[k % 3])
                for k in y
            ],
            xlabel="JSD 降幅 × 1,000",
        )
        a.set_xlim(*[(-1.29, 0.58), (-64, 5)][j])
        compact(a)
        label(a, "ab"[j], x=-0.235, y=1.018)
        title(a, ["加入跨层边", "直接预测邻域组成"][j], loc="left")
        if not j:
            legend(
                a,
                [("单个种子", slate), ("集成改善", blue, "D"), ("集成变差", red, "D")],
                3,
                "lower center",
                (1.05, 1.115),
                sz=8.25,
            )

    finish(f, 16)


def f17():
    yrs = [10, 13, 25]
    order = [
        "goblet_epithelial",
        "t_cell",
        "b_cell",
        "myeloid",
        "fibroblast",
        "endothelial",
        "mast",
    ]
    lab = ["杯状上皮", "T 细胞", "B 细胞", "髓系", "成纤维", "内皮", "肥大"]
    dats = data(17)
    f = fig(6.55)
    g = grid(
        f,
        2,
        3,
        ws=0.115,
        hs=0.32,
        left=0.115,
        right=0.962,
        top=0.918,
        bottom=0.155,
        height_ratios=[2.4, 1],
    )
    hist = []
    vals = []
    for j, i in enumerate(yrs):
        q = dats[(dats.block == i) & (dats.dispersion_kind == "fixed1")]
        assert len(q) == 672 and q.gene.nunique() == 96
        t = q.pivot(index="gene", columns="neighbor", values="beta")[order].sort_index()
        a = f.add_subplot(g[0, j])
        a.imshow(t.to_numpy(), cmap=div, aspect="auto", vmin=-7, vmax=7)
        a.set(
            xticks=range(7),
            xticklabels=lab,
            yticks=np.arange(0, 96, 10),
            yticklabels=list(t.index[::10]) if not j else [""] * 10,
        )
        a.tick_params(length=0, pad=3)
        a.tick_params(axis="x", labelrotation=42, labelsize=7.1)
        a.tick_params(axis="y", labelsize=7.3)
        for sp in a.spines.values():
            sp.set_visible(False)
        label(a, "abc"[j], x=-0.09)
        title(a, blocks[j] + "   (n = " + format(int(q.n_anchors.iloc[0]), ",") + ")")
        u = (
            dats[dats.block == i]
            .set_index(["neighbor", "gene", "dispersion_kind"])
            .q_within_radius.unstack(2)[["fixed1", "estimated"]]
        )
        assert u.shape == (672, 2) and np.isfinite(u.to_numpy()).all()
        v = (u < 0.05).groupby(level=0).sum().loc[order]
        vals.append(v.sum().to_list())
        hist.append(v.to_numpy())
        b = f.add_subplot(g[1, j])
        y = np.arange(7)
        b.hlines(y, v.fixed1, v.estimated, lw=0.95, color=slate)
        b.scatter(v.fixed1, y, color=teal, ec="white", lw=0.28, s=14, zorder=2)
        b.scatter(
            v.estimated, y, fc="none", ec=purple, s=22, lw=0.75, zorder=3, marker="s"
        )
        b.set(
            yticks=y,
            yticklabels=lab if j == 0 else [],
            xticks=[0, 24, 48, 72, 96],
            ylim=(6.58, -0.58),
            xlim=(-3, 99),
            xlabel="q < 0.05 的基因数",
        )
        compact(b)
        faint(b, "x")
        label(b, "def"[j], -0.09, 0.996)
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color=teal, ls="", label="固定离散度", ms=5),
            Line2D(
                [0],
                [0],
                marker="s",
                mfc="none",
                color=purple,
                ls="",
                label="估计离散度",
                ms=5,
            ),
        ],
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.015),
        handlelength=1.15,
        handletextpad=0.3,
    )
    cbar(
        f,
        None,
        div,
        -7,
        7,
        "",
        [-7, 0, 7],
        ori="horizontal",
        cax=f.add_axes([0.161, 0.045, 0.235, 0.016]),
        ext="both",
    )
    f.text(0.430, 0.053, "回归系数 β", fontsize=8, va="center")

    finish(f, 17)


def f18():
    t = pd.DataFrame(
        {"gain_vs_baseline": np.asarray(DETAILS["F18a_delta_pp_rounded_sorted"]) / 100}
    )
    r = data(18).set_index("panel").loc[["all", "no_cd20", "common19", "no_gating"]]
    assert len(t) == 35 and (t.gain_vs_baseline > 0).sum() == 27
    assert abs(r.iloc[0].gain - t.gain_vs_baseline.mean()) < 1e-6
    f = fig(4.09)
    g = grid(
        f,
        1,
        2,
        left=0.092,
        right=0.971,
        ws=0.49,
        top=0.825,
        bottom=0.159,
        width_ratios=[1.18, 1],
    )
    a = f.add_subplot(g[0, 0])
    y = t.gain_vs_baseline.values * 100
    a.bar(np.arange(1, 36), y, width=0.79, color=np.where(y >= 0, teal, red), zorder=2)
    zero(a)
    faint(a)
    a.set(
        xlim=(0.2, 35.8),
        xticks=[1, 8, 15, 22, 29, 35],
        xlabel="按误差降幅排列的患者",
        ylabel="MAE 降幅（百分点）",
    )
    title(a, "56 项蛋白，逐患者比较", loc="left", pad=9)
    label(a, "a", -0.17)
    legend(
        a,
        [("改善 27 人", teal, "s"), ("变差 8 人", red, "s")],
        2,
        "lower left",
        (0.0, 1.138),
    )
    b = f.add_subplot(g[0, 1])
    zero(b, True)
    for i, row in enumerate(r.itertuples()):
        x, low, u = np.array([row.gain, row.ci_low, row.ci_high]) * 100
        co = teal if low > 0 else red if u < 0 else slate
        b.errorbar(
            x,
            i,
            xerr=[[x - low], [u - x]],
            fmt="o",
            c=co,
            capsize=2.6,
            elinewidth=1.2,
            ms=5.6,
        )
        b.text(
            x, i - 0.222, f"{x:+.2f}", ha="center", va="center", color=co, fontsize=8.2
        )
    b.set(
        ylim=(3.44, -0.62),
        yticks=range(4),
        yticklabels=["原生 56 项", "去除 CD20", "共有 19 项", "非聚类 7 项"],
        xlabel="等权 MAE 降幅（百分点）",
        xticks=[-2, -1, 0, 1],
        xlim=(-2.9, 1.85),
    )
    faint(b, "x")
    compact(b)
    title(b, "患者均值与 95% 区间", loc="left", pad=9)
    label(b, "b", -0.345)

    finish(f, 18)


def f19():
    q = DETAILS["F19"]
    assert (
        q["abstained"] == q["measured_pairs"] == 17
        and q["direction_increase"] == 9
        and q["direction_decrease"] == 8
    )
    t = data(19).sort_values(["名义半径_um", "固定肿瘤锚"])
    assert t["纳入"].eq(17).all()
    f = fig(3.31)
    g = grid(
        f,
        1,
        2,
        left=0.09,
        right=0.96,
        top=0.78,
        bottom=0.23,
        ws=0.317,
        width_ratios=[1.38, 1],
    )
    a = f.add_subplot(g[0, 0])
    zero(a, True)
    for j, row in enumerate(t.to_dict("records")):
        h = j % 2
        x = row["均值_pp"]
        lo = row["均值下界"]
        hi = row["均值上界"]
        a.errorbar(
            x,
            j // 2 + (-0.15 if not h else 0.15),
            xerr=[[x - lo], [hi - x]],
            fmt="os"[h],
            color=[blue, orange][h],
            capsize=2.2,
            ms=5,
            elinewidth=1.03,
        )
    a.axhspan(0.57, 1.43, fc="#eef3f6", zorder=-1)
    a.set(
        yticks=[0, 1, 2],
        yticklabels=["15 µm", "30 µm", "60 µm"],
        ylim=(2.5, -0.46),
        xlim=(-0.74, 0.53),
        xlabel="浸润缘减瘤内（百分点）",
    )
    legend(
        a,
        [("局部置换", blue), ("固定肿瘤锚点", orange, "s")],
        2,
        "lower left",
        (-0.01, 1.18),
    )
    faint(a, "x")
    compact(a)
    title(a, "实测邻近效应的配对差", loc="left", pad=7)
    label(a, "a", -0.174)
    b = f.add_subplot(g[0, 1])
    b.set(
        yticks=[0, 1],
        yticklabels=["病理配对", "模型推理"],
        xlim=(0, 17),
        ylim=(1.61, -0.7),
        xlabel="患者人数",
        xticks=[0, 5, 10, 15, 17],
    )
    for k, x, n, c, lab in [
        (0, 0, 9, blue, "升高 9"),
        (0, 9, 8, orange, "降低 8"),
        (1, 0, 17, slate, "弃权 17"),
    ]:
        b.barh(k, n, left=x, color=c, height=0.52)
        b.text(
            x + n / 2,
            k,
            lab,
            color=wht,
            va="center",
            ha="center",
            size=8.2,
            weight="bold",
        )
    compact(b)
    title(b, "主半径 30 µm", loc="left", pad=7)
    label(b, "b", -0.245)

    finish(f, 19)


def mtable():
    a = data(20)
    assert len(a) == 7 * 38 * 2 and np.allclose(a.simple_mae - a.model_mae, a.mae_gain)
    assert a.paired.min() > 0
    return a


def f20():
    t = mtable()
    f = fig(6.3)
    g = grid(
        f,
        2,
        2,
        left=0.145,
        right=0.948,
        top=0.905,
        bottom=0.155,
        ws=0.378,
        hs=0.31,
        width_ratios=[1.06, 1],
    )
    # group by analyte then by morphology; two 7-column matrices per block
    f.clear()
    g = grid(
        f,
        1,
        2,
        left=0.108,
        right=0.962,
        top=0.885,
        bottom=0.198,
        ws=0.39,
        width_ratios=[1, 1],
    )
    counts = []
    for j, assay in enumerate(("RNA", "protein")):
        u = t.query("assay==@assay")
        mat = u.pivot(
            index="marker", columns=["image", "mouse"], values="mae_gain"
        ).sort_index(axis=1)
        assert list(mat.columns) == [
            (t, m) for t in ["he", "noimage"] for m in sorted(u.mouse.unique())
        ]
        x = mat.to_numpy()
        a = f.add_subplot(g[0, j])
        assert x.shape[1] == 14
        # Arcsinh maintains sign and makes low gains visible. One scale for both matrices.
        sc = np.arcsinh(4.61 / 0.1)
        a.imshow(
            np.arcsinh(x / 0.10), cmap=div.reversed(), vmin=-sc, vmax=sc, aspect="auto"
        )
        a.set(
            yticks=range(len(x)),
            yticklabels=mat.index,
            xticks=np.arange(14),
            xticklabels=[k[1] for k in mat.columns],
        )
        a.tick_params(length=0, pad=3, axis="y", labelsize=7.55)
        a.tick_params(length=0, pad=3, axis="x", labelsize=7.2, labelrotation=90)
        for s in a.spines.values():
            s.set_visible(False)
        a.axvline(6.5, color=wht, lw=2.45)
        for y in np.arange(0.5, len(x) - 1, 1):
            a.axhline(y, color=wht, lw=0.25)
        for k, xp in enumerate((0.247, 0.751)):
            val = int((x[:, 7 * k : 7 * k + 7] > 0).sum())
            counts.append(val)
            a.text(
                xp,
                1.018,
                ["有 H&E", "无成像"][k],
                ha="center",
                va="bottom",
                transform=a.transAxes,
                fontsize=8.7,
            )
            a.text(
                xp,
                1.061,
                f"{val} / {len(x) * 7} 改善",
                va="bottom",
                ha="center",
                transform=a.transAxes,
                size=8,
                color=slate,
            )
        a.text(
            0.5,
            1.115,
            ["RNA · 21 项", "蛋白 · 17 项"][j],
            va="bottom",
            ha="center",
            transform=a.transAxes,
            size=10,
        )
        label(a, "ab"[j], -0.203 if not j else -0.27, 1.108)
    tick = np.array([-4, -1, -0.2, 0, 0.2, 1, 4])
    bar0 = cbar(
        f,
        None,
        div.reversed(),
        -sc,
        sc,
        "插值 MAE 减模型 MAE",
        np.arcsinh(tick / 0.1),
        ori="horizontal",
        cax=f.add_axes([0.265, 0.066, 0.53, 0.017]),
    )
    bar0.set_ticklabels([f"{z:g}" for z in tick])

    assert counts == [28, 36, 48, 54]
    finish(f, 20)


def f21():
    full = mtable()
    names = ["Ki-67", "BRCA1", "E-cadherin"]
    t = full[full.marker.isin(names)]
    mice = sorted(t.mouse.unique())
    f = fig(3.87)
    g = grid(f, 1, 3, ws=0.205, left=0.112, right=0.965, top=0.789, bottom=0.195)
    counts = []
    for j, m in enumerate(names):
        a = f.add_subplot(g[0, j])
        mt = (
            t.loc[t.marker == m]
            .pivot(index="mouse", columns="image", values="mae_gain")
            .loc[mice, ["he", "noimage"]]
        )
        for k, row in enumerate(mt.values):
            a.plot(row, [k - 0.088, k + 0.088], lw=0.9, color=steel, zorder=1)
        for h, c in enumerate([blue, orange]):
            a.scatter(
                mt.iloc[:, h],
                np.arange(7) + (-0.088 if not h else 0.088),
                s=27,
                color=c,
                marker="os"[h],
                ec=wht,
                lw=0.5,
                zorder=3,
            )
        zero(a, True)
        a.set(
            yticks=np.arange(7), yticklabels=mice if j == 0 else [], ylim=(6.57, -0.58)
        )
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.margins(x=0.15)
        faint(a, "x")
        compact(a)
        yes = (mt > 0).sum(0).to_list()
        counts.append(yes)
        a.text(
            0.5,
            -0.19,
            "改善数  " + str(yes[0]) + " / 7    " + str(yes[1]) + " / 7",
            transform=a.transAxes,
            ha="center",
            fontsize=8.1,
        )
        title(a, m, pad=7)
        label(a, "abc"[j], x=-0.256 if j == 0 else -0.09)
        if j == 1:
            legend(
                a,
                [("有 H&E", blue), ("无成像", orange, "s")],
                2,
                "lower center",
                (0.5, 1.193),
                sz=8.7,
                ms=6,
            )
    f.text(
        0.54, 0.014, "插值 MAE 减模型 MAE（各标记原单位）", ha="center", fontsize=8.6
    )
    assert counts == [[5, 2], [3, 3], [3, 3]]

    finish(f, 21)


def f22():
    t = data(22)
    assert len(t) == 24 and np.allclose(t.correct / t.events, t.exact_R)
    f = fig(4.56)
    g = grid(
        f, 2, 2, left=0.132, right=0.967, ws=0.32, hs=0.46, top=0.826, bottom=0.134
    )
    for j, (trial, panel) in enumerate(
        [("grouped", 12), ("held_platform", 12), ("grouped", 4), ("held_platform", 4)]
    ):
        a = f.add_subplot(g[j // 2, j % 2])
        sub = t[(t.trial == trial) & (t.panel == panel)]
        for n, arm in enumerate(["coupled", "private"]):
            q = sub[sub.arm == arm].set_index("domain").loc[["bern", "imc", "mibi"]]
            yy = np.arange(3) + (n - 0.5) * 0.255
            v = q.exact_R.to_numpy() * 100
            a.barh(yy, v, 0.214, color=[teal, purple][n])
            for k, val in enumerate(v):
                a.text(val + 0.76, yy[k], f"{val:.1f}", fontsize=7, va="center")
        a.set(
            yticks=range(3),
            yticklabels=["伯尔尼", "NeoTRIP", "Stanford"],
            xticks=[0, 10, 20, 30, 40],
            xlim=(0, 47),
            ylim=(2.5, -0.55),
        )
        compact(a)
        faint(a, "x")
        label(a, "abcd"[j], -0.244)
        title(
            a,
            ("分组留人" if trial == "grouped" else "整来源留出") + f" · {panel} 项蛋白",
            loc="left",
        )
        if j == 0:
            legend(
                a,
                [("共享图层", teal, "s"), ("独立图层", purple, "s")],
                2,
                "lower center",
                (1.15, 1.34),
                sz=8.65,
                ms=6.4,
            )
    f.text(0.549, 0.028, "找回正确 B 细胞邻居的参考事件比例 (%)", ha="center")

    finish(f, 22)


def f23():
    rows = (
        data(23)
        .astype({k: "Int64" for k in ["rank_miss", "below_threshold"]})
        .values.tolist()
    )
    assert rows[1][2:7] == [0, 79, 24786, 20476, 4310] and rows[3][2:7] == [
        3275,
        1675,
        1923,
        168,
        1755,
    ]

    f = fig(4.47)
    g = grid(
        f,
        2,
        2,
        left=0.139,
        right=0.932,
        ws=0.44,
        hs=0.63,
        top=0.826,
        bottom=0.124,
        height_ratios=[1, 0.84],
    )
    for k, grp in enumerate((rows[:2], rows[2:])):
        a = f.add_subplot(g[0, k])
        y = np.arange(2)
        maxv = [298, 4080][k]
        for j, cc in enumerate([teal, red]):
            v = [r[j + 2] for r in grp]
            cy = y + (j - 0.5) * 0.29
            a.barh(cy, v, height=0.24, color=cc)
            for yy, n in zip(cy, v):
                a.text(n + 0.023 * maxv, yy, f"{n:,}", va="center", fontsize=7.9)
        a.set(
            yticks=y,
            yticklabels=[["联合", "重加权"], ["适配前", "适配后"]][k],
            xlim=(0, maxv),
            ylim=(1.48, -0.49),
        )
        compact(a)
        faint(a, "x")
        title(a, ["结直肠癌 · CosMx", "肺癌 · IMC"][k], loc="left", pad=7)
        label(a, "ab"[k], -0.22)
        if k == 0:
            legend(
                a,
                [("正确邻接", teal, "s"), ("误报", red, "s")],
                2,
                "lower center",
                (1.195, 1.331),
                sz=8.4,
                ms=6,
            )
        b = f.add_subplot(g[1, k])
        n = grp[1][4]
        xx = [grp[1][5], grp[1][6]]
        assert n == sum(xx)
        b.barh([0, 1], xx, height=0.46, color=[purple, orange])
        for yi, v in enumerate(xx):
            b.text(v + 0.028 * n, yi, format(v, ","), fontsize=7.7, va="center")
        b.set(
            yticks=[0, 1],
            yticklabels=["邻居排序错误", "分数未达阈值"],
            xlim=(0, n * 1.14),
            ylim=(1.5, -0.5),
            xlabel="参考事件数",
        )
        b.xaxis.set_major_locator(MaxNLocator(4))
        faint(b, "x")
        compact(b)
        label(b, "cd"[k], -0.315)
        title(
            b,
            ("重加权" if k == 0 else "适配后") + f"漏检  (n = {n:,})",
            loc="left",
            pad=6,
        )
    finish(f, 23)


def f24():
    t = data(24).set_index("model")
    assert len(t) == 26 and t["complete"].eq(301).all()
    cols = [
        "classic",
        "frozen_local3d",
        "mouse_local3d",
        "human_local3d",
        "mixed_local3d",
        "classic_floor",
        "frozen_floor_local3d",
        "mouse_floor_local3d",
        "human_floor_local3d",
        "mixed_floor_local3d",
    ]
    rows = t.loc[cols]
    lab = ["传统", "原模型", "续训鼠", "续训人", "人鼠混合"] * 2
    f = fig(4.45)
    g = grid(
        f,
        1,
        3,
        left=0.169,
        right=0.962,
        ws=0.223,
        top=0.82,
        bottom=0.162,
        width_ratios=[1, 1, 1],
    )
    y = np.arange(10)
    for j, k in enumerate(["hits", "FP_per_1000_um3", "median_ASSD_um"]):
        a = f.add_subplot(g[0, j])
        a.axhspan(4.55, 9.5, color="#f2f5f7", zorder=-4)
        for i, x in enumerate(rows[k]):
            col = teal if i in (0, 5) else purple if i in (4, 9) else slate
            if np.isfinite(x):
                a.plot([0, x], [i, i], c=col, lw=1)
                a.scatter(x, i, c=col, s=18, lw=0, zorder=3)
                unit = str(round(x)) if j == 0 else f"{x:.1f}" if j == 1 else f"{x:.2f}"
                a.annotate(
                    unit,
                    (x, i),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=col,
                    size=7.6,
                )
            else:
                a.text(0.037, i, "无匹配表面", size=7.1, color=steel, va="center")
        a.set(
            ylim=(9.55, -0.58),
            yticks=y,
            yticklabels=lab if not j else [],
            xlim=[(-6, 210), (-45, 1190), (-0.04, max(rows.median_ASSD_um) * 1.33)][j],
            xlabel=["命中数 / 301", "µm³ / 1,000 µm³", "ASSD 中位数 (µm)"][j],
        )
        a.xaxis.set_major_locator(MaxNLocator(4))
        compact(a)
        faint(a, "x")
        title(a, ["完整参考核", "误涂体积", "可配对的核表面"][j], loc="left", pad=9)
        label(a, "abc"[j], -0.162 if j else -0.405)
        if not j:
            for k, s in enumerate(("原灰度", "扣背景")):
                a.text(
                    -0.426,
                    0.75 - 0.49 * k,
                    s,
                    rotation=90,
                    transform=a.transAxes,
                    ha="center",
                    va="center",
                    size=8.3,
                )
        if j == 1:
            legend(
                a,
                [("传统分割", teal), ("局部三维模型", slate), ("人鼠混合训练", purple)],
                3,
                "lower center",
                (0.5, 1.148),
                sz=8.25,
                ms=6,
            )

    finish(f, 24)


def f25():
    p = data(25)

    f = fig(3.92)
    g = grid(f, 1, 2, left=0.134, right=0.963, ws=0.385, top=0.77, bottom=0.164)
    methods = ["random", "spatial", "histology", "assisted", "active"]
    labs = ["随机", "空间分散", "空间加形态", "模型辅助", "实测反馈"]
    for j, k in enumerate(["found", "full_jsd"]):
        a = f.add_subplot(g[0, j])
        q = p.pivot(index="method", columns="budget", values=k).loc[methods]
        for h, (left, r) in enumerate(q.values):
            a.plot([left, r], [h - 0.065, h + 0.065], color=steel, lw=1.3)
        for v, c, ma in [(9, blue, "o"), (16, orange, "s")]:
            a.scatter(
                q[v],
                np.arange(5) + (-0.065 if v == 9 else 0.065),
                color=c,
                s=33,
                zorder=3,
                ec="white",
                lw=0.4,
                marker=ma,
            )
        a.set(
            yticks=range(5),
            yticklabels=labs,
            ylim=(4.55, -0.55),
            xlabel=["每片平均命中格数", "整片组成 JSD"][j],
        )
        a.set_xlim(*[(0.18, 2.06), (0.006, 0.033)][j])
        faint(a, "x")
        compact(a)
        label(a, "ab"[j], -0.251)
        title(a, ["寻找热点，越多越好", "估计组成，越低越好"][j], loc="left", pad=8)
        if j == 0:
            legend(
                a,
                [("观察 9 格", blue), ("观察 16 格", orange, "s")],
                2,
                "lower center",
                (1.13, 1.195),
                ms=6.5,
                sz=8.3,
            )
    finish(f, 25)


def f26():
    loss = data(26)
    r = data(26, "rna")
    assert len(loss) == 60 and loss.update_zero_based.nunique() == 6

    f = fig(5.64)
    g = grid(
        f, 2, 2, left=0.103, right=0.965, ws=0.27, hs=0.58, top=0.852, bottom=0.114
    )
    for j in (0, 1):
        a = f.add_subplot(g[0, j])
        k = ["rna_loss", "protein_loss"][j]
        for c, m, ma in [(teal, "coupled", "o"), (purple, "private", "s")]:
            x = loss[loss.model == m].pivot(
                index="update_zero_based", columns="seed", values=k
            )
            for col in x:
                a.plot(x.index + 1, x[col], color=c, alpha=0.24, lw=0.48)
            a.plot(
                x.index + 1,
                x.mean(1),
                marker=ma,
                color=c,
                lw=1.6 if m == "coupled" else 0.78,
                ls="-" if m == "coupled" else (0, (4, 3)),
                ms=6.3 if m == "coupled" else 3.5,
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
        a.set(xlabel="更新步", xticks=[1, 192, 384, 576, 768], ylabel="训练损失")
        title(a, ["RNA 任务", "蛋白任务"][j], loc="left")
        faint(a)
        label(a, "ab"[j], -0.17)
        if j == 0:
            legend(
                a,
                [("共享图层", teal), ("独立图层", purple, "s")],
                2,
                "lower center",
                (1.095, 1.256),
                ms=6,
                sz=8.3,
            )
    for j in (0, 1):
        a = f.add_subplot(g[1, j])
        k = ["jsd", "macro_f1"][j]
        for h, (c, arm, ma) in enumerate(
            [(teal, "coupled", "o"), (purple, "private", "s")]
        ):
            for n, rad in enumerate(rs):
                if j == 1 and n != 1:
                    continue
                x = r[(r.radius == rad) & (r.arm == arm)]
                y = x.loc[x.seed >= 0, k].to_numpy()
                pos = n + (-0.115 if h == 0 else 0.115) if not j else h
                a.scatter(
                    np.linspace(-0.05, 0.05, 5) + pos,
                    y,
                    s=13,
                    color=c,
                    alpha=0.77,
                    zorder=3,
                    marker=ma,
                    ec="white",
                    lw=0.3,
                )
                a.scatter(
                    pos,
                    x.loc[x.seed == -1, k].item(),
                    s=40,
                    c=c,
                    marker="D",
                    lw=0.6,
                    ec=K0,
                    zorder=4,
                )
        if not j:
            a.set(
                xticks=[0, 1, 2],
                xticklabels=["15", "30", "60"],
                xlabel="半径 (µm)",
                ylabel="组成 JSD",
                xlim=(-0.45, 2.45),
            )
        else:
            a.set(
                xticks=[0, 1],
                xticklabels=["共享图层", "独立图层"],
                ylabel="九类宏平均 F1",
                xlim=(-0.6, 1.6),
            )
        faint(a)
        label(a, "cd"[j], -0.18)
        title(a, ["留出切片的邻域组成", "留出切片的节点分类"][j], loc="left", pad=7)
    finish(f, 26)


def f27():
    t = ex("CLASSIC")
    im = t["image"]
    labs = t["labels"]
    ids = ex("CLASSIC")["objects"].query("boundary==0").instance.to_numpy()
    sp = np.asarray([0.29, 0.26, 0.26])
    assert len(ids) == 11
    ms = meshes(labs, sp, ids, [chrom[(7 * i) % 10] for i in ids])
    f = fig(5.36)
    g = grid(f, 2, 3, ws=0.092, hs=0.19, left=0.04, right=0.99, bottom=0.055, top=0.94)
    for j, z in enumerate((23, 33, 43)):
        c = mix(
            rgb(norm(im[z, 0], window=[957, 13840]), "#3be8ed"),
            rgb(norm(im[z, 1], window=[3462, 30017]), "#ff65aa"),
        )
        a = show(f.add_subplot(g[0, j]), c, f"膜与核   z = {z}", "abc"[j], lx=-0.069)
        bar(a, 256 * 0.26, 10)
        for i in ids:
            if np.any(labs[z] == i):
                a.contour(labs[z] == i, levels=[0.5], colors=[gold], linewidths=0.42)
    center = [33.15, 33.15, 8.55]
    nverts = 0
    for j in range(3):
        full = []
        for i, (v, faces, color, no) in zip(ids, ms):
            if j == 0:
                nverts += len(v)
            c = ndi.map_coordinates(im[:, 1].astype("f4"), (v[:, ::-1] / sp).T, order=1)
            h = hot(norm(c, window=[5500, 15500]))[:, :3] if j == 2 else color
            full.append((v, faces, h, no))
        a = faceimg(
            f.add_subplot(g[1, j]),
            full,
            (0, 0) if j == 0 else (-12, 28),
            66.56 if j == 0 else 73,
            [*center],
            10,
            ["俯视 · 候选编号", "斜视 · 候选编号", "斜视 · 核信号"][j],
            "def"[j],
            size=1060,
        )
        if j == 2:
            ax = a.inset_axes([0.061, 0.099, 0.465, 0.026])
            cb = cbar(
                f,
                None,
                hot,
                5500,
                15500,
                "",
                ticks=[5500, 15500],
                ori="horizontal",
                cax=ax,
            )
            cb.ax.tick_params(colors="white", labelsize=6.3, pad=1)
    finish(f, 27)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    valid = [1, 2, 10] + list(range(14, 28))
    parser.add_argument(
        "plates",
        nargs="*",
        type=int,
        help="e.g. 1 15 27. Default: all 17 supported plates",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    if set(args.plates) - set(valid):
        parser.error(f"Use integers in {valid}")
    DEST = args.out
    PDF = args.pdf
    DEST.mkdir(exist_ok=False, parents=True)
    for i in dict.fromkeys(args.plates or valid):
        globals()[f"f{i:02d}"]()
