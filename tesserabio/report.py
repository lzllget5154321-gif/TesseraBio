"""Write self-contained, local HTML with no remote libraries or data requests."""

from pathlib import Path
import base64
import json
import zlib

import numpy as np


def _array(a, dtype):
    raw = np.ascontiguousarray(a, dtype=dtype).tobytes()
    return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def _save(path, name, payload):
    template = Path(__file__).with_name(name).read_text("utf8")
    blob = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    # No metadata is interpreted as markup, including names originating in a user file.
    blob = blob.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    Path(path).write_text(
        template.replace("__TESSERA_DATA__", blob), encoding="utf-8", newline="\n"
    )


def volume_report(path, title, pixels, labels, pitch, objects, channels, meshes, note):
    lohi = []
    for i in range(pixels.shape[1]):
        a, b = np.percentile(pixels[:, i], [5, 99.7])
        lohi.append([float(a), max(float(a + 1.0), float(b))])
    geometry = []
    for obj, m in meshes.items():
        geometry.append(
            dict(
                id=int(obj),
                v=_array(m["xyz_um"], "<f4"),
                f=_array(m["faces"], "<u4"),
                c=_array(m["intensity"], "<f4"),
            )
        )
    _save(
        path,
        "volume.html",
        dict(
            title=title,
            note=note,
            shape=list(pixels.shape),
            sp=list(map(float, pitch)),
            channels=channels,
            window=lohi,
            rows=objects,
            meshes=geometry,
            image=_array(pixels, "<u2"),
            labels=_array(labels, "<u4"),
        ),
    )


def graph_report(path, result, kind, arm, is_test=False):
    from .graph import SCHEMA

    if kind == "rna":
        names = SCHEMA["classes"]
        xy = result["xyz"][:, :2]
        sections = result["section"]
        scores = result["node"]
        nb = result["composition"]
        ptr, idx = result["ptr"], result["idx"]
    else:
        names = ["B 细胞", "上皮"]
        xy = result["xy"]
        sections = np.zeros(len(xy), dtype=int)
        scores = np.column_stack([result["probB"], result["probT"]])
        nb = result["composition"][:, None]
        ptr = np.r_[0, result["degree"].cumsum()]
        idx = result["g"][result["g"] >= 0]
    _save(
        path,
        "graph.html",
        dict(
            kind=kind,
            arm=arm,
            synthetic=is_test,
            classes=names,
            keys=result["id"].tolist(),
            xy=xy.tolist(),
            section=sections.tolist(),
            ptr=_array(ptr, "<u4"),
            idx=_array(idx, "<u4"),
            node=_array(scores, "<f4"),
            composition=_array(nb, "<f4"),
        ),
    )
