"""Command-line interface for the public research build."""

from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import tempfile

import numpy as np

from . import __version__
from .graph import SCHEMA, PROTEIN, verified, sha256, rna, protein
from .volume import example, nuclei, membrane, objects, surface
from .report import graph_report, volume_report


def _save(out, name, rows):
    with (out / name).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def _read_csv(file, kind):
    if file.stat().st_size > 220_000_000:
        raise ValueError("Input exceeds 220 MB.")
    with file.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows, [])
        expected = (
            ["id", "x_um", "y_um", "section", "z_um", *SCHEMA["genes"]]
            if kind == "rna"
            else ["id", "x_um", "y_um", *PROTEIN.get(len(header) - 3, [])]
        )
        if header != expected or len(header) == 3:
            raise ValueError(
                "Incorrect column order. Run 'python -m tesserabio columns'."
            )
        data = []
        for i, row in enumerate(rows):
            if len(row) != len(header) or i >= (30000 if kind == "rna" else 50000):
                raise ValueError(f"Malformed or oversized table at record {i + 1}")
            if kind == "rna":
                data.append(
                    (
                        int(row[0]),
                        float(row[1]),
                        float(row[2]),
                        int(row[3]),
                        float(row[4]),
                        *(int(v) for v in row[5:]),
                    )
                )
            else:
                data.append((int(row[0]), *(float(v) for v in row[1:])))
    if not data:
        raise ValueError("Empty input.")
    if any(r[0] < 0 or r[0] > 2**53 - 1 for r in data):
        raise ValueError("ID outside exact integer range.")
    if kind == "rna" and any(abs(r[3]) > 2**31 - 1 for r in data):
        raise ValueError("Section identifier is outside the supported range.")
    return np.asarray(data, dtype="f8"), header


def _graph(out, kind, arm, table=None):
    fake = table is None
    if not fake:
        data, header = _read_csv(table, kind)
        ids = data[:, 0].astype("i8")
        xy = data[:, 1:3]
    else:
        rng = np.random.default_rng(1945)
        ids = np.arange(1, 145)
        xy = np.indices((12, 12)).reshape(2, -1).T * 12.0 + rng.normal(
            0, 2, (len(ids), 2)
        )
        xy[-1] += 65
    if kind == "protein":
        columns = PROTEIN[12] if fake else header[3:]
        x = rng.lognormal(0, 0.89, (len(ids), 12)) if fake else data[:, 3:]
        if fake:
            x[xy[:, 0] < 40, 0] *= 7.0
            x[xy[:, 0] > 64, 8] *= 5.0
        result = protein(ids, xy, x, columns, arm)
        fields = [
            "id",
            "degree",
            "probB",
            "probT",
            "sdB",
            "sdT",
            "calledB",
            "calledT",
            "event",
            "frac",
            "composition",
        ]
        rows = [[result[k][i] for k in fields] for i in range(len(ids))]
    else:
        if fake:
            section = (ids % 2).astype("i4")
            xyz = np.c_[xy, section * 5.0]
            x = rng.poisson(0.07, (len(ids), 381))
        else:
            section = data[:, 3].astype("i4")
            xyz = data[:, [1, 2, 4]]
            x = data[:, 5:]
        result = rna(ids, xyz, section, x, SCHEMA["genes"], arm)
        fields = ["id", "degree"] + [
            k + "_" + v for k in ("node", "composition") for v in SCHEMA["classes"]
        ]
        rows = [
            [ids[i], result["degree"][i], *result["node"][i], *result["composition"][i]]
            for i in range(len(ids))
        ]
    _save(
        out,
        "nodes.csv",
        [fields + ["status"]]
        + [
            ["" if not np.isfinite(v) else v for v in row]
            + ["ok" if row[1] else "no_neighbor"]
            for row in rows
        ],
    )
    np.savez_compressed(out / "graph.npz", **result)
    graph_report(out / "view.html", result, kind, arm, fake)
    return {
        "type": kind,
        "arm": arm,
        "synthetic": fake,
        "input_sha256": None if fake else sha256(table),
        "weights_sha256": SCHEMA["sha256"][arm + ".npz"],
        "cells": len(ids),
        "no_neighbor": int(np.sum(result["degree"] == 0)),
    }


def _volume(out, kind, stack=None, pitch=None, selected=None):
    public = stack is None
    if public:
        img, pitch = example(kind)
    else:
        if (
            not pitch
            or stack.suffix.lower() != ".npy"
            or stack.stat().st_size > 60_000_000
        ):
            raise ValueError(
                "Provide a local uint8/uint16 .npy array and --spacing z y x in µm."
            )
        img = np.load(stack, mmap_mode="r", allow_pickle=False)
    if kind == "embryo":
        labels, response, stats = membrane(img, pitch)
        np.save(out / "interface.npy", response, allow_pickle=False)
        pix, channels = img[:, None], ["膜"]
        note = "局部三维网络 · 五成员集成，界面阈值 0.58，分水岭形成候选。"
        if public:
            note += "V. Bondarenko, Peri-implantation mouse embryos, Zenodo 6546550, CC BY 4.0。E3_first 的局部裁块及本项目预测。"
        heading = "小鼠胚胎 · 膜荧光与三维分区"
    else:
        if img.ndim != 4 or img.shape[1] != 2 or not np.isclose(pitch[1], pitch[2]):
            raise ValueError(
                "Use ZCYX data, two channels (membrane then nucleus), equal XY spacing."
            )
        labels, t = nuclei(img[:, 1], pitch)
        stats = {"otsu": t}
        pix, channels = img, ["膜", "核"]
        note = "核通道采用 Otsu 和分水岭。网格是核候选表面，膜通道为同位置的采样灰度。"
        if public:
            note += "Allen Institute for Cell Science / scikit-image cells3d，CC0。"
        heading = "双通道荧光 · 细胞核候选"
    if not public:
        heading = "本地输入 · " + heading
    np.save(out / "labels.npy", labels, allow_pickle=False)
    rows = objects(labels, pitch)
    _save(
        out,
        "objects.csv",
        [["instance", "voxels", "volume_um3", "touches_edge"]]
        + [
            [r["instance"], r["voxels"], r["volume_um3"], int(r["touches_edge"])]
            for r in rows
        ],
    )
    interior = [o["instance"] for o in rows if not o["touches_edge"]]
    if selected is not None and selected not in interior:
        raise ValueError(
            "Requested object absent or touches boundary. Closed mesh withheld."
        )
    chosen = (
        [selected]
        if selected is not None
        else ([6] if public and kind == "cells3d" and 6 in interior else [])
    )
    todo = chosen + [i for i in interior if i not in chosen]
    meshes = {}
    vertices = 0
    for i in todo[:100]:
        data = surface(pix, labels, i, pitch)
        vertices += len(data["xyz_um"])
        if vertices > 550000 and meshes:
            break
        meshes[i] = data
    if meshes:
        np.savez_compressed(
            out / "surface.npz",
            instance=next(iter(meshes)),
            **next(iter(meshes.values())),
        )
    if len(interior) != len(meshes):
        note += f"预览包含 {len(meshes)} 个未触边网格，其余分区见 labels.npy。"
    volume_report(
        out / "view.html", heading, pix, labels, pitch, rows, channels, meshes, note
    )
    return {
        "type": kind,
        "example": public,
        "synthetic": False,
        "input_sha256": SCHEMA["sha256"][kind + ".npz"] if public else sha256(stack),
        "model_files": {
            k: v
            for k, v in SCHEMA["sha256"].items()
            if kind == "embryo" and k.endswith(".onnx")
        },
        "shape_zyx": list(labels.shape),
        "spacing_zyx_um": list(pitch),
        "stats": stats,
        "objects": len(rows),
        "interior": len(interior),
        "display_meshes": len(meshes),
        "surface_id": next(iter(meshes), None),
    }


def _run(out, fn, *args):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(
            "Choose a new output directory. Existing results are never overwritten."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".tessera-", dir=out.parent))
    try:
        record = fn(stage, *args)
        record["version"] = __version__
        record["files"] = {k.name: sha256(k) for k in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(
            json.dumps(record, allow_nan=False, indent=2) + "\n", "utf-8"
        )
        if out.exists():
            raise FileExistsError("Destination now exists.")
        os.rename(stage, out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(out / "view.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "columns"):
        commands.add_parser(name)
    demo = commands.add_parser("demo")
    demo.add_argument("kind", choices=["embryo", "cells3d", "protein", "rna"])
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--arm", choices=["coupled", "private"], default="coupled")
    for kind in ("protein", "rna", "cells3d", "embryo"):
        p = commands.add_parser(kind)
        p.add_argument("source", type=Path)
        p.add_argument("--out", type=Path, required=True)
        if kind in ("protein", "rna"):
            p.add_argument("--arm", choices=["coupled", "private"], default="coupled")
        else:
            p.add_argument(
                "--spacing", nargs=3, type=float, required=True, metavar=("Z", "Y", "X")
            )
            p.add_argument("--object", type=int)
        p.add_argument(
            "--confirm-assay",
            action="store_true",
            required=True,
            help="Confirm modality, calibrated micrometre units, frame and channel semantics.",
        )
    a = parser.parse_args()
    if a.cmd == "check":
        for name in SCHEMA["sha256"]:
            verified(name)
            print("OK", name)
    elif a.cmd == "columns":
        for m in (4, 12):
            print(",".join(["id", "x_um", "y_um", *PROTEIN[m]]))
        print(",".join(["id", "x_um", "y_um", "section", "z_um", *SCHEMA["genes"]]))
    else:
        kind = a.kind if a.cmd == "demo" else a.cmd
        try:
            if kind in ("rna", "protein"):
                _run(a.out, _graph, kind, a.arm, getattr(a, "source", None))
            else:
                if a.cmd == "demo" and a.arm != "coupled":
                    parser.error("--arm applies to graph tasks only")
                _run(
                    a.out,
                    _volume,
                    kind,
                    getattr(a, "source", None),
                    getattr(a, "spacing", None),
                    getattr(a, "object", None),
                )
        except (ValueError, OSError) as e:
            parser.error(str(e))


if __name__ == "__main__":
    main()
