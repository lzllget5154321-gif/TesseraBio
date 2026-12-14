"""Verify the source package and recompute selected plotted statistics.

Only the Python standard library is required. Run from the unzipped project.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_files():
    names = set()
    for row in (ROOT / "SHA256SUMS").read_text("utf-8").splitlines():
        expected, name = row.split("  ", 1)
        p = (ROOT / name).resolve()
        require(p.is_relative_to(ROOT) and p.is_file() and name not in names, name)
        require(digest(p) == expected, f"Hash mismatch: {name}")
        names.add(name)
    require(
        {
            "README.md",
            "tesserabio/schema.json",
            "figures/TesseraBio.pdf",
            "tools/verify.py",
        }
        <= names,
        "Incomplete package manifest",
    )
    for k in range(1, 28):
        require(f"figures/F{k:02d}.png" in names, f"Missing figure {k}")
    print(f"OK  {len(names)} inventoried files, 27 figures and PDF")


def data(i, suffix="data"):
    with (TABLES / f"F{i:02}_{suffix}.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def approx(a, b):
    return math.isclose(float(a), float(b), rel_tol=2e-7, abs_tol=2e-9)


def verify_results():
    counts = [len(data(i)) for i in range(14, 27)]
    require(
        counts == [28, 72, 54, 4032, 4, 6, 532, 42, 24, 4, 26, 10, 60],
        "Plot row counts",
    )
    trial = {(int(r["fold"]), r["member"], r["arm"]): r for r in data(15)}
    targeted = [r for r in data(16) if int(r["radius_um"]) == 30]
    total = sum(int(trial[k, "ensemble", "same"]["nodes"]) for k in range(3))
    require(
        total == 809066 and len(trial) == 72 and len(targeted) == 18, "F15: sample size"
    )
    wins = []
    for k in range(3):
        fold = [r for r in targeted if int(r["fold"]) == k]
        require(
            {r["member"] for r in fold}
            == {"ensemble", *(f"seed{z}" for z in range(5))},
            "F16: members",
        )
        for r in fold:
            for arm in ("same", "cross"):
                require(
                    approx(trial[k, r["member"], arm]["jsd"], r[arm + "_jsd"]),
                    "F15/16: inconsistent JSD",
                )
            require(
                approx(float(r["same_jsd"]) - float(r["cross_jsd"]), r["gain_jsd"]),
                "F16: cross",
            )
            require(
                approx(float(r["same_jsd"]) - float(r["direct_jsd"]), r["gain"]),
                "F16: direct",
            )
        same, cross, shuffle = (
            float(trial[k, "ensemble", arm]["jsd"])
            for arm in ("same", "cross", "shuffled")
        )
        won = sum(float(r["gain_jsd"]) > 0 for r in fold if r["member"] != "ensemble")
        wins.append(won)
        require(same < shuffle and same < cross, "F15: arm order")
        print(
            f"F15/16  fold {k}  same {same:.6f}  shuffled {shuffle:.6f}  cross {cross:.6f}  cross wins {won}/5"
        )
    require(wins == [1, 1, 3], "F16: seed gains")
    details = json.loads((TABLES / "plot_details.json").read_text("utf-8"))
    heights = details["F18a_delta_pp_rounded_sorted"]
    r = next(r for r in data(18) if r["panel"] == "all")
    require(
        len(heights) == 35 and sum(h > 0 for h in heights) == int(r["improved"]) == 27,
        "F18: patients",
    )
    gain = float(r["comparator_mae"]) - float(r["mae"])
    require(
        approx(gain, r["gain"]) and abs(100 * gain - sum(heights) / 35) < 0.0001,
        "F18: MAE",
    )
    print(f"F18  35 development patients  MAE reduction {100 * gain:.4f} pp")
    r = next(
        r for r in data(19) if r["名义半径_um"] == "30" and r["固定肿瘤锚"] == "False"
    )
    scope = details["F19"]
    require(
        int(r["纳入"]) == scope["measured_pairs"] == scope["abstained"] == 17
        and scope["model_eligible"] == 0,
        "F19: coverage",
    )
    print(f"F19  measured difference {float(r['均值_pp']):.3f} pp  model coverage 0/17")
    paired = {(r["mouse"], r["image"], r["assay"], r["marker"]): r for r in data(20)}
    require(len(paired) == 532, "F20: mouse by marker")
    for key, r in paired.items():
        require(
            approx(float(r["simple_mae"]) - float(r["model_mae"]), r["mae_gain"]),
            str(key),
        )
    for r in data(21):
        x = paired[r["mouse"], r["image"], r["assay"], r["marker"]]
        require(all(x[k] == v for k, v in r.items()), "F21: paired subset")
    print("F20/21  7 mice x 38 markers x 2 conditions, 42 matched highlight rows")
    for r in data(22):
        require(
            approx(int(r["correct"]) / int(r["events"]), r["exact_R"])
            and approx(int(r["correct"]) / int(r["alerts"]), r["exact_P"]),
            "F22: directed edges",
        )
    cohorts = {"CosMx": 24786, "IMC": 5198}
    for r in data(23):
        require(
            int(r["tp"]) + int(r["fn"]) == cohorts[r["cohort"]], "F23: reference pairs"
        )
        if r["rank_miss"]:
            require(
                int(r["rank_miss"]) + int(r["below_threshold"]) == int(r["fn"]),
                "F23: missed pairs",
            )
        print("F23 ", r["cohort"], r["arm"], "TP / FP / FN", r["tp"], r["fp"], r["fn"])
    for r in data(24):
        require(
            int(r["hits"]) + int(r["miss"]) == int(r["complete"]) == 301
            and int(r["surfaces"]) <= int(r["hits"]),
            "F24: objects",
        )
    rr = [r for r in data(26, "rna") if r["radius"] == "30" and r["seed"] == "-1"]
    require(len(rr) == 2, "F26: ensemble count")
    print("F26  RNA ensemble JSD", [(r["arm"], round(float(r["jsd"]), 5)) for r in rr])
    print(
        "OK  plotted numbers and denominators. This does not rerun training or patient scoring."
    )


def compare(path):
    ref = json.loads((TABLES / "replot_sha256.json").read_text("utf-8"))
    n = 0
    for file in sorted(path.glob("F*.png")):
        if file.stem in ref:
            n += 1
            require(
                digest(file) == ref[file.stem],
                f"Rendering differs for {file.name}. Check fonts and software versions.",
            )
    require(n > 0, "No supported PNG files found.")
    print("OK  identical PNG bytes", n, "of", len(ref), "supported figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--redrawn", type=Path)
    args = ap.parse_args()
    try:
        validate_files()
        verify_results()
        if args.redrawn is not None:
            compare(args.redrawn)
    except (ValueError, OSError, KeyError, StopIteration) as error:
        sys.exit(f"FAILED: {error!r}")
