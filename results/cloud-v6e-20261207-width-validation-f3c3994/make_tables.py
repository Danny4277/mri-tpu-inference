"""Build this folder's per-configuration tables from its run records and numerics CSVs.

    python results/cloud-v6e-20261207-width-validation-f3c3994/make_tables.py

Reads runs/{jax,torch}/w*/*/{run.json,summary.jsonl} and numerics/numerics_<framework>_w<width>.csv,
writes by_config.csv (one row per framework, width, precision and batch size, failed ones
included) and precision_ratios.csv (default error divided by high and by highest error, for the
same framework, width and batch size, by max abs error and by relative L2), and prints both as
Markdown. Standard library only.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRECISIONS = ("default", "high", "highest")


def load() -> list[dict]:
    errors = {}
    for f in sorted((HERE / "numerics").glob("numerics_*.csv")):
        for r in csv.DictReader(f.open()):
            errors[(r["run"], r["config"])] = r
    rows = []
    for rj in sorted((HERE / "runs").glob("*/w*/*/run.json")):
        run = rj.parent
        cfg = json.loads(rj.read_text())["config"]
        width = int(run.parent.name[1:])
        for line in (run / "summary.jsonl").read_text().splitlines():
            s = json.loads(line)
            e = errors.get((run.name, s["name"]), {})
            rows.append(
                {
                    "framework": cfg["framework"],
                    "width": width,
                    "precision": cfg["matmul_precision"],
                    "batch": int(s["name"].split("-")[0][2:]),
                    "run": run.name,
                    "status": s["status"],
                    "error": s.get("error", ""),
                    "median_ms": s.get("median_ms", ""),
                    "first_call_s": s.get("first_call_s", ""),
                    "max_abs_diff": e.get("max_abs_diff", ""),
                    "rel_l2": e.get("rel_l2", ""),
                    "patches_over_threshold": e.get("patches_over_threshold", ""),
                }
            )
    rows.sort(
        key=lambda r: (r["framework"], r["width"], PRECISIONS.index(r["precision"]), r["batch"])
    )
    return rows


def ratios(rows: list[dict]) -> list[dict]:
    by = {(r["framework"], r["width"], r["batch"], r["precision"]): r for r in rows}
    out = []
    for (fw, w, b, p), r in sorted(by.items()):
        if p != "default" or r["status"] != "ok":
            continue
        row = {"framework": fw, "width": w, "batch": b}
        for other in ("high", "highest"):
            o = by.get((fw, w, b, other))
            ok = o is not None and o["status"] == "ok"
            for metric in ("max_abs_diff", "rel_l2"):
                row[f"default_over_{other}_{metric}"] = (
                    float(r[metric]) / float(o[metric]) if ok else ""
                )
        out.append(row)
    return out


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(v, spec: str) -> str:
    return "—" if v == "" else format(float(v), spec)


def table(header: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def main() -> None:
    rows = load()
    rat = ratios(rows)
    write(HERE / "by_config.csv", rows)
    write(HERE / "precision_ratios.csv", rat)
    table(
        ["Framework", "Width", "Precision", "Batch", "Status", "Median ms", "Max abs error"]
        + ["Rel L2", "Patches > 1e-3"],
        [
            [r["framework"], str(r["width"]), r["precision"], f"{r['batch']:,}", r["status"]]
            + [fmt(r["median_ms"], ".1f"), fmt(r["max_abs_diff"], ".2e")]
            + [fmt(r["rel_l2"], ".2e"), str(r["patches_over_threshold"] or "—")]
            for r in rows
        ],
    )
    print()
    cols = [
        f"default_over_{o}_{m}" for o in ("high", "highest") for m in ("max_abs_diff", "rel_l2")
    ]
    table(
        ["Framework", "Width", "Batch", "default/high max abs", "default/high rel L2"]
        + ["default/highest max abs", "default/highest rel L2"],
        [
            [r["framework"], str(r["width"]), f"{r['batch']:,}"] + [fmt(r[c], ",.0f") for c in cols]
            for r in rat
        ],
    )


if __name__ == "__main__":
    main()
