#!/usr/bin/env python3
"""Check the predictions in results/predictions/, recompute their errors and print the error tables of the paper.

Without runtimes this checks the row counts and that every neural prediction is
the median of its seed predictions. With the public runtime table it also recomputes metrics.csv.
The same metrics can be computed for the predictions of a new run:

    python3 experiments/score_predictions.py --runs runs.csv [--tables]
    python3 experiments/score_predictions.py --runs runs.csv --score my_predictions.csv [more.csv ...]

A predictions file needs the columns canonical_observation_id, treatment and predicted_seconds, and
optionally evaluation.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results/predictions"
THREE = (42, 1234, 31415)
TEN = THREE + (7, 123, 2024, 2718, 5772, 16180, 27182)
MAIN = ("M0", "M1", "G0", "G1")
BASELINES = ("R0", "C0", "A-IBM", "A-Scholten")
COVERED = {"A-Scholten": {"E1": 2289, "E2": 2289, "E3": 2289, "E4": 2251}}  # backends that report CLOPS
DEFAULT = ("M1", "G1", "G1e", "TM_structural", "TG_structural", "TGF_structural")
PRETRAINED = ("M-S", "M-P", "G-S", "G-P")
ROWS = {"E1": 3443, "E2": 3443, "E3": 3443, "E4": 3393}  # test observations of each evaluation
# file, models of each evaluation, training seeds (none for the baselines)
FILES = {
    "tuned.csv": ({"E1": MAIN, "E2": MAIN, "E3": ("M1", "G1")}, TEN),
    "held_out_families.csv": ({"E4": MAIN}, TEN),
    "extended_search.csv": ({"E1": ("G0", "G1"), "E2": ("G0", "G1")}, THREE),
    "default_configuration.csv": (
        {"E1": DEFAULT + ("M1_backend", "M1_log", "TM_backend", "TM_backend_compiled"), "E2": DEFAULT}, THREE),
    "pretraining.csv": ({"E1": PRETRAINED, "E2": PRETRAINED}, TEN),
    "baselines.csv": ({e: BASELINES for e in ROWS}, ()),
}
NAMES = {
    "C0": "Training median", "A-IBM": "IBM usage formula",
    "A-Scholten": "Scholten-style (2,289 runs)",
    "R0": "Qonductor-based regression", "M0": "MLP", "M1": "MLP + shots", "G0": "Graph+MLP", "G1": "Graph+MLP + shots",
    "TM_structural": "Compiled-feature MLP", "TG_structural": "Compiled-DAG Graph+MLP",
    "TGF_structural": "Compiled-DAG + global Graph+MLP",
}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pearson(x: list[float], y: list[float]) -> float:
    if min(x) == max(x) or min(y) == max(y):
        return math.nan  # a constant has no correlation; rounding could give a tiny spread instead of zero
    a, b = mean(x), mean(y)
    spread = math.sqrt(sum((u - a) ** 2 for u in x) * sum((v - b) ** 2 for v in y))
    return sum((u - a) * (v - b) for u, v in zip(x, y)) / spread


def ranks(values: list[float]) -> list[float]:
    """Ranks from 1, with the average rank for ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out, start = [0.0] * len(values), 0
    while start < len(order):
        stop = start
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for k in order[start:stop]:
            out[k] = (start + stop + 1) / 2
        start = stop
    return out


def errors(items) -> dict[str, float]:
    """GB-MAE, MAE, R2 and the correlations of (circuit group, runtime, prediction) triples."""
    groups = defaultdict(list)
    for group, truth, value in items:
        groups[group].append(abs(value - truth))
    center = mean(truth for _, truth, _ in items)
    truths, values = [t for _, t, _ in items], [v for _, _, v in items]
    residual = sum((value - truth) ** 2 for _, truth, value in items)
    total = sum((truth - center) ** 2 for _, truth, _ in items)
    return {"groups": len(groups), "gb_mae_seconds": mean(mean(v) for v in groups.values()),
            "mae_seconds": mean(abs(value - truth) for _, truth, value in items), "r2": 1 - residual / total, "pearson": pearson(values, truths), "spearman": pearson(ranks(values), ranks(truths))}


def metrics(name: str, predictions: list[dict[str, str]], runs: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    """Errors of every evaluation and model, over all runs and by source and backend."""
    cells = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        run = runs[row["canonical_observation_id"]]
        item = (run["circuit_group"], float(run["runtime_seconds"]), float(row["predicted_seconds"]))
        for scope in ("all", f"source={run['source']}", f"backend={run['backend']}"):
            cells[(row.get("evaluation", ""), row["treatment"])][scope].append(item)
    table = []
    for (evaluation, treatment), scopes in cells.items():
        for scope in sorted(scopes):
            e = errors(scopes[scope])
            table.append({"file": name, "evaluation": evaluation, "treatment": treatment, "scope": scope,
                          "runs": str(len(scopes[scope])), "groups": str(e["groups"]),
                          **{k: f"{e[k]:.6f}" for k in ("gb_mae_seconds", "mae_seconds", "r2", "pearson", "spearman")}})
    return table


def check(name: str) -> list[dict[str, str]]:
    """Check the cells, row counts and medians of one prediction file and return its rows."""
    expected, seeds = FILES[name]
    predictions = read(RESULTS / name)
    if {c for c in predictions[0] if c.startswith("seed_")} != {f"seed_{s}" for s in seeds}:
        raise SystemExit(f"{name}: unexpected seed columns")
    cells = defaultdict(set)
    for row in predictions:
        cells[(row["evaluation"], row["treatment"])].add(row["canonical_observation_id"])
        if seeds and float(row["predicted_seconds"]) != statistics.median(float(row[f"seed_{s}"]) for s in seeds):
            raise SystemExit(f"{name}: a prediction is not the median of its seed predictions")
    wanted = {(e, t): COVERED.get(t, ROWS)[e] for e, models in expected.items() for t in models}
    if {k: len(v) for k, v in cells.items()} != wanted or len(predictions) != sum(wanted.values()):
        raise SystemExit(f"{name}: unexpected models or row counts")
    return predictions


def print_tables(table: list[dict[str, str]]) -> None:
    """Print the error tables of the paper from the recomputed metrics."""
    value = {(r["file"], r["evaluation"], r["treatment"], r["scope"]): r for r in table}
    columns = ("gb_mae_seconds", "mae_seconds", "r2")

    def show(title, lines, header):
        print(f"\n{title}\n{'':34s}" + "".join(f"{h:>12s}" for h in header))
        for label, cells in lines:
            print(f"{label:34s}" + "".join(f"{float(c):12.3f}" for c in cells))

    def line(file, treatment, evaluations):
        return NAMES[treatment], [value[(file, e, treatment, "all")][c] for e in evaluations for c in columns]

    order = [("baselines.csv", t) for t in ("C0", "A-IBM", "R0")]
    compiled = [("default_configuration.csv", t) for t in ("TM_structural", "TG_structural", "TGF_structural")]
    head = ("GB-MAE", "MAE", "R2")
    show("Random split (first three columns) and unseen-circuit split",
         [line(f, t, ("E2", "E1")) for f, t in order + [("tuned.csv", t) for t in MAIN] + compiled], head * 2)
    show("Unseen backends", [line(f, t, ("E3",)) for f, t in order + [("tuned.csv", "M1"), ("tuned.csv", "G1")]], head)
    show("Held-out algorithm families", [line(f, t, ("E4",)) for f, t in order + [("held_out_families.csv", t) for t in MAIN]], head)
    corr = [("baselines.csv", t) for t in ("A-IBM", "A-Scholten", "R0")] + [("tuned.csv", t) for t in MAIN]
    places = [("E2", "all"), ("E1", "all"), ("E1", "source=ma_li"), ("E1", "source=qonductor"), ("E1", "source=qpack")]
    for measure in ("pearson", "spearman"):
        show(f"{measure.capitalize()} correlation (sources: unseen-circuit split)",
             [(NAMES[t], [value[(f, e, t, scope)][measure] for e, scope in places]) for f, t in corr],
             ("Random", "Unseen", "Ma-Li", "Qonductor", "QPack"))
    sources = ("ma_li", "qonductor", "qpack")
    for evaluation, title in (("E2", "Random split"), ("E1", "Unseen-circuit split")):
        show(f"{title}: GB-MAE by source",
             [(NAMES[t], [value[(f, evaluation, t, f"source={s}")]["gb_mae_seconds"] for s in sources])
              for f, t in [("baselines.csv", "R0")] + [("tuned.csv", t) for t in MAIN] + compiled], ("Ma-Li", "Qonductor", "QPack"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, help="runs.csv of the public dataset")
    parser.add_argument("--tables", action="store_true", help="print the error tables of the paper (needs --runs)")
    parser.add_argument("--score", type=Path, nargs="+", help="score other predictions files, read as one table (needs --runs)")
    parser.add_argument("--write", action="store_true", help="write metrics.csv instead of checking it")
    args = parser.parse_args()
    if (args.tables or args.score or args.write) and not args.runs:
        parser.error("--tables, --score and --write need --runs")
    runs = {row["run_id"]: row for row in read(args.runs)} if args.runs else {}
    if args.score:
        for r in metrics("", [row for path in args.score for row in read(path)], runs):
            if r["scope"] == "all":
                print(f"{r['evaluation']:4s}{r['treatment']:22s} runs {r['runs']:>5s}  GB-MAE {float(r['gb_mae_seconds']):.3f}  "
                      f"MAE {float(r['mae_seconds']):.3f}  R2 {float(r['r2']):.3f}")
        return 0
    predictions = {name: check(name) for name in FILES}
    print(f"{len(FILES)} prediction files: row counts and seed medians agree")
    if not runs:
        print("give --runs to recompute the errors")
        return 0
    table = [r for name, rows in predictions.items() for r in metrics(name, rows, runs)]
    if args.write:
        with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    elif read(RESULTS / "metrics.csv") != table:
        raise SystemExit("recomputed errors differ from metrics.csv")
    print(f"metrics.csv: {len(table)} rows {'written' if args.write else 'recomputed and equal'}")
    if args.tables:
        print_tables(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
