#!/usr/bin/env python3
"""Check the retrained predictions in results/retrained_*/ and results/tuned_*/ and recompute their error metrics.

Without runtimes this checks the file hashes, the row counts and that each prediction
is the median of its three seed predictions. With the public dataset table it also
recomputes metrics.csv:

    python3 experiments/qpu/verify_retrained.py --runs /path/to/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/retrained_neural"
COMPILED = ROOT / "results/retrained_compiled_mlp"
ABLATION = ROOT / "results/retrained_graph_ablation"
COMPILED_DAG = ROOT / "results/retrained_compiled_dag"
NO_EDGES = ROOT / "results/retrained_graph_no_edges"
PRETRAINING = ROOT / "results/retrained_pretraining"
FAMILY = ROOT / "results/retrained_family_split"
TUNED = ROOT / "results/tuned_neural"
TUNED_FAMILY = ROOT / "results/tuned_family_split"
INPUT_CONTROLS = ROOT / "results/retrained_input_controls"
SEEDS = (42, 1234, 31415)
EXPECTED = {"E1": ("M0", "M1", "G0", "G1"), "E2": ("M0", "M1", "G0", "G1"), "E3": ("M1", "G1")}
PRETRAINED = ("M-S", "M-P", "G-S", "G-P")
# folder, neural cells, neural rows, runs per cell, cells in baselines.csv (no seeds)
SETS = [
    (RESULTS, EXPECTED, 34430, 3443, {}),
    (COMPILED, {"E1": ("TM_structural",), "E2": ("TM_structural",)}, 6886, 3443, {}),
    (ABLATION, {"E1": ("M1", "G1", "G1e"), "E2": ("M1", "G1", "G1e")}, 20658, 3443, {}),
    (COMPILED_DAG, {"E1": ("TG_structural", "TGF_structural"), "E2": ("TG_structural", "TGF_structural")}, 13772, 3443, {}),
    (NO_EDGES, {"E1": ("G1e",), "E2": ("G1e",)}, 6886, 3443, {}),
    (PRETRAINING, {"E1": PRETRAINED, "E2": PRETRAINED}, 27544, 3443, {}),
    (FAMILY, {"E4": ("M0", "M1", "G0", "G1")}, 13572, 3393, {"E4": ("R0", "C0")}),
    (TUNED, EXPECTED, 34430, 3443, {}),
    (TUNED_FAMILY, {"E4": ("M0", "M1", "G0", "G1")}, 13572, 3393, {"E4": ("R0", "C0")}),
    (INPUT_CONTROLS, {"E1": ("M1_backend", "M1_log", "TM_backend", "TM_backend_compiled")}, 13772, 3443, {}),
]


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def metrics(predictions: list[dict[str, str]], runs: dict[str, dict[str, str]], expected: dict) -> list[dict[str, str]]:
    """Return GB-MAE, MAE and R2 for each evaluation and treatment, over all runs and by source and backend."""
    table = []
    for evaluation, treatments in expected.items():
        for treatment in treatments:
            cell = [r for r in predictions if r["evaluation"] == evaluation and r["treatment"] == treatment]
            scopes: dict[str, list] = {"all": []}
            for row in cell:
                run = runs[row["canonical_observation_id"]]
                item = (run["circuit_group"], float(run["runtime_seconds"]), float(row["predicted_seconds"]))
                for scope in ("all", f"source={run['source']}", f"backend={run['backend']}"):
                    scopes.setdefault(scope, []).append(item)
            for scope in sorted(scopes):
                items = scopes[scope]
                groups: dict[str, list[float]] = {}
                for group, truth, value in items:
                    groups.setdefault(group, []).append(abs(value - truth))
                center = mean(truth for _, truth, _ in items)
                residual = sum((value - truth) ** 2 for _, truth, value in items)
                total = sum((truth - center) ** 2 for _, truth, _ in items)
                table.append(
                    {
                        "evaluation": evaluation,
                        "treatment": treatment,
                        "scope": scope,
                        "runs": str(len(items)),
                        "groups": str(len(groups)),
                        "gb_mae_seconds": f"{mean(mean(v) for v in groups.values()):.6f}",
                        "mae_seconds": f"{mean(abs(value - truth) for _, truth, value in items):.6f}",
                        "r2": f"{1 - residual / total:.6f}",
                    }
                )
    return table


def check(folder: Path, expected_cells: dict, row_count: int, per_cell: int, baseline_cells: dict, args) -> None:
    """Check one result folder and recompute its metrics when the runtimes are given."""
    if not args.write:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["files"].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"hash mismatch: {name}")
    predictions = read(folder / "predictions.csv")
    cells: dict[tuple[str, str], set[str]] = {}
    for row in predictions:
        cells.setdefault((row["evaluation"], row["treatment"]), set()).add(row["canonical_observation_id"])
        median = sorted(float(row[f"seed_{seed}"]) for seed in SEEDS)[1]
        if float(row["predicted_seconds"]) != median:
            raise SystemExit("a prediction is not the median of its seed predictions")
    wanted = {(e, t) for e, treatments in expected_cells.items() for t in treatments}
    if set(cells) != wanted or any(len(ids) != per_cell for ids in cells.values()) or len(predictions) != row_count:
        raise SystemExit("unexpected cells or row counts")
    if baseline_cells:
        baselines = read(folder / "baselines.csv")
        test_ids = next(iter(cells.values()))
        for evaluation, treatments in baseline_cells.items():
            for treatment in treatments:
                ids = [r["canonical_observation_id"] for r in baselines if (r["evaluation"], r["treatment"]) == (evaluation, treatment)]
                if len(ids) != per_cell or set(ids) != test_ids:
                    raise SystemExit("baselines.csv does not cover the same test runs")
        predictions = predictions + baselines
        expected_cells = {e: tuple(t) + tuple(baseline_cells.get(e, ())) for e, t in expected_cells.items()}
    if args.runs is None:
        if args.write:
            raise SystemExit("--write needs --runs")
        print(f"{folder.name}: hashes, row counts and seed medians agree (give --runs to recompute metrics)")
        return
    runs = {row["run_id"]: row for row in read(args.runs)}
    computed = metrics(predictions, runs, expected_cells)
    if args.write:
        with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(computed[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(computed)
        return
    saved = read(folder / "metrics.csv")
    if saved != computed:
        raise SystemExit("recomputed metrics differ from metrics.csv")
    print(f"{folder.name}: {len(computed)} metric rows recomputed and equal")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, help="runs.csv of the public dataset")
    parser.add_argument("--write", action="store_true", help="write metrics.csv instead of comparing with it")
    args = parser.parse_args()
    for folder, expected_cells, row_count, per_cell, baseline_cells in SETS:
        check(folder, expected_cells, row_count, per_cell, baseline_cells, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
