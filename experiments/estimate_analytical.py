#!/usr/bin/env python3
"""Compute the analytical estimates of every observation from its compiled circuit and shot count.

IBM usage formula: 2 s + shots x (250 us + critical-path duration of the circuit, readout included), from
https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimate-job-run-time. Scholten-style: shots times
compiled layer depth divided by CLOPS (circuit layer operations per second), for the backends that report
CLOPS. Nothing is fitted.

    python3 experiments/estimate_analytical.py --output work/analytical.csv [--runs runs.csv]

With --runs, the script prints how the estimates compare with the runtimes: the error of both on the runs with
CLOPS, the growth and mean shortfall of the IBM formula, and the median overestimate of the Scholten-style one.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from benchmark26.data import ARTIFACTS, atomic_csv, rows  # noqa: E402

INPUTS = ARTIFACTS / "postfreeze_unified_analytical_completion_v1"
# CLOPS of the fake backends of qiskit-ibm-runtime 0.49.0: clops_h for kyoto and osaka, clops_v for the others.
# belem, lima and quito report no value.
CLOPS = {"jakarta": 2438, "kyoto": 5000, "lagos": 2741, "manila": 2819, "nairobi": 2645, "osaka": 5000, "perth": 2891}
# documented overhead per job, and default delay between shots of all ten backends
OVERHEAD_SECONDS, REPETITION_DELAY_SECONDS = 2.0, 250e-6
SHOT_RANGES = ((501, 2000), (2001, 8000), (8001, 20000))


def compare(table: list[dict], truth: dict[str, dict[str, str]]) -> None:
    """Print the error of both estimates on the runs with CLOPS, and what the IBM formula misses."""
    estimate = defaultdict(dict)
    for r in table:
        estimate[r["treatment"]][r["canonical_observation_id"]] = float(r["predicted_seconds"])
    runtime = {i: float(truth[i]["runtime_seconds"]) for i in estimate["A-IBM"]}
    for name, values in estimate.items():
        groups = defaultdict(list)
        for i in estimate["A-Scholten"]:
            groups[truth[i]["circuit_group"]].append(abs(values[i] - runtime[i]))
        print(f"{name:10s} GB-MAE on the {len(estimate['A-Scholten'])} runs with CLOPS: "
              f"{statistics.mean(statistics.mean(g) for g in groups.values()):.2f} s")
    ids = sorted(runtime)
    delay = np.array([float(truth[i]["shots"]) * REPETITION_DELAY_SECONDS for i in ids])
    circuit = np.array([estimate["A-IBM"][i] for i in ids]) - OVERHEAD_SECONDS - delay
    design = np.column_stack([np.ones(len(ids)), circuit, delay])
    fit = np.linalg.lstsq(design, np.array([runtime[i] for i in ids]), rcond=None)[0]
    print(f"runtime regressed on circuit durations and delays: coefficients {fit[1]:.2f} and {fit[2]:.2f}")
    for source in sorted({truth[i]["source"] for i in ids}):
        print(f"{source:10s} mean runtime minus IBM estimate: "
              f"{statistics.mean(runtime[i] - estimate['A-IBM'][i] for i in ids if truth[i]['source'] == source):.1f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, help="runs.csv of the public dataset")
    args = parser.parse_args()
    circuits = {(r["graph_file"], r["snapshot_id"]): r for r in rows(INPUTS / "raw_features.csv")}
    table = []
    for run in rows(INPUTS / "lineage.csv"):
        circuit = circuits[(run["graph_file"], run["snapshot_id"])]
        shots, clops = float(run["shots"]), CLOPS.get(run["backend"].removeprefix("ibm_"))
        duration = float(circuit["hyperq_full_seconds"])
        estimates = {"A-IBM": OVERHEAD_SECONDS + shots * (REPETITION_DELAY_SECONDS + duration)}
        if clops:
            estimates["A-Scholten"] = shots * float(circuit["unitary_depth"]) / clops
        table += [{"treatment": name, "canonical_observation_id": run["canonical_observation_id"], "predicted_seconds": value}
                  for name, value in estimates.items()]
    atomic_csv(args.output, sorted(table, key=lambda r: (r["treatment"], r["canonical_observation_id"])))
    if args.runs:
        truth = {r["run_id"]: r for r in rows(args.runs)}
        compare(table, truth)
        ratios = defaultdict(list)
        for r in table:
            run = truth[r["canonical_observation_id"]]
            for low, high in SHOT_RANGES:
                if r["treatment"] == "A-Scholten" and low <= int(run["shots"]) <= high:
                    ratios[(run["source"], low, high)].append(r["predicted_seconds"] / float(run["runtime_seconds"]))
        for (source, low, high), values in sorted(ratios.items()):
            print(f"{source:10s} {low:>5d}-{high:<6d} runs {len(values):4d}  median ratio {statistics.median(values):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
