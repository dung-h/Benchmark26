#!/usr/bin/env python3
"""Compute the analytical estimates of every observation from its compiled circuit and shot count.

Qiskit and QCRE: critical-path duration times shots; QCRE leaves out the readout. Scholten-style:
shots times compiled layer depth divided by CLOPS (circuit layer operations per second), for the
backends that report CLOPS. Nothing is fitted.

    python3 experiments/estimate_analytical.py --output work/analytical.csv [--runs runs.csv]

With --runs, the median overestimate of the Scholten-style estimate is printed by source and shot count.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from benchmark26.data import ARTIFACTS, atomic_csv, rows  # noqa: E402

INPUTS = ARTIFACTS / "postfreeze_unified_analytical_completion_v1"
# CLOPS of the fake backends of qiskit-ibm-runtime 0.49.0: clops_h for kyoto and osaka, clops_v for the others.
# belem, lima and quito report no value.
CLOPS = {"jakarta": 2438, "kyoto": 5000, "lagos": 2741, "manila": 2819, "nairobi": 2645, "osaka": 5000, "perth": 2891}
SHOT_RANGES = ((501, 2000), (2001, 8000), (8001, 20000))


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
        estimates = {"A-Qiskit": float(circuit["hyperq_full_seconds"]) * shots,
                     "A-QCRE": float(circuit["hyperq_unitary_seconds"]) * shots}
        if clops:
            estimates["A-Scholten"] = shots * float(circuit["unitary_depth"]) / clops
        table += [{"treatment": name, "canonical_observation_id": run["canonical_observation_id"], "predicted_seconds": value}
                  for name, value in estimates.items()]
    atomic_csv(args.output, sorted(table, key=lambda r: (r["treatment"], r["canonical_observation_id"])))
    if args.runs:
        truth = {r["run_id"]: r for r in rows(args.runs)}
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
