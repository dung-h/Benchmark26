#!/usr/bin/env python3
"""Fit the Qonductor-based regression and the training median on every outer fold or held-out case.

The procedure scores all candidates of six model families by their mean R2 over the four inner folds,
refits the best one on the outer training partition and predicts the test rows. The training median
predicts the median label of the outer training partition.

    python3 experiments/train_regression.py --output work/regression [--evals E1,E2,E3]

Finished folds are skipped. `predictions.csv` in the output folder gathers them.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from sklearn.base import clone  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from benchmark26.data import (  # noqa: E402
    ARTIFACTS, STUDY, atomic_csv, load_context, load_targets, parts_for, rows,
)
from benchmark26.regression import fit_one_candidate, source_grids_and_models  # noqa: E402

FEATURES = ("swap", "depth", "num_qubits", "shots", "circuit_count")
CANDIDATES = ARTIFACTS / "real_qpu/qualified_logical_panel/candidates.json"


def load_matrix() -> dict[str, np.ndarray]:
    """The five features of every observation."""
    return {r["canonical_observation_id"]: np.asarray([float(r[k]) for k in FEATURES], dtype=np.float64)
            for r in rows(STUDY / "cohort/native_baseline_features.csv")}


def run_fold(context, fold, matrix, templates, candidates, path, workers) -> str:
    """Select, refit and predict one fold; returns the chosen model family."""
    parts = parts_for(context, fold)
    train, test = sorted(parts["train"]), parts["test"]
    targets = load_targets(train)
    x = {"matrix": np.stack([matrix[c] for c in train]), "id_to_index": {c: i for i, c in enumerate(train)}}
    y = np.asarray([targets[c] for c in train], dtype=np.float64)
    best = {}
    for family in templates:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(
                lambda candidate: fit_one_candidate(family, candidate, x, y, parts["inner_cv"], templates),
                candidates[family],
            ))
        scored = [s for s in scores if s["status"] == "scored"]
        best[family] = max(scored, key=lambda s: (s["mean_inner_r2"], -s["candidate_index"]))
    families = list(templates)
    winner = max(families, key=lambda f: (best[f]["mean_inner_r2"], -families.index(f)))
    model = clone(templates[winner]).set_params(**json.loads(best[winner]["params_json"]))
    with threadpool_limits(limits=1):
        model.fit(x["matrix"], y)
        predicted = model.predict(np.stack([matrix[c] for c in test]))
    median = float(np.median(y))
    atomic_csv(path, [
        {"evaluation": context["evaluation"], "treatment": treatment, "canonical_observation_id": cid, "outer_fold": fold,
         "selected_family": winner if treatment == "R0" else "", "predicted_seconds": float(value)}
        for treatment, values in (("R0", predicted), ("C0", [median] * len(test))) for cid, value in zip(test, values)
    ])
    return winner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evals", default="E1,E2,E3")
    parser.add_argument("--workers", type=int, default=4, help="candidates fitted at the same time")
    args = parser.parse_args()
    templates, _, _ = source_grids_and_models()
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))["candidates"]
    if set(candidates) != set(templates):
        raise SystemExit("candidate families differ from the model families")
    matrix = load_matrix()
    for evaluation in args.evals.split(","):
        context = load_context(evaluation)
        for fold in range(context["case_count"]):
            path = args.output / evaluation / f"fold_{fold}.csv"
            if not path.exists():
                family = run_fold(context, fold, matrix, templates, candidates, path, args.workers)
                print(json.dumps({"done": [evaluation, fold], "selected_family": family}), flush=True)
    atomic_csv(args.output / "predictions.csv", [r for p in sorted(args.output.glob("E*/fold_*.csv")) for r in rows(p)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
