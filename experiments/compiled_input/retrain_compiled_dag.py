#!/usr/bin/env python3
"""Retrain the two compiled-DAG Graph+MLP models on the whole outer-training partition.

train_compiled_dag.py fits each model on inner folds 1-3 and keeps the epoch with the
lowest error on inner fold 0. This script trains the same network with the same seed on
all four inner folds for that number of epochs, refits the global-feature and node-feature
standardization on those rows and predicts the outer test rows with the final weights,
as retrain_structural_mlp.py does for the compiled-feature MLP.

    B26_RUN_DIR=/path/to/compiled_run B26_GRAPH_MODE=train \
        python3 experiments/compiled_input/retrain_compiled_dag.py --output /path/to/out [--cell E1:0:TG_structural:42]

Completed cells are skipped. Test labels are never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/qpu")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import experiments.compiled_input.train_compiled_dag as tcd  # noqa: E402
from benchmark26 import mali_training as base  # noqa: E402
from benchmark26.gpu_lease import acquire_gpu_lease  # noqa: E402
from core import atomic_csv, atomic_json, load_context, load_targets, parts_for  # noqa: E402
from experiments.compiled_input.compact_gpu import CompactCache  # noqa: E402
from experiments.compiled_input.dynamic_batch import partition, train_step  # noqa: E402

ARMS = ("TG_structural", "TGF_structural")
SEEDS = (42, 1234, 31415)
NODE_BUDGET, EDGE_BUDGET = 600000, 800000


def selected_epochs(evaluation: str, fold: int, arm: str, seed: int) -> int:
    """Number of epochs up to and including the selected epoch of the original cell."""
    done = tcd.O / "training" / evaluation / f"fold_{fold}" / arm / f"seed_{seed}" / "complete.json"
    history = json.loads(done.read_text())["history"]
    return int(history[-1]["best_epoch"])


def retrain_cell(evaluation, fold, arm, seed, shared, output: Path) -> dict:
    folder = output / evaluation / f"fold_{fold}" / arm / f"seed_{seed}"
    if (folder / "manifest.json").exists():
        return json.loads((folder / "manifest.json").read_text())
    context, mapping, glob, draft, sizes = shared
    epochs = selected_epochs(evaluation, fold, arm, seed)
    parts = parts_for(context, fold)
    train, test = list(parts["train"]), list(parts["test"])
    if set(train) & set(test):
        raise RuntimeError("test_row_in_training_rows")
    targets = load_targets(train)
    obs_sizes = {c: sizes[mapping[c]] for c in context["all_ids"]}
    _, index, x, mean, std, valid, *_ = tcd.prep_fold(context, {"fit": train}, mapping, glob, draft, arm)
    base.seed_all(seed)
    model_class, _ = base.load_pinned_model()
    model = base.make_model(model_class, "mali_full_features_graph", x.shape[1]).cuda()
    model.mask = model.mask.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0001)
    cache = CompactCache(tcd.P, mapping, mean, std, valid)
    folder.mkdir(parents=True, exist_ok=True)
    seconds = []
    for epoch in range(epochs):
        tick = time.monotonic()
        model.train()
        order = np.random.default_rng(int(base.stable_hash([fold, seed, epoch])[:16], 16)).permutation(len(train))
        ordered = [train[int(j)] for j in order]
        for start in range(0, len(ordered), 32):
            def loss(group):
                pred = model(cache.batch(group, x, index)).reshape(-1)
                truth = torch.tensor([targets[c] for c in group], device="cuda:0")
                return torch.nn.functional.mse_loss(pred, truth, reduction="sum")
            train_step(model, optimizer, ordered[start:start + 32], obs_sizes, NODE_BUDGET, EDGE_BUDGET, loss, torch)
        seconds.append(time.monotonic() - tick)
        atomic_json(folder / "progress.json", {"epoch": epoch + 1, "of": epochs, "epoch_seconds": seconds[-1]})
        print(json.dumps({"cell": [evaluation, fold, arm, seed], "epoch": epoch + 1, "of": epochs,
                          "seconds": round(seconds[-1], 1)}), flush=True)
    model.eval()
    predictions = []
    with torch.no_grad():
        for group in partition(test, obs_sizes, NODE_BUDGET, EDGE_BUDGET):
            values = model(cache.batch(group, x, index)).reshape(-1).cpu().numpy()
            if not np.all(np.isfinite(values)):
                raise RuntimeError("nonfinite_prediction")
            predictions += [{"canonical_observation_id": c, "evaluation": evaluation, "outer_fold": fold, "treatment": arm,
                             "seed": seed, "predicted_seconds": float(v)} for c, v in zip(group, values)]
    atomic_csv(folder / "predictions.csv", predictions)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, folder / "weights.pt")
    result = {"evaluation": evaluation, "fold": fold, "treatment": arm, "seed": seed, "epochs": epochs,
              "training_rows": len(train), "test_rows": len(test), "epoch_seconds_sum": sum(seconds),
              "torch": torch.__version__, "test_labels_loaded": False}
    atomic_json(folder / "manifest.json", result)
    del model, optimizer, cache
    torch.cuda.empty_cache()
    return result


def collect(output: Path) -> list[dict]:
    """One row per observation, evaluation and arm: the three seed predictions and their median."""
    table = []
    for evaluation in ("E1", "E2"):
        for arm in ARMS:
            seeds: dict[str, dict[int, str]] = {}
            folds: dict[str, str] = {}
            for fold in range(5):
                for seed in SEEDS:
                    with (output / evaluation / f"fold_{fold}" / arm / f"seed_{seed}" / "predictions.csv").open() as s:
                        for row in csv.DictReader(s):
                            seeds.setdefault(row["canonical_observation_id"], {})[seed] = row["predicted_seconds"]
                            folds[row["canonical_observation_id"]] = row["outer_fold"]
            for cid in sorted(seeds):
                v = seeds[cid]
                table.append({"evaluation": evaluation, "treatment": arm, "canonical_observation_id": cid,
                              "outer_fold": folds[cid], **{f"seed_{s}": v[s] for s in SEEDS},
                              "predicted_seconds": repr(sorted(float(v[s]) for s in SEEDS)[1])})
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell", action="append", help="train only this cell, written E1:0:TG_structural:42")
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.collect:
        atomic_csv(args.collect, collect(output))
        return 0
    cells = [(e, f, a, s) for e in ("E1", "E2") for f in range(5) for a in ARMS for s in SEEDS]
    if args.cell:
        cells = [(e, int(f), a, int(s)) for e, f, a, s in (t.split(":") for t in args.cell)]
    mapping = json.loads((tcd.O / "physical_mapping.json").read_text())
    with (tcd.O / "structural_features_draft.csv").open() as stream:
        draft = {r["canonical_observation_id"]: r for r in csv.DictReader(stream)}
    glob, sizes = {}, {}
    for key in set(mapping.values()):
        with np.load(tcd.P / f"{key}.npz", allow_pickle=False) as z:
            glob[key] = z["compiled_global"].astype(np.float64)
            sizes[key] = (len(z["node_type"]), z["edge_index"].shape[1])
    lease = acquire_gpu_lease("retrain-compiled-dag")
    try:
        base.validate_gpu_budget(torch, budget_gib=12, reserve_gib=4)
        contexts = {}
        for evaluation, fold, arm, seed in cells:
            if evaluation not in contexts:
                contexts[evaluation] = load_context(evaluation, include_targets=False)[0]
            result = retrain_cell(evaluation, fold, arm, seed, (contexts[evaluation], mapping, glob, draft, sizes), output)
            print(json.dumps({"done": result}), flush=True)
    finally:
        lease.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
