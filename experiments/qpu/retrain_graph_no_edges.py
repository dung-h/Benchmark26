#!/usr/bin/env python3
"""Train Graph+MLP with shots without edges, by the same procedure as the model with edges.

The only change from the graph model with shots (G1) is an empty edge list; node features,
including the position of each operation in the circuit, are unchanged. For each outer
partition the network is fitted on inner folds 1-3 for 500 epochs and the earliest epoch
with the lowest error on inner fold 0 is recorded. It is then trained anew on all four
inner folds for that number of epochs, with the feature transforms refitted, and predicts
the outer test rows. E1 and E2, 30 cells. Published predictions are in
results/retrained_graph_no_edges/; the model with edges is G1 in results/retrained_neural/.

    python3 experiments/qpu/retrain_graph_no_edges.py --output /path/to/out [--cell E1:0:42]

Completed cells are skipped. Test labels are never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repository root
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import train_neural as tn  # noqa: E402
from core import atomic_csv, atomic_json, load_context, load_targets, parts_for  # noqa: E402

TREATMENT = "G1e"
EVALUATIONS = ("E1", "E2")
CACHE_GIB = 4
tn.METHODS[TREATMENT] = {**tn.METHODS["G1"], "method": "expansion_graph_mlp_no_edges_plus_shots"}


class NoEdgeCache(tn.ExampleCache):
    """Example cache that returns every graph with an empty edge list."""

    def get(self, cid, variant=None):
        value = super().get(cid, variant)
        if value.edge_index.numel():
            value = value.clone()
            value.edge_index = value.edge_index.new_empty((2, 0))
            key = (cid, self.treatment)
            if key in self.items:
                self.items[key] = (value, self.items[key][1])
        return value


def epoch_order(ids, fold: int, seed: int, epoch: int) -> list:
    order = np.random.default_rng(int(tn.base.stable_hash([fold, seed, epoch])[:16], 16)).permutation(len(ids))
    return [ids[int(j)] for j in order]


def setup(context, fit_ids, fold: int, seed: int, torch):
    transform = tn.fit_transform(context, {"fit": fit_ids}, fold)
    model, _, _ = tn.make_model(TREATMENT, transform, seed, torch)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0001)
    return model, optimizer, NoEdgeCache(context, transform, TREATMENT, CACHE_GIB * 1024**3)


def train_epoch(model, optimizer, cache, ids, targets, torch) -> None:
    spec = tn.METHODS[TREATMENT]
    model.train()
    losses = [
        tn.batching.loss_step(model, optimizer, ids[start : start + tn.EFFECTIVE_BATCH], spec["internal"],
                              tn.NODE_BUDGET, cache, targets, torch)
        for start in range(0, len(ids), tn.EFFECTIVE_BATCH)
    ]
    if not all(math.isfinite(value) for value in losses):
        raise RuntimeError("nonfinite_loss")


def validation_mse(model, cache, context, ids, targets, torch) -> float:
    spec = tn.METHODS[TREATMENT]
    model.eval()
    total = 0.0
    with torch.no_grad():
        for group in tn.batching.physical_groups(ids, context["ledger"], tn.NODE_BUDGET, spec["graph"]):
            batch = tn.base._batch_to_device([cache.get(cid) for cid in group], "cuda:0", spec["graph"])
            prediction = tn.base._prediction(model, batch)
            truth = torch.tensor([targets[cid] for cid in group], dtype=torch.float32, device="cuda:0")
            total += float(torch.nn.functional.mse_loss(prediction, truth, reduction="sum").cpu())
    return total / len(ids)


def select_epoch(context, fold: int, seed: int, folder: Path, torch, max_epochs: int) -> dict:
    """Fit on the inner training folds and return the epoch with the lowest validation error."""
    done = folder / "selection.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    parts = parts_for(context, fold)
    targets = load_targets(parts["train"])
    model, optimizer, cache = setup(context, parts["fit"], fold, seed, torch)
    history, best, best_epoch = [], float("inf"), 0
    for epoch in range(max_epochs):
        train_epoch(model, optimizer, cache, epoch_order(parts["fit"], fold, seed, epoch), targets, torch)
        value = validation_mse(model, cache, context, parts["validation"], targets, torch)
        if value < best:
            best, best_epoch = value, epoch + 1
        history.append(value)
    result = {"best_epoch": best_epoch, "best_validation_mse": best, "epochs": max_epochs,
              "first_validation_mse": history[:2]}
    if max_epochs == tn.EPOCHS:
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(done, result)
    return result


def retrain_cell(context, fold: int, seed: int, output: Path, torch) -> None:
    """Select the epoch, train on the whole outer-training partition and save the test predictions."""
    folder = output / context["evaluation"] / f"fold_{fold}" / f"seed_{seed}"
    if (folder / "manifest.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    epochs = select_epoch(context, fold, seed, folder, torch, tn.EPOCHS)["best_epoch"]
    parts = parts_for(context, fold)
    ids, test = list(parts["train"]), list(parts["test"])
    if set(ids) & set(test):
        raise RuntimeError("test_row_in_training_rows")
    targets = load_targets(ids)
    model, optimizer, cache = setup(context, ids, fold, seed, torch)
    for epoch in range(epochs):
        train_epoch(model, optimizer, cache, epoch_order(ids, fold, seed, epoch), targets, torch)
    model.eval()
    predictions = []
    with torch.no_grad():
        for cid in test:
            batch = tn.base._batch_to_device([cache.get(cid)], "cuda:0", True)
            value = float(tn.base._prediction(model, batch).detach().cpu().reshape(-1)[0])
            if not math.isfinite(value):
                raise RuntimeError("nonfinite_prediction")
            predictions.append({"canonical_observation_id": cid, "outer_fold": fold, "treatment": TREATMENT,
                                "seed": seed, "predicted_seconds": value, "epochs": epochs})
    atomic_csv(folder / "predictions.csv", predictions)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, folder / "weights.pt")
    atomic_json(folder / "manifest.json", {"epochs": epochs, "training_rows": len(ids), "test_rows": len(test)})


def collect(output: Path) -> list[dict]:
    """Return one row per observation and evaluation: the three seed predictions and their median."""
    table = []
    for evaluation in EVALUATIONS:
        seeds: dict[str, dict[int, str]] = {}
        folds: dict[str, str] = {}
        for fold in range(5):
            for seed in tn.SEEDS:
                path = output / evaluation / f"fold_{fold}" / f"seed_{seed}" / "predictions.csv"
                with path.open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        cid = row["canonical_observation_id"]
                        seeds.setdefault(cid, {})[seed] = row["predicted_seconds"]
                        folds[cid] = row["outer_fold"]
        for cid in sorted(seeds):
            values = seeds[cid]
            table.append({
                "evaluation": evaluation, "treatment": TREATMENT, "canonical_observation_id": cid,
                "outer_fold": folds[cid], **{f"seed_{seed}": values[seed] for seed in tn.SEEDS},
                "predicted_seconds": repr(sorted(float(values[seed]) for seed in tn.SEEDS)[1]),
            })
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True, help="directory for the cells")
    parser.add_argument("--cell", action="append", help="train only this cell, written E1:0:42 (repeatable)")
    parser.add_argument("--collect", type=Path, help="write the predictions of all finished cells to this CSV")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.collect:
        atomic_csv(args.collect, collect(output))
        return 0
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_required")
    torch.set_num_threads(4)
    cells = [(e, f, s) for e in EVALUATIONS for f in range(5) for s in tn.SEEDS]
    if args.cell:
        cells = [(e, int(f), int(s)) for e, f, s in (text.split(":") for text in args.cell)]
    contexts = {}
    for evaluation, fold, seed in cells:
        if evaluation not in contexts:
            contexts[evaluation] = load_context(evaluation, include_targets=False)[0]
        retrain_cell(contexts[evaluation], fold, seed, output, torch)
        print(json.dumps({"done": [evaluation, fold, seed]}), flush=True)
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
