#!/usr/bin/env python3
"""Train MLP and Graph+MLP with shots, and Graph+MLP without edges, with the default configuration.

The models are M1, G1 and G1e; G1e has the same inputs as G1 but an empty edge list. For each outer
fold a network is fitted on inner folds 1-3 for 500 epochs, and the earliest epoch with the lowest
error on inner fold 0 is recorded. The network is then trained anew on the whole outer training
partition for that number of epochs, with the feature transforms refitted, and predicts the test rows.

    python3 experiments/default_configuration.py --output work/default [--cell E1:0:M1:42]

Finished cells are skipped. `predictions.csv` in the output folder gathers the finished cells.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from benchmark26 import neural  # noqa: E402
from benchmark26.data import atomic_csv, atomic_json, load_context, load_targets, parts_for, rows  # noqa: E402

SEEDS = (42, 1234, 31415)
MODELS = ("M1", "G1", "G1e")
CELLS = [(e, f, m, s) for e in ("E1", "E2") for f in range(5) for m in MODELS for s in SEEDS]
BATCH = 32


class NoEdgeCache(neural.ExampleCache):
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


class Run:
    """One network: model, optimiser and transformed examples for a set of training rows."""

    def __init__(self, context, name, fold, seed, ids, targets, torch):
        self.context, self.fold, self.seed, self.ids, self.targets, self.torch = context, fold, seed, ids, targets, torch
        self.treatment = "M1" if name == "M1" else "G1"
        self.spec = neural.METHODS[self.treatment]
        self.node_limit = neural.NODE_BUDGET if self.spec["graph"] else 0
        transform = neural.fit_transform(context, {"fit": ids}, fold)
        self.model = neural.build_model(self.treatment, transform, seed, torch)[0]
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0005, weight_decay=0.0001)
        cache = NoEdgeCache if name == "G1e" else neural.ExampleCache
        self.cache = cache(context, transform, self.treatment, neural.CACHE_GIB * 1024**3)

    def train_epoch(self, epoch: int) -> None:
        self.model.train()
        seed = int(neural.stable_hash([self.fold, self.seed, epoch])[:16], 16)
        ordered = [self.ids[int(j)] for j in np.random.default_rng(seed).permutation(len(self.ids))]
        for start in range(0, len(ordered), BATCH):
            loss = neural.loss_step(self.model, self.optimizer, ordered[start : start + BATCH], self.spec["internal"],
                                    self.node_limit, self.cache, self.targets, self.torch)
            if not math.isfinite(loss):
                raise RuntimeError("nonfinite_loss")

    def predict(self, group):
        batch = neural._batch_to_device([self.cache.get(cid) for cid in group], "cuda:0", self.spec["graph"])
        return neural._prediction(self.model, batch)

    def validation_mse(self, ids) -> float:
        self.model.eval()
        total = 0.0
        with self.torch.no_grad():
            for group in neural.physical_groups(ids, self.context["ledger"], self.node_limit, self.spec["graph"]):
                truth = self.torch.tensor([self.targets[c] for c in group], dtype=self.torch.float32, device="cuda:0")
                total += float(self.torch.nn.functional.mse_loss(self.predict(group), truth, reduction="sum").cpu())
        return total / len(ids)


def select_epoch(context, fold, name, seed, targets, torch, max_epochs=neural.EPOCHS) -> tuple[int, list[float]]:
    """Fit on inner folds 1-3 and return the epoch with the lowest error on inner fold 0, and all errors."""
    parts = parts_for(context, fold)
    run = Run(context, name, fold, seed, parts["fit"], targets, torch)
    history = []
    for epoch in range(max_epochs):
        run.train_epoch(epoch)
        history.append(run.validation_mse(parts["validation"]))
    return history.index(min(history)) + 1, history


def train_cell(context, fold, name, seed, output: Path, torch) -> None:
    """Select the epoch, train on the whole outer training partition and save the test predictions."""
    folder = output / context["evaluation"] / f"fold_{fold}" / name / f"seed_{seed}"
    if (folder / "predictions.csv").exists():
        return
    parts = parts_for(context, fold)
    targets = load_targets(parts["train"])
    chosen = folder / "epochs.json"
    if not chosen.exists():
        epochs, history = select_epoch(context, fold, name, seed, targets, torch)
        atomic_json(chosen, {"epochs": epochs, "validation_mse": history})
    epochs = json.loads(chosen.read_text(encoding="utf-8"))["epochs"]
    run = Run(context, name, fold, seed, parts["train"], targets, torch)
    for epoch in range(epochs):
        run.train_epoch(epoch)
    run.model.eval()
    with torch.no_grad():
        values = [float(run.predict([cid]).detach().cpu().reshape(-1)[0]) for cid in parts["test"]]
    atomic_csv(folder / "predictions.csv", [
        {"evaluation": context["evaluation"], "treatment": name, "canonical_observation_id": cid, "outer_fold": fold,
         "seed": seed, "predicted_seconds": value}
        for cid, value in zip(parts["test"], values)
    ])


def collect(output: Path) -> None:
    """Gather the finished cells: one row per observation with its seed predictions and their median."""
    table: dict[tuple, dict] = {}
    for path in sorted(output.glob("E*/fold_*/*/seed_*/predictions.csv")):
        for r in rows(path):
            key = (r["evaluation"], r["treatment"], r["canonical_observation_id"])
            row = table.setdefault(key, {"evaluation": key[0], "treatment": key[1], "canonical_observation_id": key[2],
                                         "outer_fold": r["outer_fold"]})
            row[f"seed_{r['seed']}"] = r["predicted_seconds"]
    names = [f"seed_{s}" for s in SEEDS]
    done = [{**r, "predicted_seconds": statistics.median(float(r[n]) for n in names)} for r in table.values()
            if all(n in r for n in names)]
    if done:
        atomic_csv(output / "predictions.csv", done)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell", action="append", help="train only this cell, written E1:0:M1:42 (repeatable)")
    args = parser.parse_args()
    cells = CELLS
    if args.cell:
        cells = [(e, int(f), m, int(s)) for e, f, m, s in (text.split(":") for text in args.cell)]
        if not set(cells) <= set(CELLS):
            parser.error("unknown cell")
    import torch

    contexts = {}
    for evaluation, fold, name, seed in cells:
        if evaluation not in contexts:
            contexts[evaluation] = load_context(evaluation)
        train_cell(contexts[evaluation], fold, name, seed, args.output, torch)
        print(json.dumps({"done": [evaluation, fold, name, seed]}), flush=True)
        torch.cuda.empty_cache()
    collect(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
