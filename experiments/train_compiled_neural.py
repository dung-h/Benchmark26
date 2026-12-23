#!/usr/bin/env python3
"""Train the three models that take the compiled circuit, with the default configuration.

TM_structural   MLP on 51 logical and 51 compiled global features and 18 circuit descriptors
TG_structural   Graph+MLP on the graph of the compiled circuit and the 51 logical features
TGF_structural  TG_structural with the 69 compiled values added to its global features

All take log(1 + shots). For each outer fold a network is fitted on inner folds 1-3 for at most 500
epochs, and the epoch with the lowest error on inner fold 0 is recorded; fitting ends after 50 epochs
without improvement. The network is then trained anew on the whole outer training partition for that
number of epochs and predicts the test rows.

    python3 experiments/train_compiled_neural.py --inputs work/compiled_inputs --output work/compiled [--cell E1:0:TM_structural:42]

Finished cells are skipped. `predictions.csv` in the output folder gathers the finished cells.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from benchmark26 import neural  # noqa: E402
from benchmark26.data import atomic_csv, atomic_json, load_context, load_targets, parts_for, rows  # noqa: E402
from train_default_neural import SEEDS, collect  # noqa: E402

MODELS = ("TM_structural", "TG_structural", "TGF_structural")
CELLS = [(e, f, m, s) for e in ("E1", "E2") for f in range(5) for m in MODELS for s in SEEDS]
MAX_EPOCHS, PATIENCE, BATCH = 500, 50, 32
NODE_BUDGET, EDGE_BUDGET = 600000, 800000  # per GPU batch
DESCRIPTORS = (
    "count_rz", "count_sx", "count_x", "count_ecr", "count_cz", "count_measure", "count_reset", "count_delay",
    "count_barrier", "count_other", "count_total", "count_two_qubit", "active_qubits", "depth_1q", "depth_2q",
    "unitary_depth", "hyperq_full_seconds", "hyperq_unitary_seconds",
)
FIELDS = ("node_type", "wire0", "wire1", "t1_0", "t2_0", "t1_1", "t2_1", "node_index", "edge_index")


class Inputs:
    """Compiled inputs of all observations; graphs are loaded when a graph model needs them."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.observation = {r["canonical_observation_id"]: r for r in rows(folder / "observations.csv")}
        self.features, self.sizes, self.sums, self.graphs = {}, {}, {}, {}
        for key in sorted({r["graph"] for r in self.observation.values()}):
            with np.load(folder / "graphs" / f"{key}.npz", allow_pickle=False) as data:
                self.features[key] = data["compiled_global"].astype(np.float64)
                self.sizes[key] = (len(data["node_type"]), data["edge_index"].shape[1])
            self.sums[key] = json.loads((folder / "graphs" / f"{key}.json").read_text())

    def load_graphs(self) -> None:
        for key in self.sizes:
            if key not in self.graphs:
                with np.load(self.folder / "graphs" / f"{key}.npz", allow_pickle=False) as data:
                    self.graphs[key] = {name: data[name].copy() for name in FIELDS}

    def row(self, context, cid: str, name: str) -> list[float]:
        values = [float(context["ledger"][cid][f"global_{j:02d}"]) for j in range(51)]
        if name != "TG_structural":
            source = self.observation[cid]
            values += self.features[source["graph"]].tolist() + [np.log1p(float(source[k])) for k in DESCRIPTORS]
        return values + [np.log1p(float(context["runs_by_id"][cid]["shots"]))]


def split_batch(ids, sizes, node_budget, edge_budget):
    """Yield groups of ids in order whose graphs fit the budgets; a larger graph forms its own group."""
    group, nodes, edges = [], 0, 0
    for cid in ids:
        n, e = sizes[cid]
        if group and (nodes + n > node_budget or edges + e > edge_budget):
            yield group
            group, nodes, edges = [], 0, 0
        group.append(cid)
        nodes, edges = nodes + n, edges + e
        if n > node_budget or e > edge_budget:
            yield group
            group, nodes, edges = [], 0, 0
    if group:
        yield group


class Run:
    """One network with its standardized inputs, fitted on the given rows."""

    def __init__(self, inputs: Inputs, context, name, fold, seed, ids, targets):
        self.fold, self.seed, self.ids, self.targets, self.inputs = fold, seed, ids, targets, inputs
        self.graph = name != "TM_structural"
        everything = sorted(context["all_ids"])
        self.index = {cid: i for i, cid in enumerate(everything)}
        x = np.asarray([inputs.row(context, cid, name) for cid in everything], dtype=np.float64)
        fitted = x[[self.index[c] for c in ids]]
        mean, std = fitted.mean(0), fitted.std(0, ddof=1)
        keep = std > 1e-6
        x[:, keep] = (x[:, keep] - mean[keep]) / std[keep]
        x[:, ~keep] = 0
        self.x = x.astype(np.float32)
        neural.seed_all(seed)
        model_class, _ = neural.load_pinned_model()
        self.model = neural.make_model(model_class, "mali_full_features_graph" if self.graph else "mali_full_features_mlp",
                                       self.x.shape[1]).cuda()
        if self.graph:
            self.model.mask = self.model.mask.cuda()
            self.key = {cid: r["graph"] for cid, r in inputs.observation.items()}
            self.sizes = {cid: inputs.sizes[self.key[cid]] for cid in everything}
            self.standardize_nodes()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0005, weight_decay=0.0001)

    def standardize_nodes(self) -> None:
        self.inputs.load_graphs()
        count, total, squares = 0, np.zeros(178), np.zeros(178)
        for cid in self.ids:
            sums = self.inputs.sums[self.key[cid]]
            count, total, squares = count + sums["count"], total + sums["sum"], squares + sums["sumsq"]
        mean = total / count
        std = np.sqrt(np.maximum((squares - count * mean * mean) / (count - 1), 0))
        valid = std > 1e-6
        self.node_mean = torch.as_tensor(mean.astype(np.float32), device="cuda")
        self.node_std = torch.as_tensor(np.where(valid, std.astype(np.float32), 1).astype(np.float32), device="cuda")
        self.node_unused = torch.as_tensor(~valid, device="cuda")

    def batch(self, ids) -> Data:
        features = torch.from_numpy(self.x[[self.index[c] for c in ids]]).cuda()
        if not self.graph:
            return Data(global_features=features, x=torch.empty((0, 178), device="cuda"),
                        edge_index=torch.empty((2, 0), dtype=torch.long, device="cuda"))
        graphs = [self.inputs.graphs[self.key[c]] for c in ids]
        counts = [len(g["node_type"]) for g in graphs]

        def column(name, dtype):
            return torch.from_numpy(np.concatenate([g[name] for g in graphs]).astype(dtype)).cuda()

        nodes = torch.arange(sum(counts), device="cuda")
        x = torch.zeros((sum(counts), 178), dtype=torch.float32, device="cuda")
        x[nodes, column("node_type", np.int64)] = 1
        for name in ("wire0", "wire1"):
            wire = column(name, np.int64)
            used = wire != 255
            x[nodes[used], 46 + wire[used]] = 1
        for position, name in enumerate(("t1_0", "t2_0", "t1_1", "t2_1", "node_index"), 173):
            x[:, position] = column(name, np.float32)
        x.sub_(self.node_mean).div_(self.node_std)
        x[:, self.node_unused] = 0
        offsets = np.cumsum([0] + counts[:-1])
        edges = np.concatenate([g["edge_index"].astype(np.int64) + o for g, o in zip(graphs, offsets)], axis=1)
        member = torch.repeat_interleave(torch.arange(len(ids), device="cuda"), torch.tensor(counts, device="cuda"))
        return Data(x=x, edge_index=torch.from_numpy(edges).cuda(), batch=member, global_features=features)

    def truth(self, ids):
        return torch.tensor([self.targets[c] for c in ids], dtype=torch.float32, device="cuda")

    def groups(self, ids):
        if self.graph:
            return list(split_batch(ids, self.sizes, NODE_BUDGET, EDGE_BUDGET))
        return [ids[j : j + 128] for j in range(0, len(ids), 128)]

    def step(self, ids) -> None:
        """One optimizer step. If the GPU runs out of memory, the whole batch is repeated in smaller groups."""
        groups = self.groups(ids)
        states = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            torch.cuda.set_rng_state_all(states[3])
            try:
                for group in groups:
                    predicted = self.model(self.batch(group)).reshape(-1)
                    if self.graph:
                        loss = torch.nn.functional.mse_loss(predicted, self.truth(group), reduction="sum") / len(ids)
                    else:
                        loss = torch.nn.functional.mse_loss(predicted, self.truth(group))
                    loss.backward()
                self.optimizer.step()
                return
            except torch.cuda.OutOfMemoryError:
                predicted = loss = None
                self.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if all(len(g) == 1 for g in groups):
                    raise
                groups = [half for g in groups for half in (g[: len(g) // 2], g[len(g) // 2 :]) if half]

    def train_epoch(self, epoch: int) -> None:
        self.model.train()
        seed = int(neural.stable_hash([self.fold, self.seed, epoch])[:16], 16)
        ordered = [self.ids[int(j)] for j in np.random.default_rng(seed).permutation(len(self.ids))]
        for start in range(0, len(ordered), BATCH):
            self.step(ordered[start : start + BATCH])

    def predict(self, ids) -> dict[str, float]:
        self.model.eval()
        with torch.no_grad():
            return {c: float(v) for group in self.groups(ids)
                    for c, v in zip(group, self.model(self.batch(group)).reshape(-1).cpu().numpy())}

    def validation_mse(self, ids) -> float:
        self.model.eval()
        with torch.no_grad():
            total = sum(float(((self.model(self.batch(g)).reshape(-1) - self.truth(g)) ** 2).sum()) for g in self.groups(ids))
        return total / len(ids)


def select_epoch(inputs, context, fold, name, seed, targets, max_epochs=MAX_EPOCHS) -> tuple[int, list[float]]:
    """Fit on inner folds 1-3 and return the epoch with the lowest error on inner fold 0, and all errors."""
    parts = parts_for(context, fold)
    run = Run(inputs, context, name, fold, seed, parts["fit"], targets)
    history: list[float] = []
    for epoch in range(max_epochs):
        run.train_epoch(epoch)
        history.append(run.validation_mse(parts["validation"]))
        if epoch - history.index(min(history)) >= PATIENCE:
            break
    return history.index(min(history)) + 1, history


def train_cell(inputs, context, fold, name, seed, output: Path) -> None:
    """Select the epoch, train on the whole outer training partition and save the test predictions."""
    folder = output / context["evaluation"] / f"fold_{fold}" / name / f"seed_{seed}"
    if (folder / "predictions.csv").exists():
        return
    parts = parts_for(context, fold)
    targets = load_targets(parts["train"])
    chosen = folder / "epochs.json"
    if not chosen.exists():
        epochs, history = select_epoch(inputs, context, fold, name, seed, targets)
        atomic_json(chosen, {"epochs": epochs, "validation_mse": history})
        torch.cuda.empty_cache()
    run = Run(inputs, context, name, fold, seed, parts["train"], targets)
    for epoch in range(json.loads(chosen.read_text(encoding="utf-8"))["epochs"]):
        run.train_epoch(epoch)
    atomic_csv(folder / "predictions.csv", [
        {"evaluation": context["evaluation"], "treatment": name, "canonical_observation_id": cid, "outer_fold": fold,
         "seed": seed, "predicted_seconds": value}
        for cid, value in run.predict(parts["test"]).items()
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, required=True, help="output folder of prepare_compiled_inputs.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell", action="append", help="train only this cell, written E1:0:TM_structural:42 (repeatable)")
    args = parser.parse_args()
    cells = CELLS
    if args.cell:
        cells = [(e, int(f), m, int(s)) for e, f, m, s in (text.split(":") for text in args.cell)]
        if not set(cells) <= set(CELLS):
            parser.error("unknown cell")
    inputs, contexts = Inputs(args.inputs), {}
    for evaluation, fold, name, seed in cells:
        if evaluation not in contexts:
            contexts[evaluation] = load_context(evaluation)
        train_cell(inputs, contexts[evaluation], fold, name, seed, args.output)
        print(json.dumps({"done": [evaluation, fold, name, seed]}), flush=True)
        torch.cuda.empty_cache()
    collect(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
