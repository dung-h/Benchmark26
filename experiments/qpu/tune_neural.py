#!/usr/bin/env python3
"""Choose the learning rate, weight decay, batch size and epoch count of each neural model by
four-fold inner cross-validation, then retrain it on the whole outer-training partition.

The models are MLP and Graph+MLP, without and with the shot count (M0, M1, G0, G1). A unit is one
outer fold of one evaluation and one model: E1 and E2 have five outer folds and all four models,
E3 has ten held-out backends and the models with shots (M1, G1). Each unit is processed in three
stages.

1. rounds: every candidate configuration is trained four times. Round k fits on the three inner
   folds other than k of the outer-training partition for 500 epochs with seed 42; the feature
   transforms are refitted on those rows. After every epoch the validation MSE, MAE and R^2,
   pooled over the rows of inner fold k, are written to a CSV file.
2. select (no GPU): the four validation R^2 curves of a configuration are averaged epoch by
   epoch. The configuration's score is the maximum of this mean curve and its epoch count is the
   epoch at which the maximum occurs. The configuration with the highest score is chosen.
3. refit: the chosen configuration is trained on the whole outer-training partition for the
   chosen number of epochs with seeds 42, 1234 and 31415, and predicts the outer test rows. The
   reported prediction of a row is the median of the three seed predictions (see `collect`).

The candidates are fixed in this file: 33 combinations of learning rate, weight decay and batch
size for the MLP models, and learning rates 2.5e-4, 5e-4 and 1e-3 with weight decay 1e-4 and
batch size 32 for the Graph+MLP models.

The family-withheld split (E4, 13 cases, one algorithm family or family pair held out per case)
has no search of its own (`family`). Each model reuses the configuration chosen most often over
the five E1 outer folds (a tie is resolved in favour of learning rate 5e-4, weight decay 1e-4,
batch size 32) and the median of the five epoch counts chosen in E1, and is trained on the
outer-training partition of each case with the three seeds. The split tables of E4 are not part
of the study bundle and are given with --family-splits.

    python3 experiments/qpu/tune_neural.py rounds [--evals E1 --treatments M1 --shard 0/2]
    python3 experiments/qpu/tune_neural.py select [--rounds DIR]
    python3 experiments/qpu/tune_neural.py refit
    python3 experiments/qpu/tune_neural.py family --family-splits DIR
    python3 experiments/qpu/tune_neural.py collect

Outputs are written under --output (default: tuned_neural/ in B26_WORK). Completed files are
skipped, so every stage can be stopped and restarted. Test labels are never read; training reads
only the labels of the outer-training partition.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repository root
sys.path.insert(0, str(HERE))
from benchmark26.paths import ROOT, WORK  # noqa: E402
from core import atomic_csv, atomic_json, load_context, load_targets, parts_for, rows, sha  # noqa: E402

EPOCHS = 500
ROUND_SEED = 42
SEEDS = (42, 1234, 31415)
TREATMENTS = {"E1": ("M0", "M1", "G0", "G1"), "E2": ("M0", "M1", "G0", "G1"), "E3": ("M1", "G1")}
FOLDS = {"E1": 5, "E2": 5, "E3": 10}
RELEASED = (5e-4, 1e-4, 32)  # configuration of the untuned models
# (learning rate, weight decay, batch size)
MLP_CANDIDATES = (
    (3e-05, 0.0, 64), (3e-05, 1e-05, 64), (3e-05, 0.0001, 16), (3e-05, 0.001, 32),
    (0.0001, 0.0, 16), (0.0001, 0.0, 64), (0.0001, 0.0, 128), (0.0001, 1e-05, 64),
    (0.0001, 0.0001, 32), (0.0001, 0.0001, 64), (0.0001, 0.001, 64), (0.0001, 0.001, 128),
    (0.0003, 0.0, 16), (0.0003, 0.0, 64), (0.0003, 1e-05, 32), (0.0003, 1e-05, 128),
    (0.0003, 0.001, 64), (0.0005, 0.0001, 32), (0.001, 0.0, 16), (0.001, 0.0, 32),
    (0.001, 0.0, 64), (0.001, 1e-05, 32), (0.001, 0.0001, 16), (0.001, 0.0001, 32),
    (0.001, 0.0001, 64), (0.002, 0.0, 64), (0.002, 0.0, 128), (0.002, 0.0001, 16),
    (0.003, 0.0, 64), (0.003, 0.0001, 16), (0.003, 0.0001, 32), (0.003, 0.0001, 128),
    (0.003, 0.001, 128),
)
GRAPH_CANDIDATES = ((0.00025, 0.0001, 32), (0.0005, 0.0001, 32), (0.001, 0.0001, 32))
CANDIDATES = {"M0": MLP_CANDIDATES, "M1": MLP_CANDIDATES, "G0": GRAPH_CANDIDATES, "G1": GRAPH_CANDIDATES}
FAMILY_CASES = 15  # cases in the E4 split tables; the 13 whose name starts with "P" are trained
TAG = re.compile(r"^lr([0-9.e+-]+)_wd([0-9.e+-]+)(?:_b(\d+))?$")


def tag(lr, wd, batch=32):
    """Folder name of a configuration, e.g. lr0.001_wd0.0001_b16 (no suffix for batch size 32)."""
    return f"lr{lr:g}_wd{wd:g}" + ("" if batch == 32 else f"_b{batch}")


def units(evals, treatments=None):
    """Every (evaluation, outer fold, model) of the given evaluations."""
    return [
        (ev, fold, t)
        for ev in evals
        for fold in range(FOLDS[ev])
        for t in TREATMENTS[ev]
        if treatments is None or t in treatments
    ]


# Training -----------------------------------------------------------------


class Trainer:
    """Model construction, one training epoch, validation and test prediction, all on cuda:0."""

    def __init__(self, torch, activation_checkpointing=True, gpu_cache=True):
        import train_neural as tn

        self.tn = tn
        self.torch = torch
        self.activation_checkpointing = activation_checkpointing
        self.gpu_cache = gpu_cache

    def make_model(self, treatment, transform, seed):
        """train_neural.make_model, with activation checkpointing of the graph layers as a switch.

        Checkpointing only trades memory for time; switching it off is about 1.4 times faster.
        """
        tn, torch = self.tn, self.torch
        spec = tn.METHODS[treatment]
        tn.base.seed_all(seed)
        model_class, _ = tn.base.load_pinned_model()
        model = tn.base.make_model(
            model_class,
            spec["internal"],
            len(transform["global"]["retained_indices"]),
            checkpoint_layers=spec["graph"] and self.activation_checkpointing,
        )
        if spec["graph"]:
            model.mask = model.mask.to("cuda:0")
        if spec["shots"]:
            constructor_rng = tn.base.capture_rng_state()
            tn.expand_global_projection(model, torch)
            tn.base.restore_rng_state(constructor_rng)
        model.to("cuda:0")
        return model

    def new_cache(self, context, transform, treatment):
        """Feature cache of train_neural; with gpu_cache its examples are kept on the GPU after the first build."""
        tn = self.tn
        budget = tn.CACHE_GIB * 1024**3
        if not self.gpu_cache:
            return tn.ExampleCache(context, transform, treatment, budget)

        class GpuCache(tn.ExampleCache):
            def get(self, cid, variant=None):
                key = (cid, self.treatment)
                known = key in self.items
                value = super().get(cid, variant)
                if not known or value.global_features.device.type != "cuda":
                    value = value.to("cuda:0")
                    if key in self.items:
                        self.items[key] = (value, self.items[key][1])
                return value

        return GpuCache(context, transform, treatment, budget)

    def node_limit(self, treatment):
        spec = self.tn.METHODS[treatment]
        return self.tn.NODE_BUDGET if spec["graph"] else 0

    def train_epoch(self, model, optimizer, cache, ordered, targets, treatment, batch):
        """One pass over the rows in the given order, one optimiser step per `batch` rows.

        Returns the sum of the batch losses of the epoch.
        """
        spec = self.tn.METHODS[treatment]
        model.train()
        losses = [
            self.tn.batching.loss_step(
                model, optimizer, ordered[j : j + batch], spec["internal"], self.node_limit(treatment), cache,
                targets, self.torch,
            )
            for j in range(0, len(ordered), batch)
        ]
        if not all(math.isfinite(x) for x in losses):
            raise RuntimeError("nonfinite_loss")
        return sum(losses)

    def validate(self, model, cache, context, ids, targets, treatment):
        """MSE, MAE and R^2 pooled over the given rows."""
        tn, torch = self.tn, self.torch
        spec = tn.METHODS[treatment]
        model.eval()
        predicted, actual = [], []
        with torch.no_grad():
            for group in tn.batching.physical_groups(ids, context["ledger"], self.node_limit(treatment), spec["graph"]):
                payload = tn.base._batch_to_device([cache.get(c) for c in group], "cuda:0", spec["graph"])
                predicted.append(tn.base._prediction(model, payload).reshape(-1).double().cpu())
                actual.append(torch.tensor([targets[c] for c in group], dtype=torch.float64))
        p, a = torch.cat(predicted), torch.cat(actual)
        sse = float(((p - a) ** 2).sum())
        sst = float(((a - a.mean()) ** 2).sum())
        return sse / len(ids), float((p - a).abs().mean()), 1.0 - sse / sst

    def predict(self, model, cache, ids, treatment):
        """Predicted seconds of each row, one row per forward pass."""
        tn, torch = self.tn, self.torch
        graph = tn.METHODS[treatment]["graph"]
        model.eval()
        out = []
        with torch.no_grad():
            for cid in ids:
                payload = tn.base._batch_to_device([cache.get(cid)], "cuda:0", graph)
                value = float(tn.base._prediction(model, payload).detach().cpu().reshape(-1)[0])
                if not math.isfinite(value):
                    raise RuntimeError("nonfinite_prediction")
                out.append(value)
        return out

    def order(self, ids, key, epoch):
        """Row order of an epoch: a permutation seeded by the hash of the key and the epoch number."""
        import numpy as np

        seed = int(self.tn.base.stable_hash(list(key) + [epoch])[:16], 16)
        return [ids[int(j)] for j in np.random.default_rng(seed).permutation(len(ids))]


def round_path(rounds_dir, ev, fold, treatment, cfg, k):
    return rounds_dir / ev / f"fold_{fold}" / treatment / tag(*cfg) / f"round_{k}.csv"


def run_round(trainer, context, ev, fold, treatment, k, rounds_dir):
    """Train every candidate missing for inner round k of a unit and write its per-epoch validation curve."""
    torch = trainer.torch
    pending = [cfg for cfg in CANDIDATES[treatment] if not round_path(rounds_dir, ev, fold, treatment, cfg, k).exists()]
    if not pending:
        return 0
    parts = parts_for(context, fold)
    fit_ids, val_ids = parts["inner_cv"][k]
    targets = load_targets(parts["train"])
    transform = trainer.tn.fit_transform(context, {"fit": fit_ids}, fold)
    cache = trainer.new_cache(context, transform, treatment)
    key = [fold, ROUND_SEED] if k == 0 else [fold, ROUND_SEED, k]
    for cfg in pending:
        lr, wd, batch = cfg
        model = trainer.make_model(treatment, transform, ROUND_SEED)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        history = []
        for epoch in range(EPOCHS):
            tick = time.monotonic()
            train_loss = trainer.train_epoch(
                model, optimizer, cache, trainer.order(fit_ids, key, epoch), targets, treatment, batch
            )
            mse, mae, r2 = trainer.validate(model, cache, context, val_ids, targets, treatment)
            history.append(
                {"epoch": epoch + 1, "train_mse": train_loss, "val_mse": mse, "val_mae": mae, "val_r2": r2,
                 "epoch_seconds": time.monotonic() - tick}
            )
        atomic_csv(round_path(rounds_dir, ev, fold, treatment, cfg, k), history)
        del model, optimizer
        torch.cuda.empty_cache()
    return len(pending)


def train_and_predict(trainer, context, fold, treatment, seed, setting, folder, extra=None, partition=parts_for):
    """Train on the whole outer-training partition of a fold and write the test predictions, weights and manifest."""
    torch = trainer.torch
    done = folder / "manifest.json"
    if done.exists():
        saved = json.loads(done.read_text(encoding="utf-8"))
        for key, value in (extra or {}).items():
            if saved.get(key) != value:
                raise SystemExit(f"{folder} was trained with a different {key}; remove it to retrain")
        return
    lr, wd, batch, epochs = setting["learning_rate"], setting["weight_decay"], setting["batch_size"], setting["epochs"]
    parts = partition(context, fold)
    ids, test = list(parts["train"]), list(parts["test"])
    if set(ids) & set(test):
        raise RuntimeError("test_row_in_training_rows")
    targets = load_targets(ids)
    transform = trainer.tn.fit_transform(context, {"fit": ids}, fold)
    cache = trainer.new_cache(context, transform, treatment)
    model = trainer.make_model(treatment, transform, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    begin = time.monotonic()
    for epoch in range(epochs):
        trainer.train_epoch(model, optimizer, cache, trainer.order(ids, [fold, seed, "refit"], epoch), targets,
                            treatment, batch)
    values = trainer.predict(model, cache, test, treatment)
    predictions = [
        {"canonical_observation_id": cid, "outer_fold": fold, "treatment": treatment, "seed": seed,
         "predicted_seconds": value}
        for cid, value in zip(test, values)
    ]
    folder.mkdir(parents=True, exist_ok=True)
    atomic_csv(folder / "predictions.csv", predictions)
    torch.save({n: v.detach().cpu() for n, v in model.state_dict().items()}, folder / "weights.pt")
    atomic_json(done, {
        "evaluation": context["evaluation"], "fold": fold, "treatment": treatment, "seed": seed,
        "learning_rate": lr, "weight_decay": wd, "batch_size": batch, "epochs": epochs,
        "training_rows": len(ids), "test_rows": len(test), "test_labels_loaded": False,
        "activation_checkpointing": trainer.activation_checkpointing, "torch": torch.__version__,
        "elapsed_seconds": time.monotonic() - begin,
        "predictions_sha256": sha(folder / "predictions.csv"), "weights_sha256": sha(folder / "weights.pt"),
        **(extra or {}),
    })
    del model, optimizer
    torch.cuda.empty_cache()


def start_torch(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_required")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(args.threads)
    return Trainer(torch, activation_checkpointing=not args.no_activation_checkpointing, gpu_cache=not args.host_cache)


# Selection ----------------------------------------------------------------


def read_curves(rounds_dir, ev, fold, treatment):
    """Validation R^2 curves of the four rounds of every candidate; checks that the saved candidates are exactly CANDIDATES."""
    base = rounds_dir / ev / f"fold_{fold}" / treatment
    found = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        m = TAG.match(d.name)
        if not m:
            raise SystemExit(f"unrecognised folder {d}")
        cfg = (float(m.group(1)), float(m.group(2)), int(m.group(3) or 32))
        if tag(*cfg) != d.name:
            raise SystemExit(f"non-canonical folder name {d}")
        found.append(cfg)
    if sorted(found) != sorted(CANDIDATES[treatment]):
        raise SystemExit(f"{base}: saved configurations differ from the candidate list")
    curves = {}
    for cfg in sorted(found, key=lambda c: tag(*c)):
        per_round = []
        for k in range(4):
            data = rows(round_path(rounds_dir, ev, fold, treatment, cfg, k))
            if [int(r["epoch"]) for r in data] != list(range(1, EPOCHS + 1)):
                raise SystemExit(f"incomplete round file {round_path(rounds_dir, ev, fold, treatment, cfg, k)}")
            per_round.append([float(r["val_r2"]) for r in data])
        curves[cfg] = per_round
    return curves


def choose(curves):
    """Average the four R^2 curves of each candidate; return the scores and the candidate with the highest maximum."""
    scores = {}
    for cfg, per_round in curves.items():  # candidates in folder-name order; the first maximum wins a tie
        mean = [sum(c[e] for c in per_round) / 4 for e in range(EPOCHS)]
        best = max(mean)
        scores[cfg] = (best, mean.index(best) + 1)
    chosen = max(scores, key=lambda cfg: scores[cfg][0])
    return scores, chosen


def select(args, output):
    rounds_dir = (args.rounds or output / "rounds").resolve()
    summary = []
    for ev, fold, t in units(args.evals.split(","), args.treatments.split(",") if args.treatments else None):
        scores, (lr, wd, batch) = choose(read_curves(rounds_dir, ev, fold, t))
        r2, epochs = scores[(lr, wd, batch)]
        choice = {
            "evaluation": ev, "outer_fold": fold, "treatment": t, "selected": tag(lr, wd, batch),
            "learning_rate": lr, "weight_decay": wd, "batch_size": batch, "epochs": epochs,
            "mean_validation_r2": r2, "candidates": len(scores),
            "scores": {tag(*cfg): {"max_mean_validation_r2": s, "epoch": e} for cfg, (s, e) in scores.items()},
        }
        atomic_json(output / "choice" / ev / f"fold_{fold}" / f"{t}.json", choice)
        summary.append({
            "evaluation": ev, "outer_fold": fold, "treatment": t, "learning_rate": lr, "weight_decay": wd,
            "batch_size": batch, "epochs": epochs, "mean_validation_r2": f"{r2:.6f}", "candidates": len(scores),
        })
    order = {(ev, t): i for i, (ev, t) in enumerate((ev, t) for ev in TREATMENTS for t in TREATMENTS[ev])}
    summary.sort(key=lambda r: (order[(r["evaluation"], r["treatment"])], r["outer_fold"]))
    atomic_csv(output / "selected_configurations.csv", summary)
    print(json.dumps({"units": len(summary), "written": str(output / "selected_configurations.csv")}))


def load_choice(output, ev, fold, t):
    path = output / "choice" / ev / f"fold_{fold}" / f"{t}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the select stage first")
    return json.loads(path.read_text(encoding="utf-8")), path


# Family-withheld split ----------------------------------------------------


def family_setting(output, treatment):
    """Configuration chosen most often over the five E1 outer folds and the median of the five chosen epoch counts."""
    picks, epochs = Counter(), []
    for fold in range(FOLDS["E1"]):
        choice, _ = load_choice(output, "E1", fold, treatment)
        picks[(choice["learning_rate"], choice["weight_decay"], choice["batch_size"])] += 1
        epochs.append(int(choice["epochs"]))
    top = max(picks.values())
    tied = [cfg for cfg, n in picks.items() if n == top]
    if len(tied) == 1:
        cfg = tied[0]
    elif RELEASED in tied:
        cfg = RELEASED
    else:
        raise SystemExit(f"{treatment}: tie between {tied} without the released configuration")
    lr, wd, batch = cfg
    return {"learning_rate": lr, "weight_decay": wd, "batch_size": batch, "epochs": int(statistics.median(epochs)),
            "e1_choices": {tag(*c): n for c, n in sorted(picks.items())}, "e1_epochs": epochs}


def family_context(splits_dir):
    """Context of the family-withheld split: the benchmark dataset with the E4 outer and inner split tables.

    The dataset rows, features and labels are those of the main benchmark; `splits_dir` holds
    E4_outer.csv (one row per observation and case), E4_inner.csv (inner folds of each case) and
    family_map.csv (algorithm family of each observation).
    """
    context = dict(load_context("E1", include_targets=False)[0])
    outer = rows(splits_dir / "E4_outer.csv")
    inner = rows(splits_dir / "E4_inner.csv")
    order = {int(r["outer_fold"]): r["heldout_family"] for r in outer}
    cases = [order[i] for i in sorted(order)]
    if len(cases) != FAMILY_CASES or len(outer) != len(context["all_ids"]) * FAMILY_CASES:
        raise RuntimeError("E4_outer_case_identity_mismatch")
    family = {r["canonical_observation_id"]: r["family"] for r in rows(splits_dir / "family_map.csv")}
    if set(family) != context["all_ids"]:
        raise RuntimeError("E4_family_map_identity_mismatch")
    for key in ("outer", "inner", "case_count"):
        context.pop(key, None)
    context.update({"evaluation": "E4", "outer": outer, "inner": inner, "cases": cases, "family": family})
    return context


def family_parts(context, fold):
    """Train and test rows of family case `fold`; checks that no family or circuit group crosses the partitions."""
    case = context["cases"][fold]
    group = {r["canonical_observation_id"]: r["group_id"] for r in context["run_rows"]}
    fam = context["family"]
    outer = [r for r in context["outer"] if r["heldout_family"] == case]
    test = sorted(r["canonical_observation_id"] for r in outer if r["partition"] == "test")
    train = sorted(r["canonical_observation_id"] for r in outer if r["partition"] == "train")
    assignment = {r["canonical_observation_id"]: int(r["inner_fold"]) for r in context["inner"] if r["heldout_family"] == case}
    if set(train) & set(test) or set(train) | set(test) != context["all_ids"]:
        raise RuntimeError(f"outer_partition_invalid:E4:{fold}")
    if set(assignment) != set(train) or set(assignment.values()) != {0, 1, 2, 3}:
        raise RuntimeError(f"inner_assignment_invalid:E4:{fold}")
    fit = sorted(c for c in train if assignment[c] != 0)
    validation = sorted(c for c in train if assignment[c] == 0)
    if {fam[c] for c in fit} & {fam[c] for c in validation} or {group[c] for c in fit} & {group[c] for c in validation}:
        raise RuntimeError(f"inner_leakage:E4:{fold}")
    if {fam[c] for c in train} & {fam[c] for c in test}:
        raise RuntimeError(f"outer_family_leakage:E4:{fold}")
    if not case.startswith("S") and {group[c] for c in train} & {group[c] for c in test}:
        raise RuntimeError(f"outer_group_leakage:E4:{fold}")
    return {"train": train, "test": test}


def family(args, output):
    if not args.family_splits:
        raise SystemExit("--family-splits is required: directory with E4_outer.csv, E4_inner.csv and family_map.csv")
    treatments = args.treatments.split(",") if args.treatments else list(TREATMENTS["E1"])
    settings = {t: family_setting(output, t) for t in treatments}
    context = family_context(args.family_splits.resolve())
    primary = [i for i, name in enumerate(context["cases"]) if name.startswith("P")]
    if len(primary) != 13:
        raise RuntimeError(f"primary_cases:{len(primary)}")
    trainer = start_torch(args)
    for fold in primary:
        for t in treatments:
            for seed in SEEDS:
                folder = output / "family" / "E4" / f"fold_{fold}" / t / f"seed_{seed}"
                train_and_predict(trainer, context, fold, t, seed, settings[t], folder,
                                  extra={"heldout_case": context["cases"][fold], "setting_from_e1": settings[t]},
                                  partition=family_parts)
            print(json.dumps({"done": ["E4", fold, context["cases"][fold], t], "epochs": settings[t]["epochs"]}), flush=True)


# Driver -------------------------------------------------------------------


def rounds_stage(args, output):
    index, count = map(int, args.shard.split("/"))
    tasks = [(ev, fold, t, k) for ev, fold, t in units(args.evals.split(","), args.treatments.split(",") if args.treatments else None)
             for k in range(4)]
    tasks = tasks[index::count]
    trainer = start_torch(args)
    contexts = {}
    for ev, fold, t, k in tasks:
        if ev not in contexts:
            contexts[ev] = load_context(ev, include_targets=False)[0]
        begin = time.monotonic()
        trained = run_round(trainer, contexts[ev], ev, fold, t, k, output / "rounds")
        print(json.dumps({"done": [ev, fold, t, k], "configurations": trained, "seconds": round(time.monotonic() - begin)}),
              flush=True)


def refit_stage(args, output):
    trainer = start_torch(args)
    contexts = {}
    for ev, fold, t in units(args.evals.split(","), args.treatments.split(",") if args.treatments else None):
        choice, path = load_choice(output, ev, fold, t)
        if ev not in contexts:
            contexts[ev] = load_context(ev, include_targets=False)[0]
        for seed in SEEDS:
            folder = output / "refit" / ev / f"fold_{fold}" / t / f"seed_{seed}"
            train_and_predict(trainer, contexts[ev], fold, t, seed, choice, folder, extra={"choice_sha256": sha(path)})
        print(json.dumps({"done": [ev, fold, t], "selected": choice["selected"], "epochs": choice["epochs"]}), flush=True)


def collect(args, output):
    """Write the three seed predictions of every test row and their median, for the outer folds and the family split."""
    for name, folder, evals in (("predictions.csv", output / "refit", TREATMENTS), ("family_predictions.csv", output / "family", {"E4": TREATMENTS["E1"]})):
        table = []
        for ev, treatments in evals.items():
            for t in treatments:
                cells = sorted(folder.glob(f"{ev}/fold_*/{t}/seed_*/predictions.csv"))
                seeds, info = {}, {}
                for path in cells:
                    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
                    for r in rows(path):
                        cid = r["canonical_observation_id"]
                        seeds.setdefault(cid, {})[int(r["seed"])] = r["predicted_seconds"]
                        where = (int(r["outer_fold"]), manifest.get("heldout_case"))
                        if info.setdefault(cid, where) != where:
                            raise SystemExit(f"{cid} appears in different outer folds of {ev} {t}")
                keys = sorted(seeds, key=lambda c: (info[c][0], c)) if ev == "E4" else sorted(seeds)
                for cid in keys:
                    values = seeds[cid]
                    if set(values) != set(SEEDS):
                        raise SystemExit(f"{ev} {t} {cid}: predictions missing for some seeds; finish the refit first")
                    fold, case = info[cid]
                    table.append({
                        "evaluation": ev, "treatment": t, "canonical_observation_id": cid,
                        **({"heldout_case": case} if ev == "E4" else {}), "outer_fold": fold,
                        **{f"seed_{s}": values[s] for s in SEEDS},
                        "predicted_seconds": repr(sorted(float(values[s]) for s in SEEDS)[1]),
                    })
        if table:
            atomic_csv(output / name, table)
            print(json.dumps({"written": str(output / name), "rows": len(table)}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("rounds", "select", "refit", "family", "collect"))
    parser.add_argument("--output", type=Path, default=WORK / "tuned_neural", help="directory for all outputs")
    parser.add_argument("--evals", default="E1,E2,E3", help="evaluations to process (rounds, select, refit)")
    parser.add_argument("--treatments", default="", help="models to process, e.g. M1,G1 (default: all)")
    parser.add_argument("--rounds", type=Path, help="select: directory of saved round curves (default: OUTPUT/rounds)")
    parser.add_argument("--family-splits", type=Path, help="family: directory with E4_outer.csv, E4_inner.csv, family_map.csv")
    parser.add_argument("--shard", default="0/1", help="rounds: run only tasks i, i+n, ... of the (unit, round) list, written i/n")
    parser.add_argument("--memory-fraction", type=float, default=1.0, help="cap on the GPU memory of this process")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of PyTorch")
    parser.add_argument("--no-activation-checkpointing", action="store_true",
                        help="build graph models without activation checkpointing (faster, more GPU memory)")
    parser.add_argument("--host-cache", action="store_true", help="keep cached examples in host memory instead of on the GPU")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == (ROOT / "results").resolve() or (ROOT / "results").resolve() in output.parents:
        raise SystemExit("--output must not be inside results/")
    stage = {"rounds": rounds_stage, "select": select, "refit": refit_stage, "family": family, "collect": collect}
    stage[args.stage](args, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
