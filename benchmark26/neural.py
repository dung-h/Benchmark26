"""The MLP and Graph+MLP models of Ma and Li, with an optional shot input: features, model, batches and training steps.

The model class is loaded from the Ma-Li repository at a pinned revision.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from benchmark26.data import ARTIFACTS, MALI_SOURCE, recorded

MODEL_SHA256 = "d6d250b2cb3082efc756ae9c5c269d4fe40bbdf49c743c535cddf6a0691c5683"
def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(value: Any) -> str:
    """Return the SHA-256 of the canonical JSON of a value."""
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(body)


def expand_dense_x(record: dict[str, np.ndarray]) -> np.ndarray:
    """Expand sparse node records into the model's 178-column input.

    Columns 0:46 encode node type; 46:173 encode wire positions; 173:177 hold
    the two operands' T1/T2 values; column 177 records the node index. Missing
    operand information follows the upstream encoder's zero convention.
    """
    node_type = record["node_type"]
    count = len(node_type)
    x = np.zeros((count, 178), dtype=np.float32)
    x[np.arange(count), node_type] = 1.0
    wire0 = record["wire0"]
    wire1 = record["wire1"]
    rows = np.flatnonzero(wire0 != 255)
    x[rows, 46 + wire0[rows]] = 1.0
    rows = np.flatnonzero(wire1 != 255)
    x[rows, 46 + wire1[rows]] = 1.0
    x[:, 173] = record["t1_0"]
    x[:, 174] = record["t2_0"]
    x[:, 175] = record["t1_1"]
    x[:, 176] = record["t2_1"]
    x[:, 177] = record["node_index"]
    return x
PINNED_MODEL_REVISION = "32c392a6ece276f1ff046d4e30052d0571ff6dc6"


def load_pinned_model():
    """Execute only the hash-pinned upstream model source in an inert namespace."""
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import TransformerConv, global_mean_pool
    from torch_geometric.nn.norm import LayerNorm

    relative = "model/transformer_model.py"
    expected = MODEL_SHA256
    blob = subprocess.check_output(["git", "-C", str(MALI_SOURCE), "show", f"{PINNED_MODEL_REVISION}:{relative}"])
    if sha256_bytes(blob) != expected:
        raise RuntimeError("pinned_mali_model_blob_hash_mismatch")
    scope: dict[str, Any] = {
        "torch": torch,
        "F": F,
        "TransformerConv": TransformerConv,
        "global_mean_pool": global_mean_pool,
        "LayerNorm": LayerNorm,
    }
    exec(compile(blob, f"<pinned-mali:{relative}>", "exec"), scope)
    return scope["Simple_Model"], expected


def make_model(model_class, variant: str, global_width: int, checkpoint_layers: bool = False):
    """Build the pinned Ma-Li model for a variant.

    The graph variant uses node features, three graph layers and the global features; the
    MLP variant uses the global features only. With `checkpoint_layers`, the graph layers use
    activation checkpointing, which saves memory by recomputing them in the backward pass.
    """
    from types import SimpleNamespace

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from torch_geometric.nn import global_mean_pool

    graph = variant == "mali_full_features_graph"
    args = SimpleNamespace(
        use_graph_features=graph,
        use_global_features=True,
        use_gate_type=True,
        use_qubit_index=True,
        use_T1T2=True,
        use_gate_error=True,
        use_gate_index=True,
        num_layers=3,
    )
    model = model_class(args, length_of_x=178, length_of_gf=global_width)
    if checkpoint_layers and graph:

        def checkpointed_forward(self, data):
            """Forward pass of the graph model with each graph layer under activation checkpointing."""
            x, edge_index, gf = data.x, data.edge_index, data.global_features
            x = x.to(torch.float32)
            gf = gf.to(torch.float32)
            x = x[:, self.mask]
            for layer_index in range(self.args.num_layers):
                layer = getattr(self, f"conv{layer_index}")
                x = checkpoint(
                    lambda current, module=layer, edges=edge_index: F.relu(module(current, edges)),
                    x,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            x = global_mean_pool(x, data.batch)
            gf = F.relu(self.gf_linear1(gf))
            gf = F.relu(self.gf_linear2(gf))
            x = torch.cat([x, gf], dim=1)
            x = F.relu(self.linear1(x))
            x = F.relu(self.linear2(x))
            x = F.relu(self.linear3(x))
            return self.linear4(x).squeeze()

        import types

        model.forward = types.MethodType(checkpointed_forward, model)
    return model


def fit_transform_global(raw_by_id: dict[str, list[float]], fit_ids: list[str]) -> dict[str, Any]:
    """Fit the standardization of the 51 global features on the fit rows."""
    values = __import__("numpy").asarray([raw_by_id[x] for x in fit_ids], dtype=__import__("numpy").float64)
    if values.shape != (len(fit_ids), 51):
        raise RuntimeError("global_fit_matrix_shape_mismatch")
    retained = __import__("numpy").flatnonzero(values.sum(axis=0) > 0)
    if not len(retained):
        raise RuntimeError("global_fit_transform_retained_zero_fields")
    selected = values[:, retained]
    mean = selected.mean(axis=0, dtype=__import__("numpy").float64)
    std = selected.std(axis=0, ddof=1, dtype=__import__("numpy").float64) if len(fit_ids) > 1 else selected[0] * 0
    variable = std > 1e-6
    return {
        "retained_indices": retained.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "variable_mask": variable.tolist(),
        "fit_ids_sha256": stable_hash(fit_ids),
    }


def transform_global(raw: list[float], transform: dict[str, Any]):
    """Apply a fitted global transform: select the retained features and standardize them."""
    import numpy as np

    selected = np.asarray(raw, dtype=np.float32)[transform["retained_indices"]]
    mean = np.asarray(transform["mean"], dtype=np.float32)
    std = np.asarray(transform["std"], dtype=np.float32)
    variable = np.asarray(transform["variable_mask"], dtype=bool)
    result = np.zeros_like(selected)
    result[variable] = (selected[variable] - mean[variable]) / std[variable]
    return result


def seed_all(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    """Return the random-number generator states of Python, NumPy and PyTorch."""
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore the random-number generator states captured by `capture_rng_state`."""
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Save a checkpoint through a temporary `.partial` file and rename it into place."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_checkpoint_identity(checkpoint: dict[str, Any], expected: dict[str, Any]) -> None:
    """Raise if the identity stored in a checkpoint differs from the expected one."""
    actual = checkpoint.get("identity")
    if actual != expected:
        raise RuntimeError("checkpoint_identity_mismatch")


def _node_chunk(record: dict[str, Any], start: int, stop: int):
    """Expand only a bounded slice of the sparse node representation."""
    import numpy as np

    node_type = record["node_type"][start:stop]
    rows = len(node_type)
    x = np.zeros((rows, 178), dtype=np.float32)
    x[np.arange(rows), node_type] = 1.0
    wire0, wire1 = record["wire0"][start:stop], record["wire1"][start:stop]
    selected = np.flatnonzero(wire0 != 255)
    x[selected, 46 + wire0[selected]] = 1.0
    selected = np.flatnonzero(wire1 != 255)
    x[selected, 46 + wire1[selected]] = 1.0
    x[:, 173] = record["t1_0"][start:stop]
    x[:, 174] = record["t2_0"][start:stop]
    x[:, 175] = record["t1_1"][start:stop]
    x[:, 176] = record["t2_1"][start:stop]
    x[:, 177] = record["node_index"][start:stop]
    return x


def fit_node_transform(graph_paths: list[Path], fit_ids: list[str]) -> dict[str, Any]:
    """Stable node-weighted float64 moments without a corpus-wide dense matrix."""
    import numpy as np

    count = 0
    mean = np.zeros(178, dtype=np.float64)
    m2 = np.zeros(178, dtype=np.float64)
    for path in graph_paths:
        with np.load(path, allow_pickle=False) as archive:
            record = {name: archive[name] for name in archive.files}
            total = len(record["node_type"])
            for start in range(0, total, 65_536):
                chunk = _node_chunk(record, start, min(total, start + 65_536)).astype(np.float64)
                chunk_count = chunk.shape[0]
                chunk_mean = chunk.mean(axis=0)
                centered = chunk - chunk_mean
                chunk_m2 = np.einsum("ij,ij->j", centered, centered, optimize=True)
                delta = chunk_mean - mean
                combined = count + chunk_count
                mean += delta * (chunk_count / combined)
                m2 += chunk_m2 + delta * delta * (count * chunk_count / combined)
                count = combined
    if count < 2:
        raise RuntimeError("too_few_fit_graph_nodes_for_sample_std")
    std = np.sqrt(m2 / (count - 1))
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "variable_mask": (std > 1e-6).tolist(),
        "fit_node_count": int(count),
        "fit_ids_sha256": stable_hash(fit_ids),
        "graph_paths_sha256": stable_hash([sha256_file(path) for path in graph_paths]),
    }


def load_saved_checkpoint(path: Path, expected_identity: dict[str, Any], torch) -> dict[str, Any]:
    """Load a checkpoint on the CPU and check its identity."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Torch versions predating weights_only.
        payload = torch.load(path, map_location="cpu")
    validate_checkpoint_identity(payload, expected_identity)
    return payload


def _load_graph_npz(path: Path) -> dict[str, Any]:
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _make_example(
    canonical_id: str,
    variant: str,
    ledger: dict[str, dict[str, str]],
    targets: dict[str, float] | None,
    transform: dict[str, Any],
    feature_root: Path,
    device,
    include_target: bool,
    verified_graph_paths: set[Path] | None = None,
):
    import numpy as np
    import torch
    from torch_geometric.data import Data

    row = ledger[canonical_id]
    raw = [float(row[f"global_{index:02d}"]) for index in range(51)]
    global_features = torch.as_tensor(transform_global(raw, transform["global"]), dtype=torch.float32).reshape(1, -1)
    if variant == "mali_full_features_mlp":
        data = Data(global_features=global_features)
    else:
        if row.get("graph_status") != "available":
            raise RuntimeError(f"graph_test_input_unavailable:{canonical_id}")
        artifact = row.get("graph_artifact", "")
        # Ledgers record bundle paths as ``artifacts/...``; resolve them in the
        # configured bundle rather than under the code checkout.
        in_bundle = artifact.startswith("artifacts/")
        graph_path = (recorded(artifact) if in_bundle else feature_root / artifact).resolve()
        allowed_root = (ARTIFACTS if in_bundle else feature_root).resolve()
        if allowed_root not in graph_path.parents or not graph_path.is_file():
            raise RuntimeError(f"graph_artifact_missing_or_outside_root:{canonical_id}")
        if (verified_graph_paths is None or graph_path not in verified_graph_paths) and sha256_file(
            graph_path
        ) != row.get("graph_artifact_sha256"):
            raise RuntimeError(f"graph_artifact_hash_mismatch:{canonical_id}")
        if verified_graph_paths is not None:
            verified_graph_paths.add(graph_path)
        record = _load_graph_npz(graph_path)
        x = expand_dense_x(record)
        mean = np.asarray(transform["node"]["mean"], dtype=np.float32)
        std = np.asarray(transform["node"]["std"], dtype=np.float32)
        variable = np.asarray(transform["node"]["variable_mask"], dtype=bool)
        x[:, variable] = (x[:, variable] - mean[variable]) / std[variable]
        x[:, ~variable] = 0.0
        edge_index = torch.as_tensor(record["edge_index"].astype(np.int64, copy=False), dtype=torch.long)
        data = Data(x=torch.as_tensor(x, dtype=torch.float32), edge_index=edge_index, global_features=global_features)
    if include_target:
        if targets is None or canonical_id not in targets:
            raise RuntimeError(f"training_target_missing:{canonical_id}")
        data.y = torch.tensor([float(targets[canonical_id])], dtype=torch.float32)
    return data


def batch_to_device(examples: list[Any], device, graph: bool):
    from torch_geometric.data import Batch

    if graph:
        return Batch.from_data_list(examples).to(device)

    # The upstream global-only branch only consumes global_features.
    class GlobalBatch:
        pass

    batch = GlobalBatch()
    import torch

    batch.global_features = torch.cat([example.global_features for example in examples], dim=0).to(device)
    # The pinned upstream forward reads/casts these attributes before its
    # graph flag. Empty tensors satisfy that API without introducing graph
    # observations or altering the global-only model's inputs/parameters.
    batch.x = torch.empty((0, 178), dtype=torch.float32, device=device)
    batch.edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    return batch


def model_output(model, batch):
    output = model(batch)
    return output.reshape(-1)


def fit_shot_transform(values: list[float] | tuple[float, ...]) -> dict[str, Any]:
    """Fit the float64 mean/sample standard deviation (ddof=1)."""
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("shots_fit_values_must_be_finite_positive_vector")
    mean = float(x.mean(dtype=np.float64))
    std = float(x.std(ddof=1, dtype=np.float64)) if x.size > 1 else 0.0
    constant = not math.isfinite(std) or std <= 1e-6
    return {
        "mean": mean,
        "std_ddof1": std,
        "constant_support": constant,
        "fit_count": int(x.size),
        "dtype": "float64",
        "ddof": 1,
    }


def transform_shots(value: float, transform: dict[str, Any]) -> float:
    """Standardize a shot count with the fitted statistics; raise if it is not finite and positive."""
    import numpy as np

    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("shots_value_must_be_finite_positive")
    std = float(transform["std_ddof1"])
    if transform["constant_support"]:
        return 0.0
    out = (x - float(transform["mean"])) / std
    if not math.isfinite(out):
        raise ValueError("nonfinite_standardized_shots")
    return float(np.float32(out))


def expand_global_projection(model, torch):
    """Append one zero-weight input to gf_linear1 without changing other state."""
    old = model.gf_linear1
    new = torch.nn.Linear(
        old.in_features + 1,
        old.out_features,
        bias=old.bias is not None,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : old.in_features].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    model.gf_linear1 = new
    return {
        "old_input_width": int(old.in_features),
        "new_input_width": int(new.in_features),
        "added_trainable_parameters": int(new.out_features),
        "old_weight_columns_copied": int(old.in_features),
        "new_column_initialized_zero": True,
    }


def append_shots(example, standardized_shots: float):
    """Return a per-observation copy with z_shots appended to the global row."""
    import torch

    out = copy.copy(example)
    out.global_features = torch.cat(
        (example.global_features, torch.tensor([[standardized_shots]], dtype=torch.float32)), dim=1
    )
    return out


def physical_groups(ids, ledger, node_limit, graph):
    """Keep order and intact graphs; bound CPU staging as well as GPU batches."""
    group, count = [], 0
    for cid in ids:
        nodes = int(ledger[cid]["graph_node_count"]) if graph else 0
        if group and count + nodes > node_limit:
            yield group
            group, count = [], 0
        group.append(cid)
        count += nodes
        if graph and count >= node_limit:
            yield group
            group, count = [], 0
    if group:
        yield group


def loss_step(model, optimizer, ids, variant, node_limit, cache, targets, torch):
    """Each observation has equal weight, including the final partial batch."""
    graph = variant == "mali_full_features_graph"
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for group in physical_groups(ids, cache.context["ledger"], node_limit, graph):
        batch = batch_to_device([cache.get(cid, variant) for cid in group], "cuda:0", graph)
        predicted = model_output(model, batch)
        actual = torch.tensor([targets[cid] for cid in group], dtype=torch.float32, device="cuda:0")
        loss = torch.nn.functional.mse_loss(predicted, actual, reduction="sum") / len(ids)
        loss.backward()
        total += float(loss.detach().cpu())
        del batch, predicted, actual, loss
    optimizer.step()
    return total


EPOCHS = 500
NODE_BUDGET = 250000
CACHE_GIB = 8
METHODS = {
    "M0": {"internal": "mali_full_features_mlp", "graph": False, "shots": False},
    "M1": {"internal": "mali_full_features_mlp", "graph": False, "shots": True},
    "G0": {
        "internal": "mali_full_features_graph",
        "graph": True,
        "shots": False,
    },
    "G1": {
        "internal": "mali_full_features_graph",
        "graph": True,
        "shots": True,
    },
}


class ExampleCache:
    """Cache transformed features by observation ID, retaining row-specific shots."""

    def __init__(self, context, transform, treatment, budget_bytes):
        from collections import OrderedDict

        self.context = context
        self.transform = transform
        self.treatment = treatment
        self.budget = budget_bytes
        self.items = OrderedDict()
        self.bytes = 0
        self.verified = set()
        self.hits = 0
        self.misses = 0

    def get(self, cid, variant=None):
        """Return the cached example for an observation, building and caching it if needed.

        The cache is limited by a byte budget and evicts the least recently used examples. Shot variants
        append the standardized shot count to the example.
        """
        if variant is not None and variant != METHODS[self.treatment]["internal"]:
            raise RuntimeError(f"cache_variant_mismatch:{self.treatment}:{variant}")
        key = (cid, self.treatment)
        if key in self.items:
            self.hits += 1
            value, size = self.items.pop(key)
            self.items[key] = (value, size)
            return value
        self.misses += 1
        spec = METHODS[self.treatment]
        tfm = {"global": self.transform["global"], "node": self.transform["node"]}
        value = _make_example(
            cid,
            spec["internal"],
            self.context["ledger"],
            None,
            tfm,
            self.context["feature_root"],
            "cpu",
            False,
            self.verified,
        )
        if spec["shots"]:
            raw = float(self.context["runs_by_id"][cid]["shots"])
            value = append_shots(value, transform_shots(raw, self.transform["shots"]))
        size = sum(t.numel() * t.element_size() for _, t in value if hasattr(t, "numel"))
        if size <= self.budget:
            while self.items and self.bytes + size > self.budget:
                _, (_, removed) = self.items.popitem(last=False)
                self.bytes -= removed
            self.items[key] = (value, size)
            self.bytes += size
        return value


def fit_transform(context, parts, fold):
    """Fit the feature transforms of a fold on its fit rows only: global features, node features and shots."""
    raw_global = {cid: [float(context["ledger"][cid][f"global_{j:02d}"]) for j in range(51)] for cid in parts["fit"]}
    global_transform = fit_transform_global(raw_global, parts["fit"])
    graph_paths = [recorded(context["ledger"][cid]["graph_artifact"]) for cid in parts["fit"]]
    node_transform = fit_node_transform(graph_paths, parts["fit"])
    shot_fit = [float(context["runs_by_id"][cid]["shots"]) for cid in parts["fit"]]
    return {
        "global": global_transform,
        "node": node_transform,
        "shots": fit_shot_transform(shot_fit),
        "fold": fold,
        "fit_ids_sha256": stable_hash(parts["fit"]),
    }


def build_model(treatment, transform, seed, torch):
    """Build the model of a treatment for a seed, with the shot column added when the treatment uses shots, and move it to the GPU."""
    spec = METHODS[treatment]
    seed_all(seed)
    model_class, model_sha = load_pinned_model()
    old_model = make_model(
        model_class, spec["internal"], len(transform["global"]["retained_indices"]), checkpoint_layers=False
    )
    if spec["graph"]:
        old_model.mask = old_model.mask.to("cuda:0")
    projection = None
    if spec["shots"]:
        constructor_rng = capture_rng_state()
        model = old_model
        projection = expand_global_projection(model, torch)
        restore_rng_state(constructor_rng)
    else:
        model = old_model
    model.to("cuda:0")
    return model, model_sha, projection
