#!/usr/bin/env python3
"""Build the inputs of the compiled-circuit models from the saved compiled circuits, without runtime labels.

    python3 experiments/prepare_compiled_inputs.py --output work/compiled_inputs [--workers 4]

Writes one graph file per distinct compiled circuit and backend (graphs/<key>.npz, with the 51 global
features), the sums needed to standardize the node features (graphs/<key>.json), and for every
observation its key and 18 circuit descriptors (observations.csv). Finished graphs are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
import sys
from collections import Counter
from functools import partial
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from benchmark26 import compiled_features as cf  # noqa: E402
from benchmark26.data import ARTIFACTS, STUDY, atomic_csv, rows, sha  # noqa: E402

ANALYTICAL = ARTIFACTS / "postfreeze_unified_analytical_completion_v1"
COMPILED = ARTIFACTS / "benchmark_v3/real_qpu/compiled_unified"
OPERATIONS = ("rz", "sx", "x", "ecr", "cz", "measure", "reset", "delay", "barrier")
SAVED = ("depth_1q", "depth_2q", "unitary_depth", "hyperq_full_seconds", "hyperq_unitary_seconds")
STATE: dict = {}


def start_worker() -> None:
    STATE.update(extractor=cf.load_pinned_global_extractor()[0], registry=cf.load_snapshot_registry(), calibration={})


def node_sums(graph: dict) -> dict:
    """Count, sum and sum of squares of the 178 node features of a graph."""
    total, squares = np.zeros(178, np.float64), np.zeros(178, np.float64)
    total[:46] = squares[:46] = np.bincount(graph["node_type"].astype(np.int64), minlength=46)[:46]
    first, second = graph["wire0"].astype(np.int64), graph["wire1"].astype(np.int64)
    wires = np.concatenate([first[first != 255], second[(second != 255) & (second != first)]])
    total[46:173] = squares[46:173] = np.bincount(wires, minlength=127)[:127]
    for column, name in enumerate(("t1_0", "t2_0", "t1_1", "t2_1", "node_index"), 173):
        values = graph[name].astype(np.float64)
        total[column], squares[column] = values.sum(), np.dot(values, values)
    return {"count": len(graph["node_type"]), "sum": total.tolist(), "sumsq": squares.tolist()}


def build_graph(output: Path, task: tuple) -> str:
    key, row, representation = task
    path = output / f"{key}.npz"
    if path.with_suffix(".json").exists():
        return key
    source = COMPILED / "graphs" / row["graph_file"]
    if sha(source) != row["graph_file_sha256"]:
        raise RuntimeError(f"compiled_circuit_changed:{source.name}")
    with source.open("rb") as handle:
        circuit = pickle.load(handle)
    features, _ = cf.extract_global_features_from_record(circuit, representation, STATE["extractor"])
    snapshot = (representation["target_snapshot_id"], representation["target_properties_sha256"])
    if snapshot not in STATE["calibration"]:
        STATE["calibration"][snapshot] = cf.snapshot_t1_t2(representation, STATE["registry"])[0]
    graph, _ = cf.compact_graph_record_from_record(circuit, STATE["calibration"][snapshot])
    partial_path = path.with_suffix(".partial")
    with partial_path.open("wb") as handle:
        np.savez_compressed(handle, **graph, compiled_global=np.asarray(features, dtype=np.float32))
    os.replace(partial_path, path)
    path.with_suffix(".json").write_text(json.dumps(node_sums(graph)) + "\n")
    return key


def descriptors(row: dict, saved: dict, counts: dict) -> dict:
    """The 18 descriptors of a compiled circuit: operation counts, active qubits, depths and durations."""
    name = row["graph_file"]
    if name not in counts:
        with (COMPILED / "graphs" / name).open("rb") as handle:
            circuit = pickle.load(handle)
        found = Counter(circuit["names"])
        counts[name] = {
            **{f"count_{op}": int(found[op]) for op in OPERATIONS},
            "count_other": sum(found.values()) - sum(found[op] for op in OPERATIONS),
            "count_total": int(circuit["operation_count"]),
            "count_two_qubit": sum(int(n) == 2 for n in circuit["arity"]),
            "active_qubits": len({int(q) for wire in ("q0", "q1", "q2", "q3") for q in circuit[wire] if q >= 0}),
        }
    return {**counts[name], **{k: saved[k] for k in SAVED}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    graphs = args.output / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)
    panel = {r["canonical_observation_id"]: r for r in rows(STUDY / "cohort/panel.csv")}
    representations = {r["canonical_row_id"]: r for r in rows(COMPILED / "representation_rows.csv")}
    saved = {(r["graph_file"], r["snapshot_id"]): r for r in rows(ANALYTICAL / "raw_features.csv")}
    tasks, counts, table = {}, {}, []
    for row in rows(ANALYTICAL / "lineage.csv"):
        cid = row["canonical_observation_id"]
        rep = representations[panel[cid]["feature_source_observation_id"]]
        if rep["target_snapshot_id"] != row["snapshot_id"]:
            raise RuntimeError(f"backend_snapshot_mismatch:{cid}")
        identity = [row["graph_file"], row["snapshot_id"], rep["target_properties_sha256"], rep["gate_counts_json"],
                    rep["structural_depth"], rep["register_width"]]
        key = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        tasks.setdefault(key, (key, row, rep))
        table.append({"canonical_observation_id": cid, "graph": key,
                      **descriptors(row, saved[(row["graph_file"], row["snapshot_id"])], counts)})
    if len(table) != len(panel) or {r["canonical_observation_id"] for r in table} != set(panel):
        raise RuntimeError("observations_missing")
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=start_worker) as pool:
        for done, _ in enumerate(pool.imap_unordered(partial(build_graph, graphs), tasks.values()), 1):
            if done % 100 == 0 or done == len(tasks):
                print(f"{done} of {len(tasks)} graphs", flush=True)
    atomic_csv(args.output / "observations.csv", table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
