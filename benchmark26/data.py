"""Paths of the external inputs, the dataset without its labels, the labels, and the partitions of every split."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


ARTIFACTS = _env_path("B26_ARTIFACTS", ROOT / "artifacts")  # `artifacts/` of the unzipped study files
MALI_SOURCE = _env_path("B26_MALI_SOURCE", ROOT / "inputs/mali")  # clone of the Ma-Li repository
QONDUCTOR_SOURCE = _env_path("B26_QONDUCTOR_SOURCE", ROOT / "inputs/qonductor")  # clone of Qonductor-SC25


def recorded(path: str | Path) -> Path:
    """Resolve a file name recorded in the study files, such as `artifacts/...`."""
    text = str(path)
    return ARTIFACTS / text.removeprefix("artifacts/") if text.startswith("artifacts/") else ROOT / text



# Dataset and splits.
STUDY = ARTIFACTS / "postfreeze_qpu_workflow_mean_expansion_v1"
SPLITS = STUDY / "splits"


def sha(path):
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(path):
    """Read a UTF-8 CSV file into a list of dicts."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_targets(allowed_ids):
    """Return the target seconds of the allowed observation IDs.

    Raises if the set is empty, a target is not positive and finite, an ID is duplicated, or a target is
    missing.
    """
    allowed = set(allowed_ids)
    if not allowed:
        raise RuntimeError("refuse_empty_allowed_target_partition")
    target_path = STUDY / "cohort/targets.csv"
    found = {}
    with target_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r["canonical_observation_id"]
            if cid not in allowed:
                continue
            y = float(r["target_seconds"])
            if not math.isfinite(y) or y <= 0:
                raise RuntimeError(f"invalid_allowed_target:{cid}")
            if cid in found:
                raise RuntimeError(f"duplicate_allowed_target:{cid}")
            found[cid] = y
    if set(found) != allowed:
        raise RuntimeError(f"allowed_target_population_incomplete:{len(found)}/{len(allowed)}")
    return found


def atomic_json(path, value):
    """Write a value as JSON through a temporary `.partial` file and rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with tmp.open("rb") as f:
        import os

        os.fsync(f.fileno())
    import os

    os.replace(tmp, path)


def atomic_csv(path, values, fieldnames=None):
    """Write rows as a CSV file atomically; raise if there are none."""
    if not values:
        raise RuntimeError(f"refuse_empty_csv:{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(values[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(values)
        f.flush()
        import os

        os.fsync(f.fileno())
    import os

    os.replace(tmp, path)


def load_context(evaluation: str) -> dict:
    """Load the dataset and splits of an evaluation (E1, E2 or E3) and verify them.

    Checks the 3,443 observations and their feature ledger, the positive shot counts, and the outer and
    inner splits. Runtime labels are read separately by `load_targets`.
    """
    if evaluation not in {"E1", "E2", "E3"}:
        raise ValueError(f"unknown_evaluation:{evaluation}")
    dataset_dir = STUDY / "cohort"
    run_rows = rows(dataset_dir / "panel.csv")
    ledger_rows = rows(dataset_dir / "feature_ledger.csv")
    runs_by_id = {r["canonical_observation_id"]: r for r in run_rows}
    ledger = {}
    for p, l in zip(run_rows, ledger_rows):
        if p["canonical_observation_id"] != l["canonical_observation_id"]:
            raise RuntimeError("panel_ledger_order_or_identity_mismatch")
        cid = p["canonical_observation_id"]
        ledger[cid] = {
            **l,
            "graph_file": l["graph_artifact"],
            "graph_artifact": l["graph_artifact"],
            "graph_artifact_sha256": l["graph_artifact_sha256"],
            "graph_node_count": l["graph_node_count"],
            "graph_edge_count": l["graph_edge_count"],
            "graph_status": "available",
            "global_status": "available",
            **{f"global_{i:02d}": l[f"global_{i:02d}"] for i in range(51)},
        }
    if len(run_rows) != 3443 or len(ledger) != 3443 or len(runs_by_id) != 3443:
        raise RuntimeError("expanded_panel_identity_mismatch")
    if any(float(r["shots"]) <= 0 for r in run_rows):
        raise RuntimeError("invalid_shots")
    run_ids = sorted(ledger)
    base = {
        "run_rows": run_rows,
        "runs_by_id": runs_by_id,
        "ledger": ledger,
        "feature_root": ROOT,
        "all_ids": set(run_ids),
        "evaluation": evaluation,
    }
    if evaluation in {"E1", "E2"}:
        outer = rows(SPLITS / f"{evaluation}_outer.csv")
        inner = rows(SPLITS / f"{evaluation}_inner.csv")
        om = {r["canonical_observation_id"]: r for r in outer}
        if len(om) != 3443 or set(om) != set(ledger):
            raise RuntimeError(f"split_outer_id_mismatch:{evaluation}")
        for fold in range(5):
            ir = [r for r in inner if int(r["outer_fold"]) == fold]
            expected = {cid for cid in ledger if int(om[cid]["outer_fold"]) != fold}
            if {r["canonical_observation_id"] for r in ir} != expected:
                raise RuntimeError(f"split_inner_train_identity_mismatch:{evaluation}:{fold}")
        base.update({"outer": om, "inner": inner, "case_count": 5})
    else:
        outer = rows(SPLITS / "E3_outer.csv")
        inner = rows(SPLITS / "E3_inner.csv")
        cases = sorted({r["heldout_backend"] for r in outer})
        if len(cases) != 10 or len(outer) != 3443 * 10:
            raise RuntimeError("E3_outer_case_identity_mismatch")
        base.update({"outer": outer, "inner": inner, "cases": cases, "case_count": len(cases)})
    return base


def parts_for(context, fold):
    """Return the fit, validation and test IDs of a fold, with the inner cross-validation folds.

    For E1 and E2 the fold is an outer fold; for E3 it is a held-out backend. Inner fold 0 is validation
    and the others are fit. Raises on overlapping IDs, on group leakage between fit and validation (E1,
    E3) and between train and test (E1).
    """
    ev = context["evaluation"]
    all_ids = context["all_ids"]
    group = {r["canonical_observation_id"]: r["group_id"] for r in context["run_rows"]}
    if ev in {"E1", "E2"}:
        outer = context["outer"]
        test = sorted(cid for cid, r in outer.items() if int(r["outer_fold"]) == fold)
        train = sorted(all_ids - set(test))
        ir = [r for r in context["inner"] if int(r["outer_fold"]) == fold]
        assignment = {r["canonical_observation_id"]: int(r["inner_fold"]) for r in ir}
    else:
        b = context["cases"][fold]
        outer = [r for r in context["outer"] if r["heldout_backend"] == b]
        test = sorted(r["canonical_observation_id"] for r in outer if r["partition"] == "test")
        train = sorted(r["canonical_observation_id"] for r in outer if r["partition"] == "train")
        ir = [r for r in context["inner"] if r["heldout_backend"] == b]
        assignment = {r["canonical_observation_id"]: int(r["inner_fold"]) for r in ir}
    if set(train) & set(test) or set(train) | set(test) != all_ids:
        raise RuntimeError(f"outer_partition_invalid:{ev}:{fold}")
    if set(assignment) != set(train) or set(assignment.values()) != {0, 1, 2, 3}:
        raise RuntimeError(f"inner_assignment_invalid:{ev}:{fold}")
    fit = sorted(c for c in train if assignment[c] != 0)
    validation = sorted(c for c in train if assignment[c] == 0)
    if set(fit) & set(validation) or set(fit) & set(test) or set(validation) & set(test):
        raise RuntimeError(f"id_overlap:{ev}:{fold}")
    if ev in {"E1", "E3"} and {group[c] for c in fit} & {group[c] for c in validation}:
        raise RuntimeError(f"inner_group_leakage:{ev}:{fold}")
    if ev == "E1" and {group[c] for c in train} & {group[c] for c in test}:
        raise RuntimeError(f"outer_group_leakage:{ev}:{fold}")
    inner_cv = {
        k: (sorted(c for c in train if assignment[c] != k), sorted(c for c in train if assignment[c] == k))
        for k in range(4)
    }
    return {
        "train": train,
        "fit": fit,
        "validation": validation,
        "test": test,
        "assignments": assignment,
        "inner_cv": inner_cv,
    }
