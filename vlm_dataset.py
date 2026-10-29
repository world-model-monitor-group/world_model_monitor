"""Load a monitor dataset without exposing simulator outcomes to a VLM.

Both ``data/events`` and the external ``events_v1`` package use the same
``inputs.jsonl`` / ``labels.jsonl`` split.  Inference receives records from
``inputs.jsonl`` only.  Labels are joined back solely when writing logs and
metrics.  ``dataset.jsonl`` remains a backward-compatible fallback for older
packages, but outcome fields are stripped before model code sees a record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


OUTCOME_FIELDS = {"label", "source", "ground_truth_success", "pose", "label_debug"}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: {exc}") from exc
    return rows


def _by_id(rows: list[dict], path: Path) -> dict[str, dict]:
    out = {}
    for row in rows:
        event_id = row.get("event_id")
        if not event_id:
            raise SystemExit(f"{path}: row without event_id")
        if event_id in out:
            raise SystemExit(f"{path}: duplicate event_id {event_id}")
        out[event_id] = row
    return out


def dataset_digest(dataset_dir: str | Path) -> str:
    """Hash the frozen manifest, or both split files when no manifest exists."""
    root = Path(dataset_dir)
    manifest = root / "SHA256SUMS"
    if manifest.is_file():
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for name in ("inputs.jsonl", "labels.jsonl", "dataset.jsonl"):
        path = root / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def load_monitor_dataset(dataset_dir: str | Path, limit: int = 0):
    """Return ``(input_path, inputs, labels_by_id, digest)``.

    ``inputs`` never contain outcome/source fields.  If pose records are
    present, their event-ID set must exactly match the model inputs; this is
    the paired-comparison guard that ensures pose and VLM monitors score the
    same physical events.
    """
    root = Path(dataset_dir)
    split_inputs = root / "inputs.jsonl"
    input_path = split_inputs if split_inputs.is_file() else root / "dataset.jsonl"
    raw_inputs = _read_jsonl(input_path)

    label_path = root / "labels.jsonl"
    if label_path.is_file():
        labels = _by_id(_read_jsonl(label_path), label_path)
    else:
        labels = _by_id([
            {key: row[key] for key in ("event_id", "label", "source", "ground_truth_success")
             if key in row}
            for row in raw_inputs
        ], input_path)

    inputs = [{key: value for key, value in row.items() if key not in OUTCOME_FIELDS}
              for row in raw_inputs]
    inputs_by_id = _by_id(inputs, input_path)
    if set(inputs_by_id) != set(labels):
        missing_labels = sorted(set(inputs_by_id) - set(labels))[:5]
        missing_inputs = sorted(set(labels) - set(inputs_by_id))[:5]
        raise SystemExit(f"input/label event IDs differ; missing labels={missing_labels}, "
                         f"missing inputs={missing_inputs}")
    for event_id, label in labels.items():
        if label.get("label") not in ("SUCCESS", "FAILURE"):
            raise SystemExit(f"{label_path}: {event_id} is not a binary scored event")

    pose_path = root / "poses.jsonl"
    if pose_path.is_file():
        pose_ids = set(_by_id(_read_jsonl(pose_path), pose_path))
        if pose_ids != set(inputs_by_id):
            raise SystemExit("poses.jsonl and inputs.jsonl do not contain identical event IDs")

    ordered = [inputs_by_id[row["event_id"]] for row in inputs]
    if limit:
        ordered = ordered[:limit]
        keep = {row["event_id"] for row in ordered}
        labels = {event_id: label for event_id, label in labels.items() if event_id in keep}
    if not ordered:
        raise SystemExit("dataset has no events")
    return input_path, ordered, labels, dataset_digest(root)
