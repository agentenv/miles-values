"""Explicit contract for trained, model-only critic checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path

MARKER_NAME = ".miles-trained-critic-model-only-v1.json"
_SCHEMA = "miles-trained-critic-model-only-v1"


def _checkpoint_iteration_dir(iteration: int) -> str:
    return f"iter_{iteration:07d}"


def mark_trained_model_only_critic(checkpoint_root: str | os.PathLike[str], iteration: int) -> None:
    """Atomically mark a completed model-only critic checkpoint as trained.

    The marker is written only after every distributed save rank has returned.
    Loaders use it to distinguish a trained value head from a base language
    model checkpoint whose vocabulary output layer must be replaced with zeros.
    """

    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"invalid critic checkpoint iteration: {iteration!r}")
    root = Path(checkpoint_root)
    tracker = root / "latest_checkpointed_iteration.txt"
    metadata = root / _checkpoint_iteration_dir(iteration) / ".metadata"
    if not tracker.is_file() or tracker.read_text(encoding="utf-8").strip() != str(iteration):
        raise RuntimeError(f"critic checkpoint tracker does not publish iteration {iteration}: {tracker}")
    if not metadata.is_file():
        raise RuntimeError(f"critic checkpoint is missing distributed metadata: {metadata}")

    marker = root / MARKER_NAME
    temporary = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
    payload = {
        "schema": _SCHEMA,
        "iteration": iteration,
        "optimizer_state": "omitted",
        "rng_state": "omitted",
        "value_head": "trained-preserve",
    }
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, marker)


def is_trained_model_only_critic(checkpoint_root: str | os.PathLike[str] | None) -> bool:
    """Return true only for a complete checkpoint matching its explicit marker.

    An absent marker denotes an ordinary actor/bootstrap checkpoint.  Once a
    marker exists, however, any malformed or stale contract is an error: falling
    back to bootstrap behavior would silently zero a trained value head.
    """

    if checkpoint_root is None:
        return False
    root = Path(checkpoint_root)
    marker = root / MARKER_NAME
    tracker = root / "latest_checkpointed_iteration.txt"
    if not marker.exists():
        return False
    if not marker.is_file() or not tracker.is_file():
        raise RuntimeError(f"invalid trained critic checkpoint contract under {root}")
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        iteration = payload["iteration"]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid trained critic checkpoint marker: {marker}") from exc
    if (
        payload.get("schema") != _SCHEMA
        or payload.get("optimizer_state") != "omitted"
        or payload.get("rng_state") != "omitted"
        or payload.get("value_head") != "trained-preserve"
        or not isinstance(iteration, int)
        or iteration < 0
    ):
        raise RuntimeError(f"invalid trained critic checkpoint marker: {marker}")
    try:
        if tracker.read_text(encoding="utf-8").strip() != str(iteration):
            raise RuntimeError(f"trained critic marker/tracker iteration mismatch under {root}")
    except OSError as exc:
        raise RuntimeError(f"cannot read trained critic tracker: {tracker}") from exc
    metadata = root / _checkpoint_iteration_dir(iteration) / ".metadata"
    if not metadata.is_file():
        raise RuntimeError(f"trained critic checkpoint is incomplete: {metadata}")
    return True
