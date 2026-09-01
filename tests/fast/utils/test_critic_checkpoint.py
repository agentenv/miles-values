from __future__ import annotations

import json

import pytest

from miles.utils.critic_checkpoint import (
    MARKER_NAME,
    is_trained_model_only_critic,
    mark_trained_model_only_critic,
)


def _complete_checkpoint(tmp_path, iteration: int = 47):
    root = tmp_path / "critic"
    step = root / f"iter_{iteration:07d}"
    step.mkdir(parents=True)
    (step / ".metadata").write_bytes(b"metadata")
    (root / "latest_checkpointed_iteration.txt").write_text(str(iteration), encoding="utf-8")
    return root


def test_trained_model_only_marker_round_trip(tmp_path):
    root = _complete_checkpoint(tmp_path)

    mark_trained_model_only_critic(root, 47)

    assert is_trained_model_only_critic(root)
    payload = json.loads((root / MARKER_NAME).read_text(encoding="utf-8"))
    assert payload["iteration"] == 47
    assert payload["value_head"] == "trained-preserve"


@pytest.mark.parametrize("damage", ["tracker", "metadata", "marker"])
def test_trained_model_only_marker_fails_closed(tmp_path, damage):
    root = _complete_checkpoint(tmp_path)
    mark_trained_model_only_critic(root, 47)
    if damage == "tracker":
        (root / "latest_checkpointed_iteration.txt").write_text("46", encoding="utf-8")
    elif damage == "metadata":
        (root / "iter_0000047" / ".metadata").unlink()
    else:
        (root / MARKER_NAME).write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError):
        is_trained_model_only_critic(root)


def test_absent_marker_is_an_ordinary_bootstrap_checkpoint(tmp_path):
    root = _complete_checkpoint(tmp_path)

    assert not is_trained_model_only_critic(root)


def test_marker_refuses_incomplete_checkpoint(tmp_path):
    root = tmp_path / "critic"
    root.mkdir()
    with pytest.raises(RuntimeError, match="tracker"):
        mark_trained_model_only_critic(root, 47)
