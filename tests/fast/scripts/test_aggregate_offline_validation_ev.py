"""Tests for exact multi-island value-EV aggregation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "tools" / "aggregate_offline_validation_ev.py"


def _line(step: int, *, target: float, residual: float) -> str:
    payload = {
        "value_ev_n": 1.0,
        "value_returns_sum": target,
        "value_returns_sq_sum": target * target,
        "value_residual_sum": residual,
        "value_residual_sq_sum": residual * residual,
    }
    return f"critic-step {step}: {payload}\n"


def _real_line(step: int, *, target: float, residual: float) -> str:
    payload = {
        "train/critic-value_ev_n": 1.0,
        "train/critic-value_returns_sum": target,
        "train/critic-value_returns_sq_sum": target * target,
        "train/critic-value_residual_sum": residual,
        "train/critic-value_residual_sq_sum": residual * residual,
        "train/critic-value_loss": 0.5,
        "train/step": step,
    }
    return f"critic-step {step}: {payload}\n"


def test_multiple_logs_are_pooled_without_step_overwrite(tmp_path: Path) -> None:
    first = tmp_path / "island-0.log"
    second = tmp_path / "island-1.log"
    first.write_text(
        _line(10, target=0.0, residual=0.0) + _line(11, target=1.0, residual=0.0),
        encoding="utf-8",
    )
    second.write_text(
        _line(10, target=0.0, residual=0.25) + _line(11, target=1.0, residual=-0.25),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(first),
            str(second),
            "--validation-start-rollout",
            "10",
            "--num-rollout",
            "12",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)

    assert report["log_count"] == 2
    assert report["validation_batches_per_log"] == 2
    assert report["validation_batches"] == 4
    assert report["active_tokens"] == 4
    assert report["held_out_explained_variance"] == pytest.approx(0.875)
    assert report["critic_mse"] == pytest.approx(0.03125)
    assert report["constant_baseline_mse"] == pytest.approx(0.25)
    assert report["prediction_mean"] == pytest.approx(0.5)
    assert report["absolute_calibration_error"] == pytest.approx(0.0)
    assert len(report["per_log"]) == 2


def test_each_log_must_cover_the_full_requested_range(tmp_path: Path) -> None:
    complete = tmp_path / "complete.log"
    incomplete = tmp_path / "incomplete.log"
    complete.write_text(
        _line(10, target=0.0, residual=0.0) + _line(11, target=1.0, residual=0.0),
        encoding="utf-8",
    )
    incomplete.write_text(_line(10, target=0.0, residual=0.0), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(complete),
            str(incomplete),
            "--validation-start-rollout",
            "10",
            "--num-rollout",
            "12",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "missing critic stats for rollout ids: [11]" in result.stderr


def test_exact_log_train_step_prefixes_are_parsed(tmp_path: Path) -> None:
    log = tmp_path / "learner.log"
    log.write_text(
        _real_line(364, target=0.0, residual=-0.1)
        + _real_line(365, target=1.0, residual=0.2),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(log),
            "--validation-start-rollout",
            "364",
            "--num-rollout",
            "366",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)

    assert report["validation_batches"] == 2
    assert report["active_tokens"] == 2


def test_minimum_ev_gate_returns_distinct_failure(tmp_path: Path) -> None:
    log = tmp_path / "learner.log"
    log.write_text(
        _real_line(10, target=0.0, residual=0.0)
        + _real_line(11, target=1.0, residual=1.0),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(log),
            "--validation-start-rollout",
            "10",
            "--num-rollout",
            "12",
            "--minimum-explained-variance",
            "0",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 3
    assert json.loads(result.stdout)["held_out_explained_variance"] == pytest.approx(0.0)
