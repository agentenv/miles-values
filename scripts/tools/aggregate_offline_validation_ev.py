#!/usr/bin/env python3
"""Aggregate exact explained variance from one or more Miles critic logs.

Each island reuses the same rollout IDs, so rows are keyed by ``(log, step)``.
Keying only by step silently overwrites all but one island when logs are
concatenated.  Every supplied log must cover the complete requested range.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"critic-step\s+(\d+):\s+(\{.*\})\s*$")
KEYS = (
    "value_ev_n",
    "value_returns_sum",
    "value_returns_sq_sum",
    "value_residual_sum",
    "value_residual_sq_sum",
)


def _canonical_statistics(payload: dict[str, object]) -> dict[str, float] | None:
    """Normalize structured exports and the exact keys emitted by Miles logs."""

    result: dict[str, float] = {}
    for key in KEYS:
        aliases = (key, f"train/critic-{key}")
        present = [alias for alias in aliases if alias in payload]
        if not present:
            return None
        values = [float(payload[alias]) for alias in present]
        if any(value != values[0] for value in values[1:]):
            raise RuntimeError(f"conflicting aliases for {key}: {present}")
        result[key] = values[0]
    return result


def _statistics(rows: list[dict[str, float]]) -> dict[str, float]:
    n = math.fsum(row["value_ev_n"] for row in rows)
    if n <= 0:
        raise RuntimeError("value EV statistics contain no active tokens")
    ret_sum = math.fsum(row["value_returns_sum"] for row in rows)
    ret_sq = math.fsum(row["value_returns_sq_sum"] for row in rows)
    res_sum = math.fsum(row["value_residual_sum"] for row in rows)
    res_sq = math.fsum(row["value_residual_sq_sum"] for row in rows)
    ret_var = max(0.0, ret_sq / n - (ret_sum / n) ** 2)
    res_var = max(0.0, res_sq / n - (res_sum / n) ** 2)
    critic_mse = res_sq / n
    returns_mean = ret_sum / n
    residual_mean = res_sum / n
    ev = 1.0 - res_var / ret_var if ret_var > 1e-12 else 0.0
    return {
        "active_tokens": n,
        "returns_mean": returns_mean,
        "returns_variance": ret_var,
        "prediction_mean": returns_mean - residual_mean,
        "residual_mean": residual_mean,
        "residual_variance": res_var,
        "critic_mse": critic_mse,
        "constant_baseline_mse": ret_var,
        "absolute_calibration_error": abs(residual_mean),
        "explained_variance": ev,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path, nargs="+")
    parser.add_argument("--validation-start-rollout", type=int, required=True)
    parser.add_argument("--num-rollout", type=int, required=True)
    parser.add_argument("--minimum-explained-variance", type=float)
    args = parser.parse_args()

    if args.num_rollout <= args.validation_start_rollout:
        raise ValueError("--num-rollout must exceed --validation-start-rollout")
    resolved_logs = [path.expanduser().resolve() for path in args.log]
    if len(set(resolved_logs)) != len(resolved_logs):
        raise ValueError("each critic log may be supplied only once")
    expected = set(range(args.validation_start_rollout, args.num_rollout))
    by_log: dict[Path, dict[int, dict[str, float]]] = {}
    for path in resolved_logs:
        by_step: dict[int, dict[str, float]] = {}
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = ANSI_RE.sub("", raw)
            match = STEP_RE.search(line)
            if not match:
                continue
            step = int(match.group(1))
            if not (args.validation_start_rollout <= step < args.num_rollout):
                continue
            payload = ast.literal_eval(match.group(2))
            if not isinstance(payload, dict):
                raise RuntimeError(f"{path}: critic step {step} is not a mapping")
            statistics = _canonical_statistics(payload)
            if statistics is not None:
                by_step[step] = statistics
        missing = sorted(expected - by_step.keys())
        if missing:
            raise RuntimeError(f"{path}: missing critic stats for rollout ids: {missing}")
        by_log[path] = by_step

    rows = [row for by_step in by_log.values() for _, row in sorted(by_step.items())]
    pooled = _statistics(rows)

    result = {
        "validation_rollout_start": args.validation_start_rollout,
        "validation_rollout_end_exclusive": args.num_rollout,
        "log_count": len(by_log),
        "validation_batches_per_log": len(expected),
        "validation_batches": len(rows),
        **pooled,
        "held_out_explained_variance": pooled["explained_variance"],
        "per_log": {str(path): _statistics([row for _, row in sorted(by_step.items())]) for path, by_step in by_log.items()},
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if (
        args.minimum_explained_variance is not None
        and pooled["explained_variance"] <= args.minimum_explained_variance
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
