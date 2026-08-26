#!/usr/bin/env python3
"""Aggregate exact held-out explained variance from Miles critic-step logs."""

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--validation-start-rollout", type=int, required=True)
    parser.add_argument("--num-rollout", type=int, required=True)
    args = parser.parse_args()

    by_step: dict[int, dict[str, float]] = {}
    for raw in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_RE.sub("", raw)
        match = STEP_RE.search(line)
        if not match:
            continue
        step = int(match.group(1))
        if not (args.validation_start_rollout <= step < args.num_rollout):
            continue
        payload = ast.literal_eval(match.group(2))
        if all(key in payload for key in KEYS):
            by_step[step] = {key: float(payload[key]) for key in KEYS}

    expected = set(range(args.validation_start_rollout, args.num_rollout))
    missing = sorted(expected - by_step.keys())
    if missing:
        raise RuntimeError(f"missing held-out critic stats for rollout ids: {missing}")

    n = math.fsum(row["value_ev_n"] for row in by_step.values())
    ret_sum = math.fsum(row["value_returns_sum"] for row in by_step.values())
    ret_sq = math.fsum(row["value_returns_sq_sum"] for row in by_step.values())
    res_sum = math.fsum(row["value_residual_sum"] for row in by_step.values())
    res_sq = math.fsum(row["value_residual_sq_sum"] for row in by_step.values())
    ret_var = ret_sq / n - (ret_sum / n) ** 2
    res_var = res_sq / n - (res_sum / n) ** 2
    ev = 1.0 - res_var / ret_var if ret_var > 1e-12 else 0.0

    result = {
        "validation_rollout_start": args.validation_start_rollout,
        "validation_rollout_end_exclusive": args.num_rollout,
        "validation_batches": len(by_step),
        "active_tokens": n,
        "returns_mean": ret_sum / n,
        "returns_variance": ret_var,
        "residual_mean": res_sum / n,
        "residual_variance": res_var,
        "held_out_explained_variance": ev,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
