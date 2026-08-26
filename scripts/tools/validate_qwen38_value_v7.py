#!/usr/bin/env python3
"""Fail-closed static/runtime preflight for the Qwen3.8 value v7 launch."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


class ValidationError(ValueError):
    pass


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{name} must be an object")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer")
    return value


def _positive_integer(value: Any, name: str) -> int:
    result = _integer(value, name)
    if result <= 0:
        raise ValidationError(f"{name} must be positive")
    return result


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read JSON {path}: {exc}") from exc
    return _object(value, str(path))


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ValidationError("config schema_version must be 1")
    context = _object(config.get("context"), "context")
    for name in ("seq_length", "encoder_seq_length", "max_position_embeddings"):
        if context.get(name) != 262144:
            raise ValidationError(f"context.{name} must be 262144")

    topology = _object(config.get("topology"), "topology")
    required_topology = {
        "num_islands": 6,
        "gpus_per_island": 8,
        "tensor_parallel": 4,
        "pipeline_parallel": 1,
        "context_parallel": 2,
        "data_parallel": 1,
        "micro_batch_size": 1,
    }
    for name, expected in required_topology.items():
        if topology.get(name) != expected:
            raise ValidationError(f"topology.{name} must be {expected}")
    derived_dp = topology["gpus_per_island"] // (
        topology["tensor_parallel"] * topology["pipeline_parallel"] * topology["context_parallel"]
    )
    if derived_dp != topology["data_parallel"]:
        raise ValidationError(f"derived DP={derived_dp}, configured DP={topology['data_parallel']}")

    data = _object(config.get("data"), "data")
    if data.get("attention_cost") != "token_length_squared":
        raise ValidationError("data.attention_cost must be token_length_squared")
    if data.get("expected_train_samples") != 2610 or data.get("expected_validation_samples") != 295:
        raise ValidationError("expected train/validation samples must be 2610/295")
    if data.get("long_sample_threshold") != 131072:
        raise ValidationError("data.long_sample_threshold must be 131072")
    if data.get("train_rollout_count") != 364:
        raise ValidationError("data.train_rollout_count must be 364")
    if data.get("validation_rollout_count") != 31 or data.get("validation_start_rollout") != 364:
        raise ValidationError("validation must be separate rollout IDs 364..394")
    if data.get("one_optimizer_step_per_rollout") is not True:
        raise ValidationError("one_optimizer_step_per_rollout must be true")
    if data.get("dynamic_microbatch_packing") is not False:
        raise ValidationError("dynamic_microbatch_packing must be false")
    nominal = data.get("nominal_global_batch_size_by_island")
    if nominal != [5, 4, 4, 4, 4, 4]:
        raise ValidationError("unexpected nominal global batch sizes")

    checkpoint = _object(config.get("checkpoint"), "checkpoint")
    required_checkpoint = {
        "save_interval_learner_steps": 15,
        "save_retain_interval": 1000000,
        "format": "torch_dist",
        "fully_parallel_save": True,
        "save_optimizer": True,
        "async_save": False,
    }
    for name, expected in required_checkpoint.items():
        if checkpoint.get(name) != expected:
            raise ValidationError(f"checkpoint.{name} must be {expected!r}")
    local_root = checkpoint.get("node_local_root")
    if not isinstance(local_root, str) or not local_root.startswith("/data/local-runs/"):
        raise ValidationError("checkpoint.node_local_root must be below /data/local-runs")
    _positive_integer(checkpoint.get("minimum_free_bytes"), "checkpoint.minimum_free_bytes")

    if config.get("learner_budget_steps") != 364:
        raise ValidationError("learner_budget_steps must be 364")
    precision = _object(config.get("precision"), "precision")
    required_precision = {
        "grad_reduce_in_bf16": True,
        "loss_scale": 0.0009765625,
        "use_precision_aware_optimizer": True,
        "offload_optimizer_states": True,
        "accumulate_allreduce_grads_in_fp32": False,
    }
    for name, expected in required_precision.items():
        if precision.get(name) != expected:
            raise ValidationError(f"precision.{name} must be {expected!r}")


def validate_manifest(config: dict[str, Any], manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != 2:
        raise ValidationError("manifest schema_version must be 2")
    if manifest.get("dataset_version") != "qwen38-value-six-islands-fresh-v7":
        raise ValidationError("manifest dataset_version mismatch")
    if manifest.get("strategy") != "fixed-cardinality-lpt-by-true-token-length-squared":
        raise ValidationError("manifest is not the v7 attention-LPT dataset")
    if manifest.get("balancing_cost") != "len(tokens)^2" or manifest.get("max_sequence_length") != 262144:
        raise ValidationError("manifest attention cost/context mismatch")
    if manifest.get("sample_storage") != "independent-unpacked-records":
        raise ValidationError("manifest samples are not independent unpacked records")
    if manifest.get("long_sample_threshold") != config["data"]["long_sample_threshold"]:
        raise ValidationError("manifest long-sample threshold mismatch")
    if manifest.get("num_islands") != 6:
        raise ValidationError("manifest num_islands must be 6")
    expected_ids = {"train": list(range(364)), "validation": list(range(364, 395))}
    if manifest.get("train_rollout_ids") != expected_ids["train"]:
        raise ValidationError("train rollout IDs mismatch")
    if manifest.get("validation_rollout_ids") != expected_ids["validation"]:
        raise ValidationError("validation rollout IDs mismatch")

    source = _object(manifest.get("source"), "manifest.source")
    verification = _object(manifest.get("verification"), "manifest.verification")
    expected_samples = {
        "train": config["data"]["expected_train_samples"],
        "validation": config["data"]["expected_validation_samples"],
    }
    for split_name, expected_count in expected_samples.items():
        source_split = _object(source.get(split_name), f"source.{split_name}")
        if source_split.get("sample_count") != expected_count:
            raise ValidationError(f"{split_name} source sample count mismatch")
        check = _object(verification.get(split_name), f"verification.{split_name}")
        for key in ("source_sample_count", "assigned_sample_count", "unique_assigned_sample_count"):
            if check.get(key) != expected_count:
                raise ValidationError(f"{split_name} verification {key} mismatch")
        for key in ("duplicate_count", "omission_count", "unexpected_count"):
            if check.get(key) != 0:
                raise ValidationError(f"{split_name} verification {key} must be zero")
        if check.get("within_max_sequence_length") is not True or check.get("samples_are_independent_unpacked_records") is not True:
            raise ValidationError(f"{split_name} sample verification contract failed")

    balance = _object(manifest.get("balance"), "manifest.balance")
    train_balance = _object(balance.get("train_attention_cost"), "balance.train_attention_cost")
    ratio = train_balance.get("max_over_min")
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 1 <= ratio <= config["data"]["max_train_attention_cost_ratio"]:
        raise ValidationError(f"train attention cost ratio is invalid or too high: {ratio!r}")

    islands = manifest.get("islands")
    if not isinstance(islands, list) or len(islands) != 6:
        raise ValidationError("manifest must contain six islands")
    if [item.get("island_id") for item in islands] != list(range(6)):
        raise ValidationError("manifest island IDs mismatch")
    nominal = config["data"]["nominal_global_batch_size_by_island"]
    train_counts: list[int] = []
    validation_counts: list[int] = []
    for island_id, island in enumerate(islands):
        if island.get("directory") != f"island_{island_id}":
            raise ValidationError(f"island {island_id} directory mismatch")
        if island.get("nominal_global_batch_size") != nominal[island_id]:
            raise ValidationError(f"island {island_id} nominal GBS mismatch")
        train_counts.append(_positive_integer(_object(island.get("train"), "island.train").get("sample_count"), "island.train.sample_count"))
        validation_counts.append(_positive_integer(_object(island.get("validation"), "island.validation").get("sample_count"), "island.validation.sample_count"))
        for split_name in ("train", "validation"):
            bucket = _object(island.get(f"{split_name}_rollout_buckets"), f"island.{split_name}_rollout_buckets")
            if bucket.get("rollout_count") != len(expected_ids[split_name]):
                raise ValidationError(f"island {island_id} {split_name} rollout count mismatch")
            if bucket.get("min_samples_per_rollout") < 1:
                raise ValidationError(f"island {island_id} has an empty {split_name} rollout")
            if bucket.get("rollouts_with_multiple_long_samples") != 0:
                raise ValidationError(f"island {island_id} has multiple long samples in one rollout")
    if train_counts != [435] * 6 or sum(validation_counts) != 295 or max(validation_counts) - min(validation_counts) > 1:
        raise ValidationError("island sample cardinalities mismatch")

    mapping = manifest.get("mapping")
    if not isinstance(mapping, list) or len(mapping) != 6 * (364 + 31):
        raise ValidationError("mapping must have one entry per island/rollout")
    expected_pairs = {
        (split_name, island_id, rollout_id)
        for split_name, rollout_ids in expected_ids.items()
        for island_id in range(6)
        for rollout_id in rollout_ids
    }
    actual_pairs: set[tuple[str, int, int]] = set()
    source_keys: dict[str, set[tuple[int, int]]] = {"train": set(), "validation": set()}
    mapped_samples = {"train": 0, "validation": 0}
    for item in mapping:
        if not isinstance(item, dict) or item.get("split") not in expected_ids:
            raise ValidationError("malformed mapping entry")
        split_name = item["split"]
        pair = (split_name, _integer(item.get("island_id"), "mapping.island_id"), _integer(item.get("rollout_id"), "mapping.rollout_id"))
        if pair in actual_pairs:
            raise ValidationError(f"duplicate mapping pair {pair}")
        actual_pairs.add(pair)
        sample_count = _positive_integer(item.get("sample_count"), "mapping.sample_count")
        sources = item.get("sources")
        if not isinstance(sources, list) or len(sources) != sample_count:
            raise ValidationError(f"{split_name} mapping source count mismatch")
        if item.get("long_sample_count", 0) > 1:
            raise ValidationError(f"{split_name} mapping contains multiple long samples")
        mapped_samples[split_name] += sample_count
        for source_item in sources:
            source_item = _object(source_item, "mapping.source")
            key = (_integer(source_item.get("rollout_id"), "source rollout"), _integer(source_item.get("position"), "source position"))
            if key in source_keys[split_name]:
                raise ValidationError(f"{split_name} duplicate source key {key}")
            source_keys[split_name].add(key)
            token_length = _positive_integer(source_item.get("token_length"), "source token_length")
            if token_length > 262144 or source_item.get("attention_cost") != token_length * token_length:
                raise ValidationError(f"{split_name} source attention cost mismatch")
    if actual_pairs != expected_pairs:
        raise ValidationError("mapping island/rollout coverage mismatch")
    if mapped_samples != expected_samples:
        raise ValidationError("mapped sample counts mismatch")


def validate_data_files(manifest: dict[str, Any], island_id: int, data_template: str) -> None:
    if island_id not in range(6):
        raise ValidationError("island_id must be in [0, 5]")
    if data_template.count("{rollout_id}") != 1 or not data_template.startswith("/"):
        raise ValidationError("data template must be absolute with exactly one {rollout_id}")
    for rollout_id in manifest["train_rollout_ids"]:
        path = Path(data_template.format(rollout_id=rollout_id))
        if not path.is_file():
            raise ValidationError(f"missing train replay file: {path}")


def validate_launcher(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = [
        "readonly NUM_LEARNERS=6",
        "readonly NUM_ROLLOUT=364",
        "readonly LOCAL_BUDGET_STEPS=364",
        "readonly CONTEXT_LENGTH=262144",
        '--start-rollout-id 0',
        '--num-rollout "${NUM_ROLLOUT}"',
        '--actor-num-nodes 1',
        '--actor-num-gpus-per-node 8',
        '--critic-num-nodes 1',
        '--critic-num-gpus-per-node 8',
        '--seq-length "${CONTEXT_LENGTH}"',
        '--encoder-seq-length "${CONTEXT_LENGTH}"',
        '--max-position-embeddings "${CONTEXT_LENGTH}"',
        '--micro-batch-size 1',
        '--tensor-model-parallel-size 4',
        '--pipeline-model-parallel-size 1',
        '--context-parallel-size 2',
        '--colocate-critic',
        '--num-critic-only-steps 1000000',
        '--use-dynamic-global-batch-size',
        '--save-interval "${SAVE_INTERVAL}"',
        '--save-retain-interval 1000000',
        '--ckpt-format torch_dist',
        '--grad-reduce-in-bf16',
        '--loss-scale 0.0009765625',
        '--use-precision-aware-optimizer',
        '--offload-optimizer-states',
    ]
    for literal in required:
        if literal not in text:
            raise ValidationError(f"launcher is missing required literal: {literal}")
    forbidden = ["--accumulate-allreduce-grads-in-fp32", "--use-dynamic-batch-size", "--async-save", "--no-save-optim"]
    for literal in forbidden:
        if literal in text:
            raise ValidationError(f"launcher contains forbidden option: {literal}")


def emit_shell(config: dict[str, Any]) -> None:
    context = config["context"]
    topology = config["topology"]
    data = config["data"]
    checkpoint = config["checkpoint"]
    precision = config["precision"]
    optimizer = config["optimizer"]
    values = {
        "V7_RUN_TAG": config["run_tag"],
        "V7_SEQ_LENGTH": context["seq_length"],
        "V7_ENCODER_SEQ_LENGTH": context["encoder_seq_length"],
        "V7_MAX_POSITION_EMBEDDINGS": context["max_position_embeddings"],
        "V7_NUM_ISLANDS": topology["num_islands"],
        "V7_MICRO_BATCH_SIZE": topology["micro_batch_size"],
        "V7_TP": topology["tensor_parallel"],
        "V7_PP": topology["pipeline_parallel"],
        "V7_CP": topology["context_parallel"],
        "V7_TRAIN_ROLLOUT_COUNT": data["train_rollout_count"],
        "V7_VALIDATION_START": data["validation_start_rollout"],
        "V7_LOCAL_GBS_CSV": ",".join(map(str, data["nominal_global_batch_size_by_island"])),
        "V7_SAVE_INTERVAL": checkpoint["save_interval_learner_steps"],
        "V7_SAVE_RETAIN_INTERVAL": checkpoint["save_retain_interval"],
        "V7_CKPT_FORMAT": checkpoint["format"],
        "V7_OUTPUT_ROOT": checkpoint["node_local_root"],
        "V7_MINIMUM_FREE_BYTES": checkpoint["minimum_free_bytes"],
        "V7_BUDGET_STEPS": config["learner_budget_steps"],
        "V7_LOSS_SCALE": precision["loss_scale"],
        "V7_CRITIC_LR": optimizer["critic_lr"],
        "V7_CRITIC_LR_WARMUP_ITERS": optimizer["critic_lr_warmup_iters"],
        "V7_LR_DECAY_ITERS": optimizer["lr_decay_iters"],
        "V7_MIN_LR": optimizer["min_lr"],
    }
    for name, value in values.items():
        print(f"{name}={shlex.quote(str(value))}")


def self_test(config_path: Path) -> None:
    config = load_json(config_path)
    validate_config(config)
    rollout_ids = {
        "train": list(range(364)),
        "validation": list(range(364, 395)),
    }
    island_sample_counts = {
        "train": [435] * 6,
        "validation": [50, 49, 49, 49, 49, 49],
    }
    mappings: list[dict[str, Any]] = []
    island_splits: dict[int, dict[str, dict[str, Any]]] = {
        island_id: {} for island_id in range(6)
    }
    next_source_id = {"train": 0, "validation": 0}
    for split_name in ("train", "validation"):
        split_rollout_ids = rollout_ids[split_name]
        for island_id, sample_count in enumerate(island_sample_counts[split_name]):
            bucket_sizes = [1] * len(split_rollout_ids)
            for index in range(sample_count - len(split_rollout_ids)):
                bucket_sizes[index] += 1
            for rollout_id, bucket_size in zip(split_rollout_ids, bucket_sizes, strict=True):
                sources = []
                for _ in range(bucket_size):
                    source_id = next_source_id[split_name]
                    next_source_id[split_name] += 1
                    sources.append(
                        {
                            "rollout_id": source_id,
                            "position": 0,
                            "token_length": 10,
                            "attention_cost": 100,
                        }
                    )
                mappings.append(
                    {
                        "split": split_name,
                        "island_id": island_id,
                        "rollout_id": rollout_id,
                        "sample_count": bucket_size,
                        "token_sum": 10 * bucket_size,
                        "attention_cost_sum": 100 * bucket_size,
                        "long_sample_count": 0,
                        "sources": sources,
                    }
                )
            island_splits[island_id][split_name] = {
                "sample_count": sample_count,
                "token_sum": 10 * sample_count,
                "attention_cost_sum": 100 * sample_count,
                "min_token_length": 10,
                "max_token_length": 10,
                "rollout_count": len(split_rollout_ids),
                "min_samples_per_rollout": min(bucket_sizes),
                "max_samples_per_rollout": max(bucket_sizes),
                "min_tokens_per_rollout": 10 * min(bucket_sizes),
                "max_tokens_per_rollout": 10 * max(bucket_sizes),
                "min_attention_cost_per_rollout": 100 * min(bucket_sizes),
                "max_attention_cost_per_rollout": 100 * max(bucket_sizes),
                "rollouts_with_multiple_long_samples": 0,
            }

    verification = {
        split_name: {
            "source_sample_count": expected,
            "assigned_sample_count": expected,
            "unique_assigned_sample_count": expected,
            "duplicate_count": 0,
            "omission_count": 0,
            "unexpected_count": 0,
            "max_token_length": 10,
            "max_sequence_length": 262144,
            "within_max_sequence_length": True,
            "samples_are_independent_unpacked_records": True,
        }
        for split_name, expected in (("train", 2610), ("validation", 295))
    }
    manifest = {
        "schema_version": 2,
        "dataset_version": "qwen38-value-six-islands-fresh-v7",
        "strategy": "fixed-cardinality-lpt-by-true-token-length-squared",
        "balancing_cost": "len(tokens)^2",
        "sample_storage": "independent-unpacked-records",
        "num_islands": 6,
        "max_sequence_length": 262144,
        "long_sample_threshold": 131072,
        "train_rollout_ids": rollout_ids["train"],
        "validation_rollout_ids": rollout_ids["validation"],
        "source_hashes": {},
        "source": {
            "root": "/self-test",
            "file_template": "data_{rollout_id}.pt",
            "hash_algorithm": "sha256",
            "train": {"sample_count": 2610},
            "validation": {"sample_count": 295},
        },
        "verification": verification,
        "balance": {
            "train_attention_cost": {"max_over_min": 1.0},
            "validation_attention_cost": {"max_over_min": 50 / 49},
        },
        "islands": [
            {
                "island_id": island_id,
                "directory": f"island_{island_id}",
                "nominal_global_batch_size": 5 if island_id == 0 else 4,
                "train": {
                    key: value
                    for key, value in island_splits[island_id]["train"].items()
                    if "rollout" not in key
                },
                "validation": {
                    key: value
                    for key, value in island_splits[island_id]["validation"].items()
                    if "rollout" not in key
                },
                "train_rollout_buckets": {
                    key: value
                    for key, value in island_splits[island_id]["train"].items()
                    if "rollout" in key
                },
                "validation_rollout_buckets": {
                    key: value
                    for key, value in island_splits[island_id]["validation"].items()
                    if "rollout" in key
                },
            }
            for island_id in range(6)
        ],
        "mapping": mappings,
    }
    validate_manifest(config, manifest)
    bad = json.loads(json.dumps(config))
    bad["precision"]["accumulate_allreduce_grads_in_fp32"] = True
    try:
        validate_config(bad)
    except ValidationError:
        pass
    else:
        raise AssertionError("forbidden FP32 gradient accumulation was accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--island-id", type=int)
    parser.add_argument("--data-template")
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--emit-shell", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        config = load_json(args.config)
        validate_config(config)
        if args.self_test:
            self_test(args.config)
        manifest = None
        if args.manifest is not None:
            manifest = load_json(args.manifest)
            validate_manifest(config, manifest)
        if args.data_template is not None or args.island_id is not None:
            if manifest is None or args.data_template is None or args.island_id is None:
                raise ValidationError("--manifest, --island-id and --data-template must be provided together")
            validate_data_files(manifest, args.island_id, args.data_template)
        if args.launcher is not None:
            validate_launcher(args.launcher)
        if args.emit_shell:
            emit_shell(config)
        else:
            print("qwen38 value v7 validation: ok")
    except ValidationError as exc:
        parser.exit(2, f"v7 validation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
