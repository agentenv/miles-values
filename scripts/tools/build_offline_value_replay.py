#!/usr/bin/env python3
"""Build Miles offline critic replay batches from SecRLEnv and TB2.1 traces.

The native artifacts do not contain the exact Miles token stream.  This tool
reconstructs Qwen3.8/Qwen3.5-family chat messages, re-encodes them with the
same fixed TITO template used by the online SAO rollout, and emits
``data_{rollout_id}.pt`` files accepted by ``--load-debug-rollout-data``.

The split is deterministic and task-level: every attempt for one CVE/TB task
is wholly in train or validation.  Terminal labels come only from canonical
judgements (SecRLEnv ``passed`` and TB ``verifier_result``), never from an
unjudged timeout or SecRLEnv's historically inconsistent ``reward`` field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch

from miles.utils.chat_template_utils import get_tito_tokenizer
from miles.utils.chat_template_utils.tito_tokenizer import resolve_fixed_chat_template
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample


SECRL_PATH_RE = re.compile(
    r"/traces/(?P<node>[^/]+)/.+?/episodes/(?P<run_id>[^/]+)/"
    r"lane-[^/]+/(?P<cve>CVE-[^/]+)/attempt-(?P<attempt>\d+)/"
)


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            yield value


def stable_is_validation(task_key: str, seed: str, percent: int) -> bool:
    digest = hashlib.sha256(f"{seed}\0{task_key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100 < percent


def text_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif not isinstance(item, dict):
                parts.append(str(item))
        return "\n".join(parts)
    return str(value)


def qwen_tool_call(call: dict[str, Any], index: int) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = function.get("name") or call.get("function_name") or call.get("name") or "tool"
    arguments = function.get("arguments", call.get("arguments", call.get("input", {})))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw_arguments": arguments}
    if not isinstance(arguments, dict):
        arguments = {} if arguments is None else {"value": arguments}
    return {
        "id": call.get("call_id") or call.get("tool_call_id") or call.get("id") or f"call_{index}",
        "type": "function",
        "function": {"name": str(name), "arguments": arguments},
    }


def active_assistant(message: dict[str, Any]) -> bool:
    if message.get("loss") is not None or message.get("reasoning_loss") is not None:
        return bool(message.get("loss") or message.get("reasoning_loss"))
    return bool(
        text_content(message.get("content")).strip()
        or text_content(message.get("reasoning_content")).strip()
        or message.get("tool_calls")
    )


def normalize_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tool arguments, merge system turns, and regroup one API reply.

    The native Codex log persists visible assistant text and every parallel
    function call as adjacent ResponseItems.  They were one model response;
    regroup adjacent trainable assistant items so the Qwen template sees the
    same assistant message followed by its tool responses.
    """
    messages: list[dict[str, Any]] = []
    systems: list[str] = []
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        role = raw.get("role")
        if role in {"system", "developer"}:
            content = text_content(raw.get("content")).strip()
            if content:
                systems.append(content)
            continue
        if role not in {"user", "assistant", "tool"}:
            continue
        message: dict[str, Any] = {"role": role, "content": text_content(raw.get("content"))}
        for key in ("reasoning_content", "reasoning_loss", "loss", "tool_call_id", "name"):
            if key in raw:
                message[key] = raw[key]
        calls = raw.get("tool_calls")
        if isinstance(calls, list) and calls:
            message["tool_calls"] = [qwen_tool_call(call, i) for i, call in enumerate(calls) if isinstance(call, dict)]

        if role == "assistant" and messages and messages[-1].get("role") == "assistant":
            previous = messages[-1]
            # Masked compaction context must not be fused into a generated
            # target.  Otherwise adjacent ResponseItems belong to one reply.
            if active_assistant(previous) == active_assistant(message):
                if message.get("reasoning_content"):
                    old = text_content(previous.get("reasoning_content"))
                    previous["reasoning_content"] = "\n".join(x for x in (old, text_content(message["reasoning_content"])) if x)
                if message.get("content"):
                    old = text_content(previous.get("content"))
                    previous["content"] = "\n".join(x for x in (old, text_content(message["content"])) if x)
                if message.get("tool_calls"):
                    previous.setdefault("tool_calls", []).extend(message["tool_calls"])
                previous["loss"] = bool(previous.get("loss") or message.get("loss"))
                previous["reasoning_loss"] = bool(
                    previous.get("reasoning_loss") or message.get("reasoning_loss")
                )
                continue
        messages.append(message)

    if systems:
        messages.insert(0, {"role": "system", "content": "\n\n".join(systems)})
    return messages


def assistant_completion_ids(tito: Any, message: dict[str, Any]) -> list[int]:
    """Render one canonical generated assistant suffix without trailing LF."""
    dummy = {"role": "system", "content": "dummy system"}
    prompt = tito.render_messages([dummy], add_generation_prompt=True, tokenize=True)
    full = tito.render_messages([dummy, message], add_generation_prompt=False, tokenize=True)
    if full[: len(prompt)] != prompt:
        raise ValueError("assistant rendering is not prefix-stable under qwen35_fixed")
    completion = list(full[len(prompt) :])
    newline_id = getattr(tito, "_newline_id", None)
    if completion and newline_id is not None and completion[-1] == newline_id:
        completion.pop()
    if not completion:
        raise ValueError("empty assistant completion")
    return completion


def messages_to_sample(
    *,
    tito: Any,
    tokenizer: Any,
    raw_messages: list[dict[str, Any]],
    reward: float,
    label: str,
    metadata: dict[str, Any],
    index: int,
    max_seq_len: int,
) -> Sample:
    messages = normalize_messages(raw_messages)
    first_target = next(
        (i for i, message in enumerate(messages) if message.get("role") == "assistant" and active_assistant(message)),
        None,
    )
    if first_target is None:
        raise ValueError("no trainable assistant message")
    initial_history = messages[:first_target]
    if not initial_history or not any(message.get("role") == "user" for message in initial_history):
        raise ValueError("no user prompt before first trainable assistant")

    tokens = list(tito.render_messages(initial_history, add_generation_prompt=True, tokenize=True))
    prompt_len = len(tokens)
    if prompt_len >= max_seq_len:
        raise ValueError(f"initial prompt length {prompt_len} exceeds max_seq_len={max_seq_len}")
    loss_mask: list[int] = []
    history = list(initial_history)
    i = first_target
    while i < len(messages):
        message = messages[i]
        if message.get("role") != "assistant":
            raise ValueError(f"expected assistant at message {i}, got {message.get('role')}")
        completion = assistant_completion_ids(tito, message)
        tokens.extend(completion)
        loss_mask.extend([1 if active_assistant(message) else 0] * len(completion))
        history.append(message)

        # Only observations consumed by a later model call belong to the
        # accumulated trajectory.  A trailing tool result after the final
        # assistant was never in a model prompt and is intentionally omitted.
        next_assistant = next(
            (j for j in range(i + 1, len(messages)) if messages[j].get("role") == "assistant"),
            None,
        )
        if next_assistant is None:
            break
        observations = messages[i + 1 : next_assistant]
        if any(message.get("role") not in {"user", "tool"} for message in observations):
            raise ValueError("unsupported post-assistant role in offline trajectory")
        next_history = history + observations
        next_prompt = list(
            tito.merge_tokens(
                old_messages=history,
                new_messages=next_history,
                pretokenized_token_ids=tokens,
                tools=None,
            )
        )
        if next_prompt[: len(tokens)] != tokens:
            raise ValueError("TITO incremental prompt is not append-only")
        loss_mask.extend([0] * (len(next_prompt) - len(tokens)))
        tokens = next_prompt
        history = next_history
        i = next_assistant

    if len(loss_mask) != len(tokens) - prompt_len:
        raise AssertionError("loss mask is not aligned with response tokens")
    original_length = len(tokens)
    if len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]
        loss_mask = loss_mask[: max_seq_len - prompt_len]
        metadata = {**metadata, "prefix_truncated_to_context": True, "original_token_length": original_length}
    if not any(loss_mask):
        raise ValueError("no active assistant tokens inside context window")

    sample = Sample(
        group_index=index,
        index=index,
        prompt=initial_history,
        tokens=tokens,
        response=tokenizer.decode(tokens[prompt_len:]),
        response_length=len(tokens) - prompt_len,
        label=label,
        reward=float(reward),
        loss_mask=loss_mask,
        status=Sample.Status.COMPLETED,
        metadata={**metadata, "prompt_token_length": prompt_len, "token_length": len(tokens)},
    )
    sample.validate()
    return sample


def sec_result_index(path: Path) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in jsonl(path):
        try:
            key = (str(row["node"]), str(row["run_id"]), str(row["cve"]).upper(), int(row["attempt"]))
        except (KeyError, TypeError, ValueError):
            continue
        grouped.setdefault(key, []).append(row)
    result: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for key, rows in grouped.items():
        canonical = {json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows}
        if len(canonical) == 1:
            result[key] = rows[0]
    return result


def sec_message_rows(path: Path, parser_module: Any) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """Return every real Codex context window from one native rollout.

    ``rows_from_codex_rollout`` closes one row at every compaction and one at
    end-of-rollout.  Keeping every row is important for value pretraining: with
    gamma=1 and a Monte-Carlo terminal target, states before and after each
    compaction all inherit the same eventual judged outcome.
    """
    events = list(jsonl(path))
    rows = parser_module.rows_from_codex_rollout(
        events,
        max_tool_output_chars=None,
        reasoning_policy="mask",
    )
    if not rows:
        raise ValueError("Codex parser emitted no replay row")
    base_instruction = ""
    for event in events:
        if event.get("type") != "session_meta" or not isinstance(event.get("payload"), dict):
            continue
        base = event["payload"].get("base_instructions")
        if isinstance(base, dict):
            base_instruction = text_content(base.get("text")).strip()
        elif isinstance(base, str):
            base_instruction = base.strip()
        break
    compacted_payloads: list[dict[str, Any]] = []
    seen_transitions: set[tuple[str, str]] = set()
    for event in events:
        item = parser_module._codex_rollout_item(event)
        if item is None or item[0] != "compacted":
            continue
        payload = item[1]
        previous = str(payload.get("previous_window_id") or "")
        current = str(payload.get("window_id") or "")
        transition = (previous, current)
        if previous and current and transition in seen_transitions:
            raise ValueError(f"duplicate compaction transition {transition}")
        if previous and current:
            seen_transitions.add(transition)
        compacted_payloads.append(payload)

    def replacement_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
        replacement = payload.get("replacement_history")
        if not isinstance(replacement, list) or not replacement:
            raise ValueError("compaction has no replacement_history")
        converted: list[dict[str, Any]] = []
        for raw in replacement:
            if not isinstance(raw, dict):
                raise ValueError("non-object replacement_history item")
            item = raw.get("item") if isinstance(raw.get("item"), dict) else raw
            if item.get("type") != "message" or item.get("role") not in {
                "system", "developer", "user", "assistant"
            }:
                raise ValueError(f"unsupported replacement_history item {item.get('type')!r}")
            message: dict[str, Any] = {
                "role": item["role"],
                "content": text_content(item.get("content")),
            }
            if item["role"] == "assistant":
                # Replacement history is already-consumed context, never a
                # newly generated target in this epoch.
                message.update(loss=False, reasoning_loss=False)
            converted.append(message)
        return converted

    output: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
    for row_number, row in enumerate(rows):
        messages = [dict(message) for message in row["messages"]]
        epoch = int(row.get("compaction_epoch", row_number))

        # The legacy parser represented a compact summary as an assistant CoT
        # on both sides of the boundary. Native Codex instead installs the
        # exact replacement_history (whose summary is a user message) as the
        # next window. Remove the synthetic previous-window target and replace
        # the next-window prefix with the native history byte-for-byte.
        if row.get("metadata", {}).get("terminus") == "compaction":
            if epoch >= len(compacted_payloads):
                raise ValueError("compaction row has no matching native payload")
            summary = text_content(compacted_payloads[epoch].get("message")).strip()
            if summary:
                matches = [
                    i
                    for i, message in enumerate(messages)
                    if message.get("role") == "assistant"
                    and text_content(message.get("reasoning_content")).strip() == summary
                    and message.get("loss") is False
                    and message.get("reasoning_loss") is True
                ]
                if len(matches) != 1:
                    raise ValueError(f"expected one previous-window compaction summary, got {len(matches)}")
                messages.pop(matches[0])

        if epoch > 0:
            if epoch - 1 >= len(compacted_payloads):
                raise ValueError("post-compaction row has no matching native payload")
            payload = compacted_payloads[epoch - 1]
            summary = text_content(payload.get("message")).strip()
            matches = [
                i
                for i, message in enumerate(messages)
                if message.get("role") == "assistant"
                and text_content(message.get("reasoning_content")).strip() == summary
                and message.get("loss") is False
                and message.get("reasoning_loss") is False
            ]
            if not summary or len(matches) != 1:
                raise ValueError(f"expected one masked post-compaction summary, got {len(matches)}")
            messages = replacement_messages(payload) + messages[matches[0] + 1 :]

        if base_instruction:
            if messages and messages[0].get("role") in {"system", "developer"}:
                messages[0]["content"] = "\n\n".join(
                    x for x in (base_instruction, text_content(messages[0].get("content")).strip()) if x
                )
            else:
                messages.insert(0, {"role": "system", "content": base_instruction})
        metadata = {
            **(row.get("metadata") or {}),
            "trace_context_index": row_number,
            "trace_context_count": len(rows),
            "native_compaction_replacement_history": epoch > 0,
        }
        output.append((messages, metadata))
    return output


def tb_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for step in doc.get("steps") or []:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        content = text_content(step.get("message"))
        if source == "system":
            messages.append({"role": "system", "content": content})
            continue
        if source == "user":
            messages.append({"role": "user", "content": content})
            continue
        if source not in {"agent", "assistant"}:
            continue
        raw_calls = step.get("tool_calls") or (step.get("extra") or {}).get("requested_tool_calls") or []
        calls = [qwen_tool_call(call, i) for i, call in enumerate(raw_calls) if isinstance(call, dict)]
        assistant: dict[str, Any] = {"role": "assistant", "content": content, "loss": True}
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        observation = step.get("observation")
        results = observation.get("results") if isinstance(observation, dict) else []
        for i, result in enumerate(results or []):
            if not isinstance(result, dict):
                continue
            call_id = result.get("source_call_id") or (calls[i]["id"] if i < len(calls) else f"call_{i}")
            messages.append(
                {"role": "tool", "content": text_content(result.get("content")), "tool_call_id": call_id}
            )
    return messages


def tb_result_index(roots: list[Path]) -> dict[str, dict[str, Any]]:
    """Index exact Harbor judgements by globally unique trial_name."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for root in roots:
        for path in root.rglob("result.json"):
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            trial_name = str(result.get("trial_name") or path.parent.name)
            reward = (((result.get("verifier_result") or {}).get("rewards") or {}).get("reward"))
            if not isinstance(reward, (int, float)) or isinstance(reward, bool):
                continue
            grouped.setdefault(trial_name, []).append({**result, "_result_path": str(path)})

    index: dict[str, dict[str, Any]] = {}
    for trial_name, rows in grouped.items():
        rewards = {
            float((((row.get("verifier_result") or {}).get("rewards") or {}).get("reward"))) for row in rows
        }
        if len(rewards) == 1:
            index[trial_name] = rows[0]
    return index


def trial_name_for_native_rollout(path: Path, result_index: dict[str, dict[str, Any]]) -> str | None:
    for parent in path.parents:
        if parent.name in result_index:
            return parent.name
    return None


def write_batches(
    samples: list[Sample], directory: Path, batch_size: int, seed: int, *, pad: bool = False
) -> dict[str, int]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rng.shuffle(samples)
    original = len(samples)
    padding = (-len(samples)) % batch_size if pad else 0
    dropped = 0
    partial_batch_samples = 0 if pad else len(samples) % batch_size
    if padding:
        choices = [samples[i % len(samples)] for i in range(padding)]
        for source in choices:
            clone = Sample.from_dict(source.to_dict())
            clone.metadata = {**clone.metadata, "batch_padding_duplicate": True}
            samples.append(clone)
    for rollout_id, start in enumerate(range(0, len(samples), batch_size)):
        batch = samples[start : start + batch_size]
        torch.save(
            {"rollout_id": rollout_id, "samples": [sample.to_dict() for sample in batch]},
            directory / f"data_{rollout_id}.pt",
        )
    return {
        "samples": original,
        "padding": padding,
        "dropped_remainder": dropped,
        "partial_batch_samples": partial_batch_samples,
        "batches": (len(samples) + batch_size - 1) // batch_size,
    }


def summarize(samples: list[Sample]) -> dict[str, Any]:
    lengths = sorted(len(sample.tokens) for sample in samples)
    active = sorted(sum(sample.loss_mask or []) for sample in samples)

    def percentile(values: list[int], fraction: float) -> int:
        return values[min(len(values) - 1, int((len(values) - 1) * fraction))] if values else 0

    return {
        "samples": len(samples),
        "tasks": len({sample.metadata["split_key"] for sample in samples}),
        "rewards": dict(sorted(Counter(str(int(float(sample.reward))) for sample in samples).items())),
        "benchmarks": dict(sorted(Counter(sample.metadata["benchmark"] for sample in samples).items())),
        "tokens": {
            "sum": sum(lengths),
            "min": percentile(lengths, 0),
            "p50": percentile(lengths, 0.50),
            "p90": percentile(lengths, 0.90),
            "p99": percentile(lengths, 0.99),
            "max": percentile(lengths, 1),
        },
        "active_tokens": {
            "sum": sum(active),
            "p50": percentile(active, 0.50),
            "p90": percentile(active, 0.90),
            "max": percentile(active, 1),
        },
        "context_truncated": sum(bool(sample.metadata.get("prefix_truncated_to_context")) for sample in samples),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--secrlenv-traces", type=Path, required=True)
    parser.add_argument("--secrlenv-results", type=Path, required=True)
    parser.add_argument("--tb-root", type=Path, required=True)
    parser.add_argument("--tb-native-root", type=Path, action="append", default=[])
    parser.add_argument("--tb-results-root", type=Path, action="append", default=[])
    parser.add_argument("--skip-harbor-tb", action="store_true")
    parser.add_argument("--codex-parser-root", type=Path, required=True)
    parser.add_argument("--hf-checkpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=262144)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--split-seed", default="sao-value-qwen38-v1")
    parser.add_argument(
        "--smoke-secrlenv-rollouts",
        type=int,
        default=0,
        help="Build only N accepted SecRLEnv rollouts (a few largest first), skip TB, and allow an empty validation split.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.codex_parser_root))
    from yeto import codex_traces  # type: ignore

    fixed_template, template_kwargs = resolve_fixed_chat_template("qwen35", ["user", "tool"])
    tokenizer = load_tokenizer(args.hf_checkpoint, chat_template_path=fixed_template, trust_remote_code=True)
    tito = get_tito_tokenizer(
        tokenizer,
        tokenizer_type="qwen35",
        chat_template_kwargs=template_kwargs,
        allowed_append_roles=["user", "tool"],
    )

    train: list[Sample] = []
    validation: list[Sample] = []
    rejected = Counter()
    accepted_source_rollouts = Counter()
    sec_index = sec_result_index(args.secrlenv_results)
    index = 0

    sec_traces = sorted(args.secrlenv_traces.rglob("rollout-*.jsonl"))
    if args.smoke_secrlenv_rollouts:
        by_size = sorted(sec_traces, key=lambda path: path.stat().st_size)
        # Exercise long-context memory without making every padded smoke row a
        # pathological maximum-length duplicate.
        sec_traces = list(dict.fromkeys(by_size[-4:] + by_size))
    for trace in sec_traces:
        match = SECRL_PATH_RE.search(trace.as_posix())
        if match is None:
            rejected["secrlenv_path_unparsed"] += 1
            continue
        key = (
            match.group("node"),
            match.group("run_id"),
            match.group("cve").upper(),
            int(match.group("attempt")),
        )
        result = sec_index.get(key)
        if result is None or result.get("judged") is not True or not isinstance(result.get("passed"), bool):
            rejected["secrlenv_no_exact_judgement"] += 1
            continue
        try:
            context_rows = sec_message_rows(trace, codex_traces)
        except Exception as exc:  # noqa: BLE001 - reject one corrupt trace, continue corpus build
            rejected[f"secrlenv_convert:{type(exc).__name__}"] += 1
            continue
        task = key[2]
        split_key = f"secrlenv:{task}"
        target = validation if stable_is_validation(split_key, args.split_seed, args.validation_percent) else train
        emitted = 0
        for messages, parser_metadata in context_rows:
            try:
                sample = messages_to_sample(
                    tito=tito,
                    tokenizer=tokenizer,
                    raw_messages=messages,
                    reward=1.0 if result["passed"] else 0.0,
                    label=task,
                    metadata={
                        "benchmark": "secrlenv",
                        "task_id": task,
                        "attempt_id": key[3],
                        "split_key": split_key,
                        "source_trace_path": str(trace),
                        "source_model": result.get("model"),
                        "canonical_passed": result["passed"],
                        "node": key[0],
                        "run_id": key[1],
                        **parser_metadata,
                    },
                    index=index,
                    max_seq_len=args.max_seq_len,
                )
            except Exception as exc:  # noqa: BLE001
                rejected[f"secrlenv_context_convert:{type(exc).__name__}"] += 1
                continue
            target.append(sample)
            emitted += 1
            index += 1
        if emitted:
            accepted_source_rollouts["secrlenv"] += 1
            accepted_source_rollouts["secrlenv_contexts"] += emitted
            if (
                args.smoke_secrlenv_rollouts
                and accepted_source_rollouts["secrlenv"] >= args.smoke_secrlenv_rollouts
            ):
                break
        else:
            rejected["secrlenv_all_contexts_rejected"] += 1

    native_tb_results = tb_result_index(args.tb_results_root)
    seen_native_trials: set[str] = set()
    for native_root in args.tb_native_root:
        for trace in sorted(native_root.rglob("rollout-*.jsonl")):
            trial_name = trial_name_for_native_rollout(trace, native_tb_results)
            if trial_name is None:
                rejected["tb_native_no_exact_result"] += 1
                continue
            if trial_name in seen_native_trials:
                rejected["tb_native_duplicate_trial"] += 1
                continue
            seen_native_trials.add(trial_name)
            result = native_tb_results[trial_name]
            reward = float((((result.get("verifier_result") or {}).get("rewards") or {})["reward"]))
            task_name = str(result.get("task_name") or trial_name.split("__", 1)[0]).split("/")[-1]
            model = (((result.get("agent_info") or {}).get("model_info") or {}).get("name"))
            split_key = f"terminal-bench-2.1:{task_name}"
            try:
                context_rows = sec_message_rows(trace, codex_traces)
            except Exception as exc:  # noqa: BLE001
                rejected[f"tb_native_convert:{type(exc).__name__}"] += 1
                continue
            target = validation if stable_is_validation(
                split_key, args.split_seed, args.validation_percent
            ) else train
            emitted = 0
            for messages, parser_metadata in context_rows:
                try:
                    sample = messages_to_sample(
                        tito=tito,
                        tokenizer=tokenizer,
                        raw_messages=messages,
                        reward=reward,
                        label=task_name,
                        metadata={
                            "benchmark": "terminal-bench-2.1",
                            "task_id": task_name,
                            "attempt_id": trial_name,
                            "split_key": split_key,
                            "source_trace_path": str(trace),
                            "source_result_path": result["_result_path"],
                            "source_model": model,
                            "canonical_passed": bool(reward > 0),
                            "native_codex_rollout": True,
                            **parser_metadata,
                        },
                        index=index,
                        max_seq_len=args.max_seq_len,
                    )
                except Exception as exc:  # noqa: BLE001
                    rejected[f"tb_native_context_convert:{type(exc).__name__}"] += 1
                    continue
                target.append(sample)
                emitted += 1
                index += 1
            if emitted:
                accepted_source_rollouts["terminal-bench-2.1-native"] += 1
                accepted_source_rollouts["terminal-bench-2.1-native-contexts"] += emitted
            else:
                rejected["tb_native_all_contexts_rejected"] += 1

    for trajectory in (
        []
        if args.smoke_secrlenv_rollouts or args.skip_harbor_tb
        else sorted(args.tb_root.rglob("trajectory.json"))
    ):
        trial = trajectory.parent.parent
        result_path = trial / "result.json"
        if not result_path.is_file():
            rejected["tb_missing_result"] += 1
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        reward = (((result.get("verifier_result") or {}).get("rewards") or {}).get("reward"))
        model = (((result.get("agent_info") or {}).get("model_info") or {}).get("name"))
        if reward is None or "Qwen3.8-27B" not in str(model):
            rejected["tb_no_exact_reward_or_model"] += 1
            continue
        task_name = str(result.get("task_name") or trial.name.split("__", 1)[0]).split("/")[-1]
        split_key = f"terminal-bench-2.1:{task_name}"
        try:
            doc = json.loads(trajectory.read_text(encoding="utf-8"))
            sample = messages_to_sample(
                tito=tito,
                tokenizer=tokenizer,
                raw_messages=tb_messages(doc),
                reward=float(reward),
                label=task_name,
                metadata={
                    "benchmark": "terminal-bench-2.1",
                    "task_id": task_name,
                    "attempt_id": result.get("trial_name") or trial.name,
                    "split_key": split_key,
                    "source_trace_path": str(trajectory),
                    "source_result_path": str(result_path),
                    "source_model": model,
                    "canonical_passed": bool(float(reward) > 0),
                },
                index=index,
                max_seq_len=args.max_seq_len,
            )
        except Exception as exc:  # noqa: BLE001
            rejected[f"tb_convert:{type(exc).__name__}"] += 1
            continue
        (validation if stable_is_validation(split_key, args.split_seed, args.validation_percent) else train).append(sample)
        accepted_source_rollouts["terminal-bench-2.1"] += 1
        index += 1

    if not train or (not validation and not args.smoke_secrlenv_rollouts):
        raise RuntimeError(f"empty split: train={len(train)}, validation={len(validation)}")
    train_stats = summarize(train)
    validation_stats = summarize(validation)
    batch_stats = {
        "train": write_batches(
            train.copy(),
            args.output_dir / "train",
            args.batch_size,
            seed=17,
            pad=bool(args.smoke_secrlenv_rollouts),
        ),
        "validation": write_batches(
            validation.copy(), args.output_dir / "validation", args.batch_size, seed=23, pad=False
        ),
    }
    report = {
        "schema_version": 1,
        "max_seq_len": args.max_seq_len,
        "batch_size": args.batch_size,
        "split_seed": args.split_seed,
        "validation_percent_by_task_hash": args.validation_percent,
        "train": train_stats,
        "validation": validation_stats,
        "batches": batch_stats,
        "accepted_source_rollouts": dict(sorted(accepted_source_rollouts.items())),
        "rejected": dict(sorted(rejected.items())),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
