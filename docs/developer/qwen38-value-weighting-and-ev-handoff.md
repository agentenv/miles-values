# Qwen3.8 value weighting and EV handoff

This branch is the Miles half of the Qwen3.8-27B offline SAO
value-pretraining repair. The orchestration, replay packer, production launcher,
runtime topology, live canary state, and complete validation record are in the
[Yeto handoff](https://github.com/agentenv/yeto/blob/fix/qwen38-value-stratified-replay/docs/QWEN38_VALUE_CONTRASTIVE_HANDOFF_20260827.md).

Review branch: [`fix/qwen38-value-bounded-head`](https://github.com/agentenv/miles-values/tree/fix/qwen38-value-bounded-head)

Base: `codex/qwen38-value-v7` at
`8e70c90d057accb26d9f58013452024e695affb0`

## Scope

The companion Yeto packer assigns `value_sample_weight` in each sample's
`train_metadata`. Miles now:

1. validates that a batch either has a finite positive weight for every sample
   or has no weights at all;
2. carries the weights through dynamic-DP splitting and model padding;
3. applies them to per-sample mean losses in both CP=1 and context-parallel
   paths; and
4. rejects nonuniform weights if per-token normalization is selected.

No behavior changes for samples without `value_sample_weight`.

For a bucket containing `B` contexts and `G` atomic thread/compaction groups,
a context belonging to a group of size `g` receives weight:

```text
B / (G * g)
```

Every group therefore contributes total weight `B/G`, while all weights sum to
`B`. This removes the accidental extra influence of threads that generated more
compaction contexts without changing Miles's dynamic-global-batch loss scale.

The production Yeto launcher selects the existing bounded critic path:

```text
value loss: classification
bins: 51
reward support: [0, 1]
target: HL-Gauss
sigma ratio: 0.75
```

That classification path does not apply PPO value clipping. The generic Miles
defaults are unchanged; the Yeto production launcher enforces the recipe and a
content hash over the relevant Miles files.

## EV aggregation repair

`scripts/tools/aggregate_offline_validation_ev.py` now:

- accepts multiple island logs;
- keys rows by log and critic step, avoiding cross-island overwrite when every
  island uses the same rollout IDs;
- recognizes both bare statistic names and the actual `train/critic-*` keys;
- requires every supplied log to contain the full requested range;
- pools sufficient statistics before computing EV, MSE, the constant-baseline
  MSE, prediction mean, and calibration error;
- returns exit code 3 when `--minimum-explained-variance` is not exceeded.

Example for five copied held-out logs using rollout IDs 240-263:

```bash
python3 scripts/tools/aggregate_offline_validation_ev.py \
  island0.log island1.log island2.log island3.log island4.log \
  --validation-start-rollout 240 \
  --num-rollout 264 \
  --minimum-explained-variance 0
```

The emitted training sufficient statistics are active-token weighted. Their
pooled EV is appropriate for the current runtime alarm and held-out protocol,
but it should not be described as an atomic-thread-balanced metric.

## Files changed

- `miles/ray/rollout/train_data_conversion.py`
- `miles/backends/megatron_utils/model.py`
- `miles/backends/training_utils/loss.py`
- `miles/backends/training_utils/cp_utils.py`
- `scripts/tools/aggregate_offline_validation_ev.py`
- focused conversion, weighting, CP, and aggregation tests

## Validation

The staged Linux Miles runtime passed 33/33 focused tests. The weighted CP=2
zigzag reduction was also checked numerically against the intended weighted
full-sequence loss. Formatting and diff checks were clean before push.

The live five-island 27B canary is intentionally not treated as a completed
validation yet. See the Yeto handoff for its current metrics and remaining
go/no-go gates.
