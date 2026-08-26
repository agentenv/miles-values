from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from miles.backends.training_utils import log_utils
from miles.backends.training_utils.loss_hub import losses
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state


EV_KEYS = [
    "_ev_n",
    "_ev_returns_sum",
    "_ev_returns_sq_sum",
    "_ev_residual_sum",
    "_ev_residual_sq_sum",
]


def test_value_loss_empty_cp_slice_keeps_fixed_ev_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = torch.empty(0, dtype=torch.float32)
    monkeypatch.setattr(losses, "get_values", lambda *args, **kwargs: {"values": [empty]})
    monkeypatch.setattr(
        losses,
        "get_local_response_loss_masks",
        lambda *args, **kwargs: [torch.empty(0, dtype=torch.bool)],
    )
    args = Namespace(value_loss_type="mse", value_clip=0.2, qkv_format="thd")
    batch = {
        "values": [empty],
        "returns": [empty],
        "unconcat_tokens": [torch.empty(0, dtype=torch.long)],
        "total_lengths": [0],
        "response_lengths": [0],
        "loss_masks": [torch.empty(0, dtype=torch.float32)],
    }
    logits = torch.empty((1, 0, 1), dtype=torch.float32, requires_grad=True)

    loss, metrics = losses.value_loss_function(args, batch, logits, torch.sum)

    assert list(metrics) == ["value_loss", "value_clipfrac", *EV_KEYS]
    assert loss.item() == 0.0
    assert all(metrics[key].item() == 0.0 for key in EV_KEYS)


def _set_two_rank_parallel_state(rank: int) -> None:
    world = GroupInfo(rank=rank, size=2, group=dist.group.WORLD)
    trivial = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(
        ParallelState(
            intra_dp=world,
            intra_dp_cp=world,
            cp=world,
            tp=trivial,
            pp=trivial,
            ep=trivial,
            etp=trivial,
            is_pp_last_stage=True,
        )
    )


def _gloo_worker(rank: int, rendezvous: str, mismatch: bool) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
    )
    try:
        _set_two_rank_parallel_state(rank)
        keys = ["value_loss", "value_clipfrac", *EV_KEYS]
        if mismatch and rank == 1:
            keys = keys[:2]
            values = torch.tensor([1.0, 0.2, 0.0])
        elif rank == 0:
            values = torch.tensor([1.0, 0.1, 0.0, 1.0, 1.0, 1.0, 0.5, 0.25])
        else:
            values = torch.tensor([1.0, 0.2, 0.0, 1.0, 3.0, 9.0, 1.0, 1.0])

        if mismatch:
            try:
                log_utils.aggregate_train_losses([{"keys": keys, "values": values}])
            except RuntimeError as exc:
                assert "wire schema differs across DP×CP ranks" in str(exc)
            else:
                raise AssertionError("mismatched CP metric schemas were accepted")
        else:
            result = log_utils.aggregate_train_losses([{"keys": keys, "values": values}])
            assert result["value_ev_n"] == pytest.approx(2.0)
            assert result["value_explained_variance"] == pytest.approx(0.9375)
            assert not any(key.startswith("_ev_") for key in result)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mismatch", [False, True], ids=["fixed-schema", "fail-fast-mismatch"])
def test_two_rank_gloo_value_metric_collective(tmp_path: Path, mismatch: bool) -> None:
    rendezvous = str(tmp_path / "gloo-rendezvous")
    mp.spawn(_gloo_worker, args=(rendezvous, mismatch), nprocs=2, join=True)
