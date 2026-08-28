"""Contracts for atomic-thread weighting in offline value pretraining."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils import cp_utils


def test_sample_weights_scale_per_sample_means(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cp_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(cp=SimpleNamespace(size=1)),
    )
    reduce_loss = cp_utils.get_sum_of_sample_mean(
        total_lengths=[3, 5],
        response_lengths=[2, 4],
        loss_masks=[torch.ones(2), torch.ones(4)],
        sample_weights=[1.5, 0.5],
    )

    per_token_loss = torch.tensor([2.0, 2.0, 6.0, 6.0, 6.0, 6.0])

    assert reduce_loss(per_token_loss).item() == pytest.approx(6.0)


def test_nonuniform_weights_reject_per_token_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cp_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(cp=SimpleNamespace(size=1)),
    )

    with pytest.raises(ValueError, match="require per-sample"):
        cp_utils.get_sum_of_sample_mean(
            total_lengths=[3, 5],
            response_lengths=[2, 4],
            loss_masks=[torch.ones(2), torch.ones(4)],
            calculate_per_token_loss=True,
            sample_weights=[1.5, 0.5],
        )
