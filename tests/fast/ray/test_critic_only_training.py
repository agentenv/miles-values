from __future__ import annotations

from argparse import Namespace

import pytest

import train_async
from miles.backends.megatron_utils.actor import resolve_critic_start_rollout_id
from miles.ray import placement_group


class _FakeTrainGroup:
    def __init__(self, start_rollout_id: int = 1) -> None:
        self.start_rollout_id = start_rollout_id
        self.rollout_manager = None
        self.trained: list[int] = []

    async def init(self) -> list[int]:
        return [self.start_rollout_id]

    async def set_rollout_manager(self, rollout_manager) -> None:
        self.rollout_manager = rollout_manager

    async def train(self, rollout_id: int, rollout_data) -> None:
        self.trained.append(rollout_id)


@pytest.mark.parametrize(
    ("loaded_rollout_id", "real_resume", "expected"),
    [(0, False, 0), (0, True, 1), (119, True, 120)],
)
def test_resolve_critic_start_rollout_id(
    loaded_rollout_id: int,
    real_resume: bool,
    expected: int,
) -> None:
    assert resolve_critic_start_rollout_id(loaded_rollout_id, real_resume) == expected


@pytest.mark.asyncio
async def test_create_training_models_skips_actor_for_offline_critic_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations: list[str] = []
    critic = _FakeTrainGroup(start_rollout_id=0)

    def fake_allocate(*, role: str, **kwargs):
        allocations.append(role)
        assert role == "critic"
        return critic

    monkeypatch.setattr(placement_group, "allocate_train_group", fake_allocate)
    args = Namespace(
        use_critic=True,
        num_rollout=364,
        num_critic_only_steps=1_000_000,
        critic_num_nodes=1,
        critic_num_gpus_per_node=8,
        start_rollout_id=0,
        rollout_global_dataset=False,
    )
    rollout_manager = object()

    actor, returned_critic = await placement_group.create_training_models(
        args,
        {"critic": "critic-pg"},
        rollout_manager,
    )

    assert actor is None
    assert returned_critic is critic
    assert allocations == ["critic"]
    assert critic.rollout_manager is rollout_manager
    # An explicit fresh-run boundary must win over checkpoint iteration + 1.
    assert args.start_rollout_id == 0


@pytest.mark.asyncio
async def test_critic_resume_rejects_conflicting_explicit_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critic = _FakeTrainGroup(start_rollout_id=120)
    monkeypatch.setattr(
        placement_group,
        "allocate_train_group",
        lambda **kwargs: critic,
    )
    args = Namespace(
        use_critic=True,
        num_rollout=364,
        num_critic_only_steps=1_000_000,
        critic_num_nodes=1,
        critic_num_gpus_per_node=8,
        start_rollout_id=0,
        rollout_global_dataset=False,
    )

    with pytest.raises(ValueError, match="conflicts with the resumable critic checkpoint"):
        await placement_group.create_training_models(
            args,
            {"critic": "critic-pg"},
            object(),
        )


def test_critic_only_placement_reserves_only_critic_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[int] = []

    def fake_create(num_gpus: int):
        requested.append(num_gpus)
        return "pg", list(range(num_gpus)), [("node", index) for index in range(num_gpus)]

    monkeypatch.setattr(placement_group, "_create_placement_group", fake_create)
    args = Namespace(
        use_critic=True,
        num_rollout=364,
        num_critic_only_steps=1_000_000,
        critic_num_nodes=1,
        critic_num_gpus_per_node=8,
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        rollout_num_gpus=0,
        debug_train_only=True,
        debug_rollout_only=False,
        colocate=False,
        colocate_critic=False,
    )

    groups = placement_group.create_placement_groups(args)

    assert requested == [8]
    assert groups["critic"][1] == list(range(8))
    assert groups["rollout"][1] == []


class _RemoteMethod:
    def __init__(self, function) -> None:
        self.function = function

    def remote(self, *args, **kwargs):
        return self.function(*args, **kwargs)


class _FakeRolloutManager:
    def __init__(self) -> None:
        self.generated: list[int] = []
        self.disposed = False
        self.generate = _RemoteMethod(self._generate)
        self.dispose = _RemoteMethod(self._dispose)

    async def _generate(self, rollout_id: int):
        self.generated.append(rollout_id)
        return {"rollout_id": rollout_id}

    async def _dispose(self) -> None:
        self.disposed = True


@pytest.mark.asyncio
async def test_critic_only_loop_executes_exact_rollouts_zero_through_363(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critic = _FakeTrainGroup(start_rollout_id=0)
    rollout_manager = _FakeRolloutManager()
    monkeypatch.setattr(
        train_async,
        "create_placement_groups",
        lambda args: {"rollout": object()},
    )
    monkeypatch.setattr(
        train_async,
        "create_rollout_manager",
        lambda args, pg: (rollout_manager, 364),
    )

    async def fake_create_training_models(args, pgs, manager):
        return None, critic

    monkeypatch.setattr(train_async, "create_training_models", fake_create_training_models)
    monkeypatch.setattr(train_async, "configure_logger", lambda: None)
    monkeypatch.setattr(train_async, "init_tracking", lambda args: None)
    monkeypatch.setattr(train_async, "should_run_periodic_action", lambda *args: False)
    args = Namespace(
        colocate=False,
        use_critic=True,
        colocate_critic=True,
        start_rollout_id=0,
        num_rollout=364,
        num_critic_only_steps=1_000_000,
        update_weights_interval=1,
        eval_interval=None,
        skip_eval_before_train=True,
        check_weight_update_equal=False,
        save_interval=None,
        rollout_global_dataset=False,
    )

    await train_async.train(args)

    assert critic.trained == list(range(364))
    assert rollout_manager.generated == list(range(364))
    assert rollout_manager.disposed is True
