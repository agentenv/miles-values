from types import SimpleNamespace

import pytest

import miles.ray.placement_group as placement


def test_target_node_is_opt_in(monkeypatch):
    monkeypatch.delenv("MILES_RAY_TARGET_NODE_IP", raising=False)
    assert placement._resolve_target_node() is None


def test_target_node_resolves_explicit_alive_ray_ip(monkeypatch):
    monkeypatch.setenv("MILES_RAY_TARGET_NODE_IP", "100.114.195.81")
    monkeypatch.setattr(placement.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        placement.ray,
        "nodes",
        lambda: [
            {
                "Alive": True,
                "NodeManagerAddress": "100.114.195.81",
                "NodeID": "node-n2",
            },
            {
                "Alive": True,
                "NodeManagerAddress": "100.96.8.101",
                "NodeID": "node-n1",
            },
        ],
    )

    assert placement._resolve_target_node() == ("100.114.195.81", "node-n2")


def test_current_target_initializes_ray_and_resolves_driver_node(monkeypatch):
    monkeypatch.setenv("MILES_RAY_TARGET_NODE_IP", "current")
    initialized = []
    monkeypatch.setattr(placement.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(
        placement.ray, "init", lambda *, address: initialized.append(address)
    )
    monkeypatch.setattr(
        placement.ray.util, "get_node_ip_address", lambda: "100.106.67.1"
    )
    monkeypatch.setattr(
        placement.ray,
        "nodes",
        lambda: [
            {
                "Alive": True,
                "NodeManagerAddress": "100.106.67.1",
                "NodeID": "node-n4",
            }
        ],
    )

    assert placement._resolve_target_node() == ("100.106.67.1", "node-n4")
    assert initialized == ["auto"]


def test_target_node_fails_closed_on_missing_or_duplicate_match(monkeypatch):
    monkeypatch.setenv("MILES_RAY_TARGET_NODE_IP", "100.100.119.77")
    monkeypatch.setattr(placement.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(placement.ray, "nodes", lambda: [])
    with pytest.raises(RuntimeError, match="resolved to 0 alive Ray nodes"):
        placement._resolve_target_node()


def test_rollout_manager_uses_same_hard_target_as_gpu_group(monkeypatch):
    captured = {}

    class FakeRolloutManager:
        @classmethod
        def options(cls, **kwargs):
            captured.update(kwargs)
            return cls()

        def remote(self, args, pg):
            captured["remote"] = (args, pg)
            return "rollout-manager"

    monkeypatch.setattr(
        placement, "_resolve_target_node", lambda: ("100.121.209.47", "node-n7")
    )
    monkeypatch.setattr(
        placement,
        "NodeAffinitySchedulingStrategy",
        lambda *, node_id, soft: (node_id, soft),
    )
    monkeypatch.setattr(placement, "RolloutManager", FakeRolloutManager)
    args = SimpleNamespace(
        pin_rollout_manager_to_head=True,
        num_rollout=1,
        check_weight_update_equal=False,
        offload_rollout=False,
    )

    manager, num_rollouts_per_epoch = placement.create_rollout_manager(args, "pg")

    assert manager == "rollout-manager"
    assert num_rollouts_per_epoch is None
    assert captured["scheduling_strategy"] == ("node-n7", False)
    assert captured["remote"] == (args, "pg")
