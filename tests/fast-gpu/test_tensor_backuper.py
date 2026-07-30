"""Contract tests for TensorBackuper.has_backup().

wake_up() uses has_backup() to decide whether restoring the active model tag is
valid: an actor whose _enable_weight_backup is False never fills the backup, and
restoring from it used to trip `assert name in backup_dict` deep in the copy loop.
"""

import pytest
import torch

from miles.utils.tensor_backper import TensorBackuper


@pytest.fixture
def weights():
    return {"w": torch.ones(4, device="cuda")}


def _source_getter(weights):
    return lambda: list(weights.items())


def test_normal_has_backup_only_after_backup(weights):
    backuper = TensorBackuper.create(source_getter=_source_getter(weights), single_tag=None)

    assert not backuper.has_backup("actor")
    # Querying must not leave an empty entry behind that later looks like a backup.
    assert backuper.backup_tags == []

    backuper.backup("actor")

    assert backuper.has_backup("actor")
    assert not backuper.has_backup("ref")


def test_normal_restore_round_trip(weights):
    backuper = TensorBackuper.create(source_getter=_source_getter(weights), single_tag=None)
    backuper.backup("actor")

    weights["w"].zero_()
    backuper.restore("actor")

    assert torch.equal(weights["w"], torch.ones(4, device="cuda"))


def test_normal_backup_tracks_latest_weights(weights):
    """sleep() re-backs-up before pausing, so a later restore must not roll back."""
    backuper = TensorBackuper.create(source_getter=_source_getter(weights), single_tag=None)
    backuper.backup("critic")

    weights["w"].fill_(2.0)  # a training step
    backuper.backup("critic")  # sleep()
    weights["w"].zero_()  # pause() hands back zeroed memory
    backuper.restore("critic")  # wake_up()

    assert torch.equal(weights["w"], torch.full((4,), 2.0, device="cuda"))


def test_noop_has_backup(weights):
    backuper = TensorBackuper.create(source_getter=_source_getter(weights), single_tag="actor")

    assert not backuper.has_backup("actor")

    backuper.backup("actor")

    assert backuper.has_backup("actor")
    assert not backuper.has_backup("ref")
