import logging
import os
import random
import socket
from argparse import Namespace
from contextlib import nullcontext
from typing import TYPE_CHECKING

import ray
import torch
import torch.distributed as dist
from ray.actor import ActorHandle
from torch_memory_saver import torch_memory_saver

from miles.ray.train_actor import TrainRayActor
from miles.utils import train_dump_utils
from miles.utils.context_utils import with_defer
from miles.utils.critic_checkpoint import is_trained_model_only_critic
from miles.utils.distributed_utils import get_gloo_group, init_process_group
from miles.utils.hf_config import load_hf_config
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.processing_utils import load_tokenizer
from miles.utils.ray_utils import Box
from miles.utils.reloadable_process_group import destroy_process_groups, monkey_patch_torch_dist, reload_process_groups
from miles.utils.replay_base import all_replay_managers, routing_replay_manager
from miles.utils.timer import Timer, inverse_timer, timer
from miles.utils.tracking_utils import init_tracking
from miles.utils.types import RolloutBatch

from ...utils.profile_utils import TrainProfiler
from ...utils.tensor_backper import TensorBackuper
from ..training_utils.data import DataIterator, get_data_iterator, get_rollout_data, sync_actor_critic_data
from ..training_utils.log_utils import log_cpu_memory, log_perf_data, log_rollout_data
from ..training_utils.loss import compute_advantages_and_returns, get_log_probs_and_entropy, get_values
from ..training_utils.parallel import get_parallel_state
from ..training_utils.replay_data import fill_replay_data, register_replay_list_sequential
from .checkpoint import load_checkpoint
from .initialize import init, is_megatron_main_rank
from .lora_utils import is_lora_enabled
from .model import forward_only, initialize_model_and_optimizer, save, train
from .parallel import verify_megatron_parallel_state
from .replay_utils import register_replay_list_moe
from .update_weight.common import named_params_and_buffers
from .update_weight.update_weight_from_distributed.broadcast import UpdateWeightFromDistributed
from .update_weight.update_weight_from_tensor import UpdateWeightFromTensor

if TYPE_CHECKING:
    from miles.ray.rollout.rollout_manager import EnginesAndLock

logging.getLogger("megatron").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def resolve_critic_start_rollout_id(loaded_rollout_id: int, real_critic_resume: bool) -> int:
    """Map model checkpoint iteration to the next offline critic rollout.

    A base/model-only checkpoint commonly carries iteration zero but has not
    consumed replay rollout zero.  A resumable critic checkpoint, by contrast,
    records the last completed rollout and must continue at ``iteration + 1``.
    """

    if not isinstance(loaded_rollout_id, int) or loaded_rollout_id < 0:
        raise ValueError(f"invalid loaded critic rollout id: {loaded_rollout_id!r}")
    return loaded_rollout_id + 1 if real_critic_resume else 0


class MegatronTrainRayActor(TrainRayActor):
    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Namespace,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
        monkey_patch_torch_dist()

        super().init(args, role, with_ref, with_opd_teacher=with_opd_teacher)

        # Whether torch_memory_saver.pause() is currently in effect.  wake_up()
        # only restores weights from CPU when GPU memory was really released, so
        # that a wake_up() on a never-slept model cannot revert it to an older
        # backup -- the separated critic wake_up()s every step but only sleeps
        # at init.
        self._is_paused = False

        for m in all_replay_managers:
            m.register_replay_list_func = register_replay_list_sequential
        routing_replay_manager.register_replay_list_func = register_replay_list_moe

        init(args)

        if args.dumper_enable:
            from sglang.srt.debug_utils.dumper import dumper

            dumper.apply_source_patches()

        self._is_main_rank = is_megatron_main_rank()

        if self._is_main_rank:
            init_tracking(args, primary=False)

        unsupported = {"train_actor", "train_log_probs"} & set(args.profile_target)
        if unsupported and args.use_pytorch_profiler:
            raise NotImplementedError(
                f"--profile-target {' '.join(sorted(unsupported))} is not supported for Megatron backend"
            )
        self.prof = TrainProfiler(args)

        # read config and tokenizer serialized to prevent concurrent writing bug.
        for i in range(dist.get_world_size()):
            if i == dist.get_rank():
                self.hf_config = load_hf_config(args.hf_checkpoint)
                self.tokenizer = load_tokenizer(
                    self.args.hf_checkpoint, chat_template_path=self.args.chat_template_path, trust_remote_code=True
                )
            dist.barrier(group=get_gloo_group())

        self.train_parallel_config = {
            "dp_size": get_parallel_state().intra_dp.size,
        }
        dist.barrier(group=get_gloo_group())

        if args.offload_train:
            if (x := args.train_memory_margin_bytes) > 0:
                # --train-memory-margin-bytes can tune this
                logger.info(f"Set torch_memory_saver.memory_margin_bytes to {x}")
                torch_memory_saver.memory_margin_bytes = x

        if self.args.debug_rollout_only:
            return 0

        trained_model_only_critic = False
        if role == "critic":
            self.args.load = self.args.critic_load
            self.args.save = self.args.critic_save
            self.args.lr = self.args.critic_lr
            self.args.lr_warmup_iters = self.args.critic_lr_warmup_iters
            critic_tracker = (
                os.path.join(self.args.load, "latest_checkpointed_iteration.txt")
                if self.args.load is not None
                else None
            )
            has_critic_checkpoint = critic_tracker is not None and os.path.isfile(critic_tracker)
            trained_model_only_critic = is_trained_model_only_critic(self.args.load)
            real_critic_resume = (
                has_critic_checkpoint
                and self.args.save is not None
                and os.path.realpath(self.args.load) == os.path.realpath(self.args.save)
            )

            if real_critic_resume:
                if trained_model_only_critic:
                    raise ValueError(
                        "A trained model-only critic checkpoint cannot resume optimizer state; "
                        "load it from a different --critic-save directory as a warm start."
                    )
                if self.args.debug_disable_optimizer:
                    raise ValueError("Real critic resume cannot use --debug-disable-optimizer.")
                if self.args.no_save_optim:
                    raise ValueError(
                        "Real critic resume cannot use --no-save-optim; "
                        "future checkpoints would not remain resumable."
                    )

                # Override fresh-actor defaults inherited from argument parsing.
                # Standard distributed Adam can restore model, FP32 masters,
                # moments, scheduler, and RNG without TE scaled-state loading.
                self.args.no_load_optim = False
                self.args.no_load_rng = False
                self.args.finetune = False
                logger.warning(
                    "Full critic resume from %s: loading model, optimizer, scheduler, and RNG state.",
                    self.args.load,
                )
            else:
                # Base initialization or deliberate model-only warm start.
                self.args.no_load_optim = True
                self.args.no_load_rng = True
                self.args.finetune = True
                logger.info(
                    "Critic model-only initialization from %s; optimizer and scheduler start fresh.",
                    self.args.load,
                )
        else:
            for m in all_replay_managers:
                m.enabled = getattr(self.args, f"use_{m.name}_replay", False)
                m.enable_check_replay_result = m.enabled and self.args.ci_test

        self.model, self.optimizer, self.opt_param_scheduler, loaded_rollout_id = initialize_model_and_optimizer(
            args, role
        )

        manual_head_preservation = os.environ.get("MILES_CRITIC_SKIP_HEAD_REZERO") == "1"
        preserve_value_head = trained_model_only_critic or manual_head_preservation
        if role == "critic" and not real_critic_resume and not preserve_value_head:
            # The base torch_dist checkpoint contains an `output_layer.weight`
            # of vocabulary shape. Megatron's LanguageModule marks that key
            # allow_shape_mismatch by name, so a model-only warm start
            # zero-fills the (num_bins, hidden) value head and then silently
            # copies in the first num_bins rows of the vocabulary head instead
            # of raising. Re-apply the head's deliberate zero init after load.
            # reload_model_params refreshes standard-Adam FP32 masters; the TE
            # precision-aware optimizer builds its state lazily at the first
            # step and picks the zeros up directly.
            zeroed = 0
            for chunk in self.model:
                for _name, _param in chunk.named_parameters():
                    if "output_layer." in _name:
                        _param.data.zero_()
                        zeroed += 1
            if self.optimizer is not None and hasattr(self.optimizer, "reload_model_params"):
                self.optimizer.reload_model_params()
            logger.info("Re-zeroed %d critic value-head tensor(s) after model-only load.", zeroed)
        elif role == "critic" and preserve_value_head:
            logger.info(
                "Preserved critic value head while loading %s (contracted=%s manual_override=%s).",
                self.args.load,
                trained_model_only_critic,
                manual_head_preservation,
            )

        if args.custom_megatron_after_model_init_hook_path:
            from miles.utils.misc import load_function

            custom_after_model_init_hook = load_function(args.custom_megatron_after_model_init_hook_path)
            custom_after_model_init_hook(
                args,
                role,
                self.model,
                self.optimizer,
                self.opt_param_scheduler,
            )

        parallel_state = get_parallel_state()
        if parallel_state.cp.size > 1:
            from miles_plugins.models.cp_utils import detect_and_setup_hybrid_cp

            for model_chunk in self.model:
                detect_and_setup_hybrid_cp(
                    model_chunk, parallel_state.cp.group, parallel_state.cp.rank, parallel_state.cp.size
                )

        verify_megatron_parallel_state(self.model)

        if role == "critic":
            start_rollout_id = resolve_critic_start_rollout_id(
                loaded_rollout_id,
                real_critic_resume,
            )
            # Critic needs a weights_backuper so that wake_up() can restore
            # all parameters (including the randomly-initialized value head)
            # after TMS pause zeroes GPU memory.  Without this, the value head
            # weights are lost on the first sleep/wake cycle.  Only useful when
            # the critic can actually be paused, and sleep() fills the backup.
            if self.args.offload_train:
                self.weights_backuper = TensorBackuper.create(
                    source_getter=lambda: named_params_and_buffers(
                        self.args,
                        self.model,
                        convert_to_global_name=args.megatron_to_hf_mode == "raw",
                        translate_gpu_to_cpu=not self.args.enable_weights_backuper,
                    ),
                    single_tag=None if args.enable_weights_backuper else "critic",
                )
                self._active_model_tag = "critic"
                self.sleep()
            return start_rollout_id

        start_rollout_id = loaded_rollout_id + 1

        self.weights_backuper = TensorBackuper.create(
            source_getter=lambda: named_params_and_buffers(
                self.args,
                self.model,
                convert_to_global_name=args.megatron_to_hf_mode == "raw",
                translate_gpu_to_cpu=not self.args.enable_weights_backuper,
            ),
            single_tag=None if args.enable_weights_backuper else "actor",
        )
        self._active_model_tag: str | None = "actor"
        if self._enable_weight_backup:
            self.weights_backuper.backup("actor")

        if with_ref:
            self.load_other_checkpoint("ref", args.ref_load)

        # Load teacher model for Megatron-based on-policy distillation
        if with_opd_teacher:
            self.load_other_checkpoint("teacher", args.opd_teacher_load)

        if self.args.keep_old_actor:
            # Load old_actor checkpoint
            self.load_other_checkpoint("old_actor", args.load)
            # Create rollout_actor as a copy of current actor
            if args.update_weights_interval == 1:
                self.weights_backuper.backup("rollout_actor")

        if self.args.vocab_size is None:
            self.args.vocab_size = self.tokenizer.vocab_size

        if self.args.colocate:
            update_weight_cls = UpdateWeightFromTensor
        else:
            if self.args.update_weight_transfer_mode == "broadcast":
                update_weight_cls = UpdateWeightFromDistributed
            else:
                # Imported lazily: p2p.py needs sglang ParallelismContext /
                # RankParallelismConfig, which newer sglang no longer exports.
                # Only the p2p transfer mode depends on them, so keep the rest
                # of the actor importable.
                from .update_weight.update_weight_from_distributed.p2p import UpdateWeightP2P

                update_weight_cls = UpdateWeightP2P
        self.weight_updater = update_weight_cls(
            self.args,
            self.model,
            weights_getter=lambda: self.weights_backuper.get("actor"),
            model_name=type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
            quantization_config=getattr(self.hf_config, "quantization_config", None),
            is_lora=is_lora_enabled(args),
        )

        # empty cache after initialization
        clear_memory()

        self._switch_model("actor")
        if self.args.offload_train:
            self.sleep()

        self.rollout_engines = None

        self.rollout_data_postprocess = None
        if (x := self.args.rollout_data_postprocess_path) is not None:
            from miles.utils.misc import load_function

            self.rollout_data_postprocess = load_function(x)

        self.prof.on_init_end()

        return start_rollout_id

    @property
    def _need_reconnect_rollout_engines(self) -> bool:
        """Whether sleep/wake must disconnect/reconnect NCCL to rollout engines.

        True when actor uses NCCL weight sync (``UpdateWeightFromDistributed``)
        and will sleep between train() and update_weights().  After
        ``tms.pause()`` the communicator's GPU-side buffers are invalid, so
        disconnect before pause and reconnect after resume.

        colocate_critic: actor auto-sleeps at end of train(), so wake_up is
        needed before update_weights regardless of whether args.colocate is set
        (hybrid mode sets colocate=True but still needs reconnect because TMS
        pause zeroes GPU memory).
        """
        colocate_critic = getattr(self.args, "colocate_critic", False)
        return (
            self.role == "actor"
            and self.args.offload_train
            and self.args.use_critic
            and (not self.args.colocate or colocate_critic)
            and hasattr(self, "weight_updater")
            and hasattr(self.weight_updater, "disconnect_rollout_engines")
        )

    @timer
    def sleep(self) -> None:
        assert self.args.offload_train

        # Keep the CPU backup in sync with the weights we are about to release:
        # wake_up() restores from it.  The actor refreshes "actor" at the end of
        # train_actor(), but the critic's backup would otherwise only ever be
        # written at init, and a stale one silently reverts whatever
        # train_critic() just learned.
        if self.role == "critic" and hasattr(self, "weights_backuper"):
            self.weights_backuper.backup("critic")

        clear_memory(clear_host_memory=True)
        print_memory("before offload model")

        if self._need_reconnect_rollout_engines:
            self.weight_updater.disconnect_rollout_engines()

        destroy_process_groups()

        tag = "default" if is_lora_enabled(self.args) else None
        torch_memory_saver.pause(tag=tag)
        self._is_paused = True

        print_memory("after offload model")

        if self._is_main_rank and hasattr(self, "_last_rollout_id"):
            log_cpu_memory(self._last_rollout_id, self.args, "after_offload_train")

    @timer
    def wake_up(self) -> None:
        assert self.args.offload_train
        print_memory("before wake_up model")

        was_paused = self._is_paused
        tag = "default" if is_lora_enabled(self.args) else None
        if was_paused:
            torch_memory_saver.resume(tag=tag)
            self._is_paused = False

        # TMS resume may return zeroed-out GPU memory instead of the original
        # data (observed with LD_PRELOAD hook mode), so restore from the CPU
        # backup -- but only when there is something meaningful to restore:
        #   - after a real pause, because a restore following a no-op resume
        #     would roll the weights back to whenever the backup was taken
        #     (the separated critic wakes every step but sleeps only at init);
        #   - when the active tag has been backed up, otherwise there is
        #     nothing to copy from.  Params still survive the pause in that
        #     case: actor_group.py launches offload_train workers with
        #     TMS_INIT_ENABLE_CPU_BACKUP=1, so TMS itself mirrors the training
        #     memory to host.
        if (
            was_paused
            and (active_tag := getattr(self, "_active_model_tag", None)) is not None
            and hasattr(self, "weights_backuper")
            and self.weights_backuper.has_backup(active_tag)
        ):
            self.weights_backuper.restore(active_tag)

        clear_memory()
        reload_process_groups()
        print_memory("after wake_up model")

    @property
    def _enable_weight_backup(self) -> bool:
        """Weight backup is only needed for CPU-side model switching or colocated tensor weight sync."""
        return self.with_ref or self.with_opd_teacher or self.args.keep_old_actor or self.args.colocate or getattr(self.args, "colocate_critic", False)

    def _switch_model(self, target_tag: str) -> None:
        if not self._enable_weight_backup:
            return
        if target_tag not in self.weights_backuper.backup_tags:
            raise ValueError(f"Cannot switch to unknown model tag: {target_tag}")
        self.weights_backuper.restore(target_tag)
        self._active_model_tag = target_tag

    def _set_replay_stage(self, stage: str) -> None:
        for m in all_replay_managers:
            m.stage = stage

    def compute_log_prob(
        self,
        data_iterator: list[DataIterator],
        num_microbatches: list[int],
        store_prefix: str = "",
    ) -> dict[str, list[torch.Tensor]]:

        with timer(f"{store_prefix}log_probs"):
            return forward_only(
                get_log_probs_and_entropy,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                store_prefix=store_prefix,
            )

    def train(self, rollout_id: int, rollout_data_ref: Box, external_data=None):
        self._last_rollout_id = rollout_id
        all_critic_only = bool(
            self.role == "critic"
            and self.args.num_rollout is not None
            and self.args.num_critic_only_steps >= self.args.num_rollout
        )
        if self.args.offload_train and (not all_critic_only or self._is_paused):
            self.wake_up()

        with timer("data_preprocess"):
            rollout_data = get_rollout_data(self.args, rollout_data_ref)
            if self.args.debug_rollout_only:
                log_rollout_data(rollout_id, self.args, rollout_data)
                return

        if self.role == "critic":
            result = self.train_critic(rollout_id, rollout_data)
        else:
            result = self.train_actor(rollout_id, rollout_data, external_data=external_data)

        # Colocate-critic: each model auto-sleeps after train() so the other can
        # wake_up on the same GPUs.  sleep() refreshes the CPU backup, so the
        # weights this step produced survive the pause.
        if (
            getattr(self.args, "colocate_critic", False)
            and self.args.offload_train
            and not all_critic_only
        ):
            del rollout_data
            self.sleep()

        return result

    def train_critic(self, rollout_id: int, rollout_data: RolloutBatch):
        colocate_critic = getattr(self.args, "colocate_critic", False)

        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        rollout_data.update(
            forward_only(
                get_values,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
            )
        )

        if not colocate_critic and rollout_id >= self.args.num_critic_only_steps:
            # Separated-critic: sync values to actor via NCCL
            sync_actor_critic_data(self.args, rollout_data, self._actor_critic_groups)

        # Critic can use a separate λ for computing value targets (returns).
        # --critic-lambd=1.0 gives Monte Carlo returns (lower bias) while
        # actor can use λ=0.95 (lower variance).
        critic_lambd = getattr(self.args, "critic_lambd", None)
        compute_advantages_and_returns(self.args, rollout_data, lambd_override=critic_lambd)

        # Detach returns to prevent "backward through graph a second time"
        # when multiple microbatches or critic epochs reuse the same targets.
        if "returns" in rollout_data:
            rollout_data["returns"] = [r.detach() for r in rollout_data["returns"]]
        if "advantages" in rollout_data:
            rollout_data["advantages"] = [a.detach() for a in rollout_data["advantages"]]

        num_critic_epochs = getattr(self.args, "num_critic_epochs", 1)
        for epoch in range(num_critic_epochs):
            data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
            self.args.loss_type = "value_loss"
            validation_start_raw = os.environ.get("MILES_OFFLINE_VALIDATION_START_ROLLOUT")
            validation_start = int(validation_start_raw) if validation_start_raw else None
            validation_only = validation_start is not None and rollout_id >= validation_start
            previous_disable_optimizer = self.args.debug_disable_optimizer
            if validation_only:
                self.args.debug_disable_optimizer = True
            try:
                train(
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                    int(rollout_data.get("dynamic_global_batch_size", self.args.global_batch_size)),
                )
            finally:
                self.args.debug_disable_optimizer = previous_disable_optimizer

        # Colocate-critic: return values to CPU for actor via Ray object store
        if colocate_critic:
            parallel_state = get_parallel_state()
            if parallel_state.is_pp_last_stage and "values" in rollout_data:
                from ..training_utils.data import tensors_to_cpu
                return {"values": tensors_to_cpu(rollout_data["values"])}
            return {}

    def _use_rollout_replay(self, m) -> bool:
        return getattr(self.args, f"use_rollout_{m.name}_replay", False)

    def train_actor(self, rollout_id: int, rollout_data: RolloutBatch, external_data=None) -> None:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)

        for m in all_replay_managers:
            if self._use_rollout_replay(m):
                fill_replay_data(
                    args=self.args,
                    models=self.model,
                    data_iterator=data_iterator,
                    num_microbatches=num_microbatches,
                    rollout_data=rollout_data,
                    data_key=m.data_key,
                    replay_list=m.replays,
                    register_replay_list_func=m.register_replay_list_func,
                    if_sp_region=m.if_sp_region,
                    indices_are_token_positions=m.replay_indices_are_token_positions,
                )

        with inverse_timer("train_wait"), timer("train"):
            if self.args.compute_advantages_and_returns:
                if "ref" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("ref")
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            store_prefix="ref_",
                        )
                    )
                # Forward teacher model to get teacher_log_probs for Megatron-based OPD
                if "teacher" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("teacher")
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            store_prefix="teacher_",
                        )
                    )
                self._switch_model("old_actor" if self.args.keep_old_actor else "actor")
                if not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics:
                    for m in all_replay_managers:
                        if m.enabled:
                            if self._use_rollout_replay(m):
                                m.stage = "replay_forward"
                            else:
                                m.stage = "record"
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            store_prefix="",
                        )
                    )
                    for m in all_replay_managers:
                        if self._use_rollout_replay(m):
                            m.clear_all_forward()

                if self.args.use_critic:
                    if getattr(self.args, "colocate_critic", False):
                        # Colocate-critic: receive values from external_data (CPU tensors)
                        if external_data is not None:
                            parallel_state = get_parallel_state()
                            if parallel_state.is_pp_last_stage:
                                values = external_data.get("values")
                                if values is not None:
                                    from ..training_utils.data import tensors_to_gpu
                                    rollout_data["values"] = tensors_to_gpu(values)
                    else:
                        # Separated-critic: sync values via NCCL
                        sync_actor_critic_data(
                            self.args,
                            rollout_data,
                            self._actor_critic_groups,
                        )
                if self._active_model_tag != "actor":
                    self._switch_model("actor")

                # Calculate adv and returns. Need to performed before training (instead of on the fly),
                # because we may need normalize the whole rollout.
                compute_advantages_and_returns(self.args, rollout_data)

            if self.rollout_data_postprocess is not None:
                self.rollout_data_postprocess(self.args)

            log_rollout_data(rollout_id, self.args, rollout_data)

            # Train
            self._set_replay_stage("replay_backward")
            with timer("actor_train"):
                train(
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                    int(rollout_data.get("dynamic_global_batch_size", self.args.global_batch_size)),
                )

            self.prof.step(rollout_id=rollout_id)

        train_dump_utils.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)

        for m in all_replay_managers:
            if m.enabled:
                m.clear_all()

        # update the cpu actor weight to the latest model
        if self._enable_weight_backup:
            self.weights_backuper.backup("actor")
        else:
            torch.cuda.synchronize()

        # Update ref model if needed
        if (
            self.args.ref_update_interval is not None
            and (rollout_id + 1) % self.args.ref_update_interval == 0
            and "ref" in self.weights_backuper.backup_tags
        ):
            with timer("ref_model_update"):
                if is_megatron_main_rank():
                    logger.info(f"Updating ref model at rollout_id {rollout_id}")
                self.weights_backuper.backup("ref")

        log_perf_data(rollout_id, self.args)

    @timer
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        if self.args.debug_rollout_only:
            return

        # Colocate-critic normally sleeps after train(), but critic-only value
        # pretraining deliberately leaves the critic awake.  Only resume TMS
        # when this model was actually paused; resume() on an awake allocation
        # aborts with "Cannot resume allocation that is not paused".
        is_colocate_critic = getattr(self.args, "colocate_critic", False)
        colocate_critic_wake = (
            is_colocate_critic
            and self.args.offload_train
            and self._is_paused
        )
        if colocate_critic_wake:
            self.wake_up()
        elif self.args.offload_train and not is_colocate_critic:
            # torch dist may trigger nccl communication during saving.
            reload_process_groups()

        if self.args.async_save:
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)

        save(rollout_id, self.model, self.optimizer, self.opt_param_scheduler)

        if force_sync and self.args.async_save:
            maybe_finalize_async_save(blocking=True)

        if self.args.save_hf is not None and self.role == "actor":
            from miles.backends.megatron_utils.model import save_hf_model

            save_hf_model(self.args, rollout_id, self.model)

        if colocate_critic_wake:
            self.sleep()
        elif self.args.offload_train and not is_colocate_critic:
            destroy_process_groups()

    @timer
    def update_weights(self, info: "EnginesAndLock") -> None:
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return

        rollout_engines = info.rollout_engines
        rollout_engine_lock = info.rollout_engine_lock
        has_new_engines = info.has_new_engines
        engine_gpu_counts = info.engine_gpu_counts
        engine_gpu_offsets = info.engine_gpu_offsets
        del info

        # After colocate-critic train(), actor slept → NCCL groups to engines
        # were disconnected.  Need full wake_up (tms.resume + reload PGs) and
        # reconnect before pushing weights.
        reconnect = self._need_reconnect_rollout_engines
        if reconnect:
            self.wake_up()
        elif self.args.offload_train:
            reload_process_groups()

        if has_new_engines or reconnect:
            self.weight_updater.connect_rollout_engines(
                rollout_engines,
                rollout_engine_lock,
                engine_gpu_counts=engine_gpu_counts,
                engine_gpu_offsets=engine_gpu_offsets,
            )
            dist.barrier(group=get_gloo_group())
            if dist.get_rank() == 0 and has_new_engines:
                ray.get(self.rollout_manager.clear_updatable_has_new_engines.remote())

        if self.args.debug_skip_weight_update:
            if dist.get_rank() == 0:
                logger.warning("Skipping actor-to-rollout weight update because " "--debug-skip-weight-update is set.")
            if reconnect:
                self.sleep()
            elif self.args.offload_train:
                destroy_process_groups()
            return

        with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
            print_memory("before update_weights")
            self.weight_updater.update_weights()
            print_memory("after update_weights")

            if self.args.ci_test and len(rollout_engines) > 0 and not is_lora_enabled(self.args):
                engine = random.choice(rollout_engines)
                engine_version = ray.get(engine.get_weight_version.remote())
                if str(engine_version) != str(self.weight_updater.weight_version):
                    raise RuntimeError(
                        f"Weight version mismatch! Engine: {engine_version}, Updater: {self.weight_updater.weight_version}"
                    )

            if getattr(self.args, "keep_old_actor", False):
                if self.args.update_weights_interval == 1:
                    logger.info("updating model queue: rollout_actor -> old_actor, actor -> rollout_actor")
                    # Queue-style update: rollout_actor params -> old_actor, actor params -> rollout_actor
                    # First copy rollout_actor to old_actor
                    self.weights_backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
                    # Then copy current actor to rollout_actor
                    self.weights_backuper.backup("rollout_actor")
                else:
                    self.weights_backuper.backup("old_actor")

        if reconnect:
            self.sleep()
        elif self.args.offload_train:
            destroy_process_groups()

    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        old_args = self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune
        self.args.load = path
        self.args.no_load_optim = True
        self.args.no_load_rng = True
        self.args.finetune = True

        # load_checkpoint reads self.args.ckpt_step to pick which iteration to load.
        # Temporarily override it for ref/teacher loads, then restore after the load below.
        if model_tag == "ref" and self.args.ref_ckpt_step is not None:
            old_ckpt_step = self.args.ckpt_step
            self.args.ckpt_step = self.args.ref_ckpt_step

        if model_tag == "teacher" and self.args.opd_teacher_ckpt_step is not None:
            old_ckpt_step = self.args.ckpt_step
            self.args.ckpt_step = self.args.opd_teacher_ckpt_step

        _, _ = load_checkpoint(
            self.model,
            None,
            None,
            checkpointing_context={},
            skip_load_to_model_and_opt=False,
        )
        self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune = old_args

        if model_tag == "ref" and self.args.ref_ckpt_step is not None:
            self.args.ckpt_step = old_ckpt_step

        if model_tag == "teacher" and self.args.opd_teacher_ckpt_step is not None:
            self.args.ckpt_step = old_ckpt_step

        self.weights_backuper.backup(model_tag)
        self._active_model_tag = model_tag

    def connect_actor_critic(
        self,
        actor_handle: ActorHandle | None = None,
        master_address: str | None = None,
        master_port: int | None = None,
    ) -> None:
        if self.role == "actor":
            master_address = ray.util.get_node_ip_address()
            with socket.socket() as sock:
                sock.bind(("", 0))
                master_port = sock.getsockname()[1]
            actor_handle.connect_actor_critic.remote(master_address=master_address, master_port=master_port)

        group_name = "actor_critic"
        world_size = 2
        self._actor_critic_groups = init_process_group(
            backend="nccl",
            init_method=f"tcp://{master_address}:{master_port}",
            world_size=world_size,
            rank=0 if self.role == "actor" else 1,
            group_name=group_name,
        )
