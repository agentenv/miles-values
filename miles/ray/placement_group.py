import logging
import os
import socket

import ray
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    PlacementGroupSchedulingStrategy,
)

from miles.utils.async_utils import eager_create_task

from ..utils.ray_utils import compute_ray_pin_head_options
from .actor_group import RayTrainGroup
from .rollout.rollout_manager import RolloutManager

logger = logging.getLogger(__name__)


@ray.remote(num_gpus=1)
class InfoActor:
    def get_ip_and_gpu_id(self):
        return ray.util.get_node_ip_address(), ray.get_gpu_ids()[0]


def sort_key(x):
    index, node_identifier, gpu_id = x
    configured_order = [
        item.strip() for item in os.environ.get("MILES_NODE_ORDER", "").split(",") if item.strip()
    ]
    if configured_order:
        try:
            node_rank = configured_order.index(node_identifier)
        except ValueError as exc:
            raise ValueError(
                f"Ray node {node_identifier!r} is absent from MILES_NODE_ORDER={configured_order!r}"
            ) from exc
        return (0, node_rank, gpu_id)

    # Sort by node IP number and then by GPU ID
    try:
        # try to parse it as an IP address.
        ip_address = node_identifier
        node_ip_parts = list(map(int, ip_address.split(".")))
    except ValueError:
        # Try to resolve the hostname to an IP address.
        try:
            ip_address = socket.gethostbyname(node_identifier)
            node_ip_parts = list(map(int, ip_address.split(".")))
        except (socket.gaierror, TypeError):
            # Instead, we convert each character of the original identifier string
            # to its ASCII value. This provides a stable and consistent numerical
            # representation that allows for sorting.
            node_ip_parts = [ord(c) for c in node_identifier]

    return (1, node_ip_parts, gpu_id)


def _resolve_target_node():
    """Resolve an optional hard Ray node target for node-local workloads."""

    requested = os.environ.get("MILES_RAY_TARGET_NODE_IP")
    if not requested:
        return None
    if not ray.is_initialized():
        ray.init(address="auto")
    target_ip = ray.util.get_node_ip_address() if requested == "current" else requested
    matches = [
        node
        for node in ray.nodes()
        if node.get("Alive") and node.get("NodeManagerAddress") == target_ip
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"MILES_RAY_TARGET_NODE_IP={requested!r} resolved to {len(matches)} "
            f"alive Ray nodes for {target_ip!r}"
        )
    return target_ip, matches[0]["NodeID"]


def _create_placement_group(num_gpus):
    """Create a placement group with the specified number of GPUs."""
    bundles = [{"GPU": 1, "CPU": 1} for _ in range(num_gpus)]
    target = _resolve_target_node()
    if target is None:
        pg = placement_group(bundles, strategy="PACK")
    else:
        _, target_node_id = target
        pg = placement_group(
            bundles,
            strategy="STRICT_PACK",
            bundle_label_selector=[
                {"ray.io/node-id": target_node_id} for _ in bundles
            ],
        )
    num_bundles = len(bundles)

    ray.get(pg.ready())
    # use info actor to get the GPU id
    info_actors = []
    for i in range(num_bundles):
        info_actors.append(
            InfoActor.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=i,
                )
            ).remote()
        )
    gpu_ids = ray.get([actor.get_ip_and_gpu_id.remote() for actor in info_actors])
    for actor in info_actors:
        ray.kill(actor)

    if target is not None:
        target_ip, _ = target
        observed_ips = {node_ip for node_ip, _ in gpu_ids}
        if observed_ips != {target_ip}:
            raise RuntimeError(
                f"placement group expected only on {target_ip}, but bundles "
                f"landed on {sorted(observed_ips)}"
            )

    bundle_infos = [(i, gpu_ids[i][0], gpu_ids[i][1]) for i in range(num_bundles)]
    sorted_bundle_infos = sorted(bundle_infos, key=sort_key)
    pg_reordered_bundle_indices = [info[0] for info in sorted_bundle_infos]
    # Map from logical index -> physical GPU ID
    pg_reordered_gpu_ids = [gpu_ids[info[0]][1] for info in sorted_bundle_infos]

    for i in range(num_bundles):
        actual_bundle_index = pg_reordered_bundle_indices[i]
        logger.info(
            f"  bundle {i:4}, actual_bundle_index: {actual_bundle_index:4}, "
            f"node: {gpu_ids[actual_bundle_index][0]}, gpu: {gpu_ids[actual_bundle_index][1]}"
        )

    return pg, pg_reordered_bundle_indices, pg_reordered_gpu_ids


def create_placement_groups(args):
    """Create placement groups for actor and rollout engines."""

    # colocate-critic: critic reuses actor GPUs, so it never adds to num_gpus.
    colocate_critic = getattr(args, "colocate_critic", False)
    critic_only_job = bool(
        args.use_critic
        and args.num_rollout is not None
        and args.num_critic_only_steps >= args.num_rollout
    )

    num_gpus = 0
    if critic_only_job:
        # No actor model is created for offline critic pretraining, so do not
        # reserve its GPU bundles.  Critic bundles come first; any explicitly
        # requested rollout engines follow them.
        critic_gpus = args.critic_num_nodes * args.critic_num_gpus_per_node
        rollout_gpus = 0 if args.debug_train_only else args.rollout_num_gpus
        num_gpus = critic_gpus + rollout_gpus
        critic_offset = 0
        rollout_offset = critic_gpus
    elif args.debug_train_only:
        num_gpus = args.actor_num_nodes * args.actor_num_gpus_per_node
        rollout_offset = 0
        if args.use_critic and not colocate_critic:
            num_gpus += args.critic_num_nodes * args.critic_num_gpus_per_node
            critic_offset = args.actor_num_nodes * args.actor_num_gpus_per_node
    elif args.debug_rollout_only:
        num_gpus = args.rollout_num_gpus
        rollout_offset = 0
    elif args.colocate:
        num_gpus = args.actor_num_nodes * args.actor_num_gpus_per_node
        rollout_offset = 0
        if args.use_critic and not colocate_critic:
            num_gpus += args.critic_num_nodes * args.critic_num_gpus_per_node
            critic_offset = args.actor_num_nodes * args.actor_num_gpus_per_node
    else:
        num_gpus = args.actor_num_nodes * args.actor_num_gpus_per_node + args.rollout_num_gpus
        rollout_offset = args.actor_num_nodes * args.actor_num_gpus_per_node
        if args.use_critic and not colocate_critic:
            num_gpus += args.critic_num_nodes * args.critic_num_gpus_per_node
            critic_offset = args.actor_num_nodes * args.actor_num_gpus_per_node
            rollout_offset += args.critic_num_nodes * args.critic_num_gpus_per_node

    logger.info(f"Creating placement group with {num_gpus} GPUs...")
    pg, actor_pg_reordered_bundle_indices, actor_pg_reordered_gpu_ids = _create_placement_group(num_gpus)

    rollout_pg_reordered_bundle_indices = actor_pg_reordered_bundle_indices[rollout_offset:]
    rollout_pg_reordered_gpu_ids = actor_pg_reordered_gpu_ids[rollout_offset:]
    if args.use_critic:
        if critic_only_job:
            critic_gpus = args.critic_num_nodes * args.critic_num_gpus_per_node
            critic_pg = (
                pg,
                actor_pg_reordered_bundle_indices[:critic_gpus],
                actor_pg_reordered_gpu_ids[:critic_gpus],
            )
        elif colocate_critic:
            # Critic reuses actor's PG — same GPUs, time-shared via offload/wake_up
            critic_pg = (pg, actor_pg_reordered_bundle_indices, actor_pg_reordered_gpu_ids)
        else:
            critic_pg = (
                pg,
                actor_pg_reordered_bundle_indices[critic_offset:],
                actor_pg_reordered_gpu_ids[critic_offset:],
            )
    else:
        critic_pg = None

    return {
        "actor": (pg, actor_pg_reordered_bundle_indices, actor_pg_reordered_gpu_ids),
        "critic": critic_pg,
        "rollout": (pg, rollout_pg_reordered_bundle_indices, rollout_pg_reordered_gpu_ids),
    }


def allocate_train_group(
    args, num_nodes, num_gpus_per_node, pg, role: str, with_ref: bool, with_opd_teacher: bool = False
):
    return RayTrainGroup(
        args=args,
        num_nodes=num_nodes,
        num_gpus_per_node=num_gpus_per_node,
        pg=pg,
        num_gpus_per_actor=0.4,
        role=role,
        with_ref=with_ref,
        with_opd_teacher=with_opd_teacher,
    )


async def create_training_models(args, pgs, rollout_manager):
    critic_only_job = bool(
        args.use_critic
        and args.num_rollout is not None
        and args.num_critic_only_steps >= args.num_rollout
    )

    # Offline value pretraining never executes the actor path.  Initializing
    # an actor anyway leaves one CUDA/TMS allocation per GPU resident for the
    # whole job (about 4.4 GiB in the Qwen3.8-27B run), which is enough to turn
    # a legal native-256K critic batch into an OOM.  Put the critic directly on
    # the colocated placement group and make it the sole training model.
    if critic_only_job:
        critic_model = allocate_train_group(
            args=args,
            num_nodes=args.critic_num_nodes,
            num_gpus_per_node=args.critic_num_gpus_per_node,
            pg=pgs["critic"],
            role="critic",
            with_ref=False,
            with_opd_teacher=False,
        )
        start_rollout_ids = await critic_model.init()
        if len(set(start_rollout_ids)) != 1 or not isinstance(start_rollout_ids[0], int):
            raise RuntimeError(
                f"critic workers returned inconsistent rollout starts: {start_rollout_ids!r}"
            )
        checkpoint_start_rollout_id = start_rollout_ids[0]
        if args.start_rollout_id is None:
            args.start_rollout_id = checkpoint_start_rollout_id
        elif checkpoint_start_rollout_id not in (0, args.start_rollout_id):
            raise ValueError(
                "explicit --start-rollout-id conflicts with the resumable critic "
                f"checkpoint: explicit={args.start_rollout_id}, "
                f"checkpoint={checkpoint_start_rollout_id}"
            )
        await critic_model.set_rollout_manager(rollout_manager)
        if args.rollout_global_dataset:
            await rollout_manager.load.remote(args.start_rollout_id - 1)
        return None, critic_model

    actor_model = allocate_train_group(
        args=args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=pgs["actor"],
        role="actor",
        with_ref=args.kl_coef != 0 or args.use_kl_loss,
        with_opd_teacher=args.use_opd and args.opd_type == "megatron",
    )
    if args.use_critic:
        critic_model = allocate_train_group(
            args=args,
            num_nodes=args.critic_num_nodes,
            num_gpus_per_node=args.critic_num_gpus_per_node,
            pg=pgs["critic"],
            role="critic",
            with_ref=False,
        )
    else:
        critic_model = None

    # With colocate_critic the two models share GPUs and each sleep()s at the
    # end of its own init(), so initializing them concurrently makes their
    # peaks coincide. That is fine for small policies but OOMs a large one
    # (a 27B actor + 27B critic peak at ~60-85GB each on an H200). Serialize:
    # let the actor finish and offload, then bring the critic up.
    serialize_init = args.use_critic and getattr(args, "colocate_critic", False)
    critic_init_task = None
    if args.use_critic and not serialize_init:
        critic_init_task = await eager_create_task(critic_model.init())

    start_rollout_ids = await actor_model.init()

    assert len(set(start_rollout_ids)) == 1
    if args.start_rollout_id is None:
        args.start_rollout_id = start_rollout_ids[0]

    if args.use_critic:
        if critic_init_task is None:
            await critic_model.init()
        else:
            await critic_init_task
        if not getattr(args, "colocate_critic", False) and not critic_only_job:
            # Separated-critic: create NCCL groups for actor↔critic value sync.
            # Colocate-critic exchanges values via Ray object store instead.
            await actor_model.connect(critic_model)

    # An all-critic-only offline job never sends replay data to the actor. Let
    # the critic register its own DP size so actor and critic may intentionally
    # use different node counts (for example actor DP1 + critic DP4).
    if critic_only_job:
        await critic_model.set_rollout_manager(rollout_manager)
    else:
        await actor_model.set_rollout_manager(rollout_manager)
    if args.rollout_global_dataset:
        await rollout_manager.load.remote(args.start_rollout_id - 1)

    return actor_model, critic_model


def create_rollout_manager(args, pg):
    target = _resolve_target_node()
    if target is not None:
        _, target_node_id = target
        scheduling_options = {
            "scheduling_strategy": NodeAffinitySchedulingStrategy(
                node_id=target_node_id,
                soft=False,
            )
        }
    elif args.pin_rollout_manager_to_head:
        scheduling_options = compute_ray_pin_head_options()
    else:
        scheduling_options = {}
    rollout_manager = RolloutManager.options(
        num_cpus=1,
        num_gpus=0,
        **scheduling_options,
    ).remote(args, pg)

    # calculate num_rollout from num_epoch
    num_rollout_per_epoch = None
    if args.num_rollout is None:
        num_rollout_per_epoch = ray.get(rollout_manager.get_num_rollout_per_epoch.remote())
        args.num_rollout = num_rollout_per_epoch * args.num_epoch
        assert args.num_rollout > 0

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="snapshot"))
        ray.get(rollout_manager.check_weights.remote(action="reset_tensors"))

    if args.offload_rollout:
        ray.get(rollout_manager.offload.remote())

    return rollout_manager, num_rollout_per_epoch
