from argparse import Namespace

import torch

from miles.backends.training_utils.cp_utils import get_logits_and_tokens_offset_with_cp
from miles.backends.training_utils.loss_hub.math_utils import (
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.distributed_utils import distributed_masked_whiten


def compute_advantages(
    args: Namespace,
    kl: list[torch.Tensor],
    rewards: list[float],
    log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    values: list[torch.Tensor] | None = None,
    lambd_override: float | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dispatch to the configured advantage estimator.

    Args:
        lambd_override: If not None, use this value instead of ``args.lambd``.

    Returns:
        (advantages, returns) — both lists of tensors, one per sample.
    """
    lambd = lambd_override if lambd_override is not None else args.lambd
    if args.advantage_estimator in ["grpo", "gspo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        outcome_rewards = rewards
        rewards = []
        kl_coef = -args.kl_coef
        for k in kl:
            k *= kl_coef
            rewards.append(k)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths, response_lengths, values, rewards, args.gamma, lambd,
            outcome_rewards=outcome_rewards,
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    elif args.advantage_estimator == "gae_adaptive":
        from miles.backends.training_utils.loss_hub.gae_adaptive import (
            _DEFAULT_LAMBD_CAP,
            get_gae_adaptive_advantages,
        )
        _gae_cfg = getattr(args, "gae_adaptive", None) or {}
        # When lambd_override is set (e.g. --critic-lambd 1.0), force fixed
        # mode so the override takes effect instead of being ignored by
        # adaptive lambda computation.
        mode = "fixed" if lambd_override is not None else str(_gae_cfg.get("mode", "fixed"))
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages, returns = get_gae_adaptive_advantages(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            values=values,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
            lambd=lambd,
            mode=mode,
            alpha=float(_gae_cfg.get("alpha", 1.0)),
            min_length=int(_gae_cfg.get("min_length", 50)),
            chunked_threshold=int(_gae_cfg.get("chunked_threshold", 8192)),
            chunk_size=int(_gae_cfg.get("chunk_size", 128)),
            lambd_cap=float(_gae_cfg.get("lambd_cap", _DEFAULT_LAMBD_CAP)),
        )

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    return advantages, returns


def normalize_advantages(
    args: Namespace,
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> list[torch.Tensor]:
    """Whiten advantages across the DP group using `loss_masks` for weighting.

    Under CP > 1 the mask is sliced to this rank's tokens; when the local
    mask is empty the inputs pass through unchanged. Output shapes match
    `advantages`.
    """
    num_samples = len(advantages)
    assert len(loss_masks) == num_samples
    assert len(total_lengths) == num_samples
    assert len(response_lengths) == num_samples
    if max_seq_lens is not None:
        assert len(max_seq_lens) == num_samples

    parallel_state = get_parallel_state()
    all_advs = torch.cat(advantages)
    cp_size = parallel_state.cp.size
    if cp_size == 1:
        all_masks = torch.cat(loss_masks)
    else:
        mask_chunks = []
        max_seq_lens_iter = max_seq_lens if max_seq_lens is not None else [None] * num_samples
        for total_len, response_len, full_mask, max_seq_len in zip(
            total_lengths, response_lengths, loss_masks, max_seq_lens_iter, strict=True
        ):
            prompt_len = total_len - response_len

            _, _, _, token_offsets = get_logits_and_tokens_offset_with_cp(
                total_len, response_len, args.qkv_format, max_seq_len
            )

            # Convert global offsets to response-space offsets
            (s0, e0), (s1, e1) = token_offsets
            res_s0, res_e0 = max(0, s0 - prompt_len), max(0, e0 - prompt_len)
            res_s1, res_e1 = max(0, s1 - prompt_len), max(0, e1 - prompt_len)

            local_mask_parts = []
            if res_e0 > res_s0:
                local_mask_parts.append(full_mask[res_s0:res_e0])
            if res_e1 > res_s1:
                local_mask_parts.append(full_mask[res_s1:res_e1])

            # Concatenate the parts to form the final mask chunk for this rank and this sequence
            local_mask_chunk = (
                torch.cat(local_mask_parts)
                if local_mask_parts
                else torch.tensor([], device=all_advs.device, dtype=full_mask.dtype)
            )
            mask_chunks.append(local_mask_chunk)

        all_masks = torch.cat(mask_chunks)

    if all_masks.numel() > 0:
        assert (
            all_advs.size() == all_masks.size()
        ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
        dp_group = parallel_state.intra_dp.group

        whitened_advs_flat = distributed_masked_whiten(
            all_advs,
            all_masks,
            process_group=dp_group,
            shift_mean=True,
        )
        # Detach to prevent autograd graph from linking all micro-batch
        # advantages through the shared cat→whiten→split chain.  Without
        # this, Megatron's per-micro-batch backward frees the graph on the
        # first micro-batch and crashes on the second with "backward through
        # the graph a second time".  Advantages are treated as fixed targets
        # (like rewards) and should never carry gradients.
        whitened_advs_flat = whitened_advs_flat.detach()
        chunk_lengths = [chunk.size(0) for chunk in advantages]
        advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    return advantages
