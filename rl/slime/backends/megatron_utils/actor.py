import logging
import os
import random
import re
import socket
import threading
from argparse import Namespace
from contextlib import nullcontext

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from ray.actor import ActorHandle
from torch_memory_saver import torch_memory_saver
from transformers import AutoConfig, AutoTokenizer

from slime.ray.train_actor import TrainRayActor
from slime.utils import train_dump_utils
from slime.utils.data import materialize_lazy_images, process_rollout_data
from slime.utils.distributed_utils import get_gloo_group, init_process_group
from slime.utils.logging_utils import init_tracking
from slime.utils.memory_utils import clear_memory, print_memory
from slime.utils.misc import Box
from slime.utils.reloadable_process_group import destroy_process_groups, monkey_patch_torch_dist, reload_process_groups
from slime.utils.routing_replay import RoutingReplay
from slime.utils.seqlen_balancing import get_seqlen_balanced_partitions
from slime.utils.timer import Timer, inverse_timer, timer, with_defer
from slime.utils.types import RolloutBatch

from ...utils.profile_utils import TrainProfiler
from ...utils.tensor_backper import TensorBackuper
from .checkpoint import load_checkpoint
from .cp_utils import slice_log_prob_with_cp, slice_with_cp
from .data import (
    DataIterator,
    build_padded_micro_batches,
    compute_micro_batch_max_seq_lens,
    get_data_iterator,
    log_padding_efficiency,
    log_perf_data,
    log_rollout_data,
    sort_samples_by_length,
    sync_actor_critic_data,
)
from .initialize import init, is_megatron_main_rank
from .loss import compute_advantages_and_returns, get_log_probs_and_entropy, get_values
from .model import forward_only, initialize_model_and_optimizer, save, train
from .update_weight.common import named_params_and_buffers
from .update_weight.update_weight_from_distributed import UpdateWeightFromDistributed
from .update_weight.update_weight_from_tensor import UpdateWeightFromTensor

logging.getLogger("megatron").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def _should_append_train_progress_log() -> bool:
    """Only let the primary Megatron rank append shared train progress logs."""
    return (
        mpu.get_tensor_model_parallel_rank() == 0
        and mpu.is_pipeline_last_stage()
        and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
    )


def _configure_attention_backends_for_train() -> None:
    """Apply stable CUDA SDPA defaults for HF vision modules used during training."""
    if os.environ.get("SLIME_TRAIN_ENABLE_CUDNN_SDP", "0") == "1":
        return

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        logger.info("Disabled cuDNN SDPA for train actor; set SLIME_TRAIN_ENABLE_CUDNN_SDP=1 to re-enable.")


def _merge_split_rollout_data_refs(rollout_data_ref: list[Box]) -> RolloutBatch:
    """Merge per-DP rollout shards back into a single full sample-level rollout_data dict on CPU."""
    shards = [ray.get(ref.inner) for ref in rollout_data_ref]
    if not shards:
        return {}

    full_num_samples = len(shards[0]["total_lengths"])
    full_rollout_data: RolloutBatch = {}

    for shard in shards:
        partition = list(shard["partition"])
        local_size = len(partition)
        for key, value in shard.items():
            if key == "partition":
                continue
            if isinstance(value, list) and len(value) == local_size:
                if key not in full_rollout_data:
                    full_rollout_data[key] = [None] * full_num_samples
                for global_idx, item in zip(partition, value, strict=True):
                    full_rollout_data[key][global_idx] = item
            elif key not in full_rollout_data:
                full_rollout_data[key] = value

    return full_rollout_data


def _share_object_with_tp_group(obj):
    """Replicate an object from TP-rank 0 to the rest of the tensor-parallel group."""
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    if tp_size == 1:
        return obj

    gathered = [None for _ in range(tp_size)]
    local_obj = obj if mpu.get_tensor_model_parallel_rank() == 0 else None
    dist.all_gather_object(gathered, local_obj, group=tp_group)
    for item in gathered:
        if item is not None:
            return item

    raise RuntimeError("Failed to receive object from tensor-parallel leader.")


def _get_rollout_global_batch_size(rollout_data: RolloutBatch, args: Namespace) -> int:
    """Resolve the effective global batch size for a rollout shard."""
    return rollout_data.get(
        "effective_global_batch_size",
        rollout_data.get("dynamic_global_batch_size", args.global_batch_size),
    )


def _build_local_rollout_data_for_epoch(
    args: Namespace,
    full_rollout_data: RolloutBatch,
    rollout_id: int,
    ppo_epoch_id: int,
    dp_rank: int,
    dp_size: int,
) -> RolloutBatch:
    """Build the current DP rank's rollout shard for one PPO epoch using global shuffle + trim + repartition."""
    full_num_samples = len(full_rollout_data["tokens"])
    seed = int(getattr(args, "rollout_seed", 1) or 1) + int(rollout_id) * 1009 + int(ppo_epoch_id) * 9173
    permutation = list(range(full_num_samples))
    random.Random(seed).shuffle(permutation)

    global_batch_size = _get_rollout_global_batch_size(full_rollout_data, args)
    usable_num_samples = (full_num_samples // global_batch_size) * global_batch_size
    if usable_num_samples == 0:
        raise ValueError(f"Not enough samples {full_num_samples} for global_batch_size {global_batch_size}")

    selected_indices = permutation[:usable_num_samples]
    epoch_rollout_data: RolloutBatch = {}
    for key, value in full_rollout_data.items():
        if isinstance(value, list) and len(value) == full_num_samples:
            epoch_rollout_data[key] = [value[i] for i in selected_indices]
        else:
            epoch_rollout_data[key] = value

    total_lengths = epoch_rollout_data["total_lengths"]
    if args.balance_data:
        partitions = get_seqlen_balanced_partitions(total_lengths, dp_size, equal_size=True)
    else:
        partitions = [range(i, len(total_lengths), dp_size) for i in range(dp_size)]

    partition = list(partitions[dp_rank])
    local_rollout_data: RolloutBatch = {}
    for key, value in epoch_rollout_data.items():
        if isinstance(value, list) and len(value) == usable_num_samples:
            local_rollout_data[key] = [value[i] for i in partition]
        elif key not in ["raw_reward_group_sizes"]:
            local_rollout_data[key] = value

    logger.info(
        "Prepared local rollout shard for rollout_id=%s ppo_epoch=%s seed=%s usable_num_samples=%s local_num_samples=%s",
        rollout_id,
        ppo_epoch_id,
        seed,
        usable_num_samples,
        len(local_rollout_data["tokens"]),
    )
    return local_rollout_data


def _build_local_rollout_data_for_epoch_from_local_shard(
    args: Namespace,
    local_rollout_data: RolloutBatch,
    rollout_id: int,
    ppo_epoch_id: int,
    dp_rank: int,
    dp_size: int,
) -> RolloutBatch:
    """Build one PPO epoch's local shard using rank-balanced owner-preserving selection.

    We keep samples on their owner DP rank and avoid full tensor merges. Each rank
    reports only its local sample count; then every rank selects the same number of
    local samples using a deterministic epoch seed. This guarantees balanced local
    shard sizes for multi-epoch PPO while preserving local ownership of sample data.
    """
    local_total_lengths = local_rollout_data["total_lengths"]
    local_sample_ids = local_rollout_data.get("sample_indices")
    if local_sample_ids is None:
        raise ValueError("ppo_epochs > 1 local-shard path requires rollout_data['sample_indices'].")
    if len(local_sample_ids) != len(local_total_lengths):
        raise ValueError(
            f"len(sample_indices)={len(local_sample_ids)} does not match len(total_lengths)={len(local_total_lengths)}"
        )

    dp_group = mpu.get_data_parallel_group(with_context_parallel=False)
    local_source_count = len(local_sample_ids)
    source_local_counts = [None for _ in range(dp_size)]
    dist.all_gather_object(source_local_counts, local_source_count, group=dp_group)

    requested_global_batch_size = local_rollout_data.get("dynamic_global_batch_size", args.global_batch_size)
    rollout_dynamic_global_batch_size = local_rollout_data.get("dynamic_global_batch_size")
    min_source_local_count = min(source_local_counts)
    if min_source_local_count == 0:
        raise ValueError(
            "One or more DP ranks received zero local samples before epoch selection. "
            f"source_local_counts={source_local_counts}"
        )

    if rollout_dynamic_global_batch_size is not None:
        # Dynamic GBS aims for one train step per PPO epoch, so every rank keeps the
        # largest balanced owner-preserving shard possible.
        selected_local_count = min_source_local_count
        effective_global_batch_size = selected_local_count * dp_size
    else:
        if requested_global_batch_size % dp_size != 0:
            raise ValueError(
                f"global_batch_size {requested_global_batch_size} must be divisible by dp_size {dp_size} "
                "for multi-epoch PPO local-shard selection."
            )
        requested_local_batch_size = requested_global_batch_size // dp_size
        selected_local_count = (min_source_local_count // requested_local_batch_size) * requested_local_batch_size
        if selected_local_count == 0:
            raise ValueError(
                "Not enough balanced local samples for one fixed-GBS train step. "
                f"source_local_counts={source_local_counts}, requested_local_batch_size={requested_local_batch_size}"
            )
        # Fixed GBS should keep the configured per-step batch size. The selected
        # local shard is rounded down to a multiple of local GBS so training can
        # run multiple fixed-size steps instead of collapsing the epoch into one
        # dynamic-sized step.
        effective_global_batch_size = requested_global_batch_size

    usable_num_samples = selected_local_count * dp_size

    selection_seed = (
        int(getattr(args, "rollout_seed", 1) or 1) + int(rollout_id) * 1009 + int(ppo_epoch_id) * 9173
    )
    local_selected_indices = list(range(local_source_count))
    random.Random(selection_seed + int(dp_rank) * 53).shuffle(local_selected_indices)
    local_selected_indices = local_selected_indices[:selected_local_count]
    if len(local_selected_indices) != selected_local_count:
        raise ValueError(
            f"Rank {dp_rank} selected {len(local_selected_indices)} local samples, expected {selected_local_count}"
        )

    num_source_local_samples = len(local_total_lengths)
    epoch_local_rollout_data: RolloutBatch = {}
    for key, value in local_rollout_data.items():
        if isinstance(value, list) and len(value) == num_source_local_samples:
            epoch_local_rollout_data[key] = [value[i] for i in local_selected_indices]
        elif key not in ["raw_reward_group_sizes"]:
            epoch_local_rollout_data[key] = value
    epoch_local_rollout_data["effective_global_batch_size"] = effective_global_batch_size

    logger.info(
        "Prepared local rollout shard without full merge for rollout_id=%s ppo_epoch=%s selection_seed=%s "
        "requested_global_batch_size=%s rollout_dynamic_global_batch_size=%s "
        "usable_num_samples=%s local_num_samples=%s source_local_counts=%s "
        "epoch_effective_global_batch_size=%s",
        rollout_id,
        ppo_epoch_id,
        selection_seed,
        requested_global_batch_size,
        rollout_dynamic_global_batch_size,
        usable_num_samples,
        len(epoch_local_rollout_data["tokens"]),
        source_local_counts,
        effective_global_batch_size,
    )
    return epoch_local_rollout_data


def _collect_nonfinite_rollout_paths(obj, prefix: str = "", limit: int = 16) -> list[str]:
    findings: list[str] = []

    def visit(value, path: str) -> None:
        if len(findings) >= limit:
            return

        if isinstance(value, torch.Tensor):
            if value.is_floating_point() or value.is_complex():
                if not torch.isfinite(value).all():
                    findings.append(path or "<root>")
            return

        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{path}.{key}" if path else str(key)
                visit(item, child)
                if len(findings) >= limit:
                    return
            return

        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                child = f"{path}[{idx}]" if path else f"[{idx}]"
                visit(item, child)
                if len(findings) >= limit:
                    return
            return

    visit(obj, prefix)
    return findings


def _rollout_data_has_nonfinite(rollout_data: RolloutBatch) -> tuple[bool, list[str]]:
    paths = _collect_nonfinite_rollout_paths(rollout_data)
    return bool(paths), paths


def _extract_bad_sample_indices(paths: list[str]) -> list[int]:
    indices: set[int] = set()
    for path in paths:
        for match in re.finditer(r"\[(\d+)\]", path):
            indices.add(int(match.group(1)))
    return sorted(indices)


def _summarize_bad_samples(rollout_data: RolloutBatch, bad_indices: list[int], limit: int = 8) -> list[dict]:
    summaries: list[dict] = []
    metadata_list = rollout_data.get("metadata")
    group_index_list = rollout_data.get("group_index")
    sample_index_list = rollout_data.get("index")
    response_length_list = rollout_data.get("response_lengths")
    total_length_list = rollout_data.get("total_lengths")

    for idx in bad_indices[:limit]:
        summary: dict[str, object] = {"sample_idx": idx}

        if isinstance(sample_index_list, list) and idx < len(sample_index_list):
            summary["index"] = sample_index_list[idx]
        if isinstance(group_index_list, list) and idx < len(group_index_list):
            summary["group_index"] = group_index_list[idx]
        if isinstance(response_length_list, list) and idx < len(response_length_list):
            summary["response_length"] = response_length_list[idx]
        if isinstance(total_length_list, list) and idx < len(total_length_list):
            summary["total_length"] = total_length_list[idx]

        if isinstance(metadata_list, list) and idx < len(metadata_list):
            metadata = metadata_list[idx]
            if isinstance(metadata, dict):
                for key in ("task_id", "query_key", "dataset_name", "id"):
                    if key in metadata:
                        summary[key] = metadata[key]

        summaries.append(summary)

    return summaries


class MegatronTrainRayActor(TrainRayActor):
    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Namespace,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
        if args.debug_rollout_only:
            self.args = args
            return 0

        monkey_patch_torch_dist()
        super().init(args, role, with_ref, with_opd_teacher)

        _configure_attention_backends_for_train()
        init(args)

        if is_megatron_main_rank():
            init_tracking(args, primary=False)

        self.prof = TrainProfiler(args)

        # read config and tokenizer serialized to prevent concurrent writing bug.
        for i in range(args.num_gpus_per_node):
            if i == dist.get_rank() % args.num_gpus_per_node:
                self.hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
                self.tokenizer = AutoTokenizer.from_pretrained(self.args.hf_checkpoint, trust_remote_code=True)
            dist.barrier(group=get_gloo_group())

        self.train_parallel_config = {
            "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
        }
        dist.barrier(group=get_gloo_group())

        if args.offload_train:
            if (x := args.train_memory_margin_bytes) > 0:
                logger.info(f"Set torch_memory_saver.memory_margin_bytes to {x}")
                torch_memory_saver.memory_margin_bytes = x

        if role == "critic":
            self.args.load = self.args.critic_load
            self.args.save = self.args.critic_save
            self.args.lr = self.args.critic_lr
            self.args.lr_warmup_iters = self.args.critic_lr_warmup_iters

        (self.model, self.optimizer, self.opt_param_scheduler, loaded_rollout_id) = initialize_model_and_optimizer(
            args, role
        )

        start_rollout_id = loaded_rollout_id + 1

        if role == "critic":
            if self.args.offload_train:
                self.sleep()
            return start_rollout_id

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
            # Prefer HF config vocab_size (which may include model-native padding)
            # over tokenizer vocab_size (which may be smaller, e.g. GPT-OSS).
            hf_vocab = getattr(self.hf_config, "vocab_size", None)
            self.args.vocab_size = hf_vocab if hf_vocab is not None else self.tokenizer.vocab_size

        update_weight_cls = UpdateWeightFromTensor if self.args.colocate else UpdateWeightFromDistributed
        self.weight_updater = update_weight_cls(
            self.args,
            self.model,
            weights_getter=lambda: self.weights_backuper.get("actor"),
            model_name=type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
            quantization_config=getattr(self.hf_config, "quantization_config", None),
        )

        # empty cache after initialization
        clear_memory()

        if self.args.offload_train:
            # recover to actor in the end.
            self._switch_model("actor")
            self.sleep()

        self.rollout_engines = None

        self.rollout_data_postprocess = None
        if self.args.rollout_data_postprocess_path is not None:
            from slime.utils.misc import load_function

            self.rollout_data_postprocess = load_function(self.args.rollout_data_postprocess_path)

        self.prof.on_init_end()

        return start_rollout_id

    @timer
    def sleep(self) -> None:
        assert self.args.offload_train

        clear_memory(clear_host_memory=True)
        print_memory("before offload model")
        destroy_process_groups()

        torch_memory_saver.pause()

        print_memory("after offload model")

    @timer
    def wake_up(self) -> None:
        assert self.args.offload_train
        print_memory("before wake_up model")

        torch_memory_saver.resume()

        clear_memory()
        reload_process_groups()
        print_memory("after wake_up model")

    def _materialize_rollout_data(self, rollout_data: RolloutBatch) -> RolloutBatch:
        # TODO: this is ugly, move to somewhere else?
        # move tokens to GPU in advance
        rollout_data["tokens"] = [
            torch.tensor(t, dtype=torch.long, device=torch.cuda.current_device()) for t in rollout_data["tokens"]
        ]
        rollout_data["loss_masks"] = [
            torch.tensor(t, dtype=torch.int, device=torch.cuda.current_device()) for t in rollout_data["loss_masks"]
        ]
        if "multimodal_train_inputs" in rollout_data:
            # Move multimodal training tensors to GPU in advance
            rollout_data["multimodal_train_inputs"] = [
                (
                    {key: tensor.to(device=torch.cuda.current_device()) for key, tensor in mm_dict.items()}
                    if mm_dict is not None
                    else None
                )
                for mm_dict in rollout_data["multimodal_train_inputs"]
            ]

        if self.args.qkv_format == "bshd":
            # pad to reduce memory fragmentation and maybe make the computation faster
            pad_size = mpu.get_tensor_model_parallel_world_size() * self.args.data_pad_size_multiplier

            if self.args.use_dynamic_batch_size:
                # Micro-batches are an index schedule rather than contiguous windows,
                # so the whole rollout shares one padded length.
                max_seq_len = max(rollout_data["total_lengths"])
                max_seq_len = (max_seq_len + pad_size - 1) // pad_size * pad_size
                rollout_data["max_seq_lens"] = [max_seq_len] * len(rollout_data["tokens"])
            else:
                # Static micro-batches are contiguous, so sorting by length lets each
                # one be padded to its own longest sample instead of the rollout's.
                # Turn-level browser samples are heavily skewed -- a mean near 2k tokens
                # against a maximum an order of magnitude larger -- so padding everything
                # to the global maximum was throwing away most of the training compute.
                dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
                sort_samples_by_length(self.args, rollout_data, dp_size)

                token_budget = int(os.environ.get("SLIME_BSHD_TOKEN_BUDGET", "0") or 0)
                if token_budget > 0:
                    # Budget padded tokens instead of sample count, so short turns
                    # pack together and only the long tail runs one at a time.
                    indices, max_seq_lens, per_step = build_padded_micro_batches(
                        self.args, rollout_data, dp_size, pad_size, token_budget
                    )
                    rollout_data["max_seq_lens"] = max_seq_lens
                    rollout_data["micro_batch_indices"] = indices
                    rollout_data["num_microbatches_per_step"] = per_step
                else:
                    rollout_data["max_seq_lens"] = compute_micro_batch_max_seq_lens(self.args, rollout_data, pad_size)
                log_padding_efficiency(self.args, rollout_data)

        for key in ["rollout_log_probs", "teacher_log_probs"]:
            if key not in rollout_data:
                continue
            rollout_data[key] = [
                torch.tensor(
                    slice_log_prob_with_cp(
                        log_prob,
                        total_length,
                        response_length,
                        self.args.qkv_format,
                        rollout_data["max_seq_lens"][i] if self.args.qkv_format == "bshd" else None,
                    ),
                    device=torch.cuda.current_device(),
                    dtype=torch.float32,
                )
                for i, (log_prob, total_length, response_length) in enumerate(
                    zip(
                        rollout_data[key],
                        rollout_data["total_lengths"],
                        rollout_data["response_lengths"],
                        strict=False,
                    )
                )
            ]
        if "rollout_routed_experts" in rollout_data:
            rollout_data["rollout_routed_experts"] = [
                torch.from_numpy(r) for r in rollout_data["rollout_routed_experts"]
            ]
        return rollout_data

    def _get_rollout_data(self, rollout_data_ref: Box) -> RolloutBatch:
        # Fetch data through ray on CPU, not sure if this will be performance bottleneck.
        # Both first pp stage and the last pp stage will receive the data.
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        prefetched = None
        if getattr(self, "_rollout_prefetch", None) is not None:
            thread, result = self._rollout_prefetch
            self._rollout_prefetch = None
            thread.join()
            if result.get("key") == rollout_data_ref[dp_rank].inner.hex():
                prefetched = result["data"]
            else:
                logger.warning(f"rollout prefetch unused: {result.get('error', 'batch mismatch')}")
        rollout_data = process_rollout_data(
            self.args,
            rollout_data_ref,
            dp_rank,
            mpu.get_data_parallel_world_size(with_context_parallel=False),
            rollout_data=prefetched,
        )
        return self._materialize_rollout_data(rollout_data)

    def _start_rollout_prefetch(self, generate_ref) -> None:
        # Fetch this rank's shard of the next batch (~11 MB of pixels per turn, ~20 s per step)
        # while the current step trains instead of between steps. generate_ref is the pending
        # rollout_manager.generate(rollout_id + 1) issued by train.py under SLIME_STREAM_PREFETCH.
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        result = {}

        def fetch():
            try:
                refs = ray.get(generate_ref)
                result["data"] = materialize_lazy_images(self.args, ray.get(refs[dp_rank].inner))
                result["key"] = refs[dp_rank].inner.hex()
            except Exception as e:
                result["error"] = repr(e)

        thread = threading.Thread(target=fetch, name="rollout-prefetch", daemon=True)
        thread.start()
        self._rollout_prefetch = (thread, result)

    def _get_full_rollout_data(self, rollout_data_ref: list[Box]) -> RolloutBatch:
        # In the multi-epoch PPO path, every TP rank needs the same rollout view.
        # Only let TP-rank 0 fetch and merge the full rollout shards from Ray, then
        # share the merged CPU object with its TP peers to avoid redundant full-data merges.
        full_rollout_data = (
            _merge_split_rollout_data_refs(rollout_data_ref)
            if mpu.get_tensor_model_parallel_rank() == 0
            else None
        )
        return _share_object_with_tp_group(full_rollout_data)

    def _switch_model(self, target_tag: str) -> None:
        if target_tag not in self.weights_backuper.backup_tags:
            raise ValueError(f"Cannot switch to unknown model tag: {target_tag}")
        self.weights_backuper.restore(target_tag)
        self._active_model_tag = target_tag

    def fill_routing_replay(self, data_iterator, num_microbatches, rollout_data):
        if "rollout_routed_experts" not in rollout_data:
            raise ValueError(
                "rollout_routed_experts is required in rollout_data when use_rollout_routing_replay is set."
            )

        from megatron.core.transformer.transformer_block import get_num_layers_to_build
        from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

        from slime.utils.routing_replay import RoutingReplay

        for iterator in data_iterator:
            iterator.reset()

        tp_rank = mpu.get_tensor_model_parallel_rank()
        tp_size = mpu.get_tensor_model_parallel_world_size()

        def pad_func(experts, pad):
            _, num_layers, topk = experts.shape
            pad = (
                torch.arange(
                    pad * num_layers * topk,
                    device=experts.device,
                    dtype=experts.dtype,
                ).reshape((pad, num_layers, topk))
                % self.args.num_experts
            )
            return torch.cat([experts, pad], dim=0)

        for _ in range(sum(num_microbatches)):
            batch = data_iterator[0].get_next(["rollout_routed_experts", "tokens"])
            rollout_routed_experts = batch["rollout_routed_experts"]
            tokens = batch["tokens"]
            assert len(rollout_routed_experts) == len(tokens)
            for a, b in zip(rollout_routed_experts, tokens, strict=False):
                assert a.shape[0] == b.shape[0] - 1, f"{a.shape}, {b.shape}"

            # We need to pad the experts to the last token. We won't calculate loss on this token so this should be fine.
            # TODO: fuse this padding with the following slice_with_cp to reduce memory copy.
            rollout_routed_experts = [pad_func(r, 1) for r in rollout_routed_experts]
            # TODO: maybe extract a common process function for here and get_batch?
            rollout_routed_experts = [slice_with_cp(r, pad_func) for r in rollout_routed_experts]
            rollout_routed_experts = torch.cat(rollout_routed_experts, dim=0)
            pad_size = mpu.get_tensor_model_parallel_world_size() * self.args.data_pad_size_multiplier
            pad = (pad_size - rollout_routed_experts.size(0) % pad_size) % pad_size
            if pad != 0:
                rollout_routed_experts = pad_func(rollout_routed_experts, pad)

            if self.args.sequence_parallel:
                seqlen = rollout_routed_experts.size(0)
                assert seqlen % tp_size == 0
                start, end = seqlen // tp_size * tp_rank, seqlen // tp_size * (tp_rank + 1)
                rollout_routed_experts = rollout_routed_experts[start:end]

            routing_replay_offset = 0
            for vp_stage, model in enumerate(self.model):
                config = model.module.config
                num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)
                offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
                for layer_id in range(offset, offset + num_layers_to_build):
                    # skip dense layer
                    if isinstance(config.moe_layer_freq, int):
                        if layer_id % config.moe_layer_freq != 0:
                            continue
                    elif isinstance(config.moe_layer_freq, list):
                        assert len(config.moe_layer_freq) == config.num_layers
                        if config.moe_layer_freq[layer_id] == 0:
                            continue
                    layer_routed_experts = rollout_routed_experts[:, layer_id]
                    RoutingReplay.all_routing_replays[routing_replay_offset].record(layer_routed_experts)
                    routing_replay_offset += 1
            assert routing_replay_offset == len(RoutingReplay.all_routing_replays)

        del rollout_data["rollout_routed_experts"]

        for iterator in data_iterator:
            iterator.reset()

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

    def train(self, rollout_id: int, rollout_data_ref: Box, next_rollout_ref: Box | None = None) -> None:
        if self.args.debug_rollout_only:
            return

        if self.args.offload_train:
            self.wake_up()

        with timer("data_preprocess"):
            rollout_data = self._get_rollout_data(rollout_data_ref)
        if next_rollout_ref is not None:
            self._start_rollout_prefetch(next_rollout_ref.inner)

        if self.role == "critic":
            return self.train_critic(rollout_id, rollout_data)
        else:
            return self.train_actor(rollout_id, rollout_data)

    def train_critic(self, rollout_id: int, rollout_data: RolloutBatch) -> None:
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

        if rollout_id >= self.args.num_critic_only_steps and not self.args.critic_train_only:
            sync_actor_critic_data(self.args, rollout_data, self._actor_critic_groups)

        compute_advantages_and_returns(self.args, rollout_data)

        self.args.loss_type = "value_loss"
        train(
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            data_iterator,
            num_microbatches,
        )

    def train_actor(self, rollout_id: int, rollout_data: RolloutBatch) -> None:
        if self.args.ppo_epochs > 1:
            # Multi-epoch PPO path:
            # keep each rank's local rollout shard, then for each PPO epoch do
            # global shuffle/trim at the sample-id + seqlen level, build this
            # rank's local shard, and finally create a fresh data iterator.
            if not self.args.use_rollout_logprobs:
                raise ValueError("ppo_epochs > 1 requires --use-rollout-logprobs for stable old-policy reuse.")
            if self.args.use_routing_replay or self.args.use_rollout_routing_replay:
                raise NotImplementedError("ppo_epochs > 1 with global epoch shuffle does not support routing replay.")
            if self.args.use_critic:
                raise NotImplementedError("ppo_epochs > 1 with global epoch shuffle is currently actor-only.")

            dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
            dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            last_epoch_rollout_data = None

            with inverse_timer("train_wait"), timer("train"):
                if self.rollout_data_postprocess is not None:
                    self.rollout_data_postprocess(self.args)

                if self.args.use_routing_replay:
                    os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"

                for ppo_epoch_id in range(self.args.ppo_epochs):
                    line = (
                        f"[TrainMetrics] rollout={rollout_id + 1} "
                        f"ppo_epoch={ppo_epoch_id + 1} "
                        f"step=started role=actor status=ppo_epoch_started"
                    )
                    from slime.utils import logging_utils

                    if _should_append_train_progress_log():
                        logging_utils.append_progress_log(self.args, line)

                    epoch_rollout_data = _build_local_rollout_data_for_epoch_from_local_shard(
                        self.args,
                        rollout_data,
                        rollout_id,
                        ppo_epoch_id,
                        dp_rank,
                        dp_size,
                    )
                    epoch_rollout_data = self._materialize_rollout_data(epoch_rollout_data)

                    data_iterator, num_microbatches = get_data_iterator(self.args, self.model, epoch_rollout_data)

                    if self.args.compute_advantages_and_returns:
                        if "ref" in self.weights_backuper.backup_tags:
                            self._switch_model("ref")
                            epoch_rollout_data.update(
                                self.compute_log_prob(
                                    data_iterator,
                                    num_microbatches,
                                    store_prefix="ref_",
                                )
                            )

                        if "teacher" in self.weights_backuper.backup_tags:
                            self._switch_model("teacher")
                            epoch_rollout_data.update(
                                self.compute_log_prob(
                                    data_iterator,
                                    num_microbatches,
                                    store_prefix="teacher_",
                                )
                            )

                        self._switch_model("actor")
                        if self.args.get_mismatch_metrics:
                            epoch_rollout_data.update(
                                self.compute_log_prob(
                                    data_iterator,
                                    num_microbatches,
                                    store_prefix="",
                                )
                            )

                        compute_advantages_and_returns(self.args, epoch_rollout_data)

                        local_has_nonfinite, local_bad_paths = _rollout_data_has_nonfinite(epoch_rollout_data)
                        invalid_rollout = torch.tensor(
                            [1 if local_has_nonfinite else 0],
                            device=torch.cuda.current_device(),
                            dtype=torch.int32,
                        )
                        dist.all_reduce(invalid_rollout, op=dist.ReduceOp.MAX)
                        if invalid_rollout.item():
                            bad_indices = _extract_bad_sample_indices(local_bad_paths) if local_has_nonfinite else []
                            bad_samples = (
                                _summarize_bad_samples(epoch_rollout_data, bad_indices) if local_has_nonfinite else []
                            )
                            if local_has_nonfinite:
                                logger.warning(
                                    "Dropping rollout_id %s due to NaN/Inf in rollout_data on rank %s. bad_paths=%s bad_samples=%s",
                                    rollout_id,
                                    dist.get_rank(),
                                    local_bad_paths,
                                    bad_samples,
                                )
                            else:
                                logger.warning(
                                    "Dropping rollout_id %s because another rank detected NaN/Inf in rollout_data.",
                                    rollout_id,
                                )
                            train_dump_utils.save_debug_train_data(
                                self.args, rollout_id=rollout_id, rollout_data=epoch_rollout_data
                            )
                            skip_reason = "nan_or_inf_local" if local_has_nonfinite else "nan_or_inf_remote"
                            line = (
                                f"[TrainMetrics] rollout={rollout_id + 1} "
                                f"step=skipped role=actor status=train_skipped reason={skip_reason}"
                            )
                            if _should_append_train_progress_log():
                                logging_utils.append_progress_log(self.args, line)
                            self.weights_backuper.backup("actor")
                            return

                    if ppo_epoch_id == 0:
                        log_rollout_data(
                            rollout_id,
                            self.args,
                            epoch_rollout_data,
                        )

                    with timer("actor_train"):
                        train(
                            rollout_id,
                            self.model,
                            self.optimizer,
                            self.opt_param_scheduler,
                            data_iterator,
                            num_microbatches,
                            ppo_epoch_id=ppo_epoch_id,
                        )

                    last_epoch_rollout_data = epoch_rollout_data

                self.prof.step(rollout_id=rollout_id)

            if last_epoch_rollout_data is not None:
                train_dump_utils.save_debug_train_data(
                    self.args, rollout_id=rollout_id, rollout_data=last_epoch_rollout_data
                )

            self.weights_backuper.backup("actor")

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
            return

        # Single-epoch PPO path (ppo_epochs == 1):
        # use the original local-DP rollout shard directly and follow the existing
        # local iterator / training flow without global shuffle or repartition.
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)

        if self.args.use_rollout_routing_replay:
            self.fill_routing_replay(data_iterator, num_microbatches, rollout_data)

        with inverse_timer("train_wait"), timer("train"):
            if self.args.compute_advantages_and_returns:
                if "ref" in self.weights_backuper.backup_tags:
                    if self.args.use_routing_replay:
                        os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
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
                    if self.args.use_routing_replay:
                        os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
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
                    if self.args.use_routing_replay:
                        if self.args.use_rollout_routing_replay:
                            os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
                        else:
                            os.environ["ROUTING_REPLAY_STAGE"] = "record"
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            store_prefix="",
                        )
                    )
                    if self.args.use_rollout_routing_replay:
                        RoutingReplay.clear_all_forward()

                if self.args.use_critic:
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

                local_has_nonfinite, local_bad_paths = _rollout_data_has_nonfinite(rollout_data)
                invalid_rollout = torch.tensor(
                    [1 if local_has_nonfinite else 0],
                    device=torch.cuda.current_device(),
                    dtype=torch.int32,
                )
                dist.all_reduce(invalid_rollout, op=dist.ReduceOp.MAX)
                if invalid_rollout.item():
                    bad_indices = _extract_bad_sample_indices(local_bad_paths) if local_has_nonfinite else []
                    bad_samples = _summarize_bad_samples(rollout_data, bad_indices) if local_has_nonfinite else []
                    if local_has_nonfinite:
                        logger.warning(
                            "Dropping rollout_id %s due to NaN/Inf in rollout_data on rank %s. bad_paths=%s bad_samples=%s",
                            rollout_id,
                            dist.get_rank(),
                            local_bad_paths,
                            bad_samples,
                        )
                    else:
                        logger.warning(
                            "Dropping rollout_id %s because another rank detected NaN/Inf in rollout_data.",
                            rollout_id,
                        )
                    train_dump_utils.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)
                    skip_reason = "nan_or_inf_local" if local_has_nonfinite else "nan_or_inf_remote"
                    line = (
                        f"[TrainMetrics] rollout={rollout_id + 1} "
                        f"step=skipped role=actor status=train_skipped reason={skip_reason}"
                    )
                    from slime.utils import logging_utils

                    if _should_append_train_progress_log():
                        logging_utils.append_progress_log(self.args, line)
                    if self.args.use_routing_replay:
                        RoutingReplay.clear_all()
                    self.weights_backuper.backup("actor")
                    return

            if self.rollout_data_postprocess is not None:
                self.rollout_data_postprocess(self.args)

            log_rollout_data(
                rollout_id,
                self.args,
                rollout_data,
            )

            # Train.
            # For ppo_epochs == 1 we keep the original local-DP path and run one
            # actor update directly on the local shard without any reshuffle.
            if self.args.use_routing_replay:
                os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
            line = (
                f"[TrainMetrics] rollout={rollout_id + 1} "
                f"ppo_epoch=1 "
                f"step=started role=actor status=ppo_epoch_started"
            )
            from slime.utils import logging_utils

            if _should_append_train_progress_log():
                logging_utils.append_progress_log(self.args, line)

            with timer("actor_train"):
                train(
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                    ppo_epoch_id=0,
                )

            self.prof.step(rollout_id=rollout_id)

        train_dump_utils.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)

        if self.args.use_routing_replay:
            RoutingReplay.clear_all()

        # update the cpu actor weight to the latest model
        self.weights_backuper.backup("actor")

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

        # torch dist may trigger nccl communication during saving.
        if self.args.offload_train:
            reload_process_groups()

        if self.args.async_save:
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)

        save(rollout_id, self.model, self.optimizer, self.opt_param_scheduler)

        if force_sync and self.args.async_save:
            maybe_finalize_async_save(blocking=True)

        # SLIME_SAVE_HF_INTERVAL=N exports HuggingFace weights only every N completed steps
        # (must be a multiple of --save-interval); unset = at every Megatron save.
        hf_every = int(os.environ.get("SLIME_SAVE_HF_INTERVAL", "0") or 0)
        if (
            self.args.save_hf is not None
            and self.role == "actor"
            and (hf_every <= 0 or (rollout_id + 1) % hf_every == 0)
        ):
            from slime.backends.megatron_utils.model import save_hf_model

            save_hf_model(self.args, rollout_id, self.model)

        if self.args.offload_train:
            destroy_process_groups()

    @timer
    def update_weights(self) -> None:
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return

        if self.args.use_fault_tolerance:
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.recover_updatable_engines.remote())
            dist.barrier(group=get_gloo_group())

        rollout_engines, rollout_engine_lock, num_new_engines, engine_gpu_counts, engine_gpu_offsets = ray.get(
            self.rollout_manager.get_updatable_engines_and_lock.remote()
        )

        if self.args.offload_train:
            reload_process_groups()

        if num_new_engines > 0:
            self.weight_updater.connect_rollout_engines(
                rollout_engines,
                rollout_engine_lock,
                engine_gpu_counts=engine_gpu_counts,
                engine_gpu_offsets=engine_gpu_offsets,
            )
            dist.barrier(group=get_gloo_group())
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.clear_updatable_num_new_engines.remote())

        with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
            print_memory("before update_weights")
            self.weight_updater.update_weights()
            print_memory("after update_weights")

            if self.args.ci_test and len(rollout_engines) > 0:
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

        if self.args.offload_train:
            destroy_process_groups()

    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        old_args = self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune
        self.args.load = path
        self.args.no_load_optim = True
        self.args.no_load_rng = True
        self.args.finetune = True

        old_ckpt_step = None
        if model_tag == "ref" and self.args.ref_ckpt_step is not None:
            old_ckpt_step = self.args.ckpt_step
            self.args.ckpt_step = self.args.ref_ckpt_step
        elif model_tag == "teacher" and self.args.opd_teacher_ckpt_step is not None:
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

        if old_ckpt_step is not None:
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
