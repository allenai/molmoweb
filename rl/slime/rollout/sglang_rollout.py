import asyncio
import copy
import inspect
import json
import logging
import os
import time
import uuid
from argparse import Namespace
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import numpy as np
import pybase64
import sglang_router
from packaging.version import parse
from tqdm import tqdm

from slime.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from slime.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter
from slime.utils.async_utils import run
from slime.utils.data import Dataset
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.http_utils import get, post
from slime.utils.logging_utils import append_progress_log
from slime.utils.misc import SingletonMeta, load_function
from slime.utils.processing_utils import (
    build_processor_kwargs,
    encode_image_for_rollout_engine,
    load_processor,
    load_tokenizer,
)
from slime.utils.types import Sample

from .rm_hub import async_rm, batched_async_rm

__all__ = ["generate_rollout", "get_model_url"]

logger = logging.getLogger(__name__)


def get_model_url(args: Namespace, model_name: str, endpoint: str = "/generate") -> str:
    """Return the router URL for a named model.

    Use this in custom rollout functions to route requests to a specific
    model when multiple models are deployed via ``--sglang-config``::

        url = get_model_url(args, "ref", "/generate")
        resp = await post(url, json=payload)

    Falls back to the default router if *model_name* is not found or
    ``sglang_model_routers`` is not set.
    """
    routers = getattr(args, "sglang_model_routers", None)
    if routers and model_name in routers:
        ip, port = routers[model_name]
        return f"http://{ip}:{port}{endpoint}"
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}{endpoint}"


class GenerateState(metaclass=SingletonMeta):
    """
    The global state for the generation process.
    """

    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        self.args = args
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        self.semaphore = asyncio.Semaphore(
            args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        )
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=args.rollout_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )

        if getattr(args, "sglang_enable_deterministic_inference", False):
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * (args.sglang_dp_size or 1)
        self.dp_rank = 0

        self.reset()

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    # submit a group of samples as a single task.
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


def _safe_cancel_pending_task(task: asyncio.Task[Any]) -> bool:
    """Best-effort task cancellation that tolerates uvloop transport races."""
    try:
        return task.cancel()
    except RuntimeError as exc:
        logger.warning("Ignoring task cancellation failure during abort: %s", exc)
        return False


async def generate(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    """Generate using traditional SGLang router with token-based workflow"""
    if args.ci_test:
        assert isinstance(sample.prompt, str)

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    assert (
        sample.status == Sample.Status.PENDING or sample.status == Sample.Status.ABORTED
    ), f"Sample status is {sample.status}"

    if state.processor and sample.multimodal_inputs and any(v is not None for v in sample.multimodal_inputs.values()):
        processor_kwargs = build_processor_kwargs(sample.multimodal_inputs)
        processor_output = state.processor(text=sample.prompt, **processor_kwargs)
        prompt_ids = processor_output["input_ids"][0]
        sample.multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        prompt_ids = state.tokenizer.encode(sample.prompt, add_special_tokens=False)

    if len(sample.response) > 0:
        sampling_params["max_new_tokens"] -= len(sample.tokens) - len(prompt_ids)

    assert (
        sampling_params["max_new_tokens"] >= 0
    ), f"max_new_tokens: {sampling_params['max_new_tokens']} should not be less than 0"
    if sampling_params["max_new_tokens"] == 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    # Prepare payload for sglang server
    payload = {
        "sampling_params": sampling_params,
        "return_logprob": True,
    }

    if args.use_rollout_routing_replay:
        payload["return_routed_experts"] = True

    if sample.multimodal_inputs and sample.multimodal_inputs["images"]:
        image_data = sample.multimodal_inputs["images"]
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

    # Use existing tokens for multi-turn or tokenize the new prompt
    if len(sample.response) > 0:
        payload["input_ids"] = sample.tokens
    else:
        payload["input_ids"] = prompt_ids
        if not sample.tokens:  # Initialize sample.tokens for the first turn
            sample.tokens = prompt_ids

    # Use session_id for consistent hashing routing if router uses consistent_hashing policy
    headers = None
    if getattr(args, "router_policy", None) == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    output = await post(url, payload, headers=headers)

    if args.use_slime_router and "RadixTreeMiddleware" in args.slime_router_middleware_paths:
        from slime.router.middleware_hub.radix_tree_middleware import postprocess_sample_with_radix_tree

        sample = await postprocess_sample_with_radix_tree(args, sample, output)
    else:
        if "output_token_logprobs" in output["meta_info"]:
            new_response_tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
            new_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
        else:
            new_response_tokens, new_response_log_probs = [], []

        # Update sample with tokens directly - avoiding re-tokenization
        sample.tokens = sample.tokens + new_response_tokens
        sample.response_length += len(new_response_tokens)
        sample.response += output["text"]

        # When partial rollout and masking off policy is enabled, update the loss mask
        if sample.loss_mask is not None:
            assert args.partial_rollout and args.mask_offpolicy_in_partial_rollout
            sample.loss_mask += [1] * len(new_response_tokens)

        if sample.rollout_log_probs is None:
            sample.rollout_log_probs = []
        sample.rollout_log_probs += new_response_log_probs

    if "routed_experts" in output["meta_info"]:
        sample.rollout_routed_experts = np.frombuffer(
            pybase64.b64decode(output["meta_info"]["routed_experts"].encode("ascii")),
            dtype=np.int32,
        ).reshape(
            len(sample.tokens) - 1,
            args.num_layers,
            args.moe_router_topk,
        )

    sample.update_from_meta_info(args, output["meta_info"])

    return sample


async def generate_and_rm(
    args: Namespace,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    # mask previous off-policy generation for partial rollout
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and sample.response_length > 0:
        sample.loss_mask = [0] * sample.response_length

    # For samples with existing response, check if they're complete
    if sample.status == Sample.Status.COMPLETED or sample.status == Sample.Status.TRUNCATED:
        assert sample.response is not None
        if not args.group_rm:
            assert sample.reward is not None
        return sample

    state = GenerateState(args)

    # generate
    async with state.semaphore:
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            return sample

        with state.dp_rank_context() as _:
            # Check sample.generate_function_path for per-sample custom_generate_function_path (e.g., from eval dataset config)
            custom_func_path = getattr(sample, "generate_function_path", None) or args.custom_generate_function_path

            if custom_func_path is not None:
                custom_generate_func = load_function(custom_func_path)
                # if signature has evaluation, pass evaluation
                if "evaluation" in inspect.signature(custom_generate_func).parameters:
                    sample = await custom_generate_func(args, sample, sampling_params, evaluation=evaluation)
                else:
                    sample = await custom_generate_func(args, sample, sampling_params)
            else:
                sample = await generate(args, sample, sampling_params)

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    # multi samples
    if isinstance(sample, list):
        samples = sample
        if any([sample.status == Sample.Status.ABORTED for sample in samples]):
            return samples

        # for multi agent system, the reward of some sample is calculated during generation.
        samples_need_reward = [sample for sample in samples if sample.reward is None]
        rewards = await batched_async_rm(args, samples_need_reward)
        for sample, reward in zip(samples_need_reward, rewards, strict=False):
            sample.reward = reward
        if samples and samples[-1].metadata is not None:
            samples[-1].metadata["reward_done_ts"] = time.time()
        return samples
    else:
        if sample.status == Sample.Status.ABORTED:
            return sample
        # for multi-turn environment, a reward could be assigned to the agent.
        if sample.reward is None:
            sample.reward = await async_rm(args, sample)

    return sample


async def _gather_first_k(tasks: list[asyncio.Task], k: int) -> list:
    """Return the results of the first ``k`` attempts to finish (generation + reward) and cancel
    the rest. Cancelled attempts are dropped entirely, so they never reach the trainer; their
    ``finally`` blocks close the browser session, which we give a bounded time to run.

    SLIME_GROUP_KEEP_FIRST=k with n_samples_per_prompt=n > k enables this (e.g. 16 of 20)."""
    pending = set(tasks)
    finished = []
    while pending and len(finished) < k:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        # keep task order among the ones that finished together
        finished.extend(t for t in tasks if t in done)
    for t in pending:
        t.cancel()
    if pending:
        cleanup_secs = float(os.environ.get("SLIME_GROUP_CANCEL_CLEANUP_SECS", "60"))
        _, stuck = await asyncio.wait(pending, timeout=cleanup_secs)
        if stuck:
            logger.warning("keep-first-%d: %d cancelled attempts still cleaning up after %.0fs", k, len(stuck), cleanup_secs)
    # several can finish in the same instant as the k-th; keep the group at exactly k
    return [t.result() for t in finished[:k]]


async def generate_and_rm_group(
    args: Namespace, group: list[Sample], sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    state = GenerateState(args)

    if state.aborted:
        return group

    # Generate a unique session_id for each sample in the group
    for sample in group:
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())

    tasks = []
    for idx, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            seed = state.group_sampling_seeds[idx]
            current_sampling_params["sampling_seed"] = seed
        tasks.append(
            asyncio.create_task(generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation))
        )

    keep_first = int(os.environ.get("SLIME_GROUP_KEEP_FIRST", "0") or 0)
    if not evaluation and 0 < keep_first < len(tasks):
        group = await _gather_first_k(tasks, keep_first)
    else:
        group = await asyncio.gather(*tasks)

    # for the rm that need the whole group, we will do the rm here
    if not state.aborted and args.group_rm:
        rewards = await batched_async_rm(args, group)
        for sample, reward in zip(group, rewards, strict=False):
            sample.reward = reward

    return group


async def abort(args: Namespace, rollout_id: int) -> list[list[Sample]]:
    aborted_samples = []

    state = GenerateState(args)
    assert not state.aborted
    state.aborted = True
    append_progress_log(
        args,
        f"[GenerateAbort] rollout={rollout_id + 1}/{getattr(args, 'num_rollout', 0)} event=start pending_tasks={len(state.pendings)}",
    )

    # Force-cancel any local pending tasks. Browser rollouts can be stuck in
    # env cleanup or non-SGLang awaits, so remote abort_request alone is not
    # sufficient to unblock the rollout. Do this before remote abort network
    # calls so a stuck worker endpoint cannot block local cleanup.
    pending_snapshot = list(state.pendings)
    for task in pending_snapshot:
        _safe_cancel_pending_task(task)

    abort_wait_timeout = getattr(args, "rollout_abort_wait_timeout_secs", None)
    if abort_wait_timeout is None:
        abort_wait_timeout = os.environ.get("SLIME_ROLLOUT_ABORT_WAIT_TIMEOUT_SECS", 30)
    abort_wait_timeout = float(abort_wait_timeout or 30)

    abort_request_timeout = getattr(args, "rollout_abort_request_timeout_secs", None)
    if abort_request_timeout is None:
        abort_request_timeout = os.environ.get("SLIME_ROLLOUT_ABORT_REQUEST_TIMEOUT_SECS", 10)
    abort_request_timeout = float(abort_request_timeout or 10)

    async def _get_abort_worker_urls() -> list[str]:
        if parse(sglang_router.__version__) <= parse("0.2.1") or args.use_slime_router:
            response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/list_workers")
            return response["urls"]
        response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
        return [worker["url"] for worker in response["workers"]]

    urls: list[str] = []
    try:
        urls = await asyncio.wait_for(_get_abort_worker_urls(), timeout=abort_request_timeout)
    except Exception as exc:
        logger.warning(
            "Failed to fetch SGLang worker urls during abort within %ss: %s",
            abort_request_timeout,
            exc,
        )
        append_progress_log(
            args,
            f"[GenerateAbort] rollout={rollout_id + 1}/{getattr(args, 'num_rollout', 0)} event=remote_abort_skipped error={type(exc).__name__}:{exc}",
        )

    async def _abort_worker(url: str) -> Any:
        return await asyncio.wait_for(
            post(f"{url}/abort_request", {"abort_all": True}, max_retries=1),
            timeout=abort_request_timeout,
        )

    if urls:
        logger.info(f"Abort request for {urls}")
        abort_tasks = [_abort_worker(url) for url in urls]
        abort_results = await asyncio.gather(*abort_tasks, return_exceptions=True)
        failed_abort_count = sum(isinstance(result, Exception) for result in abort_results)
        for url, result in zip(urls, abort_results, strict=False):
            if isinstance(result, Exception):
                logger.warning(f"Failed to abort worker at {url}: {result}")
        append_progress_log(
            args,
            f"[GenerateAbort] rollout={rollout_id + 1}/{getattr(args, 'num_rollout', 0)} event=remote_abort_done workers={len(urls)} failed_workers={failed_abort_count} request_timeout_secs={abort_request_timeout}",
        )

    # make sure all the pending tasks are finished, but do not wait forever
    count = 0
    while state.pendings:
        done, pending = await asyncio.wait(
            state.pendings,
            timeout=abort_wait_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            logger.warning(
                "Abort timed out after %ss with %d pending rollout task(s); dropping unfinished tasks.",
                abort_wait_timeout,
                len(pending),
            )
            append_progress_log(
                args,
                f"[GenerateAbort] rollout={rollout_id + 1}/{getattr(args, 'num_rollout', 0)} event=timeout pending_tasks={len(pending)} wait_timeout_secs={abort_wait_timeout}",
            )
            for task in pending:
                _safe_cancel_pending_task(task)
            state.pendings = set()
            break

        state.pendings = pending

        if not args.partial_rollout:
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for task in done:
            if task.cancelled():
                continue
            try:
                group = task.result()
            except asyncio.CancelledError:
                continue
            except Exception as exc:
                logger.warning(f"Abort cleanup: pending task finished with exception: {exc}")
                continue
            for sample in group:
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    if args.partial_rollout:
        logger.info(f"Collected {count} partial samples into the data buffer")

    append_progress_log(
        args,
        f"[GenerateAbort] rollout={rollout_id + 1}/{getattr(args, 'num_rollout', 0)} event=done aborted_groups={len(aborted_samples)} pending_tasks={len(state.pendings)}",
    )
    return aborted_samples


def _dump_wave_trajectories(args, rollout_id, all_groups, kept_groups, rollout_start_ts) -> dict[str, float]:
    """Per-trajectory records for every group the wave ran (pre-filter), appended to
    <save>/rollout_trajectories.jsonl, plus group-outcome counts for W&B. Browser
    episodes are lists of turn samples; the last turn carries the trajectory
    metadata written by the custom generate function."""

    def _last(traj):
        return traj[-1] if isinstance(traj, list) else traj

    kept = {_last(g[0]).group_index for g in kept_groups}
    counts = {"all_zero": 0, "all_success": 0, "mixed": 0, "all_failed": 0}
    n_traj = n_failed = n_timeout = 0
    for group in all_groups:
        rewards = []
        for traj in group:
            last = _last(traj)
            md = last.metadata or {}
            reward = last.get_reward_value(args) if last.reward is not None else None
            reason = str(md.get("terminate_reason", ""))
            n_traj += 1
            n_failed += reward is None
            n_timeout += "rollout_task_timeout" in reason
            if reward is not None:
                rewards.append(reward)
            rec = {
                "rollout_id": rollout_id,
                "group_index": last.group_index,
                "sample_index": last.index,
                "task_id": md.get("task_id"),
                "start_offset_secs": (md["traj_start_ts"] - rollout_start_ts) if "traj_start_ts" in md else None,
                "end_offset_secs": (md["traj_end_ts"] - rollout_start_ts) if "traj_end_ts" in md else None,
                # submit (pool hands the group out) -> start (browser slot acquired) -> env_ready
                # -> end (browsing done) -> reward_done (judge returned) -> ready (group complete)
                "submit_offset_secs": (md["stream_submit_ts"] - rollout_start_ts) if "stream_submit_ts" in md else None,
                "env_ready_offset_secs": (md["env_ready_ts"] - rollout_start_ts) if "env_ready_ts" in md else None,
                "reward_done_offset_secs": (md["reward_done_ts"] - rollout_start_ts) if "reward_done_ts" in md else None,
                "group_ready_offset_secs": (md["stream_ready_ts"] - rollout_start_ts) if "stream_ready_ts" in md else None,
                "traj_wall_secs": md.get("traj_wall_secs"),
                "env_setup_secs": md.get("env_setup_secs"),
                "num_turns": md.get("num_turns_in_trajectory", len(traj) if isinstance(traj, list) else 1),
                "status": str(last.status.name if hasattr(last.status, "name") else last.status),
                "terminate_reason": reason,
                "reward": reward,
                "group_kept": last.group_index in kept,
                "weight_version": md.get("weight_version"),
                "submit_weight_version": md.get("submit_weight_version"),
            }
            append_progress_log(args, json.dumps(rec), filename="rollout_trajectories.jsonl")
        if not rewards:
            counts["all_failed"] += 1
        elif all(r == 0 for r in rewards):
            counts["all_zero"] += 1
        elif all(r == 1 for r in rewards):
            counts["all_success"] += 1
        else:
            counts["mixed"] += 1
    logger.info(
        "rollout %d wave: %d trajectories, %d failed (%d timeouts); groups all_zero=%d all_success=%d mixed=%d all_failed=%d",
        rollout_id, n_traj, n_failed, n_timeout,
        counts["all_zero"], counts["all_success"], counts["mixed"], counts["all_failed"],
    )
    out = {f"rollout/wave/groups_{k}": v for k, v in counts.items()}
    out["rollout/wave/num_trajectories"] = n_traj
    out["rollout/wave/num_failed"] = n_failed
    out["rollout/wave/num_timeout"] = n_timeout
    return out


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]]
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """
    assert args.rollout_global_dataset

    state = GenerateState(args)

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    data = []
    all_data = []
    do_print = True
    rollout_start = time.monotonic()
    rollout_start_ts = time.time()
    last_progress_log = rollout_start
    pbar = tqdm(total=target_data_size, desc="Rollout generation")

    def log_progress(event: str) -> None:
        elapsed = time.monotonic() - rollout_start
        pending_groups = len(state.pendings)
        accepted_groups = len(data)
        accepted_samples = sum(len(group) for group in data)
        completed_groups = len(all_data)
        total_rollouts = getattr(args, "num_rollout", 0)
        logger.info(
            "[RolloutProgress] event=%s rollout_id=%s accepted_groups=%d/%d completed_groups=%d pending_groups=%d remaining_batch_size=%d samples=%d elapsed_secs=%.1f",
            event,
            rollout_id,
            accepted_groups,
            target_data_size,
            completed_groups,
            pending_groups,
            state.remaining_batch_size,
            accepted_samples,
            elapsed,
        )
        if total_rollouts:
            line = (
                f"[GenerateProgress] rollout={rollout_id + 1}/{total_rollouts} "
                f"event={event} groups={accepted_groups}/{target_data_size} "
                f"completed_groups={completed_groups} pending_groups={pending_groups} elapsed_secs={elapsed:.1f}"
            )
        else:
            line = (
                f"[GenerateProgress] rollout_id={rollout_id} event={event} "
                f"groups={accepted_groups}/{target_data_size} completed_groups={completed_groups} "
                f"pending_groups={pending_groups} elapsed_secs={elapsed:.1f}"
            )
        logger.info(line)
        append_progress_log(args, line)

    single_wave = getattr(args, "rollout_single_wave", False)
    submitted_wave = False
    while len(data) < target_data_size:
        while state.remaining_batch_size < target_data_size and not (single_wave and submitted_wave):
            # get samples from the buffer and submit the generation requests.
            samples = data_source(args.over_sampling_batch_size)
            state.submit_generate_tasks(samples)
            submitted_wave = True
            now = time.monotonic()
            if now - last_progress_log >= 10:
                log_progress("submit")
                last_progress_log = now

        if single_wave and not state.pendings:
            logger.info(
                "rollout-single-wave: %d/%d groups survived the dynamic sampling filter; not resubmitting",
                len(data),
                target_data_size,
            )
            break

        # wait for the generation to finish
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            group: list[Sample] = task.result()

            if do_print:
                sample = group[0][0] if isinstance(group[0], list) else group[0]
                logger.info(
                    f"First rollout sample: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
                )
                do_print = False

            assert len(group) == args.n_samples_per_prompt
            all_data.append(group)
            dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
            if not dynamic_filter_output.keep:
                metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                state.remaining_batch_size -= 1
                continue

            filtered_group = dynamic_filter_output.samples if dynamic_filter_output.samples is not None else group
            if len(filtered_group) == 0:
                metric_gatherer.on_dynamic_filter_drop(reason="empty_group_after_filter")
                state.remaining_batch_size -= 1
                continue

            # add the samples to the data
            # NOTE: here we have not stored all the unused samples back to the data buffer.
            if len(data) < target_data_size:
                data.append(filtered_group)
                pbar.update(1)

        now = time.monotonic()
        if now - last_progress_log >= 10 or len(data) == target_data_size:
            log_progress("collect")
            last_progress_log = now

    pbar.close()
    log_progress("done")
    sample = data[-1][0][0] if isinstance(data[-1][0], list) else data[-1][0]
    logger.info(
        f"Finish rollout: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
    )

    # there are still some unfinished requests, abort them
    aborted_samples = await abort(args, rollout_id)

    if single_wave:
        assert 0 < len(data) <= args.rollout_batch_size, f"Got {len(data)} groups, expected 1..{args.rollout_batch_size}"
    else:
        assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    all_samples = sorted(
        all_data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
    )
    wave_metrics = _dump_wave_trajectories(args, rollout_id, all_samples, data, rollout_start_ts)

    # reset the global state to prevent effects on the next rollout or eval.
    state.reset()
    if args.rollout_sample_filter_path is not None:
        filter_func = load_function(args.rollout_sample_filter_path)
        filter_func(args, data)

    # There can be circumstances where users want to process all samples including filtered ones.
    if args.rollout_all_samples_process_path is not None:
        process_func = load_function(args.rollout_all_samples_process_path)
        process_func(args, all_samples, data_source)

    has_update_from_rollout = hasattr(data_source, "update_from_rollout")
    append_progress_log(
        args,
        "[AdaptiveQuerySamplingDebug] "
        f"rollout={rollout_id + 1} "
        f"data_source_type={type(data_source).__module__}.{type(data_source).__name__} "
        f"has_update_from_rollout={int(has_update_from_rollout)}",
    )

    if has_update_from_rollout:
        append_progress_log(
            args,
            f"[AdaptiveQuerySampling] rollout={rollout_id + 1} event=update_from_rollout_start groups={len(all_samples)}",
        )
        try:
            data_source.update_from_rollout(all_samples, rollout_id=rollout_id)
        except Exception as exc:
            append_progress_log(
                args,
                f"[AdaptiveQuerySampling] rollout={rollout_id + 1} event=update_from_rollout_error error={type(exc).__name__}:{exc}",
            )
            raise
        else:
            append_progress_log(
                args,
                f"[AdaptiveQuerySampling] rollout={rollout_id + 1} event=update_from_rollout_done groups={len(all_samples)}",
            )
            if hasattr(data_source, "get_adaptive_query_rollout_metrics"):
                adaptive_metrics = data_source.get_adaptive_query_rollout_metrics()
                append_progress_log(
                    args,
                    "[AdaptiveQuerySampling] "
                    f"rollout={rollout_id + 1} "
                    f"enabled={int(adaptive_metrics.get('rollout/adaptive_query_sampling/enabled', 0.0))} "
                    f"active={int(adaptive_metrics.get('rollout/adaptive_query_sampling/active', 0.0))} "
                    f"updated={int(adaptive_metrics.get('rollout/adaptive_query_sampling/status_updated', 0.0))} "
                    f"tracked_queries={int(adaptive_metrics.get('rollout/adaptive_query_sampling/tracked_queries', 0.0))} "
                    f"updated_queries={int(adaptive_metrics.get('rollout/adaptive_query_sampling/updated_queries', 0.0))} "
                    f"select_step={int(adaptive_metrics.get('rollout/adaptive_query_sampling/select_step', 0.0))}",
                )
    metrics = metric_gatherer.collect()
    metrics.update(wave_metrics)
    if hasattr(data_source, "get_adaptive_query_rollout_metrics"):
        metrics.update(data_source.get_adaptive_query_rollout_metrics())

    return RolloutFnTrainOutput(samples=data, metrics=metrics), aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[dict[str, dict[str, list[Any]]], list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    coros = []
    for dataset_cfg in getattr(args, "eval_datasets", []) or []:
        coros.append(eval_rollout_single_dataset(args, rollout_id, dataset_cfg))
    results_list = await asyncio.gather(*coros)
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, list[Any]]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    cache_key = dataset_cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template)
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=args.rollout_skip_special_tokens,
        no_stop_trim=True,
        spaces_between_special_tokens=False,
    )

    tasks = []
    # do multiple samples for eval prompts
    sample_index = 0
    for _i, prompt_sample in enumerate(dataset.samples):
        for j in range(dataset_cfg.n_samples_per_eval_prompt):
            # use the same prompt for multiple samples
            sample = copy.deepcopy(prompt_sample)
            sample.index = sample_index
            sample_index += 1
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            sampling_params = base_sampling_params
            if getattr(args, "sglang_enable_deterministic_inference", False):
                sampling_params = base_sampling_params.copy()
                sampling_params["sampling_seed"] = args.rollout_seed + j
            tasks.append(
                asyncio.create_task(
                    generate_and_rm(
                        args,
                        sample,
                        sampling_params=sampling_params,
                        evaluation=True,
                    )
                )
            )

    data = []
    do_print = True
    pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}", disable=not do_print)
    for coro in asyncio.as_completed(tasks):
        sample = await coro

        if isinstance(sample, list):
            data.extend(sample)
            if do_print and sample:
                s = sample[-1]
                logger.info(
                    "eval_rollout_single_dataset example data: "
                    f"{[str(s.prompt) + s.response]} "
                    f"reward={s.reward}"
                )
                do_print = False
        else:
            if do_print:
                logger.info(
                    "eval_rollout_single_dataset example data: "
                    f"{[str(sample.prompt) + sample.response]} "
                    f"reward={sample.reward}"
                )
                do_print = False

            data.append(sample)
        pbar.update(1)
    pbar.close()

    data.sort(key=lambda sample: sample.index)

    reward_key = args.eval_reward_key or args.reward_key
    return {
        dataset_cfg.name: {
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to get and store samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        RolloutFnTrainOutput | RolloutFnEvalOutput: the output of the rollout
    """
    assert args.rollout_global_dataset
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_source.get_samples))
    data_source.add_samples(aborted_samples)
    return output
