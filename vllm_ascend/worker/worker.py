#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
# Adapted from vllm-project/vllm/vllm/worker/gpu_worker.py
#

import copy
import faulthandler
import gc
import time
from functools import wraps
from types import NoneType

import torch
import torch.nn as nn
import torch_npu
import vllm.envs as envs_vllm
from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
from torch_npu.profiler import dynamic_profile as dp
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
from vllm.distributed.ec_transfer import ensure_ec_transfer_initialized
from vllm.distributed.kv_transfer import ensure_kv_transfer_initialized, get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.parallel_state import Handle, get_dcp_group, get_ep_group, get_pp_group, get_tp_group
from vllm.logger import logger
from vllm.lora.request import LoRARequest
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot, memory_profiling
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.worker.workspace import init_workspace_manager

import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.batch_invariant import init_batch_invariance
from vllm_ascend.cpu_binding import bind_cpus
from vllm_ascend.device_allocator.camem import CaMemAllocator
from vllm_ascend.distributed.parallel_state import init_ascend_model_parallel
from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
    INDEX_TOPK,
    RESIDENT_COUNT_CACHELINE_INTS,
)
from vllm_ascend.serving_perf import (
    cold_perf_detailed_enabled,
    cold_perf_enabled,
    forget_cold_perf_request,
    is_cold_perf_request,
    log_cold_perf_event,
    log_cold_perf_process_event,
    mark_cold_perf_connector_requests,
    mark_cold_perf_requests,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import (
    AscendDeviceType,
    check_ascend_device_type,
    enable_custom_op,
    enable_sp,
    get_ascend_device_type,
    register_ascend_customop,
    staged_sfa_graph_configured,
)
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

torch._dynamo.trace_rules.clear_lru_cache()  # noqa: E402
from torch._dynamo.variables import TorchInGraphFunctionVariable  # noqa: E402
from vllm.utils.torch_utils import set_random_seed  # noqa: E402

torch_non_c_binding_in_graph_functions_npu = dict.fromkeys(
    ["torch.npu.current_stream"],
    TorchInGraphFunctionVariable,
)  # noqa: E402
torch_non_c_binding_in_graph_functions_npu["torch.npu.stream"] = TorchInGraphFunctionVariable  # noqa: E402
torch._dynamo.trace_rules.torch_name_rule_map.append(torch_non_c_binding_in_graph_functions_npu)  # noqa: E402

_STAGED_SFA_GRAPH_MEMORY_MARGIN_BYTES = 64 << 20
_STAGED_SFA_GRAPH_MEMORY_MARGIN_RATIO = 1.1
# Distinct supervisor-visible status for an unsafe armed RemoteFill DMA.
# Deployment policy must restart the paired P+D serving group on this code.
REMOTE_FILL_PAIRED_RESTART_EXIT_CODE = 86
_COLD_PERF_STALL_SECONDS = 60
_COLD_PERF_STALL_STAGGER_SECONDS = 5
_COLD_PERF_SLOW_EXECUTE_MS = 500
_COLD_PERF_REQUEST_IDS_ATTR = "_ascend_cold_perf_request_ids"
_COLD_PERF_SAMPLE_RETURN_NS_ATTR = "_ascend_cold_perf_sample_return_ns"


def _cold_perf_watchdog_rank_and_timeout() -> tuple[int, int]:
    try:
        tp_rank = int(get_tp_group().rank_in_group)
    except Exception:
        tp_rank = 0
    return tp_rank, (
        _COLD_PERF_STALL_SECONDS
        + tp_rank * _COLD_PERF_STALL_STAGGER_SECONDS
    )


def _report_worker_delay(worker, event, **fields):
    # Independent per worker so a slow non-output TP rank stays visible.
    if not cold_perf_detailed_enabled():
        reports = worker.__dict__.setdefault("_slow_phase_reported_at", {})
        now = time.monotonic()
        if now - reports.get(event, -float("inf")) < 60:
            return
        reports[event] = now
    log_cold_perf_process_event(event, worker_rank=getattr(worker, "rank", None), **fields)


def _trace_first_cold_perf_execute(method):
    """Trace the first non-empty batch and every marked cold resume."""

    @wraps(method)
    def wrapped(self, scheduler_output, *args, **kwargs):
        if not cold_perf_enabled():
            return method(self, scheduler_output, *args, **kwargs)
        entry_started = time.perf_counter()
        entry_process_cpu_ns = time.process_time_ns()
        entry_thread_cpu_ns = time.thread_time_ns()
        scheduled = tuple(
            str(req_id)
            for req_id, count in getattr(
                scheduler_output, "num_scheduled_tokens", {}
            ).items()
            if count
        )
        previous_return = getattr(self, "_cold_perf_last_execute_return", None)
        previous_process_cpu_ns = getattr(
            self, "_cold_perf_last_execute_process_cpu_ns", None
        )
        previous_thread_cpu_ns = getattr(
            self, "_cold_perf_last_execute_thread_cpu_ns", None
        )
        previous_requests = getattr(
            self, "_cold_perf_last_execute_requests", frozenset()
        )
        if previous_return is not None:
            gap_ms = (entry_started - previous_return) * 1000
            if gap_ms >= _COLD_PERF_SLOW_EXECUTE_MS and (overlap := set(previous_requests).intersection(scheduled)):
                tp_rank, _ = _cold_perf_watchdog_rank_and_timeout()
                _report_worker_delay(
                    self,
                    "decoder_submission_gap",
                    tp_rank=tp_rank,
                    gap_ms=round(gap_ms, 3),
                    shared_request_count=len(overlap),
                    shared_request_ids=sorted(overlap)[:8],
                    previous_batch_size=len(previous_requests),
                    current_batch_size=len(scheduled),
                    process_cpu_ms=(
                        round(
                            (entry_process_cpu_ns - previous_process_cpu_ns) / 1_000_000,
                            3,
                        )
                        if previous_process_cpu_ns is not None
                        else None
                    ),
                    main_thread_cpu_ms=(
                        round(
                            (entry_thread_cpu_ns - previous_thread_cpu_ns) / 1_000_000,
                            3,
                        )
                        if previous_thread_cpu_ns is not None
                        else None
                    ),
                )

        def record_finish() -> None:
            completed = time.perf_counter()
            completed_process_cpu_ns = time.process_time_ns()
            completed_thread_cpu_ns = time.thread_time_ns()
            elapsed_ms = (completed - entry_started) * 1000
            if scheduled and elapsed_ms >= _COLD_PERF_SLOW_EXECUTE_MS:
                tp_rank, _ = _cold_perf_watchdog_rank_and_timeout()
                _report_worker_delay(
                    self,
                    "decoder_execute_slow",
                    tp_rank=tp_rank,
                    elapsed_ms=round(elapsed_ms, 3),
                    batch_size=len(scheduled),
                    request_ids=list(scheduled[:8]),
                    process_cpu_ms=round(
                        (completed_process_cpu_ns - entry_process_cpu_ns) / 1_000_000,
                        3,
                    ),
                    main_thread_cpu_ms=round(
                        (completed_thread_cpu_ns - entry_thread_cpu_ns) / 1_000_000,
                        3,
                    ),
                )
            self._cold_perf_last_execute_return = completed
            self._cold_perf_last_execute_process_cpu_ns = completed_process_cpu_ns
            self._cold_perf_last_execute_thread_cpu_ns = completed_thread_cpu_ns
            self._cold_perf_last_execute_requests = scheduled

        if not cold_perf_detailed_enabled():
            try:
                return method(self, scheduler_output, *args, **kwargs)
            finally:
                record_finish()
        mark_cold_perf_connector_requests(
            getattr(scheduler_output, "kv_connector_metadata", None)
        )
        if scheduled and not getattr(self, "_cold_perf_first_execute_marked", False):
            self._cold_perf_first_execute_marked = True
            mark_cold_perf_requests(scheduled)
        request_ids = tuple(
            req_id for req_id in scheduled if is_cold_perf_request(req_id)
        )
        if not request_ids:
            try:
                return method(self, scheduler_output, *args, **kwargs)
            finally:
                record_finish()

        tp_rank, watchdog_timeout = _cold_perf_watchdog_rank_and_timeout()
        log_cold_perf_event(
            "decoder_execute_rpc_entry",
            request_ids=request_ids,
            once=True,
            tp_rank=tp_rank,
        )
        log_cold_perf_event(
            "decoder_execute_stall_watchdog_armed",
            request_ids=request_ids,
            once=True,
            tp_rank=tp_rank,
            timeout_seconds=watchdog_timeout,
        )
        watchdog_armed = False
        try:
            try:
                faulthandler.dump_traceback_later(watchdog_timeout)
                watchdog_armed = True
            except Exception as exc:
                log_cold_perf_event(
                    "decoder_execute_stall_watchdog_error",
                    request_ids=request_ids,
                    once=True,
                    operation="arm",
                    error_type=type(exc).__name__,
                )
            output = method(self, scheduler_output, *args, **kwargs)
            log_cold_perf_event(
                "decoder_execute_rpc_return",
                request_ids=request_ids,
                once=True,
                elapsed_ms=round(
                    (time.perf_counter() - entry_started) * 1000, 3
                ),
                output_type=type(output).__name__,
            )
            return output
        except BaseException as exc:
            log_cold_perf_event(
                "decoder_execute_rpc_error",
                request_ids=request_ids,
                once=True,
                elapsed_ms=round(
                    (time.perf_counter() - entry_started) * 1000, 3
                ),
                error_type=type(exc).__name__,
            )
            raise
        finally:
            if watchdog_armed:
                try:
                    faulthandler.cancel_dump_traceback_later()
                except Exception as exc:
                    log_cold_perf_event(
                        "decoder_execute_stall_watchdog_error",
                        request_ids=request_ids,
                        once=True,
                        operation="cancel",
                        error_type=type(exc).__name__,
                    )
            record_finish()

    return wrapped


def _staged_sfa_graph_memory_reservation(estimate: int) -> int:
    return max(
        estimate + _STAGED_SFA_GRAPH_MEMORY_MARGIN_BYTES,
        int(estimate * _STAGED_SFA_GRAPH_MEMORY_MARGIN_RATIO),
    )


class NPUWorker(WorkerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        # Additional parameters for compatibility with vllm
        **kwargs,
    ):
        """Initialize the worker for Ascend."""
        if not envs_ascend.COMPILE_CUSTOM_KERNELS:
            logger.warning(
                "COMPILE_CUSTOM_KERNELS is set to False. "
                "In most scenarios, without custom kernels, vllm-ascend will not function correctly."
            )

        # register patch for vllm
        from vllm_ascend.utils import adapt_patch

        adapt_patch()

        # Register ops when worker init.
        from vllm_ascend import ops

        ops.register_dummy_fusion_op()
        if get_ascend_device_type() != AscendDeviceType.A5:
            _register_atb_extensions()
        register_ascend_customop(vllm_config)
        # init ascend config and soc version
        init_ascend_config(vllm_config)
        check_ascend_device_type()

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

        if self.cache_config.cache_dtype == "auto":
            self.cache_dtype = self.model_config.dtype
        else:
            self.cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[self.cache_config.cache_dtype]

        # Profiler is lazily initialized on first profile(is_start=True) call (RFC #6954)
        self.profiler_config = vllm_config.profiler_config
        self.profiler = None
        if vllm_config.model_config and vllm_config.model_config.enable_sleep_mode:
            # Buffers saved before sleep
            self._sleep_saved_buffers: dict[str, torch.Tensor] = {}

        # FixMe: this is a patch to fix the issue cause by https://github.com/vllm-project/vllm/commit/de94289a98d7ec52a5ef02719e01a1db8b505170
        from vllm.model_executor.layers.linear import WEIGHT_LOADER_V2_SUPPORTED

        if "UnquantizedLinearMethod" in WEIGHT_LOADER_V2_SUPPORTED:
            WEIGHT_LOADER_V2_SUPPORTED.remove("UnquantizedLinearMethod")

        self.use_v2_model_runner = envs_vllm.VLLM_USE_V2_MODEL_RUNNER
        self._pp_send_work: list[Handle] = []

        ascend_compilation_config = get_ascend_config().ascend_compilation_config
        if ascend_compilation_config.enable_npugraph_ex and ascend_compilation_config.enable_static_kernel:
            # Prevent duplicate triggers, execute the exit logic only once
            shutdown_request = False

            def signal_handler(signum, frame):
                nonlocal shutdown_request
                if not shutdown_request:
                    shutdown_request = True
                    self.uninstall_static_kernel()
                    raise SystemExit()

            # Either SIGTERM or SIGINT will terminate the worker
            import signal

            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

    def uninstall_static_kernel(self):
        import fcntl
        import os
        import subprocess

        ascend_home_path = os.environ["ASCEND_HOME_PATH"]
        static_kernel_dir_path = os.path.join(ascend_home_path, "opp/static_kernel")
        uninstall_script_path = os.path.join(static_kernel_dir_path, "ai_core/uninstall.sh")
        lock_file_path = os.path.join(static_kernel_dir_path, "uninstall.lock")

        if not os.path.exists(uninstall_script_path):
            return
        with open(lock_file_path, "w") as lock_fd:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                subprocess.Popen(
                    ["bash", uninstall_script_path],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except (BlockingIOError, OSError):
                return
            finally:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    if os.path.exists(lock_file_path):
                        os.remove(lock_file_path)
                except Exception:
                    return

    def sleep(self, level: int = 1) -> None:
        free_bytes_before_sleep = torch.npu.mem_get_info()[0]
        # Save the buffers before level 2 sleep
        if level == 2:
            model = self.model_runner.model
            self._sleep_saved_buffers = {name: buffer.cpu().clone() for name, buffer in model.named_buffers()}
        allocator = CaMemAllocator.get_instance()
        allocator.sleep(offload_tags=("weights",) if level == 1 else tuple())
        free_bytes_after_sleep, total = torch.npu.mem_get_info()
        freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
        used_bytes = total - free_bytes_after_sleep
        assert freed_bytes >= 0, "Memory usage increased after sleeping."
        logger.info(
            "Sleep mode freed %.2f GiB memory, %.2f GiB memory is still in use.",
            freed_bytes / GiB_bytes,
            used_bytes / GiB_bytes,
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        if envs_ascend.VLLM_ASCEND_ENABLE_NZ:
            raise ValueError(
                "FRACTAL_NZ mode is enabled. This may cause model parameter precision issues "
                "in the RL scenarios. Please set VLLM_ASCEND_ENABLE_NZ=0."
            )
        allocator = CaMemAllocator.get_instance()
        allocator.wake_up(tags=tags)

        hidden_size = self.vllm_config.model_config.hf_text_config.hidden_size
        model = self.model_runner.model
        if tags is None or "weights" in tags:
            for name, param in model.named_parameters():
                if "w2_weight" in name and param.shape[2] == hidden_size:
                    parts = name.split(".")
                    param_name = parts[-1]
                    parent_module = model.get_submodule(".".join(parts[:-1]))

                    w2_data = param.transpose(1, 2)
                    w2_data = torch.nn.Parameter(w2_data, requires_grad=False)
                    setattr(parent_module, param_name, w2_data)
                elif "w13_weight" in name and param.shape[1] == hidden_size:
                    parts = name.split(".")
                    param_name = parts[-1]
                    parent_module = model.get_submodule(".".join(parts[:-1]))

                    w13_data = param.transpose(1, 2)
                    w13_data = torch.nn.Parameter(w13_data, requires_grad=False)
                    setattr(parent_module, param_name, w13_data)

        # Restore the buffers after level 2 sleep
        if len(self._sleep_saved_buffers):
            for name, buffer in model.named_buffers():
                if name in self._sleep_saved_buffers:
                    buffer.data.copy_(self._sleep_saved_buffers[name].data)
            self._sleep_saved_buffers = {}

    def initialize_cache(self, num_gpu_blocks: int, num_cpu_blocks: int) -> None:
        self.cache_config.num_gpu_blocks = num_gpu_blocks
        self.cache_config.num_cpu_blocks = num_cpu_blocks

    def _configure_dsa_decoder_dcp(self) -> None:
        """Select the split-cache backend before loading the model or opening storage."""
        config = self.vllm_config
        parallel = self.parallel_config
        model = self.model_config
        hf = model.hf_text_config
        transfer = config.kv_transfer_config
        dcp = parallel.decode_context_parallel_size
        if (
            dcp == 1 or not transfer.is_kv_consumer or not model.use_mla
            or not hasattr(hf, "index_topk")
            or not envs_ascend.VLLM_ASCEND_DSA_UNBUNDLE
            or not envs_ascend.VLLM_ASCEND_DSA_TWO_GROUPS
            or envs_ascend.VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE
        ):
            return
        if (
            self.use_v2_model_runner or get_ascend_device_type() != AscendDeviceType.A2
            or dcp not in (2, 4, 8) or dcp != parallel.tensor_parallel_size
            or dcp != parallel.local_world_size or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.enable_dbo or parallel.enable_elastic_ep
        ):
            raise ValueError("Decoder DCP requires V1 on A2, local DCP=TP and PP=PCP=1 without DBO or elastic EP")
        spec = self.speculative_config
        if spec is not None and (
            spec.method not in ("mtp", "deepseek_mtp") or spec.num_speculative_tokens != 1
            or spec.draft_tensor_parallel_size != dcp
            or spec.parallel_drafting or spec.disable_padded_drafter_batch
            or model.uses_mrope or model.uses_xdrope_dim
            or spec.draft_model_config.uses_mrope or spec.draft_model_config.uses_xdrope_dim
        ):
            raise ValueError("Decoder DCP supports one padded MTP draft token with matching TP and ordinary RoPE")
        eager = model.enforce_eager and self.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        full_graph = (
            not model.enforce_eager and envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH
            and staged_sfa_graph_configured(config)
        )
        if not (eager or full_graph):
            raise ValueError("Decoder DCP requires eager execution or a full SFA graph")
        if envs_ascend.VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP and (
            not full_graph or not envs_ascend.VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN
        ):
            raise ValueError("Decoder DCP retrieval overlap requires full SFA graphs with shared resident plans")
        if envs_ascend.VLLM_ASCEND_SFA_ASYNC_MTP_PREP and (not full_graph or spec is None):
            raise ValueError("Decoder DCP async MTP preparation requires full SFA graphs and one MTP draft token")
        if parallel.data_parallel_size > 1 and parallel.distributed_executor_backend == "external_launcher":
            raise ValueError("Decoder DCP requires internal DP execution")
        if (
            self.cache_config.block_size != 128 or parallel.cp_kv_cache_interleave_size != 128
            or self.cache_dtype not in (torch.float16, torch.bfloat16) or self.cache_dtype != model.dtype
            or (hf.kv_lora_rank, hf.qk_rope_head_dim, hf.index_head_dim, hf.index_topk) != (512, 64, 128, INDEX_TOPK)
            or not envs_ascend.VLLM_ASCEND_DSA_SHARED_POOL
            or envs_ascend.VLLM_ASCEND_DSA_SHRINK_LATENT != 2
            or not envs_ascend.VLLM_ASCEND_DSA_RESIDENT_CACHE
            or envs_ascend.VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE
            or envs_ascend.VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD
            or envs_ascend.VLLM_ASCEND_DSA_USE_ADAPTER_CACHE
            or (config.additional_config or {}).get("enable_dsa_cp", False) or enable_sp(config)
        ):
            raise ValueError("Decoder DCP requires the two-group resident SFA layout with 128-token interleave")
        if not enable_custom_op() or not all(
            hasattr(torch.ops._C_ascend, name) for name in (
                "npu_sparse_flash_attention_dcp", "npu_dsa_resident_dcp_union_", "npu_dsa_resident_dcp_plan_"
            )
        ):
            raise ValueError("Rebuild vllm-ascend with the decoder DCP custom operators")
        if envs_ascend.VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS > 0:
            # Older binaries expose the same union and plan ops but ignore
            # the fixed-page metadata, even after a successful H2D prewarm.
            from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import FixedPromptRanges

            record_width = getattr(torch.ops._C_ascend, "dsa_resident_prompt_record_width", None)
            if record_width is None or record_width() != 1 + len(FixedPromptRanges._fields):
                raise ValueError("Rebuild vllm-ascend with DCP resident_prompt support")

        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        connector = KVConnectorFactory.get_connector_class(transfer)
        probe = getattr(connector, "get_dsa_compact_startup_policy", None)
        policy = probe(config) if callable(probe) else None
        if (
            not isinstance(policy, tuple) or len(policy) != 2
            or any(type(value) is not int for value in policy)
            or policy[0] != INDEX_TOPK * (1 + config.num_speculative_tokens) or policy[1] < 0
        ):
            raise ValueError("Decoder DCP requires an LMCache receiver with a valid compact startup policy")
        config._dsa_decoder_dcp_policy = policy

    def _init_device(self):
        device = torch.device(f"npu:{self.local_rank}")
        torch.npu.set_device(device)

        # Import _inductor for graph mode execution with triton
        # This lazy import avoids torch_npu re-initialization in patch
        # Note that this should be imported after torch.npu.set_device
        # to avoid repeated set_device in extra processes
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            import torch_npu._inductor  # noqa: F401

        gc.collect()
        torch.npu.empty_cache()

        transfer = self.vllm_config.kv_transfer_config
        if transfer is not None and transfer.kv_connector == "LMCacheAscendConnectorV1Dynamic":
            self._configure_dsa_decoder_dcp()
            try:
                from lmcache.v1.rpc.storage_bootstrap import early_bootstrap_decoder_storage
            except ModuleNotFoundError as exc:
                if exc.name != "lmcache.v1.rpc.storage_bootstrap":
                    raise
                self._decoder_storage_bootstrap = None
            else:
                self._decoder_storage_bootstrap = early_bootstrap_decoder_storage(self)

        # take current memory snapshot
        self.init_snapshot = MemorySnapshot()
        self.requested_memory = self.init_snapshot.total_memory * self.cache_config.gpu_memory_utilization
        if self.init_snapshot.free_memory < self.requested_memory:
            GiB = lambda b: round(b / GiB_bytes, 2)
            raise ValueError(
                f"Free memory on device "
                f"({GiB(self.init_snapshot.free_memory)}/"
                f"{GiB(self.init_snapshot.total_memory)} GiB) on startup "
                f"is less than desired GPU memory utilization "
                f"({self.cache_config.gpu_memory_utilization}, "
                f"{GiB(self.requested_memory)} GiB). Decrease GPU memory "
                f"utilization or reduce GPU memory used by other processes."
            )

        if (
            self.parallel_config.data_parallel_size > 1
            and self.parallel_config.data_parallel_size_local > 0
            and self.parallel_config.distributed_executor_backend not in ["ray", "external_launcher"]
            and self.vllm_config.parallel_config.data_parallel_backend != "ray"
            and self.vllm_config.parallel_config.nnodes_within_dp == 1
        ):
            visible_device_count = torch.npu.device_count() if torch.npu.is_available() else 0
            assert self.parallel_config.local_world_size <= visible_device_count, (
                f"local_world_size ({self.parallel_config.local_world_size}) must "
                f"be less than or equal to the number of visible devices "
                f"({visible_device_count})."
            )

        # Initialize the distributed environment.
        self._init_worker_distributed_environment()
        # Set random seed.
        set_random_seed(self.model_config.seed)
        # Initialize device properties used by triton kernels.
        init_device_properties_triton()

        # binding cpu
        if get_ascend_config().enable_cpu_binding:
            try:
                # Early storage bootstrap has already mapped/registered the
                # shared slab. Its NUMA placement belongs to the storage owner;
                # migratepages on an ACL TID would target the worker's whole mm.
                bind_cpus(
                    self.local_rank,
                    migrate_memory=getattr(self, "_decoder_storage_bootstrap", None) is None,
                )
            except Exception as e:
                logger.warning(f"Bind cpus failed in rank{self.local_rank}: {e} Skip binding cpu.")
        return device

    def init_device(self):
        # NOTE: KEEP device the member of `NPUWorker`, as it will be checked
        # in ray scenario. see https://github.com/vllm-project/vllm/pull/26845
        # for more details
        self.device = self._init_device()
        # Initialize workspace manager
        num_ubatches = 1
        init_workspace_manager(self.device, num_ubatches)
        # Init ModelRunner here, so that we have access to self.device.
        if self.use_v2_model_runner and envs_ascend.VLLM_ASCEND_SFA_ASYNC_MTP_PREP:
            raise ValueError("SFA async MTP preparation requires the V1 model runner")
        if self.use_v2_model_runner:
            logger.warning("npu model runner v2 is in developing, some features doesn't work for now.")
            from vllm_ascend.worker.v2.model_runner import NPUModelRunner as NPUModelRunnerV2

            self.model_runner = NPUModelRunnerV2(self.vllm_config, self.device)
        else:
            runner_cls = NPUModelRunner
            if envs_ascend.VLLM_ASCEND_SFA_ASYNC_MTP_PREP:
                from vllm_ascend.worker.sfa_async_mtp import AsyncSFAModelRunner

                runner_cls = AsyncSFAModelRunner
            self.model_runner = runner_cls(self.vllm_config, self.device)

    def _profile_dsa_decoder_dcp(self) -> None:
        from vllm_ascend.ops.triton.sfa_dcp import execute_sfa_dcp

        rows = self.scheduler_config.max_num_batched_tokens
        heads = self.model_config.get_num_attention_heads(self.parallel_config)
        block = self.cache_config.block_size
        options = dict(dtype=self.cache_dtype, device=self.device)
        query = torch.empty((rows, heads, 512), **options)
        rope = torch.empty((rows, heads, 64), **options)
        cache = (torch.empty((1, block, 1, 512), **options), torch.empty((1, block, 1, 64), **options))
        indices = torch.full((rows, 1, INDEX_TOPK), -1, dtype=torch.int32, device=self.device)
        counts = indices.new_zeros((rows, RESIDENT_COUNT_CACHELINE_INTS))
        # Empty selections still exercise both collectives and the native
        # workspace at maximum query capacity without live KV allocations.
        execute_sfa_dcp(
            query, rope, cache, indices, counts, indices.new_zeros((1, 1)),
            indices.new_full((1,), rows), indices.new_zeros((1,)), 1.0, get_dcp_group(),
        )
        torch.npu.synchronize()

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        """Profiles the peak memory usage of the model to determine how much
        memory can be used for KV cache without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculates the free memory that can be used for KV cache in
        bytes.
        """
        GiB = lambda b: b / GiB_bytes

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        staged_sfa_graph = staged_sfa_graph_configured(self.vllm_config)
        graph_memory_estimate = 0
        graph_memory_reservation = 0
        with memory_profiling(
            self.init_snapshot,
            weights_memory=int(self.model_runner.model_memory_usage),
        ) as profile_result:
            self.model_runner.profile_run()
            if staged_sfa_graph:
                profile_torch_peak = torch.accelerator.memory_stats(
                    self.device,
                ).get("allocated_bytes.all.peak", 0)
                graph_memory_estimate = (
                    self.model_runner.profile_cudagraph_memory()
                )

        if staged_sfa_graph:
            # The graph profiling pass must not inflate the ordinary activation
            # peak; reserve its measured pool separately with a fixed margin.
            profile_result.torch_peak_increase = (
                profile_torch_peak
                - profile_result.before_profile.torch_peak
            )
            profile_result.non_kv_cache_memory = (
                profile_result.non_torch_increase
                + profile_result.torch_peak_increase
                + profile_result.weights_memory
            )
            graph_memory_reservation = _staged_sfa_graph_memory_reservation(
                graph_memory_estimate
            )
            logger.info_once(
                "Reserved %.2f GiB for staged SFA ACL graphs "
                "(profiled %.2f GiB)",
                GiB(graph_memory_reservation),
                GiB(graph_memory_estimate),
                scope="local",
            )

        free_gpu_memory = profile_result.after_profile.free_memory
        dcp_memory_reservation = 0
        if isinstance(getattr(self.vllm_config, "_dsa_decoder_dcp_policy", None), tuple):
            # The normal model profile has no attention metadata or KV cache.
            # Warm and charge the actual counted SFA workspace and collectives
            # in addition to its model activation peak.
            with memory_profiling(profile_result.after_profile) as dcp_profile:
                self._profile_dsa_decoder_dcp()
            dcp_memory_reservation = max(0, dcp_profile.torch_peak_increase) + max(0, dcp_profile.non_torch_increase)
            free_gpu_memory = dcp_profile.after_profile.free_memory
            logger.info("Reserved %.2f GiB for decoder DCP attention and collectives", GiB(dcp_memory_reservation))
        assert self.init_snapshot.free_memory > free_gpu_memory, (
            "Error in memory profiling. "
            f"Initial free memory {GiB(self.init_snapshot.free_memory)} GiB, "
            f"current free memory {GiB(free_gpu_memory)} GiB. "
            "This happens when other processes sharing the same container "
            "release GPU memory while vLLM is profiling during initialization. "
            "To fix this, ensure consistent GPU memory allocation or "
            "isolate vLLM in its own container."
        )
        self.available_kv_cache_memory_bytes = (
            self.requested_memory
            - profile_result.non_kv_cache_memory
            - graph_memory_reservation
            - dcp_memory_reservation
        )

        # DSA latent KV offload (GLM5.1): reserve fixed scratch + decode-latent
        # buffers out of the KV budget *before* the scheduler splits it into blocks,
        # so block counts shrink accordingly and the scheduler can never OOM us.
        # Import only when the feature is on, so baseline serving never depends on the
        # sparse_offload package.
        if envs_ascend.VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD:
            from vllm_ascend.distributed.kv_transfer.sparse_offload.runner_integration import (
                maybe_reserved_bytes,
            )

            dsa_offload_reserved_bytes = maybe_reserved_bytes(self.vllm_config)
            if dsa_offload_reserved_bytes:
                self.available_kv_cache_memory_bytes -= dsa_offload_reserved_bytes
                logger.info_once(
                    "Reserved %.2f GiB for DSA latent offload buffers",
                    GiB(dsa_offload_reserved_bytes),
                    scope="local",
                )

        # Adapter-backed latent hot cache (separate flag): reserve its per-layer pools
        # out of the KV budget too, before the block split. No-op when off.
        if envs_ascend.VLLM_ASCEND_DSA_USE_ADAPTER_CACHE:
            from vllm_ascend.distributed.kv_transfer.sparse_offload.adapter_cache import (
                reserved_bytes_from_vllm,
            )

            adapter_reserved_bytes = reserved_bytes_from_vllm(self.vllm_config)
            if adapter_reserved_bytes:
                self.available_kv_cache_memory_bytes -= adapter_reserved_bytes
                logger.info_once(
                    "Reserved %.2f GiB for DSA adapter latent pools",
                    GiB(adapter_reserved_bytes),
                    scope="local",
                )

        from vllm_ascend.core.selected_kv import reserve_selected_kv_workspace

        self.available_kv_cache_memory_bytes = reserve_selected_kv_workspace(
            self, int(self.available_kv_cache_memory_bytes)
        )

        logger.debug(profile_result)
        logger.info_once(
            "Available KV cache memory: %.2f GiB", GiB(self.available_kv_cache_memory_bytes), scope="local"
        )

        return int(self.available_kv_cache_memory_bytes)

    def _raise_if_remote_fill_restart_required(self) -> None:
        """Terminate this worker when LMCache reports unsafe remote DMA."""

        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        check = getattr(
            connector,
            "remote_fill_requires_paired_restart",
            None,
        )
        if callable(check) and bool(check()):
            logger.critical(
                "[LMCACHE_REMOTE_FILL_DIAGNOSTIC] "
                "event=remote_fill_fatal_restart "
                "diagnostic_name=decoder_memory_safety_uncertain code=RF-D-900 "
                "stage=worker_process_boundary "
                "action=PAIRED_RESTART_REQUIRED: an armed native transfer "
                "has uncertain completion; this worker is exiting deliberately "
                "so the supervisor cannot continue with reusable destination "
                "memory"
            )
            # WorkerProc catches Exception for ordinary RPC failures but lets
            # SystemExit reach the process boundary. Its monitor then tears
            # down the full executor instead of continuing with unsafe memory.
            raise SystemExit(REMOTE_FILL_PAIRED_RESTART_EXIT_CODE)

    @_trace_first_cold_perf_execute
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._raise_if_remote_fill_restart_required()
        # enable msMonitor to monitor the performance of vllm-ascend
        if envs_ascend.MSMONITOR_USE_DAEMON:
            dp.step()

        if self._pp_send_work:
            for handle in self._pp_send_work:
                handle.wait()
            self._pp_send_work = []

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and not get_pp_group().is_first_rank:
            # If flashcomm1 is used, this all_gather_group parameter needs to be removed, otherwise
            # it will conflict with the all-gather operation in flashcomm1.
            if enable_sp():
                all_gather_group = None
            else:
                all_gather_group = get_tp_group()
            tensor_dict, comm_handles, comm_postprocess = get_pp_group().irecv_tensor_dict(
                all_gather_group=all_gather_group
            )
            assert tensor_dict is not None
            intermediate_tensors = AsyncIntermediateTensors(
                tensor_dict,
                comm_handles=comm_handles,
                comm_postprocess=comm_postprocess,
            )

        try:
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
        except BaseException:
            # A speculative target pass can fail after connector metadata was
            # intentionally kept bound for sample_tokens(). Never carry that
            # failed step's request binding into a later scheduler iteration.
            try:
                self.model_runner.abort_kv_connector_finalize()
            finally:
                self._raise_if_remote_fill_restart_required()
            raise
        if isinstance(output, (ModelRunnerOutput, AsyncModelRunnerOutput, NoneType)):
            self._raise_if_remote_fill_restart_required()
            return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert parallel_config.distributed_executor_backend != ("external_launcher") and not get_pp_group().is_last_rank
        # If flashcomm1 is used, this all_gather_group parameter needs to be removed, otherwise
        # it will conflict with the all-gather operation in flashcomm1.
        if enable_sp():
            all_gather_group = None
        else:
            all_gather_group = get_tp_group()
        self._pp_send_work = get_pp_group().isend_tensor_dict(
            output.tensors,
            all_gather_group=all_gather_group,
        )

        kv_connector_output = output.kv_connector_output
        if not kv_connector_output:
            self._raise_if_remote_fill_restart_required()
            return None

        # In case of PP with kv transfer, we need to pass through the
        # kv_connector_output. Worker metadata, invalid block IDs, completed
        # saves, stats, and cache events are also scheduler-visible output;
        # do not discard them merely because no request finished this step.
        if kv_connector_output.is_empty():
            self._raise_if_remote_fill_restart_required()
            return EMPTY_MODEL_RUNNER_OUTPUT
        output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
        output.kv_connector_output = kv_connector_output
        self._raise_if_remote_fill_restart_required()
        return output

    @torch.inference_mode()
    def sample_tokens(self, grammar_output: "GrammarOutput") -> ModelRunnerOutput | AsyncModelRunnerOutput:
        active_request_ids = tuple(
            getattr(self.model_runner, "_cold_perf_current_req_ids", ()) or ()
        )
        request_ids = tuple(
            dict.fromkeys(
                active_request_ids
                + tuple(
                    getattr(
                        self.model_runner,
                        "_cold_perf_sample_trace_req_ids",
                        (),
                    )
                    or ()
                )
            )
        )
        production = cold_perf_enabled() and not cold_perf_detailed_enabled()
        if production:
            self.model_runner._slow_sample_phases = None
        rpc_started = time.perf_counter() if request_ids or production else 0.0
        diagnostic_active = bool(active_request_ids)
        watchdog_armed = False
        if diagnostic_active:
            tp_rank, watchdog_timeout = _cold_perf_watchdog_rank_and_timeout()
            log_cold_perf_event(
                "decoder_sample_rpc_entry",
                request_ids=request_ids,
                once=True,
                tp_rank=tp_rank,
            )
            log_cold_perf_event(
                "decoder_sample_stall_watchdog_armed",
                request_ids=request_ids,
                once=True,
                tp_rank=tp_rank,
                timeout_seconds=watchdog_timeout,
            )
            try:
                faulthandler.dump_traceback_later(watchdog_timeout)
                watchdog_armed = True
            except Exception as exc:
                log_cold_perf_event(
                    "decoder_sample_stall_watchdog_error",
                    request_ids=request_ids,
                    once=True,
                    operation="arm",
                    error_type=type(exc).__name__,
                )
        try:
            self._raise_if_remote_fill_restart_required()
            try:
                output = self.model_runner.sample_tokens(grammar_output)
            except BaseException:
                # Speculative execution defers connector finalization until
                # after the draft pass. A failed draft/sample must not leave
                # request metadata bound for the next scheduler step.
                try:
                    self.model_runner.abort_kv_connector_finalize()
                finally:
                    self._raise_if_remote_fill_restart_required()
                raise
            self._raise_if_remote_fill_restart_required()
            if production:
                elapsed_ms = (time.perf_counter() - rpc_started) * 1000
                if elapsed_ms >= _COLD_PERF_SLOW_EXECUTE_MS:
                    phases = self.model_runner._slow_sample_phases or {}
                    _report_worker_delay(
                        self,
                        "decoder_sample_rpc_slow",
                        elapsed_ms=round(elapsed_ms, 3),
                        request_ids=list(getattr(self, "_cold_perf_last_execute_requests", ()))[:8],
                        dominant_phase=max(phases, key=phases.__getitem__).removesuffix("_wall_ms") if phases else None,
                        **phases,
                    )
                return output
            if request_ids:
                sample_return_ns = time.perf_counter_ns()
                rpc_elapsed_ms = (time.perf_counter() - rpc_started) * 1000
                for diagnostic_output in (
                    output,
                    getattr(output, "_model_runner_output", None),
                ):
                    try:
                        setattr(
                            diagnostic_output,
                            _COLD_PERF_REQUEST_IDS_ATTR,
                            request_ids,
                        )
                        setattr(
                            diagnostic_output,
                            _COLD_PERF_SAMPLE_RETURN_NS_ATTR,
                            sample_return_ns,
                        )
                    except (AttributeError, TypeError):
                        pass
                if diagnostic_active:
                    log_cold_perf_event(
                        "decoder_sample_rpc_return",
                        request_ids=request_ids,
                        once=True,
                        elapsed_ms=round(rpc_elapsed_ms, 3),
                        output_type=type(output).__name__,
                    )
                elif rpc_elapsed_ms >= _COLD_PERF_SLOW_EXECUTE_MS:
                    log_cold_perf_event(
                        "decoder_sample_rpc_slow",
                        request_ids=request_ids,
                        require_active=False,
                        elapsed_ms=round(rpc_elapsed_ms, 3),
                        output_type=type(output).__name__,
                    )
            return output
        except BaseException as exc:
            if request_ids:
                log_cold_perf_event(
                    "decoder_sample_rpc_error",
                    request_ids=request_ids,
                    once=True,
                    require_active=diagnostic_active,
                    elapsed_ms=round(
                        (time.perf_counter() - rpc_started) * 1000, 3
                    ),
                    error_type=type(exc).__name__,
                )
            raise
        finally:
            if watchdog_armed:
                try:
                    faulthandler.cancel_dump_traceback_later()
                except Exception as exc:
                    log_cold_perf_event(
                        "decoder_sample_stall_watchdog_error",
                        request_ids=request_ids,
                        once=True,
                        operation="cancel",
                        error_type=type(exc).__name__,
                    )
            for request_id in active_request_ids:
                forget_cold_perf_request(request_id)

    def load_model(self) -> None:
        if self.vllm_config.model_config.enable_sleep_mode:
            allocator = CaMemAllocator.get_instance()
            assert allocator.get_current_usage() == 0, "Sleep mode can only be used for one instance per process."
            context = allocator.use_memory_pool(tag="weights")
        else:
            from contextlib import nullcontext

            context = nullcontext()  # type: ignore

        with context, set_current_vllm_config(self.vllm_config):
            self.model_runner.load_model()

    def _wait_for_decoder_ep_startup(self) -> None:
        kv_config = self.vllm_config.kv_transfer_config
        parallel_config = self.vllm_config.parallel_config
        if (
            kv_config is None
            or not kv_config.is_kv_consumer
            or not self.model_config.is_moe
            or not parallel_config.enable_expert_parallel
            or parallel_config.data_parallel_size <= 1
            or parallel_config.enable_elastic_ep
        ):
            return
        ep_group = get_ep_group()
        from vllm_ascend.worker.sfa_agreement import initialize_single_agreement

        initialize_single_agreement(self.model_runner, ep_group)

    def compile_or_warm_up_model(self) -> float:
        self._wait_for_decoder_ep_startup()
        # Note: need to adapt for graph mode.
        warmup_sizes = (self.vllm_config.compilation_config.compile_sizes or []).copy()
        if not self.model_config.enforce_eager:
            cg_capture_sizes: list[int] = []
            if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                cg_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
                cg_capture_sizes = [] if cg_sizes is None else cg_sizes
                warmup_sizes = [x for x in warmup_sizes if x not in cg_capture_sizes]

            compile_ranges = self.vllm_config.compilation_config.get_compile_ranges()
            # For each compile_range, if none of the batch sizes
            # in warmup_sizes or cudagraph_capture_sizes are in the range,
            # add the end of the range to ensure compilation/warmup.
            all_sizes = set(cg_capture_sizes)
            all_sizes.update([x for x in warmup_sizes if isinstance(x, int)])
            for compile_range in compile_ranges:
                if not any(x in compile_range for x in all_sizes):
                    warmup_sizes.append(compile_range.end)
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(size)
        if not self.model_config.enforce_eager:
            self.model_runner.capture_model()
        # Call ATB matmul to warm up; otherwise, the first operation (ReshapeAndCache)
        # may cause performance degradation at runtime.
        if get_ascend_device_type() != AscendDeviceType.A5:
            self._warm_up_atb()
        if not getattr(self, "use_v2_model_runner", False):
            from vllm_ascend.ops.triton.decode_warmup import warmup_decode_kernels

            warmup_decode_kernels(self.model_runner)
        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)
        single = getattr(self.model_runner, "_sfa_single_agreement", None)
        # A supervised cohort selects independent mode or this fallback after
        # capture qualification. Never activate both live protocols.
        if single is not None and getattr(self, "dp_guardian", None) is None:
            single.activate(self.model_runner._sfa_full_graph.entries)
        return self.vllm_config.compilation_config.compilation_time

    def independent_dp_contract(self) -> dict:
        """Validate the loaded/captured path before the supervisor activates it."""
        from vllm_ascend.worker.sfa_independent import execution_contract

        self._independent_dp_contract = execution_contract(self.model_runner)
        return self._independent_dp_contract

    def activate_independent_dp(self, enabled: bool) -> None:
        """Select a startup-agreed mode; no live switch back to DP votes is allowed."""
        from vllm.distributed import get_tp_group

        from vllm_ascend.worker.sfa_independent import IndependentDP

        if getattr(self.model_runner, "_sfa_independent", None) is not None:
            raise RuntimeError("Independent DP execution is already active")
        if enabled:
            contract = self._independent_dp_contract
            if not contract.get("digest") or getattr(self, "dp_guardian", None) is None:
                raise RuntimeError("Independent DP has no qualified supervised contract")
            self.model_runner._sfa_independent = IndependentDP(
                get_tp_group(),
                self.parallel_config.data_parallel_size,
                contract["capacity"],
            )
            self.model_runner._sfa_single_agreement = None
        else:
            single = getattr(self.model_runner, "_sfa_single_agreement", None)
            if single is not None:
                single.activate(self.model_runner._sfa_full_graph.entries)
            self.dp_guardian.close()
            self.dp_guardian = None

    def drain_independent_dp(self) -> None:
        """Drain existing resource owners only after group-wide model quiescence."""
        from vllm.distributed.kv_transfer import ensure_kv_transfer_shutdown

        self.release_sfa_graph_resources()
        ensure_kv_transfer_shutdown()
        storage = getattr(self, "_decoder_storage_bootstrap", None)
        if storage is not None:
            storage.close()

    def _warm_up_atb(self):
        x = torch.rand((2, 4), dtype=torch.float16).npu()
        weight = torch.rand((2, 4), dtype=torch.float16).npu()
        c = torch.rand((4, 4), dtype=torch.float32).npu()
        torch_npu._npu_matmul_add_fp32(x, weight, c)

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_kv_connector_handshake_metadata(self) -> dict | None:
        """Get KV connector metadata from this worker if available."""
        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()

        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None
        return {self.rank: metadata}

    def get_mooncake_placement_info(
        self,
    ) -> dict[str, int | str | dict[str, int | str | bool] | None] | None:
        """Expose this decoder DP rank's TP0 storage/control placement."""
        connector = get_kv_transfer_group() if has_kv_transfer_group() else None
        remote_fill = None
        placement_getter = getattr(connector, "get_remote_fill_placement_info", None)
        if callable(placement_getter):
            remote_fill = placement_getter()
            if remote_fill is not None and not isinstance(remote_fill, dict):
                raise TypeError("Remote-fill placement must be a dictionary")
        metadata_by_rank = self.get_kv_connector_handshake_metadata()
        segment = None
        if metadata_by_rank:
            metadata = next(iter(metadata_by_rank.values()))
            local_ip = getattr(metadata, "local_ip", "")
            te_rpc_port = getattr(metadata, "te_rpc_port", None)
            if getattr(metadata, "tp_rank", None) == 0 and local_ip:
                if isinstance(te_rpc_port, int) and te_rpc_port > 0:
                    segment = f"{local_ip}:{te_rpc_port}"
        if segment is None and remote_fill is None:
            return None
        parallel_config = self.vllm_config.parallel_config
        local_dp_rank = getattr(parallel_config, "data_parallel_rank_local", None)
        api_dp_rank = (
            local_dp_rank
            if getattr(parallel_config, "local_engines_only", False)
            and local_dp_rank is not None
            else parallel_config.data_parallel_rank
        )
        placement_dp_rank = api_dp_rank
        if remote_fill is not None:
            advertised_dp_rank = remote_fill.get("dp_rank")
            if (
                isinstance(advertised_dp_rank, bool)
                or not isinstance(advertised_dp_rank, int)
                or advertised_dp_rank < 0
            ):
                raise ValueError(
                    "Remote-fill placement has an invalid data-parallel rank"
                )
            # RemoteFill uses the global data_parallel_index, while the API
            # header addresses this server's local engine list.
            placement_dp_rank = advertised_dp_rank
        placement = {
            "dp_rank": placement_dp_rank,
            "segment": segment,
        }
        if remote_fill is not None:
            placement["api_dp_rank"] = api_dp_rank
            placement["remote_fill"] = remote_fill
        return placement

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return self.model_runner.get_kv_cache_spec()

    def update_max_model_len(self, max_model_len: int) -> None:
        """Update max_model_len after auto-fit to NPU memory.

        This is called when max_model_len=-1 is used and the engine
        automatically determines the maximum context length that fits
        in GPU memory. Workers need to update their cached max_model_len
        to match the engine's decision.
        """
        self.model_config.max_model_len = max_model_len
        if self.model_runner is not None:
            self.model_runner.update_max_model_len(max_model_len)
        logger.debug("Updated max_model_len to %d", max_model_len)

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate NPU KV cache with the specified kv_cache_config."""
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        if self.vllm_config.model_config.enable_sleep_mode:
            allocator = CaMemAllocator.get_instance()
            context = allocator.use_memory_pool(tag="kv_cache")
        else:
            from contextlib import nullcontext

            context = nullcontext()  # type: ignore
        with context:
            self.model_runner.initialize_kv_cache(kv_cache_config)

    def profile(self, is_start: bool = True, profile_prefix: str | None = None):
        # Check if profiling is enabled (RFC #6954 - align with upstream vLLM)
        if self.profiler_config is None or self.profiler_config.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if is_start:
            from vllm.distributed.utils import get_worker_rank_suffix

            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)
            trace_name = f"{profile_prefix}_{rank_suffix}" if profile_prefix else rank_suffix

            if self.profiler is None:
                self.profiler = self._create_profiler(trace_name)
                logger.debug("Starting torch profiler with trace name: %s", trace_name)
                self.profiler.start()  # type: ignore[attr-defined]
            else:
                # Profiler already initialized. Restart profiling but keep
                # the original trace name from the first initialization.
                self.profiler.start()
        else:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            self.profiler.stop()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def execute_dummy_batch(self) -> None:
        started = time.perf_counter() if cold_perf_enabled() else None
        self.model_runner._dummy_run(num_tokens=self.model_runner.decode_token_per_req, uniform_decode=True)
        if started is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            if elapsed_ms >= _COLD_PERF_SLOW_EXECUTE_MS:
                _report_worker_delay(self, "decoder_dummy_slow", elapsed_ms=round(elapsed_ms, 3))

    def _init_worker_distributed_environment(self) -> None:
        """Initialize the distributed environment."""
        init_batch_invariance()
        init_distributed_environment(
            self.parallel_config.world_size, self.rank, self.distributed_init_method, self.local_rank, "hccl"
        )
        ensure_model_parallel_initialized(
            self.parallel_config.tensor_parallel_size,
            self.parallel_config.pipeline_parallel_size,
            self.parallel_config.prefill_context_parallel_size,
            self.parallel_config.decode_context_parallel_size,
        )
        init_ascend_model_parallel(self.parallel_config)
        ensure_ec_transfer_initialized(self.vllm_config)

    def _create_profiler(self, trace_name: str):
        """Create torch_npu profiler with trace naming for unique files per worker (RFC #6954)."""
        profiler_config = self.profiler_config

        if profiler_config.profiler != "torch":
            raise RuntimeError(f"Unrecognized profiler: {profiler_config.profiler}")
        if not profiler_config.torch_profiler_dir:
            raise RuntimeError("torch_profiler_dir cannot be empty.")
        if envs_ascend.MSMONITOR_USE_DAEMON:
            raise RuntimeError("MSMONITOR_USE_DAEMON and torch profiler cannot be both enabled at the same time.")

        experimental_config = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            msprof_tx=False,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            op_attr=False,
            data_simplification=True,
            record_op_args=False,
            gc_detect_threshold=None,
        )

        return torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            with_stack=False,
            profile_memory=profiler_config.torch_profiler_with_memory,
            # NOTE: torch_npu.profiler.with_modules is equivalent to torch.profiler.with_stack.
            # The with_stack option in torch_npu.profiler introduces significant time overhead.
            with_modules=profiler_config.torch_profiler_with_stack,
            experimental_config=experimental_config,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                profiler_config.torch_profiler_dir,
                worker_name=trace_name,
                analyse_flag=False,
            ),
        )

    def get_supported_pooling_tasks(self):
        return self.model_runner.get_supported_pooling_tasks()

    def get_supported_tasks(self) -> "tuple[SupportedTask, ...]":
        return self.model_runner.get_supported_tasks()

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def release_sfa_graph_resources(self) -> None:
        """Drain graph-owned CPU allocations before closing the cache allocator."""
        graph = getattr(getattr(self, "model_runner", None), "_sfa_full_graph", None)
        if graph is not None:
            graph.clear()

    def shutdown(self) -> None:
        from vllm_ascend.core.selected_kv import close_selected_kv_worker

        trace = getattr(getattr(self, "model_runner", None), "dcp_hit_trace", None)
        if trace is not None:
            trace.close()
        graph_released = False
        super_shutdown_ok = False
        try:
            close_selected_kv_worker(self)
        finally:
            try:
                self.release_sfa_graph_resources()
                graph_released = True
            finally:
                try:
                    super().shutdown()
                    super_shutdown_ok = True
                finally:
                    storage = getattr(self, "_decoder_storage_bootstrap", None)
                    if storage is not None and graph_released and super_shutdown_ok:
                        storage.close()

    def check_health(self) -> None:
        self._raise_if_remote_fill_restart_required()
        import subprocess

        logger.info("check_health Start!")
        try:
            result = subprocess.run(
                ["npu-smi", "info", "-i", str(self.local_rank), "-t", "health"],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode == 0:
                parse_text_output(result.stdout)
                logger.info("check_health success!")
            else:
                logger.info(f"query NPU card {self.local_rank} fail: {result.stderr}")
        except subprocess.TimeoutExpired:
            logger.info(f"query NPU card  {self.local_rank} timeout.")
        except FileNotFoundError:
            logger.info("npu-smi tool not found.")
        except Exception as e:
            logger.info(f"query NPU card {self.local_rank} fail: {e}")
        self._raise_if_remote_fill_restart_required()
        return


def parse_text_output(output) -> None:
    lines = output.strip().split("\n")
    for i, line in enumerate(lines):
        line = line.strip()
        if "Health" in line:
            if line.split(":")[-1].strip() != "OK":
                raise RuntimeError("NPU card health status is not OK")
    return
