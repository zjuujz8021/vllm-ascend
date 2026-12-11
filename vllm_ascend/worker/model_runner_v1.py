#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The vLLM team.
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
# Adapted from vllm-project/vllm/vllm/worker/gpu_model_runner.py
#

import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass
from multiprocessing import Manager
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.compilation.monitor import set_cudagraph_capturing_enabled
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig, get_layers_from_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
)
from vllm.forward_context import BatchDescriptor, get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention import Attention, MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.model_loader import get_model
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.import_utils import LazyLoader
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import DeviceMemoryProfiler
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.attention.selector import get_attn_backend  # type: ignore
from vllm.v1.core.dsa_shared_pool import (
    DSABlockAllocationMode,
    PrefillLayerRef,
    build_prefill_layer_refs,
    dsa_dcp_reserved_blocks,
    dsa_scratch_blocks_for_topk,
    dsa_shared_block_layout,
    paired_bank_indexer_block_map,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    SamplerOutput,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.cp_utils import (
    get_total_cp_world_size,
)
from vllm.v1.worker.gpu_model_runner import AsyncGPUModelRunnerOutput, GPUModelRunner
from vllm.v1.worker.ubatch_utils import (
    UBatchSlices,
    maybe_create_ubatch_slices,
)
from vllm.v1.worker.utils import AttentionGroup

import vllm_ascend.envs as envs_ascend

# yapf: enable
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_remap_boundary import prepare_native_sparse_boundaries
from vllm_ascend.attention.sfa_v1 import _fixed_staged_decode_mtp, _get_indexer_types
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    ColdResumeMarkers,
    DcpSFABatch,
    dcp_local_seq_lens,
    native_sfa_cold_resume_layout,
    staged_sfa_connector_supports_sparse_load,
    staged_sfa_metadata_sparse_route,
    unwrap_staged_sfa_connector_metadata,
    using_paged_attention,
)

# yapf conflicts with isort for this block
# yapf: disable
from vllm_ascend.compilation.acl_graph import (
    ACLGraphWrapper,
    reset_graph_params,
    set_draft_graph_params,
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.sfa_fail_stop import (
    exit_failed_sfa_worker,
    preparation_error_groups,
    uses_local_sfa_fail_stop,
)
from vllm_ascend.compilation.sfa_full_graph import SFAFullGraph
from vllm_ascend.core import selected_kv as skv
from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
    RESIDENT_COUNT_CACHELINE_INTS,
    ResidentDcpLayout,
    SharedResidentPlan,
    SortedResidentState,
    plan_fixed_prompt,
    prompt_tail_layout,
    publish_fixed_prompt,
    seed_prompt_tail,
)
from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sparse_cache import (
    MAX_INT16_SCRATCH_CAPACITY,
    ResidentRequestStateRegistry,
)
from vllm_ascend.eplb.adaptor.vllm_adaptor import VllmEplbAdaptor
from vllm_ascend.eplb.core.eplb_device_transfer_loader import D2DExpertWeightLoader
from vllm_ascend.eplb.core.eplb_worker import EplbProcess
from vllm_ascend.eplb.eplb_updator import EplbUpdator
from vllm_ascend.eplb.utils import model_register
from vllm_ascend.live_source_handoff import (
    LIVE_SOURCE_EVENT_HANDOFF_KEY,
)
from vllm_ascend.serving_perf import (
    cold_perf_detailed_enabled,
    cold_perf_device_timing_enabled,
    cold_perf_enabled,
    is_cold_perf_request,
    log_cold_perf_event,
    mark_cold_perf_connector_requests,
)
from vllm_ascend.ops.rotary_embedding import set_cos_and_sin, update_cos_sin
from vllm_ascend.patch.worker.patch_draft_quarot import patch_load_weights
from vllm_ascend.patch.worker.patch_module import patch_torch_npu_argsort
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.sample.rejection_diagnostics import reset_stage_recorder, set_stage_recorder
from vllm_ascend.sample.rejection_sampler import AscendRejectionSampler
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.spec_decode import get_spec_decode_method
from vllm_ascend.spec_decode.draft_proposer import AscendDraftModelProposer
from vllm_ascend.spec_decode.eagle_proposer import AscendEagleProposer
from vllm_ascend.spec_decode.medusa_proposer import AscendMedusaProposer
from vllm_ascend.spec_decode.ngram_proposer import AscendNgramProposer
from vllm_ascend.spec_decode.suffix_proposer import AscendSuffixDecodingProposer
from vllm_ascend.utils import (
    StagedSFAConfigReason,
    StagedSFARouteAction,
    StagedSFARouteDecision,
    StagedSFARouteReason,
    calc_split_factor,
    check_gdn_layer,
    enable_dsa_cp,
    enable_dsa_cp_decoder,
    enable_sp,
    enable_sp_by_pass,
    global_stream,
    is_drafter_moe_model,
    is_moe_model,
    lmhead_tp_enable,
    parse_layer_idx,
    set_weight_prefetch_method,
    sparse_kv_cache_has_indexer,
    sfa_full_graph_enabled,
    staged_sfa_graph_capture_sizes,
    staged_sfa_graph_configuration_errors,
    staged_sfa_graph_configuration_reasons,
    staged_sfa_graph_configured,
)
from vllm_ascend.worker.dsa_shared_pool import reshape_dsa_shared_pool_raw
from vllm_ascend.worker.npu_input_batch import NPUInputBatch
from vllm_ascend.worker.pcp_utils import PCPManager
from vllm_ascend.worker.sfa_route_diagnostics import apply_sfa_route_with_diagnostics

from vllm_ascend.ascend_forward_context import (  # isort: skip
    MoECommType,
    StagedSFAGraphKey,
    StagedSFAQueryProfile,
    get_mc2_tokens_capacity,
    select_moe_comm_method,
    set_ascend_forward_context,
    set_mc2_mask,
    set_mc2_tokens_capacity,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer

from vllm_ascend.worker.serving_perf import (
    ServingPerfMixin,
    _COLD_PERF_SAMPLE_TRACE_CALLS,
    _COLD_PERF_SLOW_SAMPLE_MS,
    _PREFILL_PERF_INTERVAL_SECONDS,
    _log_prefill_sample,
    _sample_phase_times,
    _log_slow_sample_invocation,
    _record_sample_stage,
)

if TYPE_CHECKING:
    import xgrammar as xgr  # type: ignore[import-untyped]
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")


def _capture_live_source_event_handoff() -> None:
    """Let the connector retain an explicitly armed post-forward event."""

    forward_context = get_forward_context()
    if (
        LIVE_SOURCE_EVENT_HANDOFF_KEY
        not in forward_context.additional_kwargs
    ):
        return
    if not has_kv_transfer_group():
        forward_context.additional_kwargs.pop(LIVE_SOURCE_EVENT_HANDOFF_KEY, None)
        return

    connector = get_kv_transfer_group()
    capture = getattr(connector, "capture_live_source_event_handoff", None)
    if not callable(capture):
        # Preserve compatibility with older direct LMCache connectors that
        # expose the hook only through their worker implementation.
        engine = getattr(connector, "_lmcache_engine", None)
        capture = getattr(engine, "capture_live_source_event_handoff", None)
    if not callable(capture):
        forward_context.additional_kwargs.pop(LIVE_SOURCE_EVENT_HANDOFF_KEY, None)
        return
    try:
        capture(forward_context)
    except Exception:
        # A missing handoff must retain the established persistent fallback;
        # it must not fail an otherwise valid model execution.
        forward_context.additional_kwargs.pop(LIVE_SOURCE_EVENT_HANDOFF_KEY, None)
        logger.exception(
            "Live-source producer event capture failed; using persistent fallback"
        )


def _staged_sfa_dummy_remap_boundaries(
    seq_lens: Any,
    query_width: int,
    index_topk: int,
) -> np.ndarray:
    """Build safe synthetic remap boundaries for staged graph capture."""
    boundaries = (
        np.asarray(seq_lens, dtype=np.int32).reshape(-1)
        - int(query_width)
    )
    scratch_capacity = int(query_width) * int(index_topk)
    boundaries[boundaries < scratch_capacity] = 0
    return boundaries


# if true, allow tensor initialization and casting with internal format (e.g., NZ)
torch.npu.config.allow_internal_format = True

AttnMetadataDict: TypeAlias = dict[str, AttentionMetadata]
# list when ubatching is enabled
PerLayerAttnMetadata: TypeAlias = list[AttnMetadataDict] | AttnMetadataDict


SEQ_LEN_WITH_MAX_PA_WORKSPACE = 6144
_STAGED_SFA_ROUTE_ACTIONS = tuple(StagedSFARouteAction)


def _merge_kv_connector_outputs(
    *outputs: KVConnectorOutput,
) -> KVConnectorOutput:
    """Merge connector output without dropping same-step worker metadata."""
    merged = KVConnectorOutput.merge(*outputs)
    worker_metadata = [
        output.kv_connector_worker_meta
        for output in outputs
        if output.kv_connector_worker_meta is not None
    ]
    if worker_metadata:
        combined = worker_metadata[0]
        for metadata in worker_metadata[1:]:
            combined = combined.aggregate(metadata)
        merged.kv_connector_worker_meta = combined
    return merged


@dataclass
class GraphCaptureContext:
    stream: torch.npu.Stream


@contextmanager
def graph_capture(device: torch.device):
    """
    `graph_capture` is a context manager which should surround the code that
    is capturing the NPU graph. Its main purpose is to ensure that the
    some operations will be run after the graph is captured, before the graph
    is replayed. It returns a `GraphCaptureContext` object which contains the
    necessary data for the graph capture. Currently, it only contains the
    stream that the graph capture is running on. This stream is set to the
    current NPU stream when the context manager is entered and reset to the
    default stream when the context manager is exited. This is to ensure that
    the graph capture is running on a separate stream from the default stream,
    in order to explicitly distinguish the kernels to capture
    from other kernels possibly launched on background in the default stream.
    """
    graph_capture_context = GraphCaptureContext(torch.npu.Stream(device=device))
    stream = graph_capture_context.stream

    # we use nullcontext now
    maybe_ca_context = nullcontext()

    # ensure all initialization operations complete before attempting to
    # capture the graph on another stream
    curr_stream = torch.npu.current_stream()
    if curr_stream != stream:
        stream.wait_stream(curr_stream)

    with torch.npu.stream(stream), maybe_ca_context:
        yield graph_capture_context


def get_tp_context(drafter):
    return getattr(drafter, "tp_group_context", nullcontext())


class ExecuteModelState(NamedTuple):
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None."""

    scheduler_output: "SchedulerOutput"
    logits: torch.Tensor
    spec_decode_metadata: SpecDecodeMetadata | None
    spec_decode_common_attn_metadata: AscendCommonAttentionMetadata | None
    hidden_states: torch.Tensor
    sample_hidden_states: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    attn_metadata: "PerLayerAttnMetadata"
    positions: torch.Tensor
    ec_connector_output: "ECConnectorOutput | None"
    cudagraph_stats: CUDAGraphStat | None
    batch_desc: BatchDescriptor
    staged_sfa_graph_key: StagedSFAGraphKey | None


def _fixed_decode_layout_arrays(
    max_num_reqs: int,
    query_width: int,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute request-major CPU metadata for fixed-width decode."""
    if max_num_reqs <= 0 or query_width not in (1, 2):
        raise ValueError(
            "fixed decode layout requires positive requests and "
            f"MTP=1 or MTP=2, got requests={max_num_reqs}, "
            f"MTP={query_width}"
        )
    request_indices = np.repeat(
        np.arange(max_num_reqs, dtype=dtype),
        query_width,
    )
    position_offsets = np.tile(
        np.arange(query_width, dtype=dtype),
        max_num_reqs,
    )
    cumulative_tokens = (
        np.arange(1, max_num_reqs + 1, dtype=dtype)
        * query_width
    )
    return request_indices, position_offsets, cumulative_tokens


def _fixed_mtp_metadata_arrays(max_num_reqs: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Immutable contiguous indices for one draft plus one bonus row per request."""
    drafts = torch.arange(1, max_num_reqs + 1, dtype=torch.int32, device=device)
    targets = torch.arange(0, 2 * max_num_reqs, 2, dtype=torch.int32, device=device)
    logits = torch.arange(2 * max_num_reqs, dtype=torch.int64, device=device)
    return drafts, targets + 2, targets, targets + 1, logits.to(torch.int32), logits


def _fill_fixed_decode_positions(
    positions: np.ndarray,
    computed_tokens: np.ndarray,
    position_offsets: np.ndarray,
    num_reqs: int,
    query_width: int,
) -> None:
    """Fill request-major positions without per-step repeat/cumsum arrays."""
    if query_width not in (1, 2):
        raise ValueError(
            "fixed decode positions only support MTP=1 or MTP=2, "
            f"got MTP={query_width}"
        )
    num_tokens = num_reqs * query_width
    if (
        positions.size != num_tokens
        or computed_tokens.size < num_reqs
        or position_offsets.size < num_tokens
    ):
        raise ValueError(
            "fixed decode position buffers do not match the layout: "
            f"positions={positions.size}, computed={computed_tokens.size}, "
            f"offsets={position_offsets.size}, requests={num_reqs}, "
            f"MTP={query_width}"
        )
    positions.reshape(num_reqs, query_width)[:] = (
        computed_tokens[:num_reqs, None]
    )
    positions += position_offsets[:num_tokens]


class NPUModelRunner(ServingPerfMixin, GPUModelRunner):
    @staticmethod
    @contextmanager
    def maybe_get_kv_connector_output(
        scheduler_output: SchedulerOutput,
        defer_finalize: bool = False,
    ) -> Iterator[KVConnectorOutput | None]:
        """Defer worker metadata and cleanup until post-draft finalization."""
        if not has_kv_transfer_group():
            yield None
            return

        output = KVConnectorOutput()
        connector = get_kv_transfer_group()
        assert isinstance(connector, KVConnectorBase)
        assert scheduler_output.kv_connector_metadata is not None
        connector.bind_connector_metadata(
            scheduler_output.kv_connector_metadata
        )

        defer_clear = defer_finalize
        try:
            connector.start_load_kv(get_forward_context())
            try:
                yield output
            finally:
                if not defer_finalize:
                    connector.wait_for_save()
                output.finished_sending, output.finished_recving = (
                    connector.get_finished(scheduler_output.finished_req_ids)
                )
                output.invalid_block_ids = (
                    connector.get_block_ids_with_load_errors()
                )
                get_completed = getattr(
                    connector, "get_completed_decode_window_saves", None
                )
                if callable(get_completed):
                    output.completed_decode_window_saves = get_completed()
                output.kv_connector_stats = (
                    connector.get_kv_connector_stats()
                )
                output.kv_cache_events = (
                    connector.get_kv_connector_kv_cache_events()
                )
                if not defer_finalize:
                    output.kv_connector_worker_meta = (
                        connector.build_connector_worker_meta()
                    )
        except BaseException:
            defer_clear = False
            raise
        finally:
            if not defer_clear:
                connector.clear_connector_metadata()

    @staticmethod
    def finalize_kv_connector(
        finished_req_ids: set[str] | None = None,
    ) -> KVConnectorOutput:
        """Finalize a deferred connector lifecycle into one complete output."""
        skv.abort_active_selected_kv_steps(deferred_only=True)
        output = KVConnectorOutput()
        if not has_kv_transfer_group():
            return output
        connector = get_kv_transfer_group()
        try:
            connector.wait_for_save()
            output.finished_sending, output.finished_recving = (
                connector.get_finished(finished_req_ids or set())
            )
            output.invalid_block_ids = (
                connector.get_block_ids_with_load_errors()
            )
            get_completed = getattr(
                connector, "get_completed_decode_window_saves", None
            )
            if callable(get_completed):
                output.completed_decode_window_saves = get_completed()
            output.kv_connector_stats = connector.get_kv_connector_stats()
            output.kv_cache_events = (
                connector.get_kv_connector_kv_cache_events()
            )
            output.kv_connector_worker_meta = (
                connector.build_connector_worker_meta()
            )
            return output
        finally:
            connector.clear_connector_metadata()

    @staticmethod
    def abort_kv_connector_finalize() -> None:
        """Clear a deferred connector binding after model execution fails."""
        skv.abort_active_selected_kv_steps()
        if not has_kv_transfer_group():
            return
        try:
            get_kv_transfer_group().clear_connector_metadata()
        except Exception:
            logger.exception("Failed to abort deferred KV connector metadata")

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.dsa_decoder_dcp = getattr(vllm_config, "_dsa_decoder_dcp_policy", None) is not None
        # TODO(qcs): These manual pad and unpad for GPUModelRunner are
        # used to expand some buffers, which need to be reverted after
        # the following PR is merged:
        # https://github.com/vllm-project/vllm/pull/28988
        max_pcp_pad_tokens = (
            vllm_config.parallel_config.prefill_context_parallel_size * 2 * vllm_config.scheduler_config.max_num_seqs
        )
        vllm_config.scheduler_config.max_num_batched_tokens += max_pcp_pad_tokens
        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)

        # NOTE: For FULL mode we change +1 to +2 to reserve extra space for padding.
        # See _pad_query_start_loc_for_fia.
        self.query_start_loc = self._make_buffer(
            self.max_num_reqs + 2,  # type: ignore[has-type]
            dtype=torch.int32,
        )

        # Now, query_start_loc is padded.
        # But gdn needs an unpadded one.
        # gdn_query_start_loc is an unpadded version of query_start_loc.
        # TODO delete it if fia's check is removed.
        self._has_gdn = check_gdn_layer(vllm_config)
        if self._has_gdn:
            self.gdn_query_start_loc = self._make_buffer(
                self.max_num_reqs + 1,  # type: ignore[has-type]
                dtype=torch.int32,
            )

        vllm_config.scheduler_config.max_num_batched_tokens -= max_pcp_pad_tokens
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.dp_size = vllm_config.parallel_config.data_parallel_size
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank

        self.sampler = AscendSampler()
        self.attn_state: AscendAttentionState | None = None
        self._staged_sfa_impls: tuple[tuple[str, Any], ...] = ()
        self._staged_sfa_layer_names: tuple[str, ...] = ()
        self._sfa_full_graph = SFAFullGraph()
        self._sfa_single_agreement = None
        self._sfa_independent = None
        if envs_ascend.VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP:
            if not sfa_full_graph_enabled(vllm_config) or not envs_ascend.VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN:
                raise ValueError("shared retrieval overlap requires full graphs and shared resident planning")
            from vllm_ascend.compilation.sfa_retrieval_overlap import SharedRetrievalOverlap

            self._sfa_full_graph.retrieval_overlap = SharedRetrievalOverlap()
        self._sfa_preparation_groups = (
            preparation_error_groups(
                self.parallel_config, is_moe=is_moe_model(vllm_config),
                tp=get_tp_group(), dp=get_dp_group(), get_ep=get_ep_group,
            ) if sfa_full_graph_enabled(vllm_config) else None
        )
        self._staged_sfa_graph_capture_sizes = staged_sfa_graph_capture_sizes(
            vllm_config
        )
        # Ephemeral output of the existing batch/DP coordination pass.
        self._staged_sfa_dp_route_action: StagedSFARouteAction | None = None
        self._staged_sfa_dp_bounded_decode = True
        self._dp_batch_sync_buffers: dict[int, torch.Tensor] = {}
        self._staged_sfa_startup_capture_attempted = False
        self._profiling_cudagraph_memory = False

        # Ascend-specific configurations
        self.ascend_config = get_ascend_config()
        set_weight_prefetch_method(self.ascend_config.weight_prefetch_config)
        # Dump / PrecisionDebugger configuration now comes from AscendConfig
        dump_cfg = self.ascend_config.dump_config_path
        self.debugger = None
        if dump_cfg is not None:
            if self.model_config.enforce_eager:
                from msprobe.pytorch import PrecisionDebugger

                self.debugger = PrecisionDebugger(dump_cfg)
            else:
                raise RuntimeError("Dumping/debugging only works in eager mode.")
        # use_hybrid_blocks: if hybrid blocks is used.
        self.use_hybrid_blocks: bool = False
        self.need_accepted_tokens: bool = False

        self.is_multimodal_model = self.model_config.is_multimodal_model
        self.block_size = vllm_config.cache_config.block_size
        # Set up Attention
        self.use_sparse = hasattr(vllm_config.model_config, "hf_text_config") and hasattr(
            vllm_config.model_config.hf_text_config, "index_topk"
        )
        self.dsa_index_topk = 0
        if self.use_sparse:
            self.dsa_index_topk = int(self.model_config.hf_text_config.index_topk)
            self.sparse_head_dim = (
                self.model_config.hf_text_config.kv_lora_rank,
                self.model_config.hf_text_config.qk_rope_head_dim,
                self.model_config.hf_text_config.index_head_dim,
            )
        # DSA latent offload Route-1 pragmatic (M-B): when enabled, the SFA paged cache
        # holds only the indexer key (latent goes to the self-managed PagedLatentPool),
        # so the per-token page shrinks ~5.5x and GPU KV cache size grows.

        self.dsa_free_paged = bool(
            self.use_sparse
            and envs_ascend.VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD
            and envs_ascend.VLLM_ASCEND_DSA_OFFLOAD_FREE_PAGED
        )
        # Proper route P1: split the SFA KV into latent + indexer KV cache groups.
        self.dsa_unbundle = bool(self.use_sparse and envs_ascend.VLLM_ASCEND_DSA_UNBUNDLE)
        if self.dsa_unbundle:
            logger.info("DSA un-bundle enabled: latent and indexer use separate KV cache groups.")
        # Step A: latent and indexer become two REAL KV cache groups with separate
        # block tables and per-group block pools (the vLLM side is gated by the
        # same env var). Requires UNBUNDLE. Prerequisite for freeing latent blocks
        # at end of prefill while the indexer stays resident.
        self.dsa_two_groups = bool(self.dsa_unbundle and envs_ascend.VLLM_ASCEND_DSA_TWO_GROUPS)
        if self.dsa_two_groups:
            logger.info("DSA two-group mode enabled: separate block tables/pools for latent and indexer.")
        elif envs_ascend.VLLM_ASCEND_DSA_TWO_GROUPS:
            logger.warning("VLLM_ASCEND_DSA_TWO_GROUPS requires VLLM_ASCEND_DSA_UNBUNDLE=1; ignoring.")
        self.dsa_shared_pool = bool(
            self.dsa_two_groups and envs_ascend.VLLM_ASCEND_DSA_SHARED_POOL
        )
        if self.dsa_shared_pool:
            logger.info("DSA shared bundle pool enabled for latent/indexer KV cache.")
        elif envs_ascend.VLLM_ASCEND_DSA_SHARED_POOL:
            logger.warning(
                "VLLM_ASCEND_DSA_SHARED_POOL requires DSA_UNBUNDLE=1 and "
                "DSA_TWO_GROUPS=1; ignoring."
            )
        self.layerwise_prefill_p_node = bool(
            envs_ascend.VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE
        )
        self.layerwise_prefill_bank_count = envs_ascend.VLLM_ASCEND_LAYERWISE_PREFILL_NUM_BANKS
        if self.layerwise_prefill_p_node and not self.dsa_shared_pool:
            raise ValueError(
                "Layerwise-prefill P nodes require DSA unbundle, two groups, "
                "and the DSA shared pool"
            )
        if self.layerwise_prefill_p_node:
            logger.info(
                "Layerwise-prefill P node enabled: %d-bank global DSA slab.",
                self.layerwise_prefill_bank_count,
            )
        self.selected_kv_runtime = self._selected_kv_budget = None
        # Step B staging (1 = B2 compact-scratch decode read; 2 = +B1 freeing).
        self.dsa_shrink_latent = (
            int(envs_ascend.VLLM_ASCEND_DSA_SHRINK_LATENT) if self.dsa_two_groups else 0
        )
        if self.dsa_shrink_latent:
            logger.info("DSA shrink-latent stage %d enabled (B2 compact-scratch decode).", self.dsa_shrink_latent)
        # dsa c8
        self.use_sparse_c8_indexer = self.ascend_config.enable_sparse_c8
        self._mixed_indexer_c8_names = None
        if self.use_sparse_c8_indexer:
            self.c8_k_cache_dtype = torch.int8
            self.c8_k_scale_cache_dtype = torch.float16

        self.attn_backend = get_attn_backend(
            0,
            self.dtype,
            None,
            use_mla=self.model_config.use_mla,
            use_sparse=self.use_sparse,
            use_mm_prefix=self.model_config is not None and self.model_config.is_mm_prefix_lm,
        )

        try:
            self.dcp_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
            self.pcp_size = get_pcp_group().world_size
            self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        except Exception:
            self.dcp_size = 1
            self.dcp_rank = 0
            self.pcp_size = 1
            self.pcp_rank = 0
        if self.pcp_size > 1:
            self.model_config.max_model_len += 2 * self.pcp_size * self.max_num_reqs
        max_buffer_num_tokens = self.max_num_tokens
        if self.dsa_decoder_dcp:
            dcp = get_dcp_group()
            if self.dcp_size != self.parallel_config.decode_context_parallel_size or dcp.ranks != get_tp_group().ranks:
                raise RuntimeError("Decoder DCP and TP must use the same ordered local ranks")
            logger.info(
                "Decoder DCP cache: ranks=%s rank=%d block=%d latent_span=%d indexer_span=%d",
                dcp.ranks, self.dcp_rank, self.block_size, self.block_size * self.dcp_size, self.block_size,
            )
        if self.use_cp:
            max_buffer_num_tokens = self.max_num_tokens + self.max_num_reqs * 2 * self.pcp_size
            self.pcp_manager = PCPManager(
                self.pcp_size,
                self.pcp_rank,
                self.dcp_size,
                self.dcp_rank,
                max_buffer_num_tokens,
                self.max_num_reqs,
                self.device,
                self.vllm_config,
                self.use_async_scheduling,
                self.pin_memory,
                self.use_sparse,
            )
            # TODO(zhenwenqi) after https://github.com/vllm-project/vllm/pull/28988 is merged, we can delete this
            self.input_ids = self._make_buffer(max_buffer_num_tokens, dtype=torch.int32)
            self.positions = self._make_buffer(max_buffer_num_tokens, dtype=torch.int64)

        self._set_up_drafter()

        # kv role
        self.is_kv_producer = False
        self.is_kv_consumer = False
        if vllm_config.kv_transfer_config is not None:
            self.is_kv_producer = vllm_config.kv_transfer_config.is_kv_producer
            self.is_kv_consumer = vllm_config.kv_transfer_config.is_kv_consumer
        self._production_sample_perf = cold_perf_enabled() and not cold_perf_detailed_enabled()
        self._prefill_sample_perf = (
            cold_perf_enabled() and self.is_kv_producer and get_tp_group().rank_in_group == 0
        )
        self._prefill_sample_perf_next = 0.0

        set_cos_and_sin(vllm_config, self.max_num_reqs, self.uniform_decode_query_len, self.dtype, self.device)
        set_mc2_tokens_capacity(vllm_config, self.max_num_reqs, self.uniform_decode_query_len)
        set_mc2_mask(vllm_config, self.device)
        # Model topology, drafter shape and MC2 allocation are fixed at startup.
        # Do not rediscover the recovery communication contract every step.
        self._dp_metadata_skip = (
            self._can_skip_dp_metadata(False),
            self._can_skip_dp_metadata(True)
            if (self.speculative_config is not None
                and self.speculative_config.draft_model_config is not None) else False,
        )
        if (getattr(vllm_config.scheduler_config, "mc2_recovery_token_budget", None)
                and max(self.compilation_config.cudagraph_capture_sizes or (0,)) > get_mc2_tokens_capacity()):
            raise ValueError("Graph padding exceeds the bounded MC2 allocation")
        self.decode_threshold = 1 + (self.speculative_config.num_speculative_tokens if self.speculative_config else 0)
        if self.decode_threshold in (1, 2):
            (
                self._fixed_decode_req_indices,
                self._fixed_decode_position_offsets,
                self._fixed_decode_cu_num_tokens,
            ) = _fixed_decode_layout_arrays(
                self.max_num_reqs,
                self.decode_threshold,
                self.arange_np.dtype,
            )
        else:
            self._fixed_decode_req_indices = None
            self._fixed_decode_position_offsets = None
            self._fixed_decode_cu_num_tokens = None

        self._fixed_mtp_metadata = (
            _fixed_mtp_metadata_arrays(self.max_num_reqs, self.device)
            if self.speculative_config and self.speculative_config.method == "mtp"
            and self.decode_threshold == 2 and not self.use_cp else None
        )

        self.use_aclgraph = self._use_aclgraph()

        eplb_config = self.ascend_config.eplb_config
        self.dynamic_eplb = eplb_config.dynamic_eplb
        self.eplb_enable = self.dynamic_eplb or (eplb_config.expert_map_path is not None)
        if self.dynamic_eplb:
            self.is_eplb_warmuped = False
            self.policy_type = eplb_config.eplb_policy_type
            self.eplb_loader = D2DExpertWeightLoader()
            self.manager = Manager()
            self.shared_dict = self.manager.dict({"expert_map": None, "moe_load": None, "expert_maps": None})
            self.eplb_process = EplbProcess(shared_dict=self.shared_dict, policy_type=self.policy_type, enable_d2d=True)
            self.process = self.eplb_process._launch_process()
            self.eplb_updator = EplbUpdator(eplb_config, self.eplb_loader, self.eplb_process, self.process)
        # Input Batch
        # NOTE(Chen): Ideally, we should initialize the input batch inside
        # `initialize_kv_cache` based on the kv cache config. However, as in
        # https://github.com/vllm-project/vllm/pull/18298, due to some unknown
        # reasons, we have to initialize the input batch before `load_model`,
        # quantization + weight offloading will fail otherwise. As a temporary
        # solution, we initialize the input batch here, and re-initialize it
        # in `initialize_kv_cache` if the block_sizes here is different from
        # the block_sizes in the kv cache config.
        self.input_batch = NPUInputBatch(
            max_num_reqs=self.max_num_reqs,
            max_model_len=max(self.model_config.max_model_len, self.max_encoder_len),
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[self.block_size],
            kernel_block_sizes=[[self.cache_config.block_size]],
            is_spec_decode=bool(self.vllm_config.speculative_config),
            logitsprocs=build_logitsprocs(
                self.vllm_config,
                self.device,
                self.pin_memory,
                self.is_pooling_model,
                self.vllm_config.model_config.logits_processors,
            ),
            is_pooling_model=self.is_pooling_model,
            num_speculative_tokens=(
                self.vllm_config.speculative_config.num_speculative_tokens if self.vllm_config.speculative_config else 0
            ),
            cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
        )
        self.num_draft_tokens = self._make_buffer(self.max_num_reqs, dtype=torch.int32)
        # here we use int32
        self.sampled_token_ids_pinned_cpu = torch.empty(
            (self.max_num_reqs, 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        # for cleancode , actually the three attrs is defined in gpu_model_runner
        self.execute_model_state: ExecuteModelState | None = None
        # None in the first PP rank. The rest are set after load_model.
        self.intermediate_tensors: IntermediateTensors | None = None
        self.reorder_batch_threshold: int | None = None
        self.long_seq_metadata = None
        self.query_lens: torch.Tensor | None = None
        self.cpu_slot_mapping = None
        self.sampling_done_event: torch.npu.Event | None = None

        # self.cudagraph_batch_sizes sorts in ascending order.
        if (
            self.compilation_config.cudagraph_capture_sizes
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            self.cudagraph_batch_sizes = sorted(self.compilation_config.cudagraph_capture_sizes)
        else:
            self.cudagraph_batch_sizes = []
        self.mamba_state_idx: dict[str, int] = {}
        self._mamba_copy_bufs: mamba_utils.MambaCopyBuffers | None = None
        # The disabled path still uses compact scratch, but retrieves the
        # complete split-boundary union.
        self.dsa_resident_cache = bool(
            self.dsa_shrink_latent
            and envs_ascend.VLLM_ASCEND_DSA_RESIDENT_CACHE
        )
        self._prompt_prewarm_tokens = self._get_prompt_prewarm_tokens()
        self._prompt_prewarm_attempted: dict[str, tuple[int, int]] = {}
        self._fixed_prompt_blocks = 0
        self._prompt_prewarm_states: tuple[SortedResidentState, ...] = ()
        self._resident_state_registry: ResidentRequestStateRegistry | None = None
        self._shared_resident_groups: list[SharedResidentPlan] = []
        self._shared_resident_failed = False
        self._resident_state_indices = None
        self._resident_state_generations = None
        self._resident_scratch_capacity = (
            self.decode_threshold * self.dsa_index_topk
        )
        if self.dsa_resident_cache:
            if not (
                0
                < self._resident_scratch_capacity
                < MAX_INT16_SCRATCH_CAPACITY
            ):
                raise ValueError(
                    "resident sparse cache stores scratch slots in signed "
                    "int16 and requires 0 < MTP * index_topk < "
                    f"{MAX_INT16_SCRATCH_CAPACITY}; got "
                    f"{self._resident_scratch_capacity}"
                )
            self._resident_state_registry = ResidentRequestStateRegistry(
                self.max_num_reqs
            )
            self._resident_state_indices = self._make_buffer(
                self.max_num_reqs, dtype=torch.int32
            )
            self._resident_state_generations = self._make_buffer(
                self.max_num_reqs, dtype=torch.int64
            )
            logger.info(
                "DSA sorted resident scratch reuse enabled: capacity=%d, "
                "state_slots=%d.",
                self._resident_scratch_capacity,
                self.max_num_reqs,
            )

    @property
    def use_cp(self) -> bool:
        return self.pcp_size * self.dcp_size > 1 and not self.dsa_decoder_dcp

    def _init_device_properties(self) -> None:
        self.num_sms = None

    def _sync_device(self) -> None:
        torch.npu.synchronize()

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        prewarming = bool(getattr(self, "_prompt_prewarm_states", ()))
        if prewarming:
            for req_id in scheduler_output.finished_req_ids:
                self._prompt_prewarm_attempted.pop(req_id, None)
        if self._sfa_full_graph is not None:
            self._sfa_full_graph.release_requests(scheduler_output.finished_req_ids)
        registry = self._resident_state_registry
        if registry is not None:
            registry.release(tuple(scheduler_output.finished_req_ids))
            if (self._shared_resident_groups or prewarming) and scheduler_output.preempted_req_ids:
                # A resumed request can receive the same block IDs with new
                # contents. The allocation signature alone cannot detect that.
                registry.invalidate(scheduler_output.preempted_req_ids)
        super()._update_states(scheduler_output)

    def _get_prompt_prewarm_tokens(self) -> int:
        budget = envs_ascend.VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS
        if budget < 0:
            raise ValueError("VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS must be non-negative")
        if budget or self.dsa_decoder_dcp:
            return min(budget, self.max_model_len)
        budget = envs_ascend.VLLM_ASCEND_DSA_PROMPT_TAIL_PREWARM_TOKENS
        if budget < 0:
            raise ValueError("VLLM_ASCEND_DSA_PROMPT_TAIL_PREWARM_TOKENS must be non-negative")
        return budget

    def _prewarm_prompt_kv(self, scheduler_output, route, attn_metadata) -> None:
        """Warm only the first eligible real decode, outside model/graph execution."""
        requests = self.input_batch.req_ids[:self.input_batch.num_reqs]
        pending = []
        for row, req_id in enumerate(requests):
            state_row = int(self._resident_state_indices.np[row])
            if state_row < 0:
                continue
            binding = (state_row, int(self._resident_state_generations.np[row]))
            previous = self._prompt_prewarm_attempted.get(req_id)
            if previous is None or (self._fixed_prompt_blocks and previous != binding):
                pending.append((row, req_id, binding))
        if not pending:
            return
        if self.dsa_decoder_dcp:
            compact = scheduler_output.dsa_dcp_compact_req_ids
            frontiers = {
                req_id: int(self._dsa_dcp_boundaries.np[self.query_start_loc.np[row]])
                for row, req_id, _ in pending if req_id in compact
            }
        else:
            from vllm_ascend.worker.prompt_tail_prewarm import non_dcp_prompt_tail_frontiers

            frontiers = non_dcp_prompt_tail_frontiers(self, scheduler_output, route, attn_metadata)
        table = self.input_batch.block_table[0]
        for row, req_id, binding in pending:
            frontier = min(frontiers.get(req_id, 0), int(self.input_batch.num_computed_tokens_cpu[row]))
            if frontier <= 0:
                continue
            prompt_len = int(self.input_batch.num_prompt_tokens[row])
            if self._fixed_prompt_blocks:
                first = self._fixed_prompt_start_block
                first_slot = first * table.block_size
                max_rows = None
                if not self.dsa_decoder_dcp:
                    # Local live rows use their original table indices.
                    max_rows = frontier - first_slot
                    if max_rows <= 0:
                        continue
                plan = plan_fixed_prompt(
                    prompt_len, frontier, self._prompt_prewarm_tokens, table.block_size, self.dcp_size, self.dcp_rank,
                    table.block_table.np[row, first:first + self._fixed_prompt_blocks], first_slot, max_rows=max_rows,
                )
                self._prompt_prewarm_attempted[req_id] = binding
                if not plan.num_rows:
                    continue
                connector = get_kv_transfer_group()
                prewarm = getattr(connector, "prewarm_fixed_prompt", None)
                if prewarm is not None:
                    copied = prewarm(req_id, plan)
                else:
                    copied = connector.prewarm_prompt_tail(req_id, *plan.token_rows())
                if not copied:
                    continue
                publish_fixed_prompt(self._prompt_prewarm_states, *binding, plan.ranges)
                log_cold_perf_event(
                    "decoder_fixed_prompt_prewarm", request_id=req_id, require_active=False,
                    budget=self._prompt_prewarm_tokens, head_rows=plan.ranges.head_end,
                    tail_rows=plan.num_rows - plan.ranges.head_end, dcp_rank=self.dcp_rank,
                )
            else:
                positions, target_slots = prompt_tail_layout(
                    prompt_len, frontier, self._prompt_prewarm_tokens, self._prompt_prewarm_capacity,
                    table.block_size, self.dcp_size, self.dcp_rank, table.block_table.np[row],
                )
                self._prompt_prewarm_attempted[req_id] = binding
                if not positions or not get_kv_transfer_group().prewarm_prompt_tail(req_id, positions, target_slots):
                    continue
                seed_prompt_tail(self._prompt_prewarm_states, *binding, positions)
                log_cold_perf_event(
                    "decoder_prompt_tail_prewarm", request_id=req_id, require_active=False,
                    window=self._prompt_prewarm_tokens, local_rows=len(positions), dcp_rank=self.dcp_rank,
                )

    def _reject_work_after_preemption_failure(self, *args, **kwargs):
        """Poison queued execution only after a capture/drain failure."""
        raise RuntimeError("A prior preemption failed; refusing queued model work before block reuse")

    def _prepare_sfa_dcp_batch(
        self, num_reqs: int, num_tokens: int, padded_tokens: int,
        scheduler_output: SchedulerOutput | None,
        *, graph_key: StagedSFAGraphKey | None = None,
        graph_frontiers: tuple[int, ...] | None = None,
    ) -> tuple[DcpSFABatch, tuple[int, ...]]:
        lengths = self._dsa_dcp_seq_lens
        origins = self._dsa_dcp_origins
        requests = self.input_batch.req_ids[:num_reqs]
        compact = scheduler_output.dsa_dcp_compact_req_ids if scheduler_output is not None else None
        request_capacity = graph_key.request_capacity if graph_key is not None else num_reqs
        if scheduler_output is None:
            origins.np[:num_reqs].fill(0)
        origins.np[num_reqs:request_capacity].fill(0)
        origin_view = origins.copy_to_gpu(request_capacity)
        lengths.np[:num_reqs] = dcp_local_seq_lens(
            self.seq_lens.np[:num_reqs], origins.np[:num_reqs],
            self.block_size, self.dcp_size, self.dcp_rank,
        )
        lengths.np[num_reqs:request_capacity].fill(0)
        counts = self._dsa_dcp_counts[:padded_tokens]
        planner_counts = counts
        rows = boundary = packed_rows = None
        frontiers = [0] * num_reqs
        compact_ids = [req for req in requests if compact and req in compact]
        if graph_frontiers is not None:
            by_id = dict(zip(requests, graph_frontiers, strict=True))
            compact_set = set(compact_ids)
            if any((end > 0) != (req in compact_set) for req, end in by_id.items()):
                raise RuntimeError("DCP graph source coverage disagrees with its table layout")
        elif compact_ids:
            metadata = unwrap_staged_sfa_connector_metadata(scheduler_output.kv_connector_metadata)
            reason, proved, _ = staged_sfa_metadata_sparse_route(metadata, compact_ids)
            if reason != StagedSFARouteReason.ELIGIBLE or any(end <= 0 for end in proved):
                raise RuntimeError(f"DCP compact source coverage is unavailable: {reason.value}")
            by_id = dict(zip(compact_ids, proved, strict=True))
        else:
            by_id = {}
        if graph_key is not None or compact_ids:
            qsl = self.query_start_loc.np[:num_reqs + 1]
            width = self.decode_threshold
            uniform = num_tokens == padded_tokens and np.all(np.diff(qsl) == width)
            row_cpu = self._dsa_dcp_rows.np[:padded_tokens]
            split_cpu = self._dsa_dcp_boundaries.np[:padded_tokens]
            row_cpu.fill(-1)
            split_cpu.fill(0)
            compact_rows = []
            for row in range(num_reqs):
                start, end = int(qsl[row]), int(qsl[row + 1])
                frontier = frontiers[row] = by_id.get(requests[row], 0) if by_id else 0
                if frontier and not 0 < end - start <= width:
                    raise RuntimeError("DCP compact requests exceed the resident planner width")
                if graph_key is not None or uniform or frontier:
                    row_cpu[start:end] = row
                    split_cpu[start:end] = frontier
                if (graph_key is not None or frontier) and not uniform:
                    compact_rows.extend(range(start, end))
            rows = self._dsa_dcp_rows.copy_to_gpu(padded_tokens)
            boundary = self._dsa_dcp_boundaries.copy_to_gpu(padded_tokens)
            if not uniform:
                self._dsa_dcp_compact_rows.np[:len(compact_rows)] = compact_rows
                packed_rows = self._dsa_dcp_compact_rows.copy_to_gpu(len(compact_rows))
            if (
                (graph_key is None and not uniform)
                or (graph_key is not None and graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED)
            ):
                planner_counts = self._dsa_dcp_planner_counts[:request_capacity * width]
        return DcpSFABatch(
            ResidentDcpLayout(self.dcp_size, self.dcp_rank, origin_view, planner_counts),
            lengths.copy_to_gpu(request_capacity), self.positions.gpu[:padded_tokens],
            self._dsa_dcp_topk[:padded_tokens], counts,
            (self._dsa_dcp_topk[:num_reqs, 0, :0],
             self._dsa_dcp_zero_counts[:num_reqs], self._dsa_dcp_empty_slots[:num_reqs]),
            rows, boundary, packed_rows,
        ), tuple(frontiers)

    def _prepare_resident_request_state(
        self,
        *,
        num_reqs: int,
        num_reqs_padded: int,
        is_dummy: bool,
        resident_compatible: bool = True,
        remap_frontiers: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, Any, Any]:
        registry = self._resident_state_registry
        indices = self._resident_state_indices
        generations = self._resident_state_generations
        if registry is None or indices is None or generations is None:
            return None, None, None, None

        indices.np[:num_reqs_padded].fill(-1)
        generations.np[:num_reqs_padded].fill(-1)
        if not is_dummy and num_reqs:
            request_ids = tuple(self.input_batch.req_ids[:num_reqs])
            if any(request_id is None for request_id in request_ids):
                raise RuntimeError(
                    "resident sparse cache received an empty request id"
                )
            if remap_frontiers is not None and len(remap_frontiers) != num_reqs:
                raise RuntimeError(
                    "resident sparse cache remap frontier count differs from "
                    f"the active request count: {len(remap_frontiers)} != "
                    f"{num_reqs}"
                )
            if not resident_compatible:
                # Generic decode/prefill unions may overwrite scratch without
                # updating sorted state. The next resident step must be cold.
                registry.invalidate(request_ids)  # type: ignore[arg-type]
            block_table = self.input_batch.block_table[0]
            scratch_blocks = cdiv(
                self._resident_scratch_capacity,
                block_table.block_size,
            )
            resident_blocks = scratch_blocks
            if self._fixed_prompt_blocks:
                resident_blocks = self._fixed_prompt_start_block + self._fixed_prompt_blocks
            eligible_rows = []
            eligible_request_ids = []
            inactive_request_ids = []
            signatures = []
            for row in range(num_reqs):
                remap_frontier = (
                    remap_frontiers[row]
                    if remap_frontiers is not None
                    else None
                )
                if remap_frontier == 0:
                    # A zero boundary is the no-remap path even if the block
                    # allocator has already materialized the full prefix.
                    inactive_request_ids.append(request_ids[row])
                    continue
                signature_blocks = resident_blocks
                if self._fixed_prompt_blocks and not self.dsa_decoder_dcp:
                    # A short local prefix can grow one bundle at a time.
                    signature_blocks = max(scratch_blocks, min(resident_blocks, block_table.num_blocks_per_row[row]))
                if block_table.num_blocks_per_row[row] < signature_blocks:
                    if remap_frontier is not None:
                        raise RuntimeError(
                            "resident sparse cache received a nonzero remap "
                            "frontier without a complete scratch prefix for "
                            f"request row {row}: frontier="
                            f"{remap_frontier}, needs {signature_blocks} "
                            "blocks, has "
                            f"{block_table.num_blocks_per_row[row]}"
                        )
                    inactive_request_ids.append(request_ids[row])
                    continue
                eligible_rows.append(row)
                eligible_request_ids.append(request_ids[row])
                # Snapshot page IDs without creating a Python integer per page.
                signatures.append(block_table.block_table.np[row, :signature_blocks].tobytes())
            if resident_compatible and inactive_request_ids:
                # If a preempted/restarted request used to own a resident row,
                # make a later zero-to-nonzero boundary transition cold even
                # when the allocator reuses the same physical block ids.
                registry.invalidate(inactive_request_ids)  # type: ignore[arg-type]
            if resident_compatible and eligible_rows:
                state_rows, state_generations = registry.bind(
                    eligible_request_ids,  # type: ignore[arg-type]
                    signatures,
                )
                indices.np[eligible_rows] = state_rows
                generations.np[eligible_rows] = state_generations

        indices.copy_to_gpu(num_reqs_padded)
        generations.copy_to_gpu(num_reqs_padded)
        return (
            indices.gpu[:num_reqs_padded],
            generations.gpu[:num_reqs_padded],
            indices.np[:num_reqs_padded],
            generations.np[:num_reqs_padded],
        )

    def _set_up_drafter(self):
        # Set up speculative decoding.
        self.drafter: (
            AscendNgramProposer
            | AscendEagleProposer
            | AscendDraftModelProposer
            | AscendSuffixDecodingProposer
            | AscendMedusaProposer
            | None
        ) = None
        self.actual_seq_lengths_q: list[int] = []
        self.decode_token_per_req = 1
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            assert spec_token_num > 0
            self.decode_token_per_req = 1 + spec_token_num
            if get_pp_group().is_last_rank:
                self.drafter = self._get_drafter()
                if self.speculative_config.method == "eagle3":
                    assert isinstance(self.drafter, AscendEagleProposer)
                    self.use_aux_hidden_state_outputs = self.drafter.eagle3_use_aux_hidden_state
                self.rejection_sampler = AscendRejectionSampler(self.sampler)
        self.discard_request_indices = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
        self.num_discarded_requests = 0

    def _get_drafter(self):
        return get_spec_decode_method(self.speculative_config.method, self.vllm_config, self.device, self)

    def _use_aclgraph(self) -> bool:
        return (
            self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and self.compilation_config.mode == CompilationMode.VLLM_COMPILE
            and not self.model_config.enforce_eager
        )

    def _skip_all_reduce_across_dp_group(self, is_draft_model=False) -> bool:
        return self._dp_metadata_skip[is_draft_model]

    def _can_skip_dp_metadata(self, is_draft_model=False) -> bool:
        """
        Decide whether to skip the all-reduce across the data-parallel (DP) group.

        Skipping is applicable for all dense models and for moe models only on ranks
        that act as KV consumers. We skip the DP all-reduce when either:
        - Both the prefill and decode communication methods are MC2 (or FUSED_MC2), or
        - Decode requires MC2 and the scheduler enforces the MC2 recovery bound.
        """
        # For dense models, since we don't actually need dp communication, we simply skip it.
        # This usually happens when main model is moe while eagle draft model is dense.
        is_context_moe_model = (
            is_drafter_moe_model(self.vllm_config) if is_draft_model else is_moe_model(self.vllm_config)
        )
        if not is_context_moe_model:
            return True

        # Only applicable to MoE models on KV consumer ranks.
        if not self.is_kv_consumer:
            return False

        def needs_mc2(num_tokens: int) -> bool:
            return select_moe_comm_method(num_tokens, self.vllm_config, is_draft_model) in {
                MoECommType.MC2, MoECommType.FUSED_MC2
            }

        # Determine whether decode must use MC2. Use max cudagraph capture size
        # if available, otherwise use the maximal uniform decode token count.
        if self.compilation_config.cudagraph_capture_sizes:
            potential_max_tokens = self.compilation_config.max_cudagraph_capture_size
        else:
            potential_max_tokens = self.max_num_reqs * self.uniform_decode_query_len
        decode_must_use_mc2 = needs_mc2(potential_max_tokens)

        # For prefill, use the scheduler's max_num_batched_tokens for a single
        # batch.
        prefill_must_use_mc2 = needs_mc2(self.vllm_config.scheduler_config.max_num_batched_tokens)

        # A recompute scheduler can still recover locally with kv_both. Only
        # its explicit token bound justifies skipping DP agreement for recovery.
        recovery_budget = getattr(self.vllm_config.scheduler_config, "mc2_recovery_token_budget", None)
        scheduler_cls = self.vllm_config.scheduler_config.scheduler_cls
        if isinstance(scheduler_cls, type):
            scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__name__}"
        bounded_recovery = (
            recovery_budget is not None
            and scheduler_cls in (
                "vllm_ascend.core.recompute_scheduler.RecomputeScheduler",
                "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler",
            )
            and 0 < recovery_budget <= get_mc2_tokens_capacity()
            and needs_mc2(recovery_budget)
            and self.pcp_size == 1
            and (self.dcp_size == 1 or getattr(self, "dsa_decoder_dcp", False))
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.parallel_config.enable_dbo
            and not getattr(getattr(self, "drafter", None), "needs_extra_input_slots", False)
        )
        return decode_must_use_mc2 and (prefill_must_use_mc2 or bounded_recovery)

    def _sync_metadata_across_dp(
        self, num_tokens: int, with_prefill: bool = False, is_draft_model: bool = False
    ) -> tuple[int, torch.Tensor | None, bool]:
        # TODO: In vLLM, the only thing that needs to be synced is num_tokens, but in
        # our case, we still need to sync the other two flags as well. So we need to
        # include them in the all_reduce operation, and more over, we CANNOT skip it
        # even if we are running in eager mode, which harms performance.
        # FIXME: Restore the `or self.vllm_config.model_config.enforce_eager` here
        # immediately once the other two flags are no longer needed.
        if self.dp_size == 1:
            return num_tokens, None, with_prefill

        independent = getattr(self, "_sfa_independent", None)
        if independent is not None:
            counts = independent.agree(
                num_tokens, int(with_prefill), 0, False, draft=is_draft_model,
                requests=self.input_batch.num_reqs,
            )
            return num_tokens, counts, with_prefill

        if self._skip_all_reduce_across_dp_group(is_draft_model):
            num_tokens_after_padding = torch.tensor([num_tokens] * self.dp_size, device="cpu", dtype=torch.int32)
            return num_tokens, num_tokens_after_padding, with_prefill

        # Sync num_tokens, with_prefill across dp ranks
        num_tokens_tensor = torch.tensor(
            [num_tokens if i == self.dp_rank else 0 for i in range(self.dp_size)], dtype=torch.int32, device="cpu"
        )

        flags_tensor = torch.tensor([int(with_prefill)], dtype=torch.int32, device="cpu")

        packed_tensor = torch.cat([num_tokens_tensor, flags_tensor])
        # use cpu_group to avoid cpu synchronization issue.
        # it can be overlapped with main moell execution on npu.
        dist.all_reduce(packed_tensor, group=get_dp_group().cpu_group)

        # Unpack the results
        num_tokens_across_dp = packed_tensor[:-1]
        synced_flags = packed_tensor[-1:]
        max_tokens_across_dp = torch.max(num_tokens_across_dp).item()
        global_with_prefill = bool(synced_flags[0])

        # Create a tensor for num_tokens_after_padding
        num_tokens_after_padding = torch.tensor([max_tokens_across_dp] * self.dp_size, device="cpu", dtype=torch.int32)

        return max_tokens_across_dp, num_tokens_after_padding, global_with_prefill

    def get_model(self) -> nn.Module:
        # get raw model out of the aclgraph wrapper.
        if isinstance(self.model, ACLGraphWrapper):
            return self.model.unwrap()
        return self.model

    def _pad_query_start_loc_for_fia(
        self,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_desc_num_reqs: int | None = None,
        full_graph: bool = False,
    ) -> int:
        """
        This function is only designed to satisfied the constraint that when the layout is TND,
        the first dimension of `hidden_states` must equal the last element of `actual_seq_lengths_q`.
        """
        # TODO: need refactor later, related to vllm PR #34043 this pr delete func
        # relax_for_mixed_batch_cudagraphs, num_reqs no longer equals the actual number of requests.
        if cudagraph_runtime_mode == CUDAGraphMode.FULL and \
            self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs_padded = num_reqs
        else:
            num_reqs_padded = batch_desc_num_reqs if batch_desc_num_reqs is not None else num_reqs

        if full_graph:
            # Bounded layout only; uniform full graphs use the original path
            # below. Keep true Q1/Q2 lengths. The builder adds a separate dummy
            # attention sequence for trailing token padding, never extending
            # the last real request (which would change causal attention).
            self.query_start_loc.np[num_reqs + 1:num_reqs_padded + 1] = self.query_start_loc.np[num_reqs]
            self.query_start_loc.copy_to_gpu()
            return num_reqs_padded
        if num_tokens_padded == num_reqs_padded * self.uniform_decode_query_len:
            # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
            assert num_reqs <= num_reqs_padded

            if num_reqs < num_reqs_padded:
                last_loc = self.query_start_loc.np[num_reqs]
                self.query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
                    self.arange_np[1 : num_reqs_padded + 1 - num_reqs] * self.uniform_decode_query_len + last_loc
                )
                self.query_start_loc.copy_to_gpu()
        else:
            # Mixed-batch case: num_reqs must equal num_reqs_padded
            assert num_reqs == num_reqs_padded

            # Insert a dummy request instead of setting query_start_loc[num_reqs] = num_tokens_padded directly
            self.query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
            num_reqs_padded = num_reqs_padded + 1
            self.query_start_loc.copy_to_gpu()

        return num_reqs_padded

    @staticmethod
    def _fia_request_capacity(
        staged_sfa_graph_key: StagedSFAGraphKey | None,
        batch_desc: BatchDescriptor,
    ) -> int | None:
        """Return the request, rather than token, capacity for FIA padding."""
        if staged_sfa_graph_key is not None:
            return staged_sfa_graph_key.request_capacity
        return batch_desc.num_reqs

    def _refresh_layerwise_prefill_block_tables(self):
        """Rebuild the shadow-bank table in current request-row order."""
        tables = getattr(
            self.input_batch,
            "layerwise_prefill_block_tables",
            (self.input_batch.block_table,),
        )
        if not self.layerwise_prefill_p_node:
            return tables
        if len(tables) != self.layerwise_prefill_bank_count:
            raise RuntimeError(
                "Layerwise-prefill block table count differs from the configured bank count"
            )

        for req_index, req_id in enumerate(self.input_batch.req_ids):
            request = self.requests[req_id]
            if (
                request.block_allocation_mode
                != DSABlockAllocationMode.PREFILL_CHILD
            ):
                raise RuntimeError(
                    "Layerwise-prefill request has the wrong allocation mode: "
                    f"request_id={req_id}, "
                    f"mode={request.block_allocation_mode}"
                )
            bank_ids = request.block_ids_by_bank
            if (
                bank_ids is None
                or len(bank_ids) != self.layerwise_prefill_bank_count
            ):
                raise RuntimeError(
                    "Layerwise-prefill request is missing its configured physical "
                    f"block banks: request_id={req_id}"
                )
            if bank_ids[0] != request.block_ids:
                raise RuntimeError(
                    "Layerwise-prefill primary block table differs from bank 0: "
                    f"request_id={req_id}"
                )
            for bank in range(1, self.layerwise_prefill_bank_count):
                tables[bank].add_row(bank_ids[bank], req_index)
        return tables

    def _layerwise_prefill_refs(self) -> dict[str, PrefillLayerRef]:
        refs = getattr(self, "_lp_layer_refs", None)
        if refs is not None:
            return refs
        groups = self.kv_cache_config.kv_cache_groups
        if len(groups) != 2:
            raise RuntimeError(
                "Layerwise-prefill P node requires exactly two KV groups"
            )
        latent_group = max(
            groups, key=lambda g: g.kv_cache_spec.page_size_bytes
        )
        indexer_group = min(
            groups, key=lambda g: g.kv_cache_spec.page_size_bytes
        )
        refs = dict(
            build_prefill_layer_refs(
                latent_group.layer_names,
                indexer_group.layer_names,
                bank_count=self.layerwise_prefill_bank_count,
            )
        )
        self._lp_layer_refs = refs
        return refs

    def _layerwise_prefill_common_attn_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        block_table_gid: int,
        block_table_bank: int,
        indexer_bank: int | None,
        block_table_getter: Any,
    ) -> CommonAttentionMetadata:
        """Copy common metadata and select the physical bank per KV group.

        The LATENT and INDEXER groups rotate independently, so the caller
        resolves each sibling's own bank instead of reusing one bank for both.
        """
        layer_cm = copy(common_attn_metadata)
        (
            layer_cm.block_table_tensor,
            layer_cm.slot_mapping,
        ) = block_table_getter(block_table_gid, block_table_bank)
        if indexer_bank is not None:
            (
                layer_cm.indexer_block_table_tensor,
                layer_cm.indexer_slot_mapping,
            ) = block_table_getter(1, indexer_bank)
        else:
            layer_cm.indexer_block_table_tensor = None
            layer_cm.indexer_slot_mapping = None
        return layer_cm

    def _layerwise_prefill_indexer_sibling(self, layer_name: str) -> str:
        return layer_name.rsplit(".", 1)[0] + ".indexer.k_cache"

    def _prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[torch.Tensor, SpecDecodeMetadata | None, int]:
        """
        :return: tuple[
            logits_indices,
            spec_decode_metadata,
            total_num_scheduled_tokens,
        ]
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0

        # OPTIMIZATION: Start copying the block table first.
        # This way, we can overlap the copy with the following CPU operations.
        if self.layerwise_prefill_p_node:
            block_tables_by_bank = self._refresh_layerwise_prefill_block_tables()
            for block_table in block_tables_by_bank:
                block_table.commit_block_table(num_reqs)
        else:
            self.input_batch.block_table.commit_block_table(num_reqs)

        # Get the attention state.
        if not scheduler_output.scheduled_spec_decode_tokens:
            num_valid_tokens = num_scheduled_tokens
        else:
            num_valid_tokens = np.array(
                [
                    scheduler_output.num_scheduled_tokens[i]
                    - len(scheduler_output.scheduled_spec_decode_tokens.get(i, []))
                    for i in self.input_batch.req_ids
                ],
                dtype=np.int32,
            )
        attn_state = self._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)

        # Determine if it's a splitfuse batch
        with_prefill = attn_state not in [AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding]
        self.with_prefill = with_prefill

        # Get positions.
        positions_np = self.positions.np[:total_num_scheduled_tokens]
        fixed_decode_width = (
            1
            if attn_state == AscendAttentionState.DecodeOnly
            else self.decode_threshold
            if attn_state == AscendAttentionState.SpecDecoding
            else 0
        )
        uniform_fixed_decode = (
            not self.use_cp
            and fixed_decode_width in (1, 2)
            and total_num_scheduled_tokens
            == num_reqs * fixed_decode_width
            and np.all(
                num_scheduled_tokens[:num_reqs]
                == fixed_decode_width
            )
        )
        if uniform_fixed_decode:
            if fixed_decode_width == 1:
                req_indices = self.arange_np[:num_reqs]
                cu_num_tokens = self.arange_np[1 : num_reqs + 1]
                positions_np[:] = (
                    self.input_batch.num_computed_tokens_cpu[:num_reqs]
                )
            else:
                assert self._fixed_decode_req_indices is not None
                assert self._fixed_decode_position_offsets is not None
                assert self._fixed_decode_cu_num_tokens is not None
                req_indices = self._fixed_decode_req_indices[
                    :total_num_scheduled_tokens
                ]
                cu_num_tokens = self._fixed_decode_cu_num_tokens[
                    :num_reqs
                ]
                _fill_fixed_decode_positions(
                    positions_np,
                    self.input_batch.num_computed_tokens_cpu,
                    self._fixed_decode_position_offsets,
                    num_reqs,
                    fixed_decode_width,
                )
        else:
            req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
            cu_num_tokens, arange = self._get_cumsum_and_arange(num_scheduled_tokens)
            np.add(self.input_batch.num_computed_tokens_cpu[req_indices], arange, out=positions_np)

        if self.layerwise_prefill_p_node:
            for block_table in block_tables_by_bank:
                block_table.compute_slot_mapping(req_indices, positions_np)
                block_table.commit_slot_mapping(total_num_scheduled_tokens)
        elif self.dsa_decoder_dcp:
            compact_requests = scheduler_output.dsa_dcp_compact_req_ids
            if compact_requests is None:
                raise RuntimeError("Decoder DCP scheduler output is missing the compact table layout")
            tables = self.input_batch.block_table
            origins = self._dsa_dcp_live_origins
            for row, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                origins[row] = self._dsa_dcp_compact_live_origin if req_id in compact_requests else 0
            tables[0].compute_slot_mapping(req_indices, positions_np, origins)
            tables[1].compute_slot_mapping(req_indices, positions_np)
            tables.commit_slot_mapping(total_num_scheduled_tokens)
        else:
            self.input_batch.block_table.compute_slot_mapping(req_indices, positions_np)
            self.input_batch.block_table.commit_slot_mapping(total_num_scheduled_tokens)

        if self.use_cp:
            self.pcp_manager.init_batch_info(
                num_scheduled_tokens,
                self.input_batch.num_reqs,
            )

        # for pcp, prefill mtp should use origin scheduleroutput ,
        if self.speculative_config and self.use_cp:
            self.pcp_manager.generate_pcp_mtp_input(
                total_num_scheduled_tokens,
                scheduler_output.num_scheduled_tokens,
                with_prefill,
                self.input_batch,
                self.arange_np,
                req_indices,
                positions_np,
                cu_num_tokens,
                self._draft_token_ids,  # type: ignore[has-type]
                scheduler_output,
                self.num_spec_tokens,
            )

        if self.pcp_size > 1:
            num_scheduled_tokens[:num_reqs], position_pcp = self.pcp_manager.update_tokens_for_pcp(
                num_scheduled_tokens[:num_reqs], self.arange_np
            )
            # Re-update after PCP split sequences.
            total_num_scheduled_tokens = sum(num_scheduled_tokens[:num_reqs])
            req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
            cu_num_tokens, _ = self._get_cumsum_and_arange(num_scheduled_tokens)
            positions_np = self.positions.np[:total_num_scheduled_tokens]
            np.add(
                self.input_batch.num_computed_tokens_cpu[req_indices],
                position_pcp[:total_num_scheduled_tokens],
                out=positions_np,
            )
        if self.pcp_size > 1 and self.pcp_manager.pcp_use_hybrid_attn:
            assert self.pcp_manager.num_scheduled_tokens_padded is not None
            self.query_lens = torch.from_numpy(self.pcp_manager.num_scheduled_tokens_padded)
        else:
            self.query_lens = torch.from_numpy(num_scheduled_tokens)

        # Get token indices.
        # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
        # where M is the max_model_len.
        token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        token_indices_tensor = torch.from_numpy(token_indices)
        # Prepare input_ids.
        # NOTE(woosuk): We use torch.index_select instead of np.take here
        # because torch.index_select is much faster than np.take for large
        # tensors.
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            token_indices_tensor,
            out=self.input_ids.cpu[:total_num_scheduled_tokens],
        )
        if self.enable_prompt_embeds:
            is_token_ids = self.input_batch.is_token_ids_tensor.flatten()
            torch.index_select(
                is_token_ids, 0, token_indices_tensor, out=self.is_token_ids.cpu[:total_num_scheduled_tokens]
            )

        # Because we did not pre-allocate a massive prompt_embeds CPU tensor on
        # the InputBatch, we need to fill in the prompt embeds into the expected
        # spots in the GpuModelRunner's pre-allocated prompt_embeds tensor.
        if self.input_batch.req_prompt_embeds and (self.is_multimodal_model or self.enable_prompt_embeds):
            output_idx = 0
            for req_idx in range(num_reqs):
                num_sched = num_scheduled_tokens[req_idx]

                # Skip if this request doesn't have embeddings
                if req_idx not in self.input_batch.req_prompt_embeds:
                    output_idx += num_sched
                    continue

                # Skip if no tokens scheduled
                if num_sched <= 0:
                    output_idx += num_sched
                    continue

                req_embeds = self.input_batch.req_prompt_embeds[req_idx]
                start_pos = self.input_batch.num_computed_tokens_cpu[req_idx]

                # Skip if trying to read beyond available embeddings
                if start_pos >= req_embeds.shape[0]:
                    output_idx += num_sched
                    continue

                # Copy available embeddings
                end_pos = start_pos + num_sched
                actual_end = min(end_pos, req_embeds.shape[0])
                actual_num_sched = actual_end - start_pos

                if actual_num_sched > 0:
                    self.inputs_embeds.cpu[output_idx : output_idx + actual_num_sched].copy_(
                        req_embeds[start_pos:actual_end]
                    )

                output_idx += num_sched

        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
        self.query_start_loc.copy_to_gpu()

        # Now, query_start_loc is padded.
        # But gdn needs an unpadded one.
        # gdn_query_start_loc is an unpadded version of query_start_loc.
        # TODO delete it if fia's check is removed.
        if self._has_gdn:
            self.gdn_query_start_loc.np[0] = 0
            self.gdn_query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
            self.gdn_query_start_loc.np[num_reqs + 1 :].fill(cu_num_tokens[-1])
            self.gdn_query_start_loc.copy_to_gpu()

        self.seq_lens.np[:num_reqs] = self.input_batch.num_computed_tokens_cpu[:num_reqs] + num_scheduled_tokens
        self.seq_lens.cpu[num_reqs:].fill_(0)
        self.seq_lens.copy_to_gpu()

        # Fill unused with -1. Needed for reshape_and_cache in attention_cp
        self.query_start_loc.gpu[num_reqs + 1 :].fill_(-1)

        # Copy the tensors to the NPU.
        self._prepare_input_ids(scheduler_output, total_num_scheduled_tokens, cu_num_tokens)
        # Calculate M-RoPE positions.
        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        if self.uses_mrope:
            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            self._calc_mrope_positions(scheduler_output)
            self.mrope_positions.gpu.copy_(
                self.mrope_positions.cpu,
                non_blocking=True,
            )
        elif self.uses_xdrope_dim > 0:
            self._calc_xdrope_positions(scheduler_output)
            # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
            self.xdrope_positions.gpu[:, :total_num_scheduled_tokens].copy_(
                self.xdrope_positions.cpu[:, :total_num_scheduled_tokens],
                non_blocking=True,
            )
        else:
            # Common case (1D positions)
            self.positions.copy_to_gpu(total_num_scheduled_tokens)

        # Record the index of requests that should not be sampled,
        # so that we could clear the sampled tokens before returning
        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)
        base_num_reqs = self.input_batch.num_reqs
        num_reqs = base_num_reqs
        tokens_original = None
        if self.pcp_size > 1:
            # while pcp > 1, we need the original num_scheduled_tokens before split
            # to calculate discard_requests_mask
            tokens_original = [scheduler_output.num_scheduled_tokens[i] for i in self.input_batch.req_ids]
            original_seq_lens_np = self.input_batch.num_computed_tokens_cpu[:num_reqs] + np.array(
                tokens_original, dtype=np.int32
            )
            discard_requests_mask = original_seq_lens_np < num_tokens_np
        else:
            discard_requests_mask = self.seq_lens.np[:num_reqs] < num_tokens_np

        discard_request_indices = np.nonzero(discard_requests_mask)[0]
        self.num_discarded_requests = len(discard_request_indices)
        self.discard_request_indices.np[: self.num_discarded_requests] = discard_request_indices
        if self.num_discarded_requests:
            self.discard_request_indices.copy_to_gpu(self.num_discarded_requests)
        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            # NOTE(woosuk): Due to chunked prefills, the batch may contain
            # partial requests. While we should not sample any token
            # from these partial requests, we do so for simplicity.
            # We will ignore the sampled tokens from the partial requests.
            # TODO: Support prompt logprobs.
            spec_decode_metadata = None
            num_draft_tokens = None
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
            if self.use_cp:
                logits_indices = self.pcp_manager.get_logits_indices(cu_num_tokens, num_reqs, tokens_original)
                logits_indices = logits_indices.pin_memory().to(self.device, non_blocking=True)
            else:
                logits_indices = self.query_start_loc.gpu[1 : num_reqs + 1] - 1
        else:
            # Get the number of draft tokens for each request.
            # Iterate over the dictionary rather than all requests since not all
            # requests have draft tokens.
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            # For chunked prefills, use -1 as mask rather than 0, as guided
            # decoding may rollback speculative tokens.
            new_schedule_reqs = [x.req_id for x in scheduler_output.scheduled_new_reqs]
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                num_draft_tokens[req_idx] = len(draft_token_ids)
                if (self.is_kv_consumer and req_id in new_schedule_reqs) or \
                   (self.input_batch.num_computed_tokens_cpu[req_idx] >= \
                    self.input_batch.num_prompt_tokens[req_idx]):
                    num_decode_draft_tokens[req_idx] = len(draft_token_ids)
                else:
                    num_decode_draft_tokens[req_idx] = -1

            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens,
                num_pcp_pads=self.pcp_manager.num_pcp_pads_cpu[:num_reqs] if self.pcp_size > 1 else None,
            )
            logits_indices = spec_decode_metadata.logits_indices
            num_sampled_tokens = num_draft_tokens + 1

            # For DECODE only cuda graph of some attention backends (e.g., GDN).
            self.num_decode_draft_tokens.np[:num_reqs] = num_decode_draft_tokens
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()
        # save logits_indices for pcp spec decode usage
        self.logits_indices = logits_indices

        # Hot-Swap lora model
        if self.lora_config:
            assert np.sum(num_sampled_tokens) <= self.vllm_config.scheduler_config.max_num_batched_tokens
            self.set_active_loras(self.input_batch, num_scheduled_tokens, num_sampled_tokens)
        if lmhead_tp_enable():
            max_num_reqs_across_dp = self.max_num_reqs * self.uniform_decode_query_len
            logits_indices = nn.functional.pad(logits_indices, (0, max_num_reqs_across_dp - logits_indices.shape[0]))

        return (
            logits_indices,
            spec_decode_metadata,
            total_num_scheduled_tokens,
        )

    def _build_attn_state(self, num_reqs, num_scheduled_tokens, num_valid_tokens):
        if np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] == 0):
            attn_state = AscendAttentionState.PrefillNoCache
        # We assume it is the decode stage, where prefill occurs but only one token is not hit in cache.
        elif np.all(num_scheduled_tokens == 1):
            attn_state = AscendAttentionState.DecodeOnly
            if (
                self.speculative_config
                and self.speculative_config.method == "mtp"
                and not sfa_full_graph_enabled(self.vllm_config)
            ):
                # SpecDecoding now supports seq_len=1 and seq_len=2
                # In Prefilling Decoding Disaggregation scenario, SpecDecoding need to supports seq_len=1
                attn_state = AscendAttentionState.SpecDecoding
        # Speculative decoding.
        elif np.all(num_valid_tokens == 1):
            if self.speculative_config:
                attn_state = AscendAttentionState.SpecDecoding
            else:
                attn_state = AscendAttentionState.ChunkedPrefill
        # splitfuse
        elif self.scheduler_config.enable_chunked_prefill:
            attn_state = AscendAttentionState.ChunkedPrefill
        else:
            attn_state = AscendAttentionState.PrefillCacheHit

        # For the overlay of the PCP feature and the eagle3, attn_state needs to be recovered
        # TODO: Resolved the conflict between the sunset of attn_state and the PCP that requires this interface.
        if attn_state == AscendAttentionState.SpecDecoding and self.speculative_config.method != "mtp":
            self.attn_state = AscendAttentionState.ChunkedPrefill  # type: ignore
        else:
            self.attn_state = attn_state  # type: ignore

        return attn_state

    def _sanitize_placeholder_input_ids_for_forward(
        self,
        scheduler_output: SchedulerOutput,
        num_forward_tokens: int,
    ) -> None:
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not scheduled_spec_tokens:
            return
        if not any(
            PLACEHOLDER_TOKEN_ID in token_ids
            for token_ids in scheduled_spec_tokens.values()
        ):
            return

        input_ids = self.input_ids.gpu[:num_forward_tokens]
        input_ids.masked_fill_(input_ids == PLACEHOLDER_TOKEN_ID, 0)

    def _select_sample_hidden_states(self, hidden_states, logits_indices):
        fixed = self._fixed_mtp_metadata
        if fixed is not None and self.parallel_config.pipeline_parallel_size == 1:
            identity = fixed[5] if logits_indices.dtype == torch.int64 else fixed[4]
            if (
                logits_indices.ndim == 1 and logits_indices.stride() == (1,)
                and logits_indices.dtype == identity.dtype and logits_indices.device == identity.device
                and logits_indices.data_ptr() == identity.data_ptr()
                and logits_indices.numel() <= min(identity.numel(), hidden_states.shape[0])
                and hidden_states.device == identity.device and hidden_states.is_contiguous()
            ):
                # Sampling/drafting is submitted before another target replay can overwrite this view.
                return hidden_states[:logits_indices.numel()]
        return hidden_states[logits_indices]

    def _prepare_input_ids(
        self,
        scheduler_output: SchedulerOutput,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        batch = self.input_batch
        num_reqs = batch.num_reqs
        sampled, draft = batch.prev_sampled_token_ids, self._draft_token_ids
        previous = batch.prev_req_id_to_index
        if (
            self._fixed_mtp_metadata is not None and self.use_async_scheduling
            and not self.enable_prompt_embeds and num_reqs > 0
            and not scheduler_output.scheduled_new_reqs
            and not scheduler_output.finished_req_ids
            and not scheduler_output.scheduled_cached_reqs.resumed_req_ids
            and total_num_scheduled_tokens == 2 * num_reqs
            and np.array_equal(cu_num_tokens, self._fixed_decode_cu_num_tokens[:num_reqs])
            and previous is not None and len(previous) == num_reqs
            and isinstance(sampled, torch.Tensor) and sampled.shape == (num_reqs, 1)
            and isinstance(draft, torch.Tensor) and draft.shape == (num_reqs, 1)
            and sampled.dtype == self.input_ids.gpu.dtype == torch.int32
            and draft.dtype in (torch.int32, torch.int64)
            and sampled.device == draft.device == self.input_ids.gpu.device
            and all(
                previous.get(req_id) == row
                and len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())) == 1
                for req_id, row in batch.req_id_to_index.items()
            )
        ):
            self._prepare_fixed_mtp_input_ids(num_reqs)
            return
        super()._prepare_input_ids(scheduler_output, total_num_scheduled_tokens, cu_num_tokens)

    def _prepare_fixed_mtp_input_ids(self, num_reqs: int) -> None:
        """Populate a validated one-draft layout, preserving padding and stream order."""
        rows = self.input_ids.gpu[:2 * num_reqs].view(num_reqs, 2)
        rows[:, 0].copy_(self.input_batch.prev_sampled_token_ids[:, 0], non_blocking=True)
        rows[:, 1].copy_(self._draft_token_ids[:, 0], non_blocking=True)

    def _fixed_spec_decode_metadata(
        self, num_reqs: int, index_dtype, draft_token_ids: torch.Tensor
    ) -> SpecDecodeMetadata:
        """Build metadata for a validated one-draft layout using fresh token IDs."""
        drafts, sampled, targets, bonus, logits32, logits64 = self._fixed_mtp_metadata
        bonus = bonus[:num_reqs]
        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=[1] * num_reqs,
            cu_num_draft_tokens=drafts[:num_reqs],
            cu_num_sampled_tokens=sampled[:num_reqs],
            target_logits_indices=targets[:num_reqs],
            bonus_logits_indices=bonus,
            logits_indices=(logits64 if index_dtype == np.int64 else logits32)[:2 * num_reqs],
        )

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
        num_pcp_pads: np.ndarray | None,
    ) -> SpecDecodeMetadata:
        fixed = self._fixed_mtp_metadata
        num_reqs = len(num_draft_tokens)
        if (
            fixed is not None and self.pcp_size == 1 and 0 < num_reqs <= self.max_num_reqs
            and num_draft_tokens.ndim == 1 and num_draft_tokens.dtype == np.int32
            and cu_num_scheduled_tokens.dtype in (np.int32, np.int64)
            and np.all(num_draft_tokens == 1)
            and np.array_equal(cu_num_scheduled_tokens, self._fixed_decode_cu_num_tokens[:num_reqs])
        ):
            return self._fixed_spec_decode_metadata(
                num_reqs, cu_num_scheduled_tokens.dtype, self.input_ids.gpu[fixed[3][:num_reqs]]
            )
        # Inputs:
        # cu_num_scheduled_tokens:  [  4, 104, 107, 207, 209]
        # num_draft_tokens:         [  3,   0,   2,   0,   1]
        # Outputs:
        # cu_num_draft_tokens:      [  3,   3,   5,   5,   6]
        # logits_indices:           [  0,   1,   2,   3, 103, 104, 105, 106,
        #                            206, 207, 208]
        # target_logits_indices:    [  0,   1,   2,   5,   6,   9]
        # bonus_logits_indices:     [  3,   4,   7,   8,  10]

        # Compute the logits indices.
        # [4, 1, 3, 1, 2]
        num_sampled_tokens = num_draft_tokens + 1
        # Step 1. [4, 5, 8, 9, 11]
        cu_num_sampled_tokens = np.cumsum(num_sampled_tokens, dtype=np.int32)
        total_num_sampled_tokens = cu_num_sampled_tokens[-1]
        # Step 2. [0, 0, 0, 0, 4, 5, 5, 5, 8, 9, 9]
        cumsums_offsets = np.repeat(cu_num_sampled_tokens - num_sampled_tokens, num_sampled_tokens)
        # Step 3. [0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1]
        arange = self.arange_np[:total_num_sampled_tokens] - cumsums_offsets
        # Step 4. [0, 0, 0, 0, 103, 104, 104, 104, 206, 207, 207]
        logits_indices = np.repeat(cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens)
        # Step 5. [0, 1, 2, 3, 103, 104, 105, 106, 206, 207, 208]
        logits_indices += arange

        # while pcp > 1, decode results may contain padding (from pcp all-gather),
        # update logits_indices after getting draft_token_ids from ori logits_indices
        if self.pcp_size > 1:
            cu_num_scheduled_tokens = cu_num_scheduled_tokens * self.pcp_size - num_pcp_pads
            logits_indices_pcp = np.repeat(cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens)
            logits_indices_pcp += arange
            logits_indices_pcp = torch.from_numpy(logits_indices_pcp).pin_memory().to(self.device, non_blocking=True)

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the draft logits indices.
        # [3, 3, 5, 5, 6]
        cu_num_draft_tokens = np.cumsum(num_draft_tokens, dtype=np.int32)
        total_num_draft_tokens = cu_num_draft_tokens[-1]
        # [0, 0, 0, 3, 3, 5]
        cumsums_offsets = np.repeat(cu_num_draft_tokens - num_draft_tokens, num_draft_tokens)
        # [0, 1, 2, 0, 1, 0]
        arange = self.arange_np[:total_num_draft_tokens] - cumsums_offsets
        # [0, 0, 0, 5, 5, 9]
        target_logits_indices = np.repeat(cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens)
        # [0, 1, 2, 5, 6, 9]
        target_logits_indices += arange

        # TODO: Optimize the CPU -> NPU copy.
        cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens).pin_memory().to(self.device, non_blocking=True)
        cu_num_sampled_tokens = torch.from_numpy(cu_num_sampled_tokens).pin_memory().to(self.device, non_blocking=True)
        logits_indices = torch.from_numpy(logits_indices).pin_memory().to(self.device, non_blocking=True)
        target_logits_indices = torch.from_numpy(target_logits_indices).pin_memory().to(self.device, non_blocking=True)
        bonus_logits_indices = torch.from_numpy(bonus_logits_indices).pin_memory().to(self.device, non_blocking=True)

        # Compute the draft token ids.
        # draft_token_indices:      [  1,   2,   3, 105, 106, 208]
        draft_token_ids = self.input_ids.gpu[logits_indices]
        draft_token_ids = draft_token_ids[target_logits_indices + 1]
        if self.pcp_size > 1:
            logits_indices = logits_indices_pcp
        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=logits_indices,
        )

    # TODO: Once the PCP features are complete, it will fully inherit the classes from the VLLM community.
    def propose_draft_token_ids(
        self,
        valid_sampled_token_ids: torch.Tensor | list[list[int]],
        sampling_metadata: SamplingMetadata,
        scheduler_output: "SchedulerOutput",
        spec_decode_metadata: SpecDecodeMetadata,
        spec_decode_common_attn_metadata: AscendCommonAttentionMetadata,
        positions: torch.Tensor,
        num_scheduled_tokens: int,
        hidden_states: torch.Tensor,
        aux_hidden_states: torch.Tensor = None,
        sample_hidden_states: torch.Tensor = None,
        target_model_batch_desc: BatchDescriptor = None,
        target_staged_sfa_graph_key: StagedSFAGraphKey | None = None,
    ) -> list[list[int]] | None:
        draft_trace_ids = tuple(getattr(self, "_cold_perf_sample_trace_req_ids", ()))
        draft_metrics = getattr(self, "_cold_perf_active_sample_stages", None)
        if not self.drafter:
            # Speculative decoding is not enabled.
            draft_token_ids = None
        elif isinstance(self.drafter, (AscendNgramProposer, AscendSuffixDecodingProposer)):
            draft_token_ids = self.drafter.propose(valid_sampled_token_ids)
        elif isinstance(self.drafter, AscendMedusaProposer):
            draft_token_ids = self.drafter.propose(
                valid_sampled_token_ids, sampling_metadata, spec_decode_metadata, sample_hidden_states
            )
        elif self.speculative_config.use_eagle() or self.speculative_config.uses_draft_model():
            common_attn_metadata = spec_decode_common_attn_metadata
            sampled_token_ids = valid_sampled_token_ids

            if self.vllm_config.speculative_config.disable_padded_drafter_batch:
                # When padded-batch is disabled, the sampled_token_ids should be
                # the cpu-side list[list[int]] of valid sampled tokens for each
                # request, with invalid requests having empty lists.
                assert isinstance(sampled_token_ids, list), (
                    "sampled_token_ids should be a python list whenpadded-batch is disabled."
                )
                assert self.drafter is not None
                next_token_ids = self.drafter.prepare_next_token_ids_cpu(
                    sampled_token_ids, self.requests, self.input_batch, scheduler_output.num_scheduled_tokens
                )
            else:
                # When using padded-batch, the sampled_token_ids should be
                # the gpu tensor of sampled tokens for each request, of shape
                # (num_reqs, num_spec_tokens + 1) with rejected tokens having
                # value -1.
                assert isinstance(sampled_token_ids, torch.Tensor), (
                    "sampled_token_ids should be a torch.Tensor whenpadded-batch is enabled."
                )
                assert self.drafter is not None
                prepare_next_args = (
                    common_attn_metadata,
                    sampled_token_ids,
                    self.requests,
                    self.input_batch,
                    self.discard_request_indices.gpu,
                    self.num_discarded_requests,
                    spec_decode_metadata,
                )
                prepared_next = (
                    self._run_cold_perf_npu_stage(
                        "mtp_prepare_next",
                        draft_trace_ids,
                        self.drafter.prepare_next_token_ids_padded,
                        *prepare_next_args,
                        metrics=draft_metrics,
                    )
                    if draft_trace_ids
                    else self.drafter.prepare_next_token_ids_padded(*prepare_next_args)
                )
                next_token_ids, valid_sampled_tokens_count = prepared_next
                if draft_trace_ids:
                    self._run_cold_perf_npu_stage(
                        "mtp_valid_count_copy",
                        draft_trace_ids,
                        self._copy_valid_sampled_token_count,
                        next_token_ids,
                        valid_sampled_tokens_count,
                        metrics=draft_metrics,
                    )
                else:
                    self._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)

            req_scheduled_tokens = scheduler_output.num_scheduled_tokens
            if self.use_cp:
                long_seq_metadata = self.long_seq_metadata  # type: ignore
                input_ids_pcp_full = self.pcp_manager.input_ids_pcp_full.gpu
                query_start_loc_pcp_full = self.pcp_manager.query_start_loc_pcp_full.gpu
                query_start_loc_pcp_full_cpu = self.pcp_manager.query_start_loc_pcp_full.cpu
                num_reqs = self.input_batch.num_reqs
                num_prefill_reqs = self.pcp_manager.num_prefill_reqs
                num_decode_reqs = self.pcp_manager.num_decode_reqs
            else:
                long_seq_metadata = None  # type: ignore
                num_prefill_reqs = 0
                num_decode_reqs = 0

            num_rejected_tokens_gpu = None
            if spec_decode_metadata is None:
                # update pcp related params
                if self.pcp_size > 1:
                    token_indices_to_sample = query_start_loc_pcp_full[1 : num_reqs + 1] - 1
                    target_token_ids = input_ids_pcp_full[:num_scheduled_tokens]
                    target_positions = self._get_positions(num_scheduled_tokens)
                    target_hidden_states = hidden_states
                    if self.use_aux_hidden_state_outputs:
                        target_hidden_states = torch.cat([h for h in aux_hidden_states], dim=-1)
                else:
                    token_indices_to_sample = None
                    # input_ids can be None for multimodal models.
                    target_token_ids = self.input_ids.gpu[:num_scheduled_tokens]
                    target_positions = self._get_positions(num_scheduled_tokens)
                    if self.use_aux_hidden_state_outputs:
                        target_hidden_states = torch.cat([h[:num_scheduled_tokens] for h in aux_hidden_states], dim=-1)
                    else:
                        target_hidden_states = hidden_states[:num_scheduled_tokens]
            else:
                if self.pcp_size > 1:
                    assert common_attn_metadata is not None
                    common_attn_metadata.query_start_loc_cpu[: num_reqs + 1] = query_start_loc_pcp_full_cpu[
                        : num_reqs + 1
                    ]
                    assert common_attn_metadata is not None
                    common_attn_metadata.query_start_loc[: num_reqs + 1] = query_start_loc_pcp_full[: num_reqs + 1]
                if self.vllm_config.speculative_config.disable_padded_drafter_batch:
                    # NOTE: Currently, MTP-fullgraph is incompatibility with pcp
                    token_indices_to_sample = None
                    assert self.drafter is not None
                    common_attn_metadata, token_indices = self.drafter.prepare_inputs(
                        common_attn_metadata, sampled_token_ids, spec_decode_metadata.num_draft_tokens
                    )
                else:
                    assert self.drafter is not None
                    prepare_inputs = self.drafter.prepare_inputs_padded
                    if draft_trace_ids:
                        prepared_inputs = self._run_cold_perf_npu_stage(
                            "mtp_prepare_inputs",
                            draft_trace_ids,
                            prepare_inputs,
                            common_attn_metadata,
                            spec_decode_metadata,
                            valid_sampled_tokens_count,
                            metrics=draft_metrics,
                        )
                    else:
                        prepared_inputs = prepare_inputs(
                            common_attn_metadata, spec_decode_metadata, valid_sampled_tokens_count
                        )
                    common_attn_metadata, token_indices, token_indices_to_sample, num_rejected_tokens_gpu = (
                        prepared_inputs
                    )
                if self.pcp_size > 1:
                    target_token_ids = input_ids_pcp_full[token_indices]
                    target_positions = positions
                    target_hidden_states = hidden_states
                    if self.use_aux_hidden_state_outputs:
                        target_hidden_states = torch.cat([h for h in aux_hidden_states], dim=-1)
                else:
                    # Padded MTP retains every token in order. The proposer
                    # copies these views into its own buffers on this stream.
                    if (
                        self.drafter.method == "mtp" and self.num_spec_tokens == 1
                        and not self.use_cp
                        and not self.drafter.needs_extra_input_slots
                        and not self.vllm_config.speculative_config.disable_padded_drafter_batch
                    ):
                        token_indices = slice(0, token_indices.numel())
                    target_token_ids = self.input_ids.gpu[token_indices]
                    target_positions = self._get_positions(token_indices)
                    if self.use_aux_hidden_state_outputs:
                        target_hidden_states = torch.cat([h[token_indices] for h in aux_hidden_states], dim=-1)
                    else:
                        target_hidden_states = hidden_states[token_indices]
            assert self.drafter is not None
            propose_kwargs = dict(
                target_token_ids=target_token_ids,
                target_positions=target_positions,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                token_indices_to_sample=token_indices_to_sample,
                common_attn_metadata=common_attn_metadata,
                target_model_batch_desc=target_model_batch_desc,
                sampling_metadata=sampling_metadata,
                req_scheduled_tokens=req_scheduled_tokens,
                long_seq_metadata=long_seq_metadata,
                num_prefill_reqs=num_prefill_reqs,
                num_decode_reqs=num_decode_reqs,
                scheduler_output=scheduler_output,
                num_scheduled_tokens=num_scheduled_tokens,
                num_rejected_tokens_gpu=num_rejected_tokens_gpu,
                target_staged_sfa_graph_key=target_staged_sfa_graph_key,
            )
            draft_token_ids = (
                self._run_cold_perf_npu_stage(
                    "mtp_graph",
                    draft_trace_ids,
                    self.drafter._propose,
                    metrics=draft_metrics,
                    **propose_kwargs,
                )
                if draft_trace_ids
                else self.drafter._propose(**propose_kwargs)
            )
        else:
            raise ValueError(f"Unknown speculative decoding method: {self.speculative_config.method}")

        return draft_token_ids

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if self.vllm_config.model_config.enable_return_routed_experts:
            capturer = RoutedExpertsCapturer.get_instance()
            if capturer is not None:
                capturer.clear_buffer()
            else:
                logger.warning("RoutedExpertsCapturer is not initialized.")
        if self.execute_model_state is not None:
            raise RuntimeError("State error: sample_tokens() must be called after execute_model() returns None.")
        if scheduler_output.preempted_req_ids and has_kv_transfer_group():
            connector = get_kv_transfer_group()
            try:
                if (getattr(connector, "supports_preemption_checkpoint", False)
                        and scheduler_output.kv_connector_metadata is not None):
                    connector.handle_preemptions_with_metadata(
                        scheduler_output.preempted_req_ids, scheduler_output.kv_connector_metadata
                    )
                else:
                    # Preserve vLLM's plain hook for other connectors. Binding
                    # their next-step metadata here can enqueue stores twice.
                    connector.handle_preemptions(scheduler_output.preempted_req_ids)
            except BaseException:
                # Multiprocess workers can receive already queued calls before
                # EngineCore observes this failure and tears the executor down.
                self.execute_model = self._reject_work_after_preemption_failure
                raise
        # self._draft_token_ids is None when `input_fits_in_drafter=False`
        # and there is no draft tokens scheduled. so it need to update the
        # spec_decoding info in scheduler_output with async_scheduling.
        # use deepcopy to avoid the modification has influence on the
        # scheduler_output in engine core process.
        # TODO(Ronald1995): deepcopy is expensive when there is a large
        # number of requests, optimize it later.
        if (
            self.use_async_scheduling and self.num_spec_tokens and self._draft_token_ids is None  # type: ignore[has-type]
        ):
            scheduler_output = deepcopy(scheduler_output)
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        cold_perf_active = cold_perf_detailed_enabled()
        if cold_perf_active:
            mark_cold_perf_connector_requests(
                getattr(scheduler_output, "kv_connector_metadata", None)
            )
        cold_perf_req_ids = (
            [
                req_id
                for req_id in scheduler_output.num_scheduled_tokens
                if is_cold_perf_request(req_id)
            ]
            if cold_perf_active
            else ()
        )
        if cold_perf_active:
            sample_trace_budget = {
                req_id: remaining
                for req_id, remaining in getattr(
                    self, "_cold_perf_sample_trace_budget", {}
                ).items()
                if req_id in scheduler_output.num_scheduled_tokens
            }
            for req_id in cold_perf_req_ids:
                sample_trace_budget.setdefault(
                    req_id, _COLD_PERF_SAMPLE_TRACE_CALLS
                )
            self._cold_perf_sample_trace_budget = sample_trace_budget
            self._cold_perf_sample_trace_req_ids = tuple(
                req_id
                for req_id in scheduler_output.num_scheduled_tokens
                if sample_trace_budget.get(req_id, 0) > 0
            )
            self._drain_cold_perf_npu_intervals()
        else:
            self._cold_perf_sample_trace_req_ids = ()
        cold_perf_execute_start = (
            time.perf_counter() if cold_perf_req_ids else 0.0
        )
        self._cold_perf_current_req_ids = cold_perf_req_ids
        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_worker_execute_entry",
                request_ids=cold_perf_req_ids,
                once=True,
                total_num_scheduled_tokens=num_scheduled_tokens,
            )
        with record_function_or_nullcontext("prepare input"):
            with self.synchronize_input_prep():
                # Update persistent batch states.
                self._update_states(scheduler_output)
                if cold_perf_active:
                    self._arm_cold_perf_decode_trace(scheduler_output)

                if has_ec_transfer() and get_ec_transfer().is_producer:
                    skv.retire_selected_kv_if_idle(self)
                    with self.maybe_get_ec_connector_output(
                        scheduler_output,
                        encoder_cache=self.encoder_cache,
                    ) as ec_connector_output:
                        self._execute_mm_encoder(scheduler_output)
                        return make_empty_encoder_model_runner_output(scheduler_output)

                if not num_scheduled_tokens:
                    skv.retire_selected_kv_if_idle(self)
                    if (
                        self.parallel_config.distributed_executor_backend == "external_launcher"
                        and self.parallel_config.data_parallel_size > 1
                    ):
                        # this is a corner case when both external launcher
                        # and DP are enabled, num_scheduled_tokens could be
                        # 0, and has_unfinished_requests in the outer loop
                        # returns True. before returning early here we call
                        # dummy run to ensure coordinate_batch_across_dp
                        # is called into to avoid out of sync issues.
                        self._dummy_run(1)
                    if not has_kv_transfer_group():
                        # Return empty ModelRunnerOutput if no work to do.
                        return EMPTY_MODEL_RUNNER_OUTPUT
                    return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
                if self.cache_config.kv_sharing_fast_prefill:
                    assert not self.num_prompt_logprobs, (
                        "--kv-sharing-fast-prefill produces incorrect "
                        "logprobs for prompt tokens, tokens, please disable "
                        "it when the requests need prompt logprobs"
                    )

                num_reqs = self.input_batch.num_reqs
                req_ids = self.input_batch.req_ids
                tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
                num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)
                max_num_scheduled_tokens = int(num_scheduled_tokens_np.max())

                (
                    logits_indices,
                    spec_decode_metadata,
                    total_num_scheduled_tokens,
                ) = self._prepare_inputs(
                    scheduler_output,
                    num_scheduled_tokens_np,
                )

                num_tokens_unpadded = scheduler_output.total_num_scheduled_tokens
                if self.pcp_size > 1:
                    num_tokens_unpadded = self.pcp_manager.total_num_sampled_tokens_pcp
                cascade_attn_prefix_lens = None
                # Disable cascade attention when using microbatching (DBO)
                if self.cascade_attn_enabled and not self.parallel_config.enable_dbo:
                    # Pre-compute cascade attention prefix lengths
                    cascade_attn_prefix_lens = self._compute_cascade_attn_prefix_lens(
                        num_scheduled_tokens_np,
                        self.input_batch.num_computed_tokens_cpu[:num_reqs],
                        scheduler_output.num_common_prefix_blocks,
                    )

                staged_sfa_local_route = self._staged_sfa_local_route(
                    num_tokens_unpadded=num_tokens_unpadded,
                    num_reqs=num_reqs,
                    num_scheduled_tokens=num_scheduled_tokens_np,
                    index_topk=self.dsa_index_topk,
                    has_cascade_attention=(
                        cascade_attn_prefix_lens is not None
                    ),
                    request_ids=self.input_batch.req_ids[:num_reqs],
                    num_computed_tokens=(
                        self.input_batch.num_computed_tokens_cpu[:num_reqs]
                    ),
                    prompt_lens=self.input_batch.num_prompt_tokens[:num_reqs],
                    kv_connector_metadata=(
                        scheduler_output.kv_connector_metadata
                    ),
                )

                (
                    cudagraph_mode,
                    batch_desc,
                    should_ubatch,
                    num_tokens_across_dp,
                    cudagraph_stats,
                ) = self._determine_batch_execution_and_padding(
                    num_tokens=num_tokens_unpadded,
                    num_reqs=num_reqs,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    max_num_scheduled_tokens=max_num_scheduled_tokens,
                    use_cascade_attn=cascade_attn_prefix_lens is not None,
                    force_eager=self.model_config.enforce_eager,
                    num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),
                    staged_sfa_route_action=(
                        staged_sfa_local_route.action
                        if self._staged_sfa_graph_capture_sizes
                        else None
                    ),
                )
                dp_route_action = self._staged_sfa_dp_route_action

                logger.debug(
                    "Running batch with cudagraph_mode: %s, batch_descriptor: %s, "
                    "should_ubatch: %s, num_tokens_across_dp: %s",
                    cudagraph_mode,
                    batch_desc,
                    should_ubatch,
                    num_tokens_across_dp,
                )

                num_tokens_padded = batch_desc.num_tokens
                staged_sfa_route = self._staged_sfa_live_route(
                    local_route=staged_sfa_local_route,
                    dp_route_action=dp_route_action,
                    cudagraph_mode=cudagraph_mode,
                    batch_descriptor=batch_desc,
                    num_tokens_unpadded=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded,
                    num_reqs=num_reqs,
                    should_ubatch=should_ubatch,
                )
                dispatched_cudagraph_mode = cudagraph_mode
                if (self._staged_sfa_graph_capture_sizes
                        and staged_sfa_route.action != StagedSFARouteAction.STAGED):
                    staged_sfa_graph_key = apply_sfa_route_with_diagnostics(
                        self, staged_sfa_route, local_route=staged_sfa_local_route,
                        dp_route_action=dp_route_action, scheduler_output=scheduler_output,
                        num_reqs=num_reqs, scheduled=num_scheduled_tokens_np,
                        origin="execute_model", dispatched_mode=str(cudagraph_mode),
                        descriptor_tokens=batch_desc.num_tokens,
                        descriptor_requests=batch_desc.num_reqs,
                        descriptor_uniform=batch_desc.uniform,
                        descriptor_has_lora=batch_desc.has_lora,
                        descriptor_num_active_loras=batch_desc.num_active_loras,
                        num_tokens_unpadded=num_tokens_unpadded,
                        num_tokens_padded=num_tokens_padded, should_ubatch=should_ubatch,
                        cascade_attention=cascade_attn_prefix_lens is not None,
                        enforce_eager=self.model_config.enforce_eager,
                        full_graph_enabled=sfa_full_graph_enabled(self.vllm_config),
                    )
                else:
                    staged_sfa_graph_key = self._apply_staged_sfa_route(staged_sfa_route)
                    diagnostics = getattr(self, "_sfa_route_diagnostics", None)
                    if staged_sfa_graph_key is not None and diagnostics is not None and diagnostics.active:
                        diagnostics.restored()
                if (
                    self._staged_sfa_graph_capture_sizes
                    and staged_sfa_graph_key is None
                ):
                    cudagraph_mode = CUDAGraphMode.NONE
                if cold_perf_req_ids:
                    log_cold_perf_event(
                        "decoder_execution_route",
                        request_ids=cold_perf_req_ids,
                        once=True,
                        batch_request_ids=list(
                            self.input_batch.req_ids[:num_reqs]
                        ),
                        dispatched_graph_mode=str(dispatched_cudagraph_mode),
                        runtime_graph_mode=str(cudagraph_mode),
                        graph_enabled=cudagraph_mode != CUDAGraphMode.NONE,
                        staged_graph_selected=staged_sfa_graph_key is not None,
                        staged_action=staged_sfa_route.action.value,
                        staged_reason=staged_sfa_route.reason.value,
                        staged_graph_key=(
                            str(staged_sfa_graph_key)
                            if staged_sfa_graph_key is not None
                            else None
                        ),
                        cold_compact_resume_count=sum(
                            bool(value)
                            for value in staged_sfa_route.cold_compact_resumes
                        ),
                        num_reqs=num_reqs,
                        num_scheduled_tokens=num_scheduled_tokens_np.tolist(),
                        query_width=1
                        + int(
                            getattr(
                                self.speculative_config,
                                "num_speculative_tokens",
                                0,
                            )
                        ),
                        decode_threshold=self.decode_threshold,
                        attention_state=str(self.attn_state),
                        staged_graph_capture_token_sizes=list(
                            self._staged_sfa_graph_capture_sizes
                        ),
                        num_tokens_unpadded=num_tokens_unpadded,
                        num_tokens_padded=num_tokens_padded,
                    )
                num_reqs_padded = batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
                ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
                    should_ubatch,
                    num_scheduled_tokens_np,
                    num_tokens_padded,
                    num_reqs_padded,
                    self.parallel_config.num_ubatches,
                )

                pad_attn = cudagraph_mode == CUDAGraphMode.FULL

                # NOTE(Angazenn): According to https://github.com/vllm-project/vllm/pull/30877,
                # there should be a corresponding 'postprocess_mamba'. However, it is called inside
                # '_update_states_after_model_execute', which is not overridden in vLLM-Ascend.
                # We simply utilize the implementation in vLLM.
                if self.cache_config.mamba_cache_mode == "align":
                    mamba_utils.preprocess_mamba(
                        scheduler_output,
                        self.kv_cache_config,
                        self.cache_config,
                        self.mamba_state_idx,
                        self.input_batch,
                        self.requests,
                        self.compilation_config.static_forward_context,
                        self.model.get_mamba_state_copy_func(),
                        self._get_mamba_copy_bufs(),
                    )

                use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
                ubatch_slices_attn = ubatch_slices_padded if pad_attn else ubatch_slices

                if (
                    cudagraph_mode == CUDAGraphMode.FULL
                    or staged_sfa_graph_key is not None
                    or (enable_sp() and not self.model_config.use_mla)
                    and self.pcp_size * self.dcp_size == 1
                ):
                    # Currently, Graph Mode and SP will both pad num_tokens,
                    # Another possible condition is num_tokens_padded != num_tokens_unpadded
                    # but this scope is way too big and the consequences are unpredictable
                    old_num_reqs_padded = num_reqs_padded
                    num_reqs_padded = self._pad_query_start_loc_for_fia(
                        num_tokens_padded,
                        num_reqs_padded,
                        num_reqs,
                        cudagraph_mode,
                        self._fia_request_capacity(
                            staged_sfa_graph_key,
                            batch_desc,
                        ),
                        full_graph=(
                            staged_sfa_graph_key is not None
                            and staged_sfa_graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
                        ),
                    )
                    if enable_sp() and num_tokens_padded == num_tokens_unpadded:
                        if num_reqs_padded > old_num_reqs_padded:
                            num_reqs_padded = old_num_reqs_padded
                            self.query_start_loc.np[num_reqs_padded + 1] = 0

                (attn_metadata, spec_decode_common_attn_metadata) = self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded
                    if not (self.use_cp and self.pcp_manager.pcp_use_hybrid_attn)
                    else total_num_scheduled_tokens,
                    num_tokens_padded=num_tokens_padded,
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    max_query_len=max_num_scheduled_tokens,
                    ubatch_slices=ubatch_slices_attn,
                    logits_indices=logits_indices,
                    use_spec_decode=use_spec_decode,
                    num_scheduled_tokens=scheduler_output.num_scheduled_tokens,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    cascade_attn_prefix_lens=cascade_attn_prefix_lens,
                    cold_compact_resumes=(
                        staged_sfa_route.cold_compact_resumes
                    ),
                    resident_remap_frontiers=(
                        staged_sfa_route.frontiers
                        if staged_sfa_route.action
                        == StagedSFARouteAction.STAGED
                        else None
                    ),
                    full_graph=(
                        staged_sfa_graph_key is not None
                        and staged_sfa_graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
                    ),
                    dsa_dcp_scheduler_output=scheduler_output,
                    dsa_dcp_graph_key=staged_sfa_graph_key,
                )

                self._sanitize_placeholder_input_ids_for_forward(
                    scheduler_output,
                    num_tokens_padded
                    if not (self.use_cp and self.pcp_manager.pcp_use_hybrid_attn)
                    else total_num_scheduled_tokens,
                )

            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output,
                num_tokens_padded
                if not (self.use_cp and self.pcp_manager.pcp_use_hybrid_attn)
                else total_num_scheduled_tokens,
                intermediate_tensors,
            )

            # update global cos, sin
            single = getattr(self, "_sfa_single_agreement", None)
            if single is None or single.prepared is None:
                update_cos_sin(positions)

        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_input_prepare_complete",
                request_ids=cold_perf_req_ids,
                once=True,
                total_num_scheduled_tokens=num_scheduled_tokens,
                elapsed_ms=round(
                    (time.perf_counter() - cold_perf_execute_start) * 1000, 3
                ),
            )

        if self.dynamic_eplb:
            with record_function_or_nullcontext("EPLB weight D2D"):
                self.eplb_updator.forward_before()

        # Set cudagraph mode to none if calc_kv_scales is true.
        # KV scales calculation involves dynamic operations that are incompatible
        # with CUDA graph capture.
        if self.calculate_kv_scales:  # type: ignore[has-type]
            cudagraph_mode = CUDAGraphMode.NONE
            # Mark KV scales as calculated after the first forward pass
            self.calculate_kv_scales = False  # type: ignore[has-type]
        # prevent debugger is None
        if self.debugger is not None:
            dbg_cfg = getattr(self.debugger, "config", None)
            dump_level = str(getattr(dbg_cfg, "level", "L1")).upper() if dbg_cfg is not None else "L1"
            if dump_level in ("L0", "MIX"):
                self.debugger.start(model=self.model)
            else:
                self.debugger.start()
        if self.ascend_config.enable_async_exponential:
            self.sampler.do_async_exponential(
                b_s=logits_indices.shape[0],
                head_dim=self.model_config.get_vocab_size(),
                generators=self.input_batch.sampling_metadata.generators,
            )

        # Encoder-decoder models can only compile the pure decode steps where no
        # encoder inputs are present. Use eager for the first pass.
        num_encoder_reqs = len(scheduler_output.scheduled_encoder_inputs)
        has_encoder_input = self.model_config.is_encoder_decoder and num_encoder_reqs > 0

        # DSA latent offload (GLM5.1): pass the manager + per-request ids/prompt lengths
        # (from input_batch, batch order) into the forward context so AscendSFAImpl can
        # drive store/gather. No-op when the feature is off.
        dsa_offload_manager = getattr(self, "dsa_offload_manager", None)
        dsa_adapter_cache = getattr(self, "dsa_adapter_cache", None)
        dsa_req_ids = None
        dsa_prompt_lens = None
        # Thread per-request ids/prompt lengths (input_batch row order) into the
        # forward context whenever a DSA sparse path needs them: the offload manager
        # (Option A), the shrink-latent LMCache path (keys selected-token rows by
        # req_id), AND the adapter latent cache.
        if dsa_offload_manager is not None or self.dsa_shrink_latent or dsa_adapter_cache is not None:
            num_reqs = self.input_batch.num_reqs
            dsa_req_ids = self.input_batch.req_ids[:num_reqs]
            dsa_prompt_lens = torch.from_numpy(self.input_batch.num_prompt_tokens[:num_reqs])

        # Run forward pass
        clear_kv_metadata = self.speculative_config is None
        with (
            record_function_or_nullcontext("forward"),
            self._sfa_forward_context(
                attn_metadata=attn_metadata,
                vllm_config=self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=num_tokens_across_dp,
                aclgraph_runtime_mode=cudagraph_mode,
                batch_descriptor=batch_desc,
                num_actual_tokens=scheduler_output.total_num_scheduled_tokens,
                model_instance=self.model,
                max_tokens_across_pcp=0 if self.pcp_size == 1 else self.pcp_manager.max_num_tokens_across_pcp,
                skip_compiled=has_encoder_input,
                dsa_offload_manager=dsa_offload_manager,
                dsa_req_ids=dsa_req_ids,
                dsa_prompt_lens=dsa_prompt_lens,
                dsa_adapter_cache=dsa_adapter_cache,
                staged_sfa_route=staged_sfa_route,
                staged_sfa_graph_key=staged_sfa_graph_key,
            ),
            skv.selected_kv_prepare_context(self, scheduler_output, attn_metadata),
            self.maybe_get_kv_connector_output(
                scheduler_output,
                **(
                    {"defer_finalize": not clear_kv_metadata}
                ),
            ) as kv_connector_output,
            skv.selected_kv_forward(self, scheduler_output, attn_metadata, defer_finish=not clear_kv_metadata),
        ):
            if cold_perf_req_ids:
                log_cold_perf_event(
                    "decoder_connector_load_complete",
                    request_ids=cold_perf_req_ids,
                    once=True,
                )
            # Connector metadata is bound by maybe_get_kv_connector_output's
            # __enter__. Sample committed frontiers only after that point so the
            # first forward that can retrieve a new window also forces a remap
            # diagnostic for the same window.
            if (
                self._staged_sfa_graph_capture_sizes
                and staged_sfa_graph_key is None
            ):
                if cold_perf_req_ids:
                    log_cold_perf_event(
                        "decoder_capture_unsafe_sync_start",
                        request_ids=cold_perf_req_ids,
                        once=True,
                    )
                self._synchronize_staged_sfa_capture_unsafe_loads()
                if cold_perf_req_ids:
                    log_cold_perf_event(
                        "decoder_capture_unsafe_sync_complete",
                        request_ids=cold_perf_req_ids,
                        once=True,
                    )
            if getattr(self, "_prompt_prewarm_states", ()):
                self._prewarm_prompt_kv(scheduler_output, staged_sfa_route, attn_metadata)
            if staged_sfa_graph_key is not None and not envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
                first_layer_name, first_impl = self._staged_sfa_impls[0]
                first_impl.bootstrap_cross_layer(first_layer_name)
            cold_perf_forward_start = (
                time.perf_counter() if cold_perf_req_ids else 0.0
            )
            cold_perf_role = None
            cold_perf_tp_rank = None
            cold_perf_dp_rank = None
            if cold_perf_req_ids:
                cold_perf_role = "local"
                if self.is_kv_producer:
                    cold_perf_role = "producer"
                elif self.is_kv_consumer:
                    cold_perf_role = "consumer"
                cold_perf_tp_rank = get_tp_group().rank_in_group
                cold_perf_dp_rank = get_dp_group().rank_in_group
            if cold_perf_req_ids:
                log_cold_perf_event(
                    "decoder_forward_start",
                    request_ids=cold_perf_req_ids,
                    once=True,
                    total_num_scheduled_tokens=num_tokens_padded,
                    kv_role=cold_perf_role,
                    tp_rank=cold_perf_tp_rank,
                    dp_rank=cold_perf_dp_rank,
                )
            self._cold_perf_forward_interval = None
            if self._cold_perf_sample_trace_req_ids:
                self._cold_perf_last_npu_interval = None
                hidden_states = self._run_cold_perf_npu_stage(
                    "target_forward",
                    self._cold_perf_sample_trace_req_ids,
                    self._model_forward,
                    num_tokens_padded,
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    **model_kwargs,
                )
                self._cold_perf_forward_interval = getattr(self, "_cold_perf_last_npu_interval", None)
            else:
                hidden_states = self._model_forward(
                    num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs
                )
            if cold_perf_req_ids:
                cold_perf_forward_end = time.perf_counter()
                log_cold_perf_event(
                    "decoder_forward_return",
                    request_ids=cold_perf_req_ids,
                    once=True,
                    cpu_elapsed_ms=round(
                        (cold_perf_forward_end - cold_perf_forward_start) * 1000,
                        3,
                    ),
                    kv_role=cold_perf_role,
                    tp_rank=cold_perf_tp_rank,
                    dp_rank=cold_perf_dp_rank,
                )
                if self.is_kv_producer:
                    log_cold_perf_event(
                        "prefiller_model_chunk_complete",
                        request_ids=cold_perf_req_ids,
                        tp_rank=cold_perf_tp_rank,
                        dp_rank=cold_perf_dp_rank,
                        model_started_monotonic_ms=round(
                            cold_perf_forward_start * 1000, 3
                        ),
                        model_ended_monotonic_ms=round(
                            cold_perf_forward_end * 1000, 3
                        ),
                        model_forward_cpu_ms=round(
                            (cold_perf_forward_end - cold_perf_forward_start) * 1000,
                            3,
                        ),
                    )
            if staged_sfa_graph_key is not None:
                for _, impl in self._staged_sfa_impls:
                    impl.submit_cross_layer_save()
        with record_function_or_nullcontext("post process"):
            aux_hidden_states = None
            if self.use_aux_hidden_state_outputs:
                hidden_states, aux_hidden_states = hidden_states
            if self.pcp_size > 1:
                # NOTE we must `slice` hidden_states because pcp_allgather_restore_idx
                # ignores the padding from CUDA Graph.
                hidden_states = self.pcp_manager.get_restore_hidden_states(hidden_states)
                if aux_hidden_states is not None:
                    aux_hidden_states = [
                        self.pcp_manager.get_restore_hidden_states(aux_hidden_states_pcp)
                        for aux_hidden_states_pcp in aux_hidden_states
                    ]

            if not self.broadcast_pp_output:
                # Common case.
                if not get_pp_group().is_last_rank:
                    # Return the intermediate tensors.
                    assert isinstance(hidden_states, IntermediateTensors)
                    # This branch returns before speculative drafting, so a
                    # deferred connector lifecycle must be closed here.
                    if not clear_kv_metadata:
                        finalized = self.finalize_kv_connector(
                            scheduler_output.finished_req_ids
                        )
                        if not finalized.is_empty():
                            kv_connector_output = (
                                finalized
                                if kv_connector_output is None
                                else _merge_kv_connector_outputs(
                                    kv_connector_output, finalized
                                )
                            )
                    hidden_states.kv_connector_output = kv_connector_output
                    self.kv_connector_output = kv_connector_output
                    if self.debugger is not None:
                        self.debugger.stop()
                        self.debugger.step()
                    return hidden_states
                if self.is_pooling_model:
                    # Return the pooling output.
                    # Pooling also has no draft pass after the target model.
                    if not clear_kv_metadata:
                        finalized = self.finalize_kv_connector(
                            scheduler_output.finished_req_ids
                        )
                        if not finalized.is_empty():
                            kv_connector_output = (
                                finalized
                                if kv_connector_output is None
                                else _merge_kv_connector_outputs(
                                    kv_connector_output, finalized
                                )
                            )
                    output = self._pool(
                        hidden_states, num_scheduled_tokens, num_scheduled_tokens_np, kv_connector_output
                    )
                    output.kv_connector_output = kv_connector_output
                    if self.debugger is not None:
                        self.debugger.stop()
                        self.debugger.step()
                    return output

                sample_hidden_states = self._select_sample_hidden_states(hidden_states, logits_indices)
                logits = self.model.compute_logits(sample_hidden_states)
            else:
                # Rare case.
                assert not self.is_pooling_model

                if not get_pp_group().is_last_rank:
                    sample_hidden_states = hidden_states[logits_indices]
                    get_pp_group().send_tensor_dict(hidden_states.tensors, all_gather_group=get_tp_group())
                    logits = None
                else:
                    sample_hidden_states = hidden_states[logits_indices]
                    logits = self.model.compute_logits(sample_hidden_states)

                model_output_broadcast_data: dict[str, Any] = {}
                if logits is not None:
                    model_output_broadcast_data["logits"] = logits.contiguous()
                broadcasted = get_pp_group().broadcast_tensor_dict(
                    model_output_broadcast_data, src=len(get_pp_group().ranks) - 1
                )
                assert broadcasted is not None
                logits = broadcasted["logits"]

            # Apply structured output bitmasks if present
            self.execute_model_state = ExecuteModelState(
                scheduler_output,
                logits,
                spec_decode_metadata,
                spec_decode_common_attn_metadata,
                hidden_states,
                sample_hidden_states,
                aux_hidden_states,
                attn_metadata,
                positions,
                ec_connector_output,
                cudagraph_stats,
                batch_desc,
                staged_sfa_graph_key,
            )
            self.kv_connector_output = kv_connector_output
        return None


    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None
        cold_perf_req_ids = getattr(self, "_cold_perf_current_req_ids", ())
        sample_trace_req_ids = tuple(
            getattr(self, "_cold_perf_sample_trace_req_ids", ())
        )
        cold_perf_sample_start = (
            time.perf_counter() if sample_trace_req_ids else 0.0
        )
        cold_perf_sample_thread_start = (
            time.thread_time_ns() if sample_trace_req_ids else 0
        )
        cold_perf_sample_process_start = (
            time.process_time_ns() if sample_trace_req_ids else 0
        )
        cold_perf_sample_stages = {} if sample_trace_req_ids else None
        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_sample_start",
                request_ids=cold_perf_req_ids,
                once=True,
            )

        if self.execute_model_state is None:
            # Nothing to do (PP non-final rank case), output isn't used.
            # receive sampled token ids from the last PP rank when using
            # async scheduling + pipeline parallelism so downstream code
            # (e.g., PCP input preparation) can access them.
            if self.use_async_scheduling and get_pp_group().world_size > 1:
                self._pp_receive_prev_sampled_token_ids_to_input_batch()
            if not kv_connector_output:
                return None  # noqa
            # In case of PP with kv transfer, we need to pass through the
            # kv_connector_output
            if kv_connector_output.is_empty():
                return EMPTY_MODEL_RUNNER_OUTPUT

            output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
            output.kv_connector_output = kv_connector_output
            return output

        self._cold_perf_active_sample_stages = cold_perf_sample_stages if sample_trace_req_ids else None
        current_npu_intervals = [] if sample_trace_req_ids else None
        self._cold_perf_current_sample_npu_intervals = current_npu_intervals
        forward_interval = getattr(self, "_cold_perf_forward_interval", None)
        if (
            current_npu_intervals is not None
            and forward_interval is not None
            and set(sample_trace_req_ids).intersection(forward_interval.request_ids)
        ):
            current_npu_intervals.append(forward_interval)

        if sample_trace_req_ids:
            sample_trace_budget = self._cold_perf_sample_trace_budget
            for req_id in sample_trace_req_ids:
                sample_trace_budget[req_id] = max(
                    0, sample_trace_budget.get(req_id, 0) - 1
                )

        # Unpack ephemeral state.
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            aux_hidden_states,
            attn_metadata,
            positions,
            ec_connector_output,
            cudagraph_stats,
            batch_desc,
            staged_sfa_graph_key,
        ) = self.execute_model_state
        # Clear ephemeral state.
        self.execute_model_state = None

        # Reuse the same host phase boundaries for production decode and sampled prefill.
        prefill_marks = None
        production_decode = self._production_sample_perf and (
            scheduler_output.total_num_scheduled_tokens
            <= len(scheduler_output.num_scheduled_tokens) * self.uniform_decode_query_len
        )
        if production_decode:
            prefill_marks = [time.perf_counter()]
        elif self._prefill_sample_perf and (
            scheduler_output.total_num_scheduled_tokens
            > len(scheduler_output.num_scheduled_tokens) * self.uniform_decode_query_len
        ):
            now = time.perf_counter()
            if now >= self._prefill_sample_perf_next:
                self._prefill_sample_perf_next = now + _PREFILL_PERF_INTERVAL_SECONDS
                prefill_marks = [now]

        # Apply structured output bitmasks if present.
        stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
        if grammar_output is not None:
            # here we are different from gpu_model_runner,
            # the apply_grammar_bitmask uses torch.compile to optimize this,ascend does not support it now
            logits_dtype = logits.dtype
            logits = logits.to("cpu").float()
            apply_grammar_bitmask(scheduler_output, grammar_output, self.input_batch, logits)
            logits = logits.to(self.device).to(logits_dtype)
        if sample_trace_req_ids:
            _record_sample_stage(
                cold_perf_sample_stages, "grammar_ms", stage_started
            )

        stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
        try:
            with record_function_or_nullcontext("sample_token"):
                sampler_output = self._sample(logits, spec_decode_metadata)
        finally:
            self._cold_perf_active_sample_stages = None
        if prefill_marks is not None:
            prefill_marks.append(time.perf_counter())
        if sample_trace_req_ids:
            _record_sample_stage(
                cold_perf_sample_stages, "target_sampling_ms", stage_started
            )
        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_sample_target_complete",
                request_ids=cold_perf_req_ids,
                once=True,
                elapsed_ms=round(
                    (time.perf_counter() - cold_perf_sample_start) * 1000, 3
                ),
            )

        if self.need_accepted_tokens:
            if self.sampling_done_event is None:
                self.sampling_done_event = torch.npu.Event()

            assert self.sampling_done_event is not None
            self.sampling_done_event.record()

        def propose_draft_token_ids(sampled_token_ids):
            assert spec_decode_common_attn_metadata is not None
            _skv = globals().get("skv")
            with _skv.selected_kv_draft_forward(self) if _skv is not None else nullcontext():
                self._draft_token_ids = self.propose_draft_token_ids(
                    sampled_token_ids,
                    self.input_batch.sampling_metadata,
                    scheduler_output,
                    spec_decode_metadata,
                    spec_decode_common_attn_metadata,
                    positions,
                    scheduler_output.total_num_scheduled_tokens,
                    hidden_states,
                    aux_hidden_states,
                    sample_hidden_states,
                    batch_desc,
                    staged_sfa_graph_key,
                )
            if sample_trace_req_ids:
                self._run_cold_perf_npu_stage(
                    "mtp_readback",
                    sample_trace_req_ids,
                    self._copy_draft_token_ids_to_cpu,
                    scheduler_output,
                    metrics=cold_perf_sample_stages,
                )
            else:
                self._copy_draft_token_ids_to_cpu(scheduler_output)

        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_sample_bookkeeping_start",
                request_ids=cold_perf_req_ids,
                once=True,
            )
        stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
        bookkeeping_args = (
            scheduler_output,
            sampler_output,
            logits,
            hidden_states,
            scheduler_output.total_num_scheduled_tokens,
            spec_decode_metadata,
        )
        bookkeeping_result = (
            self._run_cold_perf_npu_stage(
                "bookkeeping",
                sample_trace_req_ids,
                self._bookkeeping_sync,
                *bookkeeping_args,
                metrics=cold_perf_sample_stages,
            )
            if sample_trace_req_ids
            else self._bookkeeping_sync(*bookkeeping_args)
        )
        (
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        ) = bookkeeping_result
        if prefill_marks is not None:
            prefill_marks.append(time.perf_counter())
        if sample_trace_req_ids:
            _record_sample_stage(
                cold_perf_sample_stages, "bookkeeping_ms", stage_started
            )
        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_sample_bookkeeping_complete",
                request_ids=cold_perf_req_ids,
                once=True,
                elapsed_ms=round(
                    (time.perf_counter() - cold_perf_sample_start) * 1000, 3
                ),
                output_request_count=len(req_ids_output_copy),
            )

        with record_function_or_nullcontext("draft_token"):
            if self.speculative_config:
                stage_started = (
                    time.perf_counter() if sample_trace_req_ids else 0.0
                )
                if cold_perf_req_ids:
                    log_cold_perf_event(
                        "decoder_sample_draft_start",
                        request_ids=cold_perf_req_ids,
                        once=True,
                        draft_method=getattr(self.drafter, "method", None),
                    )
                use_padded_batch = (
                    self.speculative_config
                    and (self.speculative_config.use_eagle() or self.speculative_config.uses_draft_model())
                    and not self.speculative_config.disable_padded_drafter_batch
                )
                if use_padded_batch:
                    # EAGLE speculative decoding can use the GPU sampled tokens
                    # as inputs, and does not need to wait for bookkeeping to finish.
                    draft_args = (sampler_output.sampled_token_ids,)
                if not use_padded_batch:
                    # ngram and other speculative decoding methods use the sampled
                    # tokens on the CPU, so they are run after bookkeeping.
                    draft_args = (valid_sampled_token_ids,)
                self._cold_perf_active_sample_stages = (
                    cold_perf_sample_stages if sample_trace_req_ids else None
                )
                try:
                    if sample_trace_req_ids:
                        self._run_cold_perf_npu_stage(
                            "mtp_draft",
                            sample_trace_req_ids,
                            propose_draft_token_ids,
                            *draft_args,
                            metrics=cold_perf_sample_stages,
                        )
                    else:
                        propose_draft_token_ids(*draft_args)
                finally:
                    self._cold_perf_active_sample_stages = None

                if sample_trace_req_ids:
                    _record_sample_stage(
                        cold_perf_sample_stages, "mtp_draft_ms", stage_started
                    )

                if cold_perf_req_ids:
                    log_cold_perf_event(
                        "decoder_sample_draft_complete",
                        request_ids=cold_perf_req_ids,
                        once=True,
                        elapsed_ms=round(
                            (time.perf_counter() - cold_perf_sample_start)
                            * 1000,
                            3,
                        ),
                        draft_method=getattr(self.drafter, "method", None),
                    )


            if prefill_marks is not None:
                prefill_marks.append(time.perf_counter())
            if has_kv_transfer_group():
                if self.speculative_config:
                    stage_started = (
                        time.perf_counter() if sample_trace_req_ids else 0.0
                    )
                    if cold_perf_req_ids:
                        log_cold_perf_event(
                            "decoder_connector_finalize_start",
                            request_ids=cold_perf_req_ids,
                            once=True,
                        )
                    finalized = (
                        self._run_cold_perf_npu_stage(
                            "connector_finalize",
                            sample_trace_req_ids,
                            self.finalize_kv_connector,
                            scheduler_output.finished_req_ids,
                            metrics=cold_perf_sample_stages,
                        )
                        if sample_trace_req_ids
                        else self.finalize_kv_connector(scheduler_output.finished_req_ids)
                    )
                    if sample_trace_req_ids:
                        _record_sample_stage(
                            cold_perf_sample_stages,
                            "connector_finalize_ms",
                            stage_started,
                        )
                    if cold_perf_req_ids:
                        log_cold_perf_event(
                            "decoder_connector_finalize_complete",
                            request_ids=cold_perf_req_ids,
                            once=True,
                            elapsed_ms=round(
                                (time.perf_counter() - cold_perf_sample_start)
                                * 1000,
                                3,
                            ),
                        )
                    if not finalized.is_empty():
                        kv_connector_output = (
                            finalized
                            if kv_connector_output is None
                            else _merge_kv_connector_outputs(
                                kv_connector_output, finalized
                            )
                        )

        if prefill_marks is not None:
            prefill_marks.append(time.perf_counter())
        if self.model_config.enable_return_routed_experts:
            capturer = RoutedExpertsCapturer.get_instance()
            if capturer is not None:
                capturer.save_captured_experts(indices=self.cpu_slot_mapping)
            else:
                logger.warning("RoutedExpertsCapturer is not initialized.")

        stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids_output_copy,
            req_id_to_index=req_id_to_index_output_copy,
            sampled_token_ids=valid_sampled_token_ids,
            logprobs=logprobs_lists,
            prompt_logprobs_dict=prompt_logprobs_dict,
            kv_connector_output=kv_connector_output,
            pooler_output=[],
            ec_connector_output=ec_connector_output if self.supports_mm_inputs else None,
            cudagraph_stats=cudagraph_stats,
        )
        if sample_trace_req_ids:
            _record_sample_stage(
                cold_perf_sample_stages, "output_build_ms", stage_started
            )

        if self.dynamic_eplb:
            with record_function_or_nullcontext("EPLB update"):
                self.eplb_updator.forward_end()

        if self.debugger is not None:
            self.debugger.stop()
            self.debugger.step()

        if self.need_accepted_tokens:
            assert self.sampling_done_event is not None
            if cold_perf_req_ids:
                log_cold_perf_event(
                    "decoder_sample_state_update_start",
                    request_ids=cold_perf_req_ids,
                    once=True,
                )
            stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
            with (
                record_function_or_nullcontext("async_state_update"),
                torch.npu.stream(global_stream()),
            ):
                def update_states():
                    global_stream().wait_event(self.sampling_done_event)
                    self._update_states_after_model_execute(sampler_output.sampled_token_ids, scheduler_output)

                if sample_trace_req_ids:
                    self._run_cold_perf_npu_stage(
                        "state_update",
                        sample_trace_req_ids,
                        update_states,
                        metrics=cold_perf_sample_stages,
                    )
                else:
                    update_states()
            if sample_trace_req_ids:
                _record_sample_stage(
                    cold_perf_sample_stages, "state_update_ms", stage_started
                )
            if cold_perf_req_ids:
                log_cold_perf_event(
                    "decoder_sample_state_update_complete",
                    request_ids=cold_perf_req_ids,
                    once=True,
                    elapsed_ms=round(
                        (time.perf_counter() - cold_perf_sample_start) * 1000,
                        3,
                    ),
                )

        # In async scheduling + PP, broadcast sampled token ids from the
        # last PP rank so other PP ranks can receive them without going
        # through the scheduler/engine IPC path.
        if self.use_async_scheduling:
            pp = get_pp_group()
            if pp.world_size > 1 and pp.is_last_rank:
                self._pp_broadcast_prev_sampled_token_ids(sampler_output.sampled_token_ids)

        if cold_perf_req_ids:
            log_cold_perf_event(
                "decoder_sample_complete",
                request_ids=cold_perf_req_ids,
                once=True,
                elapsed_ms=round(
                    (time.perf_counter() - cold_perf_sample_start) * 1000, 3
                ),
                output_request_count=len(req_ids_output_copy),
            )

        stage_started = time.perf_counter() if sample_trace_req_ids else 0.0
        if self.use_async_scheduling:
            output = AsyncGPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                sampled_token_ids=sampler_output.sampled_token_ids,
                logprobs_tensors=sampler_output.logprobs_tensors,
                invalid_req_indices=invalid_req_indices,
                async_output_copy_stream=self.async_output_copy_stream,
                vocab_size=self.input_batch.vocab_size,
            )
            if sample_trace_req_ids:
                output._ascend_cold_perf_request_ids = sample_trace_req_ids
        else:
            output = model_runner_output
        if sample_trace_req_ids:
            _record_sample_stage(
                cold_perf_sample_stages,
                "async_output_build_ms",
                stage_started,
            )
            mtp_wall_ms = cold_perf_sample_stages.get("mtp_draft_wall_ms")
            if mtp_wall_ms is not None:
                measured_mtp_ms = sum(
                    cold_perf_sample_stages.get(f"{name}_wall_ms", 0.0)
                    for name in (
                        "mtp_prepare_next",
                        "mtp_valid_count_copy",
                        "mtp_prepare_inputs",
                        "mtp_graph",
                        "mtp_readback",
                    )
                )
                cold_perf_sample_stages["mtp_unattributed_wall_ms"] = max(0.0, mtp_wall_ms - measured_mtp_ms)
            sample_elapsed_ms = (time.perf_counter() - cold_perf_sample_start) * 1000
            if current_npu_intervals is not None:
                sample_stalled = sample_elapsed_ms >= _COLD_PERF_SLOW_SAMPLE_MS
                for interval in current_npu_intervals:
                    interval.force_emit |= sample_stalled
            _log_slow_sample_invocation(
                sample_trace_req_ids,
                sample_elapsed_ms,
                (time.thread_time_ns() - cold_perf_sample_thread_start) / 1e6,
                (time.process_time_ns() - cold_perf_sample_process_start) / 1e6,
                cold_perf_sample_stages,
            )
            self._drain_cold_perf_npu_intervals()
        self._cold_perf_current_sample_npu_intervals = None
        if production_decode:
            ended = time.perf_counter()
            if (ended - prefill_marks[0]) * 1000 >= _COLD_PERF_SLOW_SAMPLE_MS:
                self._slow_sample_phases = _sample_phase_times(prefill_marks, ended)
        elif prefill_marks is not None:
            _log_prefill_sample(scheduler_output, prefill_marks, self.use_async_scheduling)
        return output

    # overwrite _sample for lmhead_tp_enable and need_accepted_tokens
    def _sample(self, logits, spec_decode_metadata):
        # Sample the next token and get logprobs if needed.
        sampling_metadata = self.input_batch.sampling_metadata
        request_ids = tuple(getattr(self, "_cold_perf_sample_trace_req_ids", ()))
        metrics = getattr(self, "_cold_perf_active_sample_stages", None)
        if spec_decode_metadata is None:
            if lmhead_tp_enable() and logits is not None:
                logits = logits[: self.input_batch.num_reqs]
            if request_ids:
                return self._run_cold_perf_npu_stage(
                    "ordinary_sampler",
                    request_ids,
                    self.sampler,
                    logits=logits,
                    sampling_metadata=sampling_metadata,
                    metrics=metrics,
                )
            return self.sampler(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )

        if lmhead_tp_enable() and logits is not None:
            logits = logits[: len(spec_decode_metadata.logits_indices)]
        # Host summaries already time the complete sampler call. Preserve the
        # normal rejection forward; sub-stage recording is explicit device profiling.
        if not request_ids or not cold_perf_device_timing_enabled():
            return self.rejection_sampler(spec_decode_metadata, None, logits, sampling_metadata)

        def record_rejection_stage(name, operation, args, kwargs):
            return self._run_cold_perf_npu_stage(
                f"rejection_{name}", request_ids, operation, *args, metrics=metrics, **kwargs
            )

        recorder_token = set_stage_recorder(record_rejection_stage)
        try:
            sampler_output = self._run_cold_perf_npu_stage(
                "rejection_total",
                request_ids,
                self.rejection_sampler,
                spec_decode_metadata,
                None,
                logits,
                sampling_metadata,
                metrics=metrics,
            )
        finally:
            reset_stage_recorder(recorder_token)
        if metrics is not None:
            measured = sum(
                metrics.get(f"rejection_{name}_wall_ms", 0.0)
                for name in (
                    "bonus_index",
                    "bonus_sampler",
                    "target_index_cast",
                    "logits_processors",
                    "sampling_constraints",
                    "rejection_kernel",
                    "logprobs",
                )
            )
            metrics["rejection_unattributed_wall_ms"] = max(
                0.0, metrics.get("rejection_total_wall_ms", 0.0) - measured
            )
        return sampler_output

    # TODO: remove this func after eagle_proposer is refactored and
    #  _bookkeeping_sync is moved after propose_draft_token_ids
    def _bookkeeping_sync(
        self,
        scheduler_output: "SchedulerOutput",
        sampler_output: SamplerOutput,
        logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> tuple[
        LogprobsLists | None,
        list[list[int]],
        dict[str, LogprobsTensors | None],
        list[str],
        dict[str, int],
        list[int],
    ]:
        # TODO: implement PR 28597 from vllm
        discard_sampled_tokens_req_indices = self.discard_request_indices.np[: self.num_discarded_requests]
        for i in discard_sampled_tokens_req_indices:
            gen = self.input_batch.generators.get(int(i))
            if gen is not None:
                gen.set_offset(gen.get_offset() - 4)

        # Copy some objects so they don't get modified after returning.
        # This is important when using async scheduling.
        req_ids_output_copy = self.input_batch.req_ids.copy()
        req_id_to_index_output_copy = self.input_batch.req_id_to_index.copy()

        num_sampled_tokens = sampler_output.sampled_token_ids.shape[0]
        sampled_token_ids = sampler_output.sampled_token_ids
        logprobs_tensors = sampler_output.logprobs_tensors
        invalid_req_indices = []
        logprobs_lists = None
        if not self.use_async_scheduling:
            # Get the valid generated tokens.
            max_gen_len = sampled_token_ids.shape[-1]
            if max_gen_len == 1:
                # No spec decode tokens.
                valid_sampled_token_ids = self._to_list(sampled_token_ids)
                # Mask out the sampled tokens that should not be sampled.
                for i in discard_sampled_tokens_req_indices:
                    valid_sampled_token_ids[int(i)].clear()
                if logprobs_tensors is not None:
                    logprobs_lists = logprobs_tensors.tolists()
            else:
                # The parser already filters rejected rows and supplies the
                # cumulative request offsets in the returned LogprobsLists.
                valid_sampled_token_ids, logprobs_lists = AscendRejectionSampler.parse_output(
                    sampled_token_ids,
                    self.input_batch.vocab_size,
                    discard_sampled_tokens_req_indices,
                    logprobs_tensors=logprobs_tensors,
                )
        else:
            valid_sampled_token_ids = []
            invalid_req_indices = discard_sampled_tokens_req_indices.tolist()
            invalid_req_indices_set = set(invalid_req_indices)

            if self.num_spec_tokens <= 0:
                assert sampled_token_ids.shape[-1] == 1
                # Cache the sampled tokens on the NPU and avoid CPU sync.
                # These will be copied into input_ids in the next step
                # when preparing inputs.
                self.input_batch.prev_sampled_token_ids = sampled_token_ids

            self.input_batch.prev_req_id_to_index = {
                req_id: i for i, req_id in enumerate(self.input_batch.req_ids) if i not in invalid_req_indices_set
            }

        # Cache the sampled tokens in the model runner, so that the scheduler
        # doesn't need to send them back.
        # NOTE(woosuk): As an exception, when using PP, the scheduler sends
        # the sampled tokens back, because there's no direct communication
        # between the first-stage worker and the last-stage worker.
        req_ids = self.input_batch.req_ids
        for req_idx in range(num_sampled_tokens):
            if self.use_async_scheduling:
                sampled_ids = [-1] if req_idx not in invalid_req_indices_set else None
            else:
                sampled_ids = valid_sampled_token_ids[req_idx]

            num_sampled_ids: int = len(sampled_ids) if sampled_ids else 0

            if not sampled_ids:
                continue

            start_idx = self.input_batch.num_tokens_no_spec[req_idx]
            end_idx = start_idx + num_sampled_ids
            assert end_idx <= self.max_model_len, (
                "Sampled token IDs exceed the max model length. "
                f"Total number of tokens: {end_idx} > max_model_len: "
                f"{self.max_model_len}"
            )

            self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = sampled_ids
            self.input_batch.is_token_ids[req_idx, start_idx:end_idx] = True
            self.input_batch.num_tokens_no_spec[req_idx] = end_idx
            self.input_batch.num_tokens[req_idx] = end_idx

            req_id = req_ids[req_idx]
            req_state = self.requests[req_id]
            req_state.output_token_ids.extend(sampled_ids)

        # Compute prompt logprobs if needed.
        prompt_logprobs_dict = self._get_prompt_logprobs_dict(
            hidden_states[:num_scheduled_tokens],
            scheduler_output.num_scheduled_tokens,
        )

        return (
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        )

    # all-gather one hidden-states in sp scene
    @staticmethod
    def _all_gather_hidden_states(hidden_states):
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        pad_size = get_forward_context().pad_size
        if pad_size > 0:
            hidden_states = hidden_states[:-pad_size, :]

        return hidden_states

    # all-gather a list of hidden-states in sp scene
    @staticmethod
    def _all_gather_hidden_states_list(hidden_states_list):
        return [NPUModelRunner._all_gather_hidden_states(hidden_states) for hidden_states in hidden_states_list]

    # all-gather hidden-states in last layer with aux-hidden-states in sp scene
    @staticmethod
    def _all_gather_hidden_states_and_aux(hidden_states):
        if isinstance(hidden_states, tuple):
            return (
                NPUModelRunner._all_gather_hidden_states(hidden_states[0]),
                NPUModelRunner._all_gather_hidden_states_list(hidden_states[1]),
            )
        return NPUModelRunner._all_gather_hidden_states(hidden_states)

    def _coordinate_sfa_full_graph_preparation(
        self,
        local_error: BaseException | None,
        dummy_run: bool,
    ) -> None:
        """Propagate graph-preparation failure before target collectives."""
        if getattr(self, "_sfa_independent", None) is not None:
            if local_error is not None:
                raise local_error  # WorkerProc fails the guarded epoch, including idle peers.
            return
        if not dummy_run and uses_local_sfa_fail_stop(
            self.vllm_config.parallel_config
        ):
            # One local supervisor owns this TP-only worker cohort. Healthy
            # forwards need no CPU collective or failure tensor.
            if local_error is not None:
                logger.critical(
                    "[SFA full graph] source/metadata preparation failed; "
                    "exiting worker to notify the local executor supervisor",
                    exc_info=(
                        type(local_error),
                        local_error,
                        local_error.__traceback__,
                    ),
                )
                exit_failed_sfa_worker(local_error)
            return

        # Capture and unsupported executor topologies still agree before
        # entering EP/TP collectives (including idle DP ranks).
        failed = torch.tensor([int(local_error is not None)], dtype=torch.int32)
        groups = self._sfa_preparation_groups
        if groups is None:
            groups = tuple((f"sfa_full_graph::prepare_agreement_{name}", group.cpu_group)
                           for name, group in (("tp", get_tp_group()), ("dp", get_dp_group()))
                           if group.world_size > 1)
        for label, cpu_group in groups:
            with record_function_or_nullcontext(label):
                dist.all_reduce(
                    failed,
                    op=dist.ReduceOp.MAX,
                    group=cpu_group,
                )
        if failed.item():
            raise RuntimeError(
                "[SFA full graph] source/metadata preparation failed on this "
                "or a peer worker"
            ) from local_error

    def _sfa_forward_context(self, **kwargs):
        single = getattr(self, "_sfa_single_agreement", None)
        if single is not None and single.active and self._sfa_full_graph.sealed:
            return single.forward_context(kwargs)
        return set_ascend_forward_context(**kwargs)

    def _prepare_single_agreement(self, idle):
        single = self._sfa_single_agreement
        if not idle or single.previous is None or not single.previous[1]:
            return None
        metadata = single.context_kwargs["attn_metadata"]
        return single.prepare(self, metadata, None, (), idle=True)

    @staticmethod
    def _clear_sfa_idle_metadata(metadata):
        for field_name in ("slot_mapping", "indexer_slot_mapping", "indexer_c8_slot_mapping"):
            value = getattr(metadata, field_name, None)
            if value is not None:
                value.fill_(-1)
        # Builder-owned extended tables: do not mutate the live
        # input batch's block table or cached physical ownership.
        dcp = getattr(metadata, "sfa_dcp", None)
        if dcp is not None:
            dcp.local_seq_lens.zero_()
            dcp.row_requests.fill_(-1)
        if getattr(metadata, "decode_remap_boundary", None) is not None:
            metadata.block_table.zero_()
            metadata.indexer_block_table.zero_()
            physical_table = getattr(metadata, "indexer_c8_block_table", None)
            if physical_table is not None:
                physical_table.zero_()
            metadata.seq_lens.zero_()
            if getattr(metadata, "dsa_cp_context", None) is not None:
                metadata.dsa_cp_context.actual_seq_lengths_key.zero_()
                metadata.dsa_cp_context.slot_mapping_cp.fill_(-1)

    def _prepare_sfa_full_graph_call(self, graph_kwargs, num_tokens_padded, *, sources=None, agree=True):
        """Prepare one full-SFA call without submitting model work."""
        context = get_forward_context()
        shared_groups = getattr(self, "_shared_resident_groups", ())
        graph_inputs = {} if context.staged_sfa_graph_dummy_run and not self._sfa_full_graph.sealed else None
        prepared_call = None
        if context.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            impls = self._staged_sfa_impls or self._collect_staged_sfa_impls()
            local_error = None
            try:
                source = ()
                request_ids = ()
                if not context.staged_sfa_graph_dummy_run:
                    request_ids = tuple(self.input_batch.req_ids[: self.input_batch.num_reqs])
                    source = sources if sources is not None else get_kv_transfer_group().prepare_sparse_graph_step(
                        self._staged_sfa_layer_names,
                        request_ids=request_ids,
                        frontiers=tuple(context.staged_sfa_route.frontiers),
                    )
                capacity = context.staged_sfa_graph_key.request_capacity
                if graph_inputs is not None:
                    metadata_checks = {}
                    for name, impl in impls:
                        graph_inputs[name] = impl.prepare_full_graph_layer(
                            name,
                            self.model_config.max_model_len,
                            bind_source=False,
                            metadata_checks=metadata_checks,
                        )
                    self._sfa_full_graph.register_transfers(
                        capacity, tuple(impl._full_graph_transfer for _, impl in impls)
                    )
                elif context.staged_sfa_graph_dummy_run:
                    registered = self._sfa_full_graph.get_transfers(capacity)
                    if len(registered) != len(impls):
                        raise RuntimeError("Full SFA transfer bundle changed after startup")
                    metadata_groups = {}
                    for (name, impl), transfer in zip(impls, registered):
                        if impl._staged_sfa_capture_state.runtime is None:
                            raise RuntimeError(f"Full SFA graph layer was not warmed up: {name}")
                        if impl._full_graph_transfers.get(capacity) is not transfer:
                            raise RuntimeError("Full SFA transfer bundle changed after startup")
                        metadata = context.attn_metadata[name]
                        if id(metadata) not in metadata_groups:
                            metadata_groups[id(metadata)] = (metadata, impl, [])
                        metadata_groups[id(metadata)][2].append(name)
                    for metadata, impl, names in metadata_groups.values():
                        self._sfa_full_graph.validate_idle_metadata(
                            names, impl.full_graph_metadata_inputs(metadata)
                        )
                        if not agree:
                            self._clear_sfa_idle_metadata(metadata)
                        impl.prepare_full_graph_metadata(metadata, context, reuse_dummy=True)
                else:
                    self._sfa_full_graph.get_transfers(capacity)
                    seen = set()
                    for name, impl in impls:
                        if impl._staged_sfa_capture_state.runtime is None:
                            raise RuntimeError(f"Full SFA graph layer was not warmed up: {name}")
                        metadata = context.attn_metadata[name]
                        if id(metadata) not in seen:
                            impl.prepare_full_graph_metadata(metadata, context)
                            seen.add(id(metadata))
                if shared_groups:
                    self._prepare_shared_resident_plans(num_tokens_padded)
                    if graph_inputs is not None:
                        graph_inputs["shared_resident_plans"] = {
                            group.members[0]: tuple(group.writes) for group in shared_groups
                        }
                if graph_inputs is not None and getattr(self._sfa_full_graph, "retrieval_overlap", None) is not None:
                    from vllm_ascend.attention.sfa_v1 import SHARED_RETRIEVAL_MAX_CUBE_TOKENS

                    self._sfa_full_graph.retrieval_overlap.prepare(
                        context.staged_sfa_graph_key, impls, shared_groups, SHARED_RETRIEVAL_MAX_CUBE_TOKENS,
                    )
                self._sfa_full_graph.bind_sources(source, request_ids)
                prepared_call = self._sfa_full_graph.prepare_run(graph_inputs=graph_inputs, **graph_kwargs)
            except Exception as exc:
                local_error = exc
            if agree:
                self._coordinate_sfa_full_graph_preparation(local_error, context.staged_sfa_graph_dummy_run)
            elif local_error is not None:
                raise local_error
        elif shared_groups:
            # Eager startup warmup also runs target collectives. Agree on
            # validation failures before any rank enters the model.
            local_error = None
            try:
                self._prepare_shared_resident_plans(num_tokens_padded)
            except Exception as exc:
                local_error = exc
            self._coordinate_sfa_full_graph_preparation(local_error, context.staged_sfa_graph_dummy_run)
        return prepared_call

    def _model_forward(
        self,
        num_tokens_padded: int,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: dict[str, Any],
    ):
        assert self.model is not None
        shared_groups = getattr(self, "_shared_resident_groups", ())
        try:
            context = get_forward_context()
            if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH and getattr(context, "staged_sfa_graph_key", None) is not None:
                graph_kwargs = dict(
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **model_kwargs,
                )
                single = getattr(self, "_sfa_single_agreement", None)
                if single is not None and single.prepared is not None:
                    prepared_call = single.prepared.call
                    if not single.complete:
                        self._coordinate_sfa_full_graph_preparation(None, context.staged_sfa_graph_dummy_run)
                else:
                    prepared_call = self._prepare_sfa_full_graph_call(
                        graph_kwargs, num_tokens_padded, agree=getattr(self, "_sfa_independent", None) is None,
                    )
                output = self._sfa_full_graph.run(
                    self._run_sfa_full_graph_target,
                    **({"prepared": prepared_call} if prepared_call is not None else graph_kwargs),
                )
                if (
                    not getattr(self, "_sfa_full_graph_live_replay_logged", False)
                    and not context.staged_sfa_graph_dummy_run
                ):
                    self._sfa_full_graph_live_replay_logged = True
                if single is not None and single.active and self._sfa_full_graph.sealed:
                    single.remember(context, graph_kwargs)
                return output
            single = getattr(self, "_sfa_single_agreement", None)
            local_error = None
            try:
                if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
                    prepare_native_sparse_boundaries(self._staged_sfa_impls, context.attn_metadata)
                if shared_groups:
                    self._prepare_shared_resident_plans(num_tokens_padded)
            except Exception as exc:
                if single is None or not single.native_second:
                    raise
                local_error = exc
            if single is not None:
                single.previous = None
                if single.native_second:
                    self._coordinate_sfa_full_graph_preparation(local_error, False)
            hidden_states = self.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **model_kwargs,
            )
            forward_context = get_forward_context()
            assert forward_context is not None
            # Export the already-recorded post-forward dependency for an explicitly
            # armed live or RemoteFill submission without adding a layer callback,
            # tensor copy, or device synchronization to the compute path.
            _capture_live_source_event_handoff()
            if (
                forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
                and not forward_context.capturing
                and not self.use_sparse
            ):
                assert positions is not None
                update_full_graph_params(
                    self.attn_backend,
                    self.update_stream,
                    forward_context,
                    num_tokens_padded,
                    self.vllm_config,
                    self.speculative_config,
                    positions.shape[0],
                )
            if get_forward_context().flash_comm_v1_enabled and not isinstance(hidden_states, IntermediateTensors):
                hidden_states = self._all_gather_hidden_states_and_aux(hidden_states)
            return hidden_states

        except BaseException:
            if shared_groups:
                self._shared_resident_failed = True
            raise

    def _run_sfa_full_graph_target(self, **kwargs: Any) -> Any:
        """Include the target tail gather in the root capture, not in replay Python."""
        hidden_states = self.model(**kwargs)
        if get_forward_context().flash_comm_v1_enabled and not isinstance(hidden_states, IntermediateTensors):
            hidden_states = self._all_gather_hidden_states_and_aux(hidden_states)
        return hidden_states

    def _pad_for_sequence_parallelism(self, num_scheduled_tokens: int) -> int:
        # Pad tokens to multiple of tensor_parallel_size when
        # enabled collective fusion for SP
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        flashcomm1 = enable_sp(self.vllm_config)
        if flashcomm1 or enable_sp_by_pass():
            if flashcomm1 and self._staged_sfa_graph_capture_sizes and (not enable_dsa_cp() or enable_dsa_cp_decoder()):
                # Keep request/KV graph rows unchanged; FC1 pads only its collectives.
                return num_scheduled_tokens
            return round_up(num_scheduled_tokens, tp_size)
        return num_scheduled_tokens

    def _sync_batch_across_dp(
        self,
        num_tokens_padded: int | None = None,
        cudagraph_mode: int = 0,
        allow_dp_padding: bool = False,
        staged_sfa_route_action: StagedSFARouteAction | None = None,
        staged_sfa_bounded_decode: bool = True,
    ) -> tuple[
        bool,
        torch.Tensor | None,
        int,
        StagedSFARouteAction | None,
    ]:
        """
        Coordinates amongst all DP ranks to determine if and how the full batch
        should be split into microbatches.

        Args:
            num_tokens_padded: Number of tokens including any non-DP padding (CUDA graphs,
                TP, etc)
            cudagraph_mode: The cudagraph mode for this rank (0=NONE, 1=PIECEWISE, 2=FULL)
            staged_sfa_route_action: Optional staged-SFA admission verdict for
                this rank, packed into the same DP collective.
            staged_sfa_bounded_decode: Whether this rank needs the bounded
                target layout (ragged queries or idle participation).

        Returns: tuple[
            ubatch_slices: if this is set then all DP ranks have agreed to
            microbatch
            num_tokens_after_padding: A tensor containing the total number of
            tokens per-microbatch for each DP rank including padding. Will be
            padded up to the max value across all DP ranks when allow_dp_padding
            is True.
            synced_cudagraph_mode: The synchronized cudagraph mode (min across ranks)
            synced_staged_sfa_route_action: The strongest staged-SFA verdict
                across ranks, or None when staged SFA is not configured.
        ]

        """

        # TODO: In vLLM, the only thing that needs to be synced is num_tokens, but in
        # our case, we still need to sync the other two flags as well. So we need to
        # include them in the all_reduce operation, and more over, we CANNOT skip it
        # even if we are running in eager mode, which harms performance.
        # FIXME: Restore the `or self.vllm_config.model_config.enforce_eager` here
        # immediately once the other two flags are no longer needed.

        # Never reuse a previous step's layout agreement.
        self._staged_sfa_dp_bounded_decode = True
        self._staged_sfa_diagnostic_peer_votes = None
        if self.dp_size == 1:
            return False, None, cudagraph_mode, staged_sfa_route_action

        independent = getattr(self, "_sfa_independent", None)
        if independent is not None:
            route = (
                _STAGED_SFA_ROUTE_ACTIONS.index(staged_sfa_route_action)
                if staged_sfa_route_action is not None else -1
            )
            counts = independent.agree(
                num_tokens_padded, cudagraph_mode, route, staged_sfa_bounded_decode,
                requests=self.input_batch.num_reqs,
            )
            self._staged_sfa_dp_bounded_decode = staged_sfa_bounded_decode
            return False, counts, cudagraph_mode, staged_sfa_route_action

        # Collective shape is a wire protocol and must match on every DP rank.
        # A neutral/bootstrap rank may have no local route while its peer uses
        # staged SFA, so retain the route row whenever staged SFA is configured.
        staged_route_protocol = bool(
            getattr(self, "_staged_sfa_graph_capture_sizes", ())
        ) or staged_sfa_route_action is not None
        full_layout_protocol = staged_route_protocol and sfa_full_graph_enabled(self.vllm_config)
        rows = 4 if full_layout_protocol else 3 if staged_route_protocol else 2
        tensor = self._dp_batch_sync_buffers.get(rows)
        if tensor is None or tensor.shape[1] != self.dp_size:
            tensor = torch.empty(
                rows,
                self.dp_size,
                device="cpu",
                dtype=torch.int32,
            )
            self._dp_batch_sync_buffers[rows] = tensor
        tensor.zero_()
        num_tokens_across_dp = tensor[0]

        if self._skip_all_reduce_across_dp_group() and not sfa_full_graph_enabled(self.vllm_config):
            num_tokens_across_dp.fill_(num_tokens_padded)
            return (
                False,
                num_tokens_across_dp,
                cudagraph_mode,
                staged_sfa_route_action,
            )

        tensor[0, self.dp_rank] = num_tokens_padded
        tensor[1, self.dp_rank] = cudagraph_mode
        if staged_sfa_route_action is not None:
            tensor[2, self.dp_rank] = _STAGED_SFA_ROUTE_ACTIONS.index(
                staged_sfa_route_action
            )
        if full_layout_protocol:
            tensor[3, self.dp_rank] = int(staged_sfa_bounded_decode)
        single = getattr(self, "_sfa_single_agreement", None)
        with record_function_or_nullcontext("ascend::dp_layout_agreement"):
            if single is not None and single.active and self._sfa_full_graph.sealed:
                tensor = single.vote(self, tensor[:, self.dp_rank], idle=getattr(self, "_sfa_dp_idle", False))
                num_tokens_across_dp = single.counts
                num_tokens_across_dp.copy_(tensor[0])
            else:
                dist.all_reduce(tensor, group=get_dp_group().cpu_group)
        if full_layout_protocol:
            self._staged_sfa_dp_bounded_decode = bool(tensor[3].max().item())

        max_num_tokens = int(num_tokens_across_dp.max().item())
        synced_route_action = (
            _STAGED_SFA_ROUTE_ACTIONS[int(tensor[2, :].max().item())]
            if staged_sfa_route_action is not None
            else None
        )

        # Reuse the completed CPU agreement for exceptional-route attribution.
        # Snapshot before padding overwrites token counts, and never retain the
        # tensor: both ordinary and combined agreement buffers are reused.
        synced_cudagraph_mode = _post_process_cudagraph_mode(tensor)
        if staged_route_protocol and (
            (synced_route_action is not None and synced_route_action != StagedSFARouteAction.STAGED)
            or synced_cudagraph_mode != cudagraph_mode
        ):
            self._staged_sfa_diagnostic_peer_votes = {
                "tokens_before_padding": tensor[0].tolist(),
                "graph_modes": tensor[1].tolist(),
                "actions": [
                    "staged_or_neutral" if value == 0 else _STAGED_SFA_ROUTE_ACTIONS[value].value
                    for value in tensor[2].tolist()
                ],
                "bounded_decode": tensor[3].tolist() if full_layout_protocol else None,
            }

        if allow_dp_padding or (
            sfa_full_graph_enabled(self.vllm_config) and staged_sfa_route_action is not None
        ):
            # A decode rank may have requested graph padding while a prefill
            # peer requested eager. Keep the token vector identical on both
            # sides even when the group chooses the native route.
            num_tokens_across_dp.fill_(max_num_tokens)

        return (
            False,
            num_tokens_across_dp,
            synced_cudagraph_mode,
            synced_route_action,
        )

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = False,
        force_eager: bool = False,
        # For cudagraph capture TODO(lucas): Refactor how we capture cudagraphs (will
        # be improved in model runner v2)
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
        staged_sfa_route_action: StagedSFARouteAction | None = None,
        staged_sfa_dp_idle: bool = False,
    ) -> tuple[
        CUDAGraphMode,
        BatchDescriptor,
        bool,
        torch.Tensor | None,
        CUDAGraphStat | None,
    ]:
        full_decode = (
            sfa_full_graph_enabled(self.vllm_config)
            and staged_sfa_route_action == StagedSFARouteAction.STAGED
        )
        graph_tokens = num_reqs * self.decode_threshold if full_decode else num_tokens
        num_tokens_padded = self._pad_for_sequence_parallelism(graph_tokens)
        is_all_decode = np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] > 0)
        uniform_decode = (
            (
                (is_all_decode if self.speculative_config else True)
                and (max_num_scheduled_tokens == self.uniform_decode_query_len)
                and (num_tokens == max_num_scheduled_tokens * num_reqs)
            )
            if force_uniform_decode is None
            else force_uniform_decode
        )
        # Encoder-decoder models only support CG for decoder_step > 0 (no enc_output
        # is present). Also, chunked-prefill is disabled, so batch are uniform.
        has_encoder_output = self.model_config.is_encoder_decoder and num_encoder_reqs > 0
        num_active_loras = (
            force_num_active_loras
            if force_num_active_loras is not None
            else len(self.input_batch.lora_id_to_lora_request)
        )
        has_lora = num_active_loras > 0 if force_has_lora is None else force_has_lora

        # ruff: noqa: E731
        def dispatch_cudagraph(num_tokens, disable_full=False, valid_modes=None):
            if force_eager:
                return (CUDAGraphMode.NONE, BatchDescriptor(num_tokens_padded))

            return self.cudagraph_dispatcher.dispatch(
                num_tokens=num_tokens,
                has_lora=has_lora,
                uniform_decode=uniform_decode,
                valid_modes=valid_modes,
                invalid_modes={CUDAGraphMode.FULL} if disable_full else None,
                num_active_loras=num_active_loras,
            )

        cudagraph_mode, batch_descriptor = dispatch_cudagraph(num_tokens_padded, use_cascade_attn or has_encoder_output)
        num_tokens_padded = batch_descriptor.num_tokens
        if enable_sp(self.vllm_config):
            assert batch_descriptor.num_tokens == self._pad_for_sequence_parallelism(batch_descriptor.num_tokens), (
                "Sequence parallelism requires num_tokens to be a multiple of tensor parallel size"
            )
        # Extra coordination when running data-parallel since we need to coordinate
        # across ranks
        should_ubatch, num_tokens_across_dp = False, None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            (
                _,
                num_tokens_across_dp,
                synced_cudagraph_mode,
                staged_sfa_route_action,
            ) = self._sync_batch_across_dp(
                num_tokens_padded=num_tokens_padded,
                cudagraph_mode=cudagraph_mode.value,
                allow_dp_padding=(cudagraph_mode != CUDAGraphMode.NONE) or enable_sp(self.vllm_config),
                staged_sfa_route_action=staged_sfa_route_action,
                # Dummy Q2 rows are not real uniform requests: the idle rank
                # must use private zero-length tables. Agree on the topology,
                # not just the token count, before replaying captured EP ops.
                staged_sfa_bounded_decode=staged_sfa_dp_idle or not uniform_decode,
            )

            # Independent mode returns synthetic local counts; its route is final.
            if num_tokens_across_dp is not None and getattr(self, "_sfa_independent", None) is None:
                dp_rank = self.parallel_config.data_parallel_rank
                agreed_num_tokens = int(num_tokens_across_dp[dp_rank].item())
                if (
                    agreed_num_tokens != num_tokens_padded
                    or synced_cudagraph_mode != cudagraph_mode.value
                ):
                    num_tokens_padded = agreed_num_tokens
                    cudagraph_mode, batch_descriptor = dispatch_cudagraph(
                        num_tokens_padded,
                        valid_modes={CUDAGraphMode(synced_cudagraph_mode)},
                    )
                    # The synchronized count must identify an exact graph key.
                    assert batch_descriptor.num_tokens == num_tokens_padded
        cudagraph_stats = None
        if self.vllm_config.observability_config.cudagraph_metrics:
            cudagraph_stats = CUDAGraphStat(
                num_unpadded_tokens=num_tokens,
                num_padded_tokens=batch_descriptor.num_tokens,
                num_paddings=batch_descriptor.num_tokens - num_tokens,
                runtime_mode=str(cudagraph_mode),
            )
        self._staged_sfa_dp_route_action = staged_sfa_route_action

        return (
            cudagraph_mode,
            batch_descriptor,
            should_ubatch,
            num_tokens_across_dp,
            cudagraph_stats,
        )

    def _build_attention_metadata(
        self,
        num_tokens: int,
        num_reqs: int,
        max_query_len: int,
        num_tokens_padded: int | None = None,
        num_reqs_padded: int | None = None,
        ubatch_slices: UBatchSlices | None = None,
        logits_indices: torch.Tensor | None = None,
        use_spec_decode: bool = False,
        for_cudagraph_capture: bool = False,
        staged_sfa_graph_dummy_run: bool = False,
        num_scheduled_tokens: dict[str, int] | None = None,
        num_scheduled_tokens_np: np.ndarray | None = None,
        cascade_attn_prefix_lens: list[list[int]] | None = None,
        cold_compact_resumes: tuple[bool, ...] = (),
        resident_remap_frontiers: tuple[int, ...] | None = None,
        full_graph: bool = False,
        dsa_dcp_scheduler_output: SchedulerOutput | None = None,
        dsa_dcp_graph_key: StagedSFAGraphKey | None = None,
    ) -> tuple[PerLayerAttnMetadata, CommonAttentionMetadata | None]:
        """
        :return: tuple[attn_metadata, spec_decode_common_attn_metadata]
        """
        # Attention metadata is not needed for attention free models
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return {}, None
        num_tokens_padded = num_tokens_padded or num_tokens
        num_reqs_padded = num_reqs_padded or num_reqs
        attn_metadata: PerLayerAttnMetadata = {}
        if ubatch_slices is not None:
            attn_metadata = [dict() for _ in range(len(ubatch_slices))]
        if for_cudagraph_capture:
            # For some attention backends (e.g. FA) with sliding window models we need
            # to make sure the backend see a max_seq_len that is larger to the sliding
            # window size when capturing to make sure the correct kernel is selected.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = self.seq_lens.np[:num_reqs].max().item()
        if use_spec_decode and self.need_accepted_tokens:
            self.num_accepted_tokens.np[:num_reqs] = self.input_batch.num_accepted_tokens_cpu[:num_reqs]
            self.num_accepted_tokens.np[num_reqs:].fill(1)
            self.num_accepted_tokens.copy_to_gpu()

        kv_cache_groups = self.kv_cache_config.kv_cache_groups

        def _get_pcp_metadata(block_table_tensor):
            if not self.use_cp:
                return None, block_table_tensor
            return self.pcp_manager.generate_pcp_metadata(
                num_tokens,
                self.query_lens,
                self.input_batch,
                num_scheduled_tokens_np,
                block_table_tensor,
                num_reqs_padded,
                num_reqs,
            )

        # P layers revisit the same (KV group, bank) views. Prepare their
        # padding once per forward, not once per layer. Keep CP and routed-expert
        # side effects on their existing path.
        prefill_bank_views = (
            {}
            if self.layerwise_prefill_p_node and not self.use_cp
            and not self.model_config.enable_return_routed_experts
            else None
        )
        def _get_block_table_and_slot_mapping(
            kv_cache_gid: int,
            bank: int = 0,
        ):
            if self.layerwise_prefill_p_node:
                cache_key = (kv_cache_gid, bank)
                if prefill_bank_views is not None:
                    cached_views = prefill_bank_views.get(cache_key)
                    if cached_views is not None:
                        return cached_views
            assert num_reqs_padded is not None and num_tokens_padded is not None
            kv_cache_spec = kv_cache_groups[kv_cache_gid].kv_cache_spec
            if self.pcp_size > 1:
                total_num_pcp_pads = sum(self.pcp_manager.num_pcp_pads_cpu[:num_reqs])
                if self.pcp_manager.pcp_use_hybrid_attn:
                    num_scheduled_tokens_padded = self.pcp_manager.num_scheduled_tokens_padded
                    assert num_scheduled_tokens_padded is not None
                    maybe_pcp_full_tokens = sum(num_scheduled_tokens_padded) * self.pcp_size - total_num_pcp_pads
                else:
                    maybe_pcp_full_tokens = num_tokens * self.pcp_size - total_num_pcp_pads
            else:
                maybe_pcp_full_tokens = num_tokens_padded
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                blk_table_tensor = torch.zeros(
                    (num_reqs_padded, 1),
                    dtype=torch.int32,
                    device=self.device,
                )
                slot_mapping = torch.zeros(
                    (num_tokens_padded,),
                    dtype=torch.int64,
                    device=self.device,
                )
            else:
                if self.layerwise_prefill_p_node:
                    block_tables_by_bank = getattr(
                        self.input_batch,
                        "layerwise_prefill_block_tables",
                        (self.input_batch.block_table,),
                    )
                    if bank < 0 or bank >= len(block_tables_by_bank):
                        raise RuntimeError(
                            f"invalid layerwise-prefill bank {bank}"
                        )
                    blk_table = block_tables_by_bank[bank][kv_cache_gid]
                else:
                    blk_table = self.input_batch.block_table[kv_cache_gid]
                slot_mapping = blk_table.slot_mapping.gpu[:maybe_pcp_full_tokens]
                maybe_num_reqs_padded = num_reqs_padded * self.decode_token_per_req if self.use_cp else num_reqs_padded
                blk_table_tensor = blk_table.get_device_tensor()[:maybe_num_reqs_padded]

                # Fill unused with -1. Needed for reshape_and_cache in full cuda
                # graph mode. `blk_table_tensor` -1 to match mamba PAD_SLOT_ID
                if self.pcp_size == 1:
                    if num_tokens < num_tokens_padded:
                        slot_mapping[num_tokens:num_tokens_padded].fill_(-1)
                    if num_reqs < num_reqs_padded:
                        blk_table_tensor[num_reqs:num_reqs_padded].fill_(0)
            if self.pcp_size > 1:
                slot_mapping = self.pcp_manager.get_padded_slot_mapping(
                    num_tokens,
                    num_tokens_padded,
                    slot_mapping,
                )
            if self.model_config.enable_return_routed_experts and kv_cache_gid == 0:
                self.cpu_slot_mapping = slot_mapping.cpu().numpy()
            if prefill_bank_views is not None:
                prefill_bank_views[cache_key] = blk_table_tensor, slot_mapping
            return blk_table_tensor, slot_mapping

        block_table_gid_0, slot_mapping_gid_0 = _get_block_table_and_slot_mapping(0)
        self.long_seq_metadata, block_table_gid_0 = _get_pcp_metadata(block_table_gid_0)

        staged_dummy_prompt_lens = None
        staged_dummy_computed_tokens = None
        staged_dummy_request_ids = None
        resident_state_enabled = self._resident_state_registry is not None
        scheduled = (
            np.asarray(num_scheduled_tokens_np).reshape(-1)
            if staged_sfa_graph_dummy_run or resident_state_enabled
            else None
        )
        if staged_sfa_graph_dummy_run:
            query_width = max_query_len if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH else self.decode_threshold
            assert scheduled is not None
            if (
                num_tokens != num_reqs * query_width
                or num_tokens_padded != num_reqs_padded * query_width
                or num_reqs > num_reqs_padded
                or scheduled.shape != (num_reqs,)
                or not np.all(scheduled == query_width)
            ):
                raise RuntimeError(
                    'The staged SFA graph dummy metadata does not match its '
                    f'fixed query width {query_width}.'
                )
            staged_dummy_prompt_lens = (
                _staged_sfa_dummy_remap_boundaries(
                    self.seq_lens.np[:num_reqs],
                    query_width,
                    self.dsa_index_topk,
                )
            )
            if staged_dummy_prompt_lens.shape != (num_reqs,):
                raise RuntimeError(
                    'The staged SFA graph dummy remap boundary shape differs '
                    f'from num_reqs={num_reqs}: '
                    f'{staged_dummy_prompt_lens.shape}.'
                )
            staged_dummy_computed_tokens = torch.zeros_like(
                self.input_batch.num_computed_tokens_cpu_tensor[
                    :num_reqs_padded
                ]
            )
            staged_dummy_computed_tokens[:num_reqs].copy_(
                torch.from_numpy(staged_dummy_prompt_lens).to(
                    dtype=staged_dummy_computed_tokens.dtype
                )
            )
            staged_dummy_request_ids = self._staged_sfa_dummy_request_ids(
                num_reqs
            )

        dcp_batch = None
        if getattr(self, "_dsa_dcp_origins", None) is not None:
            dcp_batch, resident_remap_frontiers = self._prepare_sfa_dcp_batch(
                num_reqs, num_tokens, num_tokens_padded, dsa_dcp_scheduler_output,
                graph_key=dsa_dcp_graph_key,
                graph_frontiers=resident_remap_frontiers if dsa_dcp_graph_key is not None else None,
            )
        resident_compatible = (
            dcp_batch is not None
            or not resident_state_enabled
            or staged_sfa_graph_dummy_run
            or (
                self.attn_state
                in (
                    AscendAttentionState.DecodeOnly,
                    AscendAttentionState.SpecDecoding,
                )
                and (full_graph or num_tokens == num_reqs * self.decode_threshold)
                and num_tokens_padded == num_reqs_padded * self.decode_threshold
                and scheduled is not None
                and scheduled.shape == (num_reqs,)
                and np.all((scheduled >= 1) & (scheduled <= self.decode_threshold))
            )
        )
        (
            resident_state_indices,
            resident_state_generations,
            resident_state_indices_cpu,
            resident_state_generations_cpu,
        ) = self._prepare_resident_request_state(
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs_padded,
            is_dummy=staged_sfa_graph_dummy_run,
            resident_compatible=resident_compatible,
            remap_frontiers=resident_remap_frontiers,
        )

        cm_base = AscendCommonAttentionMetadata(
            query_start_loc=self.query_start_loc.gpu[: num_reqs_padded + 1],
            query_start_loc_cpu=self.query_start_loc.cpu[: num_reqs_padded + 1],
            seq_lens=self.seq_lens.gpu[:num_reqs_padded],
            # TODO
            seq_lens_cpu=self.seq_lens.cpu[:num_reqs_padded],
            # TODO
            num_computed_tokens_cpu=(
                staged_dummy_computed_tokens
                if staged_dummy_computed_tokens is not None
                else self.input_batch.num_computed_tokens_cpu_tensor[
                    :num_reqs_padded
                ]
            ),
            num_reqs=num_reqs_padded,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            block_table_tensor=block_table_gid_0,
            slot_mapping=slot_mapping_gid_0,
            causal=True,
            num_input_tokens=num_tokens_padded,
            actual_seq_lengths_q=self.actual_seq_lengths_q,
            positions=self.positions.gpu,
            attn_state=self.attn_state,
            decode_token_per_req=self.decode_token_per_req,
            prefill_context_parallel_metadata=self.long_seq_metadata,
            request_ids=(
                staged_dummy_request_ids
                if staged_dummy_request_ids is not None
                else (
                    self.input_batch.req_ids[:num_reqs]
                    if (self.dsa_shrink_latent or self.ascend_config.selected_kv_config.enabled)
                    else None
                )
            ),
            cold_compact_resumes=cold_compact_resumes,
            resident_state_indices=resident_state_indices,
            resident_state_generations=resident_state_generations,
            resident_state_indices_cpu=resident_state_indices_cpu,
            resident_state_generations_cpu=resident_state_generations_cpu,
            sfa_full_graph=full_graph,
            sfa_dcp=dcp_batch,
        )

        if logits_indices is not None and self.cache_config.kv_sharing_fast_prefill:
            cm_base.num_logits_indices = logits_indices.size(0)
            cm_base.logits_indices_padded = self._prepare_kv_sharing_fast_prefill(logits_indices)

        def _build_attn_group_metadata(
            kv_cache_gid: int,
            attn_gid: int,
            common_attn_metadata: CommonAttentionMetadata,
            ubid: int | None = None,
            layer_names: tuple[str, ...] | None = None,
            shared_prefill_metadata: AttentionMetadata | None = None,
        ) -> AttentionMetadata:
            attn_group = self.attn_groups[kv_cache_gid][attn_gid]
            builder = attn_group.get_metadata_builder(ubid or 0)
            cascade_attn_prefix_len = (
                cascade_attn_prefix_lens[kv_cache_gid][attn_gid] if cascade_attn_prefix_lens else 0
            )

            extra_attn_metadata_args = {}
            if use_spec_decode and isinstance(builder, GDNAttentionMetadataBuilder):
                assert ubid is None, "UBatching not supported with GDN yet"
                patch_torch_npu_argsort()
                extra_attn_metadata_args = dict(
                    num_accepted_tokens=self.num_accepted_tokens.gpu[:num_reqs_padded],
                    num_decode_draft_tokens_cpu=self.num_decode_draft_tokens.cpu[:num_reqs_padded],
                )

            attn_metadata_i = None
            if shared_prefill_metadata is not None and not for_cudagraph_capture:
                rebind = getattr(builder, "rebind_layerwise_prefill_metadata", None)
                if rebind is not None:
                    attn_metadata_i = rebind(shared_prefill_metadata, common_attn_metadata)

            if for_cudagraph_capture:
                attn_metadata_i = builder.build_for_cudagraph_capture(common_attn_metadata)
            elif attn_metadata_i is None:
                attn_metadata_i = builder.build(
                    common_prefix_len=cascade_attn_prefix_len,
                    common_attn_metadata=common_attn_metadata,
                    **extra_attn_metadata_args,
                )
                # NOTE(zxr): Due to the Triton operator does not deal with -1 padding in FullGraph mode,
                # the padding needs to be changed from -1 to 0 to avoid writing invalid mamba block.
                if self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs() \
                    and isinstance(builder, GDNAttentionMetadataBuilder) and attn_metadata_i.num_prefills == 0:
                    if attn_metadata_i.num_decodes == 0 and attn_metadata_i.num_spec_decodes > 0:
                        attn_metadata_i.spec_state_indices_tensor[attn_metadata_i.num_spec_decodes:].fill_(0)

            if ubid is None:
                assert isinstance(attn_metadata, dict)
                attn_metadata_dict = attn_metadata
            else:
                assert isinstance(attn_metadata, list)
                attn_metadata_dict = attn_metadata[ubid]

            for layer_name in layer_names or attn_group.layer_names:
                attn_metadata_dict[layer_name] = attn_metadata_i
            return attn_metadata_i

        # Prepare the attention metadata for each KV cache group and make layers
        # in the same group share the same metadata.
        spec_decode_common_attn_metadata = None
        for kv_cache_gid, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            cm = copy(cm_base)  # shallow copy
            # Basically only the encoder seq_lens, block_table and slot_mapping change
            # for each kv_cache_group.
            cm.encoder_seq_lens, cm.encoder_seq_lens_cpu = self._get_encoder_seq_lens(
                num_scheduled_tokens or {},
                kv_cache_group.kv_cache_spec,
                num_reqs_padded,
            )

            # Now, query_start_loc is padded.
            # But gdn needs an unpadded one.
            # gdn_query_start_loc is an unpadded version of query_start_loc.
            # TODO delete it if fia's check is removed.
            if self._has_gdn:
                attn_group = self.attn_groups[kv_cache_gid][0]
                builder = attn_group.get_metadata_builder(0)
                if use_spec_decode and isinstance(builder, GDNAttentionMetadataBuilder):
                    cm.query_start_loc_cpu = self.gdn_query_start_loc.cpu[: num_reqs_padded + 1]
                    cm.query_start_loc = self.gdn_query_start_loc.gpu[: num_reqs_padded + 1]

            if kv_cache_gid > 0:
                cm.block_table_tensor, cm.slot_mapping = _get_block_table_and_slot_mapping(kv_cache_gid)
            elif self.dsa_two_groups and len(self.kv_cache_config.kv_cache_groups) == 2:
                # DSA two-group mode: hand the indexer group's (group 1) table and
                # slots to the latent (SFA) builder; it mirrors them into its
                # metadata so the impl can read/write the indexer cache, which now
                # has its own block ids.
                cm.indexer_block_table_tensor, cm.indexer_slot_mapping = _get_block_table_and_slot_mapping(1)
                if self.dsa_shrink_latent:
                    # B2 compact-scratch decode: hand per-request prompt lengths
                    # (CPU) to the SFA builder, which expands them to per-ROW
                    # values (decode rows -> plen, prefill/padding rows -> 0 =
                    # no remap) and ships them to device.
                    plens_np = (
                        staged_dummy_prompt_lens.copy()
                        if staged_dummy_prompt_lens is not None
                        else self.input_batch.num_prompt_tokens[:num_reqs]
                    )
                    cm.prompt_lens_cpu = plens_np
            if (
                self.speculative_config
                and spec_decode_common_attn_metadata is None
                and not self.layerwise_prefill_p_node
            ):
                if isinstance(self.drafter, AscendEagleProposer | AscendDraftModelProposer):
                    if self.drafter.attn_layer_names[0] in kv_cache_group.layer_names:
                        spec_decode_common_attn_metadata = cm
                else:
                    spec_decode_common_attn_metadata = cm

            for attn_gid in range(len(self.attn_groups[kv_cache_gid])):
                if not self.layerwise_prefill_p_node:
                    _build_attn_group_metadata(kv_cache_gid, attn_gid, cm)
                    continue

                attn_group = self.attn_groups[kv_cache_gid][attn_gid]
                refs = self._layerwise_prefill_refs()
                # Only reuse within this group and this forward. Each layer
                # still owns a separate metadata object with its own bank views.
                shared_prefill_metadata = None
                for layer_name in attn_group.layer_names:
                    ref = refs.get(layer_name)
                    if ref is None:
                        raise RuntimeError(
                            "Layerwise-prefill layer is missing its bank "
                            f"reference: {layer_name}"
                        )
                    if ref.kv_group == 0:
                        indexer_ref = refs.get(
                            self._layerwise_prefill_indexer_sibling(layer_name)
                        )
                        layer_cm = (
                            self._layerwise_prefill_common_attn_metadata(
                                cm,
                                0,
                                ref.bank,
                                None if indexer_ref is None else indexer_ref.bank,
                                _get_block_table_and_slot_mapping,
                            )
                        )
                    else:
                        layer_cm = (
                            self._layerwise_prefill_common_attn_metadata(
                                cm,
                                1,
                                ref.bank,
                                None,
                                _get_block_table_and_slot_mapping,
                            )
                        )
                    shared_prefill_metadata = _build_attn_group_metadata(
                        kv_cache_gid,
                        attn_gid,
                        layer_cm,
                        layer_names=(layer_name,),
                        shared_prefill_metadata=shared_prefill_metadata,
                    )
                    if (
                        self.speculative_config
                        and self.layerwise_prefill_p_node
                        and spec_decode_common_attn_metadata is None
                        and isinstance(
                            self.drafter,
                            AscendEagleProposer | AscendDraftModelProposer,
                        )
                        and layer_name in self.drafter.attn_layer_names
                    ):
                        # The MTP cache row uses its own rotating bank; the
                        # proposer must build draft metadata from this banked
                        # metadata, not from the target's default bank.
                        spec_decode_common_attn_metadata = layer_cm
        if self.is_mm_prefix_lm:
            req_doc_ranges = {}
            for req_id in self.input_batch.req_ids:
                image_doc_ranges = []
                req_state = self.requests[req_id]
                for mm_feature in req_state.mm_features:
                    pos_info = mm_feature.mm_position
                    img_doc_range = pos_info.extract_embeds_range()
                    image_doc_ranges.extend(img_doc_range)
                req_idx = self.input_batch.req_id_to_index[req_id]
                req_doc_ranges[req_idx] = image_doc_ranges

            if isinstance(attn_metadata, list):
                for ub_metadata in attn_metadata:
                    for _metadata in ub_metadata.values():
                        _metadata.mm_prefix_range = req_doc_ranges  # type: ignore[attr-defined]
            else:
                for _metadata in attn_metadata.values():
                    _metadata.mm_prefix_range = req_doc_ranges  # type: ignore[attr-defined]

        if spec_decode_common_attn_metadata is not None and (
            num_reqs != num_reqs_padded or num_tokens != num_tokens_padded
        ):
            # Currently the drafter still only uses piecewise cudagraphs (and modifies
            # the attention metadata in directly), and therefore does not want to use
            # padded attention metadata.
            spec_decode_common_attn_metadata = spec_decode_common_attn_metadata.unpadded(num_tokens, num_reqs)
        return attn_metadata, spec_decode_common_attn_metadata

    def _should_build_dummy_attn_metadata(
        self,
        force_attention: bool = False,
        is_profile: bool = False,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
    ) -> bool:
        """
        Determine whether attention metadata should be built during dummy_run.
        SubClass can override this to add custom conditions.
        """
        # If force_attention is True, we always capture attention, Otherwise,
        # it only happens for cudagraph_runtime_mode=FULL.
        return force_attention or cudagraph_runtime_mode == CUDAGraphMode.FULL

    def _staged_sfa_dummy_batch_size(
        self,
        *,
        is_profile: bool,
        cudagraph_runtime_mode: CUDAGraphMode,
        allow_eager: bool,
        num_active_loras: int,
        num_tokens_unpadded: int,
        num_tokens_padded: int,
        num_reqs: int,
        num_scheduled_tokens: np.ndarray,
        batch_descriptor: BatchDescriptor,
        dp_route_action: StagedSFARouteAction | None,
    ) -> int | None:
        '''Return the fixed token capacity for a staged decode dummy batch.'''
        query_width = 1 + int(
            getattr(self.speculative_config, "num_speculative_tokens", 0)
        )
        if (
            not self._staged_sfa_graph_capture_sizes
            or is_profile
            or cudagraph_runtime_mode
            not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
            or (
                cudagraph_runtime_mode == CUDAGraphMode.NONE
                and not allow_eager
            )
            or num_active_loras != 0
            or dp_route_action != StagedSFARouteAction.STAGED
        ):
            return None

        batch_size = int(num_tokens_padded)
        if (
            batch_size not in self._staged_sfa_graph_capture_sizes
            or batch_descriptor != BatchDescriptor(num_tokens=batch_size)
            or num_tokens_unpadded <= 0
            or num_tokens_unpadded != num_reqs * query_width
            or num_reqs * query_width > batch_size
        ):
            return None

        scheduled = np.asarray(num_scheduled_tokens).reshape(-1)
        if (
            scheduled.shape != (num_reqs,)
            or not np.all(scheduled == query_width)
        ):
            return None
        return batch_size

    def _staged_sfa_local_route(
        self,
        *,
        num_tokens_unpadded: int,
        num_reqs: int,
        num_scheduled_tokens: np.ndarray,
        index_topk: int,
        has_cascade_attention: bool,
        request_ids: Any,
        kv_connector_metadata: Any,
        num_computed_tokens: Any = None,
        prompt_lens: Any = None,
        _validated_sparse_route: tuple[Any, tuple] | None = None,
    ) -> StagedSFARouteDecision:
        """Classify local scheduler/connector state before DP coordination."""
        graph_configured = bool(self._staged_sfa_graph_capture_sizes)
        query_width = 1 + int(
            getattr(self.speculative_config, "num_speculative_tokens", 0)
        )
        full_graph = sfa_full_graph_enabled(self.vllm_config)
        expected_state = (
            AscendAttentionState.DecodeOnly
            if query_width == 1
            else AscendAttentionState.SpecDecoding
        )
        is_decode_state = self.attn_state == expected_state or (
            full_graph and self.attn_state == AscendAttentionState.DecodeOnly
        )
        possible_cold_resume = False
        if (
            not (is_decode_state and graph_configured)
            and (
                not getattr(self, "layerwise_prefill_p_node", False)
                or self.dsa_shrink_latent
            )
            and num_computed_tokens is not None
            and prompt_lens is not None
        ):
            computed_probe = np.asarray(num_computed_tokens).reshape(-1)
            prompt_probe = np.asarray(prompt_lens).reshape(-1)
            possible_cold_resume = (
                computed_probe.shape == (num_reqs,)
                and prompt_probe.shape == (num_reqs,)
                and bool(np.any(computed_probe < prompt_probe))
            )
        if is_decode_state and graph_configured:
            metadata = unwrap_staged_sfa_connector_metadata(kv_connector_metadata)
            # Reuse only the same metadata object validated by this async step.
            if _validated_sparse_route is not None and _validated_sparse_route[0] is metadata:
                metadata_reason, frontiers, cold_resumes = _validated_sparse_route[1]
            else:
                metadata_reason, frontiers, cold_resumes = staged_sfa_metadata_sparse_route(metadata, request_ids)
        elif possible_cold_resume:
            frontiers, cold_resumes = native_sfa_cold_resume_layout(
                unwrap_staged_sfa_connector_metadata(kv_connector_metadata),
                request_ids,
                num_computed_tokens,
            )
        else:
            frontiers = ()
            cold_resumes = ()

        def native(reason, *failed_checks):
            # The computed-before-prompt guard can take precedence over a
            # connector rejection. Preserve that cause without validating twice.
            if is_decode_state and graph_configured and not metadata_reason.has_valid_frontiers:
                failed_checks += (f"connector_validation:{metadata_reason.value}",)
            return StagedSFARouteDecision(
                StagedSFARouteAction.SAFE_NATIVE,
                reason,
                frontiers=frontiers if cold_resumes else (),
                cold_compact_resumes=cold_resumes,
                failed_checks=failed_checks,
            )

        if not graph_configured:
            return native(StagedSFARouteReason.NOT_CONFIGURED, "no_capture_token_sizes")
        if full_graph and num_computed_tokens is not None and prompt_lens is not None:
            computed = np.asarray(num_computed_tokens).reshape(-1)
            prompts = np.asarray(prompt_lens).reshape(-1)
            # A one-token chunked-prefill tail is not a decode forward. A
            # marked cold resume, however, intentionally starts at prompt - 1.
            if computed.shape == prompts.shape == (num_reqs,) and any(
                computed[i] < prompts[i]
                and not (i < len(cold_resumes) and cold_resumes[i])
                for i in range(num_reqs)
            ):
                return native(StagedSFARouteReason.NOT_DECODE, "computed_before_prompt_without_validated_cold_resume")
        if is_decode_state:
            if any(cold_resumes):
                cold_computed_ends = getattr(cold_resumes, "computed_ends", frontiers)
                computed = (
                    np.asarray(num_computed_tokens).reshape(-1)
                    if num_computed_tokens is not None
                    else np.empty(0, dtype=np.int64)
                )
                prompts = (
                    np.asarray(prompt_lens).reshape(-1)
                    if prompt_lens is not None
                    else np.empty(0, dtype=np.int64)
                )
                histories = self.input_batch.num_tokens_no_spec[:num_reqs]
                marker_failures: list[str] = []
                if query_width != self.decode_threshold:
                    marker_failures.append("query_width")
                if len(cold_resumes) != num_reqs:
                    marker_failures.append("resume_count")
                if len(frontiers) != num_reqs:
                    marker_failures.append("frontier_count")
                if computed.shape != (num_reqs,):
                    marker_failures.append("computed_shape")
                if prompts.shape != (num_reqs,):
                    marker_failures.append("prompt_shape")
                if histories.shape != (num_reqs,):
                    marker_failures.append("history_shape")
                if not marker_failures:
                    for i, resume in enumerate(cold_resumes):
                        if not resume:
                            continue
                        if int(computed[i]) != int(histories[i]) - 1:
                            marker_failures.append(
                                f"computed_history_minus_one[{i}]"
                            )
                        if cold_computed_ends[i] != int(computed[i]):
                            marker_failures.append(
                                f"frontier_computed[{i}]"
                            )
                if marker_failures:
                    if cold_perf_detailed_enabled():
                        log_cold_perf_event(
                            "decoder_cold_compact_graph_reject",
                            request_ids=request_ids,
                            once=True,
                            failed_invariants=marker_failures,
                            cold_resume_indices=[
                                i
                                for i, resume in enumerate(cold_resumes)
                                if resume
                            ],
                            num_computed_tokens=computed.tolist(),
                            prompt_lens=prompts.tolist(),
                            remap_frontiers=list(frontiers),
                        )
                    return native(
                        StagedSFARouteReason.COLD_COMPACT_LAYOUT, *marker_failures
                    )
                cold_resumes = ColdResumeMarkers(cold_resumes, cold_computed_ends)
        if is_decode_state and metadata_reason == StagedSFARouteReason.ORDINARY_RESTORE:
            return native(metadata_reason)
        if getattr(self, "calculate_kv_scales", False):
            return native(StagedSFARouteReason.RUNTIME_MODE, "calculate_kv_scales")
        if getattr(self.vllm_config, "lora_config", None) is not None:
            return native(StagedSFARouteReason.LORA, "lora_configured")
        if not is_decode_state:
            return native(StagedSFARouteReason.NOT_DECODE, "attention_state_not_decode")
        if query_width not in (1, 2):
            return native(StagedSFARouteReason.SPECULATIVE_DECODE, "query_width_not_one_or_two")
        if has_cascade_attention:
            return native(StagedSFARouteReason.CASCADE, "cascade_attention")
        batch_size = int(num_tokens_unpadded)
        capture_sizes = self._staged_sfa_graph_capture_sizes
        if (
            batch_size <= 0
            or not capture_sizes
            or batch_size > capture_sizes[-1]
            or (not full_graph and num_reqs * query_width != batch_size)
            or (full_graph and num_reqs * query_width > capture_sizes[-1])
        ):
            return native(StagedSFARouteReason.UNSUPPORTED_BATCH, "local_batch_capacity_or_shape")
        scheduled = np.asarray(num_scheduled_tokens).reshape(-1)
        uniform_query_len = (
            query_width if scheduled.shape == (num_reqs,) and np.all(scheduled == query_width) else 0
        )
        if scheduled.shape != (num_reqs,) or (
            not uniform_query_len and (not full_graph or not np.all((scheduled >= 1) & (scheduled <= query_width)))
        ):
            return native(StagedSFARouteReason.NON_Q1, "scheduled_query_shape_or_width")
        if not full_graph and metadata_reason in (
            StagedSFARouteReason.DENSE_PREFIX_HIT,
            StagedSFARouteReason.MIXED_CONNECTOR_LOAD,
        ):
            return native(metadata_reason)
        if not metadata_reason.has_valid_frontiers:
            return StagedSFARouteDecision(
                StagedSFARouteAction.FATAL,
                metadata_reason,
            )
        if len(frontiers) != num_reqs:
            return StagedSFARouteDecision(
                StagedSFARouteAction.FATAL,
                StagedSFARouteReason.FRONTIER_COUNT_MISMATCH,
            )
        if any(cold_resumes):
            layout_failures: list[str] = []
            for i, resume in enumerate(cold_resumes):
                if not resume and int(computed[i]) < int(prompts[i]):
                    layout_failures.append(f"computed_prompt[{i}]")
            if layout_failures:
                if cold_perf_detailed_enabled():
                    log_cold_perf_event(
                        "decoder_cold_compact_graph_reject",
                        request_ids=request_ids,
                        once=True,
                        failed_invariants=layout_failures,
                        cold_resume_indices=[
                            i
                            for i, resume in enumerate(cold_resumes)
                            if resume
                        ],
                        num_computed_tokens=computed.tolist(),
                        prompt_lens=prompts.tolist(),
                        remap_frontiers=list(frontiers),
                    )
                return native(
                    StagedSFARouteReason.COLD_COMPACT_LAYOUT, *layout_failures
                )
        scratch_capacity = query_width * index_topk
        if any(
            frontier != 0 and frontier < scratch_capacity
            for frontier in frontiers
        ):
            return StagedSFARouteDecision(
                StagedSFARouteAction.FATAL,
                StagedSFARouteReason.FRONTIER_TOO_SHORT,
            )
        return StagedSFARouteDecision(
            StagedSFARouteAction.STAGED,
            metadata_reason,
            frontiers=frontiers,
            cold_compact_resumes=cold_resumes,
            uniform_query_len=uniform_query_len,
        )

    def _synchronize_staged_sfa_capture_unsafe_loads(self) -> None:
        """Keep background cold loads out of serving-time graph capture."""
        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        synchronize = getattr(
            connector,
            "synchronize_staged_sfa_capture_unsafe_loads",
            None,
        )
        local_error: BaseException | None = None
        try:
            if callable(synchronize):
                synchronize()
            elif bool(
                getattr(
                    connector,
                    "supports_dsa_compact_external_load",
                    False,
                )
            ):
                local_error = RuntimeError(
                    "The staged SFA native fallback requires an LMCache "
                    "connector with a capture-unsafe load barrier. Update "
                    "LMCache before enabling asynchronous DSA cold compact "
                    "loads."
                )
        except BaseException as exc:
            local_error = exc

        cpu_groups = []
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            cpu_groups.append(tp_group.cpu_group)
        # Internal-DP replicas have independent scheduler and connector flow;
        # idle replicas in _dummy_run do not enter this conditional barrier.
        if not cpu_groups:
            if local_error is not None:
                raise RuntimeError(
                    "The staged SFA capture-unsafe load barrier failed"
                ) from local_error
            return

        failure = torch.tensor(
            [int(local_error is not None)],
            dtype=torch.int32,
        )
        for cpu_group in cpu_groups:
            dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=cpu_group)
        if int(failure.item()) != 0:
            if local_error is not None:
                raise RuntimeError(
                    "The staged SFA capture-unsafe load barrier failed "
                    "on this worker"
                ) from local_error
            raise RuntimeError(
                "The staged SFA capture-unsafe load barrier failed on a peer "
                "worker"
            )

    def _staged_sfa_live_route(
        self,
        *,
        local_route: StagedSFARouteDecision,
        dp_route_action: StagedSFARouteAction | None,
        cudagraph_mode: CUDAGraphMode,
        batch_descriptor: BatchDescriptor,
        num_tokens_unpadded: int,
        num_tokens_padded: int,
        num_reqs: int,
        should_ubatch: bool,
    ) -> StagedSFARouteDecision:
        """Bind a DP-agreed local route to one captured graph capacity."""
        def native(reason: StagedSFARouteReason, check: str, *details: str) -> StagedSFARouteDecision:
            return StagedSFARouteDecision(
                StagedSFARouteAction.SAFE_NATIVE,
                reason,
                frontiers=local_route.frontiers,
                cold_compact_resumes=local_route.cold_compact_resumes,
                failed_checks=(check, *details),
            )

        if (
            dp_route_action is not None
            and dp_route_action != StagedSFARouteAction.STAGED
        ):
            if local_route.action == dp_route_action:
                return local_route
            return StagedSFARouteDecision(
                dp_route_action,
                StagedSFARouteReason.RUNTIME_PARALLELISM,
                failed_checks=("dp_agreed_non_staged_action",),
                frontiers=local_route.frontiers,
                cold_compact_resumes=local_route.cold_compact_resumes,
            )
        if local_route.action != StagedSFARouteAction.STAGED:
            return local_route
        if cudagraph_mode != CUDAGraphMode.PIECEWISE:
            return native(StagedSFARouteReason.RUNTIME_MODE, "dispatcher_mode_not_piecewise")
        if should_ubatch:
            return native(StagedSFARouteReason.UBATCH, "microbatching")
        batch_size = int(num_tokens_unpadded)
        capacity = int(num_tokens_padded)
        query_width = self.decode_threshold
        if capacity % query_width:
            return native(StagedSFARouteReason.PADDED_BATCH, "padded_capacity_not_multiple_of_query_width")
        graph_key = (
            StagedSFAGraphKey.bounded_decode(capacity // query_width, query_width)
            if sfa_full_graph_enabled(self.vllm_config) and (
                local_route.uniform_query_len != query_width
                or (
                    self.parallel_config.data_parallel_size > 1
                    and self._staged_sfa_dp_bounded_decode
                )
            )
            else StagedSFAGraphKey.exact_q1(capacity)
            if query_width == 1
            else StagedSFAGraphKey.fixed_spec(
                capacity // query_width,
                query_width,
            )
        )
        if (
            batch_size <= 0
            or (not sfa_full_graph_enabled(self.vllm_config) and batch_size != num_reqs * query_width)
            or num_reqs * query_width > capacity
            or batch_size > capacity
            or capacity
            not in self._staged_sfa_graph_capture_sizes
        ):
            return native(StagedSFARouteReason.PADDED_BATCH, "padding_capacity_or_capture_bucket")
        expected_descriptor = graph_key.to_legacy_batch_descriptor()
        if batch_descriptor != expected_descriptor:
            return native(
                StagedSFARouteReason.BATCH_DESCRIPTOR, "descriptor_does_not_match_graph_key",
                *(f"descriptor_field:{name}" for name in (
                    "num_tokens", "num_reqs", "uniform", "has_lora", "num_active_loras"
                ) if getattr(batch_descriptor, name, None) != getattr(expected_descriptor, name, None)),
            )
        return StagedSFARouteDecision(
            StagedSFARouteAction.STAGED,
            StagedSFARouteReason.ELIGIBLE,
            graph_key=graph_key,
            frontiers=local_route.frontiers,
            cold_compact_resumes=local_route.cold_compact_resumes,
            uniform_query_len=local_route.uniform_query_len,
        )

    def _apply_staged_sfa_route(
        self,
        route: StagedSFARouteDecision,
    ) -> StagedSFAGraphKey | None:
        if route.action == StagedSFARouteAction.STAGED:
            return route.graph_key
        if (
            sfa_full_graph_enabled(self.vllm_config)
            and self.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and route.reason not in (StagedSFARouteReason.NOT_DECODE, StagedSFARouteReason.ORDINARY_RESTORE)
            and not (route.action == StagedSFARouteAction.SAFE_NATIVE
                     and route.reason == StagedSFARouteReason.RUNTIME_PARALLELISM
                     and self.parallel_config.data_parallel_size > 1)
        ):
            raise RuntimeError(
                f"[SFA full graph] decode cannot use a native fallback: {route.reason.value}"
            )
        message = (
            f"[SFA_ROUTE] action={route.action.value} "
            f"reason={route.reason.value}"
        )
        if route.action in (
            StagedSFARouteAction.RECOMPUTE,
            StagedSFARouteAction.FATAL,
        ):
            raise RuntimeError(message)
        # Serving and idle callers report route episodes with their CPU context.
        return None

    @staticmethod
    def _staged_sfa_query_start_locs(
        request_count: int,
        *,
        query_width: int,
        dtype: np.dtype,
    ) -> np.ndarray:
        if request_count <= 0 or query_width <= 0:
            raise ValueError(
                'The staged SFA request count and query width must be positive.'
            )
        return (
            np.arange(request_count + 1, dtype=dtype)
            * query_width
        )

    @staticmethod
    def _staged_sfa_q1_query_start_locs(
        batch_size: int,
        *,
        dtype: np.dtype,
    ) -> np.ndarray:
        return NPUModelRunner._staged_sfa_query_start_locs(
            batch_size,
            query_width=1,
            dtype=dtype,
        )

    @staticmethod
    def _staged_sfa_dummy_request_ids(batch_size: int) -> list[str]:
        if batch_size <= 0:
            raise ValueError('The staged SFA dummy batch size must be positive.')
        return [
            f'staged-sfa-graph-dummy-{request_index}'
            for request_index in range(batch_size)
        ]

    def _staged_sfa_dummy_seq_len(self, *, requested_seq_len: int, query_width: int) -> int:
        """Bound synthetic capture data by the model and both logical KV tables.

        The PA workspace heuristic is not a minimum SFA sequence length. SFA
        keeps sequence lengths as live replay inputs; only its synthetic warmup
        data is bounded here. Physical pool sizes are checked separately when
        dummy rows are mapped, since each row reuses one block for its history.
        """
        if requested_seq_len <= 0 or query_width <= 0:
            raise ValueError("Staged SFA dummy sequence length and query width must be positive")
        block_tables = getattr(self.input_batch.block_table, "block_tables", None)
        if block_tables is None or len(block_tables) != 2:
            raise RuntimeError("The staged SFA dummy batch requires exactly two KV block tables")
        capacity = int(self.max_model_len)
        for block_table in block_tables:
            cp_world_size = max(
                1,
                int(getattr(block_table, "dcp_world_size", 1))
                * int(getattr(block_table, "pcp_world_size", 1)),
            )
            logical_capacity = (
                int(block_table.block_table.np.shape[1]) * int(block_table.block_size) * cp_world_size
            )
            capacity = min(capacity, logical_capacity)
        if capacity < query_width:
            raise RuntimeError(
                "Staged SFA dummy capacity cannot hold one decode query: "
                f"capacity={capacity}, query_width={query_width}"
            )
        return max(query_width, min(int(requested_seq_len), capacity))

    def _prepare_staged_sfa_dummy_block_tables(
        self,
        *,
        batch_size: int,
        positions: np.ndarray,
    ) -> None:
        '''Give every staged dummy token a non-aliasing physical slot.'''
        positions = np.asarray(positions, dtype=np.int64).reshape(-1)
        if (
            batch_size <= 0
            or positions.size % batch_size
            or np.any(positions < 0)
        ):
            raise RuntimeError(
                'Staged SFA dummy positions must contain a fixed positive '
                'number of non-negative positions per request, got '
                f'batch_size={batch_size}, shape={positions.shape}.'
            )
        query_width = positions.size // batch_size

        block_tables = getattr(
            self.input_batch.block_table,
            'block_tables',
            None,
        )
        if block_tables is None or len(block_tables) != 2:
            raise RuntimeError(
                'The staged SFA dummy batch requires exactly two KV block '
                'tables (latent and indexer).'
            )

        configured_blocks_per_group = getattr(
            self.kv_cache_config,
            'num_blocks_per_group',
            None,
        )
        if configured_blocks_per_group is None:
            available_blocks_per_group = (
                getattr(self.kv_cache_config, 'num_blocks', None),
            ) * len(block_tables)
        else:
            try:
                available_blocks_per_group = tuple(
                    configured_blocks_per_group
                )
            except TypeError as exc:
                raise RuntimeError(
                    'The staged SFA dummy batch requires one KV block count '
                    'per group.'
                ) from exc
            if len(available_blocks_per_group) != len(block_tables):
                raise RuntimeError(
                    'The staged SFA dummy batch requires one KV block count '
                    f'per group: groups={len(block_tables)}, '
                    f'counts={len(available_blocks_per_group)}.'
                )

        req_indices = np.repeat(
            np.arange(batch_size, dtype=np.int32),
            query_width,
        )
        max_position = int(positions.max()) if positions.size else -1
        for group_index, block_table in enumerate(block_tables):
            available_blocks = available_blocks_per_group[group_index]
            if (
                not isinstance(available_blocks, (int, np.integer))
                or int(available_blocks) < batch_size
            ):
                raise RuntimeError(
                    'The staged SFA dummy batch requires one physical block '
                    f'per request in KV group {group_index}: '
                    f'batch_size={batch_size}, '
                    f'available_blocks={available_blocks!r}.'
                )
            if (
                int(block_table.max_num_reqs) < batch_size
                or int(block_table.max_num_blocks_per_req) <= 0
            ):
                raise RuntimeError(
                    'The staged SFA dummy block-table capacity is too small '
                    f'for group {group_index}: batch_size={batch_size}, '
                    f'max_num_reqs={block_table.max_num_reqs}, '
                    'max_num_blocks_per_req='
                    f'{block_table.max_num_blocks_per_req}.'
                )

            logical_table_width = int(
                block_table.block_table.np.shape[1]
            )
            logical_block_size = int(block_table.block_size)
            cp_world_size = max(
                1,
                int(getattr(block_table, 'dcp_world_size', 1))
                * int(getattr(block_table, 'pcp_world_size', 1)),
            )
            logical_capacity = (
                logical_table_width
                * logical_block_size
                * cp_world_size
            )
            if max_position >= logical_capacity:
                raise RuntimeError(
                    'The staged SFA dummy position exceeds the logical '
                    f'block-table capacity for KV group {group_index}: '
                    f'max_position={max_position}, '
                    f'logical_capacity={logical_capacity}, '
                    f'table_width={logical_table_width}, '
                    f'logical_block_size={logical_block_size}, '
                    f'cp_world_size={cp_world_size}.'
                )

            physical_blocks = np.arange(
                batch_size,
                dtype=block_table.block_table.np.dtype,
            ).reshape(-1, 1)
            block_table.block_table.np[:batch_size, :] = physical_blocks
            block_table.num_blocks_per_row[:batch_size] = (
                block_table.max_num_blocks_per_req
            )
            block_table.commit_block_table(batch_size, force=True)
            block_table.compute_slot_mapping(req_indices, positions)
            block_table.commit_slot_mapping(positions.size)

            slots = block_table.slot_mapping.np[: positions.size]
            if getattr(self, "dsa_decoder_dcp", False) and group_index == 0:
                owned = positions // logical_block_size % self.dcp_size == self.dcp_rank
                if np.any(slots[~owned] != -1):
                    raise RuntimeError("DCP dummy Group-0 mapping wrote an unowned slot")
                slots = slots[owned]
            if (
                np.any(slots < 0)
                or np.unique(slots).size != slots.size
            ):
                raise RuntimeError(
                    'The staged SFA dummy slot mapping aliases requests in '
                    f'KV group {group_index}: slots={slots.tolist()}.'
                )
        if getattr(self, "dsa_decoder_dcp", False):
            self.positions.np[:positions.size] = positions
            self.positions.copy_to_gpu(positions.size)
    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        with_prefill: bool = False,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
        _input_prep: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # only support eager mode and piecewise graph now
        assert cudagraph_runtime_mode is None or cudagraph_runtime_mode.valid_runtime_modes()
        # If cudagraph_mode.decode_mode() == FULL and
        # cudagraph_mode.separate_routine(). This means that we are using
        # different graphs and/or modes for mixed prefill-decode batches vs.
        # uniform decode batches. A uniform decode batch means that all
        # requests have identical query length, except a potential virtual
        # request (shorter) in the batch account for padding.
        # Uniform decode batch could either be common pure decode, where
        # max_query_len == 1, or speculative decode, where
        # max_query_len == 1 + num_spec_decode_tokens.

        # When setting max_query_len = 1, we switch to and capture the optimized
        # routine of FA2 for pure decode, i.e., Flashdecode + an optimization
        # for GQA/MQA.
        staged_capture_candidate = (
            not uniform_decode
            and skip_eplb
            and not remove_lora
            and bool(self._staged_sfa_graph_capture_sizes)
        )
        staged_query_width = self.decode_threshold
        max_query_len = (
            staged_query_width
            if staged_capture_candidate
            else self.uniform_decode_query_len
            if uniform_decode
            else num_tokens
        )
        # Set num_scheduled_tokens based on num_tokens and max_num_seqs
        # for dummy run with LoRA so that the num_reqs collectively
        # has num_tokens in total.
        assert num_tokens <= self.scheduler_config.max_num_batched_tokens
        max_num_reqs = self.scheduler_config.max_num_seqs
        if create_mixed_batch:
            raise NotImplementedError("create_mixed_batch is used for warmup deepgemm, vllm-ascend does not need it")
        elif uniform_decode or staged_capture_candidate:
            assert not create_mixed_batch
            num_reqs = min(max_num_reqs, cdiv(num_tokens, max_query_len))
            num_scheduled_tokens_list = [max_query_len] * num_reqs
            if num_tokens % max_query_len != 0:
                num_scheduled_tokens_list[-1] = num_tokens % max_query_len
        else:
            num_reqs = min(num_tokens, max_num_reqs)
            min_tokens_per_req = num_tokens // num_reqs
            num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
            num_scheduled_tokens_list[-1] += num_tokens % num_reqs
        assert sum(num_scheduled_tokens_list) == num_tokens
        assert len(num_scheduled_tokens_list) == num_reqs

        if not is_profile and self.dynamic_eplb:
            self.eplb_updator.forward_before()

        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        self.query_lens = torch.from_numpy(num_scheduled_tokens)
        num_tokens_unpadded = int(num_scheduled_tokens.sum())
        num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
        staged_capture = staged_capture_candidate
        dp_idle = uniform_decode and cudagraph_runtime_mode is None and self.dp_size > 1
        dummy_route_action = (
            StagedSFARouteAction.STAGED
            if self._staged_sfa_graph_capture_sizes
            and not is_profile
            and (staged_capture or dp_idle)
            else None
        )
        (
            _cudagraph_mode,
            batch_desc,
            _,
            num_tokens_across_dp,
            _,
        ) = self._determine_batch_execution_and_padding(
            num_tokens=num_tokens_unpadded,
            num_reqs=num_reqs,
            num_scheduled_tokens_np=num_scheduled_tokens,
            max_num_scheduled_tokens=max_query_len,
            use_cascade_attn=False,
            allow_microbatching=allow_microbatching,
            force_eager=is_profile or (cudagraph_runtime_mode == CUDAGraphMode.NONE),
            # `force_uniform_decode` is used for cudagraph capture; because for
            # capturing mixed prefill-decode batches, we sometimes use
            # num_tokens == num_reqs which looks like a uniform decode batch to the
            # dispatcher; but we actually want to capture a piecewise cudagraph
            force_uniform_decode=uniform_decode,
            # `force_has_lora` is used for cudagraph capture; because LoRA is
            # activated later in the context manager, but we need to know the
            # LoRA state when determining the batch descriptor for capture
            force_has_lora=num_active_loras > 0,
            force_num_active_loras=num_active_loras,
            staged_sfa_route_action=dummy_route_action,
            staged_sfa_dp_idle=dp_idle,
        )
        dp_route_action = self._staged_sfa_dp_route_action
        if self.use_cp:
            self.pcp_manager.init_batch_info(
                num_scheduled_tokens,
                num_reqs,
            )
            if self.speculative_config:
                self.pcp_manager.query_lens_pcp_full.cpu[:num_reqs] = torch.from_numpy(num_scheduled_tokens)
                self.pcp_manager.query_lens_pcp_full.copy_to_gpu()
        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = _cudagraph_mode
        else:
            assert cudagraph_runtime_mode == _cudagraph_mode, (
                f"Cudagraph runtime mode mismatch in dummy_run. "
                f"Expected {_cudagraph_mode}, but got {cudagraph_runtime_mode}."
            )
        num_tokens_padded = batch_desc.num_tokens
        num_reqs_padded = batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
        if (
            sfa_full_graph_enabled(self.vllm_config)
            and dummy_route_action == StagedSFARouteAction.STAGED
            and dp_route_action == StagedSFARouteAction.STAGED
        ):
            # Idle replicas run the same capacity as active EP peers.
            num_reqs = num_tokens_padded // staged_query_width
            num_reqs_padded = num_reqs
            num_tokens_unpadded = num_tokens_padded
            num_scheduled_tokens = np.full(num_reqs, staged_query_width, dtype=np.int32)
            self.query_lens = torch.from_numpy(num_scheduled_tokens)
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
        elif num_tokens_across_dp is not None and num_tokens_padded != num_tokens:
            # pad is needed if the pad of `num_tokens` is triggered inside CudagraphDispatcher
            num_tokens_across_dp[:] = num_tokens_padded
            num_scheduled_tokens = num_scheduled_tokens.repeat(num_reqs_padded)
        # vllm-ascend does not support ubatch now
        ubatch_slices, ubatch_slices_padded = None, None
        attn_metadata: PerLayerAttnMetadata | None = None
        staged_sfa_dummy_batch_size = self._staged_sfa_dummy_batch_size(
            is_profile=is_profile,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            allow_eager=staged_capture,
            num_active_loras=num_active_loras,
            num_tokens_unpadded=num_tokens_unpadded,
            num_tokens_padded=num_tokens_padded,
            num_reqs=num_reqs,
            num_scheduled_tokens=num_scheduled_tokens,
            batch_descriptor=batch_desc,
            dp_route_action=dp_route_action,
        )
        staged_sfa_graph_dummy_run = staged_sfa_dummy_batch_size is not None
        staged_dummy_key = self._staged_sfa_dummy_graph_key(staged_sfa_dummy_batch_size, dp_idle=dp_idle)
        bounded_dummy_layout = (
            staged_dummy_key is not None
            and staged_dummy_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
        )
        if (
            dummy_route_action is not None
            and not staged_sfa_graph_dummy_run
        ):
            fallback_action = (
                dp_route_action
                if dp_route_action != StagedSFARouteAction.STAGED
                else StagedSFARouteAction.SAFE_NATIVE
            )
            apply_sfa_route_with_diagnostics(
                self, StagedSFARouteDecision(
                    fallback_action, StagedSFARouteReason.RUNTIME_PARALLELISM,
                    failed_checks=("dummy_batch_not_staged",),
                ),
                dp_route_action=dp_route_action, origin="dummy_run",
                dp_idle=dp_idle, is_profile=is_profile, synthetic_num_reqs=num_reqs,
                requested_dummy_tokens=num_tokens, scheduled=num_scheduled_tokens,
                allow_eager=staged_capture, num_active_loras=num_active_loras,
                descriptor_tokens=batch_desc.num_tokens, descriptor_requests=batch_desc.num_reqs,
                descriptor_uniform=batch_desc.uniform, descriptor_has_lora=batch_desc.has_lora,
                descriptor_num_active_loras=batch_desc.num_active_loras,
                full_graph_enabled=sfa_full_graph_enabled(self.vllm_config),
                dispatched_mode=str(cudagraph_runtime_mode),
                num_tokens_unpadded=num_tokens_unpadded, num_tokens_padded=num_tokens_padded,
            )
            cudagraph_runtime_mode = CUDAGraphMode.NONE
        elif staged_sfa_graph_dummy_run:
            diagnostics = getattr(self, "_sfa_route_diagnostics", None)
            if diagnostics is not None and diagnostics.active:
                diagnostics.restored()
        # Build attention metadata for dummy_run
        single = getattr(self, "_sfa_single_agreement", None)
        if single is not None and single.prepared is not None:
            attn_metadata = single.prepared.context.attn_metadata
        elif (
            self._should_build_dummy_attn_metadata(
                force_attention,
                is_profile,
                cudagraph_runtime_mode,
            )
            or staged_sfa_graph_dummy_run
        ):
            if create_mixed_batch:
                raise NotImplementedError(
                    "create_mixed_batch is used for warmup deepgemm, vllm-ascend does not need it"
                )
            self.attn_state = AscendAttentionState.DecodeOnly
            if self.speculative_config and self.speculative_config.method == "mtp":
                # `AscendAttentionState.SpecDecoding` is only designed for mla
                if self.vllm_config.model_config.use_mla:
                    self.attn_state = AscendAttentionState.SpecDecoding
                else:
                    self.attn_state = AscendAttentionState.ChunkedPrefill
            if staged_sfa_graph_dummy_run and envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
                self.attn_state = (
                    AscendAttentionState.DecodeOnly if staged_query_width == 1 else AscendAttentionState.SpecDecoding
                )
            # The reason why we use a fixed seq_len rather than max_query_len is that
            # _npu_paged_attention_get_workspace only returns max workspace with specific
            # seq_lens. We use this seq_len only when capturing graph, and still use max_query_len
            # in inference. This will be removed once npu_fused_infer_attention_score
            # outperforms _npu_paged_attention on all cases.
            # Staged SFA also uses this heuristic, but its synthetic positions
            # must fit the configured context and every logical block table.
            # seq_lens remains a live tensor input during replay.
            if staged_sfa_graph_dummy_run:
                seq_lens = self._staged_sfa_dummy_seq_len(
                    requested_seq_len=(
                        profile_seq_lens if profile_seq_lens is not None else SEQ_LEN_WITH_MAX_PA_WORKSPACE
                    ),
                    query_width=staged_query_width,
                )
            elif profile_seq_lens is not None:
                seq_lens = profile_seq_lens
            else:
                seq_lens = (
                    SEQ_LEN_WITH_MAX_PA_WORKSPACE
                    if (
                        is_graph_capturing
                        and using_paged_attention(
                            num_tokens,
                            self.vllm_config,
                        )
                    )
                    else max_query_len
                )  # type: ignore[assignment]
            self.seq_lens.np[:num_reqs_padded] = seq_lens
            self.seq_lens.np[num_reqs_padded:] = 0
            self.seq_lens.copy_to_gpu()

            if staged_sfa_graph_dummy_run:
                if not (dp_idle and sfa_full_graph_enabled(self.vllm_config)):
                    self._prepare_staged_sfa_dummy_block_tables(
                        batch_size=num_reqs,
                        positions=(
                            self.seq_lens.np[:num_reqs]
                            .astype(np.int64)
                            .reshape(-1, 1)
                            - staged_query_width
                            + np.arange(
                                staged_query_width,
                                dtype=np.int64,
                            ).reshape(1, -1)
                        ).reshape(-1),
                    )
                query_start_locs = self._staged_sfa_query_start_locs(
                    num_reqs,
                    query_width=staged_query_width,
                    dtype=self.query_start_loc.np.dtype,
                )
                self.query_start_loc.np[
                    : num_reqs + 1
                ] = query_start_locs
            else:
                cum_num_tokens, _ = self._get_cumsum_and_arange(
                    num_scheduled_tokens
                )
                self.query_start_loc.np[
                    1 : num_reqs_padded + 1
                ] = cum_num_tokens
            self.query_start_loc.copy_to_gpu()
            num_reqs_padded = self._pad_query_start_loc_for_fia(
                num_tokens_padded,
                num_reqs_padded,
                num_reqs,
                cudagraph_runtime_mode,
                (
                    staged_sfa_dummy_batch_size // staged_query_width
                    if staged_sfa_graph_dummy_run
                    else batch_desc.num_reqs
                ),
                full_graph=bounded_dummy_layout,
            )

            pad_attn = cudagraph_runtime_mode == CUDAGraphMode.FULL
            attn_metadata, _ = self._build_attention_metadata(
                num_tokens=num_tokens_unpadded,
                num_tokens_padded=num_tokens_padded,
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                max_query_len=(
                    staged_query_width
                    if staged_sfa_graph_dummy_run
                    else max_query_len
                ),
                ubatch_slices=ubatch_slices_padded if pad_attn else ubatch_slices,
                for_cudagraph_capture=is_graph_capturing,
                num_scheduled_tokens_np=num_scheduled_tokens,
                staged_sfa_graph_dummy_run=staged_sfa_graph_dummy_run,
                full_graph=bounded_dummy_layout,
                dsa_dcp_graph_key=staged_dummy_key,
            )

            if dp_idle and staged_sfa_graph_dummy_run and sfa_full_graph_enabled(self.vllm_config):
                # Idle participation must not write dummy K/index entries into
                # physical blocks that may belong to paused/waiting requests.
                for metadata in {id(value): value for value in attn_metadata.values()}.values():
                    self._clear_sfa_idle_metadata(metadata)

        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens,
            num_sampled_tokens,
            remove_lora,
            # TODO: The next line is a temporary workaround
            # to fix the accuracy issue of test_llama32_lora.py,
            # which is introduced by vllm-project/vllm#32005
            num_active_loras=(self.lora_config.max_loras if self.lora_config is not None else num_active_loras),
        ):
            # Make sure padding doesn't exceed max_num_tokens
            assert num_tokens_padded <= self.max_num_tokens
            if self.is_multimodal_model and not self.model_config.is_encoder_decoder or self.enable_prompt_embeds:
                input_ids = None
                inputs_embeds = self.inputs_embeds.gpu[:num_tokens_padded]
            else:
                input_ids = self.input_ids.gpu[:num_tokens_padded]
                inputs_embeds = None

            if self.uses_mrope:
                positions = self.mrope_positions.gpu[:, :num_tokens_padded]
            elif self.uses_xdrope_dim > 0:
                positions = self.xdrope_positions.gpu[:, :num_tokens_padded]
            else:
                positions = self.positions.gpu[:num_tokens_padded]

            # update global cos, sin
            single = getattr(self, "_sfa_single_agreement", None)
            if single is None or single.prepared is None:
                update_cos_sin(positions)

            if get_pp_group().is_first_rank:
                intermediate_tensors = None
            else:
                # When PP and flashcomm1 are enabled, during dummy_run the estimated space should divide num_tokens by
                # tp_size; otherwise, on non-first PP ranks it would effectively perform an extra all-gather, leading
                # to incorrect memory estimation and potentially causing OOM.
                intermediate_tokens = num_tokens_padded
                if enable_sp():
                    tp_size = get_tensor_model_parallel_world_size()
                    intermediate_tokens = (num_tokens_padded + tp_size - 1) // tp_size
                if self.intermediate_tensors is None:
                    max_actual_tokens = self.max_num_tokens
                    if enable_sp():
                        max_actual_tokens = (self.max_num_tokens + tp_size - 1) // tp_size
                    self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                        batch_size=max_actual_tokens, dtype=self.dtype, device=self.device
                    )
                intermediate_tensors = IntermediateTensors(
                    {k: v[:intermediate_tokens] for k, v in self.intermediate_tensors.items()}
                )

            need_dummy_logits = not is_profile and lmhead_tp_enable()
            max_num_reqs_across_dp = max_num_reqs * self.uniform_decode_query_len
            dummy_indices = torch.zeros(max_num_reqs_across_dp, dtype=torch.int32)

            def dummy_compute_logits(hidden_states):
                if not need_dummy_logits:
                    return None
                return self.model.compute_logits(hidden_states[dummy_indices])

            def dummy_drafter_compute_logits(hidden_states):
                if not need_dummy_logits or self.drafter is None:
                    return
                if hasattr(self.drafter, "model") and hasattr(self.drafter.model, "compute_logits"):
                    return self.drafter.model.compute_logits(hidden_states[dummy_indices])

            # The async runner owns the host-source guard. End it after the
            # uploads, before target/draft compute; ExitStack covers errors too.
            if _input_prep is not None:
                _input_prep.close()
            with self._sfa_forward_context(
                attn_metadata=attn_metadata,
                vllm_config=self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=num_tokens_across_dp,
                in_profile_run=is_profile,
                num_actual_tokens=num_tokens_padded,
                aclgraph_runtime_mode=cudagraph_runtime_mode,
                batch_descriptor=batch_desc,
                model_instance=self.model,
                dsa_offload_manager=getattr(self, "dsa_offload_manager", None),
                dsa_adapter_cache=getattr(self, "dsa_adapter_cache", None),
                staged_sfa_graph_dummy_run=staged_sfa_graph_dummy_run,
                staged_sfa_route=(
                    StagedSFARouteDecision(
                        StagedSFARouteAction.STAGED,
                        StagedSFARouteReason.ELIGIBLE,
                        staged_dummy_key,
                    )
                    if staged_dummy_key is not None
                    else None
                ),
                staged_sfa_graph_key=staged_dummy_key,
            ):
                if staged_dummy_key is not None and self._staged_sfa_impls and not (
                    sfa_full_graph_enabled(self.vllm_config) and self._sfa_full_graph.sealed
                ):
                    first_layer_name, first_impl = self._staged_sfa_impls[0]
                    first_impl.bootstrap_cross_layer(first_layer_name)
                outputs = self._model_forward(
                    num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds
                )
            if self.use_aux_hidden_state_outputs:
                hidden_states, _ = outputs
            else:
                hidden_states = outputs
            dummy_compute_logits(hidden_states)

            if self.drafter:
                draft_num_tokens = num_tokens_padded
                draft_num_reqs = num_reqs_padded
                draft_runtime_mode = cudagraph_runtime_mode
                draft_batch_descriptor = batch_desc
                staged_mtp_draft_graph = bool(
                    staged_dummy_key is not None
                    and getattr(
                        self.drafter,
                        "use_staged_mtp_draft_graph",
                        False,
                    )
                )
                if staged_mtp_draft_graph:
                    draft_num_tokens = staged_dummy_key.request_capacity
                    draft_num_reqs = staged_dummy_key.request_capacity
                    draft_batch_descriptor = BatchDescriptor(
                        num_tokens=draft_num_tokens,
                    )
                    draft_runtime_mode = (
                        CUDAGraphMode.FULL
                        if cudagraph_runtime_mode
                        == CUDAGraphMode.PIECEWISE
                        else CUDAGraphMode.NONE
                    )
                self.drafter.dummy_run(
                    num_tokens=draft_num_tokens,
                    with_prefill=with_prefill,
                    num_reqs=draft_num_reqs,
                    num_tokens_across_dp=num_tokens_across_dp,
                    aclgraph_runtime_mode=draft_runtime_mode,
                    batch_descriptor=draft_batch_descriptor,
                    dummy_compute_logits=dummy_drafter_compute_logits,
                    in_graph_capturing=not force_attention,
                    is_profile=is_profile,
                    **(
                        {
                            "staged_mtp_draft_graph":
                            staged_mtp_draft_graph,
                        }
                        if hasattr(
                            self.drafter,
                            "use_staged_mtp_draft_graph",
                        )
                        else {}
                    ),
                )
            if is_profile and self.dynamic_eplb:
                self.model.clear_all_moe_loads()
            if self.dynamic_eplb:
                self.eplb_updator.forward_end()
            return hidden_states, hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        output = None

        # For profile, have maximum num_reqs and that collectively have
        # maximum num_tokens.
        min_tokens_per_req = self.max_num_tokens // self.max_num_reqs
        num_scheduled_tokens_list = [min_tokens_per_req] * self.max_num_reqs
        num_scheduled_tokens_list[-1] += self.max_num_tokens % self.max_num_reqs
        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        logit_indices = np.cumsum(num_scheduled_tokens) - 1
        # TODO: need to rum a dummy sampler for generate task
        hidden_states = hidden_states[logit_indices]
        output = self.model.compute_logits(hidden_states)
        return output

    def profile_run(self) -> None:
        self.eplb_warmup()
        mc2_tokens_capacity = get_mc2_tokens_capacity()
        if self.max_num_tokens > mc2_tokens_capacity and select_moe_comm_method(
            mc2_tokens_capacity, self.vllm_config
        ) in {MoECommType.MC2, MoECommType.FUSED_MC2}:
            self._dummy_run(mc2_tokens_capacity, with_prefill=True, is_profile=True)
        origin_max_num_tokens = self.max_num_tokens
        # in the pcp scenario, the split sequence needs to be used for profile run
        # TODO: after the vllm pcp function is launched, this logic needs to be brought up to the community
        if self.pcp_size > 1:
            self.max_num_tokens = math.ceil(self.max_num_tokens / (self.pcp_size * 2)) * 2
        super().profile_run()
        self.max_num_tokens = origin_max_num_tokens

    def eplb_warmup(self):
        if self.dynamic_eplb and not self.is_eplb_warmuped:
            self.is_eplb_warmuped = True
            self.eplb_adaptor = VllmEplbAdaptor(model=self.model)
            self.eplb_loader.set_adator(self.eplb_adaptor)
            self.eplb_updator.set_adaptor(self.eplb_adaptor)
            self.eplb_updator.warm_up_eplb()

    def load_model(self) -> None:
        logger.info("Starting to load model %s...", self.model_config.model)

        with DeviceMemoryProfiler() as m:  # noqa: SIM117
            if self.eplb_enable:
                self.vllm_config.parallel_config.enable_eplb = True
            self.model: nn.Module = get_model(vllm_config=self.vllm_config)
            if self.dynamic_eplb:
                model_register(self.model)
            if self.drafter:
                logger.info("Loading drafter model...")
                if self.vllm_config.quant_config is not None:
                    patch_load_weights(self.vllm_config)
                with get_tp_context(self.drafter):
                    self.drafter.load_model(self.model)
                if self.use_aux_hidden_state_outputs:
                    from vllm.model_executor.models.interfaces import supports_eagle3
                    if not supports_eagle3(self.model):
                        raise RuntimeError(
                            "Model does not support EAGLE3 interface but "
                            "aux_hidden_state_outputs was requested"
                        )
                    aux_layers = self.model.get_eagle3_default_aux_hidden_state_layers()
                    self.model.set_aux_hidden_state_layers(aux_layers)

            if self.lora_config:
                self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
            if envs_ascend.VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN:
                self._bind_shared_resident_plans()
        self.model_memory_usage = m.consumed_memory
        logger.info("Loading model weights took %.4f GB", m.consumed_memory / float(2**30))

        # wrap the model with full graph wrapper if needed.
        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.update_stream: torch.npu.Stream = torch.npu.Stream()
            self.model = ACLGraphWrapper(self.model, self.vllm_config, runtime_mode=CUDAGraphMode.FULL)

    def _validate_sfa_layerwise_connector_cudagraph_mode(self) -> None:
        """Reject full-model replay that would bypass layerwise retrieval."""
        layerwise_prefill_p_node = bool(
            getattr(self, "layerwise_prefill_p_node", False)
        )
        staged_graph_configured = staged_sfa_graph_configured(
            self.vllm_config
        )
        if staged_graph_configured and layerwise_prefill_p_node:
            raise ValueError(
                "Layerwise-prefill P nodes require the standard PIECEWISE "
                "mla_forward boundary and do not support the staged "
                "cross-layer SFA graph path."
            )
        if layerwise_prefill_p_node:
            if not has_kv_transfer_group():
                raise ValueError(
                    "Layerwise-prefill P nodes require an active KV connector "
                    "that supports the two-bank transfer window."
                )
            connector = get_kv_transfer_group()
            transfer_window_supported = getattr(
                connector,
                "supports_layerwise_prefill_transfer_window",
                False,
            )
            if callable(transfer_window_supported):
                transfer_window_supported = transfer_window_supported()
            if transfer_window_supported is not True:
                raise ValueError(
                    "Layerwise-prefill P nodes require a layerwise, "
                    "producer-capable connector with dense direct load/store "
                    "support."
                )
            index_lmcache_supported = bool(
                getattr(connector, "supports_dsa_index_lmcache", False)
            )
            complete_protocol_supported = getattr(
                connector,
                "supports_layerwise_prefill_dsa_index_transfer_window",
                None,
            )
            if callable(complete_protocol_supported):
                complete_protocol_supported = complete_protocol_supported()
            if complete_protocol_supported is None:
                complete_protocol_supported = bool(
                    transfer_window_supported and index_lmcache_supported
                )
            if (
                envs_ascend.VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE
                or not index_lmcache_supported
                or complete_protocol_supported is not True
            ):
                raise ValueError(
                    "Layerwise-prefill P nodes require LMCache persistence "
                    "for both the latent and DSA index KV groups in the same "
                    "transfer-window connector."
                )
        if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH and self.model_config.enforce_eager:
            return
        staged_graph_configured = staged_sfa_graph_configured(
            self.vllm_config
        )
        if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
            if not staged_graph_configured:
                errors = list(staged_sfa_graph_configuration_errors(self.vllm_config))
                if not envs_ascend.VLLM_ASCEND_SFA_STAGED_GRAPH:
                    errors.insert(0, "VLLM_ASCEND_SFA_STAGED_GRAPH must be 1")
                raise ValueError("SFA_FULL_GRAPH configuration: " + "; ".join(errors))
            if not self._profiling_cudagraph_memory and not callable(
                getattr(get_kv_transfer_group(), "prepare_sparse_graph_step", None)
            ):
                raise ValueError("SFA_FULL_GRAPH requires the graph-capable LMCache-Ascend connector")
        if (
            envs_ascend.VLLM_ASCEND_SFA_STAGED_GRAPH
            and not staged_graph_configured
        ):
            errors = staged_sfa_graph_configuration_errors(
                self.vllm_config
            )
            details = "; ".join(errors) or "unknown incompatibility"
            raise ValueError(
                "VLLM_ASCEND_SFA_STAGED_GRAPH was explicitly requested, "
                "but this configuration is unsupported: " + details
            )
        if staged_graph_configured:
            if not self.use_sparse:
                raise ValueError(
                    "The staged SFA graph path requires sparse attention."
                )
            if (
                not self._profiling_cudagraph_memory
                and not staged_sfa_connector_supports_sparse_load()
            ):
                raise ValueError(
                    "The staged SFA graph path requires an LMCache connector "
                    "that advertises layerwise batched sparse selective loads, "
                    "reliable per-request frontier metadata, and a consumer "
                    "role (kv_both or kv_consumer)."
                )
        mode = self.compilation_config.cudagraph_mode
        if not self.use_sparse or not mode.has_full_cudagraphs():
            return
        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        uses_layerwise_callbacks = bool(
            getattr(connector, "uses_layerwise_model_callbacks", False)
        ) or (
            layerwise_prefill_p_node
            and bool(
                getattr(
                    connector,
                    "supports_layerwise_prefill_transfer_window",
                    False,
                )
            )
        )
        if not uses_layerwise_callbacks:
            return
        raise ValueError(
            "SFA with a layerwise KV connector does not support FULL or "
            "FULL_DECODE_ONLY graph mode: full-model replay bypasses the "
            "Python per-layer retrieval callbacks. Use PIECEWISE graph mode."
        )

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        if staged_sfa_graph_configured(self.vllm_config) and getattr(
            self,
            "_staged_sfa_startup_capture_attempted",
            False,
        ):
            raise RuntimeError(
                "[SFA cross-layer graph] KV cache cannot be reinitialized "
                "after graph capture has started; restart the worker to rebuild "
                "captured addresses."
            )
        self._validate_dsa_compact_startup_policy(kv_cache_config)
        self._validate_sfa_layerwise_connector_cudagraph_mode()
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        slots = getattr(kv_cache_config, "dsa_paired_bank_slots", 0)
        self.ascend_config.indexer_hbm_block_map = paired_bank_indexer_block_map(slots) if slots else None
        self._mamba_copy_bufs = None
        self.may_add_encoder_only_layers_to_kv_cache_config()
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        self.initialize_attn_backend(kv_cache_config)
        self.use_hybrid_blocks = len(self.attn_groups) > 1
        # NOTE: Currently, we determine whether we need `num_accepted_tokens` through `MambaSpec`.
        self.need_accepted_tokens = any(
            [isinstance(attn_group[0].kv_cache_spec, MambaSpec) for attn_group in self.attn_groups]
        )

        self.may_reinitialize_input_batch(kv_cache_config)
        kv_caches = self.initialize_kv_cache_tensors(kv_cache_config)
        self._validate_shared_resident_layout(kv_caches)
        if self._sfa_full_graph.retrieval_overlap is not None:
            self._sfa_full_graph.retrieval_overlap.configure(
                self._collect_staged_sfa_impls(), self._shared_resident_groups, kv_caches,
                dcp_group=get_dcp_group() if self.dsa_decoder_dcp else None,
            )
        # TODO: refactor the logic of attention
        # Initialize drafter attention group initialization
        if self.speculative_config and (
            self.speculative_config.use_eagle() or self.speculative_config.uses_draft_model()
        ):
            assert isinstance(self.drafter, AscendEagleProposer | AscendDraftModelProposer)
            block_size = (self.kernel_block_sizes[0] if isinstance(
            self.kernel_block_sizes, list) else self.kernel_block_sizes)
            self.drafter.initialize_attn_backend(kv_cache_config, block_size)

        if has_kv_transfer_group() and not self._profiling_cudagraph_memory:
            kv_transfer_group = get_kv_transfer_group()
            kv_caches_to_register = kv_caches
            disable_dsa_index_lmcache = bool(
                envs_ascend.VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE
            )
            requires_full_dsa_kv_caches = bool(
                getattr(kv_transfer_group, "requires_full_dsa_kv_caches", False)
            )
            supports_dsa_index_lmcache = bool(
                getattr(kv_transfer_group, "supports_dsa_index_lmcache", False)
            )
            register_full_dsa_kv_caches = (
                not disable_dsa_index_lmcache
                and (requires_full_dsa_kv_caches or supports_dsa_index_lmcache)
            )
            if self.dsa_unbundle and not register_full_dsa_kv_caches:
                # Un-bundled: the indexer layer registers a 1-tuple (key only, no
                # value). The KV connector only offloads the latent, and LMCache's
                # permute requires >=2 tensors per entry, so register latent layers
                # only and keep the indexer out of the connector entirely.
                kv_caches_to_register = {
                    name: kv
                    for name, kv in kv_caches.items()
                    if not (isinstance(kv, (tuple, list)) and len(kv) < 2)
                }
                logger.info(
                    "DSA un-bundle: registering %d/%d KV layers with the connector "
                    "(latent only; indexer kept resident; "
                    "requires_full_dsa_kv_caches=%s "
                    "supports_dsa_index_lmcache=%s "
                    "disable_dsa_index_lmcache=%s).",
                    len(kv_caches_to_register),
                    len(kv_caches),
                    requires_full_dsa_kv_caches,
                    supports_dsa_index_lmcache,
                    disable_dsa_index_lmcache,
                )
            elif self.dsa_unbundle:
                logger.info(
                    "DSA un-bundle: registering all %d KV layers with the "
                    "group-aware connector for latent/indexer sub-dispatch "
                    "(requires_full_dsa_kv_caches=%s "
                    "supports_dsa_index_lmcache=%s "
                    "disable_dsa_index_lmcache=%s).",
                    len(kv_caches_to_register),
                    requires_full_dsa_kv_caches,
                    supports_dsa_index_lmcache,
                    disable_dsa_index_lmcache,
                )
            kv_transfer_group.register_kv_caches(kv_caches_to_register)
            if (
                self._prompt_prewarm_tokens and self.is_kv_consumer and self.dsa_resident_cache
                and not self.use_cp and hasattr(kv_transfer_group, "prewarm_prompt_tail")
                and (self._fixed_prompt_blocks or not envs_ascend.VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS)
            ):
                layers = get_layers_from_vllm_config(
                    self.vllm_config, AttentionLayerBase, kv_cache_config.kv_cache_groups[0].layer_names,
                )
                states = {}
                for name, layer in layers.items():
                    state = getattr(layer.impl, "_sorted_resident_state", None)
                    if state is not None and name in kv_caches_to_register:
                        layer.impl._local_fixed_prompt = bool(self._fixed_prompt_blocks and not self.dsa_decoder_dcp)
                        states[id(state)] = state  # Shared-indexer layers share one planner state.
                self._prompt_prewarm_states = tuple(states.values())
                if states:
                    if self._fixed_prompt_blocks:
                        if not self.dsa_decoder_dcp and not (
                            hasattr(torch.ops._C_ascend, "npu_dsa_resident_fixed_union_")
                            and hasattr(torch.ops._C_ascend, "npu_dsa_resident_fixed_plan_")
                        ):
                            raise RuntimeError("Rebuild vllm-ascend for fixed resident prompt with DCP size 1")
                        logger.info(
                            "DSA fixed resident prompt enabled, budget=%d global tokens, local capacity=%d, "
                            "head budget=%d",
                            self._prompt_prewarm_tokens, self._prompt_prewarm_capacity,
                            min(self._prompt_prewarm_tokens, self.block_size),
                        )
                    else:
                        self._prompt_prewarm_capacity = min(state.tokens.shape[-1] for state in states.values())
                        logger.info(
                            "DSA prompt tail prewarm enabled, window=%d tokens, local capacity=%d",
                            self._prompt_prewarm_tokens, self._prompt_prewarm_capacity,
                        )
            if self._prompt_prewarm_tokens and self.is_kv_consumer and not self._prompt_prewarm_states:
                logger.warning(
                    "Prompt prewarm requested but inactive on this worker "
                    "(resident_cache=%s, legacy_cp=%s, connector=%s)",
                    self.dsa_resident_cache, self.use_cp, type(kv_transfer_group).__name__,
                )
            skv.initialize_selected_kv(self, kv_cache_config, kv_caches)
        self._maybe_init_dsa_latent_offload()

        if self.model_config.enable_return_routed_experts:
            self.init_routed_experts_capturer()

    def _maybe_init_dsa_latent_offload(self) -> None:
        """Build the DSA latent-offload manager (GLM5.1) when enabled.

        Gated by ``VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD`` and a DSA model; a no-op
        otherwise. Buffers are sized from the same config whose bytes were already
        reserved out of the KV budget in ``determine_available_memory``, so they fit.
        HW-VERIFY: the offloaded layers are the MLAAttention layers (DSA reuses MLA);
        confirm the count matches ``num_hidden_layers`` (the MTP layer may add one).
        """
        # Import the sparse_offload package only when the feature (or its
        # introspection probe) is on, so baseline serving never depends on it.
        import vllm_ascend.envs as envs_ascend

        self.dsa_offload_manager = None

        # Adapter-backed latent hot cache: its OWN flag, independent of the offload
        # manager below, so build it before that early return. Reachable as
        # self.dsa_adapter_cache and threaded into the forward context.
        self.dsa_adapter_cache = None
        if envs_ascend.VLLM_ASCEND_DSA_USE_ADAPTER_CACHE:
            from vllm_ascend.distributed.kv_transfer.sparse_offload.adapter_cache import (
                build_adapter_cache,
            )

            _mla = get_layers_from_vllm_config(self.vllm_config, MLAAttention)
            self.dsa_adapter_cache = build_adapter_cache(
                self.vllm_config, list(_mla.keys()), self.device
            )
            if self.dsa_adapter_cache is not None:
                logger.info(
                    "DSA adapter latent cache enabled for %d MLA layers", len(_mla)
                )

        if not envs_ascend.VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD:
            return

        from vllm_ascend.distributed.kv_transfer.sparse_offload.runner_integration import (
            build_manager,
            config_from_vllm,
        )

        mla_layers = get_layers_from_vllm_config(self.vllm_config, MLAAttention)
        layer_names = list(mla_layers.keys())

        config = config_from_vllm(self.vllm_config, device=self.device)
        if config is None:
            return
        # backend=None -> in-memory reference backend; swap for the LMCache adapter
        # once it lands (no other change needed).
        self.dsa_offload_manager = build_manager(config, layer_names, backend=None)
        logger.info("DSA latent offload enabled for %d MLA layers", len(layer_names))

    def _align_memory(self, tensor: torch.Tensor, alignment: int) -> torch.Tensor:
        data_ptr = tensor.data_ptr()
        aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
        offset = (aligned_addr - data_ptr) // tensor.element_size()
        return tensor[int(offset) :]

    def initialize_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        kv_cache_raw_tensors = self._allocate_kv_cache_tensors(kv_cache_config)
        kv_caches = self._reshape_kv_cache_tensors(kv_cache_config, kv_cache_raw_tensors)

        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        from vllm.v1.worker.utils import bind_kv_cache

        num_attn_module = 2 if self.model_config.hf_text_config.model_type == "longcat_flash" else 1
        bind_kv_cache(kv_caches, self.compilation_config.static_forward_context, self.kv_caches, num_attn_module)
        return kv_caches

    def _get_layer_kv_cache_specs(self, kv_cache_config: KVCacheConfig) -> dict[str, KVCacheSpec]:
        layer_kv_cache_spec: dict[str, KVCacheSpec] = {}
        for group_kv_cache_spec in kv_cache_config.kv_cache_groups:
            group_spec = group_kv_cache_spec.kv_cache_spec
            for layer_name in group_kv_cache_spec.layer_names:
                if isinstance(group_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec[layer_name] = group_spec.kv_cache_specs[layer_name]
                else:
                    layer_kv_cache_spec[layer_name] = group_spec
        return layer_kv_cache_spec

    def _get_attention_kv_cache_dims(self, layer_name: str, kv_cache_spec: AttentionSpec) -> tuple[int, int]:
        if isinstance(kv_cache_spec, MLAAttentionSpec):
            attn_layers = get_layers_from_vllm_config(
                self.vllm_config,
                AttentionLayerBase,
                [layer_name],
            )
            attn_layer = attn_layers[layer_name]
            if not isinstance(attn_layer, MLAAttention):
                raise TypeError(
                    f"Expected MLAAttention layer for {layer_name}, got {type(attn_layer).__name__}."
                )
            return attn_layer.kv_lora_rank, attn_layer.qk_rope_head_dim

        head_size_v = kv_cache_spec.head_size_v if hasattr(kv_cache_spec, "head_size_v") else kv_cache_spec.head_size
        return kv_cache_spec.head_size, head_size_v

    def _allocate_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache buffer with the correct size. The buffer needs
        to be reshaped to the desired shape before being used by the models.

        NOTE: To support prefill disaggregation, we need to split kvcache tensor into
        k_cache and v cache, and the addr of both are aligned by 2M

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
            dict[str, tuple(torch.Tensor, torch.Tensor)] A map between layer names
            to their corresponding memory buffer for K cache and V cache.
        """
        # init kv cache tensors
        kv_cache_raw_tensors: dict[str, torch.Tensor | torch.Tensor | None | None] = {}
        self._layerwise_prefill_global_raw_backing = None
        # prefill disaggregation need the addr of cache tensor be aligned with 2M
        alignment = 2 * 1024 * 1024
        layer_kv_cache_spec = self._get_layer_kv_cache_specs(kv_cache_config)
        # If some tensors are shared by linear layers and attention layers,
        # the same tensor format must be maintained even if some layers
        # have only linear or attention layers, for example, the mtp layer.
        self.hybrid_with_attn_and_mamba = False
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            use_mamba, use_attn = False, False
            for layer_name in kv_cache_tensor.shared_by:
                if isinstance(layer_kv_cache_spec[layer_name], MambaSpec):
                    use_mamba = True
                if isinstance(layer_kv_cache_spec[layer_name], AttentionSpec):
                    use_attn = True
            self.hybrid_with_attn_and_mamba = self.hybrid_with_attn_and_mamba or (use_mamba and use_attn)
            if (
                self.dsa_shared_pool
                and self.use_sparse
                and use_attn
                and not use_mamba
                and any("indexer" in ln for ln in kv_cache_tensor.shared_by)
                and any("indexer" not in ln for ln in kv_cache_tensor.shared_by)
            ):
                if (
                    self.vllm_config.kv_transfer_config is None
                    and not self.layerwise_prefill_p_node
                ):
                    raw_tensor = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                else:
                    cache_size_aligned = kv_cache_tensor.size + alignment
                    raw_backing = torch.zeros(
                        cache_size_aligned,
                        dtype=torch.int8,
                        device=self.device,
                    )
                    raw_tensor = self._align_memory(
                        raw_backing, alignment
                    )[: kv_cache_tensor.size]
                    if self.layerwise_prefill_p_node:
                        if self._layerwise_prefill_global_raw_backing is not None:
                            raise RuntimeError(
                                "Layerwise-prefill P node received more than "
                                "one global DSA shared tensor"
                            )
                        self._layerwise_prefill_global_raw_backing = raw_backing
                shared_bytes = kv_cache_tensor.size
                paired_c8 = self.use_sparse_c8_indexer and (
                    self._mixed_indexer_c8_names is None
                    or any(name in self._mixed_indexer_c8_names for name in kv_cache_tensor.shared_by)
                )
                if self.use_sparse_c8_indexer:
                    latent_spec = next(layer_kv_cache_spec[n] for n in kv_cache_tensor.shared_by if "indexer" not in n)
                    indexer_spec = next(layer_kv_cache_spec[n] for n in kv_cache_tensor.shared_by if "indexer" in n)
                    layout = dsa_shared_block_layout(
                        latent_spec, indexer_spec, kv_cache_config.num_blocks,
                        prefill_child=self.layerwise_prefill_p_node,
                    )
                    slot_count = layout.slot_count
                    if self.layerwise_prefill_p_node:
                        payload_per_slot = layout.bundle_page_size_bytes + layout.scale_bytes_per_bundle
                        slot_count, remainder = divmod(kv_cache_tensor.size, payload_per_slot)
                        if remainder:
                            raise RuntimeError("P global allocation is not whole raw/scale bundles")
                    shared_bytes = slot_count * layout.bundle_page_size_bytes * (
                        layout.indexer_bank_count if layout.paired_indexer_banks and not paired_c8 else 1
                    )
                    scale_bytes = slot_count * layout.scale_bytes_per_bundle if paired_c8 else 0
                    if shared_bytes + scale_bytes != kv_cache_tensor.size:
                        raise RuntimeError("C8 shared slab and scale sidecar disagree with the allocated HBM budget")
                shared_raw = raw_tensor[:shared_bytes]
                shared_scale = raw_tensor[shared_bytes:]
                for layer_name_inner in kv_cache_tensor.shared_by:
                    layer_c8 = paired_c8 and "indexer" in layer_name_inner and (
                        self._mixed_indexer_c8_names is None
                        or layer_name_inner in self._mixed_indexer_c8_names
                    )
                    kv_cache_raw_tensors[layer_name_inner] = (
                        (shared_raw, shared_scale) if layer_c8 else (shared_raw,)
                    )
                continue
            for idx in range(len(kv_cache_tensor.shared_by)):
                layer_name = kv_cache_tensor.shared_by[idx]
                if (
                    "linear_attn" in layer_name or self.hybrid_with_attn_and_mamba
                ) and layer_name not in kv_cache_raw_tensors:
                    # for mamba linear attention or attn-linear hybrid
                    if self.vllm_config.kv_transfer_config is None:
                        tensor = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                    else:
                        cache_size_aligned = kv_cache_tensor.size + alignment
                        tensor = torch.zeros(cache_size_aligned, dtype=torch.int8, device=self.device)
                        tensor = self._align_memory(tensor, alignment)[: kv_cache_tensor.size]

                    for layer_name_inner in kv_cache_tensor.shared_by:
                        # shared the kvcache for all shared layers
                        kv_cache_raw_tensors[layer_name_inner] = tensor
                elif "attn" in layer_name and layer_name not in kv_cache_raw_tensors and not use_mamba:
                    # NOTE: We need to init k cache tensor (nope cache tensor in mla) and
                    # v cache tensor (rope cache tensor in mla) separately to support prefill disaggregation,
                    # as it only support the 0-dim of kv_cache is `num_blocks`.
                    # For deepseek mla, we need to spilt cache tensor accrodding to the nope head dim
                    # and rope head dim.
                    current_kv_cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(current_kv_cache_spec, AttentionSpec)

                    dsa_k_tensor_size = None
                    dsa_k_scale_tensor_size = None
                    unbundle_indexer = False
                    unbundle_c8 = False
                    if self.dsa_unbundle and self.use_sparse:
                        # Proper route P1: each layer's tensor is allocated per its own
                        # group — latent (k_nope + k_pe) or indexer (single vector).
                        # Size from num_blocks * true per-block bytes (NOT a proportional
                        # split of kv_cache_tensor.size, which carries page padding from
                        # two groups of different page sizes -> odd, mis-aligned bytes).
                        # Discriminate by LAYER NAME (grouping may rewrite sparse_head_dim).
                        kv_lora_rank, qk_rope_head_dim, index_head_dim = self.sparse_head_dim
                        elt = get_dtype_size(self.kv_cache_dtype)
                        bs = current_kv_cache_spec.block_size
                        # Use THIS tensor's allocated budget (kv_cache_tensor.size), not
                        # kv_cache_config.num_blocks (over-counted across two groups of
                        # different page sizes -> OOM). nb*page == size, so k+v fits.
                        if any("indexer" in ln for ln in kv_cache_tensor.shared_by):
                            unbundle_indexer = True
                            unbundle_c8 = self.use_sparse_c8_indexer and (
                                self._mixed_indexer_c8_names is None or layer_name in self._mixed_indexer_c8_names
                            )
                            k_tensor_size = int(kv_cache_tensor.size)  # whole = indexer cache
                            v_tensor_size = 0
                            if self.use_sparse_c8_indexer:
                                page_bytes = current_kv_cache_spec.page_size_bytes
                                if k_tensor_size % page_bytes:
                                    raise RuntimeError("C8 indexer allocation is not a whole number of key/scale pages")
                                nb = k_tensor_size // page_bytes
                                k_tensor_size = nb * bs * index_head_dim * (1 if unbundle_c8 else elt)
                                v_tensor_size = nb * bs * self.c8_k_scale_cache_dtype.itemsize if unbundle_c8 else 0
                        else:
                            # Derive nb from the TRUE latent page (block_size*(512+64)*elt),
                            # NOT spec.page_size_bytes (grouping unifies it to the small
                            # indexer page -> nb overcounted -> OOM).
                            latent_page = bs * (kv_lora_rank + qk_rope_head_dim) * elt
                            nb = int(kv_cache_tensor.size) // latent_page
                            k_tensor_size = nb * bs * kv_lora_rank * elt
                            v_tensor_size = nb * bs * qk_rope_head_dim * elt
                    elif self.use_sparse and self.dsa_free_paged:
                        # DSA offload (M-B): the page holds ONLY the indexer key; the
                        # latent k/v are 1-block dummies (exec_kv writes the
                        # PagedLatentPool instead). This is what shrinks per-token memory.
                        dtb = get_dtype_size(self.kv_cache_dtype)
                        bs = current_kv_cache_spec.block_size
                        k_tensor_size = bs * self.sparse_head_dim[0] * dtb  # 1-block dummy
                        v_tensor_size = bs * self.sparse_head_dim[1] * dtb  # 1-block dummy
                        dsa_k_tensor_size = int(kv_cache_tensor.size)  # whole page = indexer
                    elif self.use_sparse:
                        # for deepseek v3.2, we split the kv cache according to the corresponding ratio
                        # Shared-indexer consumers own no indexer key plane, so their
                        # tensor splits into latent k/v only.
                        has_indexer_cache = sparse_kv_cache_has_indexer(
                            layer_kv_cache_spec[layer_name]
                        )
                        if has_indexer_cache:
                            sparse_kv_cache_ratio = layer_kv_cache_spec[layer_name].sparse_kv_cache_ratio
                            k_tensor_size = int(kv_cache_tensor.size // sparse_kv_cache_ratio[0])
                            v_tensor_size = int(kv_cache_tensor.size // sparse_kv_cache_ratio[1])
                            dsa_k_tensor_size = int(kv_cache_tensor.size // sparse_kv_cache_ratio[2])
                            if self.use_sparse_c8_indexer:
                                dsa_k_scale_tensor_size = int(kv_cache_tensor.size // sparse_kv_cache_ratio[3])
                        else:
                            assert not self.use_sparse_c8_indexer
                            k_dim, v_dim, _ = layer_kv_cache_spec[layer_name].sparse_head_dim
                            k_tensor_split_factor, v_tensor_split_factor = calc_split_factor([k_dim, v_dim])
                            k_tensor_size = int(kv_cache_tensor.size // k_tensor_split_factor)
                            v_tensor_size = int(kv_cache_tensor.size // v_tensor_split_factor)
                    else:
                        k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, current_kv_cache_spec)
                        assert k_dim > 0 and v_dim > 0
                        kv_head_dim_list = [
                            k_dim,
                            v_dim,
                        ]
                        if self.is_kv_consumer and enable_fa_quant(self.vllm_config):
                            k_tensor_split_factor, v_tensor_split_factor = (
                                self.vllm_config.quant_config.get_kv_quant_split_factor(layer_name, kv_head_dim_list)
                            )
                        else:
                            k_tensor_split_factor, v_tensor_split_factor = calc_split_factor(kv_head_dim_list)
                        k_tensor_size = int(kv_cache_tensor.size // k_tensor_split_factor)
                        v_tensor_size = int(kv_cache_tensor.size // v_tensor_split_factor)

                    # for other attentions, e.g., self_attn, sliding window attn
                    if self.vllm_config.kv_transfer_config is None:
                        k_tensor = torch.zeros(k_tensor_size, dtype=torch.int8, device=self.device)
                        v_tensor = torch.zeros(v_tensor_size, dtype=torch.int8, device=self.device)
                        #### for deepseek sparse attention
                        if dsa_k_tensor_size is not None:
                            dsa_k_tensor = torch.zeros(dsa_k_tensor_size, dtype=torch.int8, device=self.device)
                        if dsa_k_scale_tensor_size is not None:
                            dsa_k_scale_tensor = torch.zeros(
                                dsa_k_scale_tensor_size, dtype=torch.int8, device=self.device
                            )
                    else:
                        k_tensor = torch.zeros(k_tensor_size + alignment, dtype=torch.int8, device=self.device)
                        v_tensor = torch.zeros(v_tensor_size + alignment, dtype=torch.int8, device=self.device)
                        k_tensor = self._align_memory(k_tensor, alignment)[:k_tensor_size]
                        v_tensor = self._align_memory(v_tensor, alignment)[:v_tensor_size]
                        #### for deepseek sparse attention
                        if dsa_k_tensor_size is not None:
                            dsa_k_tensor = torch.zeros(
                                dsa_k_tensor_size + alignment, dtype=torch.int8, device=self.device
                            )
                            dsa_k_tensor = self._align_memory(dsa_k_tensor, alignment)[:dsa_k_tensor_size]
                        if dsa_k_scale_tensor_size is not None:
                            dsa_k_scale_tensor = torch.zeros(
                                dsa_k_scale_tensor_size + alignment, dtype=torch.int8, device=self.device
                            )
                            dsa_k_scale_tensor = self._align_memory(
                                dsa_k_scale_tensor, alignment
                            )[:dsa_k_scale_tensor_size]

                    for layer_name_inner in kv_cache_tensor.shared_by:
                        # shared the attn kvcache for all shared layers
                        if "attn" in layer_name_inner and "linear_attn" not in layer_name_inner:
                            if self.dsa_unbundle and self.use_sparse:
                                kv_cache_raw_tensors[layer_name_inner] = (
                                    (k_tensor,)
                                    if unbundle_indexer and not unbundle_c8
                                    else (k_tensor, v_tensor)
                                )
                            elif self.use_sparse:
                                if self.use_sparse_c8_indexer:
                                    kv_cache_raw_tensors[layer_name_inner] = (
                                        k_tensor, v_tensor, dsa_k_tensor, dsa_k_scale_tensor
                                    )
                                else:
                                    kv_cache_raw_tensors[layer_name_inner] = (k_tensor, v_tensor, dsa_k_tensor)
                            else:
                                kv_cache_raw_tensors[layer_name_inner] = (k_tensor, v_tensor)
        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache_raw_tensors.keys()), "Some layers are not correctly initialized"

        return kv_cache_raw_tensors

    def _reshape_kv_cache_tensors(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Reshape the KV cache tensors to the desired shape and dtype.

        Args:
            kv_cache_config: The KV cache config
            kv_cache_raw_tensors: The KV cache buffer of each layer, with
                correct size but uninitialized shape.
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        kv_caches: dict[str, torch.Tensor] = {}
        layer_kv_cache_spec = self._get_layer_kv_cache_specs(kv_cache_config)
        dsa_shared_views: dict[tuple[int, bool, bool], tuple[torch.Tensor, ...]] = {}
        for group in self._kv_cache_spec_attn_group_iterator():
            attn_backend = group.backend
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue

                current_kv_cache_spec = layer_kv_cache_spec[layer_name]

                # Proper route P1: each layer is its own group (latent k_nope+k_pe, or
                # indexer single vector) — reshape directly, no 3-tuple split.
                if self.dsa_unbundle and self.use_sparse and isinstance(
                    current_kv_cache_spec, AttentionSpec
                ):
                    spec = current_kv_cache_spec
                    raws = kv_cache_raw_tensors[layer_name]
                    bs, nh = spec.block_size, spec.num_kv_heads
                    elt = get_dtype_size(spec.dtype)
                    kv_lora_rank, qk_rope_head_dim, index_head_dim = self.sparse_head_dim
                    layer_c8 = self.use_sparse_c8_indexer and (
                        self._mixed_indexer_c8_names is None or layer_name in self._mixed_indexer_c8_names
                    )
                    if self.dsa_shared_pool and (
                        len(raws) == 1 or (self.use_sparse_c8_indexer and "indexer" in layer_name)
                    ):
                        view_key = (id(raws[0]), "indexer" in layer_name, layer_c8)
                        views = dsa_shared_views.get(view_key) if self.layerwise_prefill_p_node else None
                        if views is None:
                            views = reshape_dsa_shared_pool_raw(
                                raws[0],
                                spec.dtype,
                                bs,
                                nh,
                                kv_lora_rank,
                                qk_rope_head_dim,
                                index_head_dim,
                                is_indexer="indexer" in layer_name,
                                indexer_dtype=self.c8_k_cache_dtype if layer_c8 else None,
                                indexer_scale=raws[1] if layer_c8 and "indexer" in layer_name else None,
                                shared_indexer_dtype=self.kv_cache_dtype if self._mixed_indexer_c8_names is not None else None,
                            )
                            if self.layerwise_prefill_p_node:
                                dsa_shared_views[view_key] = views
                        kv_caches[layer_name] = views
                        if "indexer" not in layer_name and getattr(self.kv_cache_config, "dsa_paired_bank_slots", 0):
                            # Slice each plane separately: PE follows the full wider NOPE bank.
                            blocks = 2 * self.kv_cache_config.dsa_paired_bank_slots
                            kv_caches[layer_name] = tuple(t[:blocks] for t in kv_caches[layer_name])
                        continue
                    # Discriminate by LAYER NAME (grouping may rewrite sparse_head_dim).
                    if "indexer" in layer_name:
                        key_dtype = self.c8_k_cache_dtype if layer_c8 else spec.dtype
                        nb = raws[0].numel() // (bs * nh * index_head_dim * key_dtype.itemsize)
                        kv_caches[layer_name] = (raws[0].view(key_dtype).view(nb, bs, nh, index_head_dim),)
                        if layer_c8:
                            kv_caches[layer_name] += (raws[1].view(self.c8_k_scale_cache_dtype).view(nb, bs, nh, 1),)
                    else:  # latent group: (k_nope, k_pe)
                        nb = raws[0].numel() // (bs * nh * kv_lora_rank * elt)
                        k_nope = raws[0].view(spec.dtype).view(nb, bs, nh, kv_lora_rank)
                        k_pe = raws[1].view(spec.dtype).view(nb, bs, nh, qk_rope_head_dim)
                        kv_caches[layer_name] = (k_nope, k_pe)
                    continue

                # TODO: remove this after the OOM issue is located and fixed, otherwise, some model may
                # encounter OOM issue
                if isinstance(current_kv_cache_spec, AttentionSpec):
                    has_indexer_cache = sparse_kv_cache_has_indexer(current_kv_cache_spec)
                    if self.use_sparse:
                        if self.use_sparse_c8_indexer:
                            raw_k_tensor, raw_v_tensor, raw_dsa_k_tensor, raw_dsa_k_scale_tensor = kv_cache_raw_tensors[  # type: ignore
                                layer_name]
                            assert raw_dsa_k_tensor is not None
                            assert raw_dsa_k_scale_tensor is not None
                            sum_page_size_bytes = (
                                raw_k_tensor.numel()
                                + raw_v_tensor.numel()
                                + raw_dsa_k_tensor.numel()
                                + raw_dsa_k_scale_tensor.numel()
                            )
                        elif not has_indexer_cache:
                            # Shared-indexer consumer: latent k/v only.
                            assert not self.use_sparse_c8_indexer
                            raw_k_tensor, raw_v_tensor = kv_cache_raw_tensors[  # type: ignore
                                layer_name]
                            sum_page_size_bytes = raw_k_tensor.numel() + raw_v_tensor.numel()
                        else:
                            raw_k_tensor, raw_v_tensor, raw_dsa_k_tensor = kv_cache_raw_tensors[  # type: ignore
                                layer_name]
                            assert raw_dsa_k_tensor is not None
                            if self.dsa_free_paged:
                                # latent k/v are 1-block dummies (not part of the page);
                                # the page = indexer only, so num_blocks derives from it.
                                sum_page_size_bytes = raw_dsa_k_tensor.numel()
                            else:
                                sum_page_size_bytes = (
                                    raw_k_tensor.numel() + raw_v_tensor.numel() + raw_dsa_k_tensor.numel()
                                )
                    elif self.use_hybrid_blocks and self.hybrid_with_attn_and_mamba:
                        # Currently, we ensure that the same kvcache format is used even if there
                        # is no shared layer, such as the full attention mtp layer of qwen3.5, etc.
                        raw_k_tensor, raw_v_tensor = kv_cache_raw_tensors[layer_name], kv_cache_raw_tensors[layer_name]
                        sum_page_size_bytes = raw_k_tensor.numel()
                    else:
                        raw_k_tensor, raw_v_tensor = kv_cache_raw_tensors[  # type: ignore
                            layer_name
                        ]
                        sum_page_size_bytes = raw_k_tensor.numel() + raw_v_tensor.numel()
                    assert raw_k_tensor is not None
                    assert raw_v_tensor is not None
                    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
                    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes

                    # `num_blocks` is the number of blocks the model runner can use.
                    # `kv_cache_config.num_blocks` is the number of blocks that
                    # KVCacheManager may allocate.
                    # Since different GPUs may have different number of layers and
                    # different memory capacities, `num_blocks` can be different on
                    # different GPUs, and `kv_cache_config.num_blocks` is set to
                    # the min of all `num_blocks`. Verify it here.
                    assert num_blocks >= kv_cache_config.num_blocks

                    if hasattr(attn_backend, "get_supported_kernel_block_sizes") and self.use_hybrid_blocks:
                        block_size = attn_backend.get_supported_kernel_block_sizes()[0]

                        block_size_chunk = current_kv_cache_spec.block_size // block_size
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks * block_size_chunk,
                            block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                        if self.hybrid_with_attn_and_mamba:
                            attn_tensor_page_size = int(np.prod(kv_cache_shape[1:])) * get_dtype_size(
                                current_kv_cache_spec.dtype
                            )
                            conv_block_padding_size = raw_k_tensor.numel() - attn_tensor_page_size * 2
                            raw_kv_tensor = raw_k_tensor[conv_block_padding_size:]
                            raw_k_tensor = raw_kv_tensor[:attn_tensor_page_size]
                            raw_v_tensor = raw_kv_tensor[attn_tensor_page_size:]
                    else:
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks,
                            current_kv_cache_spec.block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                    if not isinstance(current_kv_cache_spec, MLAAttentionSpec):
                        k_shape = kv_cache_shape[1:]
                        if hasattr(current_kv_cache_spec, "head_size_v"):
                            v_shape = (*kv_cache_shape[1:-1], current_kv_cache_spec.head_size_v)
                        else:
                            v_shape = k_shape
                    else:
                        # k_cache: nope_cache    v_cache: rope_cache
                        mla_num_blocks, mla_block_size, num_kv_heads, _ = kv_cache_shape
                        k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, current_kv_cache_spec)
                        # DSA offload (M-B): latent is in the PagedLatentPool, so the
                        # paged k/v are 1-block dummies (the op writes the pool, not these).
                        latent_blocks = 1 if self.dsa_free_paged else mla_num_blocks
                        k_shape = (
                            latent_blocks,
                            mla_block_size,
                            num_kv_heads,
                            k_dim,
                        )
                        v_shape = (
                            latent_blocks,
                            mla_block_size,
                            num_kv_heads,
                            v_dim,
                        )
                    k_cache_dtype = v_cache_dtype = current_kv_cache_spec.dtype
                    if self.is_kv_consumer and enable_fa_quant(self.vllm_config):
                        k_cache_dtype, v_cache_dtype = self.vllm_config.quant_config.get_kv_quant_dtype(
                            layer_name, current_kv_cache_spec.dtype, self.model_config
                        )
                    k_cache = raw_k_tensor.view(k_cache_dtype).view(k_shape)
                    v_cache = raw_v_tensor.view(v_cache_dtype).view(v_shape)

                    if self.use_sparse:
                        if not has_indexer_cache:
                            # Shared-indexer consumer: no dsa_k plane was
                            # allocated for this layer.
                            kv_caches[layer_name] = (k_cache, v_cache)
                        else:
                            dsa_k_cache_shape = (
                                num_blocks,
                                current_kv_cache_spec.block_size,
                                current_kv_cache_spec.num_kv_heads,
                                self.model_config.hf_text_config.index_head_dim,
                            )
                            if self.use_sparse_c8_indexer:
                                # dsa_k
                                dsa_k_cache = raw_dsa_k_tensor.view(self.c8_k_cache_dtype).view(dsa_k_cache_shape)
                                # dsa_k_scale
                                dsa_k_scale_cache_shape = (
                                    num_blocks,
                                    current_kv_cache_spec.block_size,
                                    current_kv_cache_spec.num_kv_heads,
                                    1,
                                )
                                assert raw_dsa_k_scale_tensor is not None
                                dsa_k_scale_cache = (
                                    raw_dsa_k_scale_tensor
                                    .view(self.c8_k_scale_cache_dtype)
                                    .view(dsa_k_scale_cache_shape)
                                )
                                kv_caches[layer_name] = (k_cache, v_cache, dsa_k_cache, dsa_k_scale_cache)
                            else:
                                # dsa_k
                                dsa_k_cache = raw_dsa_k_tensor.view(current_kv_cache_spec.dtype).view(dsa_k_cache_shape)
                                kv_caches[layer_name] = (k_cache, v_cache, dsa_k_cache)
                    else:
                        kv_caches[layer_name] = (k_cache, v_cache)
                elif isinstance(current_kv_cache_spec, MambaSpec):
                    raw_tensor = kv_cache_raw_tensors[layer_name]
                    assert raw_tensor is not None
                    assert raw_tensor.numel() % current_kv_cache_spec.page_size_bytes == 0
                    num_blocks = raw_tensor.numel() // current_kv_cache_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks

                    # `num_blocks` is the number of blocks the model runner can use.
                    # `kv_cache_config.num_blocks` is the number of blocks that
                    # KVCacheManager may allocate.
                    # Since different GPUs may have different number of layers and
                    # different memory capacities, `num_blocks` can be different on
                    # different GPUs, and `kv_cache_config.num_blocks` is set to
                    # the min of all `num_blocks`. Verify it here.

                    state_tensors = []
                    target_idx = 0
                    start_idx = 0
                    # NOTE(zxr): in order to keep all tensor contiguous, we align ssm and kv block
                    # with same page size, so have to add extra padding block for kv, the overall
                    # layout of hybrid kv_cache on Ascend is:
                    # tensor1: [(kv_padding), conv           , ...]
                    # tensor2: [k           , ssm            , ...]
                    # tensor3: [v           , (mamba_padding), ...]
                    for shape, dtype in zip(current_kv_cache_spec.shapes, current_kv_cache_spec.dtypes):
                        # normally, there is conv state and ssm state in this loop. And there is only
                        # a conv state in some special models.
                        target_shape = (num_blocks, *shape)

                        target_idx += math.prod(target_shape) * get_dtype_size(dtype)
                        tensor = raw_tensor[start_idx:target_idx].view(dtype).view(target_shape)
                        start_idx = target_idx
                        state_tensors.append(tensor)
                    kv_caches[layer_name] = state_tensors
                else:
                    raise ValueError("Unknown KV cache spec type.")

        return kv_caches

    def may_reinitialize_input_batch(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        `[self.cache_config.block_size]`. This usually happens when there
        are multiple KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
        """
        block_sizes = [
            kv_cache_group.kv_cache_spec.block_size
            for kv_cache_group in kv_cache_config.kv_cache_groups
            if not isinstance(kv_cache_group.kv_cache_spec, EncoderOnlyAttentionSpec)
        ]

        # Generate kernel_block_sizes that matches each block_size
        # For attention backends that support virtual block splitting,
        # use the supported block sizes from the backend
        # For other backends (like Mamba), use [0] (no splitting)
        self.kernel_block_sizes = []
        for kv_cache_group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                # All layers in the UniformTypeKVCacheSpecs have the same type,
                # Pick an arbitrary one to dispatch.
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            elif isinstance(kv_cache_spec, AttentionSpec):
                # This is an attention backend that supports virtual
                # block splitting. Get the supported block sizes from
                # the backend.
                try:
                    attn_groups = self.attn_groups[kv_cache_group_id]
                except IndexError:
                    attn_groups = None
                if attn_groups and self.use_hybrid_blocks:
                    # Use the backend's supported block size list
                    backend = attn_groups[0].backend
                    supported_sizes = backend.get_supported_kernel_block_sizes()
                    # If no specific sizes supported, use cache config
                    # block_size
                    kernel_block_size_list = supported_sizes if supported_sizes else [self.cache_config.block_size]
                else:
                    # Fallback to cache config block_size if no backend found
                    kernel_block_size_list = [self.cache_config.block_size]
                self.kernel_block_sizes.append(kernel_block_size_list)
            else:
                # This is likely Mamba or other non-attention cache,
                # no splitting.
                # NOTE: set kernel_block_sizes to 0 to disable slotmapping computation
                # of mamba block. In this case, BlockTable.block_size will never equal
                # to kernel_block_sizes[0]
                self.kernel_block_sizes.append([0])

        max_num_blocks = []
        dsa_dcp_sizes = []
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        shared_layout = None
        if self.dsa_shared_pool:
            latent_spec = next(
                group.kv_cache_spec for group in kv_cache_config.kv_cache_groups
                if group.kv_cache_spec.head_size > self.sparse_head_dim[-1]
            )
            indexer_spec = next(
                group.kv_cache_spec for group in kv_cache_config.kv_cache_groups
                if group.kv_cache_spec.head_size == self.sparse_head_dim[-1]
            )
            shared_layout = dsa_shared_block_layout(
                latent_spec, indexer_spec, prefill_child=self.layerwise_prefill_p_node,
            )
        for i, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            if isinstance(kv_cache_group.kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            dsa_dcp_size = getattr(kv_cache_group.kv_cache_spec, "dsa_dcp_size", None)
            dsa_dcp_sizes.append(dsa_dcp_size)
            max_num_blocks_per_req = cdiv(
                max_model_len, block_sizes[i] * (dsa_dcp_size or get_total_cp_world_size())
            )
            if self.dsa_shared_pool and isinstance(kv_cache_group.kv_cache_spec, AttentionSpec):
                if kv_cache_group.kv_cache_spec.head_size > self.sparse_head_dim[-1]:
                    blocks_per_bundle = shared_layout.latent_blocks_per_bundle
                else:
                    blocks_per_bundle = shared_layout.indexer_blocks_per_bundle
                max_num_blocks_per_req = cdiv(
                    max_num_blocks_per_req, blocks_per_bundle
                ) * blocks_per_bundle
                fixed_tokens = getattr(kv_cache_group.kv_cache_spec, "dsa_compact_startup_resident_prompt_tokens", 0)
                if (dsa_dcp_size or 1) > 1 or fixed_tokens:
                    assert kv_cache_config.dsa_index_topk is not None
                    scratch = dsa_scratch_blocks_for_topk(
                        kv_cache_config.dsa_index_topk,
                        block_sizes[i],
                        kv_cache_config.dsa_num_speculative_tokens + 1,
                    )
                    # Engine auto-fit may have reduced the budget since this
                    # worker initially reported its cache spec.
                    self._prompt_prewarm_tokens = fixed_tokens
                    scratch_blocks, fixed_blocks = dsa_dcp_reserved_blocks(
                        scratch, block_sizes[i], dsa_dcp_size or 1, blocks_per_bundle,
                        self._prompt_prewarm_tokens,
                    )
                    self._fixed_prompt_start_block = scratch_blocks
                    self._fixed_prompt_blocks = fixed_blocks
                    self._prompt_prewarm_capacity = fixed_blocks * block_sizes[i]
                if (dsa_dcp_size or 1) > 1:
                    max_num_blocks_per_req += scratch_blocks + fixed_blocks
                    self._dsa_dcp_compact_live_origin = (scratch_blocks + fixed_blocks) * block_sizes[i]
                    self._dsa_dcp_origins = self._make_buffer(self.max_num_reqs, dtype=torch.int32)
                    self._dsa_dcp_live_origins = self._dsa_dcp_origins.np
                    self._dsa_dcp_seq_lens = self._make_buffer(self.max_num_reqs, dtype=torch.int32)
                    self._dsa_dcp_rows = self._make_buffer(self.max_num_tokens, dtype=torch.int32)
                    self._dsa_dcp_boundaries = self._make_buffer(self.max_num_tokens, dtype=torch.int32)
                    self._dsa_dcp_compact_rows = self._make_buffer(self.max_num_reqs * self.decode_threshold, dtype=torch.int64)
                    self._dsa_dcp_topk = torch.empty(
                        (self.max_num_tokens, 1, self.dsa_index_topk), dtype=torch.int32, device=self.device
                    )
                    self._dsa_dcp_counts = self._dsa_dcp_topk.new_empty(
                        (self.max_num_tokens, RESIDENT_COUNT_CACHELINE_INTS)
                    )
                    self._dsa_dcp_zero_counts = self._dsa_dcp_topk.new_zeros((self.max_num_reqs,))
                    self._dsa_dcp_empty_slots = torch.empty((self.max_num_reqs, 0), dtype=torch.int64, device=self.device)
                    self._dsa_dcp_planner_counts = self._dsa_dcp_topk.new_empty(
                        (self.max_num_reqs * self.decode_threshold, RESIDENT_COUNT_CACHELINE_INTS)
                    )
            if isinstance(kv_cache_group.kv_cache_spec, MambaSpec):
                mamba_blocks_per_req = (
                    max_num_blocks_per_req if self.cache_config.enable_prefix_caching else 1
                ) + kv_cache_group.kv_cache_spec.num_speculative_blocks

                max_num_blocks_per_req = max(max_num_blocks_per_req, mamba_blocks_per_req)
            max_num_blocks.append(max_num_blocks_per_req)

        dsa_dcp = any(size is not None for size in dsa_dcp_sizes)
        if (
            dsa_dcp
            or block_sizes != [self.cache_config.block_size]
            or self.kernel_block_sizes != [[self.cache_config.block_size]]
        ):
            assert self.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details."
            )
            self.input_batch = NPUInputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                is_spec_decode=bool(self.vllm_config.speculative_config),
                logitsprocs=self.input_batch.logitsprocs,
                is_pooling_model=self.is_pooling_model,
                num_speculative_tokens=(
                    self.vllm_config.speculative_config.num_speculative_tokens
                    if self.vllm_config.speculative_config
                    else 0
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                dsa_dcp_sizes=dsa_dcp_sizes if dsa_dcp else None,
                cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size if dsa_dcp else 1,
            )

    def initialize_attn_backend(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize the attention backends and attention metadata builders.
        """
        assert len(self.attn_groups) == 0, "Attention backends are already initialized"

        class AttentionGroupKey(NamedTuple):
            attn_backend: type[AttentionBackend]
            kv_cache_spec: KVCacheSpec

        def get_attn_backends_for_group(
            kv_cache_group_spec: KVCacheGroupSpec,
        ) -> tuple[dict[AttentionGroupKey, list[str]], set[type[AttentionBackend]]]:
            layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase, kv_cache_group_spec.layer_names)
            attn_backends = {}
            attn_backend_layers = defaultdict(list)
            # Dedupe based on full class name; this is a bit safer than
            # using the class itself as the key because when we create dynamic
            # attention backend subclasses (e.g. ChunkedLocalAttention) unless
            # they are cached correctly, there will be different objects per
            # layer.
            for layer_name in kv_cache_group_spec.layer_names:
                attn_backend = layers[layer_name].get_attn_backend()
                full_cls_name = attn_backend.full_cls_name()
                layer_kv_cache_spec = kv_cache_group_spec.kv_cache_spec
                if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]
                key = (full_cls_name, layer_kv_cache_spec)
                attn_backends[key] = AttentionGroupKey(attn_backend, layer_kv_cache_spec)
                attn_backend_layers[key].append(layer_name)
            return (
                {attn_backends[k]: v for k, v in attn_backend_layers.items()},
                set(group_key.attn_backend for group_key in attn_backends.values()),
            )

        def create_attn_groups(
            attn_backends_map: dict[AttentionBackend, list[str]], kv_cache_group_id: int
        ) -> list[AttentionGroup]:
            attn_groups: list[AttentionGroup] = []
            for (attn_backend, kv_cache_spec), layer_names in attn_backends_map.items():
                attn_metadata_builders = []
                attn_metadata_builders.append(
                    attn_backend.get_builder_cls()(
                        kv_cache_spec,
                        layer_names,
                        self.vllm_config,
                        self.device,
                    )
                )
                attn_group = AttentionGroup(
                    attn_backend, layer_names, kv_cache_spec, kv_cache_group_id, attn_metadata_builders
                )
                attn_groups.append(attn_group)
            return attn_groups

        attention_backend_maps = []
        attention_backend_list = []
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            attn_backends = get_attn_backends_for_group(kv_cache_group_spec)
            attention_backend_maps.append(attn_backends[0])
            attention_backend_list.append(attn_backends[1])

        self._check_and_update_cudagraph_mode(attention_backend_list, kv_cache_config.kv_cache_groups)

        for i, kv_cache_group_spec in enumerate(kv_cache_config.kv_cache_groups):
            attn_backends = get_attn_backends_for_group(  # type: ignore
                kv_cache_group_spec
            )
            self.attn_groups.append(create_attn_groups(attn_backends[0], i))

        # Calculate reorder batch threshold (if needed)
        self.calculate_reorder_batch_threshold()

    def calculate_reorder_batch_threshold(self) -> None:
        """
        Check that if any backends reorder batches; that the reordering
        is compatible (e.g., decode threshold is the same)
        """
        for group in self._attn_group_iterator():
            attn_metadata_builder_i = group.get_metadata_builder()
            if hasattr(attn_metadata_builder_i, "reorder_batch_threshold"):  # noqa
                # check that if any backends reorder batches; that the reordering
                # is compatible (e.g., decode threshold is the same)
                reorder_batch_threshold_i = attn_metadata_builder_i.reorder_batch_threshold
                if reorder_batch_threshold_i is not None:  # noqa
                    if self.reorder_batch_threshold is not None:
                        if reorder_batch_threshold_i != self.reorder_batch_threshold:
                            raise ValueError(
                                f"Attention backend reorders decodes with "
                                f"threshold {reorder_batch_threshold_i} but other "
                                f"backend uses threshold "
                                f"{self.reorder_batch_threshold}"
                            )
                    else:
                        self.reorder_batch_threshold = reorder_batch_threshold_i  # noqa

    def _get_dsa_compact_startup_policy(self) -> tuple[int, int] | None:
        """Query configuration without creating the worker connector before sizing."""
        dcp_policy = getattr(self.vllm_config, "_dsa_decoder_dcp_policy", None)
        if dcp_policy is not None:
            return dcp_policy
        transfer = self.vllm_config.kv_transfer_config
        if (
            not self.use_sparse or not self.dsa_unbundle or not self.dsa_shared_pool
            or getattr(self, "dsa_shrink_latent", 0) != 2
            or self.layerwise_prefill_p_node or transfer is None
            or transfer.kv_role not in ("kv_consumer", "kv_both")
            or self.cache_config.enable_prefix_caching
            or any(getattr(self.parallel_config, name, 1) != 1 for name in (
                "pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size",
            ))
        ):
            return None
        # Loading the configured class installs its config extensions before
        # its startup probe reads configuration. No service/connector is built.
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        connector_cls = KVConnectorFactory.get_connector_class(transfer)
        probe = getattr(connector_cls, "get_dsa_compact_startup_policy", None)
        policy = probe(self.vllm_config) if callable(probe) else None
        if policy is not None and (
            not isinstance(policy, tuple) or len(policy) != 2
            or any(type(value) is not int for value in policy)
            or policy[0] <= 0 or policy[1] < 0
        ):
            raise ValueError("Connector returned an invalid compact-D startup policy")
        return policy

    def _validate_dsa_compact_startup_policy(self, kv_cache_config: KVCacheConfig) -> None:
        # Graph profiling owns an explicit minimal temporary allocation before
        # the worker connector exists. Final startup always revalidates below.
        if getattr(self, "_profiling_cudagraph_memory", False):
            return
        policies = {
            (getattr(group.kv_cache_spec, "dsa_compact_startup_scratch_tokens", 0),
             getattr(group.kv_cache_spec, "dsa_compact_startup_dense_tokens", 0))
            for group in kv_cache_config.kv_cache_groups
            if getattr(group.kv_cache_spec, "dsa_compact_startup_scratch_tokens", 0)
        }
        dcp_policy = getattr(self.vllm_config, "_dsa_decoder_dcp_policy", None)
        if dcp_policy is not None and (
            policies != {dcp_policy}
            or tuple(getattr(group.kv_cache_spec, "dsa_dcp_size", None)
                     for group in kv_cache_config.kv_cache_groups) != (self.dcp_size, 1)
        ):
            raise RuntimeError("Decoder DCP KV groups disagree with the startup layout")
        if not policies:
            return
        if len(policies) != 1 or not has_kv_transfer_group():
            raise RuntimeError("Compact-D sizing requires one verified active connector policy")
        connector = get_kv_transfer_group()
        probe = getattr(connector, "get_dsa_compact_runtime_policy", None)
        if (
            not getattr(connector, "supports_dsa_compact_external_load", False)
            or not getattr(connector, "uses_layerwise_model_callbacks", False)
            or not callable(probe) or probe(self.vllm_config) != next(iter(policies))
        ):
            raise RuntimeError("Active connector disagrees with compact-D startup sizing; refusing KV allocation")

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            KVCacheSpec: A dictionary mapping layer names to their KV cache
            format. Layers that do not need KV cache are not included.
        """

        if has_ec_transfer() and get_ec_transfer().is_producer:
            return {}

        dcp = self.dcp_size if getattr(self.vllm_config, "_dsa_decoder_dcp_policy", None) is not None else None
        fixed_prompt_tokens = 0
        if dcp or (
            envs_ascend.VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS
            and self.is_kv_consumer and self.dsa_resident_cache
            and self.dsa_shared_pool and not self.use_cp
        ):
            fixed_prompt_tokens = self._prompt_prewarm_tokens
        kv_cache_spec: dict[str, KVCacheSpec] = {}
        attn_layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        # NOTE: Must process Attention/MLAAttention before MambaBase to maintain
        # ordering expected by graph parameter update logic in attention backends.
        mamba_layers: dict[str, MambaBase] = {}
        attn_layer_names = set()
        for layer_name, attn_module in attn_layers.items():
            if isinstance(attn_module, Attention):
                if (kv_tgt_layer := attn_module.kv_sharing_target_layer_name) is not None:
                    # The layer doesn't need its own KV cache and will use that of
                    # the target layer. We skip creating a KVCacheSpec for it, so
                    # that KV cache management logic will act as this layer does
                    # not exist, and doesn't allocate KV cache for the layer. This
                    # enables the memory saving of cross-layer kv sharing, allowing
                    # a given amount of memory to accommodate longer context lengths
                    # or enable more requests to be processed simultaneously.
                    self.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                    continue

                if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    kv_cache_spec[layer_name] = spec
                    attn_layer_names.add(layer_name)

            elif isinstance(attn_module, MLAAttention):
                if self.use_sparse:
                    # `MLAAttentionSpec` is temporarily patched to `AscendMLAAttentionSpec`.
                    # Re-importing it at runtime will therefore resolve to the patched class.
                    # Rename it here to make this behavior explicit.
                    from vllm.v1.kv_cache_interface import MLAAttentionSpec as AscendMLAAttentionSpec
                    # TODO(rjg-lyh): when kv_cache_spec's refactor is ready,
                    # implement it by creating a new kv_cache_spec class
                    if self.dsa_unbundle:
                        # Proper route P1: this MLA layer owns ONLY the latent
                        # (k_nope + k_pe); the indexer key is a separate KV group
                        # emitted from the DeepseekV32IndexerCache layer below.
                        kv_lora_rank, qk_rope_head_dim = self.sparse_head_dim[:2]
                        kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                            block_size=self.block_size,
                            num_kv_heads=1,
                            head_size=kv_lora_rank + qk_rope_head_dim,
                            sparse_head_dim=(kv_lora_rank, qk_rope_head_dim),
                            dtype=self.kv_cache_dtype,
                            cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                            cache_sparse_c8=False,
                            dsa_dcp_size=dcp,
                            dsa_compact_startup_resident_prompt_tokens=fixed_prompt_tokens,
                        )
                    elif self.dsa_free_paged:
                        # DSA offload (M-B): paged cache holds ONLY the indexer key;
                        # latent lives in the PagedLatentPool. Per-token page shrinks
                        # from sum(704) to index_head_dim -> ~5.5x more blocks.
                        if not getattr(attn_module.impl, "has_indexer", True):
                            raise NotImplementedError(
                                "DSA free-paged offload requires every sparse "
                                "layer to own an indexer; shared-indexer "
                                f"consumer layer {layer_name} has none."
                            )
                        index_head_dim = self.sparse_head_dim[-1]
                        kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                            block_size=self.block_size,
                            num_kv_heads=1,
                            head_size=index_head_dim,
                            sparse_head_dim=(index_head_dim,),
                            dtype=self.kv_cache_dtype,
                            cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                            cache_sparse_c8=False,
                        )
                    elif not getattr(attn_module.impl, "has_indexer", True):
                        # Bundled shared-indexer consumer (GLM-5.2): the layer
                        # reuses a producer's top-k and owns no indexer key, so
                        # its page covers only the latent (k_nope + k_pe).
                        kv_lora_rank, qk_rope_head_dim = self.sparse_head_dim[:2]
                        kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                            block_size=self.block_size,
                            num_kv_heads=1,
                            head_size=kv_lora_rank + qk_rope_head_dim,
                            sparse_head_dim=(kv_lora_rank, qk_rope_head_dim, 0),
                            dtype=self.kv_cache_dtype,
                            cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                            cache_sparse_c8=False,
                        )
                    else:
                        kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                            block_size=self.block_size,
                            num_kv_heads=1,
                            head_size=sum(self.sparse_head_dim),
                            sparse_head_dim=self.sparse_head_dim,
                            dtype=self.kv_cache_dtype,
                            cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                            cache_sparse_c8=self.use_sparse_c8_indexer,
                        )
                elif spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    assert isinstance(spec, MLAAttentionSpec)
                    from vllm.v1.kv_cache_interface import MLAAttentionSpec as AscendMLAAttentionSpec
                    if getattr(attn_module.impl, "fa_quant_layer", False):
                        head_size = attn_module.head_size + attn_module.qk_rope_head_dim
                        dtype, cache_dtype_str = attn_module.impl.dtype, None
                    else:
                        head_size, dtype, cache_dtype_str = spec.head_size, spec.dtype, spec.cache_dtype_str
                    kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                        block_size=spec.block_size,
                        num_kv_heads=spec.num_kv_heads,
                        head_size=head_size,
                        dtype=dtype,
                        cache_dtype_str=cache_dtype_str,
                    )

            elif self.dsa_unbundle and type(attn_module).__name__ == "DeepseekV32IndexerCache":
                # Proper route P1: the indexer key cache becomes its own KV group
                # (so the latent group's blocks can be freed independently later).
                from vllm.v1.kv_cache_interface import MLAAttentionSpec as AscendMLAAttentionSpec
                index_head_dim = self.sparse_head_dim[-1]
                kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                    block_size=self.block_size,
                    num_kv_heads=1,
                    head_size=index_head_dim,
                    sparse_head_dim=(index_head_dim,),
                    dtype=self.kv_cache_dtype,
                    cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                    cache_sparse_c8=self.use_sparse_c8_indexer,
                    dsa_dcp_size=1 if dcp is not None else None,
                )

            elif isinstance(attn_module, MambaBase):
                mamba_layers[layer_name] = attn_module

        if len(mamba_layers) > 0:
            mamba_page_size_padded = 0
            for layer_name, mamba_module in mamba_layers.items():
                if spec := mamba_module.get_kv_cache_spec(self.vllm_config):
                    kv_cache_spec[layer_name] = spec
                    mamba_page_size_padded = spec.page_size_bytes
            # align attn_page_size to mamba_page_size_padded
            for layer_name in attn_layer_names:
                if kv_cache_spec[layer_name].page_size_bytes < mamba_page_size_padded:
                    object.__setattr__(kv_cache_spec[layer_name], "page_size_padded", mamba_page_size_padded)

        if self.use_sparse:
            # Startup artifact for shared-indexer models (GLM-5.2): report the
            # registered cache topology derived from runtime construction. The
            # expected values (e.g. 79 LATENT / 22 INDEXER with MTP1) are a
            # validation gate, never hardcoded production constants.
            latent_names = [
                name
                for name, spec in kv_cache_spec.items()
                if isinstance(spec, MLAAttentionSpec)
                and "indexer" not in name
                and getattr(spec, "sparse_head_dim", None) is not None
            ]
            indexer_names = [
                name
                for name, spec in kv_cache_spec.items()
                if isinstance(spec, MLAAttentionSpec) and "indexer" in name
            ]
            if dcp is not None and (
                not latent_names or not indexer_names or len(latent_names) + len(indexer_names) != len(kv_cache_spec)
            ):
                raise ValueError("Decoder DCP requires exactly the latent and indexer cache layouts")
            if indexer_names:
                if self.layerwise_prefill_p_node and self.dsa_shared_pool:
                    # Every P slab retains one aligned backing, including BF16.
                    # Charge it before core sizing chooses the parent capacity.
                    for name in indexer_names:
                        object.__setattr__(kv_cache_spec[name], "shared_pool_alignment_bytes", 2 * 1024 * 1024)
                if self.use_sparse_c8_indexer:
                    mask = self.ascend_config.indexer_c8_layer_mask(indexer_names)
                    if not any(mask):
                        self.use_sparse_c8_indexer = False
                        for name in indexer_names:
                            object.__setattr__(kv_cache_spec[name], "cache_sparse_c8", False)
                    elif not all(mask):
                        names = tuple(name for name, enabled in zip(indexer_names, mask, strict=True) if enabled)
                        self._mixed_indexer_c8_names = frozenset(names)
                        for name in indexer_names:
                            object.__setattr__(kv_cache_spec[name], "indexer_c8_layer_names", names)
                            object.__setattr__(
                                kv_cache_spec[name], "indexer_paired_banks",
                                self.dsa_shared_pool and not self.layerwise_prefill_p_node,
                            )
                            object.__setattr__(kv_cache_spec[name], "shared_pool_alignment_bytes",
                                               2 * 1024 * 1024 if self.dsa_shared_pool
                                               and (self.layerwise_prefill_p_node
                                                    or self.vllm_config.kv_transfer_config is not None) else 0)
                    self.ascend_config.indexer_c8_shared_block_factor = (
                        2 if self._mixed_indexer_c8_names is not None and self.dsa_shared_pool else 1
                    )
                if self.use_sparse_c8_indexer:
                    if self.layerwise_prefill_p_node and self._mixed_indexer_c8_names is None:
                        raise ValueError("Banked P C8 requires mixed BF16/C8 owners; ordinary uniform C8 remains supported")
                    unsharded_dims = ("pipeline_parallel_size", "prefill_context_parallel_size")
                    if dcp is None:
                        unsharded_dims += ("decode_context_parallel_size",)
                    if self.dsa_free_paged or any(
                        getattr(self.parallel_config, name, 1) != 1 for name in unsharded_dims
                    ):
                        raise ValueError("Two-group indexer C8 does not support free-paged cache, PP or CP")
                    if any(
                        kv_cache_spec[name].block_size != 128
                        or kv_cache_spec[name].num_kv_heads != 1
                        or kv_cache_spec[name].sparse_head_dim != (128,)
                        for name in indexer_names
                    ):
                        raise ValueError("Two-group indexer C8 requires block_size=128 and one 128-element head")
                num_hidden_layers = getattr(
                    self.model_config.hf_text_config, "num_hidden_layers", None
                )
                model_layers = sorted(
                    {
                        int(name.split(".")[2])
                        for name in indexer_names + latent_names
                        if len(name.split(".")) > 2 and name.split(".")[2].isdigit()
                    }
                )
                logger.info(
                    "DSA cache registration: latent_layers=%d indexer_layers=%d "
                    "indexer_model_layers=%s mtp_layers=%s",
                    len(latent_names),
                    len(indexer_names),
                    [
                        int(name.split(".")[2])
                        for name in indexer_names
                        if num_hidden_layers is not None
                        and int(name.split(".")[2]) < num_hidden_layers
                    ],
                    [
                        int(name.split(".")[2])
                        for name in indexer_names
                        if num_hidden_layers is not None
                        and int(name.split(".")[2]) >= num_hidden_layers
                    ],
                )
                if len(latent_names) != len(model_layers):
                    raise ValueError(
                        "DSA cache registration is inconsistent: "
                        f"{len(latent_names)} latent layers vs "
                        f"{len(model_layers)} model layers with a registered "
                        "cache. Shared consumers must still register LATENT."
                    )

        compact_policy = self._get_dsa_compact_startup_policy()
        if compact_policy is not None:
            for name, spec in kv_cache_spec.items():
                if "indexer" not in name and getattr(spec, "sparse_head_dim", None) == tuple(self.sparse_head_dim[:2]):
                    object.__setattr__(spec, "dsa_compact_startup_scratch_tokens", compact_policy[0])
                    object.__setattr__(spec, "dsa_compact_startup_dense_tokens", compact_policy[1])

        return kv_cache_spec

    def _check_and_update_cudagraph_mode(
        self,
        attention_backends: list[set[type[AttentionBackend]]],
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> None:
        with update_pass_config(self):
            super()._check_and_update_cudagraph_mode(attention_backends, kv_cache_groups)

        # NOTE: Since aclgraph_batch_sizes cannot be determined until here,
        # we set the graph params right before initializing the keys.
        if self.use_aclgraph:
            set_graph_params(self.cudagraph_batch_sizes)
            if self.speculative_config:
                draft_graph_sizes = set(self.cudagraph_batch_sizes)
                if staged_sfa_graph_configured(self.vllm_config):
                    query_width = (
                        1
                        + self.speculative_config.num_speculative_tokens
                    )
                    draft_graph_sizes.update(
                        size // query_width
                        for size in staged_sfa_graph_capture_sizes(
                            self.vllm_config
                        )
                    )
                set_draft_graph_params(sorted(draft_graph_sizes))


    def _bind_shared_resident_plans(self) -> None:
        """Resolve structural target groups once; never group by buffer identity."""
        config = self.vllm_config
        kinds = _get_indexer_types(
            (config.model_config.hf_text_config, getattr(config.model_config, "hf_config", None))
        )
        if not kinds or "shared" not in kinds:
            return
        reasons = staged_sfa_graph_configuration_reasons(config)
        if config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
            reasons = tuple(r for r in reasons if r != StagedSFAConfigReason.CUDAGRAPH_MODE)
        if self.dsa_decoder_dcp:
            reasons = tuple(r for r in reasons if r != StagedSFAConfigReason.CONTEXT_PARALLEL)
        if reasons or not self.dsa_resident_cache or getattr(config.parallel_config, "enable_dbo", False):
            raise ValueError(f"shared resident planning requires serialized compact-scratch decode: {reasons}")
        layers = get_layers_from_vllm_config(config, AttentionLayerBase)
        candidates = {
            id(layer.impl): layer.impl
            for layer in layers.values()
            if getattr(getattr(layer, "impl", None), "shared_resident_candidate", False)
        }
        impls = {parse_layer_idx(impl.layer_name): impl for impl in candidates.values()}
        if len(impls) != len(candidates) or set(impls) != set(range(len(kinds))) or kinds[0] != "full":
            raise ValueError("shared resident topology is incomplete or has no leading producer")
        groups = []
        for index, kind in enumerate(kinds):
            impl = impls[index]
            expected_role = (kind == "full", kind == "shared")
            if kind not in ("full", "shared") or (impl.has_indexer, impl.skip_topk) != expected_role:
                raise ValueError(f"shared resident topology disagrees at layer {index}")
            if kind == "full":
                groups.append([])
            groups[-1].append(impl)
        for members in groups:
            producer = members[0]
            producer.initialize_sorted_resident_cache()
            if len(members) == 1:
                continue
            for impl in members:
                if (impl.decode_threshold, impl.index_topk, impl.block_size, impl.dsa_shrink_latent) != (
                    producer.decode_threshold,
                    producer.index_topk,
                    producer.block_size,
                    producer.dsa_shrink_latent,
                ) or impl.topk_indices_buffer is not producer.topk_indices_buffer:
                    raise ValueError("shared resident planner geometry or raw publication buffer differs")
                if (
                    impl.enable_mlapo
                    or (impl.enable_dsa_cp and not impl.dsa_cp_decoder)
                    or (impl.enable_dsa_cp_with_o_proj_tp and not impl.dsa_cp_decoder)
                ):
                    raise ValueError(
                        "shared resident planning requires ordinary SFA or decoder CP with global cache rows"
                    )
            state, workspace = producer._sorted_resident_state, producer._sorted_resident_workspace
            assert state is not None and workspace is not None
            group = SharedResidentPlan(
                tuple(impl.layer_name for impl in members),
                state,
                workspace,
                torch.empty(
                    (self.max_num_reqs * producer.decode_threshold, 1, producer.index_topk),
                    dtype=torch.int32,
                    device=state.tokens.device,
                ),
                producer.decode_threshold,
                producer.block_size,
                bounded=bool(envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH),
            )
            self._shared_resident_groups.append(group)
            for impl in members:
                impl.shared_resident_plan = group
                impl._sorted_resident_state = group.state
                impl._sorted_resident_workspace = group.workspace
                impl._sorted_resident_workspace_views = group.workspace_views
                impl.dsa_resident_shards_per_row = producer.dsa_resident_shards_per_row

    def _validate_shared_resident_layout(self, kv_caches) -> None:
        """Qualify the actual layer-local destination tensors before capture."""
        for group in self._shared_resident_groups:
            owners = [ag for ag in self.attn_groups[0] if group.members[0] in ag.layer_names]
            if len(owners) != 1 or not set(group.members).issubset(owners[0].layer_names):
                raise ValueError("shared resident members must use one latent metadata builder in KV group 0")
            producer = group.members[0]
            indexer_name = producer.rsplit(".", 1)[0] + ".indexer.k_cache"
            if getattr(self, "use_sparse_c8_indexer", False) and (
                self._mixed_indexer_c8_names is None or indexer_name in self._mixed_indexer_c8_names
            ):
                indexer = kv_caches.get(indexer_name, ())
                if (len(indexer) != 2 or indexer[0].dtype != torch.int8
                        or indexer[1].dtype != torch.float16
                        or indexer[0].ndim != 4
                        or indexer[0].shape[1:] != (group.block_size, 1, 128)
                        or indexer[1].shape != (*indexer[0].shape[:3], 1)
                        or indexer[0].device != indexer[1].device
                        or not all(t.is_contiguous() for t in indexer)):
                    raise ValueError("shared resident C8 producer requires paired key/scale storage")
            reference = kv_caches[group.members[0]][:2]
            for name in group.members:
                caches = kv_caches[name][:2]
                if len(caches) != 2 or any(
                    c.ndim != 4
                    or c.shape[1:3] != (group.block_size, 1)
                    or not c.is_contiguous()
                    or c.shape != r.shape
                    or c.stride() != r.stride()
                    or c.dtype != r.dtype
                    or c.device != r.device
                    for c, r in zip(caches, reference)
                ):
                    raise ValueError(f"shared resident latent slot layout differs: {name}")

    def _prepare_shared_resident_plans(self, token_count: int) -> None:
        """Preflight the entire group before any layer may update its residency."""
        if self._shared_resident_failed:
            raise RuntimeError("a shared resident forward failed; restart before reusing planned residency")
        context = get_forward_context()
        metadata = context.attn_metadata
        staged = getattr(context, "staged_sfa_graph_key", None) is not None
        for group in self._shared_resident_groups:
            group.active = False
            if metadata is None:
                continue  # Weight profiling: no attention or resident work.
            if not isinstance(metadata, dict):
                raise ValueError("shared resident planning does not support microbatches")
            common = metadata[group.members[0]]
            if any(metadata[name] is not common for name in group.members):
                raise ValueError("shared resident members must use the same live attention metadata")
            dcp = getattr(common, "sfa_dcp", None)
            if dcp is not None:
                # The DCP planner also maintains scratch in ragged mixed batches.
                if dcp.row_requests is not None and (
                    common.resident_state_indices is None or common.resident_state_generations is None
                ):
                    raise RuntimeError("shared resident request state is unavailable")
                group.active = staged
                continue
            # Identity of the metadata guarantees identical table views, rows,
            # boundaries and request generations without device comparisons.
            group.active = staged or bool(
                common.need_sparse_lmcache_payload
                and common.split_boundary is not None
                and common.num_decode_tokens > 0
                and _fixed_staged_decode_mtp(
                    common.decode_req_indices_cpu,
                    int(common.block_table.shape[0]),
                    token_count,
                    pure_decode=common.attn_state in (
                        AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding
                    ),
                ) == group.mtp
            )
            if group.active and (
                common.resident_state_indices is None or common.resident_state_generations is None
            ):
                raise RuntimeError("shared resident request state is unavailable")
            if not group.active and not getattr(context, "staged_sfa_graph_dummy_run", False):
                self._resident_state_registry.invalidate(common.req_ids)

    def _collect_staged_sfa_impls(self) -> tuple[tuple[str, Any], ...]:
        """Collect target implementations and cache their ordered layer names."""
        attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,
        )
        target_layer_count = getattr(
            self.vllm_config.model_config.hf_text_config,
            "num_hidden_layers",
            None,
        )
        staged_impls: dict[int, tuple[str, Any]] = {}
        for layer_name, attn_layer in attn_layers.items():
            impl = getattr(attn_layer, "impl", None)
            if impl is None or not getattr(
                impl,
                "enable_staged_sfa_graph",
                False,
            ):
                continue
            canonical_name = getattr(
                attn_layer,
                "layer_name",
                layer_name,
            )
            layer_index = parse_layer_idx(canonical_name)
            if (
                isinstance(target_layer_count, int)
                and layer_index is not None
                and layer_index >= target_layer_count
            ):
                continue
            staged_impls.setdefault(
                id(impl),
                (canonical_name, impl),
            )
        self._staged_sfa_layer_names = tuple(name for name, _ in staged_impls.values())
        return tuple(staged_impls.values())

    def _reset_staged_sfa_startup_capture(self) -> None:
        """Discard staged state before the one real startup capture."""
        if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
            self._sfa_full_graph.clear()
            self._sfa_full_graph_live_replay_logged = False
        self._staged_sfa_impls = self._staged_sfa_layer_names = ()
        impls = self._collect_staged_sfa_impls()
        self._staged_sfa_layer_names = ()
        for _layer_name, impl in impls:
            impl.reset_staged_sfa_capture()


    def _staged_sfa_capture_keys(self, token_capacity: int) -> tuple[StagedSFAGraphKey, ...]:
        """Uniform and ragged layouts have distinct graphs, but identical token capacity."""
        width = self.decode_threshold
        if token_capacity % width:
            raise ValueError("SFA capture capacity must be divisible by the query width")
        uniform = (
            StagedSFAGraphKey.exact_q1(token_capacity)
            if width == 1
            else StagedSFAGraphKey.fixed_spec(token_capacity // width, width)
        )
        if not sfa_full_graph_enabled(self.vllm_config):
            return (uniform,)
        # Keep the bounded variant for mixed/Q1 MTP batches and idle DP peers.
        return (uniform, StagedSFAGraphKey.bounded_decode(token_capacity // width, width))

    def _staged_sfa_dummy_graph_key(self, token_capacity: int | None, *, dp_idle: bool) -> StagedSFAGraphKey | None:
        if token_capacity is None:
            return None
        capture_key = getattr(self, "_sfa_capture_graph_key", None)
        if capture_key is not None and not dp_idle:
            if capture_key.token_capacity != token_capacity:
                raise RuntimeError("SFA dummy capacity differs from the selected capture key")
            return capture_key
        # Idle EP participants require private zero-length attention tables;
        # do not zero the live block tables used by the uniform graph.
        return self._staged_sfa_capture_keys(token_capacity)[-1]

    def _warmup_and_capture(
        self,
        desc: BatchDescriptor,
        cudagraph_runtime_mode: CUDAGraphMode,
        profile_seq_lens: int | None = None,
        allow_microbatching: bool = False,
        num_warmups: int | None = None,
    ):
        kwargs = dict(
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            profile_seq_lens=profile_seq_lens,
            allow_microbatching=allow_microbatching,
            num_warmups=num_warmups,
        )
        if not (
            sfa_full_graph_enabled(self.vllm_config)
            and desc.num_tokens in self._staged_sfa_graph_capture_sizes
            and not desc.uniform
            and cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            return GPUModelRunner._warmup_and_capture(self, desc, **kwargs)
        previous_key = getattr(self, "_sfa_capture_graph_key", None)
        try:
            for key in self._staged_sfa_capture_keys(desc.num_tokens):
                self._sfa_capture_graph_key = key
                # Each topology needs its own eager warmup before root capture.
                # This also runs during graph-memory profiling, not just startup.
                GPUModelRunner._warmup_and_capture(self, desc, **kwargs)
        finally:
            self._sfa_capture_graph_key = previous_key

    def capture_model(self) -> int:
        staged_graph_configured = staged_sfa_graph_configured(
            self.vllm_config
        )
        if staged_graph_configured and getattr(
            self,
            "_staged_sfa_startup_capture_attempted",
            False,
        ):
            raise RuntimeError(
                "[SFA cross-layer graph] startup graph capture was already "
                "attempted; retrying could reuse stale outer graph entries."
            )
        if staged_graph_configured:
            self._staged_sfa_startup_capture_attempted = True
            self._reset_staged_sfa_startup_capture()
        with _torch_cuda_wrapper(), _replace_gpu_model_runner_function_wrapper(
            GPUModelRunner.__module__,
        ):
            graph_memory_bytes = GPUModelRunner.capture_model(self)
        if staged_graph_configured:
            self._staged_sfa_impls = self._collect_staged_sfa_impls()
            if not self._staged_sfa_impls:
                raise RuntimeError(
                    "[SFA cross-layer graph] no local SFA layers were captured"
                )
            query_width = 1 + int(
                getattr(
                    self.vllm_config.speculative_config,
                    "num_speculative_tokens",
                    0,
                )
            )
            runtime_query_width = int(
                getattr(self, "decode_threshold", query_width)
            )
            if runtime_query_width != query_width:
                raise RuntimeError(
                    "[SFA cross-layer graph] configured and runtime query "
                    "widths differ: "
                    f"configured={query_width}, runtime={runtime_query_width}"
                )
            capture_sizes = staged_sfa_graph_capture_sizes(self.vllm_config)
            if not envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH and query_width > 1 and any(
                size % query_width for size in capture_sizes
            ):
                raise RuntimeError(
                    "[SFA cross-layer graph] fixed-width MTP capture sizes "
                    f"must be divisible by query_width={query_width}: "
                    f"sizes={capture_sizes}"
                )
            graph_keys = tuple(
                key
                for size in capture_sizes
                for key in self._staged_sfa_capture_keys(size)
            )
            for layer_name, impl in self._staged_sfa_impls:
                try:
                    impl.seal_staged_sfa_capture(graph_keys)
                except RuntimeError as exc:
                    raise RuntimeError(
                        "[SFA cross-layer graph] eager warmup/capture was "
                        f"incomplete for {layer_name}: {exc}"
                    ) from exc
            # The normal retrieve split creates one outer island per target
            # layer plus the model tail.  Target diagnostics add graph-external
            # input and output boundaries around every target layer, creating
            # two additional islands per layer.  Keep the exact-count check so
            # a genuinely incomplete debug capture still fails at startup.
            expected_outer_islands = len(self._staged_sfa_impls) + 1
            if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
                graph_entry_count = self._sfa_full_graph.seal(graph_keys)
            else:
                graph_entry_count = ACLGraphWrapper.seal_staged_entries(
                    graph_keys,
                    expected_outer_islands,
                )
            draft_graph_count = 0
            if (
                getattr(self, "drafter", None) is not None
                and getattr(
                    self.drafter,
                    "use_staged_mtp_draft_graph",
                    False,
                )
            ):
                draft_graph_count = (
                    self.drafter.seal_staged_mtp_draft_graphs(
                        tuple(dict.fromkeys(graph_key.request_capacity for graph_key in graph_keys))
                    )
                )
            capture_label = (
                "[SFA full graph] captured target outer graphs "
                if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH
                else "[SFA cross-layer graph] captured retrieve-split outer graphs "
            )
            logger.info(
                capture_label + "for %d local SFA layers and %d keys; entries=%d, "
                "draft_full_graphs=%d",
                len(self._staged_sfa_impls),
                len(graph_keys),
                graph_entry_count,
                draft_graph_count,
            )
            if (
                not self._profiling_cudagraph_memory
                and not getattr(self.vllm_config.model_config, "enable_sleep_mode", False)
                and has_kv_transfer_group()
            ):
                seal = getattr(get_kv_transfer_group(), "seal_sparse_destination_layout", None)
                if callable(seal):
                    seal()
        return graph_memory_bytes

    def profile_cudagraph_memory(self) -> int:
        """Measure staged ACL graphs before final KV-cache sizing."""
        if not staged_sfa_graph_configured(self.vllm_config):
            raise RuntimeError(
                "ACL graph memory profiling is only enabled for staged SFA"
            )
        original_pools = {
            wrapper: wrapper.graph_pool
            for wrapper in ACLGraphWrapper._all_instances
        }
        saved_num_cudagraph_captured = (
            compilation_counter.num_cudagraph_captured
        )
        completed = False
        if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
            original_full_graph_pool = self._sfa_full_graph.graph_pool
            self._sfa_full_graph.graph_pool = current_platform.graph_pool_handle()
        self._profiling_cudagraph_memory = True
        try:
            with (
                _torch_cuda_wrapper(),
                _replace_gpu_model_runner_function_wrapper(
                    GPUModelRunner.__module__,
                )
            ):
                result = GPUModelRunner.profile_cudagraph_memory(self)
                completed = True
                return result
        finally:
            self._profiling_cudagraph_memory = False
            if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
                self._sfa_full_graph.graph_pool = original_full_graph_pool
            reset_graph_params()
            if not completed:
                set_cudagraph_capturing_enabled(False)
                ACLGraphWrapper.clear_all_graphs()
                for wrapper, graph_pool in original_pools.items():
                    wrapper.graph_pool = graph_pool
                for key_set in self.cudagraph_dispatcher.cudagraph_keys.values():
                    key_set.clear()
                self.cudagraph_dispatcher.keys_initialized = False
                compilation_counter.num_cudagraph_captured = (
                    saved_num_cudagraph_captured
                )
                self._cleanup_profiling_kv_cache()
            self._reset_staged_sfa_startup_capture()

    def _cleanup_profiling_kv_cache(self) -> None:
        # Parent profiling releases temporary KV before returning. Root graphs
        # are not in ACLGraphWrapper's weak registry, so clear them first.
        if envs_ascend.VLLM_ASCEND_SFA_FULL_GRAPH:
            self._reset_staged_sfa_startup_capture()
            if self._sfa_full_graph.retrieval_overlap is not None:
                self._sfa_full_graph.retrieval_overlap.release_layout(self._collect_staged_sfa_impls())
                self._staged_sfa_layer_names = ()  # Keep the reset registry invalidated.
        super()._cleanup_profiling_kv_cache()

    def _prepare_multimodal_fields(self):
        """
        Ensures specific multimodal tensors are on CPU.
        This is necessary for fields like 'grid_thw' which are converted to numpy
        inside the model's forward pass.
        """
        if not self.multimodal_cpu_fields:
            return

        req_ids = self.input_batch.req_ids
        for req_id in req_ids:
            req = self.requests.get(req_id)
            if req is None:
                continue

            mm_data = getattr(req, "multimodal_data", None)
            if not mm_data:
                continue

            for field in self.multimodal_cpu_fields:
                if field in mm_data:
                    tensor = mm_data[field]
                    if isinstance(tensor, torch.Tensor) and tensor.device.type != "cpu":
                        mm_data[field] = tensor.cpu()


def _post_process_cudagraph_mode(tensor: torch.Tensor) -> int:
    """
    Synchronize cudagraph_mode across DP ranks by taking the minimum.
    If any rank has NONE (0), all ranks use NONE.
    This ensures all ranks send consistent values (all padded or all unpadded).
    """
    return int(tensor[1, :].min().item())


@contextmanager
def _torch_cuda_wrapper():
    class _EventPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            self.record = lambda: None
            self.synchronize = lambda: None

    class _StreamPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            pass

    try:
        # replace cuda APIs with xpu APIs, this should work by default
        torch.Event = torch.npu.Event
        torch.cuda.Event = torch.npu.Event
        torch.cuda.Stream = torch.npu.Stream
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.mem_get_info = torch.npu.mem_get_info
        yield
    except Exception as e:
        torch.cuda.Event = _EventPlaceholder
        torch.cuda.Stream = _StreamPlaceholder
        torch.cuda.default_stream = _StreamPlaceholder
        torch.cuda.current_stream = _StreamPlaceholder
        torch.cuda.stream = _StreamPlaceholder
        torch.cuda.synchronize = _StreamPlaceholder
        torch.cuda.mem_get_info = _StreamPlaceholder
        raise RuntimeError(f"NPUModelRunner init failed, error is {e}")
    finally:
        # if anything goes wrong, just patch it with a placeholder
        torch.cuda.Event = _EventPlaceholder
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.mem_get_info = torch.npu.mem_get_info


@contextmanager
def _replace_gpu_model_runner_function_wrapper(target_module_name):
    target_module = sys.modules[target_module_name]
    original_graph_capture = target_module.graph_capture
    original_graph_wrapper = getattr(
        target_module,
        "CUDAGraphWrapper",
        None,
    )
    try:
        setattr(target_module, "graph_capture", graph_capture)  # noqa: B010
        setattr(target_module, "CUDAGraphWrapper", ACLGraphWrapper)  # noqa: B010
        yield
    except Exception as e:
        raise RuntimeError(f"NPUModelRunner failed, error is {e}")
    finally:
        target_module.graph_capture = original_graph_capture
        if original_graph_wrapper is None:
            delattr(target_module, "CUDAGraphWrapper")
        else:
            target_module.CUDAGraphWrapper = original_graph_wrapper


# TODO: remove it when flash_comm1 is removed
@contextmanager
def update_pass_config(model_runner):
    try:
        original_pass_config_sp = model_runner.compilation_config.pass_config.enable_sp
        model_runner.compilation_config.pass_config.enable_sp = enable_sp(model_runner.vllm_config)
        yield
    finally:
        model_runner.compilation_config.pass_config.enable_sp = original_pass_config_sp
