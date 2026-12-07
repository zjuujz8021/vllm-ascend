import os
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import scipy  # type: ignore
import torch
import torch_npu
import vllm.envs as envs_vllm
from torch import nn
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed import get_dcp_group, get_tensor_model_parallel_world_size, get_tp_group
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadataBuilder
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.triton_utils import HAS_TRITON
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.attention.backend import (
    AttentionBackend,  # type: ignore
    AttentionCGSupport,
    MLAAttentionImpl,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import (
    _EXTRA_CTX,
    StagedSFAGraphKey,
    StagedSFAQueryProfile,
)
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import AscendPCPMetadata
from vllm_ascend.attention.mla_v1 import MAX_O_PROJ_PREFETCH_SIZE, MLAPO_MAX_SUPPORTED_TOKENS
from vllm_ascend.attention.sfa_graph_layout import (
    FullGraphAttentionBuffers,
    cp_sequence_lengths,
    cp_slice,
    pack_decode_lanes,
    unpack_decode_lanes,
)
from vllm_ascend.attention.sfa_remap_boundary import SFARemapBoundaryBuffer
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    DcpSFABatch,
    ascend_chunked_prefill_workspace_size,
    enable_cp,
    get_lmcache_sparse_cached_tokens,
    layerwise_prefill_transfer_window_supported,
    maybe_finish_layerwise_prefill_save,
    maybe_save_kv_layer_in_layerwise_prefill_transfer_window,
    maybe_save_kv_layer_outside_layerwise_prefill_transfer_window,
    maybe_save_kv_layer_to_connector,
    maybe_submit_layerwise_prefill_load,
    record_layerwise_prefill_bank_use,
    staged_sfa_connector_supports_sparse_load,
    trans_rope_weight,
    transdata,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_offload import _prof as _dsa_prof
from vllm_ascend.distributed.kv_transfer.sparse_offload.prepare_sparse_indices import (
    prepare_sparse_indices,
)
from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
    INDEX_TOPK,
    MAX_INT16_SCRATCH_CAPACITY,
    RESIDENT_COUNT_CACHELINE_INTS,
    ResidentDcpLayout,
    SharedResidentPlan,
    SortedResidentState,
    SortedResidentWorkspace,
    allocate_sorted_resident_state,
    allocate_sorted_resident_workspace,
    configure_resident_kernels,
    prepare_resident_sharded_union_,
    prepare_sorted_resident_cache_fused_,
    resident_shard_count,
    sorted_resident_workspace_prefix,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.layer_shard_linear import (
    is_hidden_layer,
    post_process_after_loading_for_shard_weight_series,
    reach_layer_for_shard_weight_series,
    register_all_layers_to_shard_weight_series,
)
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.ops.triton.rope import rope_forward_triton_siso
from vllm_ascend.quantization.methods import AscendW8A8LinearMethod
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    StagedSFARouteAction,
    StagedSFARouteReason,
    _round_up,
    dispose_layer,
    enable_dsa_cp,
    enable_dsa_cp_decoder,
    enable_dsa_cp_with_layer_shard,
    enable_dsa_cp_with_o_proj_tp,
    get_weight_prefetch_method,
    maybe_trans_nz,
    parse_layer_idx,
    staged_sfa_graph_capture_sizes,
    staged_sfa_graph_configured,
)
from vllm_ascend.worker.dsa_shared_pool import MixedIndexerMetadata
from vllm_ascend.worker.npu_input_batch import NPUInputBatch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

# Older ACLNN TransposeBatchMatMul binaries require operand dimensions < 65536.
TRANSPOSE_BMM_MAX_SUPPORTED_DIM = 65536
# Bound shared-retrieval overlap independently of native V-up's supported shapes.
SHARED_RETRIEVAL_MAX_CUBE_TOKENS = 1024
# Fence the first sparse load once in each worker process by default.
_LMCACHE_SPARSE_WAIT_SYNC_ONCE = os.getenv("VLLM_ASCEND_LMCACHE_SPARSE_WAIT_SYNC_ONCE", "1").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_lmcache_sparse_wait_sync_once_done = False
_lmcache_sparse_wait_sync_once_lock = Lock()


def _staged_sfa_profile_scope(name: str):
    if torch.autograd._profiler_enabled():
        return torch.profiler.record_function(name)
    return nullcontext()


def _get_indexer_types(configs: tuple[Any, ...]) -> Any | None:
    for config in configs:
        if config is None:
            continue
        indexer_types = getattr(config, "indexer_types", None)
        if indexer_types is not None:
            return indexer_types
    return None


def _has_shared_indexer_layers(configs: tuple[Any, ...]) -> bool:
    indexer_types = _get_indexer_types(configs)
    if indexer_types is None:
        return False
    return any(
        isinstance(indexer_type, str) and indexer_type.lower() == "shared"
        for indexer_type in indexer_types
    )





def _log_shared_indexer_reuse_map(configs: tuple[Any, ...]) -> None:
    """Log the frozen consumer->producer top-k reuse map once per process.

    The mapping is derived from indexer_types: every consumer reads the
    nearest PRECEDING full producer. This is the reuse contract the staged
    graphs rely on (producer graph A publishes the shared buffer before any
    consumer graph A in the same batch reads it).

    NOTE: logger.info_once deduplicates via lru_cache over (msg, *args), so
    every arg must be hashable (tuples/strings, never lists/dicts) and must
    NOT include per-layer values (e.g. layer_name), otherwise each layer
    would emit its own copy.
    """
    indexer_types = _get_indexer_types(configs)
    if indexer_types is None:
        return
    producer_layers = [
        index for index, kind in enumerate(indexer_types) if str(kind).lower() == "full"
    ]
    if not producer_layers:
        return
    consumers: list[tuple[int, int]] = []
    last_producer = producer_layers[0]
    for index, kind in enumerate(indexer_types):
        if str(kind).lower() == "full":
            last_producer = index
        else:
            consumers.append((index, last_producer))
    logger.info_once(
        "DSA shared-indexer reuse map (derived from indexer_types): "
        "producers=%s consumers=%s source_producer_per_consumer=%s",
        tuple(producer_layers),
        tuple(consumer for consumer, _ in consumers),
        str({consumer: producer for consumer, producer in consumers}),
        scope="local",
    )


def _configured_resident_shards(mtp: int) -> tuple[int, int]:
    """Resolve the startup-static row and request shard counts."""
    shards_per_row = int(
        envs.VLLM_ASCEND_DSA_RESIDENT_SHARDS_PER_ROW
    )
    return shards_per_row, resident_shard_count(mtp, shards_per_row)


@dataclass(frozen=True, slots=True)
class _TensorBinding:
    address: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    @property
    def layout(self) -> tuple[Any, ...]:
        return self.shape, self.stride, self.dtype, self.device

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "_TensorBinding":
        return cls(
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )


@dataclass(frozen=True, slots=True)
class _StagedSFALayerBinding:
    bridge: tuple[_TensorBinding, ...]
    kv_cache: tuple[_TensorBinding, ...]
    remap_boundary: _TensorBinding
    producer_event_id: int
    # Shared-indexer (GLM-5.2): consumer graphs read the producer-written
    # top-k buffer inside the capture; producer graphs write it. Its address
    # and layout are part of the immutable capture contract.
    topk_buffer: _TensorBinding | None = None


@dataclass(slots=True)
class _StagedSFACaptureState:
    """Own the immutable capture contract for one local SFA layer."""

    producer_event: Any | None = None
    remap_boundary: torch.Tensor | None = None
    runtime: tuple[Any, ...] | None = None
    initialized_cache_capacity: int = 0
    bindings: dict[StagedSFAGraphKey, _StagedSFALayerBinding] = field(
        default_factory=dict,
    )

    def register(
        self,
        key: StagedSFAGraphKey,
        bridge: tuple[torch.Tensor, ...],
        kv_cache: tuple[torch.Tensor, ...],
        topk_buffer: torch.Tensor | None = None,
    ) -> None:
        if key in self.bindings:
            raise RuntimeError(f"staged SFA graph key was captured twice: {key}")
        if self.producer_event is None or self.remap_boundary is None:
            raise RuntimeError("staged SFA capture storage is incomplete")

        binding = _StagedSFALayerBinding(
            tuple(_TensorBinding.from_tensor(tensor) for tensor in bridge),
            tuple(_TensorBinding.from_tensor(tensor) for tensor in kv_cache),
            _TensorBinding.from_tensor(self.remap_boundary),
            id(self.producer_event),
            (
                _TensorBinding.from_tensor(topk_buffer)
                if topk_buffer is not None
                else None
            ),
        )
        if self.bindings:
            existing = next(iter(self.bindings.values()))
            if (
                binding.kv_cache != existing.kv_cache
                or binding.producer_event_id != existing.producer_event_id
                or binding.remap_boundary.address
                != existing.remap_boundary.address
                or binding.remap_boundary.layout[1:]
                != existing.remap_boundary.layout[1:]
                or binding.bridge != existing.bridge
                or binding.topk_buffer != existing.topk_buffer
            ):
                raise RuntimeError(
                    "staged SFA capture bindings changed between graph keys"
                )
        self.bindings[key] = binding

    def seal(self, expected_keys: tuple[StagedSFAGraphKey, ...]) -> None:
        expected = frozenset(expected_keys)
        missing = expected.difference(self.bindings)
        unexpected = self.bindings.keys() - expected
        if (
            self.producer_event is None
            or self.remap_boundary is None
            or self.runtime is None
            or missing
            or unexpected
        ):
            raise RuntimeError(
                "staged SFA capture state is incomplete: "
                f"missing_keys={tuple(key.request_capacity for key in missing)}, "
                f"unexpected_keys={tuple(key.request_capacity for key in unexpected)}"
            )


def _sync_compute_stream_after_lmcache_sparse_wait() -> None:
    global _lmcache_sparse_wait_sync_once_done

    if not _LMCACHE_SPARSE_WAIT_SYNC_ONCE or _lmcache_sparse_wait_sync_once_done:
        return

    with _lmcache_sparse_wait_sync_once_lock:
        if _lmcache_sparse_wait_sync_once_done:
            return
        if not (hasattr(torch, "npu") and hasattr(torch.npu, "current_stream")):
            return

        torch.npu.current_stream().synchronize()
        _lmcache_sparse_wait_sync_once_done = True



def _dsa_topk_to_2d_indices(topk_indices: torch.Tensor) -> torch.Tensor:
    if topk_indices.dim() == 3 and topk_indices.shape[1] == 1:
        return topk_indices[:, 0, :]
    if topk_indices.dim() == 2:
        return topk_indices
    return topk_indices.reshape(topk_indices.shape[0], -1)


@lru_cache(maxsize=1)
def _decode_window_save_window_size() -> int:
    value = os.environ.get("LMCACHE_DECODE_WINDOW_SAVE_WINDOW_SIZE", "0")
    try:
        return max(0, int(value or 0))
    except ValueError:
        return 0


def _metadata_has_scheduled_save(metadata: Any) -> bool:
    """Read the scheduler's save intent for a direct or wrapped connector."""
    if isinstance(metadata, MultiKVConnectorMetadata):
        return any(_metadata_has_scheduled_save(child) for child in metadata.metadata)
    return any(
        getattr(getattr(request, "save_spec", None), "can_save", False) for request in getattr(metadata, "requests", ())
    )


def _decode_step_needs_save() -> bool:
    """Keep window callbacks and honor explicit saves on ordinary decode rows."""
    if _decode_window_save_window_size() > 0:
        return True
    context = get_forward_context()
    requested = getattr(context, "sfa_decode_save_requested", None)
    if requested is None:
        if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
            return False
        connector = get_kv_transfer_group()
        if not connector.has_connector_metadata() or getattr(context, "staged_sfa_graph_dummy_run", False):
            return False
        # All layers in this forward share one scheduler decision.
        requested = _metadata_has_scheduled_save(connector._get_connector_metadata())
        context.sfa_decode_save_requested = requested
    return requested


def _update_dsa_split_boundary_in_place(
    attn_metadata: Any,
    cached_tokens: list[int] | None,
    decode_window_size: int,
) -> torch.Tensor:
    """Update the builder-owned row boundary without temporary device tensors."""
    split_boundary = attn_metadata.split_boundary
    boundary_cpu = attn_metadata.decode_split_boundary_cpu
    boundary_cpu_tensor = attn_metadata.decode_split_boundary_cpu_tensor
    row_req_indices_cpu = attn_metadata.decode_req_indices_cpu
    if split_boundary is None or boundary_cpu is None or boundary_cpu_tensor is None or row_req_indices_cpu is None:
        raise RuntimeError(
            "DSA sparse boundary backing storage is incomplete. Rebuild "
            "attention metadata with the configured max_num_batched_tokens."
        )

    num_rows = int(split_boundary.shape[0])
    if (
        len(boundary_cpu) < num_rows
        or int(boundary_cpu_tensor.shape[0]) < num_rows
        or len(row_req_indices_cpu) < num_rows
    ):
        raise RuntimeError(
            "DSA sparse boundary active view exceeds its backing storage: "
            f"num_rows={num_rows}, boundary_cpu={len(boundary_cpu)}, "
            f"boundary_tensor={int(boundary_cpu_tensor.shape[0])}, "
            f"row_req_indices={len(row_req_indices_cpu)}."
        )

    seq_lens_cpu = attn_metadata.seq_lens_cpu
    num_reqs = int(seq_lens_cpu.shape[0])
    row_req_indices = np.asarray(
        row_req_indices_cpu[:num_rows],
        dtype=np.int32,
    )
    valid_rows = row_req_indices >= 0
    if np.any(row_req_indices[valid_rows] >= num_reqs):
        bad_row = int(
            np.flatnonzero(
                valid_rows & (row_req_indices >= num_reqs)
            )[0]
        )
        raise RuntimeError(
            "DSA sparse row references a request outside seq_lens: "
            f"row={bad_row}, "
            f"request_index={int(row_req_indices[bad_row])}, "
            f"num_reqs={num_reqs}."
        )

    has_cached_frontier = cached_tokens is not None
    if (
        has_cached_frontier
        and decode_window_size <= 0
        and len(cached_tokens) == 0
        and attn_metadata.num_decode_tokens > 0
    ):
        raise RuntimeError("LMCache sparse remap has decode rows but no request boundaries")

    if np.any(valid_rows) and (
        has_cached_frontier or decode_window_size > 0
    ):
        if has_cached_frontier:
            cached_count = min(len(cached_tokens), num_reqs)
            if cached_count == num_reqs:
                request_boundaries = np.asarray(
                    cached_tokens[:cached_count],
                    dtype=np.int32,
                )
            else:
                request_boundaries = np.zeros(
                    num_reqs,
                    dtype=np.int32,
                )
                request_boundaries[:cached_count] = np.asarray(
                    cached_tokens[:cached_count],
                    dtype=np.int32,
                )
        else:
            request_boundaries = np.empty(
                num_reqs,
                dtype=np.int32,
            )
        if decode_window_size > 0:
            if isinstance(seq_lens_cpu, torch.Tensor):
                seq_lens = seq_lens_cpu.detach().numpy()
            else:
                seq_lens = np.asarray(seq_lens_cpu)
            current_positions = np.maximum(
                seq_lens[:num_reqs].astype(np.int64, copy=False) - 1,
                0,
            )
            window_starts = (
                current_positions // decode_window_size
                * decode_window_size
            )
            if has_cached_frontier:
                np.minimum(
                    window_starts,
                    request_boundaries,
                    out=request_boundaries,
                    casting="unsafe",
                )
            else:
                request_boundaries[:] = window_starts
        boundary_cpu[:num_rows][valid_rows] = request_boundaries[
            row_req_indices[valid_rows]
        ]

    split_boundary.copy_(boundary_cpu_tensor[:num_rows])
    attn_metadata.decode_split_boundary = split_boundary
    return split_boundary


def _resolve_sparse_cached_tokens_by_request(
    attn_metadata: Any,
    request_ids: Any,
    *,
    compact: bool = False,
) -> list[int]:
    """Resolve strict connector frontiers in the native request order."""
    row_req_indices = attn_metadata.decode_req_indices_cpu
    if row_req_indices is None:
        raise RuntimeError("[SFA sparse remap] row/request mapping is unavailable.")
    decode_request_indices = sorted(
        {
            int(request_index)
            for request_index in row_req_indices
            if int(request_index) >= 0
        }
    )
    request_ids = list(request_ids) if request_ids is not None else []
    if decode_request_indices and decode_request_indices[-1] >= len(request_ids):
        raise RuntimeError(
            "[SFA sparse remap] active request IDs do not cover all decode rows."
        )
    decode_request_ids = [
        request_ids[request_index] for request_index in decode_request_indices
    ]
    resolved = get_lmcache_sparse_cached_tokens(decode_request_ids)
    if compact:
        return list(resolved)
    cached_tokens = [0] * int(attn_metadata.seq_lens_cpu.shape[0])
    for request_index, committed_end in zip(
        decode_request_indices, resolved, strict=True
    ):
        cached_tokens[request_index] = int(committed_end)
    return cached_tokens


def _prepare_sfa_remap_boundary(
    attn_metadata: Any,
    request_ids: Any,
    *,
    is_dummy_run: bool,
    index_topk: int,
    cached_tokens: tuple[int, ...] | None = None,
    reuse_unchanged: bool = False,
) -> torch.Tensor:
    """Prepare the stable Graph-A remap-boundary input for this step.

    Connector metadata and request/row mapping are host objects and therefore
    cannot be frozen into the captured runnable. Resolve them eagerly on CPU,
    then copy the final per-row boundary into the builder-owned NPU tensor.
    Full replay may reuse unchanged values; other paths invalidate that shadow.
    """
    boundary = attn_metadata.decode_remap_boundary
    if boundary is None:
        raise RuntimeError("[SFA sparse remap] boundary storage is unavailable.")
    if attn_metadata.decode_remap_boundary_ready:
        return boundary

    buffer = getattr(attn_metadata, "decode_remap_boundary_buffer", None)
    if buffer is not None:
        if reuse_unchanged and not is_dummy_run:
            if cached_tokens is None:
                cached_tokens = tuple(_resolve_sparse_cached_tokens_by_request(
                    attn_metadata, request_ids, compact=True,
                ))
            buffer.update(
                attn_metadata.decode_req_indices_cpu,
                attn_metadata.prompt_lens_cpu_rows,
                attn_metadata.seq_lens_cpu,
                cached_tokens,
                _decode_window_save_window_size(),
                index_topk,
                attn_metadata.decode_scratch_capacity,
            )
            attn_metadata.decode_remap_boundary_ready = True
            return boundary
        # Another execution mode shares this builder allocation. Its eager write
        # below must invalidate the full-graph CPU shadow before changing data.
        if not reuse_unchanged:
            buffer.invalidate()

    prompt_rows = attn_metadata.prompt_lens_cpu_rows
    row_req_indices = attn_metadata.decode_req_indices_cpu
    seq_lens_cpu = attn_metadata.seq_lens_cpu
    if prompt_rows is None or row_req_indices is None or seq_lens_cpu is None:
        raise RuntimeError("[SFA sparse remap] CPU metadata is incomplete.")

    prompt_rows_np = np.asarray(prompt_rows, dtype=np.int32).reshape(-1)
    row_req_indices_np = np.asarray(
        row_req_indices,
        dtype=np.int64,
    ).reshape(-1)
    if isinstance(seq_lens_cpu, torch.Tensor):
        seq_lens = seq_lens_cpu.detach().numpy().reshape(-1)
    else:
        seq_lens = np.asarray(seq_lens_cpu).reshape(-1)
    if int(boundary.numel()) != int(prompt_rows_np.size) or row_req_indices_np.size != prompt_rows_np.size:
        raise RuntimeError(
            "[SFA sparse remap] boundary shapes differ: "
            f"boundary={tuple(boundary.shape)}, "
            f"prompt_rows={tuple(prompt_rows_np.shape)}, "
            f"row_req_indices={tuple(row_req_indices_np.shape)}."
        )

    valid_rows = row_req_indices_np >= 0
    decode_request_indices_np = np.unique(
        row_req_indices_np[valid_rows]
    )
    if (
        decode_request_indices_np.size
        and int(decode_request_indices_np[-1]) >= len(seq_lens)
    ):
        request_index = int(decode_request_indices_np[-1])
        raise RuntimeError(
            "[SFA staged graph POC] decode row references request "
            f"{request_index}, but only {len(seq_lens)} sequence lengths "
            "are available."
        )
    decode_request_indices = decode_request_indices_np.tolist()

    cached_tokens_by_request = np.zeros(len(seq_lens), dtype=np.int32)
    cached_request_mask = np.zeros(len(seq_lens), dtype=np.bool_)
    if not is_dummy_run:
        if cached_tokens is None:
            if decode_request_indices:
                if request_ids is None:
                    raise RuntimeError("[SFA sparse remap] active request IDs are unavailable.")
                request_ids = list(request_ids)
                if decode_request_indices[-1] >= len(request_ids):
                    raise RuntimeError("[SFA sparse remap] active request IDs do not cover all decode rows.")
                decode_request_ids = [request_ids[index] for index in decode_request_indices]
                resolved_tokens = get_lmcache_sparse_cached_tokens(decode_request_ids)
                cached_tokens_by_request[
                    decode_request_indices_np
                ] = np.asarray(resolved_tokens, dtype=np.int32)
                cached_request_mask[decode_request_indices_np] = True
        else:
            if len(cached_tokens) != len(decode_request_indices):
                raise RuntimeError(
                    f"[SFA_ROUTE] action=fatal reason={StagedSFARouteReason.FRONTIER_COUNT_MISMATCH.value}"
                )
            cached_tokens_by_request[
                decode_request_indices_np
            ] = np.asarray(cached_tokens, dtype=np.int32)
            cached_request_mask[decode_request_indices_np] = True
    decode_window_size = _decode_window_save_window_size()
    boundary_rows = prompt_rows_np.copy()
    if decode_request_indices_np.size:
        request_boundaries = np.zeros(
            len(seq_lens),
            dtype=np.int32,
        )
        if decode_window_size > 0:
            current_positions = np.maximum(
                seq_lens.astype(np.int64, copy=False) - 1,
                0,
            )
            request_boundaries[:] = (
                current_positions // decode_window_size
                * decode_window_size
            )
            np.minimum(
                request_boundaries,
                cached_tokens_by_request,
                out=request_boundaries,
                where=cached_request_mask,
            )
        else:
            request_boundaries[cached_request_mask] = (
                cached_tokens_by_request[cached_request_mask]
            )
        rows_with_dynamic_boundary = valid_rows.copy()
        if decode_window_size <= 0:
            rows_with_dynamic_boundary[valid_rows] = (
                cached_request_mask[
                    row_req_indices_np[valid_rows]
                ]
            )
        boundary_rows[rows_with_dynamic_boundary] = (
            request_boundaries[
                row_req_indices_np[rows_with_dynamic_boundary]
            ]
        )

    _validate_dsa_scratch_capacity(
        boundary_rows,
        row_req_indices_np,
        getattr(attn_metadata, "decode_scratch_base_cpu", None),
        index_topk,
        getattr(attn_metadata, "decode_scratch_capacity", None),
    )

    if reuse_unchanged and buffer is not None:
        buffer.update_prepared(tuple(map(int, boundary_rows)))
    else:
        boundary.copy_(torch.from_numpy(boundary_rows))
    attn_metadata.decode_remap_boundary_ready = True
    return boundary


def _validate_dsa_scratch_capacity(
    boundary_rows: Any,
    row_req_indices: Any,
    scratch_base_rows: Any,
    index_topk: int,
    scratch_capacity: int | None = None,
) -> None:
    """Validate request-level union scratch cannot alias live KV positions."""
    width = int(index_topk)
    if width <= 0:
        raise RuntimeError(f"DSA compact scratch requires a positive index_topk, got {width}.")

    boundaries = np.asarray(boundary_rows, dtype=np.int64).reshape(-1)
    request_rows = np.asarray(row_req_indices, dtype=np.int64).reshape(-1)
    if boundaries.size != request_rows.size:
        raise RuntimeError(
            "DSA compact scratch metadata shapes differ: "
            f"boundaries={boundaries.size}, request_rows={request_rows.size}."
        )

    if scratch_capacity is None or int(scratch_capacity) < width:
        raise RuntimeError(
            "DSA request-union scratch reservation is missing or too small: "
            f"scratch_capacity={scratch_capacity}, index_topk={width}."
        )
    capacity = int(scratch_capacity)
    for request_index in sorted(
        {int(value) for value in request_rows if int(value) >= 0}
    ):
        rows = np.flatnonzero(request_rows == request_index)
        request_boundaries = boundaries[rows]
        if np.count_nonzero(request_boundaries) * width > capacity:
            raise RuntimeError(
                "DSA request-union scratch reservation is too small: "
                f"request={request_index}, rows={rows.size}, "
                f"index_topk={width}, scratch_capacity={capacity}."
            )
        if np.any(
            (request_boundaries != 0)
            & (request_boundaries < capacity)
        ):
            raise RuntimeError(
                "DSA request-union scratch would alias live KV positions: "
                f"request={request_index}, boundaries="
                f"{request_boundaries.tolist()}, "
                f"scratch_capacity={capacity}."
            )


def _fixed_staged_decode_mtp(
    row_req_indices: Any,
    request_count: int,
    row_count: int,
    *,
    pure_decode: bool,
) -> int | None:
    """Return the MTP for the request-major staged layout, else fall back."""
    if (
        not pure_decode
        or request_count <= 0
        or row_req_indices is None
    ):
        return None
    request_rows = np.asarray(row_req_indices, dtype=np.int64).reshape(-1)
    if request_rows.size < row_count:
        return None
    request_rows = request_rows[:row_count]
    valid_rows = request_rows[request_rows >= 0]
    if valid_rows.size:
        if np.any(valid_rows >= request_count):
            return None
        counts = np.bincount(valid_rows, minlength=request_count)
        max_mtp = int(counts.max(initial=0))
        if max_mtp > 2:
            raise RuntimeError(
                "staged sparse-index preparation only supports MTP=1 or "
                f"MTP=2; got MTP={max_mtp}"
            )
    if row_count % request_count:
        return None
    mtp = row_count // request_count
    if mtp not in (1, 2):
        return None
    expected = np.repeat(
        np.arange(request_count, dtype=np.int64),
        mtp,
    )
    if not np.array_equal(request_rows, expected):
        return None
    return mtp


def _prepare_dsa_sparse_lmcache_payload(
    attn_metadata: Any,
    selected_packed: torch.Tensor,
    *,
    index_topk: int,
    validate_once: bool = False,
) -> tuple[torch.Tensor, list[str], torch.Tensor | None]:
    """Build and validate the row-aligned sparse LMCache retrieve payload."""
    if validate_once and getattr(attn_metadata, "staged_sfa_payload_validated", False) is True:
        return (
            selected_packed,
            attn_metadata.decode_request_ids_compact,
            attn_metadata.decode_target_slot_mapping,
        )

    if selected_packed.dim() != 2:
        raise RuntimeError(
            f"DSA sparse LMCache selected tokens must be rank 2, got shape={tuple(selected_packed.shape)}."
        )
    if int(selected_packed.shape[1]) != int(index_topk):
        raise RuntimeError(
            "DSA sparse LMCache selected-token width does not match "
            f"index_topk: selected={tuple(selected_packed.shape)}, "
            f"index_topk={int(index_topk)}."
        )

    valid_row_indices = getattr(
        attn_metadata,
        "decode_valid_row_indices",
        None,
    )
    if valid_row_indices is None:
        raise RuntimeError("DSA sparse LMCache payload has no valid-row mapping.")
    selected_for_wait = selected_packed
    if int(valid_row_indices.numel()) != int(selected_for_wait.shape[0]):
        raise RuntimeError(
            "DSA sparse LMCache payload row count differs from its valid-row "
            f"mapping: selected_rows={int(selected_for_wait.shape[0])}, "
            f"valid_rows={int(valid_row_indices.numel())}."
        )

    request_ids = getattr(
        attn_metadata,
        "decode_request_ids_compact",
        None,
    )
    if request_ids is None:
        raise RuntimeError("DSA sparse LMCache payload has no row-aligned request IDs.")
    num_rows = int(selected_for_wait.shape[0])
    if len(request_ids) != num_rows:
        raise RuntimeError(
            "DSA sparse LMCache payload row count differs from request IDs: "
            f"selected_rows={num_rows}, request_ids={len(request_ids)}."
        )

    target_slot_mapping = getattr(
        attn_metadata,
        "decode_target_slot_mapping",
        None,
    )
    scratch_base_compact = getattr(
        attn_metadata,
        "decode_scratch_base_compact",
        None,
    )
    if scratch_base_compact is not None and target_slot_mapping is None:
        raise RuntimeError("Row-specific DSA scratch requires an explicit target-slot mapping.")
    if target_slot_mapping is not None and tuple(target_slot_mapping.shape) != tuple(selected_for_wait.shape):
        raise RuntimeError(
            "DSA sparse LMCache target-slot shape differs from selected "
            f"tokens: targets={tuple(target_slot_mapping.shape)}, "
            f"selected={tuple(selected_for_wait.shape)}."
        )
    if validate_once:
        attn_metadata.staged_sfa_payload_validated = True
    return selected_for_wait, request_ids, target_slot_mapping


def _dsa_mask_padding_sparse_rows(
    topk_indices: torch.Tensor,
    row_req_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep graph padding rows from referencing freed DSA logical blocks."""
    topk_2d = _dsa_topk_to_2d_indices(topk_indices)
    num_rows = int(topk_2d.shape[0])
    if row_req_indices is None:
        return topk_indices, topk_2d
    row_req_indices = row_req_indices[:num_rows].to(device=topk_indices.device)
    if int(row_req_indices.numel()) < num_rows:
        pad = torch.full(
            (num_rows - int(row_req_indices.numel()),),
            -1,
            dtype=row_req_indices.dtype,
            device=topk_indices.device,
        )
        row_req_indices = torch.cat((row_req_indices, pad), dim=0)
    padding_mask = row_req_indices < 0
    if not topk_indices.is_contiguous():
        topk_indices = topk_indices.contiguous()
        topk_2d = _dsa_topk_to_2d_indices(topk_indices)
    topk_2d.masked_fill_(padding_mask.reshape(-1, 1), 0)
    return topk_indices, topk_2d


def _dsa_build_target_slot_mapping(
    block_table: torch.Tensor,
    row_req_indices: torch.Tensor,
    scratch_base: torch.Tensor,
    width: int,
    block_size: int,
    *,
    scratch_capacity: int,
    position_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build per-row target slots for compact DSA scratch loads."""
    if width <= 0 or row_req_indices.numel() == 0:
        return torch.empty(
            (int(row_req_indices.numel()), max(width, 0)),
            dtype=torch.long,
            device=block_table.device,
        )

    if block_size <= 0:
        raise RuntimeError(f"DSA compact scratch block_size must be positive, got {block_size}.")
    table_capacity = int(block_table.shape[1]) * int(block_size)
    if scratch_capacity <= 0 or scratch_capacity > table_capacity:
        raise RuntimeError(
            "DSA compact scratch reservation exceeds the block-table "
            f"capacity: reserved_capacity={scratch_capacity}, "
            f"table_capacity={table_capacity}."
        )

    row_req_indices = row_req_indices.to(device=block_table.device, dtype=torch.long)
    scratch_base = scratch_base.to(device=block_table.device, dtype=torch.long)
    block_table_rows = block_table.index_select(0, row_req_indices).to(torch.long)
    if position_offsets is None:
        position_offsets = torch.arange(
            width,
            dtype=torch.long,
            device=block_table.device,
        )
    positions = scratch_base.reshape(-1, 1) + position_offsets[:width].reshape(1, -1)
    logical_blocks = positions // block_size
    offsets = positions % block_size
    # CPU metadata has already proved every logical block is inside both the
    # scheduler reservation and this table. Do not clamp an invalid block into
    # another row: gather must preserve the exact scratch destination.
    physical_blocks = block_table_rows.gather(1, logical_blocks)
    return physical_blocks * block_size + offsets


def _dsa_indexer_layer_name(layer_name: str) -> str:
    return layer_name.rsplit(".", 1)[0] + ".indexer.k_cache"


def _dsa_index_lmcache_enabled() -> bool:
    if envs.VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE:
        return False
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return False
    connector = get_kv_transfer_group()
    return bool(getattr(connector, "supports_dsa_index_lmcache", False))


class AscendSFABackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        # HACK(Ronald1995): vllm `initialize_kv_cache` method in model runner v2 make
        # attention name assertion, we just set name to FLASH_ATTN to avoid assertion error.
        # rectify this when vllm disable the assertion.
        return "ASCEND_SFA" if not envs_vllm.VLLM_USE_V2_MODEL_RUNNER else "FLASH_ATTN"

    @staticmethod
    def get_builder_cls():
        if enable_cp() and getattr(get_current_vllm_config(), "_dsa_decoder_dcp_policy", None) is None:
            from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFACPMetadataBuilder

            return AscendSFACPMetadataBuilder
        return AscendSFAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(num_blocks: int, block_size: int, num_kv_heads: int, head_size: int) -> tuple[int, ...]:
        return (num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_impl_cls() -> type["AscendSFAImpl"]:
        if enable_cp() and getattr(get_current_vllm_config(), "_dsa_decoder_dcp_policy", None) is None:
            from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFACPImpl

            return AscendSFACPImpl
        return AscendSFAImpl

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [128]


@dataclass
class DSACPContext:
    num_tokens: int
    num_tokens_pad: int
    local_start: int
    local_end: int
    local_end_with_pad: int
    slot_mapping_cp: torch.Tensor
    actual_seq_lengths_query: torch.Tensor
    actual_seq_lengths_key: torch.Tensor


@dataclass
class AscendSFAMetadata:
    """Metadata for MLACommon.

    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|
    num_actual_tokens: int  # Number of tokens excluding padding.
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    cum_query_lens: torch.Tensor
    block_table: torch.Tensor
    sin: torch.Tensor
    cos: torch.Tensor

    # For logging.
    num_input_tokens: int = 0  # Number of tokens including padding.
    query_start_loc_cpu: Any = None
    # The dimension of the attention heads
    head_dim: int | None = None
    attn_mask: torch.Tensor = None
    # chunked prefill by default if no attn_states passed
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill
    dsa_cp_context: DSACPContext | None = None
    # DSA two-group mode: the indexer KV group's own block table / slot mapping.
    # None in single-group mode (indexer shares the latent's block ids).
    indexer_block_table: torch.Tensor | None = None
    indexer_slot_mapping: torch.Tensor | None = None
    indexer_c8_block_table: torch.Tensor | None = None
    indexer_c8_slot_mapping: torch.Tensor | None = None
    reshape_cache_event: torch.npu.Event = None
    sfa_cp_metadata: AscendPCPMetadata | None = None
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0

    # DSA latent offload (GLM5.1): request ids and prompt lengths per request, used to
    # key LMCache and to split the indexer top-k into prefill (LMCache) vs decode
    # (resident) sources. None unless latent offload is enabled.
    # HW-VERIFY: confirm the source — req_ids/prompt_lens live on the runner's
    # input_batch, not on CommonAttentionMetadata; the runner may need to thread them
    # in (see sparse_offload/INTEGRATION.md section B).
    req_ids: list[str] | None = None
    resident_state_indices: torch.Tensor | None = None
    resident_state_generations: torch.Tensor | None = None
    resident_state_indices_cpu: Any = None
    resident_state_generations_cpu: Any = None
    prompt_lens: torch.Tensor | None = None
    decode_req_indices: torch.Tensor | None = None
    decode_req_indices_cpu: Any = None
    decode_valid_row_indices: torch.Tensor | None = None
    decode_valid_rows_all: bool = False
    decode_req_indices_compact: torch.Tensor | None = None
    decode_req_indices_compact_cpu: Any = None
    decode_request_ids_compact: list[str] | None = None
    decode_row_offsets: torch.Tensor | None = None
    decode_current_positions_cpu: Any = None
    split_boundary: torch.Tensor | None = None
    decode_split_boundary_cpu: Any = None
    decode_split_boundary_cpu_tensor: torch.Tensor | None = None
    decode_split_boundary: torch.Tensor | None = None
    decode_scratch_base: torch.Tensor | None = None
    decode_scratch_base_compact: torch.Tensor | None = None
    decode_scratch_base_cpu: Any = None
    decode_scratch_capacity: int | None = None
    decode_target_slot_mapping: torch.Tensor | None = None
    decode_selected_tokens: torch.Tensor | None = None
    decode_selected_counts: torch.Tensor | None = None
    decode_union_mapping_workspace: torch.Tensor | None = None
    decode_shard_packed_workspace: torch.Tensor | None = None
    decode_shard_mapping_workspace: torch.Tensor | None = None
    decode_shard_counts_workspace: torch.Tensor | None = None
    need_sparse_lmcache_payload: bool = False
    staged_sfa_payload_validated: bool = False
    prompt_lens_cpu_rows: Any = None
    decode_remap_boundary: torch.Tensor | None = None
    decode_remap_boundary_ready: bool = False
    decode_remap_boundary_buffer: SFARemapBoundaryBuffer | None = None
    sfa_dcp: DcpSFABatch | None = None
    block_size: int = 128
    selected_kv: Any = None


M = TypeVar("M", bound=AscendSFAMetadata)


class AscendSFAMetadataBuilder(MLACommonMetadataBuilder[AscendSFAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    dsa_cp_decoder: bool = False

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendSFAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls if metadata_cls is not None else AscendSFAMetadata,
            supports_dcp_with_varlen,
        )

        self.block_size = vllm_config.cache_config.block_size
        self.max_blocks = (vllm_config.model_config.max_model_len + self.block_size - 1) // self.block_size
        self._layerwise_prefill_p_node = bool(
            vllm_config.kv_transfer_config is not None
            and vllm_config.kv_transfer_config.is_kv_producer
            and envs.VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE
        )
        self._mixed_indexer_metadata = None
        ascend_config = get_ascend_config()
        if getattr(ascend_config, "indexer_c8_shared_block_factor", 1) == 2 and (
            getattr(ascend_config, "indexer_hbm_block_map", None) is None
            or any(ascend_config.indexer_c8_layer_mask(layer_names))
        ):
            # A BF16-only draft/consumer builder never uses physical C8 metadata.
            block_map = getattr(ascend_config, "indexer_hbm_block_map", None)
            blocks_per_bundle = 18 if block_map is not None or self._layerwise_prefill_p_node else 9
            self._mixed_indexer_metadata = MixedIndexerMetadata(
                vllm_config.scheduler_config.max_num_seqs + 1,
                (self.max_blocks + blocks_per_bundle - 1) // blocks_per_bundle * blocks_per_bundle,
                vllm_config.scheduler_config.max_num_batched_tokens,
                device,
                block_map=block_map,
            )

        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            self.decode_threshold += spec_token_num
            assert self.decode_threshold <= 16, (
                f"decode_threshold exceeded \
                npu_fused_infer_attention_score TND layout's limit of 16, \
                got {self.decode_threshold}"
            )
        self.reorder_batch_threshold = self.decode_threshold
        self.attn_mask_builder = AttentionMaskBuilder(self.device)
        self.rope_dim = self.model_config.hf_text_config.qk_rope_head_dim
        self.enable_dsa_cp = enable_dsa_cp()
        self.dsa_cp_decoder = enable_dsa_cp_decoder()
        # P banks contain the complete prefix of the current layer. A short
        # prefill tail (or P-side MTP) can have decode-shaped metadata, but must
        # never acquire the D-node compact-scratch ownership/remapping policy.
        self.dsa_shrink_latent = (
            int(envs.VLLM_ASCEND_DSA_SHRINK_LATENT)
            if envs.VLLM_ASCEND_DSA_UNBUNDLE and not self._layerwise_prefill_p_node
            else 0
        )
        if self.dsa_shrink_latent and self.decode_threshold > 2:
            raise ValueError(
                "staged sparse-index preparation only supports MTP=1 or "
                f"MTP=2; got MTP={self.decode_threshold}"
            )
        hf_config = self.model_config.hf_config
        hf_text_config = self.model_config.hf_text_config
        self.index_topk = int(
            getattr(
                hf_text_config or hf_config,
                "topk_tokens",
                getattr(hf_text_config or hf_config, "index_topk", 2048),
            )
        )
        if self.dsa_shrink_latent and self.index_topk % self.block_size:
            raise ValueError(
                "DSA index_topk must be an integer multiple of block_size: "
                f"index_topk={self.index_topk}, block_size={self.block_size}. "
                "Configure index_topk to N * block_size."
            )
        self._dsa_target_position_offsets = (
            torch.arange(self.index_topk, dtype=torch.long, device=device) if self.dsa_shrink_latent else None
        )

        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.scratch_capacity = self.decode_threshold * self.index_topk
        if self.dsa_shrink_latent:
            max_num_rows = vllm_config.scheduler_config.max_num_batched_tokens
            if not isinstance(max_num_rows, int) or max_num_rows <= 0:
                raise ValueError(
                    "DSA sparse metadata requires a positive integer "
                    "max_num_batched_tokens, got "
                    f"{max_num_rows!r}. Configure scheduler "
                    "max_num_batched_tokens before initializing attention."
                )
            if not isinstance(max_num_reqs, int) or max_num_reqs <= 0:
                raise ValueError(f"DSA sparse metadata requires a positive integer max_num_seqs, got {max_num_reqs!r}.")
            self._dsa_max_num_rows = max_num_rows
            self._dsa_max_num_reqs = max_num_reqs

            # Builder-owned backing storage. Metadata instances expose only
            # active-prefix views, while storage addresses remain stable across
            # scheduler steps for a later staged-graph merge.
            self._dsa_prompt_lens_cpu = np.empty(
                max_num_rows,
                dtype=np.int32,
            )
            self._dsa_split_boundary_cpu = np.empty(max_num_rows, dtype=np.int32)
            self._dsa_req_indices_cpu = np.empty(max_num_rows, dtype=np.int32)
            self._dsa_row_offsets_cpu = np.empty(max_num_rows, dtype=np.int32)
            self._dsa_current_positions_cpu = np.empty(max_num_rows, dtype=np.int64)
            self._dsa_valid_row_indices_cpu = np.empty(max_num_rows, dtype=np.int32)
            self._dsa_compact_req_indices_cpu = np.empty(max_num_rows, dtype=np.int32)
            self._dsa_prompt_lens_cpu_tensor = torch.from_numpy(
                self._dsa_prompt_lens_cpu
            )
            self._dsa_split_boundary_cpu_tensor = torch.from_numpy(self._dsa_split_boundary_cpu)
            self._dsa_req_indices_cpu_tensor = torch.from_numpy(self._dsa_req_indices_cpu)
            self._dsa_row_offsets_cpu_tensor = torch.from_numpy(self._dsa_row_offsets_cpu)
            self._dsa_valid_row_indices_cpu_tensor = torch.from_numpy(
                self._dsa_valid_row_indices_cpu
            )
            self._dsa_compact_req_indices_cpu_tensor = torch.from_numpy(
                self._dsa_compact_req_indices_cpu
            )
            self._dsa_prompt_lens = torch.empty(
                max_num_rows,
                dtype=torch.int32,
                device=device,
            )
            self._dsa_split_boundary = torch.empty(max_num_rows, dtype=torch.int32, device=device)
            self._dsa_req_indices = torch.empty(max_num_rows, dtype=torch.int32, device=device)
            self._dsa_row_offsets = torch.empty(max_num_rows, dtype=torch.int32, device=device)
            self._dsa_selected_tokens = torch.empty(
                (max_num_reqs, self.scratch_capacity),
                dtype=torch.int32,
                device=device,
            )
            # One 64-byte row per request prevents different AIVs from
            # updating counts in the same cacheline.
            self._dsa_selected_counts = torch.empty((max_num_reqs, 16), dtype=torch.int32, device=device)
            self._dsa_target_slots = torch.empty(
                (max_num_reqs, self.scratch_capacity),
                dtype=torch.long,
                device=device,
            )
            self._dsa_union_mapping = torch.empty(
                (max_num_reqs, self.scratch_capacity),
                dtype=torch.int32,
                device=device,
            )
            self._dsa_shard_packed = torch.empty(
                (max_num_reqs, 2, self.scratch_capacity),
                dtype=torch.int32,
                device=device,
            )
            self._dsa_shard_mapping = torch.empty_like(
                self._dsa_shard_packed
            )
            self._dsa_shard_counts = torch.empty(
                (max_num_reqs, 2, 16),
                dtype=torch.int32,
                device=device,
            )
            fixed_query_starts = np.arange(
                max_num_reqs + 1,
                dtype=np.int32,
            )
            self._dsa_fixed_query_starts_cpu = np.stack(
                (
                    fixed_query_starts,
                    fixed_query_starts * 2,
                )
            )
        else:
            self._dsa_max_num_rows = 0
            self._dsa_max_num_reqs = 0
            self._dsa_prompt_lens_cpu = None
            self._dsa_split_boundary_cpu = None
            self._dsa_req_indices_cpu = None
            self._dsa_row_offsets_cpu = None
            self._dsa_current_positions_cpu = None
            self._dsa_valid_row_indices_cpu = None
            self._dsa_compact_req_indices_cpu = None
            self._dsa_prompt_lens_cpu_tensor = None
            self._dsa_split_boundary_cpu_tensor = None
            self._dsa_req_indices_cpu_tensor = None
            self._dsa_row_offsets_cpu_tensor = None
            self._dsa_valid_row_indices_cpu_tensor = None
            self._dsa_compact_req_indices_cpu_tensor = None
            self._dsa_prompt_lens = None
            self._dsa_split_boundary = None
            self._dsa_req_indices = None
            self._dsa_row_offsets = None
            self._dsa_selected_tokens = None
            self._dsa_selected_counts = None
            self._dsa_target_slots = None
            self._dsa_union_mapping = None
            self._dsa_shard_packed = None
            self._dsa_shard_mapping = None
            self._dsa_shard_counts = None
            self._dsa_fixed_query_starts_cpu = None
        self._dsa_fixed_layout_signature = None
        self._dsa_general_layout_signature = None
        self._dsa_general_decode_rows = 0
        self.actual_seq_lengths_query = torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device)
        self.actual_seq_lengths_key = torch.empty_like(self.actual_seq_lengths_query)
        self._dsa_cp_seq_lens_cpu_ring: torch.Tensor | None = None
        self._dsa_cp_seq_lens_events: list[Any | None] = [None] * 4
        self._dsa_cp_seq_lens_slot: int = 0
        if self.enable_dsa_cp:
            self._ensure_dsa_cp_seq_lens_ring(max_num_reqs + 1)
        self._full_graph_tables = None
        # Staged SHRINK_LATENT=2 graph input. The address must survive metadata
        # rebuilds across decode steps, so keep one builder-owned device buffer
        # and overwrite only its contents before Graph A replay.
        self.decode_remap_boundary = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.decode_remap_boundary_buffer = SFARemapBoundaryBuffer(self.decode_remap_boundary)
        self.decode_valid_row_indices = torch.empty_like(self.decode_remap_boundary)
        self.decode_req_indices_compact = torch.empty_like(
            self.decode_remap_boundary
        )
        self.decode_scratch_base = torch.empty_like(self.decode_remap_boundary)

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        return ascend_chunked_prefill_workspace_size(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendSFAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.UNIFORM_BATCH

    def _ensure_dsa_cp_seq_lens_ring(self, min_cols: int) -> torch.Tensor:
        ring = getattr(self, "_dsa_cp_seq_lens_cpu_ring", None)
        if ring is not None and ring.shape[2] >= min_cols:
            return ring
        events = getattr(self, "_dsa_cp_seq_lens_events", None)
        if events is None:
            events = [None] * 4
            self._dsa_cp_seq_lens_events = events
            self._dsa_cp_seq_lens_slot = 0
        else:
            for idx, ev in enumerate(events):
                if ev is not None:
                    ev.synchronize()
                    events[idx] = None
        cols = max(min_cols, 1)
        use_pin = self.actual_seq_lengths_query.device.type != "cpu" and is_pin_memory_available()
        if use_pin:
            try:
                ring = torch.empty((4, 2, cols), dtype=torch.int32, pin_memory=True)
            except RuntimeError:
                ring = torch.empty((4, 2, cols), dtype=torch.int32)
        else:
            ring = torch.empty((4, 2, cols), dtype=torch.int32)
        self._dsa_cp_seq_lens_cpu_ring = ring
        return ring

    def reorder_batch(self, input_batch: "NPUInputBatch", scheduler_output: "SchedulerOutput") -> bool:
        # No need to reorder for Ascend SFA
        return False

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendSFAMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        num_input_tokens = common_attn_metadata.num_input_tokens
        if self.dsa_shrink_latent:
            if num_input_tokens > self._dsa_max_num_rows:
                raise RuntimeError(
                    "DSA sparse row metadata capacity exceeded: "
                    f"num_input_tokens={num_input_tokens}, "
                    f"max_num_batched_tokens={self._dsa_max_num_rows}. "
                    "Increase scheduler max_num_batched_tokens."
                )
            if num_reqs > self._dsa_max_num_reqs:
                raise RuntimeError(
                    "DSA sparse request metadata capacity exceeded: "
                    f"num_reqs={num_reqs}, "
                    f"max_num_seqs={self._dsa_max_num_reqs}. "
                    "Increase scheduler max_num_seqs."
                )

        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        slot_mapping = common_attn_metadata.slot_mapping[:num_input_tokens]
        input_positions = common_attn_metadata.positions[:num_input_tokens].long()

        # DSA two-group mode: mirror the indexer group's table/slots (same
        # slicing as the latent's) so the impl can address the indexer cache.
        indexer_block_table = None
        indexer_slot_mapping = None
        indexer_c8_block_table = indexer_c8_slot_mapping = None
        if common_attn_metadata.indexer_block_table_tensor is not None:
            indexer_block_table = common_attn_metadata.indexer_block_table_tensor[:num_reqs]
            indexer_slot_mapping = common_attn_metadata.indexer_slot_mapping[:num_input_tokens]

        # DSA shrink-latent: expand per-request prompt lengths to per-row cache
        # boundaries for sparse-index preparation. Decode rows start at the
        # prompt length by default;
        # decode-window mode later replaces those rows with current_window_start.
        # Prefill and padding rows get 0 and stay untouched by the remap.
        prompt_lens_rows = None
        decode_req_indices_rows = None
        decode_valid_row_indices = None
        decode_valid_rows_all = False
        decode_req_indices_compact = None
        decode_req_indices_compact_cpu = None
        decode_request_ids_compact = None
        row_offsets_rows = None
        decode_scratch_base_rows = None
        decode_scratch_base_compact = None
        decode_scratch_capacity = self.scratch_capacity
        decode_target_slot_mapping = None
        decode_selected_tokens = None
        decode_selected_counts = None
        decode_union_mapping_workspace = None
        decode_shard_packed_workspace = None
        decode_shard_mapping_workspace = None
        decode_shard_counts_workspace = None
        need_sparse_lmcache_payload = False
        num_decode_rows = 0
        decode_req_indices_cpu = None
        split_boundary_cpu = None
        split_boundary_cpu_tensor = None
        split_boundary_rows = None
        current_positions = None
        plens_cpu = common_attn_metadata.prompt_lens_cpu if self.dsa_shrink_latent else None
        if plens_cpu is not None:
            assert self._dsa_prompt_lens_cpu is not None
            assert self._dsa_split_boundary_cpu is not None
            assert self._dsa_req_indices_cpu is not None
            assert self._dsa_row_offsets_cpu is not None
            assert self._dsa_current_positions_cpu is not None
            assert self._dsa_valid_row_indices_cpu is not None
            assert self._dsa_compact_req_indices_cpu is not None
            assert self._dsa_prompt_lens_cpu_tensor is not None
            assert self._dsa_split_boundary_cpu_tensor is not None
            assert self._dsa_req_indices_cpu_tensor is not None
            assert self._dsa_row_offsets_cpu_tensor is not None
            assert self._dsa_valid_row_indices_cpu_tensor is not None
            assert self._dsa_compact_req_indices_cpu_tensor is not None
            assert self._dsa_prompt_lens is not None
            assert self._dsa_split_boundary is not None
            assert self._dsa_req_indices is not None
            assert self._dsa_row_offsets is not None

            plens_cpu = np.asarray(plens_cpu, dtype=np.int32)
            rows = self._dsa_prompt_lens_cpu[:num_input_tokens]
            boundary_rows = self._dsa_split_boundary_cpu[:num_input_tokens]
            req_rows = self._dsa_req_indices_cpu[:num_input_tokens]
            row_offsets = self._dsa_row_offsets_cpu[:num_input_tokens]
            valid_rows = self._dsa_valid_row_indices_cpu[:num_input_tokens]
            compact_req_indices = self._dsa_compact_req_indices_cpu[
                :num_input_tokens
            ]
            current_positions = None
            if current_positions is not None:
                current_positions.fill(0)
            n_real = min(len(plens_cpu), num_reqs)
            computed = common_attn_metadata.num_computed_tokens_cpu[:n_real].numpy()
            cold_resumes = tuple(
                getattr(common_attn_metadata, "cold_compact_resumes", ())
            )
            if cold_resumes and len(cold_resumes) != n_real:
                raise RuntimeError(
                    "Cold-compact resume markers do not match active requests: "
                    f"markers={len(cold_resumes)}, requests={n_real}."
                )
            fixed_decode_width = 0
            if (
                common_attn_metadata.attn_state
                == AscendAttentionState.DecodeOnly
            ):
                fixed_decode_width = 1
            elif (
                common_attn_metadata.attn_state
                == AscendAttentionState.SpecDecoding
            ):
                fixed_decode_width = self.decode_threshold
            if fixed_decode_width in (1, 2):
                qsl = common_attn_metadata.query_start_loc_cpu[
                    : n_real + 1
                ].numpy()
                assert self._dsa_fixed_query_starts_cpu is not None
                fixed_query_starts = (
                    self._dsa_fixed_query_starts_cpu[
                        fixed_decode_width - 1,
                        : n_real + 1,
                    ]
                )
            else:
                qsl = None
                fixed_query_starts = None
            fixed_width_decode = (
                (not self.enable_dsa_cp or self.dsa_cp_decoder)
                and fixed_decode_width in (1, 2)
                and num_input_tokens
                == num_reqs * fixed_decode_width
                and num_actual_tokens
                == len(plens_cpu) * fixed_decode_width
                and n_real == len(plens_cpu)
                and np.array_equal(qsl, fixed_query_starts)
            )
            if fixed_width_decode:
                computed_layout = computed >= plens_cpu[:n_real]
                if cold_resumes:
                    cold_ends = getattr(common_attn_metadata.cold_compact_resumes, "computed_ends", ())
                    if cold_ends and len(cold_ends) != n_real:
                        raise RuntimeError("Cold resume frontiers do not match active requests")
                    expected_cold_ends = np.asarray(cold_ends) if cold_ends else plens_cpu[:n_real] - 1
                    resume_mask = np.asarray(cold_resumes, dtype=bool)
                    computed_layout[resume_mask] = (
                        computed[resume_mask]
                        == expected_cold_ends[resume_mask]
                    )
                fixed_width_decode = np.all(computed_layout)
            general_signature = None
            if (
                not fixed_width_decode and (not self.enable_dsa_cp or self.dsa_cp_decoder)
                and current_positions is None and qsl is not None
                and not any(cold_resumes) and np.all(computed >= plens_cpu[:n_real])
            ):
                widths = np.diff(qsl)
                if np.all((widths >= 1) & (widths <= 2)):
                    # After the prompt, advancing positions cannot change row ownership.
                    general_signature = (
                        num_reqs, num_actual_tokens, num_input_tokens,
                        tuple(qsl), tuple(plens_cpu), tuple(common_attn_metadata.request_ids or ()),
                    )
            if fixed_width_decode:
                self._dsa_general_layout_signature = None
                num_decode_rows = num_actual_tokens
                signature = (
                    fixed_decode_width,
                    num_input_tokens,
                    tuple(common_attn_metadata.request_ids or ()),
                    tuple(map(int, plens_cpu)),
                )
                if signature != self._dsa_fixed_layout_signature:
                    rows.fill(0)
                    rows[:num_decode_rows].reshape(
                        n_real,
                        fixed_decode_width,
                    )[:] = plens_cpu[:, None]
                    boundary_rows[:] = rows
                    req_rows.fill(-1)
                    request_indices = np.arange(
                        n_real,
                        dtype=np.int32,
                    )
                    req_rows[:num_decode_rows].reshape(
                        n_real,
                        fixed_decode_width,
                    )[:] = request_indices[:, None]
                    row_offsets.fill(0)
                    row_offsets[:num_decode_rows].reshape(
                        n_real,
                        fixed_decode_width,
                    )[:] = np.arange(
                        fixed_decode_width,
                        dtype=np.int32,
                    )
                    valid_rows.fill(0)
                    valid_rows[:num_decode_rows] = np.arange(
                        num_decode_rows,
                        dtype=np.int32,
                    )
                    compact_req_indices.fill(-1)
                    compact_req_indices[:num_decode_rows].reshape(
                        n_real,
                        fixed_decode_width,
                    )[:] = request_indices[:, None]
                    self._dsa_prompt_lens[:num_input_tokens].copy_(
                        self._dsa_prompt_lens_cpu_tensor[:num_input_tokens]
                    )
                    self._dsa_split_boundary[:num_input_tokens].copy_(
                        self._dsa_split_boundary_cpu_tensor[:num_input_tokens]
                    )
                    self._dsa_req_indices[:num_input_tokens].copy_(
                        self._dsa_req_indices_cpu_tensor[:num_input_tokens]
                    )
                    self._dsa_row_offsets[:num_input_tokens].copy_(
                        self._dsa_row_offsets_cpu_tensor[:num_input_tokens]
                    )
                    self.decode_valid_row_indices[:num_decode_rows].copy_(
                        self._dsa_valid_row_indices_cpu_tensor[
                            :num_decode_rows
                        ]
                    )
                    self.decode_req_indices_compact[:num_decode_rows].copy_(
                        self._dsa_compact_req_indices_cpu_tensor[
                            :num_decode_rows
                        ]
                    )
                    self._dsa_fixed_layout_signature = signature
                if current_positions is not None:
                    current_positions[:num_decode_rows].reshape(
                        n_real,
                        fixed_decode_width,
                    )[:] = (
                        computed[:n_real, None]
                        + np.arange(
                            fixed_decode_width,
                            dtype=np.int32,
                        )
                    )
            elif general_signature is not None and general_signature == self._dsa_general_layout_signature:
                num_decode_rows = self._dsa_general_decode_rows
            else:
                self._dsa_fixed_layout_signature = None
                self._dsa_general_layout_signature = None
                rows.fill(0)
                boundary_rows.fill(0)
                req_rows.fill(-1)
                row_offsets.fill(0)
                valid_rows.fill(0)
                compact_req_indices.fill(-1)
                qsl = common_attn_metadata.query_start_loc_cpu[
                    : n_real + 1
                ].numpy()
                for r in range(n_real):
                    s, e = int(qsl[r]), int(qsl[r + 1])
                    plen = int(plens_cpu[r])
                    # DecodeOnly/SpecDecoding can recompute the last prompt
                    # token after a dense PD prefix load, without a cold-
                    # compact marker. Every scheduled query is real in these
                    # states: a negative owner would make the sparse planner
                    # zero its top-k as padding. The connector frontier still
                    # controls retrieval (zero for a fully resident prefix).
                    first_decode = s if fixed_decode_width else max(s, s + plen - int(computed[r]))
                    if cold_resumes and cold_resumes[r]:
                        cold_ends = getattr(common_attn_metadata.cold_compact_resumes, "computed_ends", ())
                        if cold_ends and len(cold_ends) != n_real:
                            raise RuntimeError("Cold resume frontiers do not match active requests")
                        expected_end = int(cold_ends[r]) if cold_ends else plen - 1
                        expected_width = (
                            self.decode_threshold
                            if common_attn_metadata.attn_state
                            == AscendAttentionState.SpecDecoding
                            else (
                                1
                                if common_attn_metadata.attn_state == AscendAttentionState.DecodeOnly
                                else common_attn_metadata.max_query_len
                            )
                        )
                        # Prompt-only recovery may have no draft token. Native
                        # prefill can also include longer history recomputation.
                        # Both require the actual restored frontier to match.
                        if (
                            not 1 <= e - s <= expected_width
                            or int(computed[r]) != expected_end
                        ):
                            raise RuntimeError(
                                "Invalid cold-compact resume layout: "
                                f"request={r}, rows={e - s}, prompt={plen}, "
                                f"computed={int(computed[r])}, "
                                f"allowed_rows=1..{expected_width}."
                            )
                        # The first row processes the pending history token;
                        # any later rows validate speculative tokens. Every one of
                        # them consumes sparse prefix KV and must participate in
                        # compact retrieval/remapping.  Treating the first row
                        # as padding leaves it reading stale scratch contents.
                        first_decode = s
                    if first_decode < e:
                        count = e - first_decode
                        rows[first_decode:e] = plen
                        boundary_rows[first_decode:e] = plen
                        req_rows[first_decode:e] = r
                        computed_start = int(computed[r]) + first_decode - s
                        for row_index in range(first_decode, e):
                            offset = row_index - first_decode
                            row_offsets[row_index] = offset
                            compact_index = num_decode_rows + offset
                            valid_rows[compact_index] = row_index
                            compact_req_indices[compact_index] = r
                            if current_positions is not None:
                                current_positions[row_index] = (
                                    computed_start + offset
                                )
                        num_decode_rows += count
                self._dsa_prompt_lens[:num_input_tokens].copy_(
                    self._dsa_prompt_lens_cpu_tensor[:num_input_tokens]
                )
                self._dsa_split_boundary[:num_input_tokens].copy_(
                    self._dsa_split_boundary_cpu_tensor[:num_input_tokens]
                )
                self._dsa_req_indices[:num_input_tokens].copy_(
                    self._dsa_req_indices_cpu_tensor[:num_input_tokens]
                )
                self._dsa_row_offsets[:num_input_tokens].copy_(
                    self._dsa_row_offsets_cpu_tensor[:num_input_tokens]
                )
                if num_decode_rows:
                    self.decode_valid_row_indices[:num_decode_rows].copy_(
                        self._dsa_valid_row_indices_cpu_tensor[
                            :num_decode_rows
                        ]
                    )
                    self.decode_req_indices_compact[:num_decode_rows].copy_(
                        self._dsa_compact_req_indices_cpu_tensor[
                            :num_decode_rows
                        ]
                    )

                self._dsa_general_decode_rows = num_decode_rows
                self._dsa_general_layout_signature = general_signature

            split_boundary_cpu = boundary_rows
            decode_req_indices_cpu = req_rows
            split_boundary_cpu_tensor = self._dsa_split_boundary_cpu_tensor[:num_input_tokens]
            split_boundary_rows = self._dsa_split_boundary[:num_input_tokens]
            prompt_lens_rows = self._dsa_prompt_lens[:num_input_tokens]
            decode_req_indices_rows = self._dsa_req_indices[:num_input_tokens]
            row_offsets_rows = self._dsa_row_offsets[:num_input_tokens]
            decode_valid_rows_all = num_decode_rows == num_input_tokens
            if num_decode_rows:
                decode_valid_row_indices = self.decode_valid_row_indices[
                    :num_decode_rows
                ]
                decode_req_indices_compact = self.decode_req_indices_compact[
                    :num_decode_rows
                ]
                decode_req_indices_compact_cpu = compact_req_indices[
                    :num_decode_rows
                ]
            need_sparse_lmcache_payload = (
                staged_sfa_connector_supports_sparse_load()
            )
            if num_decode_rows:
                assert self._dsa_target_slots is not None
                assert self._dsa_selected_tokens is not None
                assert self._dsa_selected_counts is not None
                assert self._dsa_union_mapping is not None
                assert self._dsa_shard_packed is not None
                assert self._dsa_shard_mapping is not None
                assert self._dsa_shard_counts is not None
                req_ids = common_attn_metadata.request_ids
                if req_ids is not None:
                    decode_request_ids_compact = list(req_ids[:num_reqs])
                # This ordered-unique list is also the fused kernel's ownership
                # map: one AIV owns each complete source row.
                decode_target_slot_mapping = self._dsa_target_slots[:num_reqs]
                decode_selected_tokens = self._dsa_selected_tokens[:num_reqs]
                decode_selected_counts = self._dsa_selected_counts[:num_reqs]
                decode_union_mapping_workspace = self._dsa_union_mapping[
                    :num_reqs
                ]
                decode_shard_packed_workspace = self._dsa_shard_packed[
                    :num_reqs
                ]
                decode_shard_mapping_workspace = self._dsa_shard_mapping[
                    :num_reqs
                ]
                decode_shard_counts_workspace = self._dsa_shard_counts[
                    :num_reqs
                ]

        cum_query_lens = common_attn_metadata.query_start_loc[1 : num_reqs + 1]
        seq_lens = common_attn_metadata.seq_lens[:num_reqs]
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu[:num_reqs]

        if getattr(common_attn_metadata, "sfa_full_graph", False):
            # One additional attention-only sequence owns trailing padding.
            # Real query lengths must stay unchanged for causal Q1/Q2 attention.
            if self._full_graph_tables is None:
                self._full_graph_tables = FullGraphAttentionBuffers(
                    self._dsa_max_num_reqs, block_table, indexer_block_table, cum_query_lens, seq_lens
                )
            block_table, indexer_block_table, cum_query_lens, seq_lens, seq_lens_cpu = self._full_graph_tables.update(
                block_table, indexer_block_table, cum_query_lens, seq_lens, seq_lens_cpu, num_input_tokens
            )

        # Full-graph attention adds a zero-KV padding sequence. Map the final
        # table so its physical C8 view has the same row count and stable layout.
        if indexer_block_table is not None and self._mixed_indexer_metadata is not None:
            indexer_c8_block_table, indexer_c8_slot_mapping = self._mixed_indexer_metadata.update(
                indexer_block_table, indexer_slot_mapping
            )
            if self._layerwise_prefill_p_node:
                indexer_c8_block_table = indexer_c8_block_table.clone()
                indexer_c8_slot_mapping = indexer_c8_slot_mapping.clone()

        cos, sin = get_cos_and_sin_mla(input_positions, True)

        dsa_cp_context = None
        dsa_cp_rebind_cache = None
        if self.enable_dsa_cp:
            raw_slot_mapping = slot_mapping
            global_tp_size = get_tp_group().world_size
            num_tokens = num_input_tokens
            num_tokens_pad = _round_up(num_tokens, global_tp_size)
            num_tokens_per_device = num_tokens_pad // global_tp_size
            local_start = get_tp_group().rank_in_group * num_tokens_per_device
            local_end_with_pad = local_start + num_tokens_per_device
            local_end = min(local_end_with_pad, num_actual_tokens)

            assert cos.shape == sin.shape, f"cos.shape must be equal to sin.shape, got {cos.shape} and {sin.shape}"
            if not self.dsa_cp_decoder:
                cos = cp_slice(cos[:num_tokens], get_tp_group().rank_in_group, global_tp_size)
                sin = cp_slice(sin[:num_tokens], get_tp_group().rank_in_group, global_tp_size)
                if num_tokens_pad > slot_mapping.shape[0]:
                    slot_mapping = nn.functional.pad(
                        slot_mapping, (0, num_tokens_pad - slot_mapping.shape[0]), value=-1
                    )
                else:
                    slot_mapping = slot_mapping[:num_tokens_pad]
                slot_mapping_cp = slot_mapping[local_start:local_end_with_pad]
                assert cos.shape[0] == num_tokens_per_device
            else:
                slot_mapping_cp = cp_slice(slot_mapping[:num_tokens], get_tp_group().rank_in_group, global_tp_size, -1)
            assert slot_mapping_cp.shape[0] == num_tokens_per_device

            num_segs = int(cum_query_lens.shape[0])
            if self.actual_seq_lengths_query.shape[0] < num_segs:
                self.actual_seq_lengths_query = torch.zeros(
                    num_segs, dtype=torch.int32, device=self.actual_seq_lengths_query.device
                )
                self.actual_seq_lengths_key = torch.empty_like(self.actual_seq_lengths_query)
            actual_seq_lengths_query = self.actual_seq_lengths_query[:num_segs]
            actual_seq_lengths_key = self.actual_seq_lengths_key[:num_segs]

            ensure_ring = getattr(self, "_ensure_dsa_cp_seq_lens_ring", None)
            use_host_ring = (
                not self.dsa_cp_decoder
                and not getattr(common_attn_metadata, "sfa_full_graph", False)
                and callable(ensure_ring)
            )
            q_ends_cpu: list[int] | None = None
            s_lens_cpu: list[int] | None = None
            if use_host_ring:
                spec_cfg = getattr(self, "speculative_config", None)
                uses_draft_fn = getattr(spec_cfg, "uses_draft_model", None)
                cpu_mirror_safe = spec_cfg is None or (
                    getattr(spec_cfg, "method", None)
                    in (None, "mtp", "deepseek_mtp", "eagle", "eagle3", "ngram", "medusa", "suffix")
                    and not (callable(uses_draft_fn) and uses_draft_fn() is True)
                    and getattr(spec_cfg, "num_speculative_tokens", 1) == 1
                    and getattr(spec_cfg, "parallel_drafting", False) is not True
                    and getattr(spec_cfg, "needs_extra_input_slots", False) is not True
                )
                qsl_cpu_raw = common_attn_metadata.query_start_loc_cpu if cpu_mirror_safe else None
                if qsl_cpu_raw is not None and seq_lens_cpu is not None:
                    q_ends_slice = qsl_cpu_raw[1 : num_reqs + 1]
                    q_ends_cpu = (
                        [int(x) for x in q_ends_slice.tolist()]
                        if hasattr(q_ends_slice, "tolist")
                        else [int(x) for x in q_ends_slice]
                    )
                    s_lens_cpu = (
                        [int(x) for x in seq_lens_cpu.tolist()]
                        if hasattr(seq_lens_cpu, "tolist")
                        else [int(x) for x in seq_lens_cpu]
                    )

            if (
                q_ends_cpu is not None
                and s_lens_cpu is not None
                and len(q_ends_cpu) >= num_segs
                and len(s_lens_cpu) >= num_segs
            ):
                q_local_list: list[int] = []
                k_local_list: list[int] = []
                last_token = 0
                cum = 0
                for i in range(num_segs):
                    global_start = last_token
                    global_end = q_ends_cpu[i]
                    last_token = global_end
                    req_local_start = max(global_start, local_start)
                    req_local_end = min(global_end, local_end_with_pad)
                    num_local_tokens = req_local_end - req_local_start
                    if num_local_tokens > 0:
                        cum += num_local_tokens
                        q_local_list.append(cum)
                        k_local_list.append(
                            s_lens_cpu[i] - (global_end - req_local_end) if s_lens_cpu[i] != 0 else 0
                        )
                    else:
                        q_local_list.append(cum)
                        k_local_list.append(0)
                if num_segs > 0:
                    ring = ensure_ring(num_segs)
                    slot = self._dsa_cp_seq_lens_slot
                    self._dsa_cp_seq_lens_slot = (slot + 1) & 3
                    prev_ev = self._dsa_cp_seq_lens_events[slot]
                    if prev_ev is not None and not prev_ev.query():
                        prev_ev.synchronize()
                    host_pair = ring[slot]
                    host_np = host_pair.numpy()
                    host_np[0, :num_segs] = q_local_list
                    host_np[1, :num_segs] = k_local_list
                    actual_seq_lengths_query.copy_(host_pair[0, :num_segs], non_blocking=True)
                    actual_seq_lengths_key.copy_(host_pair[1, :num_segs], non_blocking=True)
                    if actual_seq_lengths_query.device.type != "cpu":
                        ev = torch.npu.Event()
                        ev.record()
                        self._dsa_cp_seq_lens_events[slot] = ev
            else:
                cp_sequence_lengths(
                    cum_query_lens,
                    seq_lens,
                    local_start,
                    num_tokens_per_device,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                )

            dsa_cp_context = DSACPContext(
                num_tokens=num_tokens,
                num_tokens_pad=num_tokens_pad,
                local_start=local_start,
                local_end=local_end,
                local_end_with_pad=local_end_with_pad,
                slot_mapping_cp=slot_mapping_cp,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_key=actual_seq_lengths_key,
            )
            if not self.dsa_cp_decoder:
                dsa_cp_rebind_cache = {
                    (
                        raw_slot_mapping.data_ptr(),
                        raw_slot_mapping.shape,
                        raw_slot_mapping.stride(),
                        raw_slot_mapping.dtype,
                        raw_slot_mapping.device,
                    ): (raw_slot_mapping, slot_mapping, dsa_cp_context)
                }

        built_metadata = self.metadata_cls(  # type: ignore
            num_input_tokens=common_attn_metadata.num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            cum_query_lens=cum_query_lens,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            query_start_loc_cpu=(
                common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
                if common_attn_metadata.query_start_loc_cpu is not None
                else None
            ),
            slot_mapping=slot_mapping,
            head_dim=self.model_config.get_head_size(),
            attn_mask=self.attn_mask_builder.get_attention_mask(self.model_config),
            attn_state=common_attn_metadata.attn_state,
            block_table=block_table,
            sin=sin[:num_input_tokens],
            cos=cos[:num_input_tokens],
            dsa_cp_context=dsa_cp_context,
            indexer_block_table=indexer_block_table,
            indexer_slot_mapping=indexer_slot_mapping,
            indexer_c8_block_table=indexer_c8_block_table,
            indexer_c8_slot_mapping=indexer_c8_slot_mapping,
            sfa_dcp=getattr(common_attn_metadata, "sfa_dcp", None),
            # DSA latent offload: best-effort; getattr -> None when not threaded in yet
            # (harmless unless the feature is enabled). HW-VERIFY the real source.
            req_ids=getattr(common_attn_metadata, "request_ids", None),
            resident_state_indices=getattr(
                common_attn_metadata, "resident_state_indices", None
            ),
            resident_state_generations=getattr(
                common_attn_metadata,
                "resident_state_generations",
                None,
            ),
            resident_state_indices_cpu=getattr(
                common_attn_metadata,
                "resident_state_indices_cpu",
                None,
            ),
            resident_state_generations_cpu=getattr(
                common_attn_metadata,
                "resident_state_generations_cpu",
                None,
            ),
            prompt_lens=prompt_lens_rows,
            decode_req_indices=decode_req_indices_rows,
            decode_req_indices_cpu=decode_req_indices_cpu,
            decode_valid_row_indices=decode_valid_row_indices,
            decode_valid_rows_all=decode_valid_rows_all,
            decode_req_indices_compact=decode_req_indices_compact,
            decode_req_indices_compact_cpu=decode_req_indices_compact_cpu,
            decode_request_ids_compact=decode_request_ids_compact,
            decode_row_offsets=row_offsets_rows,
            decode_current_positions_cpu=(
                current_positions if decode_req_indices_rows is not None else None
            ),
            decode_split_boundary_cpu=split_boundary_cpu,
            split_boundary=split_boundary_rows,
            decode_split_boundary_cpu_tensor=split_boundary_cpu_tensor,
            decode_scratch_base=decode_scratch_base_rows,
            decode_scratch_base_compact=decode_scratch_base_compact,
            decode_scratch_base_cpu=None,
            decode_scratch_capacity=decode_scratch_capacity,
            decode_target_slot_mapping=decode_target_slot_mapping,
            decode_selected_tokens=decode_selected_tokens,
            decode_selected_counts=decode_selected_counts,
            decode_union_mapping_workspace=decode_union_mapping_workspace,
            decode_shard_packed_workspace=decode_shard_packed_workspace,
            decode_shard_mapping_workspace=decode_shard_mapping_workspace,
            decode_shard_counts_workspace=decode_shard_counts_workspace,
            need_sparse_lmcache_payload=need_sparse_lmcache_payload,
            prompt_lens_cpu_rows=rows if plens_cpu is not None else None,
            decode_remap_boundary=self.decode_remap_boundary[:num_input_tokens],
            decode_remap_boundary_ready=False,
            decode_remap_boundary_buffer=self.decode_remap_boundary_buffer,
            num_decode_tokens=num_decode_rows,
            block_size=getattr(self, "block_size", 128),
        )
        if dsa_cp_rebind_cache is not None:
            built_metadata._dsa_cp_rebind_cache = dsa_cp_rebind_cache  # type: ignore[attr-defined]
        return built_metadata

    def rebind_layerwise_prefill_metadata(
        self,
        template: AscendSFAMetadata,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> AscendSFAMetadata | None:
        """Reuse one group's build within a single P-node prefill forward.

        RoPE, sequence lengths and masks do not depend on the rotating bank.
        Keep each layer's metadata object separate, and replace *all* bank
        views, including clearing indexer views on shared-indexer layers.
        Never cache this template across forwards. Under DSA-CP, derive and
        cache each bank's padded slot_mapping and local slot_mapping_cp slice;
        decode has mutable sparse state and uses normal build.
        """
        if (
            bool(getattr(self, "dsa_cp_decoder", False))
            or template.attn_state not in (
                AscendAttentionState.PrefillNoCache,
                AscendAttentionState.PrefillCacheHit,
                AscendAttentionState.ChunkedPrefill,
            )
            or template.num_decode_tokens
            or getattr(common_attn_metadata, "sfa_full_graph", False)
        ):
            return None
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_input_tokens
        if num_reqs != int(template.cum_query_lens.shape[0]):
            return None
        if self.enable_dsa_cp and (
            template.dsa_cp_context is None
            or num_reqs != int(template.dsa_cp_context.actual_seq_lengths_query.shape[0])
            or num_tokens != template.dsa_cp_context.num_tokens
            or common_attn_metadata.num_actual_tokens != template.num_actual_tokens
        ):
            return None
        metadata = copy(template)
        metadata.block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        raw_slots = common_attn_metadata.slot_mapping[:num_tokens]
        if self.enable_dsa_cp:
            cp_ctx = template.dsa_cp_context
            assert cp_ctx is not None
            bank_cache = getattr(template, "_dsa_cp_rebind_cache", None)
            if bank_cache is None:
                bank_cache = {}
                template._dsa_cp_rebind_cache = bank_cache  # type: ignore[attr-defined]
                metadata._dsa_cp_rebind_cache = bank_cache  # type: ignore[attr-defined]
            slot_key = (
                raw_slots.data_ptr(),
                raw_slots.shape,
                raw_slots.stride(),
                raw_slots.dtype,
                raw_slots.device,
            )
            cached_cp = bank_cache.get(slot_key)
            if cached_cp is None:
                pad_size_slot = cp_ctx.num_tokens_pad - raw_slots.shape[0]
                if pad_size_slot > 0:
                    padded_slots = nn.functional.pad(raw_slots, (0, pad_size_slot), value=-1)
                else:
                    padded_slots = raw_slots[: cp_ctx.num_tokens_pad]
                rebound_ctx = replace(
                    cp_ctx,
                    slot_mapping_cp=padded_slots[cp_ctx.local_start : cp_ctx.local_end_with_pad],
                )
                cached_cp = (raw_slots, padded_slots, rebound_ctx)
                bank_cache[slot_key] = cached_cp
            _, metadata.slot_mapping, metadata.dsa_cp_context = cached_cp
        else:
            metadata.slot_mapping = raw_slots
        metadata.indexer_block_table = None
        metadata.indexer_slot_mapping = None
        metadata.indexer_c8_block_table = None
        metadata.indexer_c8_slot_mapping = None
        if common_attn_metadata.indexer_block_table_tensor is not None:
            metadata.indexer_block_table = common_attn_metadata.indexer_block_table_tensor[:num_reqs]
            metadata.indexer_slot_mapping = common_attn_metadata.indexer_slot_mapping[:num_tokens]
            if self._mixed_indexer_metadata is not None:
                table, slots = self._mixed_indexer_metadata.update(
                    metadata.indexer_block_table, metadata.indexer_slot_mapping,
                )
                # A following layer reuses the workspace; retain this bank's views.
                metadata.indexer_c8_block_table = table.clone()
                metadata.indexer_c8_slot_mapping = slots.clone()
        return metadata

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ):
        if attn_state in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}:
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            raise NotImplementedError("Currently we only support building dummy metadata for DecodeOnly state")

        attn_metadata.attn_state = attn_state
        return attn_metadata


class AscendSFAImpl(MLAAttentionImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    kv_hit_trace = None  # Optional snapshot of this attention layer's KV access.

    # Supports forward using the all-gather o_proj weight for decode requests when Sharded CP is enabled.
    o_proj_full_pool: torch.Tensor | None = None

    # q_hadamard and k_hadamard tensor shared when dsa c8 enabled
    q_hadamard: torch.Tensor | None = None
    k_hadamard: torch.Tensor | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

        self._dcp_early_gather = envs.VLLM_ASCEND_SFA_DCP_EARLY_GATHER
        self._dcp_query_first = envs.VLLM_ASCEND_SFA_DCP_QUERY_FIRST
        self._dcp_prefetch_after_pack = envs.VLLM_ASCEND_SFA_DCP_PREFETCH_AFTER_PACK

        # MLA Args
        self.q_lora_rank = kwargs["q_lora_rank"]
        self.kv_lora_rank = kwargs["kv_lora_rank"]
        self.qk_nope_head_dim = kwargs["qk_nope_head_dim"]
        self.qk_rope_head_dim = kwargs["qk_rope_head_dim"]
        self.qk_head_dim = kwargs["qk_head_dim"]
        self.v_head_dim = kwargs["v_head_dim"]
        self.rotary_emb = kwargs["rotary_emb"]
        self.q_proj = kwargs["q_proj"] if self.q_lora_rank is None else kwargs["q_b_proj"]
        self.fused_qkv_a_proj = kwargs.get("fused_qkv_a_proj")
        self.kv_b_proj = kwargs["kv_b_proj"]
        self.o_proj = kwargs["o_proj"]
        self.indexer = kwargs["indexer"]
        self.skip_topk = bool(kwargs.get("skip_topk", False))
        self.topk_indices_buffer = kwargs.get("topk_indices_buffer")
        self.kv_a_proj_with_mqa = kwargs.get("kv_a_proj_with_mqa")
        self.kv_a_layernorm = kwargs.get("kv_a_layernorm")
        self.q_a_layernorm = kwargs.get("q_a_layernorm")
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tp_group().rank_in_group
        self.q_b_proj = kwargs["q_b_proj"]

        ascend_config = get_ascend_config()
        self.enable_shared_expert_dp = ascend_config.enable_shared_expert_dp

        # The MLAPO operator fuses the pre-processing steps on Q/K/V in MLA into a single operator
        # NOTE: it imposes a limit on the number of input tokens and conflicts with FlashComm
        self.enable_mlapo = envs.VLLM_ASCEND_ENABLE_MLAPO

        self.local_num_heads = self.num_heads
        self.vllm_config = get_current_vllm_config()
        self.block_size = self.vllm_config.cache_config.block_size
        speculative_config = self.vllm_config.speculative_config
        self.decode_threshold = 1 + (
            speculative_config.num_speculative_tokens
            if speculative_config is not None
            else 0
        )
        self.is_kv_producer = (
            self.vllm_config.kv_transfer_config is not None and self.vllm_config.kv_transfer_config.is_kv_producer
        )
        self._layerwise_prefill_p_node = bool(
            self.is_kv_producer and envs.VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE
        )
        self.layer_name = kwargs.get("layer_name")
        if self._layerwise_prefill_p_node:
            self._layerwise_prefill_mtp = bool(
                speculative_config is not None and speculative_config.method in ("mtp", "deepseek_mtp")
            )
            layer_start, layer_end = self.vllm_config.model_config.get_layers_start_end_indices(
                self.vllm_config.parallel_config
            )
            self._first_layerwise_prefill_layer_index = layer_start
            self._last_layerwise_prefill_layer_index = layer_end - 1
            self._last_layerwise_prefill_layer = (
                self.layer_name is not None
                and f".layers.{self._last_layerwise_prefill_layer_index}." in f".{self.layer_name}"
            )

        # Shared-indexer (GLM-5.2): a layer without a local Indexer must be a
        # skip_topk consumer that reads producer-written top-k indices from the
        # shared buffer. Anything else is a construction error upstream.
        self.has_indexer = self.indexer is not None
        if not self.has_indexer and not self.skip_topk:
            raise ValueError(
                "Indexer is required for DSA unless skip_topk is enabled. "
                f"Got indexer=None, skip_topk={self.skip_topk}, "
                f"layer_name={self.layer_name}."
            )
        if not self.has_indexer and self.topk_indices_buffer is None:
            raise ValueError(
                "topk_indices_buffer is required when indexer is None and "
                f"skip_topk is enabled. layer_name={self.layer_name}."
            )

        # IndexCache config: top-k indices are shared across layers when the
        # checkpoint declares shared-indexer layers (GLM-5.2 indexer_types).
        # Legacy runtime overrides keep their production behavior. Producers publish
        # their top-k into the shared buffer and consumers read it back.
        hf_config = self.vllm_config.model_config.hf_config
        hf_text_config = getattr(self.vllm_config.model_config, "hf_text_config", None)
        config_candidates = (hf_text_config, hf_config)
        self.index_cache_enabled = _has_shared_indexer_layers(config_candidates)
        self.use_index_cache = self.skip_topk or self.index_cache_enabled
        if self.index_cache_enabled:
            _log_shared_indexer_reuse_map(config_candidates)

        # indexer param
        if self.has_indexer:
            self.n_head: int = self.indexer.n_head  # 64
            self.head_dim: int = self.indexer.head_dim  # 128
            self.index_topk = int(
                getattr(
                    self.indexer,
                    "topk_tokens",
                    getattr(hf_text_config or hf_config, "index_topk", 2048),
                )
            )
            self.wq_b = self.indexer.wq_b
            self.wk = self.indexer.wk
            self.weights_proj = self.indexer.weights_proj
            self.k_norm = self.indexer.k_norm
        else:
            # Shared consumer: indexer geometry still drives sparse metadata
            # (e.g. staged graph hidden-dim checks); read it from the config.
            self.n_head = int(getattr(hf_text_config or hf_config, "index_n_heads", 0))
            self.head_dim = int(getattr(hf_text_config or hf_config, "index_head_dim", 0))
            self.index_topk = int(
                self.topk_indices_buffer.shape[-1]
                if self.topk_indices_buffer is not None
                else getattr(hf_text_config or hf_config, "index_topk", 2048)
            )
            self.wq_b = None
            self.wk = None
            self.weights_proj = None
            self.k_norm = None
        self.cp_size = 1
        self.is_rope_neox_style = True
        self.use_torch_npu_lightning_indexer = False
        if self.vllm_config.model_config.hf_config.model_type in ["glm_moe_dsa"]:
            self.is_rope_neox_style = False
            self.use_torch_npu_lightning_indexer = True

        # DSA latent offload Route-1 pragmatic (M-B): latent written to the
        # PagedLatentPool instead of the (shrunk) vLLM paged latent cache.
        self.dsa_offload_free_paged = bool(
            envs.VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD and envs.VLLM_ASCEND_DSA_OFFLOAD_FREE_PAGED
        )
        self.dsa_offload_unbundle = bool(envs.VLLM_ASCEND_DSA_UNBUNDLE)
        # Step B staging is a D-node layout (1 = compact scratch; 2 = freeing).
        # P always waits for its full-prefix bank before cache writes/reads,
        # including one-token tails and MTP. Applying shrink here would skip
        # that wait and, for kv_both, remap top-k into an unpopulated D scratch.
        self.dsa_shrink_latent = (
            int(envs.VLLM_ASCEND_DSA_SHRINK_LATENT)
            if self.dsa_offload_unbundle and not self._layerwise_prefill_p_node
            else 0
        )
        if self.dsa_shrink_latent and self.decode_threshold > 2:
            raise ValueError(
                "staged sparse-index preparation only supports MTP=1 or "
                f"MTP=2; got MTP={self.decode_threshold}"
            )
        # Select one startup-static branch so graph replay keeps fixed tensor
        # addresses and never reads an environment variable.
        # Shrink remaps are writable; shared producer indices must remain raw.
        self._indexcache_topk_staging = (
            torch.empty_like(self.topk_indices_buffer, memory_format=torch.contiguous_format)
            if self.skip_topk and self.dsa_shrink_latent and self.topk_indices_buffer is not None
            else None
        )
        self.dsa_resident_cache = bool(
            self.dsa_shrink_latent
            and envs.VLLM_ASCEND_DSA_RESIDENT_CACHE
        )
        self._sorted_resident_state: SortedResidentState | None = None
        self._sorted_resident_workspace: SortedResidentWorkspace | None = None
        self._sorted_resident_workspace_views: dict[
            int, SortedResidentWorkspace
        ] = {}
        self.dsa_resident_shards_per_row: int | None = None
        self._resident_query_membership = False
        if self.dsa_resident_cache:
            self._resident_query_membership = configure_resident_kernels()
        self.shared_resident_plan: SharedResidentPlan | None = None
        layer_index = (
            parse_layer_idx(self.layer_name)
            if envs.VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN and self.index_cache_enabled and self.layer_name
            else None
        )
        self.shared_resident_candidate = bool(
            envs.VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN
            and self.index_cache_enabled
            and layer_index is not None
            and layer_index < int((hf_text_config or hf_config).num_hidden_layers)
        )
        if not self.shared_resident_candidate:
            self.initialize_sorted_resident_cache()
        self.enable_staged_sfa_graph = staged_sfa_graph_configured(self.vllm_config)
        self._staged_sfa_graph_capture_sizes = (
            staged_sfa_graph_capture_sizes(self.vllm_config) if self.enable_staged_sfa_graph else ()
        )
        self._staged_sfa_capture_state = _StagedSFACaptureState()
        self._staged_sfa_bridge_buffers: tuple[torch.Tensor, ...] | None = None
        # dsa c8
        # Shared-consumer layers have no indexer KV to quantize, so the C8
        # indexer path only applies to producer layers.
        self.use_sparse_c8_indexer = self.has_indexer and ascend_config.indexer_c8_layer_mask([self.layer_name])[0]
        if self.use_sparse_c8_indexer:
            if not hasattr(torch.ops._C_ascend, "npu_lightning_indexer_quant"):
                raise RuntimeError("Indexer C8 requires the vLLM-Ascend quantized lightning-indexer operator")
            self.c8_k_cache_dtype = torch.int8
            self.c8_k_scale_cache_dtype = torch.float16

        # Effective in SFA when FlashComm is enabled.
        self.enable_dsa_cp = enable_dsa_cp()
        self.dsa_cp_decoder = enable_dsa_cp_decoder()

        # Enable layer sharding via DSA-CP on the P node in the PD-disaggregated setup.
        self.enable_dsa_cp_with_layer_shard = enable_dsa_cp_with_layer_shard()

        # Improves glm5 accuracy after enabling dsa-cp in scenarios with strict accuracy requirements,
        # especially for customized cases, at the cost of performance degradation due to extra communication.
        self.enable_dsa_cp_strict_accuracy = (
            self.enable_dsa_cp_with_layer_shard
            and self.vllm_config.model_config.hf_config.model_type in ["glm_moe_dsa"]
        )

        # use original TP o_proj weight in PD mix stage, and full gather
        # for o_proj weight for prefill stage.
        self.enable_dsa_cp_with_o_proj_tp = enable_dsa_cp_with_o_proj_tp()

        if self.enable_dsa_cp:
            self.local_num_heads = self.num_heads * self.tp_size
            if self.enable_dsa_cp_with_layer_shard:
                self.layer_sharding_kwargs = []
                for layer_name in get_ascend_config().layer_sharding or []:
                    if layer_name in kwargs:
                        self.layer_sharding_kwargs.append(kwargs[layer_name])
                    else:
                        logger.warning_once(
                            f"[SFAImpl init] Layer '{layer_name}' not found in kwargs for layer sharding, "
                            "skipping sharding configuration"
                        )
                register_all_layers_to_shard_weight_series(self.layer_sharding_kwargs)

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # NOTE: We currently do not support quant kv_b_proj.
        assert isinstance(self.kv_b_proj.quant_method, UnquantizedLinearMethod)
        # NOTE: Weight will be reshaped next, we need to revert and transpose it.
        kv_b_proj_weight = torch_npu.npu_format_cast(self.kv_b_proj.weight.data, ACL_FORMAT_FRACTAL_ND).T
        assert kv_b_proj_weight.shape == (
            self.kv_lora_rank,
            self.local_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        ), (
            f"{kv_b_proj_weight.shape=}, "
            f"{self.kv_lora_rank=}, "
            f"{self.local_num_heads=}, "
            f"{self.qk_nope_head_dim=}, "
            f"{self.v_head_dim=}"
        )
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.local_num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )

        W_UK, W_UV = kv_b_proj_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # NOTE: When we make a incontiguous weight contiguous, a new address will be allocated for the weight,
        # in graph + RL scenario, we only capture the graph once, and the weight address is expected to be the same
        # across iterations, so we need to copy the weight to the original address after making it contiguous.
        if not hasattr(self, "W_UV"):
            # Convert from (L, N, V) to (N, L, V)
            self.W_UV = W_UV.transpose(0, 1).contiguous()
            # Convert from (L, N, P) to (N, P, L)
            self.W_UK_T = W_UK.permute(1, 2, 0).contiguous()
        else:
            self.W_UV.copy_(W_UV.transpose(0, 1).contiguous())
            self.W_UK_T.copy_(W_UK.permute(1, 2, 0).contiguous())

        # Dispose kv_b_proj since it is replaced by W_UV and W_UK_T to save memory
        dispose_layer(self.kv_b_proj)
        if self.enable_dsa_cp:
            if self.enable_dsa_cp_with_layer_shard:
                for layer in self.layer_sharding_kwargs or []:
                    if is_hidden_layer(layer):
                        post_process_after_loading_for_shard_weight_series(layer)
            elif not self.dsa_cp_decoder:
                self._init_o_proj_tp_full_params()

        if self.enable_mlapo:
            quant_method = getattr(
                getattr(self.fused_qkv_a_proj, "quant_method", None),
                "quant_method",
                None,
            )
            reasons = []
            if self.fused_qkv_a_proj is None or not isinstance(quant_method, AscendW8A8LinearMethod):
                reasons.append(
                    "Currently mlapo only supports W8A8 quantization in SFA scenario."
                    "Some layers in your model are not quantized with W8A8,"
                    "thus mlapo is disabled for these layers."
                )
            if self.enable_dsa_cp:
                reasons.append("Currently mlapo does not support SFA with CP,thus mlapo is disabled for these layers.")
            if reasons:
                self.enable_mlapo = False
                for msg in reasons:
                    logger.warning_once(msg)
            else:
                self._process_weights_for_fused_mlapo(act_dtype)
        if not self.enable_mlapo:
            # if mlapo, W_UK_T can't trans nz
            self.W_UK_T = maybe_trans_nz(self.W_UK_T)

        if self.use_sparse_c8_indexer:
            if AscendSFAImpl.q_hadamard is None or AscendSFAImpl.q_hadamard.dtype != act_dtype:
                AscendSFAImpl.q_hadamard = torch.tensor(scipy.linalg.hadamard(128), dtype=act_dtype, device="npu") / (
                    128**0.5
                )
            if AscendSFAImpl.k_hadamard is None or AscendSFAImpl.k_hadamard.dtype != act_dtype:
                AscendSFAImpl.k_hadamard = torch.tensor(scipy.linalg.hadamard(128), dtype=act_dtype, device="npu") / (
                    128**0.5
                )
            # Bind each layer to its constants; a later model/draft initialization
            # with another dtype must not change an existing graph's operands.
            self.q_hadamard = AscendSFAImpl.q_hadamard
            self.k_hadamard = AscendSFAImpl.k_hadamard

    # Processing the input parameters for MLAPO by reordering and transposing
    # QKV(and part of Q) weight, applying RoPE-related dimension transformations,
    # and handling quantization parameters.
    def _process_weights_for_fused_mlapo(self, act_dtype: torch.dtype):
        assert self.kv_a_proj_with_mqa is None
        assert self.fused_qkv_a_proj is not None

        kv_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., self.q_lora_rank :].contiguous()
        q_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., : self.q_lora_rank].contiguous()

        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        kv_a_proj_wt = trans_rope_weight(kv_a_proj_wt, self.qk_rope_head_dim)
        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        wd_qkv = torch.cat((kv_a_proj_wt, q_a_proj_wt), dim=-1)
        wd_qkv = wd_qkv.t().contiguous()
        wd_qkv = transdata(wd_qkv, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wd_qkv = torch_npu.npu_format_cast(wd_qkv, 29)

        kv_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[self.q_lora_rank :].contiguous()
        q_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[: self.q_lora_rank].contiguous()
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_deq_scl = trans_rope_weight(kv_a_proj_deq_scl, self.qk_rope_head_dim)
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.deq_scale_qkv = torch.cat((kv_a_proj_deq_scl, q_a_proj_deq_scl), dim=-1).contiguous()

        kv_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[self.q_lora_rank :].contiguous()
        q_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[: self.q_lora_rank].contiguous()

        kv_a_proj_qt_bias = kv_a_proj_qt_bias.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_qt_bias = trans_rope_weight(kv_a_proj_qt_bias, self.qk_rope_head_dim)
        kv_a_proj_qt_bias = kv_a_proj_qt_bias.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.quant_bias_qkv = torch.cat((kv_a_proj_qt_bias, q_a_proj_qt_bias), dim=-1).contiguous()

        wu_q = self.q_proj.weight.data
        wu_q = wu_q.t().reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        wu_q = trans_rope_weight(wu_q, self.qk_rope_head_dim)
        wu_q = wu_q.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), -1)
        wu_q = transdata(wu_q, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wu_q = torch_npu.npu_format_cast(wu_q, 29)

        qb_deq_scl = self.q_proj.deq_scale.data
        qb_deq_scl = qb_deq_scl.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_deq_scl = trans_rope_weight(qb_deq_scl, self.qk_rope_head_dim)
        self.qb_deq_scl = qb_deq_scl.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        qb_qt_bias = self.q_proj.quant_bias.data
        qb_qt_bias = qb_qt_bias.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_qt_bias = trans_rope_weight(qb_qt_bias, self.qk_rope_head_dim)
        self.qb_qt_bias = qb_qt_bias.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        device = self.q_proj.weight.device
        self.gamma1 = self.q_a_layernorm.weight.data  # type: ignore[union-attr]
        self.beta1 = self.q_a_layernorm.bias.data  # type: ignore[union-attr]
        self.gamma2 = self.kv_a_layernorm.weight.data  # type: ignore[union-attr]
        self.quant_scale0 = self.fused_qkv_a_proj.input_scale.data
        self.quant_offset0 = self.fused_qkv_a_proj.input_offset.data
        self.quant_scale1 = self.q_proj.input_scale.data
        self.quant_offset1 = self.q_proj.input_offset.data
        self.ctkv_scale = torch.tensor([1], dtype=act_dtype, device=device)
        self.q_nope_scale = torch.tensor([1], dtype=act_dtype, device=device)

        # On KV consumers (decode-only) MLAPO uses the transformed weights built above;
        # the original fused_qkv_a_proj/q_proj weights and quant params are no longer
        # referenced, so drop them to save memory.
        if (
            self.vllm_config.kv_transfer_config is not None
            and self.vllm_config.kv_transfer_config.is_kv_consumer
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
        ):
            self.fused_qkv_a_proj.weight = None
            self.fused_qkv_a_proj.deq_scale = None
            self.fused_qkv_a_proj.quant_bias = None
            self.q_proj.weight = None
            self.q_proj.deq_scale = None
            self.q_proj.quant_bias = None
            torch.npu.empty_cache()

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        k_scale: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        raise NotImplementedError("forward_mha is not supported for SFA attention. Use forward() instead.")

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError("forward_mqa is not supported for SFA attention. Use forward() instead.")

    def rope_single(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, N, D = x.shape
        S = 1
        x = x.view(B, N, S, D)
        x = torch_npu.npu_interleave_rope(x, cos, sin)
        return x.view(B, N, D)

    def _init_o_proj_tp_full_params(self):
        """
        Initialize TP-mode and Full-mode parameters for o_proj weight,
        preparing for weight switching in PD mix stage.

        For PD mix stage:
        - Use original TP o_proj weight for decode phase
        - Need full-gather o_proj weight from all TP ranks for prefill phase
        """
        if AscendSFAImpl.o_proj_full_pool is None:
            sample = self.o_proj.weight
            AscendSFAImpl.o_proj_full_pool = torch.empty(
                (sample.shape[0] * self.tp_size, sample.shape[1]), dtype=sample.dtype, device=sample.device
            )

        # Save TP-mode parameters (original sharded weights)
        self.o_proj_tp_weight = self.o_proj.weight.clone().detach()
        self.o_proj_tp_aclnn_input_scale = self.o_proj.aclnn_input_scale.clone().detach()
        self.o_proj_tp_aclnn_input_scale_reciprocal = self.o_proj.aclnn_input_scale_reciprocal.clone().detach()
        self.o_proj_tp_aclnn_input_offset = self.o_proj.aclnn_input_offset.clone().detach()

        # Initially switch to TP mode for graph capture
        self.o_proj.weight.set_(self.o_proj_tp_weight)
        self.o_proj.aclnn_input_scale.set_(self.o_proj_tp_aclnn_input_scale)
        self.o_proj.aclnn_input_scale_reciprocal.set_(self.o_proj_tp_aclnn_input_scale_reciprocal)
        self.o_proj.aclnn_input_offset.set_(self.o_proj_tp_aclnn_input_offset)

        # Precompute Full-mode quantization parameters by repeating TP parameters across all TP ranks
        self.o_proj_full_aclnn_input_scale = self.o_proj.aclnn_input_scale.repeat(self.tp_size)
        self.o_proj_full_aclnn_input_scale_reciprocal = self.o_proj.aclnn_input_scale_reciprocal.repeat(self.tp_size)
        self.o_proj_full_aclnn_input_offset = self.o_proj.aclnn_input_offset.repeat(self.tp_size)

    def _handle_o_proj_weight_switch_and_forward(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
        o_proj_full_handle: torch.distributed.Work | None,
        should_shard_weight: bool,
    ) -> tuple[torch.Tensor, bool]:
        """
        Handle o_proj weight switching between TP-mode and Full-mode, and execute forward computation.
        """
        # Gather o_proj weight from all TP ranks for Full-mode computation
        if should_shard_weight:
            # Wait for the completion of o_proj weight all-gather operation
            if o_proj_full_handle is not None:
                o_proj_full_handle.wait()

            # Switch o_proj to Full-mode (gathered weight from all TP ranks)
            self.o_proj.weight.set_(AscendSFAImpl.o_proj_full_pool)
            self.o_proj.aclnn_input_scale.set_(self.o_proj_full_aclnn_input_scale)
            self.o_proj.aclnn_input_scale_reciprocal.set_(self.o_proj_full_aclnn_input_scale_reciprocal)
            self.o_proj.aclnn_input_offset.set_(self.o_proj_full_aclnn_input_offset)

            # Apply quantization method and execute forward computation
            output[...] = self.o_proj.quant_method.quant_method.apply(self.o_proj, attn_output)

            # Switch o_proj back to TP-mode for subsequent decode operations
            self.o_proj.weight.set_(self.o_proj_tp_weight)
            self.o_proj.aclnn_input_scale.set_(self.o_proj_tp_aclnn_input_scale)
            self.o_proj.aclnn_input_scale_reciprocal.set_(self.o_proj_tp_aclnn_input_scale_reciprocal)
            self.o_proj.aclnn_input_offset.set_(self.o_proj_tp_aclnn_input_offset)

            return output, False
        else:
            # For decode scenario: perform all-to-all communication on o_proj input activations
            # Reshape for all-to-all: [batch * seq, tp_size, head_dim] -> [tp_size, batch * seq, head_dim]
            send = (
                attn_output.view(-1, self.tp_size, self.num_heads * self.v_head_dim)
                .permute(1, 0, 2)
                .reshape(-1, self.num_heads * self.v_head_dim)
            )

            attn_output = torch.empty_like(send)
            torch.distributed.all_to_all_single(attn_output, send, group=get_tp_group().device_group)

            return attn_output, True

    def _get_indexcache_topk_indices(self, num_tokens: int) -> torch.Tensor:
        """Read the current batch's top-k from the producer-written buffer."""
        if self.topk_indices_buffer is None:
            raise RuntimeError(
                "IndexCache requires topk_indices_buffer when skip_topk is "
                f"enabled. layer_name={self.layer_name}."
            )
        group = getattr(self, "shared_resident_plan", None)
        if group is not None and group.active:
            topk_indices = self.topk_indices_buffer[:num_tokens]
        elif self._indexcache_topk_staging is not None:
            topk_indices = self._indexcache_topk_staging[:num_tokens]
            topk_indices.copy_(self.topk_indices_buffer[:num_tokens])
        else:
            topk_indices = self.topk_indices_buffer[:num_tokens]
        if topk_indices.dim() == 2:
            topk_indices = topk_indices.unsqueeze(1)
        return topk_indices

    def _cp_query_rows(self, tokens: int) -> int:
        return (tokens + self.tp_size - 1) // self.tp_size if self.dsa_cp_decoder else tokens

    def _cp_local(self, tensor: torch.Tensor, value=0) -> torch.Tensor:
        return cp_slice(tensor, self.tp_rank, self.tp_size, value)

    def _cp_global_topk(self, topk: torch.Tensor, tokens: int) -> torch.Tensor:
        # Keep the existing global request union and shared-consumer contract.
        return get_tp_group().all_gather(topk.contiguous(), dim=0)[:tokens]

    def _update_indexcache_topk_indices(self, topk_indices: torch.Tensor) -> None:
        """Publish this producer layer's top-k into the shared buffer.

        Called on the indexer path (eager or captured graph A) so downstream
        shared-consumer layers in the same batch read fresh indices from one
        stable buffer address.
        """
        if self.topk_indices_buffer is None:
            return
        num_tokens = topk_indices.shape[0]
        topk_tokens = topk_indices.shape[-1]
        topk_indices_to_cache = topk_indices
        topk_indices_buffer = self.topk_indices_buffer[:num_tokens, :topk_tokens]
        if topk_indices_to_cache.dim() == 3 and topk_indices_buffer.dim() == 2:
            assert topk_indices_to_cache.shape[1] == 1
            topk_indices_to_cache = topk_indices_to_cache.squeeze(1)
        topk_indices_buffer.copy_(topk_indices_to_cache)

    def exec_kv(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: M,
        ):
        B = kv_no_split.shape[0]
        N = self.num_kv_heads
        S = 1
        # npu_kv_rmsnorm_rope_cache needs [B, N, S, D]
        kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
        cache_mode = "PA"

        if self.enable_dsa_cp:
            _, _, k_pe, k_nope = torch_npu.npu_kv_rmsnorm_rope_cache(
                kv_no_split,
                self.kv_a_layernorm.weight,  # type: ignore[union-attr]
                cos,
                sin,
                slots.to(torch.int64),
                kv_cache[1],
                kv_cache[0],
                epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
                cache_mode=cache_mode,
                is_output_kv=True,
            )
            return k_pe, k_nope
        else:
            # is_output_kv=True returns the freshly-computed latent (k_pe, k_nope) in
            # addition to caching it, so the DSA-offload forward can store/gather it
            # without a paged read-back. The op still caches to kv_cache[0]/[1] here;
            # suppressing that paged write is Stage2-B step 10b. Returning the latent is
            # harmless to the non-offload path (it ignores the returns).
            _, _, k_pe, k_nope = torch_npu.npu_kv_rmsnorm_rope_cache(
                kv_no_split,
                self.kv_a_layernorm.weight,  # type: ignore[union-attr]
                cos,
                sin,
                slots.to(torch.int64),
                kv_cache[1],
                kv_cache[0],
                epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
                cache_mode=cache_mode,
                is_output_kv=True,
            )
            return k_pe, k_nope

    # Return `ql_nope`, `q_pe`
    def _q_proj_and_k_up_proj(self, x):
        q_nope, q_pe = (
            self.q_proj(x)[0]
            .view(-1, self.local_num_heads, self.qk_head_dim)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        )

        # Convert from (B, N, P) to (N, B, P)
        q_nope = q_nope.transpose(0, 1)
        # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
        ql_nope = torch.bmm(q_nope, self.W_UK_T)
        # Convert from (N, B, L) to (B, N, L)
        return ql_nope.transpose(0, 1), q_pe

    def _v_up_proj(self, x):
        if x.dtype in (torch.float16, torch.bfloat16) and hasattr(torch_npu, "npu_transpose_batchmatmul"):
            # Backport vllm-project/vllm-ascend#17141. Older CANN binaries
            # require heads * rank < 65536 for the internal transpose.
            # Explicitly transpose otherwise, keeping W_UV in (heads, rank, V).
            if self.local_num_heads * self.kv_lora_rank < TRANSPOSE_BMM_MAX_SUPPORTED_DIM:
                x = x.view(-1, self.local_num_heads, self.kv_lora_rank)
                if not torch.compiler.is_compiling():
                    logger.info_once(
                        "[SFA_VUP] branch=npu_transpose_batchmatmul input_transpose=internal",
                        scope="process",
                    )
                x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
            else:
                x = x.view(-1, self.local_num_heads, self.kv_lora_rank).transpose(0, 1).contiguous()
                if not torch.compiler.is_compiling():
                    logger.info_once(
                        "[SFA_VUP] branch=npu_transpose_batchmatmul input_transpose=explicit",
                        scope="process",
                    )
                x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(0, 1, 2), perm_y=(1, 0, 2))
            x = x.reshape(-1, self.local_num_heads * self.v_head_dim)
        else:
            if not torch.compiler.is_compiling():
                reason = "unsupported_dtype" if x.dtype not in (torch.float16, torch.bfloat16) else "missing_native_api"
                logger.info_once("[SFA_VUP] branch=torch.bmm reason=%s", reason, scope="process")
            # (B, N, L) -> (N, B, L)
            x = x.view(-1, self.local_num_heads, self.kv_lora_rank).transpose(0, 1)
            # (N, B, L) x (N, L, V) -> (N, B, V)
            x = torch.bmm(x, self.W_UV)
            # (N, B, V) -> (B, N * V)
            x = x.transpose(0, 1).reshape(-1, self.local_num_heads * self.v_head_dim)
        return x

    def _sfa_preprocess_with_mlapo(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        num_input_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k_nope, k_pe = kv_cache[0], kv_cache[1]
        ql_nope = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_nope.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_pe = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_pe.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_c = torch.empty(
            (num_input_tokens, self.q_lora_rank),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops._C_ascend.mla_preprocess(
            hidden_states,
            self.wd_qkv,
            self.deq_scale_qkv,
            self.gamma1,
            self.beta1,
            self.wu_q,
            self.qb_deq_scl,
            self.gamma2,
            cos,
            sin,
            self.W_UK_T,
            k_nope,
            k_pe,
            slot_mapping,
            quant_scale0=self.quant_scale0,
            quant_offset0=self.quant_offset0,
            bias0=self.quant_bias_qkv,
            quant_scale1=self.quant_scale1,
            quant_offset1=self.quant_offset1,
            bias1=self.qb_qt_bias,
            ctkv_scale=self.ctkv_scale,
            q_nope_scale=self.q_nope_scale,
            cache_mode="krope_ctkv",
            quant_mode="per_tensor_quant_asymm",
            enable_inner_out=True,
            q_out0=ql_nope,
            kv_cache_out0=k_nope,
            q_out1=q_pe,
            kv_cache_out1=k_pe,
            inner_out=q_c,
        )
        return hidden_states, ql_nope, q_pe, q_c

    def indexer_select_pre_process(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ):
        if not self.has_indexer:
            raise RuntimeError(
                "indexer_select_pre_process must not run on a shared-consumer "
                f"layer without an Indexer. layer_name={self.layer_name}."
            )
        assert self.wk is not None
        assert self.k_norm is not None
        k_li, _ = self.wk(x)  # [b,s,7168] @ [7168,128] = [b,s,128]
        k_li = self.k_norm(k_li).unsqueeze(1)
        k_li = k_li.view(-1, 1, self.head_dim)

        if HAS_TRITON:
            cos = cos.view(-1, self.qk_rope_head_dim)
            sin = sin.view(-1, self.qk_rope_head_dim)
            k_li = rope_forward_triton_siso(
                k_li, cos, sin, rope_dim=self.qk_rope_head_dim, is_neox_style=self.is_rope_neox_style
            )
        else:
            k_li_pe, k_li_nope = torch.split(
                k_li, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1
            )

            cos = cos.view(-1, 1, 1, self.qk_rope_head_dim)
            sin = sin.view(-1, 1, 1, self.qk_rope_head_dim)

            k_li_pe = k_li_pe.unsqueeze(2)
            k_li_pe = torch_npu.npu_rotary_mul(k_li_pe, cos, sin)
            k_li_pe = k_li_pe.squeeze(2)

            k_li = torch.cat([k_li_pe, k_li_nope], dim=-1)  # [b*s,128]

        if self.use_sparse_c8_indexer:
            k_li = k_li @ self.k_hadamard
            k_li, k_li_scale = torch_npu.npu_dynamic_quant(k_li.view(-1, self.head_dim), dst_type=self.c8_k_cache_dtype)
            k_li_scale = k_li_scale.to(self.c8_k_scale_cache_dtype)  # [b*s,]
            k_li_scale = k_li_scale.unsqueeze(-1)  # [b*s,1]
        else:
            k_li_scale = None

        return k_li, k_li_scale

    def indexer_select_post_process(
        self,
        x: torch.Tensor,
        q_c: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        attn_metadata: M | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        indexer_block_table_override: torch.Tensor | None = None,
    ):
        if not self.has_indexer:
            raise RuntimeError(
                "indexer_select_post_process must not run on a shared-consumer "
                f"layer without an Indexer. layer_name={self.layer_name}."
            )
        assert self.wq_b is not None
        assert self.weights_proj is not None
        # DSA two-group mode: the indexer cache has its own block ids; fall back
        # to the (shared) latent block table in single-group mode.
        if indexer_block_table_override is not None:
            indexer_block_table = indexer_block_table_override
        else:
            assert attn_metadata is not None
            if (
                self.dsa_offload_unbundle
                and _dsa_index_lmcache_enabled()
                and attn_metadata.indexer_block_table is None
            ):
                raise RuntimeError(
                    "Unbundled two-group DSA top-k selection has no indexer "
                    "block table; refusing to read Group 1 through the latent "
                    "block table."
                )
            indexer_block_table = (
                attn_metadata.indexer_block_table
                if attn_metadata.indexer_block_table is not None
                else attn_metadata.block_table
            )
            if self.use_sparse_c8_indexer and attn_metadata.indexer_c8_block_table is not None:
                indexer_block_table = attn_metadata.indexer_c8_block_table
        weights, _ = self.weights_proj(x)

        q_li, _ = self.wq_b(q_c)  # [b,s,1536] @ [1536,64*128] = [b,s,64*128]
        q_li = q_li.view(-1, self.n_head, self.head_dim)  # [n_toks,64,128]
        if HAS_TRITON:
            q_li = rope_forward_triton_siso(
                q_li, cos, sin, rope_dim=self.qk_rope_head_dim, is_neox_style=self.is_rope_neox_style
            )
        else:
            q_li_pe, q_li_nope = torch.split(
                q_li, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1
            )  # [b,s,64,64+64]

            q_li_pe = q_li_pe.unsqueeze(2)
            q_li_pe = torch_npu.npu_rotary_mul(q_li_pe, cos, sin)
            q_li_pe = q_li_pe.squeeze(2)
            q_li = torch.cat([q_li_pe, q_li_nope], dim=-1)  # [b*s,64,128]

        if self.use_sparse_c8_indexer:
            q_li_shape_ori = q_li.shape
            q_li = q_li @ self.q_hadamard
            q_li, q_li_scale = torch_npu.npu_dynamic_quant(q_li.view(-1, self.head_dim), dst_type=self.c8_k_cache_dtype)
            q_li_scale = q_li_scale.to(self.c8_k_scale_cache_dtype)

        # DSV3.2 currently has graph compilation issues when using torch_npu.npu.lightning_indexer.
        # So two branches are maintained temporarily.
        # TODO: torch.ops._C_ascend.npu_lightning_indexer needs to be removed.
        if self.use_sparse_c8_indexer:
            assert len(kv_cache) == 4
            weights = weights.to(torch.float16)
            topk_indices = torch.ops._C_ascend.npu_lightning_indexer_quant(
                query=q_li.view(q_li_shape_ori),
                key=kv_cache[2],
                weights=weights,
                query_dequant_scale=q_li_scale.view(q_li_shape_ori[:-1]),
                key_dequant_scale=kv_cache[3].squeeze(2),  # B S N D -> B S D
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_key=actual_seq_lengths_key,
                block_table=indexer_block_table,
                query_quant_mode=0,
                key_quant_mode=0,
                layout_query="TND",
                layout_key="PA_BSND",
                sparse_count=self.index_topk,
                sparse_mode=3,
            )
        elif self.use_torch_npu_lightning_indexer:
            topk_indices, _ = torch_npu.npu_lightning_indexer(
                query=q_li,
                key=kv_cache[2],
                weights=weights,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_key=actual_seq_lengths_key,
                block_table=indexer_block_table,
                layout_query="TND",
                layout_key="PA_BSND",
                sparse_count=self.index_topk,
                sparse_mode=3,
            )
        else:
            topk_indices = torch.ops._C_ascend.npu_lightning_indexer(
                query=q_li,
                key=kv_cache[2],
                weights=weights,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_key=actual_seq_lengths_key,
                block_table=indexer_block_table,
                layout_query="TND",
                layout_key="PA_BSND",
                sparse_count=self.index_topk,
                sparse_mode=3,
            )
        return topk_indices

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        kv_override=None,
        key_rope_override=None,
        block_table_override=None,
        layer_name: str | None = None,
        trace_label: str = "native",
        padding_rows_zeroed: bool = False,
    ):
        # DSA latent offload: when overrides are given, read latent from the A1 scratch
        # (kv_override/key_rope_override) via the scratch block_table instead of the
        # full paged latent cache. Used by the decode-gather path.
        if block_table_override is not None:
            block_table = block_table_override
        else:
            assert attn_metadata is not None
            block_table = attn_metadata.block_table

        if kv_override is not None:
            kv = kv_override
            key_rope = key_rope_override
        else:
            kv = kv_cache[0]
            key_rope = kv_cache[1]

        _dsa_decode_sparse_fa = (
            self.dsa_shrink_latent
            and attn_metadata is not None
            and block_table is not None
            and attn_metadata.num_decode_tokens > 0
            and attn_metadata.attn_state
            in (
                AscendAttentionState.DecodeOnly,
                AscendAttentionState.SpecDecoding,
            )
        )
        topk_2d = None
        if _dsa_decode_sparse_fa and not padding_rows_zeroed:
            topk_indices, topk_2d = _dsa_mask_padding_sparse_rows(
                topk_indices,
                getattr(attn_metadata, "decode_req_indices", None),
            )

        if _dsa_decode_sparse_fa:
            if topk_2d is None:
                topk_2d = _dsa_topk_to_2d_indices(topk_indices)
            topk_rows = int(topk_2d.shape[0])
            block_table_rows = int(block_table.shape[0])
            batch_size = int(actual_seq_lengths_query.numel())
            if block_table_rows != batch_size:
                decode_req_indices = getattr(attn_metadata, "decode_req_indices", None)
                decode_req_indices_sample = None
                if decode_req_indices is not None:
                    decode_req_indices_sample = (
                        decode_req_indices[: min(topk_rows, 8)].detach().to(device="cpu").tolist()
                    )
                raise RuntimeError(
                    "DSA sparse FA block_table batch dimension mismatch: "
                    f"layer={layer_name} trace_label={trace_label} "
                    f"attn_state={attn_metadata.attn_state} "
                    f"topk_shape={tuple(topk_indices.shape)} "
                    f"topk_rows={topk_rows} "
                    f"block_table_shape={tuple(block_table.shape)} "
                    f"block_table_rows={block_table_rows} "
                    f"batch_size={batch_size} "
                    f"num_decode_tokens={attn_metadata.num_decode_tokens} "
                    f"decode_req_indices_shape="
                    f"{tuple(decode_req_indices.shape) if decode_req_indices is not None else None} "
                    f"decode_req_indices_sample={decode_req_indices_sample}"
                )
        if self.dsa_cp_decoder and attn_metadata is not None:
            topk_indices = self._cp_local(topk_indices, -1)
        attn_output = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=ql_nope,
            key=kv,
            value=kv,
            sparse_indices=topk_indices,
            scale_value=self.scale,
            sparse_block_size=1,
            block_table=block_table,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=actual_seq_lengths_key,
            query_rope=q_pe,
            key_rope=key_rope,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
        )
        if self.dsa_cp_decoder:
            # TND kernels visit declared query intervals, not the extra TP
            # communication rows. Initialize that suffix before o_proj/EP.
            tokens = (attn_metadata.num_input_tokens if attn_metadata is not None
                      else get_forward_context().staged_sfa_graph_key.token_capacity)
            rows = attn_output.shape[0]
            valid = max(0, min(rows, tokens - self.tp_rank * rows))
            if valid < rows:
                attn_output[valid:].zero_()
        return attn_output

    def _cross_layer_ineligible_reason(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M,
        *,
        metadata_checks: dict | None = None,
    ) -> str | None:
        """Return why this step cannot use its authorized fixed-layout graph."""
        forward_context = get_forward_context()
        runtime_mode = getattr(
            forward_context,
            "cudagraph_runtime_mode",
            None,
        )
        staged_dummy_run = bool(
            getattr(
                forward_context,
                "staged_sfa_graph_dummy_run",
                False,
            )
        )
        if runtime_mode != CUDAGraphMode.PIECEWISE and not (staged_dummy_run and runtime_mode == CUDAGraphMode.NONE):
            return "the runtime graph mode is not PIECEWISE"

        token_capacity = int(attn_metadata.num_input_tokens) if self.dsa_cp_decoder else int(hidden_states.shape[0])
        if getattr(self, "_staged_sfa_graph_capture_sizes", None) is None:
            # Compatibility for lightweight test/downstream implementations.
            staged_sfa_graph_capture_sizes(self.vllm_config)
        authorized_key = getattr(
            forward_context,
            "staged_sfa_graph_key",
            None,
        )
        if authorized_key is None or authorized_key.token_capacity != token_capacity:
            return "the runner did not authorize this staged SFA token capacity"
        if self.dsa_cp_decoder and int(hidden_states.shape[0]) != self._cp_query_rows(token_capacity):
            return "the CP query rows do not match the authorized global token capacity"
        graph_key = authorized_key
        bounded_decode = graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
        if graph_key.max_query_len > 2:
            return "staged sparse-index preparation only supports MTP=1 or MTP=2"
        if graph_key.query_profile == StagedSFAQueryProfile.DECODE_Q1:
            if graph_key.max_query_len != 1 or graph_key.request_capacity != token_capacity:
                return "the Q1 staged SFA graph key is structurally invalid"
        elif graph_key.query_profile == StagedSFAQueryProfile.SPEC_FIXED:
            if (
                graph_key.max_query_len != self.decode_threshold
                or graph_key.max_query_len <= 1
                or graph_key.request_capacity * graph_key.max_query_len
                != token_capacity
            ):
                return "the fixed-width MTP staged SFA graph key is structurally invalid"
        elif not bounded_decode:
            return "the staged SFA query profile is unsupported"

        batch_descriptor = getattr(
            forward_context,
            "batch_descriptor",
            None,
        )
        if (
            batch_descriptor != graph_key.to_legacy_batch_descriptor()
            or batch_descriptor.uniform
            or batch_descriptor.has_lora
            or batch_descriptor.num_reqs is not None
            or batch_descriptor.num_active_loras != 0
        ):
            return "the PIECEWISE descriptor does not match the staged SFA graph key"

        if self.vllm_config.lora_config is not None:
            return "LoRA is configured"
        if self.dsa_shrink_latent != 2:
            return "SHRINK_LATENT must be 2"
        if (
            not staged_dummy_run
            and not staged_sfa_connector_supports_sparse_load()
        ):
            return "the active connector does not support staged sparse selective loads"
        if self.enable_mlapo:
            return "MLAPO is enabled"
        weight_prefetch_method = get_weight_prefetch_method()
        if weight_prefetch_method is not None and weight_prefetch_method.mla_sfa_prefetch_enable:
            return "weight prefetch is enabled"
        if self.enable_dsa_cp and not self.dsa_cp_decoder:
            return "DSA context parallelism is enabled"
        if self.enable_dsa_cp_with_o_proj_tp and not self.dsa_cp_decoder:
            return "DSA o_proj tensor parallelism is enabled"
        if self.dsa_offload_free_paged:
            return "the free-paged offload path is enabled"
        if getattr(forward_context, "dsa_offload_manager", None) is not None:
            return "the DSA offload manager is active"
        if getattr(forward_context, "dsa_adapter_cache", None) is not None:
            return "the DSA adapter cache is active"
        producer_planes = 4 if self.use_sparse_c8_indexer else 3
        if len(kv_cache) not in ((producer_planes,) if self.has_indexer else (2, 3)):
            return (
                "the POC requires the indexer plane plus two latent tensors"
                if self.has_indexer
                else "the shared-consumer POC requires the two latent tensors"
            )
        if any(cache.ndim != 4 for cache in kv_cache):
            return "the POC requires rank-4 PA_BSND KV tensors"
        if self.num_kv_heads != 1 or any(int(cache.shape[-2]) != 1 for cache in kv_cache):
            return "the POC requires one KV head in every cache tensor"
        # Producers own the indexer key plane (kv_cache[2]); shared consumers
        # only carry the latent planes and read the top-k from the shared
        # buffer written by the nearest preceding producer graph.
        expected_hidden_dims = (
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            self.head_dim,
        )
        if not self.has_indexer:
            if self.topk_indices_buffer is None:
                return "the shared-consumer staged graph requires the shared top-k buffer"
            expected_hidden_dims = expected_hidden_dims[:2]
        elif self.use_sparse_c8_indexer:
            expected_hidden_dims += (1,)
        if tuple(int(cache.shape[-1]) for cache in kv_cache) != tuple(int(dim) for dim in expected_hidden_dims):
            return "the staged KV cache hidden dimensions do not match SFA"
        cache_block_sizes = {int(cache.shape[1]) for cache in kv_cache}
        if len(cache_block_sizes) != 1:
            return "the staged KV cache block sizes do not agree"
        configured_block_size = int(self.vllm_config.cache_config.block_size)
        if next(iter(cache_block_sizes)) != configured_block_size:
            return "the staged KV cache block size does not match the configured block size"
        if any(int(cache.shape[0]) < graph_key.request_capacity for cache in kv_cache):
            return "the staged KV caches do not have one safe dummy block per request"
        if len({cache.device for cache in kv_cache}) != 1:
            return "the staged KV caches are on different devices"
        if self.has_indexer and self.use_sparse_c8_indexer:
            if kv_cache[2].dtype != torch.int8 or kv_cache[3].dtype != torch.float16:
                return "the C8 indexer requires int8 keys and float16 scales"
            if kv_cache[2].shape[:3] != kv_cache[3].shape[:3]:
                return "the C8 indexer keys and scales must share block ownership"
        cache_dtypes = {cache.dtype for cache in (kv_cache[:2] if self.use_sparse_c8_indexer else kv_cache)}
        if len(cache_dtypes) != 1:
            return "the staged KV caches must share one dtype"
        if next(iter(cache_dtypes)) not in (
            torch.float16,
            torch.bfloat16,
        ):
            return "the staged KV cache dtype must be float16 or bfloat16"
        if self.q_lora_rank is None or self.fused_qkv_a_proj is None:
            return "the native Q-LoRA preprocessing path is unavailable"
        if self.q_a_layernorm is None:
            return "q_a_layernorm is unavailable"

        # The runner passes a NEW memo for each forward. Retain the metadata
        # object as well as its id, and include every layer-specific policy
        # used by the shared checker. Do not skip the layer/KV checks above.
        check_key = (
            type(self), id(attn_metadata), graph_key, bool(self.dsa_resident_cache), staged_dummy_run,
            self.dsa_cp_decoder, self.tp_size if self.dsa_cp_decoder else 1, self.tp_rank if self.dsa_cp_decoder else 0,
        )
        if metadata_checks is not None and check_key in metadata_checks:
            checked_metadata, reason = metadata_checks[check_key]
            if checked_metadata is attn_metadata:
                return reason
        reason = self._cross_layer_metadata_ineligible_reason(
            attn_metadata, graph_key, staged_dummy_run=staged_dummy_run,
        )
        if metadata_checks is not None:
            metadata_checks[check_key] = (attn_metadata, reason)
        return reason

    def _cross_layer_metadata_ineligible_reason(
        self,
        attn_metadata: M,
        graph_key: StagedSFAGraphKey,
        *,
        staged_dummy_run: bool,
    ) -> str | None:
        """Check shared step metadata once, independently of layer KV layout."""
        token_capacity = graph_key.token_capacity
        bounded_decode = graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
        attention_capacity = graph_key.request_capacity + int(bounded_decode)
        dcp = getattr(attn_metadata, "sfa_dcp", None)
        if dcp is not None and (
            dcp.local_seq_lens.shape != (graph_key.request_capacity,)
            or dcp.layout.live_origins.shape != (graph_key.request_capacity,)
            or dcp.row_requests is None
            or dcp.row_requests.shape != (token_capacity,)
            or dcp.split_boundary is None
            or dcp.split_boundary.shape != (token_capacity,)
            or dcp.positions.shape != (token_capacity,)
            or dcp.counts.shape != (token_capacity, RESIDENT_COUNT_CACHELINE_INTS)
            or dcp.layout.selected_counts.shape != dcp.counts.shape
        ):
            return "the DCP attention metadata does not match the graph key"
        if self.dsa_cp_decoder:
            cp = attn_metadata.dsa_cp_context
            if (
                cp is None or cp.num_tokens != token_capacity
                or cp.local_start != self.tp_rank * self._cp_query_rows(token_capacity)
                or cp.local_end_with_pad - cp.local_start != self._cp_query_rows(token_capacity)
                or cp.actual_seq_lengths_query.shape != (attention_capacity,)
                or cp.actual_seq_lengths_key.shape != (attention_capacity,)
            ):
                return "the CP attention metadata does not match the graph key"
        expected_state = (
            AscendAttentionState.DecodeOnly
            if graph_key.query_profile == StagedSFAQueryProfile.DECODE_Q1
            else AscendAttentionState.SpecDecoding
        )
        if attn_metadata.attn_state != expected_state and not (
            bounded_decode and attn_metadata.attn_state == AscendAttentionState.DecodeOnly
        ):
            return "the attention state does not match the staged query profile"
        actual_rows = int(attn_metadata.num_actual_tokens)
        actual_requests = len(attn_metadata.decode_request_ids_compact or ())
        if (
            attn_metadata.num_input_tokens != token_capacity
            or actual_rows <= 0
            or actual_rows > token_capacity
            or attn_metadata.num_decode_tokens != actual_rows
            or actual_requests <= 0
            or actual_requests > graph_key.request_capacity
            or (not bounded_decode and actual_rows != actual_requests * graph_key.max_query_len)
            or actual_rows < actual_requests
            or actual_rows > actual_requests * graph_key.max_query_len
        ):
            return "the real decode layout does not match the fixed staged graph width"

        required_token_tensors = (
            attn_metadata.cos,
            attn_metadata.sin,
            attn_metadata.slot_mapping,
            attn_metadata.indexer_slot_mapping,
        )
        # These are shared metadata too: validate both mappings before memoizing
        # so a BF16 producer cannot authorize invalid C8 rows in a later layer.
        c8_slots = getattr(attn_metadata, "indexer_c8_slot_mapping", None)
        c8_table = getattr(attn_metadata, "indexer_c8_block_table", None)
        if c8_slots is not None or c8_table is not None:
            if c8_table is None or int(c8_table.shape[0]) != attention_capacity:
                return "the C8 block-table row count does not match the graph key"
            required_token_tensors += (c8_slots,)
        if any(tensor is None for tensor in required_token_tensors):
            return "required fixed-shape attention metadata is unavailable"
        if any(int(tensor.shape[0]) != token_capacity for tensor in required_token_tensors):
            return "the fixed-shape attention row count does not match the graph key"
        if (
            attn_metadata.cum_query_lens is None
            or attn_metadata.seq_lens is None
            or int(attn_metadata.cum_query_lens.shape[0]) != attention_capacity
            or int(attn_metadata.seq_lens.shape[0]) != attention_capacity
        ):
            return "the request metadata does not match the graph key"
        if (
            attn_metadata.block_table is None
            or attn_metadata.indexer_block_table is None
            or int(attn_metadata.block_table.shape[0]) != attention_capacity
            or int(attn_metadata.indexer_block_table.shape[0]) != attention_capacity
        ):
            return "the native block-table row count does not match the graph key"
        if (
            not staged_dummy_run
            and not attn_metadata.need_sparse_lmcache_payload
        ):
            return "the v1 sparse LMCache payload path is unavailable"
        if (
            attn_metadata.decode_req_indices is None
            or int(attn_metadata.decode_req_indices.numel()) != token_capacity
            or attn_metadata.decode_selected_tokens is None
            or int(attn_metadata.decode_selected_tokens.shape[0])
            != graph_key.request_capacity
            or attn_metadata.decode_selected_counts is None
            or int(attn_metadata.decode_selected_counts.shape[0])
            != graph_key.request_capacity
            or attn_metadata.decode_target_slot_mapping is None
            or int(attn_metadata.decode_target_slot_mapping.shape[0])
            != graph_key.request_capacity
            or attn_metadata.decode_union_mapping_workspace is None
            or int(attn_metadata.decode_union_mapping_workspace.shape[0])
            != graph_key.request_capacity
            or attn_metadata.decode_union_mapping_workspace.shape
            != attn_metadata.decode_selected_tokens.shape
            or attn_metadata.decode_shard_packed_workspace is None
            or int(attn_metadata.decode_shard_packed_workspace.shape[0])
            != graph_key.request_capacity
            or int(attn_metadata.decode_shard_packed_workspace.shape[1]) != 2
            or int(attn_metadata.decode_shard_packed_workspace.shape[2])
            != int(attn_metadata.decode_selected_tokens.shape[1])
            or attn_metadata.decode_shard_mapping_workspace is None
            or attn_metadata.decode_shard_mapping_workspace.shape
            != attn_metadata.decode_shard_packed_workspace.shape
            or attn_metadata.decode_shard_counts_workspace is None
            or tuple(attn_metadata.decode_shard_counts_workspace.shape)
            != (graph_key.request_capacity, 2, 16)
        ):
            return "the request-union remap buffers do not match the graph key"
        if self.dsa_resident_cache and (
            attn_metadata.resident_state_indices is None
            or attn_metadata.resident_state_generations is None
            or tuple(attn_metadata.resident_state_indices.shape)
            != (graph_key.request_capacity,)
            or tuple(attn_metadata.resident_state_generations.shape)
            != (graph_key.request_capacity,)
        ):
            return (
                "the resident sparse-cache request state does not match the "
                "graph key"
            )

        request_ids = attn_metadata.decode_request_ids_compact
        full_request_ids = attn_metadata.req_ids
        if (
            request_ids is None
            or full_request_ids is None
            or len(request_ids) != actual_requests
            or len(full_request_ids) != actual_requests
            or tuple(request_ids) != tuple(full_request_ids)
            or len(set(request_ids)) != actual_requests
        ):
            return "the compact LMCache request ids are not the unique native request order"
        if (
            attn_metadata.prompt_lens_cpu_rows is None
            or attn_metadata.decode_req_indices_cpu is None
            or attn_metadata.seq_lens_cpu is None
            or attn_metadata.decode_remap_boundary is None
            or int(attn_metadata.decode_remap_boundary.shape[0])
            != token_capacity
        ):
            return "the persistent remap-boundary metadata is unavailable"

        prompt_rows = np.asarray(
            attn_metadata.prompt_lens_cpu_rows,
            dtype=np.int64,
        ).reshape(-1)
        request_rows = np.asarray(
            attn_metadata.decode_req_indices_cpu,
            dtype=np.int64,
        ).reshape(-1)
        seq_lens_cpu = attn_metadata.seq_lens_cpu
        if isinstance(seq_lens_cpu, torch.Tensor):
            if seq_lens_cpu.device.type != "cpu":
                return "sequence-length validation metadata is not on CPU"
            seq_rows = seq_lens_cpu.detach().numpy().reshape(-1)
        else:
            seq_rows = np.asarray(seq_lens_cpu).reshape(-1)
        expected_request_rows = np.full(token_capacity, -1, dtype=np.int64)
        widths = graph_key.max_query_len
        if bounded_decode:
            live_rows = request_rows[:actual_rows]
            if np.any(live_rows < 0) or np.any(live_rows >= actual_requests):
                return "invalid bounded-decode request ownership"
            widths = np.bincount(live_rows, minlength=actual_requests)
            if np.any(widths < 1) or np.any(widths > graph_key.max_query_len):
                return "bounded decode exceeds the captured query width"
        expected_request_rows[:actual_rows] = np.repeat(
            np.arange(actual_requests, dtype=np.int64),
            widths,
        )
        if (
            prompt_rows.size != token_capacity
            or np.any(prompt_rows[actual_rows:] != 0)
            or request_rows.size != token_capacity
            or not np.array_equal(request_rows, expected_request_rows)
            or seq_rows.size != attention_capacity
        ):
            return "the CPU row metadata does not match the staged graph layout"
        return None

    def _submit_sfa_save_operations(
        self,
        save_operations: list[tuple[str, list[torch.Tensor]]],
    ) -> None:
        for layer_name, kv_caches in save_operations:
            maybe_save_kv_layer_to_connector(
                layer_name,
                kv_caches,
            )

    def initialize_sorted_resident_cache(self) -> None:
        """Allocate once, after topology resolution for shared target layers."""
        if self._sorted_resident_state is not None:
            return
        if self.dsa_resident_cache:
            resident_shards_per_row, resident_shards = (
                _configured_resident_shards(self.decode_threshold)
            )
            self.dsa_resident_shards_per_row = resident_shards_per_row
            scratch_capacity = self.decode_threshold * self.index_topk
            if not (
                0 < scratch_capacity < MAX_INT16_SCRATCH_CAPACITY
            ):
                raise ValueError(
                    "resident sparse cache requires signed-int16 scratch "
                    "slots and 0 < MTP * index_topk < "
                    f"{MAX_INT16_SCRATCH_CAPACITY}; got {scratch_capacity}"
                )
            if self.index_topk != INDEX_TOPK:
                raise ValueError(
                    "sorted resident cache currently requires index_topk="
                    f"{INDEX_TOPK}; got {self.index_topk}"
                )
            max_requests = int(
                self.vllm_config.scheduler_config.max_num_seqs
            )
            state_device = self.q_b_proj.weight.device
            self._sorted_resident_state = allocate_sorted_resident_state(
                max_requests,
                max_requests,
                self.decode_threshold,
                device=state_device,
                shard_count=resident_shards,
            )
            self._sorted_resident_workspace = (
                allocate_sorted_resident_workspace(
                    max_requests,
                    self.decode_threshold,
                    device=state_device,
                    shard_count=resident_shards,
                )
            )

    def _submit_sfa_transfer_window_save_operations(
        self,
        save_operations: list[tuple[str, list[torch.Tensor]]],
    ) -> None:
        for layer_name, kv_caches in save_operations:
            maybe_save_kv_layer_in_layerwise_prefill_transfer_window(
                layer_name,
                kv_caches,
            )

    def _submit_sfa_post_transfer_window_save_operations(
        self,
        save_operations: list[tuple[str, list[torch.Tensor]]],
    ) -> None:
        for layer_name, kv_caches in save_operations:
            maybe_save_kv_layer_outside_layerwise_prefill_transfer_window(
                layer_name,
                kv_caches,
            )

    def _submit_sfa_layerwise_transfer_window(
        self,
        save_operations: list[tuple[str, list[torch.Tensor]]],
    ) -> list[str]:
        """Submit save(N) and load(N+2) for the explicit source layer N."""
        layer_names = [layer_name for layer_name, _ in save_operations]
        if len(layer_names) != len(set(layer_names)):
            raise RuntimeError(
                "Layerwise-prefill transfer window received duplicate KV "
                f"groups: {layer_names}"
            )

        # Normally called on entry to N+1, before its first KV wait/SFA.
        # The last target layer has no successor and is submitted after its
        # own SFA instead.
        self._submit_sfa_transfer_window_save_operations(save_operations)
        for layer_name in layer_names:
            if not maybe_submit_layerwise_prefill_load(layer_name):
                raise RuntimeError(
                    "The active KV connector stopped supporting the "
                    "layerwise-prefill transfer window at the next layer"
                )
        return layer_names

    def _finish_sfa_layerwise_transfer_window(
        self,
        save_operations: list[tuple[str, list[torch.Tensor]]],
        layer_names: list[str],
    ) -> None:
        for layer_name in layer_names:
            if not maybe_finish_layerwise_prefill_save(layer_name):
                raise RuntimeError(
                    "The active KV connector stopped supporting the "
                    "layerwise-prefill post-projection save hook"
                )
        # A MultiConnector can contain legacy children that do not support the
        # layerwise transfer window. Preserve their original ordering without
        # saving capable children twice.
        self._submit_sfa_post_transfer_window_save_operations(save_operations)

    def _prepare_sorted_resident_sparse_cache(
        self,
        topk_indices: torch.Tensor,
        split_boundary: torch.Tensor,
        row_req_indices: torch.Tensor,
        request_block_table: torch.Tensor,
        request_state_indices: torch.Tensor | None,
        request_state_generations: torch.Tensor | None,
        *,
        mtp: int,
        resident_writes: list[torch.Tensor] | None = None,
        dcp: ResidentDcpLayout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            request_state_indices is None
            or request_state_generations is None
            or self._sorted_resident_state is None
            or self._sorted_resident_workspace is None
        ):
            raise RuntimeError(
                "sorted resident cache is enabled but its fixed state, "
                "workspace, or request metadata is unavailable"
            )
        request_count = int(request_block_table.shape[0])
        if int(topk_indices.shape[0]) != request_count * mtp:
            raise RuntimeError(
                "sorted resident cache requires request-major decode rows: "
                f"rows={topk_indices.shape[0]}, requests={request_count}, "
                f"MTP={mtp}"
            )
        state = self._sorted_resident_state
        workspace = self._sorted_resident_workspace_views.get(request_count)
        if workspace is None:
            workspace = sorted_resident_workspace_prefix(
                self._sorted_resident_workspace,
                request_count,
            )
            self._sorted_resident_workspace_views[request_count] = workspace
        if resident_writes is not None:
            # The custom-op arguments are authoritative, including under
            # functionalization; never mutate a hidden replacement buffer.
            state, workspace = self.shared_resident_plan.planner_storage(resident_writes, request_count)
        prepare_resident_sharded_union_(
            topk_indices,
            split_boundary,
            row_req_indices,
            request_state_indices,
            request_state_generations,
            state,
            workspace,
            mtp=mtp,
            query_membership=self._resident_query_membership,
            dcp=dcp,
        )
        miss_tokens, miss_counts, target_slots = (
            prepare_sorted_resident_cache_fused_(
                topk_indices,
                request_block_table,
                request_state_indices,
                request_state_generations,
                state,
                workspace,
                block_size=self.block_size,
                query_membership=self._resident_query_membership,
                dcp=dcp,
            )
        )
        return (
            topk_indices,
            miss_tokens,
            miss_counts,
            target_slots,
        )

    def _plan_native_dcp_topk(
        self, topk: torch.Tensor, metadata: M,
        dcp: DcpSFABatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm_ascend.ops.triton.sfa_dcp import prepare_sfa_dcp_topk

        layout = dcp.layout
        output_topk = dcp.topk
        rows = dcp.row_requests
        if topk.numel() != output_topk.numel() or not topk.is_contiguous():
            raise RuntimeError("DCP SFA requires contiguous global Top-K rows at the scheduled capacity")
        requests = dcp.local_seq_lens.shape[0]
        compact_rows = dcp.compact_rows
        prepare_sfa_dcp_topk(
            topk, dcp.positions, output_topk, dcp.counts, metadata.num_actual_tokens,
            layout.world_size, layout.rank, self.block_size, local=rows is None,
            row_requests=rows if compact_rows is not None else None,
        )
        if rows is None:
            return dcp.empty_payload
        width = self.decode_threshold
        bounds = dcp.split_boundary
        assert bounds is not None
        actual = metadata.num_actual_tokens
        planned, bounds, rows = output_topk[:actual], bounds[:actual], rows[:actual]
        if compact_rows is not None:
            planned, bounds, rows, inverse = pack_decode_lanes(
                planned, bounds, rows, metadata.cum_query_lens[:requests], width
            )
        _, misses, miss_counts, slots = self._prepare_sorted_resident_sparse_cache(
            planned, bounds, rows, metadata.block_table[:requests],
            metadata.resident_state_indices, metadata.resident_state_generations,
            mtp=width, dcp=layout,
        )
        if compact_rows is not None:
            packed_rows = inverse.index_select(0, compact_rows)
            output_topk.index_copy_(0, compact_rows, planned.index_select(0, packed_rows))
            dcp.counts.index_copy_(0, compact_rows, layout.selected_counts.index_select(0, packed_rows))
        return misses, miss_counts, slots

    def _execute_native_dcp_attention(
        self, layer_name: str, query: torch.Tensor, rope: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...], topk: torch.Tensor, metadata: M,
        dcp: DcpSFABatch,
    ) -> torch.Tensor:
        from vllm_ascend.ops.triton.sfa_dcp import execute_sfa_dcp

        shared = self.shared_resident_plan
        if shared is not None and self.skip_topk:
            if dcp.last_plan is None or dcp.last_plan[0] is not shared:
                raise RuntimeError("DCP shared indexer consumer has no matching resident plan")
            payload = dcp.last_plan[1]
        else:
            payload = self._plan_native_dcp_topk(topk, metadata, dcp)
            dcp.last_plan = (shared, payload) if shared is not None else None
        misses, miss_counts, slots = payload
        if (trace := getattr(self, "kv_hit_trace", None)) is not None:
            trace.query_rows(dcp.topk, dcp.counts[:, 0], miss_counts, metadata.cum_query_lens)
        wait_for_kv_layer_from_connector(
            layer_name, selected_tokens=misses, request_ids=metadata.req_ids,
            target_slot_mapping=slots, selected_token_counts=miss_counts,
        )
        return execute_sfa_dcp(
            query, rope, kv_cache, dcp.topk, dcp.counts, metadata.block_table,
            metadata.cum_query_lens, dcp.local_seq_lens, self.scale, get_dcp_group(),
        )

    def _prepare_decode_sparse_indices(
        self,
        topk_indices: torch.Tensor,
        split_boundary: torch.Tensor,
        row_req_indices: torch.Tensor,
        request_block_table: torch.Tensor,
        selected_packed: torch.Tensor,
        selected_counts: torch.Tensor,
        target_slot_mapping: torch.Tensor,
        request_state_indices: torch.Tensor | None,
        request_state_generations: torch.Tensor | None,
        *,
        local_to_union_workspace: torch.Tensor | None,
        shard_packed_workspace: torch.Tensor | None,
        shard_mapping_workspace: torch.Tensor | None,
        shard_counts_workspace: torch.Tensor | None,
        staged_mtp: int | None,
        need_packed: bool,
        clear_invalid_rows: bool,
        resident_reads: list[torch.Tensor] | None = None,
        resident_writes: list[torch.Tensor] | None = None,
        dcp: ResidentDcpLayout | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Select the startup-static resident or ordinary decode planner."""
        group = getattr(self, "shared_resident_plan", None)
        if group is not None and group.active:
            if not (need_packed and staged_mtp == self.decode_threshold):
                raise RuntimeError("shared resident route disagrees with the runner")
            plan = group.plans[int(request_block_table.shape[0])]
            if self.skip_topk:
                if resident_reads is None:
                    return plan
                rows, requests = int(topk_indices.shape[0]), int(request_block_table.shape[0])
                return (resident_reads[0][:rows], *(t[:requests] for t in resident_reads[1:4]))
            remapped = plan[0] if resident_writes is None else resident_writes[0][:topk_indices.shape[0]]
            remapped.copy_(topk_indices.reshape_as(remapped))
            topk_indices = remapped
        if (
            self.dsa_resident_cache
            and need_packed
            and staged_mtp == self.decode_threshold
            and (group is None or group.active)
        ):
            return self._prepare_sorted_resident_sparse_cache(
                topk_indices,
                split_boundary,
                row_req_indices,
                request_block_table,
                request_state_indices,
                request_state_generations,
                mtp=staged_mtp,
                resident_writes=resident_writes,
                dcp=dcp,
            )
        return prepare_sparse_indices(
            topk_indices,
            split_boundary,
            row_req_indices=row_req_indices,
            request_block_table=request_block_table,
            selected_packed=selected_packed,
            selected_counts=selected_counts,
            target_slot_mapping=target_slot_mapping,
            block_size=self.block_size,
            need_packed=need_packed,
            clear_invalid_rows=clear_invalid_rows,
            local_to_union_workspace=local_to_union_workspace,
            shard_packed_workspace=shard_packed_workspace,
            shard_mapping_workspace=shard_mapping_workspace,
            shard_counts_workspace=shard_counts_workspace,
            staged_mtp=staged_mtp,
        )

    def _cross_layer_pre_compute(
        self,
        hidden_states: torch.Tensor,
        kv_cache_nope: torch.Tensor,
        kv_cache_pe: torch.Tensor,
        indexer_cache: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        indexer_slot_mapping: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        indexer_block_table: torch.Tensor,
        remap_boundary: torch.Tensor,
        row_req_indices: torch.Tensor,
        request_block_table: torch.Tensor,
        selected_packed: torch.Tensor,
        selected_counts: torch.Tensor,
        target_slot_mapping: torch.Tensor,
        local_to_union_workspace: torch.Tensor,
        shard_packed_workspace: torch.Tensor,
        shard_mapping_workspace: torch.Tensor,
        shard_counts_workspace: torch.Tensor,
        request_state_indices: torch.Tensor | None,
        request_state_generations: torch.Tensor | None,
        resident_reads: list[torch.Tensor] | None = None,
        resident_writes: list[torch.Tensor] | None = None,
        indexer_scale_cache: torch.Tensor | None = None,
        cp_query_lens: torch.Tensor | None = None,
        cp_key_lens: torch.Tensor | None = None,
        dcp: DcpSFABatch | None = None,
        query_ready=None,
        query_first: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Pre-retrieval compute captured by the outer PIECEWISE graph.

        Producer graph A: compute/scatter the indexer key, run top-k selection,
        publish the raw top-k into the shared buffer (GLM-5.2), then prepare
        the sparse indices for the LMCache selective retrieve.
        Consumer graph A: no indexer compute/scatter; read the current batch's
        top-k from the shared buffer written by the preceding producer graph.
        Qualified resident consumers reuse the producer's plan; other consumers
        retain the ordinary sparse-index preparation.
        """
        assert self.fused_qkv_a_proj is not None
        assert self.q_lora_rank is not None
        assert self.q_a_layernorm is not None

        if dcp is not None:
            row_req_indices, remap_boundary = dcp.row_requests, dcp.split_boundary
            assert row_req_indices is not None and remap_boundary is not None
        if self.dsa_cp_decoder:
            cos, sin = self._cp_local(cos), self._cp_local(sin)

        weight_prefetch_method = get_weight_prefetch_method()
        weight_prefetch_method.maybe_prefetch_mla_or_sla_weight_in_current_stream(
            inputs=self.fused_qkv_a_proj.weight,
            dependency=hidden_states,
        )
        qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
        q_c, kv_no_split = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        q_c = self.q_a_layernorm(q_c)
        if self.has_indexer:
            k_li, k_li_scale = self.indexer_select_pre_process(
                x=hidden_states,
                cos=cos,
                sin=sin,
            )
            assert indexer_cache is not None
            kv_cache = (kv_cache_nope, kv_cache_pe, indexer_cache)
            if self.use_sparse_c8_indexer:
                assert k_li_scale is not None and indexer_scale_cache is not None
                kv_cache += (indexer_scale_cache,)
            else:
                assert k_li_scale is None
        else:
            k_li = None
            assert indexer_cache is None
            kv_cache = (kv_cache_nope, kv_cache_pe)
        if query_first:
            assert not self.has_indexer and not self.dsa_cp_decoder and query_ready is not None
            ql_nope, q_pe = self._q_proj_and_k_up_proj(q_c)
            q_pe = self.rope_single(q_pe, cos, sin)
            # Submit Q exchange, then join any incoming retrieval before the
            # first cache access below. Q projection itself never reads KV.
            query_ready(ql_nope, q_pe)
        current_kv = self.exec_kv(
            kv_no_split,
            cos,
            sin,
            kv_cache,
            self._cp_local(slot_mapping, -1) if self.dsa_cp_decoder else slot_mapping,
            None,
        )
        if self.dsa_cp_decoder:
            # Match native CP publication, including BF16/C8 indexer producers.
            k_pe, k_nope = current_kv
            pieces = [k_pe.flatten(1), k_nope.flatten(1)]
            if k_li is not None and not self.use_sparse_c8_indexer:
                pieces.append(k_li.flatten(1))
            gathered = get_tp_group().all_gather(torch.cat(pieces, dim=-1), dim=0)[:slot_mapping.shape[0]]
            widths = [piece.shape[-1] for piece in pieces]
            parts = gathered.split(widths, dim=-1)
            current = []
            for values, cache in zip((parts[1], parts[0]), (kv_cache_nope, kv_cache_pe)):
                flat = cache.view(-1, values.shape[-1])
                slots, updates = self._mask_staged_index_scatter_padding(slot_mapping, values, row_req_indices, flat)
                current.append(updates.unsqueeze(1))
            DeviceOperator.reshape_and_cache(
                key=current[0], value=current[1], key_cache=kv_cache_nope, value_cache=kv_cache_pe, slot_mapping=slots
            )
            if self.has_indexer:
                if self.use_sparse_c8_indexer:
                    k_li = get_tp_group().all_gather(k_li.contiguous(), dim=0)[:slot_mapping.shape[0]]
                    k_li_scale = get_tp_group().all_gather(k_li_scale.contiguous(), dim=0)[:slot_mapping.shape[0]]
                else:
                    k_li = parts[2]
        # Non-CP previously discarded these fresh KV outputs at the call site.
        # Do not extend their storage lifetime through query/indexer planning.
        del current_kv

        if not query_first:
            ql_nope, q_pe = self._q_proj_and_k_up_proj(q_c)
            q_pe = self.rope_single(q_pe, cos, sin)
            if query_ready is not None:
                query_ready(ql_nope, q_pe)

        if self.has_indexer:
            if self.use_sparse_c8_indexer:
                scale_slots, scale_updates = self._mask_staged_index_scatter_padding(
                    indexer_slot_mapping,
                    k_li_scale,
                    row_req_indices,
                    indexer_scale_cache.view(-1, 1),
                )
                torch_npu.npu_scatter_nd_update_(
                    indexer_scale_cache.view(-1, 1),
                    scale_slots.view(-1, 1),
                    scale_updates.view(-1, 1),
                )
            indexer_slot_mapping, k_li_for_scatter = (
                self._mask_staged_index_scatter_padding(
                    indexer_slot_mapping,
                    k_li,
                    row_req_indices,
                    indexer_cache.view(-1, k_li.shape[-1]),
                )
            )
            torch_npu.npu_scatter_nd_update_(
                indexer_cache.view(-1, k_li.shape[-1]),
                indexer_slot_mapping.view(-1, 1),
                k_li_for_scatter.view(-1, k_li.shape[-1]),
            )
        graph_key = getattr(get_forward_context(), "staged_sfa_graph_key", None)
        bounded_decode = graph_key is not None and graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED
        group = getattr(self, "shared_resident_plan", None)
        if bounded_decode and group is not None and group.active and self.skip_topk:
            # Query/current KV are layer-local. Selection, packing, planning
            # and row restoration were already done by this group's producer.
            return (ql_nope, q_pe, *group.attention_plan(
                graph_key.request_capacity, int(slot_mapping.shape[0]), resident_reads
            ))
        if dcp is not None and group is not None and group.active and self.skip_topk:
            reads = group.reads if resident_reads is None else resident_reads
            return (ql_nope, q_pe, reads[0][:slot_mapping.shape[0]],
                    *(t[:graph_key.request_capacity] for t in reads[1:4]))
        if self.skip_topk:
            # Reuse the current batch's top-k from the shared buffer
            # (GLM-5.2 shared consumers and runtime IndexCache skip layers).
            topk_indices = self._get_indexcache_topk_indices(slot_mapping.shape[0])
        else:
            if not self.has_indexer:
                raise RuntimeError(
                    "skip_topk is False but indexer is None. "
                    f"layer_name={self.layer_name}."
                )
            topk_indices = self.indexer_select_post_process(
                x=hidden_states,
                q_c=q_c,
                kv_cache=kv_cache,
                attn_metadata=None,
                cos=cos,
                sin=sin,
                actual_seq_lengths_query=cp_query_lens if self.dsa_cp_decoder else actual_seq_lengths_query,
                actual_seq_lengths_key=cp_key_lens if self.dsa_cp_decoder else actual_seq_lengths_key,
                indexer_block_table_override=indexer_block_table,
            )
            if self.dsa_cp_decoder:
                topk_indices = self._cp_global_topk(topk_indices, slot_mapping.shape[0])
            if self.index_cache_enabled:
                # Publish this batch's raw top-k BEFORE the remap so downstream
                # skip-layer graph As in the same step read fresh indices from
                # the stable shared buffer.
                self._update_indexcache_topk_indices(topk_indices)
        if dcp is not None:
            from vllm_ascend.ops.triton.sfa_dcp import prepare_sfa_dcp_topk

            # Local target indexers emit only -1 or IDs <= L-Q+j, exactly
            # the target position. Keep draft, alternate CP and unqualified
            # shared/backend paths on the existing mask contract.
            causal_topk = (
                self.has_indexer and not self.skip_topk and not self.dsa_cp_decoder
                and (self.use_sparse_c8_indexer or not self.use_torch_npu_lightning_indexer)
                and not dcp.mask_indexer_writes
            )
            # Packing and the shared producer both own a copy before remapping.
            if not (causal_topk and (bounded_decode or (group is not None and group.active))):
                prepare_sfa_dcp_topk(
                    topk_indices, dcp.positions, dcp.topk, dcp.counts, dcp.topk.shape[0],
                    dcp.layout.world_size, dcp.layout.rank, self.block_size, local=False,
                    _causal_global_ids=causal_topk,
                )
                topk_indices = dcp.topk
        if bounded_decode:
            original_requests = row_req_indices
            request_block_table = request_block_table[: graph_key.request_capacity]
            topk_indices, remap_boundary, row_req_indices, inverse = pack_decode_lanes(
                topk_indices,
                remap_boundary,
                row_req_indices,
                actual_seq_lengths_query[: graph_key.request_capacity],
                graph_key.max_query_len,
            )
        staged_mtp = (
            int(topk_indices.shape[0])
            // int(request_block_table.shape[0])
        )
        (
            topk_indices,
            selected_packed,
            selected_count_values,
            target_slot_mapping,
        ) = self._prepare_decode_sparse_indices(
            topk_indices,
            remap_boundary,
            row_req_indices,
            request_block_table,
            selected_packed,
            selected_counts,
            target_slot_mapping,
            request_state_indices,
            request_state_generations,
            local_to_union_workspace=local_to_union_workspace,
            shard_packed_workspace=shard_packed_workspace,
            shard_mapping_workspace=shard_mapping_workspace,
            shard_counts_workspace=shard_counts_workspace,
            staged_mtp=staged_mtp,
            need_packed=True,
            clear_invalid_rows=True,
            resident_reads=resident_reads,
            resident_writes=resident_writes,
            **({"dcp": dcp.layout} if dcp is not None else {}),
        )
        assert selected_packed is not None
        assert selected_count_values is not None
        assert target_slot_mapping is not None
        if bounded_decode:
            topk_indices = unpack_decode_lanes(topk_indices, inverse, original_requests)
            if dcp is not None:
                dcp.counts[:, 0].copy_(unpack_decode_lanes(
                    dcp.layout.selected_counts[:, 0], inverse, original_requests, fill_value=0,
                ))
            if group is not None and group.active:
                # Use the explicit writable argument under functionalization.
                storage = group.attention_topk if resident_writes is None else resident_writes[-1]
                if storage is None:
                    raise RuntimeError("bounded shared resident attention storage was not allocated")
                restored = storage[:topk_indices.shape[0]]
                restored.copy_(topk_indices)
                topk_indices = restored
        return (
            ql_nope,
            q_pe,
            topk_indices,
            selected_packed,
            selected_count_values,
            target_slot_mapping,
        )

    @staticmethod
    def _mask_staged_index_scatter_padding(
        slot_mapping: torch.Tensor,
        updates: torch.Tensor,
        row_request_indices: torch.Tensor,
        flat_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace graph-padding writes with an idempotent real-row write."""
        rows = int(slot_mapping.numel())
        if (
            rows <= 0
            or int(updates.shape[0]) != rows
            or int(row_request_indices.numel()) != rows
            or flat_cache.ndim != 2
            or int(flat_cache.shape[0]) <= 0
            or int(updates[0].numel()) != int(flat_cache.shape[1])
        ):
            raise RuntimeError(
                "staged index scatter inputs do not share one fixed row count"
            )
        valid_rows = row_request_indices.reshape(-1) >= 0
        safe_slots = (
            slot_mapping.reshape(-1)[:1]
            .clamp(min=0, max=int(flat_cache.shape[0]) - 1)
            .expand(rows)
        )
        masked_slots = torch.where(
            valid_rows,
            slot_mapping.reshape(-1),
            safe_slots,
        )
        update_mask = valid_rows.reshape(
            (rows,) + (1,) * (updates.ndim - 1)
        )
        # Runtime rows are request-major, so row zero is real whenever this
        # rank owns any request. An entirely idle DP rank has only padding;
        # write back the aliased slot's current value rather than dummy data.
        existing = flat_cache.index_select(
            0,
            safe_slots[:1].long(),
        ).reshape((1,) + tuple(updates.shape[1:]))
        first_is_real = valid_rows[:1].reshape(
            (1,) + (1,) * (updates.ndim - 1)
        )
        safe_update = torch.where(first_is_real, updates[:1], existing)
        safe_updates = safe_update.expand_as(updates)
        masked_updates = torch.where(
            update_mask,
            updates,
            safe_updates,
        )
        return masked_slots, masked_updates

    def _shared_retrieval_edges(self):
        context = get_forward_context()
        owner = getattr(self, "_retrieval_overlap", None)
        if owner is None or not getattr(context, "sfa_full_graph_active", False):
            return {}, {}
        group = self.shared_resident_plan
        if group is not None and not group.active:
            raise RuntimeError("shared retrieval plan became inactive during capture")
        return owner.edges(context.staged_sfa_graph_key)

    def _cross_layer_post_compute(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_cache_nope: torch.Tensor,
        kv_cache_pe: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        block_table: torch.Tensor,
        output: torch.Tensor,
        *,
        trace_label: str,
        prefetch: tuple | None = None,
        dcp: DcpSFABatch | None = None,
        query_gather=None,
    ) -> torch.Tensor:
        kv_cache = (kv_cache_nope, kv_cache_pe)
        if dcp is not None:
            from vllm_ascend.ops.triton.sfa_dcp import execute_sfa_dcp

            attn_output = execute_sfa_dcp(
                ql_nope, q_pe, kv_cache, topk_indices, dcp.counts, block_table,
                actual_seq_lengths_query, dcp.local_seq_lens, self.scale, get_dcp_group(), prefetch=prefetch,
                **({"query_gather": query_gather} if query_gather is not None else {}),
                **({"prefetch_after_pack": True}
                   if prefetch is not None and getattr(self, "_dcp_prefetch_after_pack", False) else {}),
            )
        else:
            attn_output = self._execute_sparse_flash_attention_process(
                ql_nope, q_pe, kv_cache, topk_indices, None, actual_seq_lengths_query, actual_seq_lengths_key,
                block_table_override=block_table, trace_label=trace_label,
            )
            if prefetch is not None:
                edge, selected, counts, slots, destinations = prefetch
                edge.launch(selected, counts, slots, destinations)
        attn_output = self._v_up_proj(attn_output)
        if self.dsa_cp_decoder:
            attn_output, _ = self._handle_o_proj_weight_switch_and_forward(attn_output, output, None, False)
        weight_prefetch_method = get_weight_prefetch_method()
        weight_prefetch_method.maybe_prefetch_mla_or_sla_weight_in_current_stream(
            inputs=self.o_proj.weight,
            dependency=attn_output,
            max_size=MAX_O_PROJ_PREFETCH_SIZE,
            linear_layer=self.o_proj,
        )
        output[...] = self.o_proj(attn_output)[0]
        return output

    def _cross_layer_kv_cache(
        self,
        layer_name: str,
        kv_cache: tuple[torch.Tensor, ...],
    ) -> tuple[tuple[torch.Tensor, ...], str | None, bool]:
        # Shared-indexer consumers have no sibling indexer cache registered,
        # so they keep their latent-only tuple and never resolve (or later
        # wait on / save) a sibling name.
        index_layer_name = (
            _dsa_indexer_layer_name(layer_name)
            if self.dsa_offload_unbundle and self.has_indexer
            else None
        )
        # A consumer still prepares the next producer's indexer load.
        index_enabled = bool(self.dsa_offload_unbundle and _dsa_index_lmcache_enabled())
        if index_layer_name is not None and self.dsa_offload_unbundle and len(kv_cache) < 3:
            index_cache = getattr(self, "_dsa_idx_cache_t", None)
            if index_cache is None:
                context = get_forward_context()
                assert index_layer_name is not None
                registered = context.no_compile_layers[index_layer_name].kv_cache[context.virtual_engine]
                index_cache = registered[0] if isinstance(registered, (tuple, list)) else registered
                if self.use_sparse_c8_indexer:
                    if not isinstance(registered, (tuple, list)) or len(registered) != 2:
                        raise RuntimeError("Unbundled C8 indexer requires key and scale caches")
                    self._dsa_idx_scale_cache_t = registered[1]
                self._dsa_idx_cache_t = index_cache
            kv_cache = (*kv_cache, index_cache)
            if self.use_sparse_c8_indexer:
                kv_cache += (self._dsa_idx_scale_cache_t,)
        return kv_cache, index_layer_name, index_enabled

    def _cross_layer_empty_outputs(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self._ensure_staged_sfa_bridge_buffers(hidden_states)

    def reset_staged_sfa_capture(self) -> None:
        self._staged_sfa_capture_state = _StagedSFACaptureState()
        self._dsa_idx_cache_t = None
        self._dsa_idx_scale_cache_t = None
        self._staged_sfa_bridge_buffers = None
        self._full_graph_transfer = None
        self._full_graph_transfers = {}

    def prepare_native_sparse_boundary(self, metadata: M | None) -> None:
        """Resolve live frontiers before native target or draft attention launches."""
        if (
            not self.dsa_shrink_latent or metadata is None
            or metadata.split_boundary is None or metadata.num_decode_tokens <= 0
            or not metadata.need_sparse_lmcache_payload
            or metadata.decode_remap_boundary_buffer is None
        ):
            return
        # Other draft steps/modes can share the allocation, so revalidate values
        # at every forward boundary rather than trusting an old metadata marker.
        metadata.decode_remap_boundary_ready = False
        metadata.decode_split_boundary = _prepare_sfa_remap_boundary(
            metadata, metadata.req_ids, is_dummy_run=False,
            index_topk=self.index_topk, reuse_unchanged=True,
        )

    def prepare_full_graph_metadata(self, metadata: M, context: Any, *, reuse_dummy: bool = False) -> torch.Tensor:
        """Refresh one shared metadata object without changing transfer selection."""
        boundary = _prepare_sfa_remap_boundary(
            metadata,
            metadata.req_ids,
            is_dummy_run=context.staged_sfa_graph_dummy_run,
            index_topk=self.index_topk,
            cached_tokens=context.staged_sfa_route.frontiers,
            reuse_unchanged=not context.staged_sfa_graph_dummy_run or reuse_dummy,
        )
        metadata.reshape_cache_event = None
        return boundary

    def prepare_full_graph_layer(
        self,
        layer_name: str,
        max_tokens: int,
        source: Any = None,
        layer_id: int = 0,
        *,
        bind_source: bool = True,
        metadata_checks: dict | None = None,
    ) -> dict[str, Any] | None:
        """Update live boundaries; validate fixed graph inputs only at startup.

        The runner batches source binding outside this per-layer metadata check,
        so unchanged requests issue no source-table tensor operations at all.
        """
        context = get_forward_context()
        state = self._staged_sfa_capture_state
        if state.runtime is None:
            raise RuntimeError(f"Full SFA graph layer was not warmed up: {layer_name}")
        metadata = context.attn_metadata[layer_name]
        if context.staged_sfa_graph_dummy_run:
            reason = self._cross_layer_ineligible_reason(
                self._staged_sfa_bridge_buffers[0][:self._cp_query_rows(context.staged_sfa_graph_key.token_capacity)],
                state.runtime[1],
                metadata,
                metadata_checks=metadata_checks,
            )
            if reason is not None:
                raise RuntimeError(f"Full SFA graph metadata is ineligible for {layer_name}: {reason}")
        boundary = self.prepare_full_graph_metadata(metadata, context)
        if context.staged_sfa_graph_dummy_run:
            state.remap_boundary = boundary
        transfers = getattr(self, "_full_graph_transfers", None)
        if transfers is None:
            transfers = self._full_graph_transfers = {}
        capacity = context.staged_sfa_graph_key.request_capacity
        transfer = transfers.get(capacity)
        if transfer is None:
            if not context.staged_sfa_graph_dummy_run:
                raise RuntimeError("Full SFA graph transfer was not allocated at startup")
            from lmcache.integration.vllm.utils import lmcache_get_or_create_config
            from lmcache_ascend.v1.npu_connector.sparse_graph import SparseGraphTransfer

            transfer = SparseGraphTransfer(
                tuple(state.runtime[1][:2]),
                metadata.decode_target_slot_mapping,
                lmcache_get_or_create_config().chunk_size,
                max_tokens,
                request_capacity=capacity,
            )
            transfers[capacity] = transfer
        self._full_graph_transfer = transfer
        if bind_source:
            transfer.bind_batch(source or (), layer_id)
        if not context.staged_sfa_graph_dummy_run:
            return None
        # The builder owns these stable allocations, just as in staged replay.
        # Retain a startup signature for explicit diagnostics, not a per-step
        # walk over every layer's tensors and static model configuration.
        inputs = self.full_graph_metadata_inputs(metadata)
        inputs["kv_caches"] = state.runtime[1]
        return inputs

    @staticmethod
    def full_graph_metadata_inputs(metadata: M) -> dict[str, Any]:
        fields = (
            "cos", "sin", "slot_mapping", "indexer_slot_mapping", "cum_query_lens", "seq_lens",
            "block_table", "indexer_block_table", "decode_remap_boundary", "decode_req_indices",
            "decode_selected_tokens", "decode_selected_counts", "decode_target_slot_mapping",
            "decode_union_mapping_workspace", "decode_shard_packed_workspace", "decode_shard_mapping_workspace",
            "decode_shard_counts_workspace", "resident_state_indices", "resident_state_generations",
        )
        inputs = {name: getattr(metadata, name) for name in fields}
        if getattr(metadata, "indexer_c8_block_table", None) is not None:
            inputs["indexer_c8_block_table"] = metadata.indexer_c8_block_table
            inputs["indexer_c8_slot_mapping"] = metadata.indexer_c8_slot_mapping
        if getattr(metadata, "dsa_cp_context", None) is not None:
            inputs["cp_query_lens"] = metadata.dsa_cp_context.actual_seq_lengths_query
            inputs["cp_key_lens"] = metadata.dsa_cp_context.actual_seq_lengths_key
        dcp = getattr(metadata, "sfa_dcp", None)
        if dcp is not None:
            inputs["dcp"] = (
                dcp.layout.world_size, dcp.layout.rank, dcp.layout.live_origins, dcp.layout.selected_counts,
                dcp.local_seq_lens, dcp.positions, dcp.topk, dcp.counts, dcp.row_requests, dcp.split_boundary,
            )
        return inputs

    def seal_staged_sfa_capture(
        self,
        graph_keys: tuple[StagedSFAGraphKey, ...],
    ) -> None:
        self._staged_sfa_capture_state.seal(graph_keys)

    def _ensure_staged_sfa_bridge_buffers(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        buffers = getattr(self, "_staged_sfa_bridge_buffers", None)
        max_tokens = self._staged_sfa_graph_capture_sizes[-1]
        max_requests = max_tokens // self.decode_threshold
        scratch_capacity = self.decode_threshold * self.index_topk
        if buffers is None:
            context = get_forward_context()
            if (
                getattr(context, "cudagraph_runtime_mode", CUDAGraphMode.NONE)
                != CUDAGraphMode.NONE
            ):
                raise RuntimeError(
                    "staged SFA bridge storage was not allocated by eager "
                    "warmup before graph capture/replay"
                )
            buffers = (
                hidden_states.new_empty(
                    (
                        self._cp_query_rows(max_tokens),
                        self.local_num_heads,
                        self.kv_lora_rank,
                    )
                ),
                hidden_states.new_empty(
                    (
                        self._cp_query_rows(max_tokens),
                        self.local_num_heads,
                        self.qk_rope_head_dim,
                    )
                ),
                torch.empty(
                    (max_tokens, 1, self.index_topk),
                    dtype=torch.int32,
                    device=hidden_states.device,
                ),
                torch.empty(
                    (max_requests, scratch_capacity),
                    dtype=torch.int32,
                    device=hidden_states.device,
                ),
                torch.empty(
                    (max_requests,),
                    dtype=torch.int32,
                    device=hidden_states.device,
                ),
                torch.empty(
                    (max_requests, scratch_capacity),
                    dtype=torch.long,
                    device=hidden_states.device,
                ),
            )
            self._staged_sfa_bridge_buffers = buffers
        if any(tensor.device != hidden_states.device for tensor in buffers):
            raise RuntimeError(
                "staged SFA bridge storage moved to a different device"
            )
        if buffers[0].dtype != hidden_states.dtype:
            raise RuntimeError(
                "staged SFA bridge storage dtype differs from hidden states"
            )
        return buffers

    def _copy_to_staged_sfa_bridge(
        self,
        hidden_states: torch.Tensor,
        outputs: tuple[torch.Tensor, ...],
        *,
        copy_payload: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        buffers = self._ensure_staged_sfa_bridge_buffers(hidden_states)
        if len(outputs) != len(buffers):
            raise RuntimeError(
                "staged SFA pre returned an unexpected bridge arity: "
                f"{len(outputs)}"
            )
        fuse_queries = (
            HAS_TRITON
            and outputs[0].ndim == outputs[1].ndim == 3
            and outputs[0].shape[:2] == outputs[1].shape[:2]
            and outputs[0].dtype in (torch.float16, torch.bfloat16)
            and all(t.dtype == outputs[0].dtype and t.device == outputs[0].device
                    for t in (*outputs[:2], *buffers[:2]))
            and all(t.is_contiguous() for t in buffers[:2])
        )
        for index, (source, destination) in enumerate(zip(outputs, buffers, strict=True)):
            if not copy_payload and index >= 2:
                continue
            rows = int(source.shape[0])
            if (
                rows > int(destination.shape[0])
                or tuple(source.shape[1:])
                != tuple(destination.shape[1:])
            ):
                raise RuntimeError(
                    "staged SFA bridge output exceeds its fixed storage: "
                    f"source={tuple(source.shape)}, "
                    f"destination={tuple(destination.shape)}"
                )
            if fuse_queries and index < 2:
                if index == 1:
                    from vllm_ascend.ops.triton.sfa_query import copy_sfa_query_bridge

                    copy_sfa_query_bridge(*outputs[:2], *buffers[:2])
            else:
                destination[:rows].copy_(source)
        return buffers if copy_payload else (*buffers[:2], *outputs[2:])

    def cross_layer_graph_pre(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M | None,
        need_gather_q_kv: bool,
        output: torch.Tensor,
        *,
        resident_reads: list[torch.Tensor] | None = None,
        resident_writes: list[torch.Tensor] | None = None,
        copy_bridge: bool = True,
        query_ready=None,
        query_first: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Run graph A, or the complete native path outside staged replay."""
        context = get_forward_context()
        if getattr(self, "_retrieval_overlap", None) is not None:
            incoming, _ = self._shared_retrieval_edges()
            if layer_name in incoming and not query_first:
                incoming[layer_name].join()
        if query_first:
            assert query_ready is not None and attn_metadata is not None
            assert getattr(context, "staged_sfa_graph_key", None) is not None
        if attn_metadata is None:
            self.forward(
                layer_name,
                hidden_states,
                kv_cache,
                attn_metadata,
                need_gather_q_kv,
                output,
                resident_reads=resident_reads,
                resident_writes=resident_writes,
            )
            return self._cross_layer_empty_outputs(hidden_states)
        kv_cache, index_layer_name, index_enabled = self._cross_layer_kv_cache(layer_name, kv_cache)
        graph_key = getattr(context, "staged_sfa_graph_key", None)
        if graph_key is None:
            self.forward(
                layer_name,
                hidden_states,
                kv_cache,
                attn_metadata,
                need_gather_q_kv,
                output,
                resident_reads=resident_reads,
                resident_writes=resident_writes,
            )
            return self._cross_layer_empty_outputs(hidden_states)
        route = getattr(context, "staged_sfa_route", None)
        if route is None or route.action != StagedSFARouteAction.STAGED or route.graph_key != graph_key:
            raise RuntimeError(f"[SFA_ROUTE] action=fatal reason={StagedSFARouteReason.RUNNER_LAYER_MISMATCH.value}")
        if need_gather_q_kv and not self.enable_dsa_cp:
            hidden_states = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(hidden_states.contiguous(), True)
        reason = self._cross_layer_ineligible_reason(hidden_states, kv_cache, attn_metadata)
        if reason is not None:
            raise RuntimeError(
                f"[SFA cross-layer graph] runner-authorized key became ineligible in {layer_name}: {reason}"
            )

        is_dummy = bool(getattr(context, "staged_sfa_graph_dummy_run", False))
        state = self._staged_sfa_capture_state
        producer_event = state.producer_event
        if producer_event is None:
            if context.cudagraph_runtime_mode != CUDAGraphMode.NONE:
                raise RuntimeError(
                    "staged SFA producer event was not created by eager "
                    "warmup"
                )
            producer_event = torch.npu.Event()
            # Materialize the handle in eager warmup, never inside capture.
            producer_event.record()
            state.producer_event = producer_event
        initialized_capacity = state.initialized_cache_capacity
        if is_dummy and graph_key.request_capacity > initialized_capacity:
            # Warmup can touch cache storage before exec_kv. Preserve that
            # dependency even when the ordinary consumer wait is deferred.
            if query_first:
                incoming, _ = self._shared_retrieval_edges()
                edge = incoming.get(layer_name)
                if edge is not None and edge.pending_capture_launch:
                    edge.join()
            for cache in kv_cache:
                cache[initialized_capacity : graph_key.request_capacity].zero_()
            state.initialized_cache_capacity = graph_key.request_capacity
        if is_dummy and context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            # ACL capture cannot include the host copy in boundary preparation.
            # The immediately preceding eager warmup filled this stable buffer.
            capture_boundary = state.remap_boundary
            boundary = attn_metadata.decode_remap_boundary
            if (
                capture_boundary is None
                or boundary is None
                or capture_boundary.data_ptr() != boundary.data_ptr()
                or capture_boundary.shape != boundary.shape
            ):
                raise RuntimeError(
                    "[SFA cross-layer graph] remap boundary was not prepared in stable storage by eager warmup"
                )
            remap_boundary = capture_boundary
        else:
            remap_boundary = _prepare_sfa_remap_boundary(
                attn_metadata,
                attn_metadata.req_ids,
                is_dummy_run=is_dummy,
                index_topk=self.index_topk,
                cached_tokens=getattr(
                    getattr(context, "staged_sfa_route", None),
                    "frontiers",
                    None,
                ),
            )
            if is_dummy:
                state.remap_boundary = remap_boundary
        row_req_indices = attn_metadata.decode_req_indices
        selected_packed = attn_metadata.decode_selected_tokens
        selected_counts = attn_metadata.decode_selected_counts
        target_slots = attn_metadata.decode_target_slot_mapping
        local_to_union_workspace = (
            attn_metadata.decode_union_mapping_workspace
        )
        shard_packed_workspace = (
            attn_metadata.decode_shard_packed_workspace
        )
        shard_mapping_workspace = (
            attn_metadata.decode_shard_mapping_workspace
        )
        shard_counts_workspace = (
            attn_metadata.decode_shard_counts_workspace
        )
        if any(
            value is None
            for value in (
                row_req_indices,
                selected_packed,
                selected_counts,
                target_slots,
                local_to_union_workspace,
                shard_packed_workspace,
                shard_mapping_workspace,
                shard_counts_workspace,
            )
        ):
            raise RuntimeError("staged SFA request-union buffers are unavailable")
        outputs = self._cross_layer_pre_compute(
            hidden_states,
            kv_cache[0],
            kv_cache[1],
            kv_cache[2] if self.has_indexer else None,
            attn_metadata.cos,
            attn_metadata.sin,
            attn_metadata.slot_mapping,
            (attn_metadata.indexer_c8_slot_mapping
             if self.use_sparse_c8_indexer and attn_metadata.indexer_c8_slot_mapping is not None
             else attn_metadata.indexer_slot_mapping),
            attn_metadata.cum_query_lens,
            attn_metadata.seq_lens,
            (attn_metadata.indexer_c8_block_table
             if self.use_sparse_c8_indexer and attn_metadata.indexer_c8_block_table is not None
             else attn_metadata.indexer_block_table),
            remap_boundary,
            row_req_indices,
            attn_metadata.block_table,
            selected_packed,
            selected_counts,
            target_slots,
            local_to_union_workspace,
            shard_packed_workspace,
            shard_mapping_workspace,
            shard_counts_workspace,
            attn_metadata.resident_state_indices,
            attn_metadata.resident_state_generations,
            resident_reads=resident_reads,
            resident_writes=resident_writes,
            indexer_scale_cache=kv_cache[3] if self.has_indexer and self.use_sparse_c8_indexer else None,
            cp_query_lens=(attn_metadata.dsa_cp_context.actual_seq_lengths_query if self.dsa_cp_decoder else None),
            cp_key_lens=(attn_metadata.dsa_cp_context.actual_seq_lengths_key if self.dsa_cp_decoder else None),
            dcp=getattr(attn_metadata, "sfa_dcp", None),
            **({"query_ready": query_ready} if query_ready is not None else {}),
            **({"query_first": True} if query_first else {}),
        )
        dcp = getattr(attn_metadata, "sfa_dcp", None)
        if dcp is not None and (trace := getattr(self, "kv_hit_trace", None)) is not None:
            # Every layer reaches this point, including consumers that returned
            # early from pre-compute with a shared plan for their own KV.
            _, _, attention_slots, _, miss_counts, _ = outputs
            if graph_key.query_profile == StagedSFAQueryProfile.DECODE_BOUNDED:
                trace.query_rows(attention_slots, dcp.counts[:, 0], miss_counts, attn_metadata.cum_query_lens)
            else:
                trace.packed(attention_slots, dcp.counts[:, 0], miss_counts)
        if copy_bridge or dcp is None:
            # Ordinary SFA still needs contiguous query planes. A DCP full
            # graph packs projections directly into its all-gather input.
            outputs = self._copy_to_staged_sfa_bridge(hidden_states, outputs, copy_payload=copy_bridge)
        else:
            # Preserve startup shape/dtype validation and legacy capture
            # bindings; these buffers are not payloads of the full operator.
            self._ensure_staged_sfa_bridge_buffers(hidden_states)
        state.runtime = (
            layer_name,
            kv_cache,
            index_layer_name,
            index_enabled,
        )
        if is_dummy and context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            state.register(
                graph_key,
                self._staged_sfa_bridge_buffers if not copy_bridge else outputs,
                kv_cache,
                # Seal the shared top-k buffer address/layout whenever a graph
                # reads or writes it, so rebinding after capture fails closed.
                topk_buffer=(
                    self.topk_indices_buffer
                    if (not self.has_indexer or self.index_cache_enabled)
                    and self.topk_indices_buffer is not None
                    else None
                ),
            )
        return outputs

    @staticmethod
    def _layer_has_indexer_by_name(
        context: Any,
        attn_layer_name: str,
    ) -> bool:
        """Whether the layer owning ``attn_layer_name`` has a local indexer."""
        wrapper = context.no_compile_layers.get(
            attn_layer_name.rsplit(".attn", 1)[0]
        )
        if wrapper is None:
            return True
        return bool(getattr(wrapper, "mla_attn", None).impl.has_indexer)

    def cross_layer_lmcache_retrieve(
        self,
        layer_name: str,
        next_layer_name: str,
        selected_packed: torch.Tensor,
        selected_counts: torch.Tensor,
        target_slots: torch.Tensor,
        attn_metadata: M | None,
        context: Any,
    ) -> None:
        with _staged_sfa_profile_scope("sfa_cross_layer::lmcache_retrieve"):
            graph_key = getattr(context, "staged_sfa_graph_key", None)
            if attn_metadata is None or graph_key is None:
                return
            if getattr(context, "sfa_full_graph_active", False):
                if getattr(self, "_retrieval_overlap", None) is not None:
                    incoming, _ = self._shared_retrieval_edges()
                    if layer_name in incoming:
                        return  # Joined before this consumer's current-KV writes.
                capacity = graph_key.request_capacity
                self._full_graph_transfer.load(
                    selected_packed[:capacity], selected_counts[:capacity], target_slots[:capacity]
                )
                return
            if getattr(context, "staged_sfa_graph_dummy_run", False):
                if next_layer_name:
                    next_metadata = context.attn_metadata[next_layer_name]
                    _prepare_sfa_remap_boundary(
                        next_metadata,
                        next_metadata.req_ids,
                        is_dummy_run=True,
                        index_topk=self.index_topk,
                    )
                return
            route = context.staged_sfa_route
            state = self._staged_sfa_capture_state
            index_enabled = bool(state.runtime and state.runtime[3])
            producer_event = state.producer_event
            if producer_event is None:
                raise RuntimeError("staged SFA producer event was not initialized by eager warmup")
            # Graph A replays on the current stream. Record outside capture on
            # every handoff; an ExternalEvent recorded inside Graph A cannot
            # refresh host wait bookkeeping on replay or serve multiple waiters.
            producer_event.record(torch.npu.current_stream())
            attn_metadata.reshape_cache_event = producer_event
            request_ids = attn_metadata.decode_request_ids_compact
            if request_ids is None:
                raise RuntimeError("staged SFA request ids are unavailable")
            request_count = len(request_ids)
            graph_key = context.staged_sfa_graph_key
            wait_for_kv_layer_from_connector(
                layer_name,
                selected_tokens=selected_packed[:request_count],
                token_start_index=None,
                request_ids=request_ids,
                target_slot_mapping=target_slots[:request_count],
                selected_token_counts=selected_counts[:request_count],
                payload_event=producer_event,
            )
            if _LMCACHE_SPARSE_WAIT_SYNC_ONCE and not _lmcache_sparse_wait_sync_once_done:
                _sync_compute_stream_after_lmcache_sparse_wait()
            if next_layer_name:
                next_metadata = context.attn_metadata[next_layer_name]
                _prepare_sfa_remap_boundary(
                    next_metadata,
                    next_metadata.req_ids,
                    is_dummy_run=False,
                    index_topk=self.index_topk,
                    cached_tokens=route.frontiers,
                )
                if index_enabled and (
                    not self.index_cache_enabled
                    or self._layer_has_indexer_by_name(context, next_layer_name)
                ):
                    # Only producer layers own an indexer cache to wait for;
                    # shared consumers load no group-1 rows.
                    wait_for_kv_layer_from_connector(_dsa_indexer_layer_name(next_layer_name))

    def bootstrap_cross_layer(self, layer_name: str) -> None:
        """Prepare layer zero before the first captured island is launched."""
        with _staged_sfa_profile_scope("sfa_cross_layer::bootstrap"):
            context = get_forward_context()
            metadata = context.attn_metadata[layer_name]
            is_dummy = bool(getattr(context, "staged_sfa_graph_dummy_run", False))
            _prepare_sfa_remap_boundary(
                metadata,
                metadata.req_ids,
                is_dummy_run=is_dummy,
                index_topk=self.index_topk,
                cached_tokens=(
                    None
                    if is_dummy
                    else context.staged_sfa_route.frontiers
                ),
            )
            runtime = self._staged_sfa_capture_state.runtime
            if not is_dummy and runtime and runtime[2] is not None and runtime[3]:
                wait_for_kv_layer_from_connector(runtime[2])

    def cross_layer_graph_post(
        self,
        layer_name: str,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M | None,
        output: torch.Tensor,
        *,
        prefetch: tuple | None = None,
        query_gather=None,
    ) -> None:
        graph_key = getattr(get_forward_context(), "staged_sfa_graph_key", None)
        if attn_metadata is None or graph_key is None:
            return
        rows = self._cp_query_rows(graph_key.token_capacity)
        kv_cache, _, _ = self._cross_layer_kv_cache(layer_name, kv_cache)
        self._cross_layer_post_compute(
            ql_nope[:rows],
            q_pe[:rows],
            (self._cp_local(topk_indices[:graph_key.token_capacity], -1)
             if self.dsa_cp_decoder else topk_indices[:rows]),
            kv_cache[0],
            kv_cache[1],
            (attn_metadata.dsa_cp_context.actual_seq_lengths_query
             if self.dsa_cp_decoder else attn_metadata.cum_query_lens),
            (attn_metadata.dsa_cp_context.actual_seq_lengths_key
             if self.dsa_cp_decoder else attn_metadata.seq_lens),
            attn_metadata.block_table,
            output,
            trace_label="cross_layer",
            prefetch=prefetch,
            dcp=getattr(attn_metadata, "sfa_dcp", None),
            **({"query_gather": query_gather} if query_gather is not None else {}),
        )

    def submit_cross_layer_save(self) -> None:
        runtime = self._staged_sfa_capture_state.runtime
        if runtime is None:
            return
        layer_name, kv_cache, index_layer_name, index_enabled = runtime
        if self.dsa_shrink_latent and not _decode_step_needs_save():
            return
        maybe_save_kv_layer_to_connector(layer_name, [kv_cache[0], kv_cache[1]])
        if index_layer_name is not None and index_enabled:
            maybe_save_kv_layer_to_connector(index_layer_name, [kv_cache[2]])

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,  # query in unified attn
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        attn_metadata: M,
        need_gather_q_kv: bool = False,
        output: torch.Tensor | None = None,
        *,
        resident_reads: list[torch.Tensor] | None = None,
        resident_writes: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if attn_metadata is None:
            # Profiling run.
            if self.enable_dsa_cp_with_layer_shard and not _EXTRA_CTX.in_profile_run:
                for layer in self.layer_sharding_kwargs or []:
                    if is_hidden_layer(layer):
                        reach_layer_for_shard_weight_series(layer)
            return output.fill_(0)

        # A layer's KV remains in its bank after its SFA. Submit the prior
        # layer's save and N+2 load here, before this layer's first connector
        # wait. The name in save_operations identifies the source layer; no
        # separate model-layer cursor is needed to choose the transfer.
        transfer_context = (
            get_forward_context().additional_kwargs
            if self._layerwise_prefill_p_node
            else None
        )
        is_first_transfer_layer = transfer_context is not None and (
            f".layers.{self._first_layerwise_prefill_layer_index}."
            in f".{layer_name}"
        )
        if is_first_transfer_layer:
            # start_load_kv eagerly submits L1 before model execution so the
            # first SFA does not block on retriever/storage work.  Keep the
            # idempotent callback for connectors that prepare the window later.
            maybe_submit_layerwise_prefill_load(-1)
        pending_transfers = (
            transfer_context.pop("sfa_layerwise_prefill_pending", None)
            if transfer_context is not None
            else None
        )
        pending_transfer_names = (
            self._submit_sfa_layerwise_transfer_window(pending_transfers)
            if pending_transfers is not None
            else []
        )

        _dsa_prof.set_step_kind(attn_metadata.attn_state == AscendAttentionState.DecodeOnly)
        _sfa_t = _dsa_prof.begin("sfa_fwd")
        _is_pure_decode = attn_metadata.attn_state in (
            AscendAttentionState.DecodeOnly,
            AscendAttentionState.SpecDecoding,
        )
        dcp = getattr(attn_metadata, "sfa_dcp", None)
        _sparse_indices_padding_zeroed = False
        # Shared-indexer consumers have no sibling indexer cache registered;
        # only producer layers can resolve (and later save) the sibling name.
        index_layer_name = (
            _dsa_indexer_layer_name(layer_name)
            if self.dsa_offload_unbundle and self.has_indexer
            else None
        )
        index_lmcache_enabled = (
            self.dsa_offload_unbundle and index_layer_name is not None and _dsa_index_lmcache_enabled()
        )
        if self.dsa_offload_unbundle and self.has_indexer and len(kv_cache) < 3:
            # Un-bundled: the indexer key is its own KV group (DeepseekV32IndexerCache).
            # layer_name is the inner MLAAttention name (...self_attn.attn); the indexer
            # cache is the sibling ...self_attn.indexer.k_cache. Re-assemble a 3-tuple so
            # the indexer read/write (kv_cache[2]) work unchanged — both groups share the
            # request's block ids, so attn_metadata.block_table/slot_mapping address both.
            # NOTE: in two-group mode the indexer group has its own block table and
            # slot mapping; the shared-block assumption only applies to legacy layouts.
            # The indexer KV tensor is allocated once at startup; cache the ref to avoid a
            # per-layer no_compile_layers dict lookup + tuple rebuild on the decode path.
            _idx_t = getattr(self, "_dsa_idx_cache_t", None)
            if _idx_t is None:
                _fc_ub = get_forward_context()
                assert index_layer_name is not None
                _idx_name = index_layer_name
                _idx_cache = _fc_ub.no_compile_layers[_idx_name].kv_cache[_fc_ub.virtual_engine]
                _idx_t = _idx_cache[0] if isinstance(_idx_cache, (tuple, list)) else _idx_cache
                if self.use_sparse_c8_indexer:
                    if not isinstance(_idx_cache, (tuple, list)) or len(_idx_cache) != 2:
                        raise RuntimeError("Unbundled C8 indexer requires key and scale caches")
                    self._dsa_idx_scale_cache_t = _idx_cache[1]
                self._dsa_idx_cache_t = _idx_t
            kv_cache = (kv_cache[0], kv_cache[1], _idx_t)
            if self.use_sparse_c8_indexer:
                kv_cache += (self._dsa_idx_scale_cache_t,)

        cos = attn_metadata.cos
        sin = attn_metadata.sin
        if self.dsa_cp_decoder:
            cos, sin = self._cp_local(cos), self._cp_local(sin)
        slot_mapping = attn_metadata.slot_mapping
        # Once LMCache exposes an unbundled DSA index group, its block ids are
        # independent from the latent group's ids.  Falling back to latent
        # mappings here writes Group-1 index rows into the wrong address space
        # and can silently corrupt later prefix hits.
        if index_lmcache_enabled and (
            attn_metadata.indexer_slot_mapping is None
            or attn_metadata.indexer_block_table is None
        ):
            raise RuntimeError(
                "Unbundled two-group DSA requires both indexer_slot_mapping "
                "and indexer_block_table before cache write/read; refusing "
                f"the latent-address fallback for layer {layer_name}."
            )
        # Legacy single-group unbundled layouts intentionally share latent
        # block ids and therefore retain their original fallback.
        idx_slot_mapping = (
            attn_metadata.indexer_slot_mapping
            if attn_metadata.indexer_slot_mapping is not None
            else slot_mapping
        )
        if self.use_sparse_c8_indexer and attn_metadata.indexer_c8_slot_mapping is not None:
            idx_slot_mapping = attn_metadata.indexer_c8_slot_mapping
        slot_mapping_cp = None
        if self.enable_dsa_cp:
            assert attn_metadata.dsa_cp_context is not None
            slot_mapping_cp = attn_metadata.dsa_cp_context.slot_mapping_cp
            actual_seq_lengths_query = attn_metadata.dsa_cp_context.actual_seq_lengths_query
            actual_seq_lengths_key = attn_metadata.dsa_cp_context.actual_seq_lengths_key
        else:
            actual_seq_lengths_query = attn_metadata.cum_query_lens
            actual_seq_lengths_key = attn_metadata.seq_lens

        # Inputs and outputs may be padded for CUDA graphs
        num_input_tokens = attn_metadata.num_input_tokens
        output_padded = output

        # all-gather o_proj weight for prefill stage of PD mix node
        o_proj_full_handle = None
        # if is PD mix stage, using original TP o_proj weight, and also need to full gather for o_proj
        # weight for prefill stage.
        full_gather_o_proj_enabled = (
            self.enable_dsa_cp_with_o_proj_tp and not self.dsa_cp_decoder
            and attn_metadata.attn_state not in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}
        )

        if need_gather_q_kv and not self.enable_dsa_cp:
            hidden_states = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(hidden_states.contiguous(), True)

        # run mlapo ops when dsa-cp is disabled, and ensure that num_tokens satisfies the count limitation
        if self.enable_mlapo and num_input_tokens <= MLAPO_MAX_SUPPORTED_TOKENS:
            # MLAPO writes latent KV inside the fused projection.
            if self._layerwise_prefill_p_node:
                wait_for_kv_layer_from_connector(layer_name)
            hidden_states, ql_nope, q_pe, q_c = self._sfa_preprocess_with_mlapo(
                hidden_states=hidden_states,
                kv_cache=kv_cache,
                cos=cos,
                sin=sin,
                slot_mapping=slot_mapping,
                num_input_tokens=num_input_tokens,
            )
            if self.has_indexer:
                k_li, k_li_scale = self.indexer_select_pre_process(x=hidden_states, cos=cos, sin=sin)
            else:
                k_li, k_li_scale = None, None
        # native
        else:
            assert self.fused_qkv_a_proj is not None, "q lora is required for DSA."
            weight_prefetch_method = get_weight_prefetch_method()
            weight_prefetch_method.maybe_prefetch_mla_or_sla_weight_in_current_stream(
                inputs=self.fused_qkv_a_proj.weight, dependency=hidden_states
            )
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_no_split = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            assert self.q_a_layernorm is not None, "q_a_layernorm must be initialized"
            q_c = self.q_a_layernorm(q_c)

            if self.has_indexer:
                k_li, k_li_scale = self.indexer_select_pre_process(x=hidden_states, cos=cos, sin=sin)
            else:
                k_li, k_li_scale = None, None

            # Step B2: in compact-scratch mode the connector load is driven by
            # the post-indexer call (with selected_tokens). Calling here too
            # would advance the per-request layerwise retriever TWICE per layer
            # (this one with a dense arange) and desync it — skip whenever the
            # batch has decode rows (mixed steps included).
            if dcp is None and not (self.dsa_shrink_latent and attn_metadata.num_decode_tokens > 0):
                wait_for_kv_layer_from_connector(layer_name)

            if self.enable_dsa_cp:
                assert slot_mapping_cp is not None
                k_pe, k_nope = self.exec_kv(
                    kv_no_split,
                    cos,
                    sin,
                    kv_cache,
                    slot_mapping_cp,
                    attn_metadata,
                    )
            else:
                _fc = get_forward_context()
                _dsa_mgr_xkv = getattr(_fc, "dsa_offload_manager", None)
                if self.dsa_offload_free_paged and _dsa_mgr_xkv is not None:
                    # FREE_PAGED (prefill + decode): write latent into the PagedLatentPool
                    # (not the 1-block dummy kv_cache[0]/[1]); the op writes
                    # ckv_cache/k_cache at the pool's own slots. positions = arange(ctx,
                    # ctx+qlen) per request handles both prefill chunks and decode (qlen=1).
                    # HW-VERIFY: pool tensors are paged-layout for the op.
                    _qsl = torch.cat([attn_metadata.cum_query_lens.new_zeros(1), attn_metadata.cum_query_lens])
                    _ctx = attn_metadata.seq_lens - (_qsl[1:] - _qsl[:-1])
                    with _dsa_prof.section("exec_kv_slots"):
                        _pslots, _pknope, _pkpe = _dsa_mgr_xkv.pool_exec_kv_slots(
                            layer_name,
                            _fc.dsa_req_ids,
                            _qsl,
                            _ctx,
                            decode=attn_metadata.attn_state == AscendAttentionState.DecodeOnly,
                        )
                    with _dsa_prof.section("exec_kv_op"):
                        k_pe, k_nope = self.exec_kv(
                            kv_no_split,
                            cos,
                            sin,
                            (_pknope, _pkpe),
                            _pslots,
                            attn_metadata,
                            )
                else:
                    with _dsa_prof.section("exec_kv"):
                        k_pe, k_nope = self.exec_kv(
                            kv_no_split,
                            cos,
                            sin,
                            kv_cache,
                            slot_mapping,
                            attn_metadata,
                            )

            if self.enable_dsa_cp:
                assert k_pe is not None
                assert k_nope is not None
                async_op = self.enable_dsa_cp_with_layer_shard or full_gather_o_proj_enabled
                # support all_gather kv async for communication calculation overlap
                # Shared-consumer layers have no lightning-indexer key; gather
                # only the latent planes for them.
                if not self.has_indexer:
                    fused_kv_no_split, kv_ag_handle = all_gather_async(
                        torch.cat(
                            [
                                k_pe.view(-1, k_pe.shape[-1]),
                                k_nope.view(-1, k_nope.shape[-1]),
                            ],
                            dim=1,
                        ),
                        get_tp_group(),
                        async_op=async_op,
                    )
                elif not self.use_sparse_c8_indexer:
                    assert k_li is not None
                    fused_kv_no_split, kv_ag_handle = all_gather_async(
                        torch.cat(
                            [
                                k_pe.view(-1, k_pe.shape[-1]),
                                k_nope.view(-1, k_nope.shape[-1]),
                                k_li.view(-1, k_li.shape[-1]),
                            ],
                            dim=1,
                        ),
                        get_tp_group(),
                        async_op=async_op,
                    )
                else:
                    # due to different dtypes, we have to split commu pass
                    assert k_li_scale is not None
                    fused_kv_no_split, _ = all_gather_async(
                        torch.cat(
                            [
                                k_pe.view(-1, k_pe.shape[-1]),
                                k_nope.view(-1, k_nope.shape[-1]),
                            ],
                            dim=1,
                        ),
                        get_tp_group(),
                        async_op=async_op,
                    )
                    k_li, _ = all_gather_async(
                        k_li,
                        get_tp_group(),
                        async_op=async_op,
                    )
                    k_li_scale, kv_ag_handle = all_gather_async(
                        k_li_scale,
                        get_tp_group(),
                        async_op=async_op,
                    )

            ql_nope, q_pe = self._q_proj_and_k_up_proj(q_c)
            q_pe = self.rope_single(q_pe, cos, sin)

            if self.enable_dsa_cp:
                if kv_ag_handle is not None:
                    kv_ag_handle.wait()

                if self.enable_dsa_cp_with_layer_shard:
                    for layer in self.layer_sharding_kwargs or []:
                        if is_hidden_layer(layer):
                            reach_layer_for_shard_weight_series(layer)
                elif full_gather_o_proj_enabled:
                    _, o_proj_full_handle = all_gather_async(
                        self.o_proj_tp_weight, get_tp_group(), output=AscendSFAImpl.o_proj_full_pool
                    )

                if kv_cache is not None:
                    assert fused_kv_no_split is not None
                    if not self.has_indexer:
                        k_pe, k_nope = fused_kv_no_split.split(
                            [self.qk_rope_head_dim, self.kv_lora_rank], dim=-1
                        )
                    elif not self.use_sparse_c8_indexer:
                        k_pe, k_nope, k_li = fused_kv_no_split.split(
                            [self.qk_rope_head_dim, self.kv_lora_rank, self.head_dim], dim=-1
                        )
                    else:
                        k_pe, k_nope = fused_kv_no_split.split([self.qk_rope_head_dim, self.kv_lora_rank], dim=-1)
                    k_nope = k_nope.view(k_nope.shape[0], 1, -1)
                    k_pe = k_pe.view(k_pe.shape[0], 1, -1)
                    DeviceOperator.reshape_and_cache(
                        key=k_nope[: attn_metadata.num_actual_tokens],
                        value=k_pe[: attn_metadata.num_actual_tokens],
                        key_cache=kv_cache[0],
                        value_cache=kv_cache[1],
                        slot_mapping=slot_mapping[: attn_metadata.num_actual_tokens],
                    )

            if self.has_indexer:
                assert k_li is not None

        if kv_cache is not None and self.is_kv_producer:
            # The producer-side save event guards the latent reshape too, so it
            # must be recorded even on shared-consumer layers (no indexer KV).
            attn_metadata.reshape_cache_event = torch.npu.Event()
            if not self.has_indexer:
                attn_metadata.reshape_cache_event.record()

        if kv_cache is not None and self.has_indexer:
            assert k_li is not None
            if index_lmcache_enabled:
                # A cold shared-cache decode needs prompt index rows before
                # top-k selection. The group-1 wait is a no-op when resident
                # and does not advance the group-0 latent-layer cursor.
                with _dsa_prof.section("lmc_index_retrieve"):
                    wait_for_kv_layer_from_connector(index_layer_name)

            # Match the latent-group write above: graph/speculative batches
            # may pad both ``k_li`` and ``indexer_slot_mapping`` to
            # ``num_input_tokens``.  Padding slots are not cache ownership and
            # may be -1 or stale graph-buffer values, so they must never reach
            # the persistent model-visible indexer cache.
            actual_tokens = attn_metadata.num_actual_tokens
            index_slots = idx_slot_mapping[:actual_tokens]
            keys = k_li[:actual_tokens].view(-1, k_li.shape[-1])
            key_cache = kv_cache[2].view(-1, keys.shape[-1])
            key_slots = index_slots
            mask_indexer_writes = dcp is not None and dcp.mask_indexer_writes
            if mask_indexer_writes:
                # Draft rejection leaves -1 slots. ScatterNdUpdate requires
                # in-bounds indices, so alias them with idempotent writes.
                key_slots, keys = self._mask_staged_index_scatter_padding(
                    index_slots, keys, index_slots, key_cache,
                )
            torch_npu.npu_scatter_nd_update_(
                key_cache, key_slots.view(-1, 1), keys,
            )  # b, s, n, d
            if self.use_sparse_c8_indexer:
                assert len(kv_cache) == 4
                assert k_li_scale is not None
                scales = k_li_scale[:actual_tokens].view(-1, k_li_scale.shape[-1])
                scale_cache = kv_cache[3].view(-1, scales.shape[-1])
                scale_slots = index_slots
                if mask_indexer_writes:
                    scale_slots, scales = self._mask_staged_index_scatter_padding(
                        index_slots, scales, index_slots, scale_cache,
                    )
                torch_npu.npu_scatter_nd_update_(
                    scale_cache, scale_slots.view(-1, 1), scales,
                )
            if self.is_kv_producer:
                attn_metadata.reshape_cache_event.record()

        with _dsa_prof.section("indexer"):
            if self.skip_topk:
                # Reuse the current batch's top-k from the shared buffer:
                # GLM-5.2 shared consumers (no local Indexer) and runtime
                # IndexCache skip layers (GLM-5.1, indexer still present).
                topk_indices = self._get_indexcache_topk_indices(
                    attn_metadata.num_input_tokens if self.dsa_cp_decoder else hidden_states.shape[0]
                )
            else:
                if not self.has_indexer:
                    raise RuntimeError(
                        "skip_topk is False but indexer is None. "
                        f"layer_name={self.layer_name}."
                    )
                topk_indices = self.indexer_select_post_process(
                    x=hidden_states,
                    q_c=q_c,
                    kv_cache=kv_cache,
                    attn_metadata=attn_metadata,
                    cos=cos,
                    sin=sin,
                    actual_seq_lengths_query=actual_seq_lengths_query,
                    actual_seq_lengths_key=actual_seq_lengths_key,
                )
                if self.dsa_cp_decoder:
                    topk_indices = self._cp_global_topk(topk_indices, attn_metadata.num_input_tokens)
                if self._layerwise_prefill_p_node and index_lmcache_enabled:
                    record_layerwise_prefill_bank_use(index_layer_name)
                if self.index_cache_enabled:
                    # Publish this batch's top-k so downstream skip layers
                    # read it from the stable shared buffer.
                    self._update_indexcache_topk_indices(topk_indices)
            if self._layerwise_prefill_p_node and self.skip_topk and index_lmcache_enabled:
                record_layerwise_prefill_bank_use(index_layer_name)

        # DSA Step B2 (compact-scratch decode): the indexer just produced topk.
        # Remap LMCache-selected entries to compact scratch rows [0..n_ret)
        # (the request's first ceil(k/block_size) latent blocks) and have
        # LMCache scatter exactly those tokens into scratch. Live-cache entries
        # keep their absolute positions and are read in place via the same
        # block table. Decode-window mode uses current_window_start as the
        # cache boundary instead of prompt_len.
        # All fixed-shape device math — no D2H sync. No-op without a connector.
        if (
            dcp is None
            and self.dsa_shrink_latent
            and attn_metadata.split_boundary is not None
            and attn_metadata.num_decode_tokens > 0
            and attn_metadata.need_sparse_lmcache_payload
        ):
            # _split_boundary is per row. Decode rows start at prompt length by
            # default; decode-window mode replaces it with current_window_start.
            # Prefill/padding rows carry 0 and stay untouched, so this also
            # covers mixed chunked-prefill + decode steps.
            # The packed front-list only feeds LMCache's selected_tokens; skip building
            # it (and its scatter) when no v1 connector will consume it (profiling /
            # no-offload runs). Production with an LMCache connector is unchanged.
            _need_packed = attn_metadata.need_sparse_lmcache_payload
            _topk_rows = int(topk_indices.shape[0])
            _split_boundary = attn_metadata.split_boundary
            _decode_window_size = _decode_window_save_window_size()
            _cached_split_boundary = attn_metadata.decode_split_boundary
            if (
                _cached_split_boundary is not None
                and _cached_split_boundary.shape == _split_boundary.shape
                and _cached_split_boundary.device == _split_boundary.device
                and _cached_split_boundary.dtype == _split_boundary.dtype
            ):
                _split_boundary = _cached_split_boundary
            else:
                _lmcache_cached_tokens = _resolve_sparse_cached_tokens_by_request(
                    attn_metadata,
                    attn_metadata.req_ids,
                )
                request_ids_value = attn_metadata.req_ids
                request_ids = (
                    list(request_ids_value)
                    if request_ids_value is not None
                    else []
                )
                if len(request_ids) != len(_lmcache_cached_tokens):
                    raise RuntimeError(
                        "DSA remap request IDs differ from resolved boundaries: "
                        f"{len(request_ids)} != {len(_lmcache_cached_tokens)}"
                    )
                if _lmcache_cached_tokens is not None or _decode_window_size > 0:
                    _split_boundary = _update_dsa_split_boundary_in_place(
                        attn_metadata,
                        _lmcache_cached_tokens,
                        _decode_window_size,
                    )
                else:
                    # Connector frontier expansion is step metadata, not layer
                    # data. Reuse it for every remaining SFA layer in this step.
                    attn_metadata.decode_split_boundary = _split_boundary
            _row_req_indices = attn_metadata.decode_req_indices
            if _row_req_indices is None:
                raise RuntimeError("DSA union remap requires row request indices")
            _selected_token_counts = attn_metadata.decode_selected_counts
            _staged_mtp = _fixed_staged_decode_mtp(
                attn_metadata.decode_req_indices_cpu,
                int(attn_metadata.block_table.shape[0]),
                _topk_rows,
                pure_decode=_is_pure_decode,
            )
            with _dsa_prof.section("prepare_sparse_indices"):
                (
                    topk_indices,
                    _sel_packed,
                    _selected_token_counts,
                    _target_slot_mapping,
                ) = self._prepare_decode_sparse_indices(
                    topk_indices,
                    _split_boundary,
                    _row_req_indices,
                    attn_metadata.block_table,
                    attn_metadata.decode_selected_tokens,
                    attn_metadata.decode_selected_counts,
                    attn_metadata.decode_target_slot_mapping,
                    attn_metadata.resident_state_indices,
                    attn_metadata.resident_state_generations,
                    local_to_union_workspace=(
                        attn_metadata.decode_union_mapping_workspace
                        if _staged_mtp is not None
                        else None
                    ),
                    shard_packed_workspace=(
                        attn_metadata.decode_shard_packed_workspace
                        if _staged_mtp is not None
                        else None
                    ),
                    shard_mapping_workspace=(
                        attn_metadata.decode_shard_mapping_workspace
                        if _staged_mtp is not None
                        else None
                    ),
                    shard_counts_workspace=(
                        attn_metadata.decode_shard_counts_workspace
                        if _staged_mtp is not None
                        else None
                    ),
                    staged_mtp=_staged_mtp,
                    need_packed=_need_packed,
                    clear_invalid_rows=_is_pure_decode,
                    resident_reads=resident_reads,
                    resident_writes=resident_writes,
                )
            _sparse_indices_padding_zeroed = _is_pure_decode
            if _sel_packed is not None:
                _selected_for_wait = _sel_packed
                _target_slot_mapping_for_wait = _target_slot_mapping
                _request_ids_for_wait = attn_metadata.decode_request_ids_compact
                _wait_fn = wait_for_kv_layer_from_connector
                with _dsa_prof.section("lmc_retrieve"):
                    _wait_fn(
                        layer_name,
                        selected_tokens=_selected_for_wait,
                        target_slot_mapping=_target_slot_mapping_for_wait,
                        request_ids=_request_ids_for_wait,
                        selected_token_counts=_selected_token_counts,
                    )

                if _LMCACHE_SPARSE_WAIT_SYNC_ONCE and not _lmcache_sparse_wait_sync_once_done:
                    _sync_compute_stream_after_lmcache_sparse_wait()

        # DSA latent KV offload (GLM5.1), single-card native non-CP path only:
        #   * prefill steps  -> store this layer's prompt latent, use native attention;
        #   * DecodeOnly step -> gather indexer-selected latent into the A1 scratch and
        #     run sparse attention against it. With ASSERT_PARITY, also run the native
        #     path and log the max-abs output diff, driving generation with the native
        #     result so a wrong scratch path can't corrupt output. Falls back to native
        #     when disabled or on unsupported paths (CP / sparse-c8 / mlapo).
        _dsa_fc = get_forward_context()
        _dsa_mgr = getattr(_dsa_fc, "dsa_offload_manager", None)
        _dsa_adapter = getattr(_dsa_fc, "dsa_adapter_cache", None)
        _dsa_on_native_path = not (self.enable_mlapo and num_input_tokens <= MLAPO_MAX_SUPPORTED_TOKENS)
        _dsa_supported = (
            _dsa_mgr is not None and not self.enable_dsa_cp and not self.use_sparse_c8_indexer and _dsa_on_native_path
        )
        # Adapter latent cache (separate flag). Needs per-request ids in the forward
        # context (absent in dummy/profile runs -> skip -> native).
        _adapter_supported = (
            _dsa_adapter is not None
            and getattr(_dsa_fc, "dsa_req_ids", None) is not None
            and not self.enable_dsa_cp
            and not self.use_sparse_c8_indexer
            and _dsa_on_native_path
        )
        if _dsa_mgr is not None and not _dsa_supported:
            # One-time heads-up if offload is enabled but this path can't use it, so a
            # missing [DSA-PARITY] log on the box is self-explanatory.
            logger.warning_once(
                "[DSA] latent offload enabled but inactive on this path "
                f"(dsa_cp={self.enable_dsa_cp}, sparse_c8={self.use_sparse_c8_indexer}, "
                f"mlapo_native={_dsa_on_native_path}); using native attention."
            )

        attn_output = None
        if dcp is not None:
            with _dsa_prof.section("fa"):
                attn_output = self._execute_native_dcp_attention(
                    layer_name, ql_nope, q_pe, kv_cache, topk_indices, attn_metadata, dcp
                )
            _dsa_prof.step()
        elif _adapter_supported:
            # Adapter-backed latent hot cache: FA reads the resident pool in place
            # (zero-copy), the adapter owns residency (hit/miss) + eviction.
            _ac = _dsa_adapter
            _req_ids_a = _dsa_fc.dsa_req_ids
            _kn_a = k_nope.reshape(-1, self.kv_lora_rank)
            _kp_a = k_pe.reshape(-1, self.qk_rope_head_dim)
            if attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                with _dsa_prof.section("ad_prep"):
                    # computed per layer (fresh): a cross-layer memo of these went
                    # stale on batch changes (wrong size) and bought no TPOT, so it was
                    # removed -- correctness over a non-win micro-opt.
                    _req_slots_a = _ac.req_slots_tensor(_req_ids_a)
                    _cur_pos_a = (attn_metadata.seq_lens.to(torch.long) - 1).tolist()
                    _topk2d = topk_indices[:, 0, :] if topk_indices.dim() == 3 else topk_indices
                with _dsa_prof.section("ad_insert"):
                    _insert_meta_op = False
                    for _b in range(len(_req_ids_a)):
                        # insert this step's generated token (one row per request);
                        # returns True only when it ran adapter metadata kernels (new
                        # block: load + mark_dirty) -- the only thing that races.
                        _insert_meta_op |= _ac.insert_decode_token(
                            layer_name, _req_ids_a[_b], int(_cur_pos_a[_b]), _kn_a[_b], _kp_a[_b]
                        )
                # WORKAROUND: the adapter's native metadata kernels (mark_dirty / load)
                # don't order with retrieve's load
                # on the device -> retrieve reads torn slot metadata -> bad slot ->
                # block_table OOB -> device hang. mark_dirty is once-per-block now, so
                # only block-allocation steps run those kernels; sync ONLY then. Normal
                # in-block steps do an ordered pool write and need no sync. Remove
                # entirely once the native kernels enforce their own device-side order.
                if _insert_meta_op and hasattr(torch, "npu"):
                    torch.npu.synchronize()
                with _dsa_prof.section("ad_retrieve"):
                    _res_a = _ac.retrieve(layer_name, _req_slots_a, _topk2d)
                with _dsa_prof.section("ad_fa"):
                    adapter_out = self._execute_sparse_flash_attention_process(
                        ql_nope,
                        q_pe,
                        kv_cache,
                        _res_a.sparse_indices.unsqueeze(1),
                        attn_metadata,
                        actual_seq_lengths_query,
                        _res_a.seq_lens,
                        kv_override=_res_a.knope_pool,
                        key_rope_override=_res_a.kpe_pool,
                        block_table_override=_res_a.block_table,
                        layer_name=layer_name,
                        trace_label="adapter",
                    )
                with _dsa_prof.section("ad_release"):
                    _ac.release_after_fa(layer_name, _res_a.loaded_ids)
                _dsa_prof.step()
                attn_output = adapter_out
            else:
                # prefill: store this layer's prompt latent into the adapter backend so
                # decode-time retrieve can fetch prefill-selected blocks; attention
                # itself uses the native prefill path (attn_output stays None).
                _qsl_a = torch.cat([attn_metadata.cum_query_lens.new_zeros(1), attn_metadata.cum_query_lens])
                _ctx_a = attn_metadata.seq_lens - (_qsl_a[1:] - _qsl_a[:-1])
                _ac.store_prefill(layer_name, _req_ids_a, _qsl_a, _ctx_a, _kn_a, _kp_a)

        if attn_output is None and _dsa_supported:
            from vllm_ascend.distributed.kv_transfer.sparse_offload import sfa_hooks as _dsa_hooks

            _block_size = kv_cache[0].shape[1]
            # latent for this step's tokens comes straight from exec_kv's return
            # (is_output_kv=True), aligned with token order — no paged read-back, so this
            # no longer depends on the latent being resident in the paged cache (10b).
            _kn = k_nope.reshape(-1, self.kv_lora_rank)
            _kp = k_pe.reshape(-1, self.qk_rope_head_dim)
            if attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                # store this step's token into the growing decode pool, then gather the
                # selected latent (prefill from LMCache, decode from pool) into scratch.
                _cur_pos = attn_metadata.seq_lens.to(torch.long) - 1
                with _dsa_prof.section("gather"):
                    s_knope, s_kpe, c_idx, s_bt, s_kv = _dsa_hooks.gather_decode(
                        _dsa_mgr,
                        layer_name,
                        _dsa_fc.dsa_req_ids,
                        topk_indices,
                        _dsa_fc.dsa_prompt_lens,
                        _cur_pos,
                        _block_size,
                        _kn,
                        _kp,
                        store_current=not self.dsa_offload_free_paged,
                    )
                # kernel expects sparse_indices as 3-D [num_tokens, 1, topk].
                with _dsa_prof.section("kernel"):
                    scratch_out = self._execute_sparse_flash_attention_process(
                        ql_nope,
                        q_pe,
                        kv_cache,
                        c_idx.unsqueeze(1),
                        attn_metadata,
                        actual_seq_lengths_query,
                        s_kv,
                        kv_override=s_knope,
                        key_rope_override=s_kpe,
                        block_table_override=s_bt,
                        layer_name=layer_name,
                        trace_label="lmcache_scratch",
                    )
                _dsa_prof.step()
                attn_output = scratch_out
            else:
                # prefill: (1) offload prompt latent to LMCache; (2) ALSO scatter it into
                # the self-managed PagedLatentPool and run prefill attention from the pool
                # (Route 1 / R1b). The vLLM paged latent is still written by the op, so
                # the parity path can compare pool-attn vs native-paged-attn.
                _qsl = torch.cat([attn_metadata.cum_query_lens.new_zeros(1), attn_metadata.cum_query_lens])
                _ctx = attn_metadata.seq_lens - (_qsl[1:] - _qsl[:-1])
                _dsa_hooks.store_prefill(_dsa_mgr, layer_name, _dsa_fc.dsa_req_ids, _qsl, _ctx, _kn, _kp)
                _dsa_mgr.populate_pool_layer(_dsa_fc.dsa_req_ids, layer_name, _qsl, _ctx, _kn, _kp)
                _p_knope, _p_kpe, _p_bt = _dsa_mgr.pool_attn_args(
                    layer_name, _dsa_fc.dsa_req_ids, attn_metadata.block_table.shape[1]
                )
                pool_out = self._execute_sparse_flash_attention_process(
                    ql_nope,
                    q_pe,
                    kv_cache,
                    topk_indices,
                    attn_metadata,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    kv_override=_p_knope,
                    key_rope_override=_p_kpe,
                    block_table_override=_p_bt,
                    layer_name=layer_name,
                    trace_label="pool_prefill",
                    padding_rows_zeroed=_sparse_indices_padding_zeroed,
                )
                attn_output = pool_out

        if attn_output is None:
            if (selected_kv := getattr(attn_metadata, "selected_kv", None)) is not None:
                selected_kv.load(layer_name, topk_indices, kv_cache, attn_metadata)
            with _dsa_prof.section("fa"):
                attn_output = self._execute_sparse_flash_attention_process(
                    ql_nope,
                    q_pe,
                    kv_cache,
                    topk_indices,
                    attn_metadata,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    layer_name=layer_name,
                    trace_label="native",
                    padding_rows_zeroed=_sparse_indices_padding_zeroed,
                )
            # one step per layer-call on the native (user) path so the profiler
            # logs mean ms/layer-call periodically (mirrors the manager path).
            _dsa_prof.step()

        if self._layerwise_prefill_p_node:
            record_layerwise_prefill_bank_use(layer_name)
        if (selected_kv := getattr(attn_metadata, "selected_kv", None)) is not None:
            selected_kv.prefetch_next(layer_name, attn_metadata)

        # Offload to LMCache. Legacy un-bundled connectors save only the
        # latent (k_nope, k_pe). Connectors declaring DSA index LMCache support
        # also save the sibling indexer layer whenever that path is enabled.
        # Shrink-latent decode skips callbacks when neither a window nor an
        # explicit save needs them. P-node banks must still save and advance
        # their load cursor: a one-token prefill tail (and its MTP forward)
        # can also carry DecodeOnly/SpecDecoding attention metadata.
        save_operations: list[tuple[str, list[torch.Tensor]]] = []
        if self._layerwise_prefill_p_node:
            if self.dsa_offload_unbundle and len(kv_cache) >= 2:
                save_operations.append((layer_name, [kv_cache[0], kv_cache[1]]))
                if (
                    len(kv_cache) >= 3
                    and index_layer_name is not None
                    and index_lmcache_enabled
                ):
                    save_operations.append((index_layer_name, [kv_cache[2]]))
            else:
                save_operations.append((layer_name, list(kv_cache)))

        use_layerwise_transfer_window = (
            self._layerwise_prefill_p_node
            and bool(save_operations)
            and layerwise_prefill_transfer_window_supported()
        )
        is_last_transfer_layer = use_layerwise_transfer_window and (
            (
                self._last_layerwise_prefill_layer
                if self.layer_name is not None
                else f".layers.{self._last_layerwise_prefill_layer_index}." in f".{layer_name}"
            )
            or (self._layerwise_prefill_mtp and getattr(get_forward_context(), "is_draft_model", False))
        )

        if self.enable_dsa_cp_with_o_proj_tp and use_layerwise_transfer_window:
            raise RuntimeError(
                "Layerwise-prefill transfer overlap is incompatible with "
                "the SFA context-parallel o_proj path"
            )

        # The final target layer and each one-layer MTP forward have no N+1
        # callback in their context. Submit their saves here, instead of leaving
        # the MTP save in a discarded context and relying on storer drain later.
        final_transfer_names: list[str] = []
        if is_last_transfer_layer:
            if pending_transfers is not None:
                self._finish_sfa_layerwise_transfer_window(
                    pending_transfers, pending_transfer_names
                )
                pending_transfers = None
            final_transfer_names = self._submit_sfa_layerwise_transfer_window(
                save_operations
            )

        attn_output = self._v_up_proj(attn_output)
        weight_prefetch_method = get_weight_prefetch_method()
        weight_prefetch_method.maybe_prefetch_mla_or_sla_weight_in_current_stream(
            inputs=self.o_proj.weight,
            dependency=attn_output,
            max_size=MAX_O_PROJ_PREFETCH_SIZE,
            linear_layer=self.o_proj,
        )

        if self.enable_dsa_cp_with_o_proj_tp:
            # When using SFA-CP with pd mixed, o_proj has two cases:
            # 1. prefill: o_proj is a TP weight, we need to all-gather o_proj weight to switch TP=1.
            # 2. decode: all-to-all the hidden_state before the o_proj forward.
            result, require_o_proj_forward = self._handle_o_proj_weight_switch_and_forward(
                attn_output=attn_output,
                output=output,
                o_proj_full_handle=o_proj_full_handle,
                should_shard_weight=full_gather_o_proj_enabled,
            )
            if not require_o_proj_forward:
                _dsa_prof.end(_sfa_t)
                return result
            attn_output = result

        if self.enable_dsa_cp_strict_accuracy:
            send = (
                attn_output.view(-1, self.tp_size, self.num_heads * self.v_head_dim)
                .permute(1, 0, 2)
                .reshape(-1, self.num_heads * self.v_head_dim)
            )

            attn_output = torch.empty_like(send)
            torch.distributed.all_to_all_single(attn_output, send, group=get_tp_group().device_group)

        if use_layerwise_transfer_window:
            output[...] = self.o_proj(attn_output)[0]
            if pending_transfers is not None:
                self._finish_sfa_layerwise_transfer_window(
                    pending_transfers, pending_transfer_names
                )
            if is_last_transfer_layer:
                self._finish_sfa_layerwise_transfer_window(
                    save_operations, final_transfer_names
                )
            else:
                if transfer_context is None:
                    transfer_context = get_forward_context().additional_kwargs
                transfer_context["sfa_layerwise_prefill_pending"] = save_operations
        else:
            # Keep legacy/non-P connector ordering unchanged.
            output[...] = self.o_proj(attn_output)[0]
            if pending_transfers is not None:
                self._finish_sfa_layerwise_transfer_window(
                    pending_transfers, pending_transfer_names
                )
            if not self._layerwise_prefill_p_node:
                _skip_decode_save = self.dsa_shrink_latent and _is_pure_decode and not _decode_step_needs_save()
                if not _skip_decode_save:
                    if self.dsa_offload_unbundle and len(kv_cache) >= 2:
                        save_operations.append((layer_name, [kv_cache[0], kv_cache[1]]))
                        if len(kv_cache) >= 3 and index_layer_name is not None and index_lmcache_enabled:
                            save_operations.append((index_layer_name, [kv_cache[2]]))
                    else:
                        save_operations.append((layer_name, list(kv_cache)))
            self._submit_sfa_save_operations(save_operations)

        _dsa_prof.end(_sfa_t)
        return output_padded
