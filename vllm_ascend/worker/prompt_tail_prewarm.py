# SPDX-License-Identifier: Apache-2.0
"""Find the recoverable prompt range for each non-DCP scratch prewarm."""

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAMetadata,
    _decode_window_save_window_size,
    _fixed_staged_decode_mtp,
)
from vllm_ascend.attention.utils import staged_sfa_metadata_sparse_route, unwrap_staged_sfa_connector_metadata
from vllm_ascend.utils import StagedSFARouteAction


def non_dcp_prompt_tail_frontiers(runner, scheduler_output, staged_sfa_route, attn_metadata) -> dict[str, int]:
    """Return an exclusive end per request, using only host-side step metadata."""
    if not isinstance(attn_metadata, dict):
        return {}
    common = next((value for value in attn_metadata.values() if isinstance(value, AscendSFAMetadata)), None)
    if common is None:
        return {}
    requests = runner.input_batch.req_ids[:runner.input_batch.num_reqs]
    if staged_sfa_route.action == StagedSFARouteAction.STAGED:
        frontiers = staged_sfa_route.frontiers
    else:
        # Generic mixed prefill and decode can overwrite scratch without tracking
        # its contents. Only seed a layout that consumes sorted resident state.
        if not (common.need_sparse_lmcache_payload and common.num_decode_tokens and common.split_boundary is not None):
            return {}
        width = _fixed_staged_decode_mtp(
            common.decode_req_indices_cpu,
            common.block_table.shape[0],
            common.num_input_tokens,
            pure_decode=common.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding),
        )
        if width != runner.decode_threshold:
            return {}
        metadata = unwrap_staged_sfa_connector_metadata(scheduler_output.kv_connector_metadata)
        reason, frontiers, _ = staged_sfa_metadata_sparse_route(metadata, requests)
        if not reason.has_valid_frontiers:
            return {}

    result = {}
    window = _decode_window_save_window_size()
    for row, (req_id, end) in enumerate(zip(requests, frontiers, strict=True)):
        if window:
            # Mirror SFA's effective remap boundary when decode-window saves are enabled.
            pos = max(0, int(runner.seq_lens.np[row]) - 1)
            end = min(end, pos // window * window)
        if end >= runner._resident_scratch_capacity:
            result[req_id] = end
    return result
