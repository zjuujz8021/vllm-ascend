"""Sorted-shard sparse-cache planner for decode-only compact scratch.

* MTP=1 partitions and sorts the already-unique row without deduplication.
* MTP=2 partitions, sorts, and deduplicates the two rows shard-locally.
* no pre-resident slot mapping is calculated.
* each sort/union AIV also intersects exactly one resident token shard.

All persistent state and launch workspaces are allocated by Python before
graph capture. The hot path only invokes custom NPU operators.
"""

from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np
import torch

RESIDENT_COUNT_CACHELINE_INTS = 16
RESIDENT_GENERATION_CACHELINE_LONGS = 8
INDEX_TOPK = 2048
MAX_INT16_SCRATCH_CAPACITY = 1 << 15
MAX_RESIDENT_SHARDS = 8
RESIDENT_READ_PROBE_DEBUG_INTS = 4 + 7 * MAX_RESIDENT_SHARDS
RESIDENT_FINALIZE_DEBUG_INTS = 16
DEFAULT_RESIDENT_SHARDS_PER_ROW = 4
MAX_RESIDENT_SHARDS_PER_ROW = 4


@lru_cache(maxsize=1)
def configure_resident_kernels() -> bool:
    """Select serving kernels once before capture, never in the decode path."""
    from vllm_ascend import envs

    query_membership = envs.VLLM_ASCEND_DSA_RESIDENT_QUERY_MEMBERSHIP
    try:
        configure = torch.ops._C_ascend.configure_dsa_resident_exact_kernels
    except AttributeError as exc:
        raise RuntimeError(
            "Rebuild the vLLM-Ascend serving extension to select resident kernels"
        ) from exc
    if query_membership and not (
        hasattr(torch.ops._C_ascend, "npu_dsa_resident_membership_union_")
        and hasattr(torch.ops._C_ascend, "npu_dsa_resident_membership_plan_")
    ):
        raise RuntimeError("Rebuild the vLLM-Ascend serving extension to use resident query membership")
    configure(envs.VLLM_ASCEND_DSA_RESIDENT_EXACT_KERNELS)
    configure_dcp = getattr(torch.ops._C_ascend, "configure_dsa_resident_dcp_free_slots", None)
    free_slots = envs.VLLM_ASCEND_DSA_DCP_FREE_SLOT_FIRST
    if configure_dcp is not None:
        configure_dcp(free_slots)
    elif free_slots:
        raise RuntimeError("Rebuild the vLLM-Ascend serving extension to use DCP free-slot-first residency")
    return query_membership


def resident_shard_count(
    mtp: int,
    shards_per_row: int = DEFAULT_RESIDENT_SHARDS_PER_ROW,
) -> int:
    """Resolve the request-wide shard count from one row partition setting."""
    if mtp not in (1, 2):
        raise ValueError("sorted resident path supports only MTP=1 or MTP=2")
    if (
        shards_per_row < 1
        or shards_per_row > MAX_RESIDENT_SHARDS_PER_ROW
        or shards_per_row & (shards_per_row - 1)
    ):
        raise ValueError(
            "resident shards_per_row must be a power of two from 1 to 4"
        )
    return mtp * shards_per_row


def _resolve_resident_shard_count(
    mtp: int,
    shard_count: int | None,
) -> int:
    default = resident_shard_count(mtp)
    if shard_count is None:
        return default
    if (
        shard_count < 1
        or shard_count > MAX_RESIDENT_SHARDS
        or shard_count & (shard_count - 1)
    ):
        raise ValueError("resident shard count must be a power of two from 1 to 8")
    return shard_count


@dataclass
class SortedResidentState:
    """Single-copy sorted ``(token, slot)`` state for graph-safe decode."""

    tokens: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor
    generations: torch.Tensor
    dummy_state_base: int


def _rank_positions(start: int, end: int, block: int, world: int, rank: int, capacity: int) -> np.ndarray:
    """Enumerate only this rank's recoverable rows in a block-cyclic global interval."""
    if start >= end:
        return np.empty(0, dtype=np.int64)
    cycles, tails = np.divmod(np.array([start, end], dtype=np.int64), block * world)
    local_start, local_end = cycles * block + np.clip(tails - rank * block, 0, block)
    local = np.arange(max(local_start, local_end - capacity), local_end)
    blocks, offsets = np.divmod(local, block)
    return (blocks * world + rank) * block + offsets


def _packed_destinations(count: int, block_size: int, block_ids: np.ndarray) -> tuple[int, ...]:
    pages, offsets = np.divmod(np.arange(count), block_size)
    return tuple((block_ids[pages].astype(np.int64) * block_size + offsets).tolist())


def prompt_tail_layout(
    prompt_len: int, frontier: int, window: int, capacity: int, block_size: int,
    world_size: int, rank: int, block_ids: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Map recoverable, rank-owned suffix rows to the supplied destination pages."""
    positions = _rank_positions(
        max(0, prompt_len - window), min(prompt_len, frontier), block_size, world_size, rank, capacity,
    )
    return tuple(positions.tolist()), _packed_destinations(len(positions), block_size, block_ids)


class FixedPromptRanges(NamedTuple):
    """Global interval bounds and rank-local slot offsets in native descriptor order."""

    tail_start: int
    tail_end: int
    tail_bias: int
    head_end: int
    head_bias: int


def fixed_prompt_layout(
    prompt_len: int, frontier: int, window: int, block_size: int, world_size: int, rank: int,
    block_ids: np.ndarray, first_slot: int, *, max_rows: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], FixedPromptRanges]:
    """Pack this rank's first prompt block and suffix in the fixed pages."""
    available_end = min(prompt_len, frontier)
    head_budget = min(window, block_size)
    head_end = min(available_end, head_budget) if rank == 0 else 0
    tail_budget = window - head_budget
    tail_start = max(head_budget, prompt_len - tail_budget)
    if max_rows is not None:
        head_end = min(head_end, max_rows)
        tail_budget = min(tail_budget, max_rows - head_end)
    tail = _rank_positions(tail_start, available_end, block_size, world_size, rank, tail_budget)
    positions = (*range(head_end), *tail.tolist())
    # The planner sees absolute token positions. After DCP ownership filtering
    # its rank-local token index plus the appropriate bias is a logical HBM slot.
    tail_first = tail_end = tail_bias = 0
    if tail.size:
        tail_first, tail_end = int(tail[0]), int(tail[-1]) + 1
        local_first = tail_first // (block_size * world_size) * block_size + tail_first % block_size
        tail_bias = first_slot + head_end - local_first
    ranges = FixedPromptRanges(tail_first, tail_end, tail_bias, head_end, first_slot if head_end else 0)
    return positions, _packed_destinations(len(positions), block_size, block_ids), ranges


def publish_fixed_prompt(
    states: tuple[SortedResidentState, ...], state_row: int, generation: int,
    ranges: FixedPromptRanges,
) -> None:
    """Publish copied head/tail intervals to the resident planner on this stream."""
    # Lanes 1:7 are consumed by the resident planner. Lane 0 belongs to the
    # independently evictable scratch map, which may still be cold.
    descriptor = torch.tensor(
        (generation, *ranges), dtype=torch.int64, device=states[0].generations.device,
    )
    for state in states:
        state.generations[state_row, 1:7].copy_(descriptor)


def seed_prompt_tail(
    states: tuple[SortedResidentState, ...], state_row: int, generation: int, positions: tuple[int, ...],
) -> None:
    """Publish sorted membership for already copied KV, before the first planner launch."""
    tokens = np.asarray(positions, dtype=np.int32)
    layouts = {}
    for state in states:
        shard_count = state.tokens.shape[1]
        if shard_count not in layouts:
            # The native planner partitions global positions by token % shards.
            # A slot stored here is relative to this request's scratch prefix.
            shards = tokens % shard_count
            counts = np.bincount(shards, minlength=shard_count).astype(np.int32)
            shape = (shard_count, int(counts.max()))
            packed_tokens = np.zeros(shape, dtype=np.int32)
            packed_slots = np.zeros(shape, dtype=np.int16)
            for shard, count in enumerate(counts):
                slots = np.flatnonzero(shards == shard)
                packed_tokens[shard, :count] = tokens[slots]
                packed_slots[shard, :count] = slots
            layouts[shard_count] = tuple(
                torch.from_numpy(array).to(state.tokens.device, non_blocking=True)
                for array in (packed_tokens, packed_slots, counts)
            )
        new_tokens, new_slots, counts = layouts[shard_count]
        width = new_tokens.shape[1]
        state.tokens[state_row, :, :width].copy_(new_tokens)
        state.slots[state_row, :, :width].copy_(new_slots)
        state.counts[state_row, :, 0].copy_(counts)
        state.generations[state_row, 0] = generation


@dataclass
class SortedResidentWorkspace:
    """Every temporary and output used by the sorted resident path."""

    shard_packed: torch.Tensor
    shard_mapping: torch.Tensor
    shard_counts: torch.Tensor
    prior_slots: torch.Tensor
    shard_miss_tokens: torch.Tensor
    shard_miss_positions: torch.Tensor
    shard_evictable_slots: torch.Tensor
    miss_tokens: torch.Tensor
    miss_counts: torch.Tensor
    target_slots: torch.Tensor


@dataclass(frozen=True, slots=True)
class ResidentDcpLayout:
    """Rank-local live origins and cacheline-separated SFA row counts."""

    world_size: int
    rank: int
    live_origins: torch.Tensor
    selected_counts: torch.Tensor


@dataclass
class SharedResidentPlan:
    """Runner-owned common-slot plan; only the first member advances state."""

    members: tuple[str, ...]
    state: SortedResidentState
    workspace: SortedResidentWorkspace
    topk: torch.Tensor
    mtp: int
    block_size: int
    active: bool = False
    bounded: bool = False
    attention_topk: torch.Tensor | None = field(init=False, default=None)
    workspace_views: dict[int, SortedResidentWorkspace] = field(init=False)
    plans: dict[int, tuple[torch.Tensor, ...]] = field(init=False)
    reads: list[torch.Tensor] = field(init=False)
    writes: list[torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        self.workspace_views = {
            n: sorted_resident_workspace_prefix(self.workspace, n)
            for n in range(1, self.workspace.miss_tokens.shape[0] + 1)
        }
        self.plans = {
            n: (self.topk[: n * self.mtp], w.miss_tokens, w.miss_counts[:, 0], w.target_slots)
            for n, w in self.workspace_views.items()
        }
        self.reads = list(self.plans[len(self.plans)])
        self.writes = [self.topk] + [
            value
            for owner in (self.state, self.workspace)
            for value in vars(owner).values()
            if isinstance(value, torch.Tensor)
        ]
        if self.bounded:
            # Packed planner rows and native attention rows have different
            # ordering for mixed Q1/Q2. Only full-graph groups need this buffer.
            self.attention_topk = torch.empty_like(self.topk)
            self.reads.append(self.attention_topk)
            self.writes.append(self.attention_topk)

    def attention_plan(
        self, requests: int, tokens: int, reads: list[torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, ...]:
        """Read the producer-restored bounded plan, preserving padded counts."""
        if self.attention_topk is None or not 0 < tokens <= self.attention_topk.shape[0]:
            raise RuntimeError("bounded shared resident attention storage is unavailable")
        values = self.reads if reads is None else reads
        return (values[-1][:tokens], *(t[:requests] for t in values[1:4]))

    def planner_storage(
        self, writes: list[torch.Tensor], requests: int
    ) -> tuple[SortedResidentState, SortedResidentWorkspace]:
        """Bind the operator's explicit tensors, including functionalized inputs."""
        _, tokens, slots, counts, generations, *scratch = writes[:-1] if self.bounded else writes
        return (
            SortedResidentState(tokens, slots, counts, generations, self.state.dummy_state_base),
            sorted_resident_workspace_prefix(SortedResidentWorkspace(*scratch), requests),
        )


def allocate_sorted_resident_state(
    state_capacity: int,
    max_active_requests: int,
    mtp: int,
    *,
    device: torch.device,
    shard_count: int | None = None,
) -> SortedResidentState:
    """Allocate persistent sorted state plus request-private dummy rows."""
    if state_capacity < max_active_requests:
        raise ValueError("state capacity must cover every active request")
    shard_count = _resolve_resident_shard_count(mtp, shard_count)
    scratch_capacity = mtp * INDEX_TOPK
    state_rows = state_capacity + max_active_requests
    return SortedResidentState(
        tokens=torch.empty(
            (state_rows, shard_count, scratch_capacity),
            dtype=torch.int32,
            device=device,
        ),
        slots=torch.empty(
            (state_rows, shard_count, scratch_capacity),
            dtype=torch.int16,
            device=device,
        ),
        counts=torch.zeros(
            (
                state_rows,
                shard_count,
                RESIDENT_COUNT_CACHELINE_INTS,
            ),
            dtype=torch.int32,
            device=device,
        ),
        generations=torch.full(
            (state_rows, RESIDENT_GENERATION_CACHELINE_LONGS),
            -1,
            dtype=torch.int64,
            device=device,
        ),
        dummy_state_base=state_capacity,
    )


def allocate_sorted_resident_workspace(
    request_count: int,
    mtp: int,
    *,
    device: torch.device,
    shard_count: int | None = None,
) -> SortedResidentWorkspace:
    """Allocate fixed-address workspaces for MTP=1 or MTP=2."""
    if request_count <= 0:
        raise ValueError("request count must be positive")
    shard_count = _resolve_resident_shard_count(mtp, shard_count)
    capacity = mtp * INDEX_TOPK
    shard_shape = (request_count, shard_count, capacity)
    count_shape = (
        request_count,
        shard_count,
        RESIDENT_COUNT_CACHELINE_INTS,
    )
    return SortedResidentWorkspace(
        shard_packed=torch.empty(shard_shape, dtype=torch.int32, device=device),
        shard_mapping=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_counts=torch.zeros(count_shape, dtype=torch.int32, device=device),
        prior_slots=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_miss_tokens=torch.empty(shard_shape, dtype=torch.int32, device=device),
        shard_miss_positions=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_evictable_slots=torch.empty(shard_shape, dtype=torch.int16, device=device),
        miss_tokens=torch.empty(
            (request_count, capacity),
            dtype=torch.int32,
            device=device,
        ),
        miss_counts=torch.zeros(
            (request_count, RESIDENT_COUNT_CACHELINE_INTS),
            dtype=torch.int32,
            device=device,
        ),
        target_slots=torch.empty(
            (request_count, capacity),
            dtype=torch.int64,
            device=device,
        ),
    )


def sorted_resident_workspace_prefix(
    workspace: SortedResidentWorkspace,
    request_count: int,
) -> SortedResidentWorkspace:
    """Return aligned contiguous prefix views for the active request count."""
    if request_count <= 0 or request_count > workspace.shard_packed.shape[0]:
        raise ValueError(
            "active sorted-resident request count is out of range: "
            f"{request_count} not in [1, {workspace.shard_packed.shape[0]}]"
        )
    return SortedResidentWorkspace(
        shard_packed=workspace.shard_packed[:request_count],
        shard_mapping=workspace.shard_mapping[:request_count],
        shard_counts=workspace.shard_counts[:request_count],
        prior_slots=workspace.prior_slots[:request_count],
        shard_miss_tokens=workspace.shard_miss_tokens[:request_count],
        shard_miss_positions=workspace.shard_miss_positions[:request_count],
        shard_evictable_slots=workspace.shard_evictable_slots[:request_count],
        miss_tokens=workspace.miss_tokens[:request_count],
        miss_counts=workspace.miss_counts[:request_count],
        target_slots=workspace.target_slots[:request_count],
    )


def prepare_resident_sharded_union_(
    topk_indices: torch.Tensor,
    split_boundary: torch.Tensor,
    row_req_indices: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    mtp: int,
    query_membership: bool = False,
    fixed_prompt: bool = False,
    dcp: ResidentDcpLayout | None = None,
) -> None:
    """Create sorted shards and intersect them with resident state."""
    resident_shard_count(mtp)
    try:
        if dcp is not None:
            op = partial(
                torch.ops._C_ascend.npu_dsa_resident_dcp_union_,
                dcp_size=dcp.world_size,
                dcp_rank=dcp.rank,
            )
        elif fixed_prompt:
            op = torch.ops._C_ascend.npu_dsa_resident_fixed_union_
        elif query_membership:
            op = torch.ops._C_ascend.npu_dsa_resident_membership_union_
        else:
            op = torch.ops._C_ascend.npu_dsa_resident_sharded_union_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the selected resident union; rebuild the extension"
        ) from error
    op(
        topk_indices,
        split_boundary,
        row_req_indices,
        workspace.shard_packed,
        workspace.shard_mapping,
        workspace.shard_counts,
        request_state_indices,
        request_state_generations,
        state.tokens,
        state.slots,
        state.counts,
        state.generations,
        workspace.prior_slots,
        workspace.shard_miss_tokens,
        workspace.shard_miss_positions,
        workspace.shard_evictable_slots,
        mtp,
        state.dummy_state_base,
    )


def _run_sorted_resident_plan_(
    op,
    topk_indices: torch.Tensor,
    request_block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
) -> None:
    op(
        topk_indices,
        workspace.shard_packed,
        workspace.shard_mapping,
        workspace.shard_counts,
        request_block_table,
        request_state_indices,
        request_state_generations,
        state.tokens,
        state.slots,
        state.counts,
        state.generations,
        workspace.prior_slots,
        workspace.shard_miss_tokens,
        workspace.shard_miss_positions,
        workspace.shard_evictable_slots,
        workspace.miss_tokens,
        workspace.miss_counts,
        workspace.target_slots,
        block_size,
        state.dummy_state_base,
    )


def prepare_sorted_resident_cache_(
    topk_indices: torch.Tensor,
    request_block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run state planning followed by the standalone vector remap."""
    prepare_sorted_resident_cache_no_remap_(
        topk_indices,
        request_block_table,
        request_state_indices,
        request_state_generations,
        state,
        workspace,
        block_size=block_size,
    )
    remap_sorted_resident_cache_(topk_indices, workspace)
    return (
        workspace.miss_tokens,
        workspace.miss_counts[:, 0],
        workspace.target_slots,
    )


def prepare_sorted_resident_cache_no_remap_(
    topk_indices: torch.Tensor,
    request_block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign misses and update resident state without remapping top-k."""
    try:
        plan_op = torch.ops._C_ascend.npu_dsa_resident_sorted_plan_no_remap_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the no-remap sorted resident planner; rebuild the extension"
        ) from error
    _run_sorted_resident_plan_(
        plan_op,
        topk_indices,
        request_block_table,
        request_state_indices,
        request_state_generations,
        state,
        workspace,
        block_size=block_size,
    )
    return (
        workspace.miss_tokens,
        workspace.miss_counts[:, 0],
        workspace.target_slots,
    )


def remap_sorted_resident_cache_(
    topk_indices: torch.Tensor,
    workspace: SortedResidentWorkspace,
) -> None:
    """Apply the standalone shard-local-rank to resident-slot remap."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_sorted_remap_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the standalone sorted resident remap; rebuild the extension"
        ) from error
    op(
        topk_indices,
        workspace.shard_mapping,
        workspace.shard_counts,
        workspace.prior_slots,
    )


def prepare_sorted_resident_cache_fused_(
    topk_indices: torch.Tensor,
    request_block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
    query_membership: bool = False,
    fixed_prompt: bool = False,
    dcp: ResidentDcpLayout | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the production fused state update and top-k remap."""
    try:
        if dcp is not None:
            op = partial(
                torch.ops._C_ascend.npu_dsa_resident_dcp_plan_,
                fused_remap=True,
                live_origins=dcp.live_origins,
                selected_counts=dcp.selected_counts,
                dcp_size=dcp.world_size,
                dcp_rank=dcp.rank,
            )
        elif fixed_prompt:
            op = torch.ops._C_ascend.npu_dsa_resident_fixed_plan_
        elif query_membership:
            op = torch.ops._C_ascend.npu_dsa_resident_membership_plan_
        else:
            op = torch.ops._C_ascend.npu_dsa_resident_sorted_plan_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the fused sorted resident planner; rebuild the extension"
        ) from error
    _run_sorted_resident_plan_(
        op,
        topk_indices,
        request_block_table,
        request_state_indices,
        request_state_generations,
        state,
        workspace,
        block_size=block_size,
    )
    return (
        workspace.miss_tokens,
        workspace.miss_counts[:, 0],
        workspace.target_slots,
    )


def coordinate_sorted_resident_finalize_(
    workspace: SortedResidentWorkspace,
) -> None:
    """Compute only request-global shard prefixes and allocation counts."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_finalize_coordinator_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the resident finalize coordinator; rebuild the extension"
        ) from error
    op(workspace.shard_counts, workspace.miss_counts)


def run_sharded_resident_finalize_(
    request_block_table: torch.Tensor,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
) -> None:
    """Self-coordinate, assign slots, and emit LMCache payloads by shard."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_sharded_finalize_worker_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the sharded resident finalize worker; rebuild the extension"
        ) from error
    op(
        workspace.shard_counts,
        workspace.prior_slots,
        workspace.shard_miss_tokens,
        workspace.shard_miss_positions,
        workspace.shard_evictable_slots,
        workspace.miss_tokens,
        workspace.miss_counts,
        workspace.target_slots,
        request_block_table,
        block_size,
    )


def prepare_sorted_resident_cache_coordinated_(
    topk_indices: torch.Tensor,
    request_block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the experimental self-coordinating two-kernel planner."""
    run_sharded_resident_finalize_(
        request_block_table,
        workspace,
        block_size=block_size,
    )
    debug_sorted_resident_update_only_(
        topk_indices,
        request_state_indices,
        request_state_generations,
        state,
        workspace,
    )
    return (
        workspace.miss_tokens,
        workspace.miss_counts[:, 0],
        workspace.target_slots,
    )


def probe_sorted_resident_reads_(
    workspace: SortedResidentWorkspace,
    debug_info: torch.Tensor,
    prior_readback: torch.Tensor,
) -> None:
    """Test-only: publish the finalize kernel's GM-to-UB input view."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_sorted_read_probe_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the sorted resident read probe; rebuild the extension"
        ) from error
    op(
        workspace.shard_counts,
        workspace.prior_slots,
        debug_info,
        prior_readback,
    )


def debug_sorted_resident_finalize_only_(
    request_block_table: torch.Tensor,
    workspace: SortedResidentWorkspace,
    *,
    block_size: int,
    debug_info: torch.Tensor | None = None,
    debug_stage: int = 0,
) -> None:
    """Test-only: run the exact finalize kernel without state update/remap."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_sorted_finalize_debug_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the sorted resident finalize debug op; rebuild the extension"
        ) from error
    if debug_info is None:
        debug_info = workspace.miss_counts
    op(
        workspace.shard_packed,
        workspace.shard_counts,
        workspace.prior_slots,
        workspace.shard_miss_tokens,
        workspace.shard_miss_positions,
        workspace.shard_evictable_slots,
        workspace.miss_tokens,
        workspace.miss_counts,
        workspace.target_slots,
        request_block_table,
        debug_info,
        block_size,
        debug_stage,
    )


def debug_sorted_resident_update_only_(
    topk_indices: torch.Tensor,
    request_state_indices: torch.Tensor,
    request_state_generations: torch.Tensor,
    state: SortedResidentState,
    workspace: SortedResidentWorkspace,
) -> None:
    """Benchmark-only: run the exact production state-update/remap kernel."""
    try:
        op = torch.ops._C_ascend.npu_dsa_resident_sorted_update_debug_
    except AttributeError as error:
        raise RuntimeError(
            "vllm_ascend_C does not expose the sorted resident update debug op; rebuild the extension"
        ) from error
    op(
        topk_indices,
        workspace.shard_packed,
        workspace.shard_mapping,
        workspace.shard_counts,
        workspace.prior_slots,
        request_state_indices,
        request_state_generations,
        state.tokens,
        state.slots,
        state.counts,
        state.generations,
        state.dummy_state_base,
    )
