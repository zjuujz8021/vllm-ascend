import numpy as np
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
    allocate_sorted_resident_state,
    allocate_sorted_resident_workspace,
    prompt_tail_layout,
    resident_shard_count,
    seed_prompt_tail,
    sorted_resident_workspace_prefix,
)


@pytest.mark.parametrize("world", [1, 4, 8])
def test_prewarm_layout_uses_existing_pages_and_stripe_owner(world):
    prompt_len, frontier, window, capacity, block = 10003, 9960, 385, 200, 128
    pages = np.array([93, 7])
    for rank in range(world):
        positions, physical = prompt_tail_layout(prompt_len, frontier, window, capacity, block, world, rank, pages)
        expected = [t for t in range(prompt_len - window, frontier) if t // block % world == rank][-capacity:]
        assert list(positions) == expected
        assert list(physical) == [pages[i // block] * block + i % block for i in range(len(expected))]
    assert prompt_tail_layout(prompt_len, 8000, window, capacity, block, world, 0, pages) == ((), ())


def test_prewarm_resident_metadata_records_global_positions_and_local_slots():
    states = [allocate_sorted_resident_state(2, 2, 2, device=torch.device("cpu"), shard_count=n)
              for n in (1, 4, 8)]
    positions = (384, 385, 386, 400, 896)
    for state in states:
        state.counts[1, :, 0] = 97  # Row previously belonged to a different request.
    seed_prompt_tail(states, 1, 21, positions)
    for state in states:
        actual = {}
        for shard, count in enumerate(state.counts[1, :, 0].tolist()):
            tokens = state.tokens[1, shard, :count].tolist()
            assert tokens == sorted(t for t in positions if t % state.tokens.shape[1] == shard)
            actual.update(zip(tokens, state.slots[1, shard, :count].tolist(), strict=True))
        assert actual == dict(zip(positions, range(len(positions)), strict=True))
        assert state.generations[1, 0].item() == 21
        assert state.generations[0, 0].item() == -1


@pytest.mark.parametrize(
    "mtp,capacity,shard_count,shard_count_override",
    [
        (1, 2048, 4, None),
        (1, 2048, 1, 1),
        (1, 2048, 2, 2),
        (1, 2048, 4, 4),
        (2, 4096, 8, None),
        (2, 4096, 2, 2),
        (2, 4096, 4, 4),
        (2, 4096, 8, 8),
    ],
)
def test_sorted_resident_allocations_are_cacheline_partitioned(
    mtp, capacity, shard_count, shard_count_override
):
    requests = 3
    state = allocate_sorted_resident_state(
        requests,
        requests,
        mtp,
        device=torch.device("cpu"),
        shard_count=shard_count_override,
    )
    workspace = allocate_sorted_resident_workspace(
        requests,
        mtp,
        device=torch.device("cpu"),
        shard_count=shard_count_override,
    )

    assert state.tokens.shape == (
        2 * requests,
        shard_count,
        capacity,
    )
    assert state.slots.shape == state.tokens.shape
    assert state.counts.shape == (
        2 * requests,
        shard_count,
        16,
    )
    assert state.generations.shape == (2 * requests, 8)
    assert state.dummy_state_base == requests
    assert workspace.shard_packed.shape == (
        requests,
        shard_count,
        capacity,
    )
    assert workspace.shard_mapping.shape == workspace.shard_packed.shape
    assert workspace.shard_mapping.dtype == torch.int16
    assert workspace.prior_slots.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_tokens.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_tokens.dtype == torch.int32
    assert workspace.shard_miss_positions.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_positions.dtype == torch.int16
    assert workspace.shard_evictable_slots.shape == workspace.shard_packed.shape
    assert workspace.shard_evictable_slots.dtype == torch.int16
    assert not hasattr(workspace, "assigned_slots")
    assert not hasattr(workspace, "overwritten_slots")
    assert workspace.shard_counts.shape == (requests, shard_count, 16)
    assert workspace.miss_counts.shape == (requests, 16)
    assert state.tokens.data_ptr() % 64 == 0
    assert state.slots.data_ptr() % 64 == 0
    assert state.counts.data_ptr() % 64 == 0
    assert workspace.shard_packed.data_ptr() % 64 == 0
    assert workspace.shard_mapping.data_ptr() % 64 == 0
    assert workspace.shard_counts.data_ptr() % 64 == 0
    assert state.tokens.stride(1) * state.tokens.element_size() % 64 == 0
    assert state.slots.stride(1) * state.slots.element_size() % 64 == 0
    assert workspace.shard_mapping.stride(1) * workspace.shard_mapping.element_size() % 64 == 0
    assert workspace.prior_slots.stride(1) * workspace.prior_slots.element_size() % 64 == 0
    assert workspace.shard_miss_tokens.stride(1) * workspace.shard_miss_tokens.element_size() % 64 == 0
    assert workspace.shard_miss_positions.stride(1) * workspace.shard_miss_positions.element_size() % 64 == 0
    assert workspace.shard_evictable_slots.stride(1) * workspace.shard_evictable_slots.element_size() % 64 == 0


@pytest.mark.parametrize(
    "mtp,shards_per_row,expected",
    [
        (1, 1, 1),
        (1, 2, 2),
        (1, 4, 4),
        (2, 1, 2),
        (2, 2, 4),
        (2, 4, 8),
    ],
)
def test_sorted_resident_resolves_shards_per_row(
    mtp, shards_per_row, expected
):
    assert resident_shard_count(mtp, shards_per_row) == expected


def test_sorted_resident_defaults_to_four_shards_per_row():
    assert resident_shard_count(1) == 4
    assert resident_shard_count(2) == 8


def test_sorted_resident_rejects_unsupported_mtp_and_state_size():
    with pytest.raises(ValueError, match="MTP=1 or MTP=2"):
        allocate_sorted_resident_workspace(1, 3, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="cover every active request"):
        allocate_sorted_resident_state(
            1,
            2,
            1,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="MTP=1 or MTP=2"):
        resident_shard_count(3)
    for shards_per_row in (0, 3, 8):
        with pytest.raises(ValueError, match="power of two from 1 to 4"):
            resident_shard_count(1, shards_per_row)
    with pytest.raises(ValueError, match="power of two from 1 to 8"):
        allocate_sorted_resident_workspace(
            1,
            2,
            device=torch.device("cpu"),
            shard_count=16,
        )


@pytest.mark.parametrize("mtp", [1, 2])
def test_sorted_resident_workspace_prefix_keeps_fixed_storage(mtp):
    workspace = allocate_sorted_resident_workspace(
        4,
        mtp,
        device=torch.device("cpu"),
    )
    active = sorted_resident_workspace_prefix(workspace, 2)

    assert active.shard_packed.shape[0] == 2
    assert active.miss_tokens.shape[0] == 2
    assert active.target_slots.shape[0] == 2
    assert active.shard_packed.data_ptr() == workspace.shard_packed.data_ptr()
    assert active.miss_tokens.data_ptr() == workspace.miss_tokens.data_ptr()
    assert active.target_slots.data_ptr() == workspace.target_slots.data_ptr()
    assert active.shard_packed.is_contiguous()
    assert active.prior_slots.data_ptr() % 64 == 0
    assert active.shard_miss_tokens.data_ptr() == workspace.shard_miss_tokens.data_ptr()
    assert active.shard_miss_positions.data_ptr() == workspace.shard_miss_positions.data_ptr()
    assert active.shard_evictable_slots.data_ptr() == workspace.shard_evictable_slots.data_ptr()

    with pytest.raises(ValueError, match="out of range"):
        sorted_resident_workspace_prefix(workspace, 0)
    with pytest.raises(ValueError, match="out of range"):
        sorted_resident_workspace_prefix(workspace, 5)
