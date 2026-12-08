# SPDX-License-Identifier: Apache-2.0
"""Qualify the actual serving extension; run policies in separate processes."""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu", reason="serving kernels require CANN/torch-npu")

from vllm_ascend import envs
from vllm_ascend.distributed.kv_transfer.sparse_offload import resident_sorted_cache as resident
from vllm_ascend.utils import enable_custom_op

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "benchmarks/ops/resident_kernel_experiment"))
import benchmark_dcp as benchmark  # noqa: E402 -- reuse the standalone oracle
from dcp_workload import cold_case, make_trace  # noqa: E402
from resident_experiment import _put_state, assert_result, make_case, membership_reference, reference  # noqa: E402


def serving_run(case, world, rank, policy, *, fixed_prompt=False):
    state = resident.SortedResidentState(
        case["state_tokens"], case["state_slots"], case["state_counts"], case["state_generations"], case.dummy_base
    )
    workspace = resident.SortedResidentWorkspace(*case.tensors[3:6], *case.tensors[12:19])
    dcp = resident.ResidentDcpLayout(world, rank, *case.tensors[20:22]) if world > 1 else None
    resident.prepare_resident_sharded_union_(
        case["topk"],
        case["boundary"],
        case["row_requests"],
        case["request_states"],
        case["request_generations"],
        state,
        workspace,
        mtp=case.mtp,
        query_membership=True,
        fixed_prompt=fixed_prompt,
        dcp=dcp,
    )
    resident.prepare_sorted_resident_cache_fused_(
        case["topk"],
        case["block_table"],
        case["request_states"],
        case["request_generations"],
        state,
        workspace,
        block_size=128,
        query_membership=True,
        fixed_prompt=fixed_prompt,
        dcp=dcp,
    )


@pytest.fixture(scope="module")
def policy():
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    assert enable_custom_op(), "rebuild the serving extension"
    resident.configure_resident_kernels()
    return int(envs.VLLM_ASCEND_DSA_DCP_FREE_SLOT_FIRST)


@pytest.mark.parametrize("world,rank", [(2, 1), (4, 2), (8, 0), (8, 7)])
def test_serving_stateful_graph_replay(monkeypatch, policy, world, rank):
    monkeypatch.setattr(benchmark, "run", serving_run)
    trace = make_trace(requests=2, steps=24, world=world, rank=rank)
    benchmark.validate(cold_case(2, 65536), trace, world, rank, policy, "npu")


@pytest.mark.parametrize("world,rank", [(1, 0), (8, 7)])
def test_prompt_tail_first_planner_step(policy, world, rank):
    prompt = 65621
    source = cold_case(1, prompt - 1)
    positions, destinations = resident.prompt_tail_layout(
        prompt, prompt - 1, 1024, source.capacity, 128, world, rank, source["block_table"][0].numpy()
    )
    cold_token = rank * 128
    source["topk"].fill_(-1)
    source["topk"][:, 0, :3] = torch.tensor([positions[-1], positions[0], cold_token])
    if world > 1:
        source["topk"][:, 0, 3] = ((rank + 1) % world) * 128
    actual = source.clone("npu")
    state = resident.SortedResidentState(
        actual["state_tokens"], actual["state_slots"], actual["state_counts"], actual["state_generations"],
        actual.dummy_base,
    )
    resident.seed_prompt_tail(
        (state,), int(source["request_states"][0]), int(source["request_generations"][0]), positions
    )
    serving_run(actual, world, rank, policy)
    assert actual["topk"][0, 0, 3].item() == -1
    assert actual["miss_counts"][0, 0].item() == 1
    assert actual["miss_tokens"][0, 0].item() == cold_token
    # Attention uses request-local offsets, while the H2D copy uses physical slots.
    slots = actual["topk"][0, 0, :3].tolist()
    physical = {int(source["block_table"][0, slot // 128]) * 128 + slot % 128 for slot in slots}
    assert physical == {destinations[-1], destinations[0], actual["target_slots"][0, 0].item()}


@pytest.mark.parametrize("occupancy", [2047, 2048, 2049, 4095, 4096])
def test_serving_skew_capacity_and_generation(monkeypatch, policy, occupancy):
    monkeypatch.setattr(benchmark, "run", serving_run)
    snapshot = cold_case(1, 1 << 20)
    tokens = [t for t in range(1 << 20) if t // 128 % 8 == 0 and t % 8 == 0]
    _put_state(snapshot, 0, dict(zip(tokens[:occupancy], reversed(range(occupancy)), strict=True)))
    snapshot["topk"].fill_(-1)
    snapshot["topk"][:, 0, :64] = torch.tensor(tokens[occupancy - 32 : occupancy + 32])
    trace = torch.stack([snapshot["topk"].clone()] * 3)
    benchmark.validate(snapshot, trace, 8, 0, policy, "npu")
    snapshot["request_generations"].add_(1)
    snapshot["row_requests"][1] = -1
    benchmark.validate(snapshot, trace, 8, 0, policy, "npu")


def test_serving_dcp1_remains_old_policy(policy):
    snapshot = cold_case(1, 65536)
    _put_state(snapshot, 0, {t: t for t in range(512)})
    snapshot["topk"].copy_(make_trace(steps=2)[0])
    # The candidate's setting must have no effect on the non-DCP membership op.
    expected = membership_reference(snapshot, reference(snapshot)[0])
    actual = snapshot.clone("npu")
    serving_run(actual, 1, 0, policy)
    torch.npu.synchronize()
    assert_result(actual, expected, membership=True)


def test_serving_live_tokens_and_foreign_owner_filter(policy):
    snapshot = cold_case(1, 65536)
    snapshot["topk"].fill_(-1)
    snapshot["topk"][:, 0, :4] = torch.tensor([0, 128, 65536, 65664])
    actual = snapshot.clone("npu")
    serving_run(actual, 8, 0, policy)
    torch.npu.synchronize()
    assert actual.tensors[21][:, 0].cpu().tolist() == [2, 2]
    assert actual["topk"][:, 0, :3].cpu().tolist() == [[0, 12288, -1]] * 2
    assert actual["miss_counts"][0, 0].item() == 1
    assert actual["miss_tokens"][0, 0].item() == 0


def _assert_fixed_attention_parity(source, fixed, positions, destinations, live, world, rank, policy):
    block = 128
    device = fixed["topk"].device
    baseline = source.clone("cpu")
    fixed_start = source.capacity // block
    live_start = source.tensors[20].item() // block
    table = source["block_table"]
    baseline.tensors[19] = torch.cat((table[:, :fixed_start], table[:, live_start:]), dim=1)
    baseline.tensors[20].fill_(source.capacity)
    baseline = baseline.clone(device)
    serving_run(baseline, world, rank, policy)

    queries = source.mtp
    q = torch.zeros((queries, 64, 512), dtype=torch.bfloat16, device=device)
    rope = q.new_zeros((queries, 64, 64))
    q[..., 0] = 2
    rope[..., 0] = 1
    q_lens = torch.tensor([queries], dtype=torch.int32, device=device)
    local_live = live // (world * block) * block + live % block
    live_page = table[0, live_start + local_live // block].item()
    live_slots = [live_page * block + t % block for t in (live - 1, live)]
    scale = 576**-0.5

    def kv_values(tokens):
        # Distinct, exactly BF16-representable token fingerprints for both planes.
        return ((tokens % 257).float() - 128) / 16, ((tokens * 3 % 127).float() - 63) / 32

    def attend(case, fixed_tokens, fixed_slots):
        misses = case["miss_counts"][0, 0].item()
        tokens = [*fixed_tokens, *case["miss_tokens"][0, :misses].tolist(), live - 1, live]
        slots = [*fixed_slots, *case["target_slots"][0, :misses].tolist(), *live_slots]
        slots = torch.tensor(slots, device=device, dtype=torch.long)
        planes = []
        for width, values in zip((512, 64), kv_values(torch.tensor(tokens)), strict=True):
            plane = q.new_zeros((int(table.max()) + 1, block, 1, width))
            rows = values.to(q).unsqueeze(1).expand(-1, width).contiguous()
            plane.view(-1, width).index_copy_(0, slots, rows)
            planes.append(plane)
        kv_lens = case.tensors[20] + local_live + 1
        result = torch.ops._C_ascend.npu_sparse_flash_attention_dcp(
            q, rope, *planes, case["topk"], case.tensors[21], case["block_table"], q_lens, kv_lens, scale
        )
        return tuple(t.cpu() for t in result)

    expected_layout = attend(baseline, (), ())
    observed_layout = attend(fixed, positions, destinations)
    for actual, expected in zip(observed_layout, expected_layout, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    # Independent of either page layout: compute attention directly on the
    # selected global token IDs owned by this rank.
    for row, raw in enumerate(source["topk"][:, 0]):
        values, pe = kv_values(raw[(raw >= 0) & (raw // block % world == rank)])
        logits = (2 * values + pe) * scale
        maximum = logits.max()
        weights = (logits - maximum).exp()
        references = (weights @ values / weights.sum(), maximum, weights.sum())
        for output, ref in zip(observed_layout, references, strict=True):
            torch.testing.assert_close(output[row], ref.to(output.dtype).expand_as(output[row]), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("world,rank,queries", [(2, 1, 1), (4, 0, 2), (4, 2, 2), (8, 7, 2)])
def test_fixed_prompt_regions_graph_replay(policy, world, rank, queries):
    source = make_case(1, mtp=queries, scenario="cold")
    block = 128
    # A partial first page and a second owned page, separated by foreign pages.
    page = (64 * world + rank) * block
    first = page + 73
    second = page + world * block
    head = 5
    cold = (world + rank) * block + 16
    live = second + 91
    first_slot = source.capacity
    # Nonadjacent fixed bundles, followed by live columns in local positions.
    fixed_pages = torch.tensor([[60, 61, 42, 43]], dtype=torch.int32)
    local_page = second // (world * block)
    live_pages = torch.zeros((1, local_page + 1), dtype=torch.int32)
    live_pages[0, -2:] = torch.tensor([70, 71], dtype=torch.int32)
    source.tensors[19] = torch.cat((source["block_table"], fixed_pages, live_pages), dim=1)
    positions, destinations, ranges = resident.fixed_prompt_layout(
        live, live, block + live - first, block, world, rank, fixed_pages[0].numpy(), first_slot
    )
    source["boundary"].fill_(live)
    source["topk"].fill_(-1)
    source["topk"][:, 0, :7] = torch.tensor([cold, head, first, page + block, second, live - 1, live])
    if queries == 2:
        source["boundary"][1] = live - 1  # Same token is fixed for Q0, live for Q1.
    source["state_generations"][0, 0] = -1
    live_origin = first_slot + fixed_pages.shape[1] * block
    live_slot = live_origin + local_page * block
    source.tensors.extend(
        [
            torch.tensor([live_origin], dtype=torch.int32),
            torch.zeros((queries, 16), dtype=torch.int32),
        ]
    )
    actual = source.clone("npu")
    initial = source.clone("npu")
    state = resident.SortedResidentState(
        actual["state_tokens"],
        actual["state_slots"],
        actual["state_counts"],
        actual["state_generations"],
        actual.dummy_base,
    )
    serving_run(actual, world, rank, policy)
    torch.npu.synchronize()
    actual.reset_from(initial)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        serving_run(actual, world, rank, policy)
    try:
        actual.reset_from(initial)
        resident.publish_fixed_prompt((state,), 0, 7, ranges)
        graph.replay()
        assert actual["miss_counts"][0, 0].item() == 1
        assert actual["miss_tokens"][0, 0].item() == cold
        assert actual["state_counts"][0, :, 0].sum().item() == 1
        head_slots = [first_slot + head] if rank == 0 else []
        tail_slot = first_slot + (block if rank == 0 else 0)
        fixed_second = tail_slot + block - 73
        for q in range(queries):
            last = fixed_second + 90 if q == 0 else live_slot + 90
            expected = [0, *head_slots, tail_slot, fixed_second, last, live_slot + 91]
            assert actual.tensors[21][q, 0].item() == len(expected)
            *remapped, padding = actual["topk"][q, 0, : len(expected) + 1].tolist()
            assert remapped == expected and padding == -1
            live_offsets = [90, 91] if q == 1 else [91]
            for slot, offset in zip(remapped[-len(live_offsets):], live_offsets, strict=True):
                page_id = source["block_table"][0, slot // block].item()
                assert (page_id, slot % block) == (71, offset)
        fixed_tokens = ([head] if rank == 0 else []) + [first, second, live - 1]
        fixed_slots = actual["topk"][0, 0, 1 : 1 + len(fixed_tokens)].tolist()
        destination_by_token = dict(zip(positions, destinations, strict=True))
        for token, slot in zip(fixed_tokens, fixed_slots, strict=True):
            physical = source["block_table"][0, slot // block].item() * block + slot % block
            assert physical == destination_by_token[token]
        _assert_fixed_attention_parity(source, actual, positions, destinations, live, world, rank, policy)

        # Fill every dynamic slot, then force replacement while selecting the
        # same fixed suffix. Only the new dynamic token should require H2D.
        local = torch.arange(source.capacity, dtype=torch.int32) + block
        fill = (local // block * world + rank) * block + local % block
        actual["topk"].copy_(fill.reshape_as(source["topk"]))
        graph.replay()
        assert actual["state_counts"][0, :, 0].sum().item() == source.capacity
        replacement = ((source.capacity // block + 1) * world + rank) * block
        actual["topk"].copy_(initial["topk"])
        actual["topk"][:, 0, 0] = replacement
        graph.replay()
        assert actual["miss_counts"][0, 0].item() == 1
        assert actual["miss_tokens"][0, 0].item() == replacement
        assert actual["topk"][0, 0, 1 : 1 + len(fixed_tokens)].tolist() == fixed_slots

        # Reusing the row for the next request invalidates its fixed suffix.
        actual["topk"].copy_(initial["topk"])
        actual["request_generations"].add_(1)
        if queries == 2:
            actual["row_requests"][1] = -1
        graph.replay()
        expected_misses = {cold, *fixed_tokens}
        assert actual["miss_counts"][0, 0].item() == len(expected_misses)
        assert set(actual["miss_tokens"][0, : len(expected_misses)].tolist()) == expected_misses
        if queries == 2:
            assert actual.tensors[21][1, 0].item() == 0
    finally:
        torch.npu.synchronize()
        graph.reset()


@pytest.mark.parametrize("queries", [1, 2])
def test_local_fixed_prompt_regions_graph_replay(policy, queries):
    source = make_case(1, mtp=queries, scenario="cold")
    block, length, budget = 128, 9000, 256
    first_slot = source.capacity
    fixed_pages = torch.tensor([45, 39], dtype=torch.int32)
    table = torch.zeros((1, length // block + 1), dtype=torch.int32)
    table[0, :first_slot // block] = source["block_table"][0]
    table[0, first_slot // block:first_slot // block + 2] = fixed_pages
    table[0, -1] = 73
    source.tensors[19] = table
    source["topk"].fill_(-1)
    cold, head, tail, live = 400, 5, length - 3, length - 1
    source["topk"][:, 0, :4] = torch.tensor([cold, head, tail, live])
    source["boundary"].fill_(live)
    source["state_generations"][0, 0] = -1
    positions, targets, ranges = resident.fixed_prompt_layout(
        length, live, budget, block, 1, 0, fixed_pages.numpy(), first_slot
    )
    destinations = dict(zip(positions, targets, strict=True))
    initial, actual = source.clone("npu"), source.clone("npu")
    state = resident.SortedResidentState(
        actual["state_tokens"], actual["state_slots"], actual["state_counts"],
        actual["state_generations"], actual.dummy_base,
    )
    serving_run(actual, 1, 0, policy, fixed_prompt=True)
    torch.npu.synchronize()
    actual.reset_from(initial)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        serving_run(actual, 1, 0, policy, fixed_prompt=True)
    try:
        actual.reset_from(initial)
        resident.publish_fixed_prompt((state,), 0, 7, ranges)
        for misses in (1, 0):
            actual["topk"].copy_(initial["topk"])
            graph.replay()
            assert actual["miss_counts"][0, 0].item() == misses
            if misses:
                assert actual["miss_tokens"][0, 0].item() == cold
            for row in actual["topk"][:, 0]:
                scratch, h, t, direct, pad = row[:5].tolist()
                assert 0 <= scratch < first_slot and direct == live and pad == -1
                for slot, pos in ((h, head), (t, tail)):
                    assert table[0, slot // block].item() * block + slot % block == destinations[pos]
        actual["topk"].copy_(initial["topk"])
        actual["request_generations"].add_(1)
        graph.replay()
        assert actual["miss_counts"][0, 0].item() == 3
        assert set(actual["miss_tokens"][0, :3].tolist()) == {cold, head, tail}
    finally:
        torch.npu.synchronize()
        graph.reset()


def test_serving_single_query_row(policy):
    snapshot = make_case(1, mtp=1, scenario="cold")
    snapshot["boundary"].fill_(65536)
    snapshot["topk"].copy_(make_trace(steps=2)[0, :1])
    snapshot.tensors.extend([torch.tensor([2048], dtype=torch.int32), torch.zeros((1, 16), dtype=torch.int32)])
    old = [t for t in range(65536) if t // 128 % 8 == 0][:512]
    _put_state(snapshot, 0, dict(zip(old, reversed(range(len(old))), strict=True)))
    filtered = snapshot.clone("cpu")
    owned = [t for t in snapshot["topk"].flatten().tolist() if t // 128 % 8 == 0]
    filtered["topk"][0, 0] = torch.tensor(owned + [-1] * (2048 - len(owned)), dtype=torch.int32)
    expected = membership_reference(filtered, reference(filtered, free_first=bool(policy))[0])
    actual = snapshot.clone("npu")
    serving_run(actual, 8, 0, policy)
    torch.npu.synchronize()
    assert_result(actual, expected, membership=True)
    assert int(actual.tensors[21][0, 0]) == len(owned)


def test_serving_policy_cannot_change_after_use(policy):
    configure = torch.ops._C_ascend.configure_dsa_resident_dcp_free_slots
    configure(bool(policy))
    with pytest.raises(RuntimeError, match="frozen.*restart"):
        configure(not policy)
