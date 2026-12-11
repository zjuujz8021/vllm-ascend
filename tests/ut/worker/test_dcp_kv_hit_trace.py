# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_ascend.worker.dcp_kv_hit_trace import DcpKVHitTrace, LayerSnapshot, count_hits


def test_native_q1_after_prefill_and_stale_padding():
    slots = torch.empty(1, 3, 2, 4, dtype=torch.int32)
    counts = torch.empty(1, 3, 2, dtype=torch.int32)
    misses = torch.empty(1, 3, dtype=torch.int32)
    tap = LayerSnapshot(slots[0], counts[0], misses[0])
    # A three-token prefill, a Q1 decode, and a Q2 decode. Zero and 999 in
    # invalid columns must not be counted; zero in a valid column is a hit.
    raw = torch.tensor([[99] * 4] * 3 + [[0, 8, 0, 999], [9, 20, 10, 0], [20, 9, 3, 0]])
    tap.query_rows(raw, torch.tensor([4, 4, 4, 2, 3, 3]), torch.tensor([0, 0, 1]), torch.tensor([3, 4, 6]))
    result = count_hits(slots, counts, misses, torch.tensor([0, 0, 16]), 8)
    assert result[0, 1:].tolist() == [[0, 0, 0, 2], [0, 1, 2, 1]]


def _dcp_worker(rank, init_file, output):
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    group = SimpleNamespace(rank_in_group=rank, ranks=[0, 1], device_group=dist.group.WORLD)
    producer, consumer, draft = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    trace = DcpKVHitTrace(output, [producer, consumer], [draft], 3, 2, 4, "cpu", group)
    try:
        # Overlapping MTP rows and rank-local slot numbers. Include a dense
        # request, a chunked prefill, a batch reorder and an all-empty rank.
        rows = [[2, 8, 18, 2], [2, 3, 8, 9]] if rank == 0 else [[8, 16, 8, -1], [8, 16, 3, 3]]
        data = torch.tensor(rows + [[0, 0, 0, 0]] * 4, dtype=torch.int32)
        # Both layers consume the same resident plan and each needs its own KV transfer.
        for impl in (producer, consumer):
            impl.kv_hit_trace.packed(data, torch.tensor([4, 4, 1, 0, 0, 0]), torch.tensor([1, 0, 0]))
        batch = SimpleNamespace(
            num_reqs=3,
            req_ids=["A", "B", "prefill"],
            num_computed_tokens_cpu=[100, 127, 0],
            num_prompt_tokens=[100, 128, 100],
        )
        trace.before_sampling(batch, [2, 1, 3])
        # The same scratch miss and live hit appear in both draft lanes.
        # Rank 1 owns neither token. The planner asks for just one transfer.
        draft.kv_hit_trace.packed(
            torch.tensor([[2, 20, -1, -1]] * 6),
            torch.tensor([2, 2, 0, 0, 0, 0] if rank == 0 else [0] * 6),
            torch.tensor([1, 0, 0] if rank == 0 else [0, 0, 0]),
        )
        trace.record(torch.tensor([16, 0, 0]))

        batch.num_reqs, batch.req_ids = 2, ["B", "A"]
        batch.num_computed_tokens_cpu = [129, 102]
        batch.num_prompt_tokens = [128, 100]
        # Exact Q1 after Q2 must clear the second lane of the previous step.
        # B has no valid selections on either rank in this round.
        producer.kv_hit_trace.packed(
            torch.tensor([[1, 2, 999, 999], [8, 20, 999, 999]]),
            torch.tensor([0, 2] if rank == 0 else [0, 0]),
            torch.zeros(2, dtype=torch.int32),
        )
        # With independent plans the second layer can miss on the same token.
        consumer.kv_hit_trace.packed(
            torch.tensor([[1, 2, 999, 999], [3, 20, 999, 999]]),
            torch.tensor([0, 2] if rank == 0 else [0, 0]),
            torch.tensor([0, 1 if rank == 0 else 0]),
        )
        trace.before_sampling(batch, [1, 1])
        # No draft forward this round. Do not reuse its previous counts.
        trace.record(torch.tensor([0, 16]))
        trace.finish(["A", "B"])
    finally:
        trace.close()
        dist.destroy_process_group()


def test_dcp_sum_and_one_log_per_request(tmp_path):
    output = tmp_path / "logs"
    mp.spawn(_dcp_worker, args=(str(tmp_path / "rendezvous"), str(output)), nprocs=2)
    assert sorted(p.name for p in output.glob("*.jsonl")) == ["A.jsonl", "B.jsonl", "total.jsonl"]
    records = [json.loads(line) for line in (output / "A.jsonl").read_text().splitlines()]
    assert records == [
        {
            "round": 0,
            "prompt_len": 100,
            "topk_total": 18,
            "cache_miss_rate": 5 / 18,
            "scratch_hit": 2,
            "scratch_miss": 5,
            "fixed_hit": 6,
            "live_hit": 5,
        },
        {
            "round": 1,
            "prompt_len": 100,
            "topk_total": 4,
            "cache_miss_rate": 0.25,
            "scratch_hit": 0,
            "scratch_miss": 1,
            "fixed_hit": 1,
            "live_hit": 2,
        },
    ]
    dense = [json.loads(s) for s in (output / "B.jsonl").read_text().splitlines()]
    assert [r["prompt_len"] for r in dense] == [128, 128]
    assert [r["cache_miss_rate"] for r in dense] == [0.0, None]
    assert [r["live_hit"] for r in dense] == [4, 0]
    assert all(r["topk_total"] == r["live_hit"] for r in dense)
    summary = [json.loads(s) for s in (output / "total.jsonl").read_text().splitlines()]
    assert summary[0] == {
        "round": 0,
        "sample_count": 2,
        "topk_total": 11,
        "cache_miss_rate": 5 / 36,
        "scratch_hit": 1,
        "scratch_miss": 2.5,
        "fixed_hit": 3,
        "live_hit": 4.5,
    }
    assert [r["round"] for r in summary] == [0, 1, "all"]
    assert [r["cache_miss_rate"] for r in summary] == [5 / 36, 0.25, (5 / 36 + 0.25) / 2]


def test_node_summary_across_replicas_and_unequal_request_lengths(tmp_path):
    def replica():
        return DcpKVHitTrace(tmp_path, [], [], 1, 1, 4, "cpu", SimpleNamespace(rank_in_group=0))

    def write(trace, req_id, step, counters):
        trace.writer.submit(trace._write, [(0, req_id, step, 16)], torch.tensor([counters]), None)
        trace.rounds[req_id] = step + 1

    def read_total():
        return [json.loads(s) for s in (tmp_path / "total.jsonl").read_text().splitlines()]

    a, b = replica(), replica()
    try:
        write(a, "total", 0, [0, 2, 0, 0])
        write(b, "long", 0, [4, 0, 0, 0])
        write(b, "long", 1, [0, 0, 0, 10])
        write(b, "long", 2, [0, 0, 0, 0])
        a.finish(["total"])
        b.finish(["long"])
        for trace in (a, b):
            trace.writer.submit(lambda: None).result()
        rows = read_total()
        assert [row["round"] for row in rows] == [0, 1, 2, "all"]
        assert [row["sample_count"] for row in rows] == [2, 1, 1, 3]
        assert [row["topk_total"] for row in rows] == [3, 10, 0, 13 / 3]
        assert [row["cache_miss_rate"] for row in rows] == [0.5, 0.0, None, 0.25]
        assert [row["scratch_miss"] for row in rows] == [1, 0, 0, 1 / 3]
        assert (tmp_path / "%74otal.jsonl").is_file()

        # A reused request ID replaces its previous trace in this directory.
        write(a, "long", 0, [0, 0, 8, 0])
    finally:
        a.close()
        b.close()
    rows = read_total()
    assert [row["round"] for row in rows] == [0, "all"]
    assert [row["sample_count"] for row in rows] == [2, 1]
    assert all(row["topk_total"] == 5 and row["fixed_hit"] == 4 for row in rows)
