# SPDX-License-Identifier: Apache-2.0
"""Count per-request KV accesses from DCP attention slots and retrieval plans."""

import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import torch
import torch.distributed as dist

from vllm_ascend.worker.dcp_kv_hit_summary import FIELDS, NodeRoundSummary, atomic_text_file

logger = logging.getLogger(__name__)


class LayerSnapshot:
    """Capture into stable device buffers, including during ACL graph replay."""

    def __init__(self, slots, counts, misses):
        self.slots = slots
        self.counts = counts
        self.misses = misses

    def packed(self, slots, counts, misses):
        requests = misses.shape[0]
        slots = slots.reshape(requests, -1, slots.shape[-1])
        width = slots.shape[1]
        self.slots[:requests, :width].copy_(slots)
        self.counts[:requests, :width].copy_(counts.reshape(requests, width))
        if width < self.counts.shape[1]:
            self.counts[:requests, width:].zero_()
        self.misses[:requests].copy_(misses)

    def query_rows(self, slots, counts, misses, query_ends):
        # Native and bounded graphs can mix query lengths. Gather each
        # request's own Q1/Q2 lanes without borrowing a neighbour's.
        ends = query_ends[: misses.shape[0]]
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        rows = starts[:, None] + torch.arange(self.slots.shape[1], device=slots.device)
        safe = rows.clamp(0, slots.shape[0] - 1).long()
        self.packed(
            slots.reshape(-1, slots.shape[-1])[safe], torch.where(rows < ends[:, None], counts[safe], 0), misses
        )


def count_hits(slots, counts, misses, live_origins, scratch_capacity):
    """Inputs are [layer, request, query, K] and prefixes thereof. Count unique local slots."""
    columns = torch.arange(slots.shape[-1], device=slots.device)
    masked = torch.where(columns < counts.unsqueeze(-1), slots, -1)
    ordered = masked.flatten(2).sort(dim=-1).values
    first = ordered >= 0
    first[:, :, 1:] &= ordered[:, :, 1:] != ordered[:, :, :-1]
    # _prepare_sfa_dcp_batch assigns the same history frontier to every
    # query of a request. Both MTP lanes therefore address the same position
    # through the same slot, including at the fixed/live boundary.
    # A dense request has origin zero, so all its slots are direct/live.
    live = ordered >= live_origins.reshape(1, -1, 1)
    scratch = ~live & (ordered < scratch_capacity)
    scratch_total = (first & scratch).sum(-1, dtype=torch.int32)
    fixed_hits = (first & ~live & ~scratch).sum(-1, dtype=torch.int32)
    live_hits = (first & live).sum(-1, dtype=torch.int32)
    return torch.stack((scratch_total - misses, misses, fixed_hits, live_hits), dim=-1)


class DcpKVHitTrace:
    def __init__(self, directory, layer_impls, draft_impls, max_requests, width, topk, device, group):
        self.directory = Path(directory)
        self.group = group
        self.draft_offset = len(layer_impls)
        impls = [*layer_impls, *draft_impls]
        self.scratch_capacity = width * topk
        shape = (len(impls), max_requests, width)
        self.slots = torch.empty((*shape, topk), device=device, dtype=torch.int32)
        self.counts = torch.zeros(shape, device=device, dtype=torch.int32)
        self.misses = torch.zeros(shape[:2], device=device, dtype=torch.int32)
        for i, impl in enumerate(impls):
            impl.kv_hit_trace = LayerSnapshot(self.slots[i], self.counts[i], self.misses[i])
        self.writer = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-hit-log") if group.rank_in_group == 0 else None
        )
        self.summary = NodeRoundSummary(self.directory) if self.writer is not None else None
        self.pending = deque()
        self.rounds = {}
        self.entries = []

    def finish(self, req_ids):
        finished = False
        for req_id in req_ids:
            if self.rounds.pop(req_id, None) is not None:
                finished = True
        if finished and not self.rounds:
            # The single writer drains this replica's queued request rows first.
            self.writer.submit(self.summary.publish)

    def before_sampling(self, batch, scheduled_counts):
        # Freeze row ownership before sampling updates the batch.
        requests = batch.num_reqs
        self.entries = [
            (i, req_id, int(batch.num_prompt_tokens[i]))
            for i, req_id in enumerate(batch.req_ids[:requests])
            if 0 < scheduled_counts[i] <= self.slots.shape[2]
            and batch.num_computed_tokens_cpu[i] >= batch.num_prompt_tokens[i] - 1
        ]
        if self.entries and self.draft_offset < self.counts.shape[0]:
            # A draft layer skipped this round must contribute zero.
            self.counts[self.draft_offset :, :requests].zero_()
            self.misses[self.draft_offset :, :requests].zero_()

    def record(self, live_origins):
        if not self.entries:
            return
        entries, self.entries = self.entries, []
        requests = entries[-1][0] + 1
        counters = count_hits(
            self.slots[:, :requests],
            self.counts[:, :requests],
            self.misses[:, :requests],
            live_origins[:requests],
            self.scratch_capacity,
        ).sum(dim=0, dtype=torch.int32)
        # DCP ownership makes rank-local sets disjoint. All ranks participate,
        # including when their entire local Top-K is empty.
        dist.reduce(counters, dst=self.group.ranks[0], group=self.group.device_group)
        if self.writer is None:
            return
        while self.pending and (len(self.pending) >= 2 or self.pending[0].done()):
            self.pending.popleft().result()
        steps = []
        for i, req_id, prompt_len in entries:
            step = self.rounds.get(req_id, 0)
            steps.append((i, req_id, step, prompt_len))
            self.rounds[req_id] = step + 1
        host, ready = counters, None
        if counters.device.type == "npu":
            host = torch.empty(counters.shape, dtype=counters.dtype, device="cpu", pin_memory=True)
            host.copy_(counters, non_blocking=True)
            ready = torch.npu.Event()
            ready.record()
        self.pending.append(self.writer.submit(self._write, steps, host, ready))

    def _write(self, steps, host, ready):
        if ready is not None:
            ready.synchronize()
        values = host.tolist()
        for row, req_id, step, prompt_len in steps:
            counts = dict(zip(FIELDS, values[row]))
            topk_total = sum(counts.values())
            record = {
                "round": step,
                "prompt_len": prompt_len,
                "topk_total": topk_total,
                "cache_miss_rate": counts["scratch_miss"] / topk_total if topk_total else None,
                **counts,
            }
            try:
                if step == 0:
                    self.directory.mkdir(parents=True, exist_ok=True)
                name = "%74otal" if req_id == "total" else quote(req_id, safe="")
                path = self.directory / (name + ".jsonl")
                output = atomic_text_file(path) if step == 0 else path.open("a", encoding="utf-8")
                with output as stream:
                    stream.write(json.dumps(record) + "\n")
            except OSError:
                logger.exception("Could not write DCP KV hit trace for request %r", req_id)

    def close(self):
        if self.writer is not None:
            self.writer.shutdown(wait=True)
            self.summary.publish()
