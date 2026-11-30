# SPDX-License-Identifier: Apache-2.0
"""Join indexer rows to actual GLM decode inputs and rejection-sampler output."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _RequestRows:
    batch_index: int
    prompt_len: int
    start: int
    end: int
    num_drafts: int
    draft_start: int


def _inputs(ticket, positions, input_ids):
    """Copy only traced query inputs before the runner reuses its device buffers."""
    if positions.ndim != 1 or input_ids is None or input_ids.ndim != 1:
        raise ValueError("GLM decode Top-K tracing requires 1D positions and token IDs")
    indices = torch.tensor([row for _, row in ticket.rows], dtype=torch.long, device=positions.device)
    return torch.stack((positions.index_select(0, indices), input_ids.index_select(0, indices)), dim=1)


class DecodeTopKStep:
    """Per-forward state. Target and MTP run sequentially, in the same request order."""

    def __init__(self, recorder, runner, scheduled_counts, spec_metadata):
        self.recorder = recorder
        self.requests = {}
        self.snapshot = self.main_inputs = None
        self.draft_offsets = {}
        batch = runner.input_batch
        discarded = set(runner.discard_request_indices.np[: runner.num_discarded_requests])
        drafts = spec_metadata.num_draft_tokens if spec_metadata is not None else [0] * batch.num_reqs
        self.draft_token_ids = spec_metadata.draft_token_ids if spec_metadata is not None else None
        requests = []
        start = 0
        draft_start = 0
        boundary_candidates = None
        for i, (req_id, count, num_drafts) in enumerate(zip(batch.req_ids, scheduled_counts, drafts, strict=True)):
            end = start + int(count)
            prompt_len = int(batch.num_prompt_tokens[i])
            # Prompt chunks, prompt-tail replay and historical tokens recomputed
            # after preemption are excluded. Only the sampling query and any
            # following verification queries are decode candidates.
            first = max(end - num_drafts - 1, start + max(0, prompt_len - int(batch.num_computed_tokens_cpu[i])))
            if i not in discarded and first < end:
                rows = list(range(first, end))
                if first >= end - num_drafts:
                    # The base query is still a prompt token. Before reserving
                    # a trace window, establish that a real decode candidate
                    # exists; an async scheduler placeholder alone cannot count.
                    if boundary_candidates is None:
                        boundary_candidates = self.draft_token_ids.tolist()
                    rows = [
                        row for row in rows
                        if 0 <= boundary_candidates[draft_start + row - (end - num_drafts)] < batch.vocab_size
                    ]
                if rows:
                    self.requests[req_id] = _RequestRows(i, prompt_len, start, end, num_drafts, draft_start)
                    requests.append((req_id, prompt_len, rows))
            start = end
            draft_start += num_drafts
        self.ticket = recorder.begin("main", requests)

    def capture_main(self, positions, input_ids):
        if self.ticket is not None:
            self.snapshot = self.recorder.snapshot(self.ticket)
            self.main_inputs = _inputs(self.ticket, positions, input_ids)

    def sampled(self, sampled_token_ids, vocab_size):
        if self.ticket is None:
            return
        # A sampled row consists of accepted draft(s) followed by the replacement
        # or bonus token. Count real outputs with the rejection sampler's mask.
        valid_counts = ((sampled_token_ids >= 0) & (sampled_token_ids < vocab_size)).sum(dim=1).tolist()
        # _sanitize_placeholder_input_ids_for_forward replaces -1 with token 0
        # for the embedding lookup. The sampler has the original candidate IDs.
        candidates = self.draft_token_ids.tolist() if self.draft_token_ids is not None else []
        metadata = []
        for (req_id, row), (pos, token) in zip(self.ticket.rows, self.main_inputs.tolist(), strict=True):
            req = self.requests[req_id]
            accepted = valid_counts[req.batch_index] - 1
            if accepted < 0 or pos < req.prompt_len:
                metadata.append(None)
                continue
            draft_index = row - (req.end - req.num_drafts)
            if draft_index >= 0 and not 0 <= candidates[req.draft_start + draft_index] < vocab_size:
                metadata.append(None)
                continue
            status = (
                "confirmed" if draft_index < 0 else ("draft_accepted" if draft_index < accepted else "draft_rejected")
            )
            metadata.append((pos, token, status))
            # First-pass MTP preserves the target positions and shifts the token
            # IDs. After rejection its trailing slot has no real draft query.
            if status != "draft_rejected":
                self.draft_offsets.setdefault(req_id, []).append(row - req.start)
        self.recorder.submit(self.snapshot, metadata)
        self.snapshot = self.main_inputs = None

    def begin_draft(self, query_start_loc, token_indices_to_sample):
        requests = []
        if self.draft_offsets:
            # The packed and padded proposer paths have different row strides.
            # Its last valid row already accounts for the rejection sampler.
            last_rows = token_indices_to_sample.tolist()
            starts = query_start_loc.tolist()
            for req_id, offsets in self.draft_offsets.items():
                req = self.requests[req_id]
                start = starts[req.batch_index]
                last = last_rows[req.batch_index]
                rows = [start + offset for offset in offsets if start + offset <= last]
                if rows:
                    requests.append((req_id, req.prompt_len, rows))
        return self.recorder.begin("draft", requests)

    def capture_draft(self, ticket, positions, input_ids):
        if ticket is not None:
            snapshot = self.recorder.snapshot(ticket)
            inputs = _inputs(ticket, positions, input_ids).tolist()
            self.recorder.submit(snapshot, [(pos, token, "confirmed") for pos, token in inputs])
