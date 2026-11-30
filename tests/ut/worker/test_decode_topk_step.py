# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.worker.decode_topk_step import DecodeTopKStep


class Recorder:
    def __init__(self):
        self.records = []
        self.stages = []

    def begin(self, stage, requests):
        self.stages.append(stage)
        rows = [(req, row) for req, _, indices in requests for row in indices]
        return NS(stage=stage, rows=rows) if rows else None

    def snapshot(self, ticket):
        return ticket

    def submit(self, snapshot, metadata):
        self.records.extend(
            (snapshot.stage, req, row, meta) for (req, row), meta in zip(snapshot.rows, metadata, strict=True)
        )


def runner(reqs, prompt, computed, discarded=()):
    return NS(
        input_batch=NS(
            req_ids=reqs, num_reqs=len(reqs), num_prompt_tokens=prompt, num_computed_tokens_cpu=computed, vocab_size=99,
        ),
        num_discarded_requests=len(discarded),
        discard_request_indices=NS(np=discarded),
    )


@pytest.mark.parametrize("packed", [False, True])
def test_mixed_prefill_accept_reject_across_model_inputs(packed):
    rec = Recorder()
    # Prompt tail, rejected A and accepted B, all in a single target forward.
    run = runner(["prefill", "a", "b"], [4, 200000, 6], [0, 200005, 6])
    spec = NS(num_draft_tokens=[0, 1, 1], draft_token_ids=torch.tensor([33, 42]))
    step = DecodeTopKStep(rec, run, [4, 2, 2], spec)
    pos = torch.tensor([0, 1, 2, 3, 200005, 200006, 6, 7])
    target = torch.tensor([1, 2, 3, 4, 77, 33, 54, 42])
    step.capture_main(pos, target)
    target.fill_(0)  # persistent target input buffers can be overwritten
    step.sampled(torch.tensor([[9, -1], [45, -1], [42, 48]]), vocab_size=99)

    # After rejection A's second draft row is removed or padded. B therefore
    # has different flat indices in the two proposer layouts.
    if packed:
        starts, last_valid = [0, 4, 5, 7], [3, 4, 6]
        draft_pos = [0, 1, 2, 3, 200005, 6, 7]
        draft_ids = [2, 3, 4, 9, 45, 42, 48]
    else:
        starts, last_valid = [0, 4, 6, 8], [3, 4, 7]
        draft_pos = [0, 1, 2, 3, 200005, 200006, 6, 7]
        draft_ids = [2, 3, 4, 9, 45, 0, 42, 48]

    ticket = step.begin_draft(torch.tensor(starts), torch.tensor(last_valid))
    step.capture_draft(ticket, torch.tensor(draft_pos), torch.tensor(draft_ids))
    assert [(stage, req, meta) for stage, req, _, meta in rec.records] == [
        ("main", "a", (200005, 77, "confirmed")),
        ("main", "a", (200006, 33, "draft_rejected")),
        ("main", "b", (6, 54, "confirmed")),
        ("main", "b", (7, 42, "draft_accepted")),
        ("draft", "a", (200005, 45, "confirmed")),
        ("draft", "b", (6, 42, "confirmed")),
        ("draft", "b", (7, 48, "confirmed")),
    ]
    # The next actual input at the rejected position must survive separately.
    next_step = DecodeTopKStep(rec, runner(["a"], [200000], [200006]), [1], None)
    next_step.capture_main(torch.tensor([200006]), torch.tensor([45]))
    next_step.sampled(torch.tensor([[62]]), vocab_size=99)
    assert rec.records[-1][-1] == (200006, 45, "confirmed")


def test_pure_prompt_tail_and_partially_recomputed_output_ignored():
    rec = Recorder()
    run = runner(["prompt_tail", "recompute"], [200000, 4], [199999, 999], discarded=[1])
    step = DecodeTopKStep(rec, run, [1, 24], None)
    assert step.ticket is None
    step.capture_main(None, None)
    step.sampled(None, vocab_size=99)
    ticket = step.begin_draft(None, None)
    step.capture_draft(ticket, None, None)
    assert rec.stages == ["main", "draft"]
    assert rec.records == []


def test_mixed_prompt_tail_plus_real_verification_uses_actual_device_position():
    rec = Recorder()
    spec = NS(num_draft_tokens=[1], draft_token_ids=torch.tensor([13]))
    step = DecodeTopKStep(rec, runner(["r"], [200000], [199999]), [2], spec)
    step.capture_main(torch.tensor([199999, 200000]), torch.tensor([12, 13]))
    step.sampled(torch.tensor([[13, 14]]), vocab_size=99)
    assert rec.records == [("main", "r", 1, (200000, 13, "draft_accepted"))]


def test_sanitized_placeholder_is_not_a_real_rejected_draft():
    rec = Recorder()
    spec = NS(num_draft_tokens=[1], draft_token_ids=torch.tensor([-1]))
    step = DecodeTopKStep(rec, runner(["r"], [5], [7]), [2], spec)
    step.capture_main(torch.tensor([7, 8]), torch.tensor([26, 0]))
    step.sampled(torch.tensor([[47, -1]]), vocab_size=99)
    assert rec.records == [("main", "r", 0, (7, 26, "confirmed")), ("main", "r", 1, None)]


def test_placeholder_after_prompt_tail_does_not_claim_the_only_trace_window():
    class OneRequestRecorder(Recorder):
        def begin(self, stage, requests):
            return super().begin(stage, requests[:1])

    rec = OneRequestRecorder()
    spec = NS(num_draft_tokens=[1, 0], draft_token_ids=torch.tensor([-1]))
    step = DecodeTopKStep(rec, runner(["prompt", "active"], [999, 700], [998, 720]), [2, 1], spec)
    step.capture_main(torch.tensor([998, 999, 720]), torch.tensor([11, 0, 73]))
    step.sampled(torch.tensor([[71, -1], [74, -1]]), vocab_size=99)
    assert rec.records == [("main", "active", 2, (720, 73, "confirmed"))]
