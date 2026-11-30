# SPDX-License-Identifier: Apache-2.0
import errno
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.worker.decode_topk import DecodeTopKRecorder, _RequestFile


def init_recorder(tmp_path, monkeypatch, max_steps=2):
    recorder = DecodeTopKRecorder(tmp_path, max_steps, 4, "cpu")
    layers = {}
    for n in (2, 3, 78):
        impl = SimpleNamespace(decode_topk_tap=None, has_indexer=n != 3, skip_topk=n == 3, index_topk=3)
        layers[f"model.layers.{n}.attn"] = SimpleNamespace(impl=impl)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vllm_ascend.utils", SimpleNamespace(parse_layer_idx=lambda s: int(s.split(".")[2])))
        recorder.bind_layers(layers, {"model.layers.78.attn"})
    assert layers["model.layers.3.attn"].impl.decode_topk_tap is None
    return recorder, [layers[f"model.layers.{n}.attn"].impl.decode_topk_tap for n in (2, 78)]


def test_traces_preserve_rejection_order_and_snapshot_ownership(tmp_path, monkeypatch):
    recorder, (target, draft) = init_recorder(tmp_path, monkeypatch)
    raw = torch.tensor([[3, 4, -1], [199999, 2, 5], [1, 7, 1], [17, 8, 0]], dtype=torch.int32).unsqueeze(1)
    # Warmup and prompt-only forward.
    target(raw)
    assert recorder.begin("main", []) is None
    assert not list(tmp_path.iterdir())

    first = recorder.begin("main", [("a", 200000, [1, 2]), ("b", 20, [3])])
    target(raw)
    snap = recorder.snapshot(first)
    raw.fill_(0)
    target(raw)
    recorder.submit(snap, [(200000, 56, "confirmed"), (200001, 41, "draft_rejected"), (20, 80, "confirmed")])
    ticket = recorder.begin("draft", [("a", 200000, [0])])
    draft(torch.tensor([[199998, 0, -1]], dtype=torch.int32))
    recorder.submit(recorder.snapshot(ticket), [(200000, 98, "confirmed")])

    again = recorder.begin("main", [("b", 20, [0]), ("c", 5, [1]), ("a", 200000, [2])])
    target(torch.tensor([[1, 0, 2], [0, 4, 2], [199998, 8, 7]], dtype=torch.int32))
    recorder.submit(recorder.snapshot(again), [(21, 48, "confirmed"), (5, 9, "confirmed"), (200001, 98, "confirmed")])
    assert recorder.begin("main", [("a", 200000, [0])]) is None
    assert recorder.begin("draft", [("a", 200000, [0])]) is None
    recorder.finish({"a", "b", "c"}, {"b"})
    recorder.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.json.partial", "c.json"]
    assert json.loads((tmp_path / "c.json").read_bytes())[0]["main"][0]["layers"] == {"2": [0, 4, 2]}
    a, b = json.loads((tmp_path / "a.json").read_bytes())
    assert (a["pos"], a["prompt_len"], b["pos"]) == (200000, 200000, 200001)
    assert "prompt_len" not in b
    assert a["main"] == [
        {
            "forward_id": first.forward_id,
            "input_token_id": 56,
            "input_status": "confirmed",
            "layers": {"2": [199999, 2, 5]},
        }
    ]
    assert a["draft"] == [
        {
            "forward_id": first.forward_id,
            "input_token_id": 98,
            "input_status": "confirmed",
            "layers": {"78": [199998, 0]},
        }
    ]
    assert [(r["forward_id"], r["input_status"], r["layers"]["2"]) for r in b["main"]] == [
        (first.forward_id, "draft_rejected", [1, 7, 1]),
        (again.forward_id, "confirmed", [199998, 8, 7]),
    ]
    assert b["draft"] == []


def test_all_requests_are_traced_across_batches(tmp_path, monkeypatch):
    recorder, (target, _) = init_recorder(tmp_path, monkeypatch, max_steps=1)
    request_ids = [f"req-{i}" for i in range(12)]
    for start in range(0, len(request_ids), 2):
        batch = request_ids[start : start + 2]
        requests = [(req_id, 20, [row]) for row, req_id in enumerate(batch)]
        ticket = recorder.begin("main", requests)
        target(torch.tensor([[start, 0, -1], [start + 1, 0, -1]], dtype=torch.int32))
        recorder.submit(recorder.snapshot(ticket), [(20, 7, "confirmed"), (20, 8, "confirmed")])
        assert recorder.begin("main", requests) is None
        recorder.finish(batch)
        assert not recorder.steps
    recorder.close()
    for i, req_id in enumerate(request_ids):
        row, = json.loads((tmp_path / f"{req_id}.json").read_bytes())
        assert row["main"][0]["layers"] == {"2": [i, 0]}


@pytest.mark.parametrize("raw,index", [([[101, 0, -1]], 0), ([[1, -4, 2]], 0), ([[1, 2, 3]], 1)])
def test_bad_logical_ids_or_invalid_live_row_keep_partial(tmp_path, monkeypatch, raw, index):
    recorder, (target, _) = init_recorder(tmp_path, monkeypatch)
    ticket = recorder.begin("main", [("req", 99, [index])])
    target(torch.tensor(raw, dtype=torch.int32))
    recorder.submit(recorder.snapshot(ticket), [(100, 42, "confirmed")])
    recorder.finish({"req"})
    recorder.close()
    assert [p.name for p in tmp_path.iterdir()] == ["req.json.partial"]


def test_shutdown_keeps_partial_and_completed_files_cannot_be_overwritten(tmp_path, monkeypatch):
    (tmp_path / "done.json").write_text("previous run")
    recorder, _ = init_recorder(tmp_path, monkeypatch)
    recorder.begin("main", [("active", 10, [0]), ("done", 10, [1])])
    recorder.finish({"done"})
    recorder.close()
    assert (tmp_path / "done.json").read_text() == "previous run"
    assert (tmp_path / "active.json.partial").exists()


@pytest.mark.parametrize("failure", ["invalid_row", "open_collision", "finish_collision"])
def test_bad_request_keeps_same_batch_and_later_requests_collecting(tmp_path, monkeypatch, failure):
    recorder, (target, _) = init_recorder(tmp_path, monkeypatch)
    if failure == "open_collision":
        (tmp_path / "bad.json").write_text("previous trace")
    elif failure == "finish_collision":
        (tmp_path / "bad.json.assembling").write_text("previous assembly")
    first = recorder.begin("main", [("bad", 10, [0, 1]), ("healthy", 10, [2])])
    bad_key = 11 if failure == "invalid_row" else 4
    target(torch.tensor([[bad_key, 0, -1], [1, 0, -1], [5, 9, -1]], dtype=torch.int32))
    recorder.submit(recorder.snapshot(first), [(10, 1, "confirmed"), (11, 2, "draft_accepted"), (10, 3, "confirmed")])
    recorder.finish(["bad", "healthy"])
    later = recorder.begin("main", [("later", 10, [0])])
    assert later is not None
    target(torch.tensor([[4, 2, -1]], dtype=torch.int32))
    recorder.submit(recorder.snapshot(later), [(10, 7, "confirmed")])
    recorder.finish(["later"])
    recorder.close()

    if failure == "open_collision":
        assert (tmp_path / "bad.json").read_text() == "previous trace"
    else:
        assert not (tmp_path / "bad.json").exists()
        assert (tmp_path / "bad.json.partial").exists()
    assert json.loads((tmp_path / "healthy.json").read_bytes())[0]["main"][0]["layers"] == {"2": [5, 9]}
    assert json.loads((tmp_path / "later.json").read_bytes())[0]["main"][0]["layers"] == {"2": [4, 2]}


def test_shared_disk_full_stops_tracing_and_preserves_partial_files(tmp_path, monkeypatch):
    def disk_full(self, *args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_RequestFile, "append", disk_full)
    recorder, (target, _) = init_recorder(tmp_path, monkeypatch)
    ticket = recorder.begin("main", [("a", 10, [0]), ("b", 10, [1])])
    target(torch.zeros(2, 3, dtype=torch.int32))
    recorder.submit(recorder.snapshot(ticket), [(10, 1, "confirmed"), (10, 2, "confirmed")])
    recorder.finish(["a", "b"])
    recorder.close()
    assert recorder._failed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json.partial", "b.json.partial"]


def test_long_request_id_is_preserved_without_losing_other_traces(tmp_path, monkeypatch):
    long_id = "chatcmpl-" + "会话/" * 100
    recorder, (target, _) = init_recorder(tmp_path, monkeypatch)
    ticket = recorder.begin("main", [(long_id, 10, [0]), ("ordinary", 20, [1])])
    target(torch.tensor([[5, 2, -1], [8, 0, 4]], dtype=torch.int32))
    recorder.submit(recorder.snapshot(ticket), [(10, 67, "confirmed"), (20, 41, "confirmed")])
    recorder.finish({long_id, "ordinary"})
    recorder.close()

    (compact,) = tmp_path.glob("@sha256-*.json")
    (row,) = json.loads(compact.read_bytes())
    assert row["request_id"] == long_id
    assert row["main"][0]["layers"]["2"] == [5, 2]
    assert json.loads((tmp_path / "ordinary.json").read_bytes())[0]["main"][0]["layers"]["2"] == [8, 0, 4]


def test_200k_decode_round_trip_for_all_indexer_layers(tmp_path, monkeypatch):
    from vllm_ascend.worker.decode_topk_step import DecodeTopKStep

    width = 2048
    prompt = 200000
    recorder = DecodeTopKRecorder(tmp_path, 1, 2, "cpu")
    # Layer IDs from the single-node GLM deployment, including its next-token layer.
    layer_ids = [0, 1, 2, *range(6, 79, 4)]
    layers = {
        f"model.layers.{n}.attn": SimpleNamespace(
            impl=SimpleNamespace(decode_topk_tap=None, has_indexer=True, index_topk=width)
        )
        for n in layer_ids
    }
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vllm_ascend.utils", SimpleNamespace(parse_layer_idx=lambda s: int(s.split(".")[2])))
        recorder.bind_layers(layers, {"model.layers.78.attn"})
    batch = SimpleNamespace(req_ids=["r"], num_reqs=1, num_prompt_tokens=[prompt], num_computed_tokens_cpu=[prompt])
    runner = SimpleNamespace(
        input_batch=batch, discard_request_indices=SimpleNamespace(np=[]), num_discarded_requests=0
    )
    step = DecodeTopKStep(recorder, runner, [1], None)
    keys = torch.arange(prompt - 1, prompt - width - 1, -1, dtype=torch.int32).reshape(1, 1, width)
    for n in layer_ids[:-1]:
        layers[f"model.layers.{n}.attn"].impl.decode_topk_tap(keys - n)
    pos = torch.tensor([prompt])
    step.capture_main(pos, torch.tensor([10]))
    step.sampled(torch.tensor([[101]]), 1000)
    draft_ticket = step.begin_draft(torch.tensor([0, 1]), torch.tensor([0]))
    layers["model.layers.78.attn"].impl.decode_topk_tap(keys - 78)
    step.capture_draft(draft_ticket, pos, torch.tensor([101]))
    recorder.finish(["r"])
    recorder.close()
    (row,) = json.loads((tmp_path / "r.json").read_bytes())
    assert row["prompt_len"] == row["pos"] == prompt
    assert row["main"][0]["layers"] == {str(n): (keys - n).flatten().tolist() for n in layer_ids[:-1]}
    assert row["draft"][0]["layers"] == {"78": (keys - 78).flatten().tolist()}
