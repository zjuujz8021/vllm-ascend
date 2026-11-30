# SPDX-License-Identifier: Apache-2.0
"""Verify the production Top-K tap and D2H ordering across real ACL graph replays."""

import pytest
import torch


@torch.inference_mode()
def test_decode_topk_tap_replay():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    from vllm_ascend.worker.decode_topk import TraceTicket, _LayerBuffers

    # Four possible query rows on each producer, only two traced at a time.
    raw_cpu = torch.arange(2 * 4 * 4, dtype=torch.int32).reshape(2, 4, 1, 4) + 140_000
    raw_cpu[..., -1] = -1
    device_raw = raw_cpu.to("npu")
    buffers = _LayerBuffers([2, 22], 2, 4, device_raw.device)
    taps = [buffers.bind(i) for i in range(len(buffers.layers))]

    def forward():
        for layer, tap in enumerate(taps):
            tap(device_raw[layer])

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()

    snapshots = []
    for step, rows in enumerate(([3, 0], [1]), start=1):
        # Change both the producer output and the chosen query rows between replays.
        inputs = torch.where(raw_cpu >= 0, raw_cpu + step * 100, raw_cpu)
        buffers.start(rows)
        device_raw.copy_(inputs)
        graph.replay()
        ticket = TraceTicket("main", step, tuple((f"req-{row}", row) for row in rows))
        snapshots.append((buffers.snapshot(ticket), inputs[:, rows, 0, :]))

    # Read both snapshots only after the second replay reused the same device buffers.
    for snapshot, expected in snapshots:
        snapshot.ready.synchronize()
        torch.testing.assert_close(snapshot.values, expected)
