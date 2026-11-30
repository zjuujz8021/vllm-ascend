# SPDX-License-Identifier: Apache-2.0
"""Per-request logical indexer traces for single-node GLM decode."""

import errno
import hashlib
import json
import logging
import os
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import torch

logger = logging.getLogger(__name__)

# These failures affect allocation or writes for every request on this trace sink.
_SHARED_IO_ERRORS = {errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.ENFILE, errno.EMFILE}


@dataclass(frozen=True)
class TraceTicket:
    stage: str
    forward_id: int
    rows: tuple[tuple[str, int], ...]


@dataclass
class TraceSnapshot:
    ticket: TraceTicket
    layers: tuple[int, ...]
    values: torch.Tensor
    ready: object


class _RequestFile:
    """Spool individual records. Keep only small seek offsets until request completion."""

    def __init__(self, directory, request_id, prompt_len):
        # IDs are internal engine IDs. Escape user-supplied path separators too.
        stem = quote(request_id, safe="")
        self.long_request_id = None
        name_max = os.pathconf(directory, "PC_NAME_MAX")
        if name_max > 0 and len(stem) + len(".json.assembling") > name_max:
            # '@' is escaped by quote(), so this cannot collide with a normal ID.
            stem = "@sha256-" + hashlib.sha256(request_id.encode()).hexdigest()
            self.long_request_id = request_id
        self.final = directory / (stem + ".json")
        self.partial = self.final.with_suffix(".json.partial")
        self.prompt_len = prompt_len
        self.offsets = defaultdict(lambda: {"main": [], "draft": []})
        self.spool = self.partial.open("x+b")
        if self.final.exists():
            self.spool.close()
            self.partial.unlink()
            raise FileExistsError(self.final)

    def append(self, stage, pos, record):
        offset = self.spool.tell()
        data = json.dumps(record, separators=(",", ":")).encode()
        self.spool.write(data + b"\n")
        self.offsets[pos][stage].append((offset, len(data)))

    def finish(self, complete):
        try:
            if not complete or not self.offsets:
                return
            tmp = self.partial.with_suffix(".assembling")
            with tmp.open("xb") as dst:
                dst.write(b"[")
                for i, (pos, stages) in enumerate(sorted(self.offsets.items())):
                    dst.write((("," if i else "") + '{"pos":' + str(pos)).encode())
                    if i == 0:
                        dst.write((',"prompt_len":' + str(self.prompt_len)).encode())
                        if self.long_request_id is not None:
                            dst.write(b',"request_id":' + json.dumps(self.long_request_id).encode())
                    for stage, offsets in stages.items():
                        dst.write((',"' + stage + '":[').encode())
                        for j, (offset, size) in enumerate(offsets):
                            if j:
                                dst.write(b",")
                            self.spool.seek(offset)
                            dst.write(self.spool.read(size))
                        dst.write(b"]")
                    dst.write(b"}")
                dst.write(b"]\n")
            os.replace(tmp, self.final)
            self.partial.unlink()
        finally:
            self.spool.close()


class _LayerBuffers:
    def __init__(self, layer_ids, capacity, k, device):
        self.layers = tuple(layer_ids)
        self.k = k
        self.indices = torch.zeros(capacity, dtype=torch.long, device=device)
        self.data = torch.empty((len(layer_ids), capacity, k), dtype=torch.int32, device=device)

    def bind(self, index):
        dst = self.data[index]

        def capture(raw):
            # The raw op returns [tokens, 1, K] (or [tokens, K]).
            # Fixed output and selector addresses survive ACL graph replay.
            if raw.ndim not in (2, 3) or raw.shape[-1] != self.k or (raw.ndim == 3 and raw.shape[1] != 1):
                # start() already marked these rows unwritten.
                return
            if raw.shape[0]:
                rows = self.indices.clamp(min=0, max=raw.shape[0] - 1)
                dst.copy_(torch.index_select(raw.reshape(-1, self.k), 0, rows))
                # During capture inactive lanes may exceed this graph's shape.
                # If a live lane does, surface the bad map when exporting the row.
                dst[:, 0].masked_fill_(self.indices != rows, -3)

        return capture

    def start(self, rows):
        if len(rows) > self.indices.numel():
            raise ValueError("Decode trace row count exceeds the capture buffer capacity")
        # The padded selector lanes are never exported. Unexecuted producers retain -2.
        self.indices[: len(rows)].copy_(torch.tensor(rows, dtype=torch.long))
        self.data[:, : len(rows)].fill_(-2)

    def snapshot(self, ticket):
        live = self.data[:, : len(ticket.rows)]
        on_npu = live.device.type != "cpu"
        host = torch.empty(live.shape, dtype=live.dtype, device="cpu", pin_memory=on_npu)
        # Enqueue on the forward stream. Its next graph replay cannot overwrite live
        # until this copy completes. Only the writer synchronizes the copy event.
        host.copy_(live, non_blocking=on_npu)
        ready = None
        if on_npu:
            ready = torch.npu.Event()
            ready.record()
        return TraceSnapshot(ticket, self.layers, host, ready)


class DecodeTopKRecorder:
    @classmethod
    def create(cls, runner):
        from vllm_ascend import envs

        if not envs.VLLM_ASCEND_DECODE_TOPK_DIR:
            return None
        from vllm.distributed import get_tensor_model_parallel_rank

        pc = runner.vllm_config.parallel_config
        if pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1 or pc.prefill_context_parallel_size != 1:
            raise ValueError("Decode Top-K tracing supports a single DP/PP/PCP replica with optional TP/DCP")
        spec = runner.vllm_config.speculative_config
        if spec and (spec.num_speculative_tokens != 1 or spec.method not in ("mtp", "deepseek_mtp")):
            raise ValueError("Decode Top-K tracing supports GLM with MTP=1 or without speculation")
        if get_tensor_model_parallel_rank() != 0:
            return None
        capacity = runner.scheduler_config.max_num_seqs * (2 if spec else 1)
        return cls(
            Path(envs.VLLM_ASCEND_DECODE_TOPK_DIR),
            envs.VLLM_ASCEND_DECODE_TOPK_MAX_REQUESTS,
            envs.VLLM_ASCEND_DECODE_TOPK_MAX_STEPS,
            capacity,
            runner.device,
        )

    def __init__(self, directory, max_requests, max_steps, capacity, device):
        if min(max_requests, max_steps, capacity) <= 0:
            raise ValueError("Decode Top-K trace limits must be positive")
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.max_requests = max_requests
        self.max_steps = max_steps
        self.capacity = capacity
        self.device = device
        self.forward_id = 0
        self.steps: dict[str, int] = {}
        self._selected_this_step = set()
        self._buffers = {}
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode-topk")
        self._pending = deque()
        self._files = {}  # Only accessed on the writer thread.
        self._closed = False
        self._failed = False

    def bind_layers(self, context, draft_layer_names):
        from vllm_ascend.utils import parse_layer_idx

        by_stage = {"main": {}, "draft": {}}
        for name, layer in context.items():
            impl = getattr(layer, "impl", None)
            if not hasattr(impl, "decode_topk_tap") or not impl.has_indexer or getattr(impl, "skip_topk", False):
                continue
            stage = "draft" if name in draft_layer_names else "main"
            layer_id = parse_layer_idx(name)
            if layer_id is None or layer_id in by_stage[stage]:
                raise ValueError(f"Ambiguous {stage} indexer layer name: {name}")
            by_stage[stage][layer_id] = impl
        if not by_stage["main"] or (draft_layer_names and not by_stage["draft"]):
            raise ValueError("Could not locate GLM indexer producer layers for decode Top-K tracing")
        for stage, producers in by_stage.items():
            if not producers:
                continue
            widths = {impl.index_topk for impl in producers.values()}
            if len(widths) != 1:
                raise ValueError(f"Inconsistent index_topk for {stage} layers")
            buffers = _LayerBuffers(sorted(producers), self.capacity, widths.pop(), self.device)
            self._buffers[stage] = buffers
            for i, layer_id in enumerate(buffers.layers):
                producers[layer_id].decode_topk_tap = buffers.bind(i)
        logger.info(
            "Decode Top-K collection enabled on TP rank 0: directory=%s max_requests=%d max_steps=%d indexer_layers=%s",
            self.directory,
            self.max_requests,
            self.max_steps,
            {stage: buf.layers for stage, buf in self._buffers.items()},
        )

    def _queue(self, fn, *args):
        if self._closed or self._failed:
            return
        # Backpressure limits the number of outstanding host buffers.
        while self._pending and (len(self._pending) >= 2 or self._pending[0].done()):
            self._pending.popleft().result()
        self._pending.append(self._writer.submit(self._run_writer, fn, args))

    def _run_writer(self, fn, args):
        if not self._failed:
            try:
                fn(*args)
            except Exception:
                self._failed = True
                logger.exception("Decode Top-K collection stopped; unfinished traces remain in %s", self.directory)
                self._close_files()

    def _request_task(self, fn, req_id, *args):
        try:
            fn(req_id, *args)
        except Exception as exc:
            if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno in _SHARED_IO_ERRORS):
                raise  # Shared writer/storage failure.
            logger.exception("Decode Top-K trace failed for request %r", req_id)
            # Removing the file also invalidates already-queued rows and finishes
            # for this request. The writer exclusively owns the file table.
            file = self._files.pop(req_id, None)
            if file is not None:
                try:
                    file.finish(False)
                except OSError:
                    logger.exception("Could not close partial decode Top-K trace for request %r", req_id)

    def _open(self, req_id, prompt_len):
        self._files[req_id] = _RequestFile(self.directory, req_id, prompt_len)

    def begin(self, stage, requests):
        if self._failed or self._closed:
            return None
        if stage == "main":
            self.forward_id += 1
            self._selected_this_step.clear()
        rows = []
        for req_id, prompt_len, indices in requests:
            if not len(indices):
                continue
            if stage == "main":
                if req_id not in self.steps:
                    if len(self.steps) >= self.max_requests:
                        continue
                    self.steps[req_id] = 0
                    self._queue(self._request_task, self._open, req_id, prompt_len)
                if self.steps[req_id] >= self.max_steps:
                    continue
                self.steps[req_id] += 1
                self._selected_this_step.add(req_id)
            if req_id in self._selected_this_step:
                rows.extend((req_id, row) for row in indices)
        if not rows:
            return None
        self._buffers[stage].start([row for _, row in rows])
        return TraceTicket(stage, self.forward_id, tuple(rows))

    def snapshot(self, ticket):
        return None if ticket is None else self._buffers[ticket.stage].snapshot(ticket)

    def submit(self, snapshot, metadata):
        if snapshot is not None:
            self._queue(self._write, snapshot, tuple(metadata))

    def _write(self, snapshot, metadata):
        if snapshot.ready is not None:
            snapshot.ready.synchronize()
        # Validate on the CPU after the single batched readback. Never sort or
        # deduplicate the stored logical positions.
        values = snapshot.values.numpy()
        ticket = snapshot.ticket
        for i, ((req_id, _), row) in enumerate(zip(ticket.rows, metadata, strict=True)):
            if row is not None and req_id in self._files:
                self._request_task(self._append_row, req_id, ticket, row, snapshot.layers, values[:, i])

    def _append_row(self, req_id, ticket, row, layer_ids, values):
        pos, token, status = row
        file = self._files[req_id]
        if pos < file.prompt_len or status not in ("confirmed", "draft_accepted", "draft_rejected"):
            raise ValueError(f"Invalid decode trace row for {req_id} at {pos}: {status}")
        layers = {}
        for layer, ids in zip(layer_ids, values, strict=True):
            if (ids < -1).any() or (ids > pos).any():
                raise ValueError(f"Invalid logical Top-K position for {req_id} at {pos}, layer {layer}")
            layers[layer] = ids[ids != -1].tolist()
        file.append(
            ticket.stage,
            int(pos),
            {
                "forward_id": ticket.forward_id,
                "input_token_id": int(token),
                "input_status": status,
                "layers": layers,
            },
        )

    def _finish(self, req_id, complete):
        file = self._files.pop(req_id, None)
        if file is not None:
            file.finish(complete)

    def finish(self, finished_req_ids, aborted_req_ids=None):
        for req_id in finished_req_ids:
            if req_id in self.steps:
                self._queue(self._request_task, self._finish, req_id, req_id not in (aborted_req_ids or ()))

    def _close_files(self):
        while self._files:
            req_id, file = self._files.popitem()
            try:
                file.finish(False)
            except OSError:
                logger.exception("Could not close partial decode Top-K trace for request %r", req_id)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            while self._pending:
                self._pending.popleft().result()
        finally:
            self._writer.shutdown(wait=True)
            self._close_files()
