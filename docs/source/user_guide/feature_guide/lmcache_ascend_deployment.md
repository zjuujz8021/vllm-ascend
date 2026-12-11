# LMCache-Ascend Deployment Guide

## Overview

LMCache-Ascend is a community maintained plugin for running LMCache on the Ascend NPU.

We provide a simple deployment guide here. For further info about deployment notes, please refer to [LMCache-Ascend doc](https://github.com/LMCache/LMCache-Ascend/blob/main/README.md)

## Getting Started

### Clone LMCache-Ascend Repo

Our repo contains a kvcache ops submodule for ease of maintenance, therefore we recommend cloning the repo with submodules.

```bash
cd /workspace
git clone --recurse-submodules https://github.com/LMCache/LMCache-Ascend.git
```

### Docker

```bash
cd /workspace/LMCache-Ascend
docker build -f docker/Dockerfile.a2.openEuler -t lmcache-ascend:v0.3.12-vllm-ascend-v0.11.0-openeuler .
```

Once that is built, run it with the following cmd

```bash
DEVICE_LIST="0,1,2,3,4,5,6,7"
docker run -it \
    --privileged \
    --cap-add=SYS_RESOURCE \
    --cap-add=IPC_LOCK \
    -p 8000:8000 \
    -p 8001:8001 \
    --name lmcache-ascend-dev \
    -e ASCEND_VISIBLE_DEVICES=${DEVICE_LIST} \
    -e ASCEND_RT_VISIBLE_DEVICES=${DEVICE_LIST} \
    -e ASCEND_TOTAL_MEMORY_GB=32 \
    -e VLLM_TARGET_DEVICE=npu \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/localtime:/etc/localtime \
    -v /var/log/npu:/var/log/npu \
    -v /dev/davinci_manager:/dev/davinci_manager \
    -v /dev/devmm_svm:/dev/devmm_svm \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /etc/hccn.conf:/etc/hccn.conf \
    lmcache-ascend:v0.3.12-vllm-ascend-v0.11.0-openeuler \
    /bin/bash
```

### Manual Installation

Assuming your working directory is ```/workspace``` and vllm/vllm-ascend have already been installed.

1. Install LMCache Repo

```bash
NO_CUDA_EXT=1 pip install lmcache==0.3.12
```

2. Install LMCache-Ascend Repo

```bash
cd /workspace/LMCache-Ascend
python3 -m pip install -v --no-build-isolation -e .
```

### Usage

For the experimental singleton DSA decode path with one target-model graph
replay, see [Single-forward SFA graph](sfa_full_graph.md).

We introduce a dynamic KVConnector via LMCacheAscendConnectorV1Dynamic, therefore LMCache-Ascend Connector can be used via the kv transfer config in the two following setting.

#### Online serving

```bash
python \
    -m vllm.entrypoints.openai.api_server \
    --port 8100 \
    --model /data/models/Qwen/Qwen3-32B \
    --trust-remote-code \
    --disable-log-requests \
    --block-size 128 \
    --kv-transfer-config '{"kv_connector":"LMCacheAscendConnector","kv_role":"kv_both"}'
```

#### Offline

```python
ktc = KVTransferConfig(
        kv_connector="LMCacheAscendConnector",
        kv_role="kv_both"
)
```

### Experimental shared-indexer resident planning

For structural `indexer_types` groups, set
`VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN=1` on the decoder before startup to run
the existing resident planner once per producer/consumer group. The default
is `0`; changing it requires a worker restart. Each layer still retrieves its
own KV and retains its private staged bridge copies.

This requires the existing two-group compact-scratch configuration
(`VLLM_ASCEND_DSA_TWO_GROUPS=1`, `VLLM_ASCEND_DSA_UNBUNDLE=1`,
`VLLM_ASCEND_DSA_SHRINK_LATENT=2`, resident caching enabled), top-k 2048,
at most one speculative token, and a common latent metadata/slot layout.
It supports fixed-width native decode, staged PIECEWISE decode, and the custom
full-target graph's bounded Q1/Q2 layout. In bounded graphs the producer packs,
plans and restores attention-row order once; consumers reuse that plan.
The existing staged-SFA configuration restrictions still apply, with eager
graph mode `NONE` also accepted. Draft layers and runtime-only IndexCache patterns are excluded.
Incompatible structural group layouts fail startup. Mixed/prefill fallback
uses the existing ordinary planner and invalidates shared residency.

Startup logs identify each `[SFA_SHARED_PLAN]` producer and its members.
Preemption invalidates shared residency even if a resumed request receives
the same physical block IDs. The Ascend fusion compiler keeps the group's
resident buffers in place instead of cloning them during functionalization.
After a partial forward failure, restart the worker: metadata may describe
KV fills that did not complete. Group state lives with the runner; graph
profiling/capture uses the existing private dummy state rows, and capacity
views never create separate real-request residency.

The host regression suite is
`tests/ut/distributed/kv_transfer/test_shared_resident_plan.py`. NPU planner
parity, repeated graph replay, and distinct layer-specific K/PE reachability
are covered by
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_shared_resident_plan.py`.
Before serving rollout, additionally compare deployed SFA/model outputs and
matched latency runs with the flag disabled/enabled. Device traces must show
one union/finalize/update sequence per eligible group, while per-layer KV
transfers remain. Measure bridge copies separately. Planner kernels are unchanged.

For an A/B comparison on this integration branch, retain
`VLLM_ASCEND_SFA_STAGED_GRAPH=1`, `VLLM_ASCEND_SFA_FULL_GRAPH=1`, PIECEWISE
compilation, and the same `VLLM_ASCEND_SFA_ASYNC_MTP_PREP` setting in both runs.
Change only `VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN` between `0` and `1`, then
restart every D worker. The shared-plan flag does not itself enable full graphs.

### Fixed prompt KV on DCP decode workers

Set the same global token budget per request on all D workers before startup.
The default is zero. With automatic context-length fitting, the allocator and
worker cap the budget at the final context length supported by available HBM.
Use the matching vLLM allocator, LMCache adapter and
rebuilt vLLM-Ascend native ops with a connector providing `prewarm_prompt_tail`.
Enabling a positive budget with an older native planner produces a rebuild
error during worker startup.

```bash
export VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS=16384
```

For a prompt of length `P`, budget `W` and page size `B`, the fixed region
holds up to `H = min(P, B, W)` tokens from the start of the prompt. The
remaining budget covers positions `[max(H, P - (W - H)), P)`. At the first
eligible compact decode, each DCP rank copies the recoverable Group-0 rows it
owns to dedicated HBM pages. With 128-token pages and a long prompt, the example
retains up to 128 head tokens and 16,256 tail tokens across the replica.
The two ranges stay anchored to the original prompt as new tokens arrive.

The DCP planner maps a selected position in either ready range directly to
an attention slot. Other historical positions use the existing scratch lookup
and miss transfers. Dedicated pages count against the shared KV pool for the
lifetime of the allocation. Page alignment and DCP ownership determine the
per-rank reservation.

The worker reports `DSA fixed resident prompt enabled` at startup. With
`PD_SERVING_PERF=detail`, the per-request event `decoder_fixed_prompt_prewarm`
reports the local `head_rows` and `tail_rows` after the transfer was submitted.

After rebuilding, run the graph replay and attention comparison on an Ascend
device from the vLLM-Ascend checkout.

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_dcp_free_slots_serving.py -k fixed_prompt_regions_graph_replay
```

To measure the effect, restart D workers with the budget set to `0` or to the
chosen window, keeping inputs, output lengths, concurrency and initial cache
conditions comparable. Compare TTFT and TPOT separately. Prewarming incurs an
initial transfer and can reduce the number of new H2D transfers during decode.

#### Per-request DCP KV hit counts

To collect hit counts, set `VLLM_ASCEND_DSA_KV_HIT_LOG_DIR` to an output
directory on all D workers before starting the service. The default is empty
(disabled). DCP rank 0 of the serving replica writes one `<request_id>.jsonl`
file. Each line records one decode round, starting at round 0, and the
request's original input length in tokens (`prompt_len`). The first
D-side query at the final prompt position counts as decode. The trace skips
earlier prefill chunks.

```json
{"round":0,"prompt_len":65536,"topk_total":8,"cache_miss_rate":0.25,"scratch_hit":1,"scratch_miss":2,"fixed_hit":3,"live_hit":2}
```

Each round sums the KV accesses of every participating SFA attention layer,
including the MTP layer, across the replica's DCP ranks. Within a layer the
planner merges both verification queries. If they both miss on position 20,
the transfer list contains one row for position 20 and `scratch_miss`
increases by one. If another layer also needs that position, it contributes
its own KV row, even when the two layers share a Top-K plan.

* `scratch_hit` counts selected positions already in dynamic scratch.
* `scratch_miss` counts unique rows the planner requested for transfer.
* `fixed_hit` counts accesses served by the prewarmed head or tail.
* `live_hit` counts accesses served directly by the live pages. For a dense
  resident request this includes its directly accessible prompt.
* `topk_total` is the sum of those four counts. With MTP=1 and K=2048 the
  upper bound is 4096 per layer. The total across layers can exceed 4096.
* `cache_miss_rate` is `scratch_miss / topk_total` after summing across
  layers and DCP ranks. It ranges from 0 to 1 and is `null` when the round
  contains no valid selections.

For accesses routed to historical KV, the denominator is
`fixed_hit + scratch_hit + scratch_miss`. Of these, `scratch_hit + scratch_miss`
fell outside the ready fixed region, and only `scratch_miss` needed a transfer.
Direct reads from live pages are tallied separately.

Each D node also writes `total.jsonl` in its trace directory. Point both
local DP replicas at the same node-local directory. Use a fresh directory per
experiment to keep runs separate. A replica refreshes the file after its last
active traced request finishes and on worker shutdown.

Rows are sorted by decode round. For each round, `sample_count` is the number
of requests that recorded that round on this node. Counts are averaged over
those requests. The final `"round":"all"` row averages the per-round means
with equal weight and reports the number of contributing rounds in
`sample_count`. At both levels, zero-count samples contribute to
`sample_count` and the count averages. The `cache_miss_rate` average uses
only defined rates and is `null` if none are defined.

Use a separate run for latency measurements: tracing snapshots slot IDs on
the NPU, deduplicates them and reduces the counters across DCP ranks each
round. Only the aggregated counters are copied to the host.
