#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
from collections.abc import Callable
from typing import Any

from vllm.v1.core.dsa_shared_pool import layerwise_prefill_bank_count


def _strict_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "true" if default else "false")
    normalized = raw.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false', got {raw!r}")

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    "PD_SERVING_PERF": lambda: os.getenv("PD_SERVING_PERF", "0").strip().lower(),
    "VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE": lambda: _strict_bool_env(
        "VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE"
    ),
    # Non-secret P-node bank rotation depth. Positive integer, default 4;
    # ignored unless the P-node switch above is true. Read before startup.
    "VLLM_ASCEND_LAYERWISE_PREFILL_NUM_BANKS": layerwise_prefill_bank_count,
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to enable MatmulAllReduce fusion kernel when tensor parallel is enabled.
    # this feature is supported in A2, and eager mode will get better performance.
    "VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE", "0"))),
    # Whether to enable FlashComm optimization when tensor parallel is enabled.
    # This feature will get better performance when concurrency is large.
    "VLLM_ASCEND_ENABLE_FLASHCOMM1": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0"))),
    # Whether to enable FLASHCOMM2. Setting it to 0 disables the feature, while setting it to 1 or above enables it.
    # The specific value set will be used as the O-matrix TP group size for flashcomm2.
    # For a detailed introduction to the parameters and the differences and applicable scenarios
    # between this feature and FLASHCOMM1, please refer to the feature guide in the documentation.
    "VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE": lambda: int(os.getenv("VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE", 0)),
    # Whether to enable msMonitor tool to monitor the performance of vllm-ascend.
    "MSMONITOR_USE_DAEMON": lambda: bool(int(os.getenv("MSMONITOR_USE_DAEMON", "0"))),
    # Whether to enable MLAPO optimization for DeepSeek W8A8 series models.
    # This option is enabled by default. MLAPO can improve performance, but
    # it will consume more NPU memory. If reducing NPU memory usage is a higher priority
    # for your DeepSeek W8A8 scene, then disable it.
    "VLLM_ASCEND_ENABLE_MLAPO": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MLAPO", "1"))),
    # Whether to enable weight cast format to FRACTAL_NZ.
    # 0: close nz;
    # 1: only quant case enable nz;
    # 2: enable nz as long as possible.
    "VLLM_ASCEND_ENABLE_NZ": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_NZ", 1)),
    # Decide whether we should enable CP parallelism.
    "VLLM_ASCEND_ENABLE_CONTEXT_PARALLEL": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_CONTEXT_PARALLEL", "0"))),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Whether to enable fused mc2(`dispatch_gmm_combine_decode`/`dispatch_ffn_combine` operator)
    # 0, or not set: default ALLTOALL and MC2 will be used.
    # 1: ALLTOALL and MC2 might be replaced by `dispatch_ffn_combine` operator.
    # `dispatch_ffn_combine` can be used only for moe layer with W8A8, EP<=32, non-mtp, non-dynamic-eplb.
    # 2: MC2 might be replaced by `dispatch_gmm_combine_decode` operator.
    # `dispatch_gmm_combine_decode` can be used only for **decode node** moe layer
    # with W8A8. And MTP layer must be W8A8.
    "VLLM_ASCEND_ENABLE_FUSED_MC2": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_FUSED_MC2", "0")),
    # Whether to anbale balance scheduling
    "VLLM_ASCEND_BALANCE_SCHEDULING": lambda: bool(int(os.getenv("VLLM_ASCEND_BALANCE_SCHEDULING", "0"))),
    # use fused op transpose_kv_cache_by_block, default is True
    "VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK": lambda: bool(
        int(os.getenv("VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK", "1"))
    ),
    # Enable DSA latent KV offload for GLM5.1 (GlmMoeDsa): at prefill end the MLA
    # latent KV is offloaded to LMCache and only the indexer-selected top-k tokens
    # are gathered back per decode step, while the indexer-key cache stays resident.
    # Only effective for DSA / sparse-attention (SFA backend) models. Default off.
    "VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD", "0"))),
    # DSA latent offload staging gate (bring-up). 0 (Stage 1/2): keep the paged latent
    # write so the offload path can be compared against native sparse attention.
    # 1 (Stage 3): stop writing the paged latent (it lives only in LMCache + decode
    # store) to actually free NPU memory. Default 0. Only effective with the offload
    # flag on AND the SFA kernel-redirect wiring done (see sparse_offload/INTEGRATION.md).
    "VLLM_ASCEND_DSA_OFFLOAD_FREE_PAGED": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_OFFLOAD_FREE_PAGED", "0"))),
    # DSA latent offload parity check (bring-up). When 1, the SFA decode path runs both
    # the scratch-gather and the native paged sparse attention and logs/asserts their
    # outputs match. Use during Step 2 of bring-up; disable in production (it doubles
    # the attention cost). Default 0.
    "VLLM_ASCEND_DSA_UNBUNDLE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_UNBUNDLE", "0"))),
    # DSA Step A: latent and indexer become two REAL KV cache groups with separate
    # block tables and per-group block pools (the vLLM fork gates its side on the
    # same variable, read as a raw env there). Requires VLLM_ASCEND_DSA_UNBUNDLE=1
    # and --no-enable-prefix-caching. Prerequisite for freeing latent blocks at
    # end of prefill (DSA latent offload P2). Default 0.
    "VLLM_ASCEND_DSA_TWO_GROUPS": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_TWO_GROUPS", "0"))),
    # DSA shared bundle pool. Requires DSA_UNBUNDLE=1 and DSA_TWO_GROUPS=1.
    # vLLM owns one physical bundle allocator while exposing two logical block
    # tables: latent (k_nope+k_pe) and indexer. vLLM-Ascend backs sibling latent
    # and indexer layers with one raw tensor laid out as
    # [all k_nope pages][all k_pe pages].
    "VLLM_ASCEND_DSA_SHARED_POOL": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_SHARED_POOL", "1"))),
    # Debug/compat switch: disable DSA indexer LMCache/index-offload hooks.
    # When enabled, unbundled indexer 1-tuple caches stay resident and are not
    # registered with LMCache connectors that cannot permute 1-tuple KV entries.
    "VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_DISABLE_INDEX_LMCACHE", "0"))),
    # DSA Step B staging. Requires TWO_GROUPS=1 + the LMCache connector.
    # 1 (B2): decode reads prefill-selected latent from the compact scratch
    #   (request's first ceil(k/block_size) latent blocks, filled by LMCache);
    #   decode-selected latent is read in place (absolute positions). Latent
    #   blocks are NOT freed yet — outputs must match the resident path.
    # 2 (B2+B1): additionally free the latent blocks [k .. prompt) at end of
    #   prefill (the actual memory saving). Default 0.
    "VLLM_ASCEND_DSA_SHRINK_LATENT": lambda: int(os.getenv("VLLM_ASCEND_DSA_SHRINK_LATENT", "0")),
    # Select the production sharded sparse-index operator for MTP=1/2. MTP=1
    # bypasses sort/union inside that operator; MTP=2 uses request-sharded
    # sort/union. 1 (default) enables it; 0 keeps the legacy staged operator as
    # a compatibility fallback. Non-sensitive.
    "VLLM_ASCEND_DSA_MTP_SHARDED_SORT": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSA_MTP_SHARDED_SORT", "1"))
    ),
    # Reuse compact-scratch rows that already contain this decode step's
    # request-union tokens. 1 (default) enables the sorted-shard resident
    # planner, so LMCache receives only misses. 0 keeps the ordinary
    # split-boundary union and retrieves its complete payload every step.
    # Read during model initialization; changing it requires a worker restart.
    "VLLM_ASCEND_DSA_RESIDENT_CACHE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSA_RESIDENT_CACHE", "1"))
    ),
    # Share resident planning across structural target indexer groups.
    # 0 (default): per-layer planning; 1: common-slot fixed/bounded decode.
    # Non-sensitive. Read at initialization; changing it requires a restart.
    "VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN", "0"))
    ),
    # Experimental Group-0 prefetch across shared-indexer layers. Non-sensitive.
    # 0 (default): serial; 1: full-graph overlap. Worker restart required.
    "VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP", "0"))
    ),
    # Exact resident union/state-update kernels. 1 (default) enables, 0 selects
    # baseline. Non-sensitive; read before graph capture, worker restart required.
    "VLLM_ASCEND_DSA_RESIDENT_EXACT_KERNELS": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSA_RESIDENT_EXACT_KERNELS", "1"))
    ),
    # Fused sorted-resident serving planner. 0 (default) keeps the existing
    # exact/baseline selection; 1 uses query membership and exact state matching
    # on eligible resident decode. Non-sensitive; read before capture. Restart
    # workers to change it.
    "VLLM_ASCEND_DSA_RESIDENT_QUERY_MEMBERSHIP": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSA_RESIDENT_QUERY_MEMBERSHIP", "0"))
    ),
    # DCP compact resident slots: 0 (default) evicts unselected old tokens first;
    # 1 fills unused slots first. Does not affect DCP=1 or resident-only loads.
    # Non-sensitive; fixed before capture. Rebuild native ops and restart workers.
    "VLLM_ASCEND_DSA_DCP_FREE_SLOT_FIRST": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSA_DCP_FREE_SLOT_FIRST", "0"))
    ),
    # Non-DCP prompt suffix prewarming in existing D-side compact scratch.
    # Non-negative token count (default 0, disabled). Later misses may replace these rows.
    "VLLM_ASCEND_DSA_PROMPT_TAIL_PREWARM_TOKENS": lambda: int(
        os.getenv("VLLM_ASCEND_DSA_PROMPT_TAIL_PREWARM_TOKENS", "0")
    ),
    # Total global prompt tokens per compact DCP request to retain in fixed
    # Group-0 HBM pages. Keep the first page first, then use the rest for the
    # prompt suffix. Non-negative, 0 (default) disables. Non-sensitive;
    # set on D workers before startup so admission and graph replay agree.
    "VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS": lambda: int(
        os.getenv("VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS", "0")
    ),
    # Optional D-side directory for per-request DCP decode KV hit/miss JSONL.
    # Empty (default) disables collection. Set on all D ranks before capture. Non-sensitive.
    "VLLM_ASCEND_DSA_KV_HIT_LOG_DIR": lambda: os.getenv("VLLM_ASCEND_DSA_KV_HIT_LOG_DIR", ""),
    # Value shards assigned to each MTP row by the sorted resident planner.
    # The request-wide shard count is MTP * shards_per_row. The value must be
    # a power of two in [1, 4]. Read once during model initialization so graph
    # capture and replay use one fixed state/workspace layout.
    "VLLM_ASCEND_DSA_RESIDENT_SHARDS_PER_ROW": lambda: int(
        os.getenv("VLLM_ASCEND_DSA_RESIDENT_SHARDS_PER_ROW", "4")
    ),
    # Experimental SFA graph-capture proof of concept. When enabled, exact-Q1
    # decode is captured across layers, with selective LMCache retrieval as
    # the eager split operation.
    # Unsupported live batch shapes keep using the existing eager SFA forward;
    # incompatible model/runtime features fail fast during startup capture so
    # an explicitly requested POC cannot silently remain inactive.
    "VLLM_ASCEND_SFA_STAGED_GRAPH": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_STAGED_GRAPH", "0"))),
    # Experimental single target-forward ACL replay, including sparse loads.
    # 0 (default): original staged islands; 1: one root graph. Requires staged
    # SFA and bounded Q1/Q2 requests, including internal TP/DP/EP. Explicit
    # enforce_eager takes precedence (P nodes). Non-sensitive; restart required.
    "VLLM_ASCEND_SFA_FULL_GRAPH": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_FULL_GRAPH", "0"))),
    # DCP communicator workaround for captured AIV exchange corruption.
    # 0 (default): inherit HCCL_OP_EXPANSION_MODE; 1: force HOST for DCP only.
    # TP/EP/DP/MC2 keep their existing settings. Non-sensitive; startup-only,
    # requires worker restart and reserves HOST communication graph streams.
    "VLLM_ASCEND_DCP_HCCL_HOST": lambda: bool(int(os.getenv("VLLM_ASCEND_DCP_HCCL_HOST", "0"))),
    # 0 (default) late query gather; 1 overlap the same gather with independent
    # target preparation in full SFA graphs with shared resident plans.
    # Prefetched shared-index consumers retain late gathering; consumers with
    # a serial H2D load can overlap that load even without an indexer.
    # Staged/eager/MTP paths keep late submission. Non-sensitive; restart required.
    "VLLM_ASCEND_SFA_DCP_EARLY_GATHER": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_DCP_EARLY_GATHER", "0"))),
    # 0 (default): KV before Q; 1: project Q/start gathering before current-KV
    # writes on shared-index consumers, deferring incoming H2D waits to cache
    # access. Requires EARLY_GATHER and full target DCP graphs. Non-sensitive;
    # restart required. Experimental: qualify AIV contention on the target NPU.
    "VLLM_ASCEND_SFA_DCP_QUERY_FIRST": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_DCP_QUERY_FIRST", "0"))),
    # 0 (default): prefetch after SFA; 1: release next-layer H2D after output
    # packing, alongside async all-to-all. Requires full target DCP graphs and
    # SHARED_RETRIEVAL_OVERLAP. Non-sensitive; restart required. Benchmark AIV
    # contention and the shorter prefetch window before enabling in production.
    "VLLM_ASCEND_SFA_DCP_PREFETCH_AFTER_PACK": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SFA_DCP_PREFETCH_AFTER_PACK", "0"))
    ),
    # Experimental: combine stable target batch and preparation agreements.
    # 0 (default): existing protocol; 1: qualified MP TP x DP. Non-sensitive; restart required.
    "VLLM_ASCEND_SFA_SINGLE_AGREEMENT": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_SINGLE_AGREEMENT", "0"))),
    # Experimental independent DP graph buckets with CPU guardian supervision.
    # 0 (default): unchanged path; 1: qualified MC2 full-SFA MP cohorts only,
    # including validated local decoder DCP=TP on A2. DP must exceed one.
    # Takes precedence over SINGLE_AGREEMENT when qualified; otherwise that
    # flag controls the coordinated fallback. Non-sensitive, restart required.
    "VLLM_ASCEND_SFA_INDEPENDENT_DP": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_INDEPENDENT_DP", "0"))),
    # Guardian liveness lease in seconds, [2, 86400]; default 30. This is
    # independent of forward and startup timeouts. Non-sensitive; restart required.
    "VLLM_ASCEND_SFA_GUARD_TIMEOUT_S": lambda: float(os.getenv("VLLM_ASCEND_SFA_GUARD_TIMEOUT_S", "30")),
    # Experimental device MTP preparation for unchanged full-SFA decode batches.
    # 0 (default): original runner; 1: launch before CPU count reconciliation.
    # Non-sensitive, requires async MTP=1, PP=PCP=DCP=1 and a worker restart.
    "VLLM_ASCEND_SFA_ASYNC_MTP_PREP": lambda: bool(int(os.getenv("VLLM_ASCEND_SFA_ASYNC_MTP_PREP", "0"))),
    # Independently capture the MTP drafter as a FULL graph while the target
    # model uses staged SFA. Disabled by default; the target staged graph and
    # resident scratch reuse do not depend on this opt-in. Non-sensitive; read
    # during proposer initialization and requires a worker restart.
    "VLLM_ASCEND_SFA_STAGED_MTP_DRAFT_GRAPH": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SFA_STAGED_MTP_DRAFT_GRAPH", "0"))
    ),
    # Comma-separated positive exact-Q1 batch sizes, bounded by scheduler
    # capacity. Defaults to singleton capture; not sensitive.
    "VLLM_ASCEND_SFA_STAGED_GRAPH_CAPTURE_SIZES": lambda: os.getenv(
        "VLLM_ASCEND_SFA_STAGED_GRAPH_CAPTURE_SIZES",
        "1",
    ),
    # Number of blocks for the self-managed paged latent pool (Route 1). 0 = derive a
    # default from max_num_seqs. The pool holds prefill latent during prefill (freed
    # after) + decode latent, sized far below full-context. Tune up for long prompts.
    "VLLM_ASCEND_DSA_LATENT_POOL_BLOCKS": lambda: int(os.getenv("VLLM_ASCEND_DSA_LATENT_POOL_BLOCKS", "0")),
    # Storage device for the in-memory reference offload backend (the LMCache stand-in
    # used until the real adapter lands). "npu" keeps latent in device memory (no
    # memory relief, correctness-only); "cpu" stages latent in host RAM, simulating
    # an off-NPU LMCache — pair with Stage 2 to actually free NPU memory. Default npu.
    "VLLM_ASCEND_DSA_OFFLOAD_BACKEND_DEVICE": lambda: os.getenv("VLLM_ASCEND_DSA_OFFLOAD_BACKEND_DEVICE", "npu"),
    # Adapter-backed DSA latent hot cache (bring-up; default OFF). When on, decode
    # retrieves selected latent from an on-NPU pool (KVCacheAdapter) read in place by
    # the sparse-attn kernel, instead of the scratch-gather offload-manager path.
    "VLLM_ASCEND_DSA_USE_ADAPTER_CACHE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_USE_ADAPTER_CACHE", "0"))),
    # Adapter pool headroom over the per-step working set (>=1; larger -> more
    # cross-step reuse and more NPU memory). See adapter_cache.py sizing notes.
    "VLLM_ASCEND_DSA_ADAPTER_POOL_RATIO": lambda: float(os.getenv("VLLM_ASCEND_DSA_ADAPTER_POOL_RATIO", "1.5")),
    # Concurrency the adapter pool is sized for without thrash (0 -> max_num_seqs).
    "VLLM_ASCEND_DSA_ADAPTER_CONCURRENCY_CAP": lambda: int(os.getenv("VLLM_ASCEND_DSA_ADAPTER_CONCURRENCY_CAP", "0")),
    # Back the adapter latent pool with LMCache (host KV store) instead of the
    # in-memory reference backend. Default OFF: the in-memory backend keeps the CPU
    # parity path and a no-LMCache A/B baseline. On -> evicted pool blocks spill to
    # LMCache and misses reload from it (see adapter_cache.build_adapter_cache).
    "VLLM_ASCEND_DSA_USE_LMCACHE_BACKEND": lambda: bool(int(os.getenv("VLLM_ASCEND_DSA_USE_LMCACHE_BACKEND", "0"))),
    # DSA/LMCache trace logging. Default OFF because tensor summaries can force
    # NPU->CPU synchronization on the decode hot path.
    "VLLM_ASCEND_LMCACHE_DECODE_WINDOW_SAVE_COMMIT_DELAY_WINDOWS": lambda: max(
        int(
            os.getenv(
                "VLLM_ASCEND_LMCACHE_DECODE_WINDOW_SAVE_COMMIT_DELAY_WINDOWS",
                "0",
            )
        ),
        0,
    ),
    "VLLM_ASCEND_DSA_LMCACHE_CPU_GB": lambda: float(os.getenv("VLLM_ASCEND_DSA_LMCACHE_CPU_GB", "0")),
    # Opt-in ondemand-selected prefill for supported eager A2/A3 P-node deployments.
    # Default false; accepts true/false (case-insensitive); not sensitive.
    # See user_guide/feature_guide/selected_kv_prefill.md for deployment limits.
    "VLLM_ASCEND_ENABLE_SELECTED_KV_PREFILL": lambda: _strict_bool_env("VLLM_ASCEND_ENABLE_SELECTED_KV_PREFILL"),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
