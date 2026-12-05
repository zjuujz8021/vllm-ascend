# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import vllm.v1.kv_cache_interface
from typing_extensions import Self
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import MLAAttentionSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class AscendMLAAttentionSpec(MLAAttentionSpec):
    """MLAAttentionSpec extended to support DSA models, with optional Sparse C8 support.

    When Sparse C8 is enabled, the KV cache tuple changes from
    (kv_cache[0]: bfloat16, kv_cache[1]: bfloat16, kv_cache[2]: bfloat16)
    to
    (kv_cache[0]: bfloat16, kv_cache[1]: bfloat16, kv_cache[2]: int8, kv_cache[3]: float16).

    The semantic meaning of each KV cache entry is as follows:
    1. kv_cache[0] stores kv_lora.
    2. kv_cache[1] stores k_rope.
    3. kv_cache[2] stores the key tensor from the indexer module.
    4. kv_cache[3] stores the key scale tensor from the indexer module,
       and exists only when Sparse C8 is enabled.

    The main changes are as follows:
    1. The key tensor from the indexer module stored in kv_cache[2] is
       converted from bf16 to int8 to reduce memory usage. It is then
       processed with int8 precision in Lightning_indexer computation
       to improve computational efficiency.
    2. The quantization scale of the key tensor in the indexer module
       must also be stored for the Lightning_indexer_quant operator,
       and is therefore saved in kv_cache[3].
    """

    sparse_head_dim: tuple[int, ...] | None = None
    cache_sparse_c8: bool = False
    c8_k_cache_dtype: torch.dtype = torch.int8
    c8_k_scale_cache_dtype: torch.dtype = torch.float16
    # None is the original homogeneous layout; a tuple selects C8 owners in
    # a mixed group while retaining common logical block IDs for every layer.
    indexer_c8_layer_names: tuple[str, ...] | None = None

    indexer_paired_banks: bool = False
    shared_pool_alignment_bytes: int = 0
    # Verified external compact-D residency policy; latent group only.
    dsa_compact_startup_scratch_tokens: int = 0
    dsa_compact_startup_dense_tokens: int = 0
    # Qualified two-group decoder layout. The indexer has one full replica.
    dsa_dcp_size: int | None = None
    # Global head-plus-tail prompt budget reserved outside dynamic scratch.
    dsa_compact_startup_resident_prompt_tokens: int = 0

    def max_memory_usage_bytes(self, vllm_config: "VllmConfig") -> int:
        if self.dsa_dcp_size is None:
            return super().max_memory_usage_bytes(vllm_config)
        return cdiv(
            vllm_config.model_config.max_model_len, self.block_size * self.dsa_dcp_size
        ) * self.page_size_bytes

    @property
    def shared_indexer_key_dtype(self) -> torch.dtype:
        return self.dtype if self.indexer_c8_layer_names is not None else self.c8_k_cache_dtype

    @property
    def indexer_scale_layer_count(self) -> int | None:
        return len(self.indexer_c8_layer_names) if self.indexer_c8_layer_names is not None else None

    def is_indexer_c8_layer(self, name: str) -> bool:
        return self.cache_sparse_c8 and (
            self.indexer_c8_layer_names is None or name in self.indexer_c8_layer_names
        )

    @property
    def indexer_scale_page_size_bytes(self) -> int:
        """Scale sidecar charged separately from shared Group-1 key storage."""
        if self.cache_sparse_c8 and self.sparse_head_dim is not None and len(self.sparse_head_dim) == 1:
            factor = 2 if self.indexer_c8_layer_names is not None and not self.indexer_paired_banks else 1
            return factor * self.block_size * self.num_kv_heads * get_dtype_size(self.c8_k_scale_cache_dtype)
        return 0

    @property
    def page_size_bytes(self) -> int:
        if self.cache_sparse_c8:
            assert self.sparse_head_dim is not None
            if len(self.sparse_head_dim) == 1:
                return (
                    self.block_size
                    * self.num_kv_heads
                    * self.sparse_head_dim[0]
                    * get_dtype_size(self.shared_indexer_key_dtype)
                    + self.indexer_scale_page_size_bytes
                )
            assert len(self.sparse_head_dim) == 3
            num_heads_per_page = self.block_size * self.num_kv_heads
            # kv_cache[0]: bfloat16, kv_cache[1]: bfloat16
            kv_lora_rank, qk_rope_head_dim = self.sparse_head_dim[:2]
            k_pe_nope_bytes = num_heads_per_page * (kv_lora_rank + qk_rope_head_dim) * get_dtype_size(self.dtype)
            # kv_cache[2]: int8
            index_head_dim = self.sparse_head_dim[-1]
            indexer_k_bytes = num_heads_per_page * index_head_dim * get_dtype_size(self.c8_k_cache_dtype)
            # kv_cache[3]: float16
            # since the scale is stored per token, head_dim is set to 1.
            index_scale_head_dim = 1
            indexer_k_scale_bytes = (
                num_heads_per_page * index_scale_head_dim * get_dtype_size(self.c8_k_scale_cache_dtype)
            )
            return k_pe_nope_bytes + indexer_k_bytes + indexer_k_scale_bytes

        return self.block_size * self.num_kv_heads * self.head_size * get_dtype_size(self.dtype)

    @property
    def sparse_kv_cache_ratio(self) -> tuple[float, float, float, float | None]:
        """
        Compute the relative byte share of each KV cache entry.

        Returns:
            A tuple containing the ratios for:
            - kv_cache[0]
            - kv_cache[1]
            - kv_cache[2]
            - kv_cache[3] (None if Sparse C8 is disabled)
        """

        assert self.sparse_head_dim is not None

        def get_sparse_head_dim_virtual() -> tuple[int, int, int, int]:
            assert self.sparse_head_dim is not None
            assert self.cache_sparse_c8 is True

            kv_lora_rank, qk_rope_head_dim, index_k_head_dim = self.sparse_head_dim

            factor = get_dtype_size(self.dtype) // get_dtype_size(self.c8_k_cache_dtype)
            index_k_head_dim_virtual = index_k_head_dim // factor

            assert get_dtype_size(self.dtype) == get_dtype_size(self.c8_k_scale_cache_dtype)
            index_k_scale_head_dim_virtual = 1

            return (
                kv_lora_rank,
                qk_rope_head_dim,
                index_k_head_dim_virtual,
                index_k_scale_head_dim_virtual,
            )

        if self.cache_sparse_c8:
            virtual_dims = get_sparse_head_dim_virtual()
            total_virtual_head_dim = sum(virtual_dims)

            return (
                total_virtual_head_dim / virtual_dims[0],  # kv_cache[0]
                total_virtual_head_dim / virtual_dims[1],  # kv_cache[1]
                total_virtual_head_dim / virtual_dims[2],  # kv_cache[2]
                total_virtual_head_dim / virtual_dims[3],  # kv_cache[3]
            )

        return (
            self.head_size / self.sparse_head_dim[0],  # kv_cache[0]
            self.head_size / self.sparse_head_dim[1],  # kv_cache[1]
            self.head_size / self.sparse_head_dim[2],  # kv_cache[2]
            None,  # kv_cache[3] does not exist
        )

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, MLAAttentionSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be MLAAttentionSpec."
        )
        cache_dtype_str_set = set(spec.cache_dtype_str for spec in specs)
        assert len(cache_dtype_str_set) == 1, (
            "All attention layers in the same KV cache group must use the same quantization method."
        )
        # Layers with different per-token sizes (e.g. DSA un-bundled latent head_size=576
        # vs indexer head_size=128) must NOT collapse into one merged spec — otherwise the
        # smaller page is applied to all layers, mis-sizing the larger ones and over-counting
        # num_blocks. Asserting here makes is_kv_cache_spec_uniform() route them to the
        # per-layer UniformTypeKVCacheSpecs path instead.
        assert len({spec.head_size for spec in specs}) == 1, (
            "All attention layers in the same KV cache group must have the same head_size."
        )
        assert len({spec.sparse_head_dim for spec in specs}) == 1, (
            "All attention layers in the same KV cache group must have the same sparse_head_dim."
        )
        assert (
            len(
                {
                    (
                        spec.cache_sparse_c8,
                        spec.indexer_c8_layer_names,
                        spec.indexer_paired_banks,
                        spec.shared_pool_alignment_bytes,
                        spec.dsa_compact_startup_scratch_tokens,
                        spec.dsa_compact_startup_dense_tokens,
                        spec.dsa_compact_startup_resident_prompt_tokens,
                        spec.dsa_dcp_size,
                    )
                    for spec in specs
                }
            )
            == 1
        ), "All layers in a KV group must share one layout and precision policy."
        return cls(
            block_size=specs[0].block_size,
            num_kv_heads=specs[0].num_kv_heads,
            head_size=specs[0].head_size,
            sparse_head_dim=specs[0].sparse_head_dim,
            dtype=specs[0].dtype,
            cache_dtype_str=cache_dtype_str_set.pop(),
            cache_sparse_c8=specs[0].cache_sparse_c8,
            indexer_c8_layer_names=specs[0].indexer_c8_layer_names,
            indexer_paired_banks=specs[0].indexer_paired_banks,
            shared_pool_alignment_bytes=specs[0].shared_pool_alignment_bytes,
            dsa_compact_startup_scratch_tokens=specs[0].dsa_compact_startup_scratch_tokens,
            dsa_compact_startup_dense_tokens=specs[0].dsa_compact_startup_dense_tokens,
            dsa_compact_startup_resident_prompt_tokens=specs[0].dsa_compact_startup_resident_prompt_tokens,
            dsa_dcp_size=specs[0].dsa_dcp_size,
        )


vllm.v1.kv_cache_interface.MLAAttentionSpec = AscendMLAAttentionSpec

# The upstream DeepseekV32IndexerBackend reports CUDA kernel block sizes ([64]).
# On Ascend the indexer cache layout uses 128-token kernel blocks; in DSA
# two-group mode the runner queries this to split logical blocks into kernel
# blocks, so it must report 128 (single-group mode never queries it).
import vllm.v1.attention.backends.mla.indexer as _vllm_dsv32_indexer  # noqa: E402

_vllm_dsv32_indexer.DeepseekV32IndexerBackend.get_supported_kernel_block_sizes = staticmethod(lambda: [128])
