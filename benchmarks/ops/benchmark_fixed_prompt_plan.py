# SPDX-License-Identifier: Apache-2.0
"""Compare CPU copy-list construction with per-token inputs and with a page plan."""

import argparse
from pathlib import Path
from runpy import run_path
from statistics import median
from timeit import timeit

import numpy as np


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmcache-ascend", type=Path, default=repo.parent / "LMCache-Ascend")
    args = parser.parse_args()
    # Load just the CPU planners; running this benchmark does not require CANN.
    plan = run_path(str(repo / "vllm_ascend/distributed/kv_transfer/sparse_offload/resident_sorted_cache.py"))[
        "plan_fixed_prompt"
    ]
    pack_rows = run_path(str(args.lmcache_ascend / "lmcache_ascend/v1/npu_connector/prompt_prewarm.py"))["_copy_runs"]

    length, window, block, chunk = 65536, 16384, 128, 1024
    pages = np.arange(7, 7 + 2 * (window // block), 2, dtype=np.int32)
    capacity = (int(pages.max()) + 1) * block
    for world, rank in [(1, 0), (4, 1)]:
        geometry = length, length - 1, window, block, world, rank, pages, 4096

        def per_token(geometry=geometry):
            return pack_rows(*plan(*geometry).token_rows(), chunk, length - 1, capacity)

        def per_page(geometry=geometry):
            return plan(*geometry).copy_runs(chunk, capacity)

        np.testing.assert_array_equal(per_page(), per_token())
        samples = {per_token: [], per_page: []}
        iterations = 100
        for trial in range(11):
            for fn in ((per_token, per_page) if trial % 2 else (per_page, per_token)):
                samples[fn].append(timeit(fn, number=iterations) * 1000 / iterations)
        print(f"DCP={world} rank={rank} runs={len(per_page())} "
              f"per_token_ms={median(samples[per_token]):.4f} per_page_ms={median(samples[per_page]):.4f}")


if __name__ == "__main__":
    main()
