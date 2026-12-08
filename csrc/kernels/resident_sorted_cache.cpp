/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"

// Only the isolated experimental translation unit enables these fast paths.
// The serving build keeps the original kernels without runtime flag checks.
#ifndef RESIDENT_EXPERIMENT_SKIP_UNCHANGED
#define RESIDENT_EXPERIMENT_SKIP_UNCHANGED 0
#endif
#ifndef RESIDENT_EXPERIMENT_COMPACT_REMAP
#define RESIDENT_EXPERIMENT_COMPACT_REMAP 0
#endif
#ifndef RESIDENT_EXPERIMENT_VECTOR_UNION
#define RESIDENT_EXPERIMENT_VECTOR_UNION 0
#endif
#ifndef RESIDENT_EXPERIMENT_UNION_STOP
#define RESIDENT_EXPERIMENT_UNION_STOP 0
#endif
#ifndef RESIDENT_EXPERIMENT_VECTOR_INTERSECTION
#define RESIDENT_EXPERIMENT_VECTOR_INTERSECTION 0
#endif
#ifndef RESIDENT_EXPERIMENT_VECTOR_STATE
#define RESIDENT_EXPERIMENT_VECTOR_STATE 0
#endif
#ifndef RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
#define RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP 0
#endif
#ifndef RESIDENT_FREE_SLOT_FIRST
#define RESIDENT_FREE_SLOT_FIRST 0
#endif

namespace {

constexpr uint32_t kDataBlockBytes = 32;
constexpr uint32_t kInt32PerDataBlock =
    kDataBlockBytes / sizeof(int32_t);
constexpr uint32_t kInt16PerDataBlock =
    kDataBlockBytes / sizeof(int16_t);
constexpr uint32_t kSortGroup = 32;
constexpr uint32_t kPairWidth = 2;
constexpr uint32_t kMergeWays = 4;
constexpr uint32_t kMaxResidentShards = 8;
constexpr uint32_t kResidentProbeDebugInts = 4 + 7 * kMaxResidentShards;
constexpr uint32_t kResidentFinalizeDebugInts = 16;
constexpr uint32_t kShardCurrentCount = 0;
constexpr uint32_t kShardMissCount = 1;
constexpr uint32_t kShardEvictableCount = 2;
constexpr uint32_t kShardOldCount = 3;
constexpr uint32_t kShardSelectedEvictCount = 4;

#ifdef RESIDENT_DCP_SHARDING
constexpr uint32_t kDcpBlockBits = 7;
constexpr uint32_t kDcpBlockSize = 1U << kDcpBlockBits;
constexpr uint32_t kDcpCountStride = 16;
#endif

#if defined(RESIDENT_DCP_SHARDING) || defined(RESIDENT_LOCAL_FIXED_PROMPT)
#define RESIDENT_FIXED_PROMPT
// The runner publishes generation and the two copied ranges after H2D.
// Lane 0 of the same 64-byte record belongs to the dynamic cache.
constexpr uint32_t kFixedGeneration = 1;
constexpr uint32_t kTailStart = 2;
constexpr uint32_t kTailEnd = 3;
constexpr uint32_t kTailSlotBias = 4;
constexpr uint32_t kHeadEnd = 5;
constexpr uint32_t kHeadSlotBias = 6;
// Union forwards this generation-checked snapshot in shard zero's cacheline.
constexpr uint32_t kMembershipTailStart = 8;
constexpr uint32_t kMembershipTailEnd = 9;
constexpr uint32_t kMembershipTailSlotBias = 10;
constexpr uint32_t kMembershipHeadEnd = 11;
constexpr uint32_t kMembershipHeadSlotBias = 12;

__aicore__ inline void BuildFixedMask(
    AscendC::LocalTensor<uint8_t> mask, AscendC::LocalTensor<int32_t> tokens,
    AscendC::LocalTensor<int32_t> clamped, int32_t start, int32_t end, uint32_t width)
{
    AscendC::Maxs(clamped, tokens, start, width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(clamped, clamped, end - 1, width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(mask, clamped, tokens, AscendC::CMPMODE::EQ, width);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void ExcludeFixedRange(
    AscendC::LocalTensor<uint8_t> selected, AscendC::LocalTensor<uint8_t> rangeMask,
    AscendC::LocalTensor<int32_t> tokens, AscendC::LocalTensor<int32_t> clamped,
    int32_t start, int32_t end, uint32_t width)
{
    BuildFixedMask(rangeMask, tokens, clamped, start, end, width);
    AscendC::Not(rangeMask.ReinterpretCast<uint16_t>(), rangeMask.ReinterpretCast<uint16_t>(), width / 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(),
        rangeMask.ReinterpretCast<uint16_t>(), width / 16);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void IncludeFixedRange(
    AscendC::LocalTensor<uint8_t> selected, AscendC::LocalTensor<uint8_t> rangeMask,
    AscendC::LocalTensor<int32_t> tokens, AscendC::LocalTensor<int32_t> clamped,
    int32_t start, int32_t end, uint32_t width)
{
    BuildFixedMask(rangeMask, tokens, clamped, start, end, width);
    AscendC::Or(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(),
        rangeMask.ReinterpretCast<uint16_t>(), width / 16);
    AscendC::PipeBarrier<PIPE_V>();
}

#endif

#ifdef RESIDENT_DCP_SHARDING
__aicore__ inline void KeepDcpOwner(
    AscendC::LocalTensor<uint8_t> selected,
    AscendC::LocalTensor<uint8_t> ownerMask,
    AscendC::LocalTensor<int32_t> tokens,
    AscendC::LocalTensor<int32_t> blocks,
    AscendC::LocalTensor<int32_t> scratch,
    uint32_t bits, uint32_t rank, uint32_t width)
{
    AscendC::ShiftRight(blocks, tokens, static_cast<int32_t>(kDcpBlockBits), width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(scratch, blocks, static_cast<int32_t>(bits), width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(scratch, scratch, static_cast<int32_t>(1U << bits), width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(blocks, blocks, scratch, width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(scratch, static_cast<int32_t>(rank), width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(ownerMask, blocks, scratch, AscendC::CMPMODE::EQ, width);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(),
        ownerMask.ReinterpretCast<uint16_t>(), width / 16);
    AscendC::PipeBarrier<PIPE_V>();
}
#endif

#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
// Only shard zero publishes the per-request row metadata. Finalize updates
// the eviction field in this cacheline and preserves the row metadata.
constexpr uint32_t kMembershipValidRows = 5;
constexpr uint32_t kMembershipBoundary = 6;
// Compare works on whole 256-byte vector repeats. Align assembly segments to
// one uint32 mask word so a row owner can publish their masks independently.
constexpr uint32_t kMembershipCompareLanes = 64;
constexpr uint32_t kMembershipMaskLanes = 32;

__aicore__ inline uint32_t MembershipAlignUp(uint32_t count, uint32_t alignment)
{
    return (count + alignment - 1) & ~(alignment - 1);
}

__aicore__ inline AscendC::GatherMaskParams MembershipGatherParams()
{
    AscendC::GatherMaskParams params;
    params.repeatTimes = 1;
    params.src0BlockStride = 1;
    params.src0RepeatStride = 8;
    params.src1RepeatStride = 8;
    return params;
}
#endif

template <AscendC::HardEvent event>
__aicore__ inline void Sync()
{
    const int32_t id =
        static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

// Scalar GM access uses a private per-AICore DCache. Shared 64-byte records
// must be refreshed before reads and published after their final write.
template <typename T>
__aicore__ inline T ReadGlobalScalarFresh(
    AscendC::GlobalTensor<T>& tensor,
    uint64_t offset)
{
    AscendC::DataCacheCleanAndInvalid<
        T,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(tensor[offset]);
    return tensor.GetValue(offset);
}

template <typename T>
__aicore__ inline void PublishGlobalCacheLine(
    AscendC::GlobalTensor<T>& tensor,
    uint64_t alignedOffset)
{
    AscendC::DataCacheCleanAndInvalid<
        T,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(tensor[alignedOffset]);
}

template <typename T>
__aicore__ inline void WriteGlobalScalarVisible(
    AscendC::GlobalTensor<T>& tensor,
    uint64_t alignedOffset,
    T value)
{
    tensor.SetValue(alignedOffset, value);
    AscendC::DataCacheCleanAndInvalid<
        T,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(tensor[alignedOffset]);
}

template <typename T>
__aicore__ inline void CopyLocalToGlobalExact(
    AscendC::GlobalTensor<T> dst,
    AscendC::LocalTensor<T> src,
    uint32_t count)
{
    if (count == 0) {
        return;
    }
    const uint32_t bytes = count * sizeof(T);
    if ((bytes & (kDataBlockBytes - 1)) == 0) {
        AscendC::DataCopy(dst, src, count);
        return;
    }
    const AscendC::DataCopyParams params{
        1,
        static_cast<uint16_t>(bytes),
        0,
        0};
    AscendC::DataCopyPad(dst, src, params);
}

template <typename T>
__aicore__ inline void CopyGlobalToLocalExact(
    AscendC::LocalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    uint32_t count)
{
    if (count == 0) {
        return;
    }
    const uint32_t bytes = count * sizeof(T);
    if ((bytes & (kDataBlockBytes - 1)) == 0) {
        AscendC::DataCopy(dst, src, count);
        return;
    }
    const AscendC::DataCopyParams params{
        1,
        static_cast<uint16_t>(bytes),
        0,
        0};
    AscendC::DataCopyPad(dst, src, params, {});
}

// This kernel is intentionally independent of the production staged-union
// kernels. One AIV owns one (request, token-value shard), so every output row
// and scalar count cacheline has exactly one writer.
//
// deduplicate=false is the MTP=1 path: the input row is unique by contract,
// but it must still be sorted for the resident intersection.
// deduplicate=true is the MTP=2 path: equal values from the two rows collapse
// to one shard-local union entry.
class DSAResidentShardedUnionKernel {
public:
#ifdef RESIDENT_DCP_SHARDING
    __aicore__ inline void InitDcp(uint32_t bits, uint32_t rank)
    {
        dcpBits_ = bits;
        dcpRank_ = rank;
    }
#endif
    __aicore__ inline void Init(
        __gm__ int32_t* topkIndices,
        __gm__ int32_t* splitBoundary,
        __gm__ int32_t* rowReqIndices,
        __gm__ int32_t* shardPacked,
        __gm__ int16_t* shardMapping,
        __gm__ int32_t* shardCounts,
        __gm__ int32_t* requestStateIndices,
        __gm__ int64_t* requestStateGenerations,
        __gm__ int32_t* stateTokens,
        __gm__ int16_t* stateSlots,
        __gm__ int32_t* stateCounts,
        __gm__ int64_t* stateGenerations,
        __gm__ int16_t* priorSlots,
        __gm__ int32_t* shardMissTokens,
        __gm__ int16_t* shardMissPositions,
        __gm__ int16_t* shardEvictableSlots,
        uint32_t requestCount,
        uint32_t stateRowCount,
        uint32_t dummyStateBase,
        uint32_t rowsPerRequest,
        uint32_t rowWidth,
        uint32_t shardCount,
        uint32_t shardCapacity,
        uint32_t shardCountStride,
        uint32_t shardCountRequestStride,
        uint32_t generationStride)
    {
        requestCount_ = requestCount;
        stateRowCount_ = stateRowCount;
        dummyStateBase_ = dummyStateBase;
        rowsPerRequest_ = rowsPerRequest;
        rowWidth_ = rowWidth;
        requestWidth_ = rowsPerRequest_ * rowWidth_;
        shardCount_ = shardCount;
        shardCapacity_ = shardCapacity;
        shardCountStride_ = shardCountStride;
        shardCountRequestStride_ = shardCountRequestStride;
        generationStride_ = generationStride;
        deduplicate_ = rowsPerRequest_ > 1;
        uint32_t shifted = shardCount_;
        while (shifted > 1) {
            ++shardBits_;
            shifted >>= 1;
        }

        topkIndices_.SetGlobalBuffer(
            topkIndices,
            static_cast<uint64_t>(requestCount_) * requestWidth_);
        splitBoundary_.SetGlobalBuffer(
            splitBoundary,
            static_cast<uint64_t>(requestCount_) * rowsPerRequest_);
        rowReqIndices_.SetGlobalBuffer(
            rowReqIndices,
            static_cast<uint64_t>(requestCount_) * rowsPerRequest_);
        shardPacked_.SetGlobalBuffer(
            shardPacked,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * shardCapacity_);
        shardMapping_.SetGlobalBuffer(
            shardMapping,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * requestWidth_);
        shardCounts_.SetGlobalBuffer(
            shardCounts,
            static_cast<uint64_t>(requestCount_)
                * shardCountRequestStride_);
        requestStateIndices_.SetGlobalBuffer(
            requestStateIndices, requestCount_);
        requestStateGenerations_.SetGlobalBuffer(
            requestStateGenerations, requestCount_);
        const uint64_t stateShardElements =
            static_cast<uint64_t>(stateRowCount_) * shardCount_
            * shardCapacity_;
        stateTokens_.SetGlobalBuffer(
            stateTokens, stateShardElements);
        stateSlots_.SetGlobalBuffer(
            stateSlots, stateShardElements);
        stateCounts_.SetGlobalBuffer(
            stateCounts,
            static_cast<uint64_t>(stateRowCount_)
                * shardCountRequestStride_);
        stateGenerations_.SetGlobalBuffer(
            stateGenerations,
            static_cast<uint64_t>(stateRowCount_)
                * generationStride_);
        priorSlots_.SetGlobalBuffer(
            priorSlots,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * shardCapacity_);
        shardMissTokens_.SetGlobalBuffer(
            shardMissTokens,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * shardCapacity_);
        shardMissPositions_.SetGlobalBuffer(
            shardMissPositions,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * shardCapacity_);
        shardEvictableSlots_.SetGlobalBuffer(
            shardEvictableSlots,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * shardCapacity_);

        const uint32_t rowBytes = rowWidth_ * sizeof(int32_t);
        const uint32_t requestBytes =
            requestWidth_ * sizeof(int32_t);
        const uint32_t pairBytes =
            shardCapacity_ * kPairWidth * sizeof(float);
        const uint32_t maskBytes = rowWidth_ / 8;
        pipe_.InitBuffer(inputBuf_, rowBytes);
        pipe_.InitBuffer(workBuf_, rowBytes);
        pipe_.InitBuffer(clampedBuf_, rowBytes);
        pipe_.InitBuffer(indexBuf_, rowBytes);
        pipe_.InitBuffer(compactTokenBuf_, requestBytes);
        pipe_.InitBuffer(compactIndexBuf_, requestBytes);
        pipe_.InitBuffer(sortSrcBuf_, pairBytes);
        pipe_.InitBuffer(sortTmpBuf_, pairBytes);
        pipe_.InitBuffer(sortedTokenBuf_, requestBytes);
        pipe_.InitBuffer(
            mappingBuf_, requestWidth_ * sizeof(int16_t));
        pipe_.InitBuffer(shardMaskBuf_, maskBytes);
        const uint32_t unionMaskBytes =
            (RESIDENT_EXPERIMENT_VECTOR_UNION || RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP)
            ? requestWidth_ / 8 : maskBytes;
        pipe_.InitBuffer(nonNegativeMaskBuf_, unionMaskBytes);
        pipe_.InitBuffer(beforeBoundaryMaskBuf_, maskBytes);
        pipe_.InitBuffer(selectedMaskBuf_, unionMaskBytes);
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        // The third compare mask lives only during post-sort compaction.
        pipe_.InitBuffer(nextOwnerMaskBuf_, unionMaskBytes);
#endif
    }

    __aicore__ inline void Process()
    {
        const uint32_t logicalBlockCount = requestCount_ * shardCount_;
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t block = AscendC::GetBlockIdx();
             block < logicalBlockCount;
             block += physicalBlockCount) {
            ProcessBlock(block);
        }
    }

    __aicore__ inline void ProcessBlock(uint32_t block)
    {
        const uint32_t request = block / shardCount_;
        const uint32_t shard = block % shardCount_;

        const uint64_t shardOffset =
            (static_cast<uint64_t>(request) * shardCount_ + shard)
            * shardCapacity_;
        const uint64_t mappingOffset =
            (static_cast<uint64_t>(request) * shardCount_ + shard)
            * requestWidth_;
        const uint64_t countOffset =
            static_cast<uint64_t>(request) * shardCountRequestStride_
            + shard * shardCountStride_;

        const int32_t state = ReadGlobalScalarFresh(requestStateIndices_, request);
        const bool realState = state >= 0 && state < static_cast<int32_t>(dummyStateBase_);
        const uint32_t safeState = realState ? static_cast<uint32_t>(state) : dummyStateBase_ + request;
        const int64_t requestedGeneration = ReadGlobalScalarFresh(requestStateGenerations_, request);
        const uint64_t record = static_cast<uint64_t>(safeState) * generationStride_;
        const int64_t storedGeneration = ReadGlobalScalarFresh(stateGenerations_, record);
#ifdef RESIDENT_FIXED_PROMPT
        int32_t tailStart = 0, tailEnd = 0, tailSlotBias = 0, headEnd = 0, headSlotBias = 0;
        if (realState && stateGenerations_.GetValue(record + kFixedGeneration) == requestedGeneration) {
            tailStart = static_cast<int32_t>(stateGenerations_.GetValue(record + kTailStart));
            tailEnd = static_cast<int32_t>(stateGenerations_.GetValue(record + kTailEnd));
            tailSlotBias = static_cast<int32_t>(stateGenerations_.GetValue(record + kTailSlotBias));
            headEnd = static_cast<int32_t>(stateGenerations_.GetValue(record + kHeadEnd));
            headSlotBias = static_cast<int32_t>(stateGenerations_.GetValue(record + kHeadSlotBias));
        }
#endif

        auto input = inputBuf_.Get<int32_t>();
        auto work = workBuf_.Get<int32_t>();
        auto clamped = clampedBuf_.Get<int32_t>();
        auto indices = indexBuf_.Get<int32_t>();
        auto compactTokens = compactTokenBuf_.Get<int32_t>();
        auto compactIndices = compactIndexBuf_.Get<int32_t>();
        auto src = sortSrcBuf_.Get<float>();
        auto tmp = sortTmpBuf_.Get<float>();
        auto sortedTokens = sortedTokenBuf_.Get<int32_t>();
        auto mapping = mappingBuf_.Get<int16_t>();
        auto shardMask = shardMaskBuf_.Get<uint8_t>();
        auto nonNegativeMask = nonNegativeMaskBuf_.Get<uint8_t>();
        auto beforeBoundaryMask =
            beforeBoundaryMaskBuf_.Get<uint8_t>();
        auto selectedMask = selectedMaskBuf_.Get<uint8_t>();
        auto srcInt = src.ReinterpretCast<int32_t>();

        AscendC::Duplicate(
            compactTokens,
            static_cast<int32_t>(0x7FFFFFFF),
            requestWidth_);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::GatherMaskParams gatherParams;
        gatherParams.repeatTimes = 1;
        gatherParams.src0BlockStride = 1;
        gatherParams.src0RepeatStride = 8;
        gatherParams.src1RepeatStride = 8;
        uint32_t compactEnd = 0;
        uint32_t selectedElements = 0;
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        uint32_t validRows = 0;
        int32_t boundaries[2] = {};
#endif
        bool paddingZeroReady = false;
        bool paddingWritePending = false;
        for (uint32_t mtpRow = 0; mtpRow < rowsPerRequest_; ++mtpRow) {
            const uint32_t row = request * rowsPerRequest_ + mtpRow;
            if (ReadGlobalScalarFresh(rowReqIndices_, row) !=
                static_cast<int32_t>(request)) {
                // The standalone planner clears graph-padding rows.  Keep
                // the resident planner's contract identical: its remapper
                // deliberately preserves positions that were not selected,
                // so leaving this row untouched would forward arbitrary
                // indexer output into sparse attention.  Shard zero is the
                // sole writer; sibling shards already skip this row.
                if (shard == 0) {
                    if (!paddingZeroReady) {
                        AscendC::Duplicate(
                            input, static_cast<int32_t>(0), rowWidth_);
                        AscendC::PipeBarrier<PIPE_V>();
                        Sync<AscendC::HardEvent::V_MTE3>();
                        paddingZeroReady = true;
                    }
                    const uint64_t paddingOffset =
                        static_cast<uint64_t>(request) * requestWidth_
                        + static_cast<uint64_t>(mtpRow) * rowWidth_;
                    CopyLocalToGlobalExact(
                        topkIndices_[paddingOffset], input, rowWidth_);
                    paddingWritePending = true;
                }
                continue;
            }
            if (paddingWritePending) {
                // A later valid MTP row reuses ``input`` as its MTE2
                // destination.  Do not overwrite the zero source until all
                // earlier padding writes have consumed it.
                Sync<AscendC::HardEvent::MTE3_MTE2>();
                paddingWritePending = false;
            }
            paddingZeroReady = false;
            const uint64_t inputOffset =
                static_cast<uint64_t>(request) * requestWidth_
                + static_cast<uint64_t>(mtpRow) * rowWidth_;
            const int32_t boundary =
                ReadGlobalScalarFresh(splitBoundary_, row);
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
            if (shard == 0) {
                validRows |= 1U << mtpRow;
                boundaries[mtpRow] = boundary;
            }
#endif
            AscendC::DataCopy(
                input, topkIndices_[inputOffset], rowWidth_);
            Sync<AscendC::HardEvent::MTE2_V>();

            // shard = token % shardCount. shardCount is a host-validated
            // power of two, but vector shift/multiply keeps this path valid
            // for signed int32 input before the non-negative mask is applied.
            AscendC::ShiftRight(
                work, input, static_cast<int32_t>(shardBits_),
                rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                work, work, static_cast<int32_t>(shardCount_),
                rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(work, input, work, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(
                indices, static_cast<int32_t>(shard), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(
                shardMask,
                work,
                indices,
                AscendC::CMPMODE::EQ,
                rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(
                clamped, input, static_cast<int32_t>(0), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(
                nonNegativeMask,
                clamped,
                input,
                AscendC::CMPMODE::EQ,
                rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(
                clamped, input, boundary - 1, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(
                beforeBoundaryMask,
                clamped,
                input,
                AscendC::CMPMODE::EQ,
                rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(
                selectedMask.ReinterpretCast<uint16_t>(),
                shardMask.ReinterpretCast<uint16_t>(),
                nonNegativeMask.ReinterpretCast<uint16_t>(),
                rowWidth_ / 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(
                selectedMask.ReinterpretCast<uint16_t>(),
                selectedMask.ReinterpretCast<uint16_t>(),
                beforeBoundaryMask.ReinterpretCast<uint16_t>(),
                rowWidth_ / 16);
            AscendC::PipeBarrier<PIPE_V>();
#ifdef RESIDENT_FIXED_PROMPT
            // Only history reaches this mask. Live rows keep their own mapping.
            if (headEnd > 0) {
                ExcludeFixedRange(selectedMask, shardMask, input, clamped, 0, headEnd, rowWidth_);
            }
            if (tailEnd > tailStart) {
                ExcludeFixedRange(selectedMask, shardMask, input, clamped, tailStart, tailEnd, rowWidth_);
            }
#endif
#ifdef RESIDENT_DCP_SHARDING
            KeepDcpOwner(selectedMask, shardMask, input, work, indices,
                dcpBits_, dcpRank_, rowWidth_);
#endif
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
            // Sort32/MrgSort4 carry the payload as opaque uint32 bits.
            // Encoding the one-hot tag as an exact float avoids an integer
            // conversion after extracting the odd (payload) lanes.
            const float queryTag = mtpRow == 0 ? 1.0F : 2.0F;
            AscendC::Duplicate(indices.ReinterpretCast<float>(), queryTag, rowWidth_);
#else
            AscendC::CreateVecIndex(
                indices,
                static_cast<int32_t>(mtpRow * rowWidth_),
                rowWidth_);
#endif
            AscendC::PipeBarrier<PIPE_V>();

            uint64_t tokenElements = 0;
            uint64_t indexElements = 0;
            const uint32_t compactOffset =
                (compactEnd + kInt32PerDataBlock - 1)
                & ~(kInt32PerDataBlock - 1);
            AscendC::GatherMask(
                compactTokens[compactOffset],
                input,
                selectedMask.ReinterpretCast<uint32_t>(),
                true,
                rowWidth_,
                gatherParams,
                tokenElements);
            AscendC::GatherMask(
                compactIndices[compactOffset],
                indices,
                selectedMask.ReinterpretCast<uint32_t>(),
                true,
                rowWidth_,
                gatherParams,
                indexElements);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_S>();
            selectedElements +=
                static_cast<uint32_t>(tokenElements);
            compactEnd =
                compactOffset + static_cast<uint32_t>(tokenElements);
        }
        if (paddingWritePending) {
            // This AIV may process another request and reuse ``input`` from
            // either MTE2 or V.  Finish the final padding write before both
            // possible producer pipes are allowed to overwrite that UB.
            Sync<AscendC::HardEvent::MTE3_MTE2>();
            Sync<AscendC::HardEvent::MTE3_V>();
        }

        const uint32_t sortElements = SortElementCount(compactEnd);
        AscendC::Cast(
            src,
            compactTokens,
            AscendC::RoundMode::CAST_NONE,
            sortElements);
        AscendC::Muls(src, src, -1.0F, sortElements);
        AscendC::DataCopy(
            srcInt[sortElements], compactIndices, sortElements);
        AscendC::PipeBarrier<PIPE_V>();
        SortAll(src, tmp, sortElements);
        if constexpr (RESIDENT_EXPERIMENT_UNION_STOP == 1) {
            // Diagnostic prefix only, never passed to finalize/update. Keep
            // the sort observable; the writeback is part of probe overhead.
            Sync<AscendC::HardEvent::V_MTE3>();
            CopyLocalToGlobalExact(shardPacked_[shardOffset], srcInt, sortElements);
            Sync<AscendC::HardEvent::MTE3_S>();
            WriteGlobalScalarVisible(shardCounts_, countOffset, static_cast<int32_t>(selectedElements));
            return;
        }
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        const uint32_t rank = VectorDeduplicateAndTag(
            src, tmp, sortedTokens, mapping, selectedElements, sortElements);
#else
        AscendC::Duplicate(
            mapping,
            static_cast<int16_t>(-1),
            requestWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        Sync<AscendC::HardEvent::V_S>();

        auto sortedInt = src.ReinterpretCast<int32_t>();
        uint32_t rank = 0;
        if constexpr (RESIDENT_EXPERIMENT_VECTOR_UNION) {
            rank = VectorDeduplicateAndMap(src, tmp, sortedTokens, mapping,
                selectedElements, sortElements, request);
        } else if (selectedElements > 0 && !deduplicate_) {
            // MTP=1 is unique by contract. Keep this as a separate loop so
            // the launch-time MTP choice does not add a branch per token.
            for (uint32_t i = 0; i < selectedElements; ++i) {
                const int32_t token =
                    -static_cast<int32_t>(
                        src.GetValue(kPairWidth * i));
                const uint32_t original = static_cast<uint32_t>(
                    sortedInt.GetValue(kPairWidth * i + 1));
                sortedTokens.SetValue(rank, token);
                mapping.SetValue(
                    original, static_cast<int16_t>(rank));
                ++rank;
            }
        } else if (selectedElements > 0) {
            int32_t previous = -1;
            for (uint32_t i = 0; i < selectedElements; ++i) {
                const int32_t token =
                    -static_cast<int32_t>(
                        src.GetValue(kPairWidth * i));
                const uint32_t original = static_cast<uint32_t>(
                    sortedInt.GetValue(kPairWidth * i + 1));
                if (i == 0 || token != previous) {
                    sortedTokens.SetValue(rank, token);
                    previous = token;
                    ++rank;
                }
                mapping.SetValue(
                    original, static_cast<int16_t>(rank - 1));
            }
        }
#endif

        if constexpr (RESIDENT_EXPERIMENT_UNION_STOP == 2) {
            Sync<AscendC::HardEvent::S_MTE3>();
            Sync<AscendC::HardEvent::V_MTE3>();
            CopyLocalToGlobalExact(shardPacked_[shardOffset], sortedTokens, rank);
            CopyLocalToGlobalExact(shardMapping_[mappingOffset], mapping, requestWidth_);
            Sync<AscendC::HardEvent::MTE3_S>();
            WriteGlobalScalarVisible(shardCounts_, countOffset, static_cast<int32_t>(rank));
            return;
        }

        // The compact-index storage is dead after sorting. Reuse its two
        // int16 halves for old resident slots and intersection output; reuse
        // compact-token storage for old resident tokens. This fuses the old
        // intersection kernel without increasing peak UB.
        auto oldTokens = compactTokens;
        auto reusedInt16 = compactIndices.ReinterpretCast<int16_t>();
        auto oldSlots = reusedInt16;
        auto priorSlots = reusedInt16[shardCapacity_];
        // Sort workspaces are dead after shard-local sort/dedup. Reuse them
        // for the compact intersection products instead of increasing UB.
        auto shardMissTokens = src.ReinterpretCast<int32_t>();
        auto tmpInt16 = tmp.ReinterpretCast<int16_t>();
        auto shardMissPositions = tmpInt16;
        auto shardEvictableSlots = tmpInt16[shardCapacity_];
        const bool generationMatches =
            realState && storedGeneration == requestedGeneration;
        const uint64_t stateCountOffset =
            static_cast<uint64_t>(safeState)
                * shardCountRequestStride_
            + shard * shardCountStride_;
        const uint32_t oldCount = generationMatches
            ? static_cast<uint32_t>(
                  ReadGlobalScalarFresh(
                      stateCounts_, stateCountOffset))
            : 0U;
        const uint64_t stateShardOffset =
            (static_cast<uint64_t>(safeState) * shardCount_ + shard)
            * shardCapacity_;
        if (oldCount > 0) {
            CopyGlobalToLocalExact(
                oldTokens,
                stateTokens_[stateShardOffset],
                oldCount);
            CopyGlobalToLocalExact(
                oldSlots,
                stateSlots_[stateShardOffset],
                oldCount);
        }
        Sync<AscendC::HardEvent::MTE2_S>();

        uint32_t oldIndex = 0;
        uint32_t missCount = 0;
        uint32_t evictableCount = 0;
#if RESIDENT_EXPERIMENT_VECTOR_INTERSECTION
        if (rank <= rowWidth_ && oldCount <= rowWidth_) {
            VectorIntersection(sortedTokens, oldTokens, oldSlots, priorSlots,
                shardMissTokens, shardMissPositions, shardEvictableSlots,
                rank, oldCount, missCount, evictableCount);
        } else
#endif
        {
        if (rank > 0) {
            for (uint32_t currentIndex = 0;
                 currentIndex < rank;
                 ++currentIndex) {
                const int32_t token =
                    sortedTokens.GetValue(currentIndex);
                while (
                    oldIndex < oldCount &&
                    oldTokens.GetValue(oldIndex) < token) {
                    shardEvictableSlots.SetValue(
                        evictableCount++, oldSlots.GetValue(oldIndex));
                    ++oldIndex;
                }
                int16_t slot = static_cast<int16_t>(-1);
                if (oldIndex < oldCount &&
                    oldTokens.GetValue(oldIndex) == token) {
                    slot = oldSlots.GetValue(oldIndex);
                    ++oldIndex;
                } else {
                    shardMissTokens.SetValue(missCount, token);
                    shardMissPositions.SetValue(
                        missCount, static_cast<int16_t>(currentIndex));
                    ++missCount;
                }
                priorSlots.SetValue(currentIndex, slot);
            }
        }
        while (oldIndex < oldCount) {
            shardEvictableSlots.SetValue(
                evictableCount++, oldSlots.GetValue(oldIndex));
            ++oldIndex;
        }
        }
        if (!generationMatches) {
            WriteGlobalScalarVisible(
                stateCounts_, stateCountOffset,
                static_cast<int32_t>(0));
        }

        Sync<AscendC::HardEvent::S_MTE3>();
        Sync<AscendC::HardEvent::V_MTE3>();
        if (rank > 0) {
            CopyLocalToGlobalExact(
                shardPacked_[shardOffset], sortedTokens, rank);
        }
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        // In this variant the existing int16 workspace stores one 0..3
        // ownership value per union entry; only the count prefix is defined.
        CopyLocalToGlobalExact(shardMapping_[mappingOffset], mapping, rank);
#else
        AscendC::DataCopy(shardMapping_[mappingOffset], mapping, requestWidth_);
#endif
        if (rank > 0) {
            CopyLocalToGlobalExact(
                priorSlots_[shardOffset], priorSlots, rank);
        }
        if (missCount > 0) {
            CopyLocalToGlobalExact(
                shardMissTokens_[shardOffset],
                shardMissTokens,
                missCount);
            CopyLocalToGlobalExact(
                shardMissPositions_[shardOffset],
                shardMissPositions,
                missCount);
        }
        if (evictableCount > 0) {
            CopyLocalToGlobalExact(
                shardEvictableSlots_[shardOffset],
                shardEvictableSlots,
                evictableCount);
        }
        // Finalize consumes these payloads according to the cacheline below.
        // Make the MTE3 payload visible before publishing its valid lengths.
        Sync<AscendC::HardEvent::MTE3_S>();
        // Host validation reserves one full 64-byte int32 cacheline per
        // (request, shard), so sibling AIVs never share this write line.
        shardCounts_.SetValue(
            countOffset + kShardCurrentCount,
            static_cast<int32_t>(rank));
        shardCounts_.SetValue(
            countOffset + kShardMissCount,
            static_cast<int32_t>(missCount));
        shardCounts_.SetValue(
            countOffset + kShardEvictableCount,
            static_cast<int32_t>(evictableCount));
        shardCounts_.SetValue(
            countOffset + kShardOldCount,
            static_cast<int32_t>(oldCount));
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        if (shard == 0) {
            shardCounts_.SetValue(countOffset + kMembershipValidRows, static_cast<int32_t>(validRows));
            shardCounts_.SetValue(countOffset + kMembershipBoundary, boundaries[0]);
            shardCounts_.SetValue(countOffset + kMembershipBoundary + 1, boundaries[1]);
#ifdef RESIDENT_FIXED_PROMPT
            shardCounts_.SetValue(countOffset + kMembershipTailStart, tailStart);
            shardCounts_.SetValue(countOffset + kMembershipTailEnd, tailEnd);
            shardCounts_.SetValue(countOffset + kMembershipTailSlotBias, tailSlotBias);
            shardCounts_.SetValue(countOffset + kMembershipHeadEnd, headEnd);
            shardCounts_.SetValue(countOffset + kMembershipHeadSlotBias, headSlotBias);
#endif
        }
#endif
        // SetValue updates the per-core DCache first. Publish the completed
        // cacheline so finalize blocks on other cores observe this launch.
        PublishGlobalCacheLine(shardCounts_, countOffset);
    }

private:
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
    __aicore__ inline uint32_t VectorDeduplicateAndTag(
        AscendC::LocalTensor<float> src, AscendC::LocalTensor<float> tmp,
        AscendC::LocalTensor<int32_t> tokens, AscendC::LocalTensor<int16_t> members,
        uint32_t selected, uint32_t sortWidth)
    {
        if (selected == 0) {
            return 0;
        }
        auto keys = compactTokenBuf_.Get<float>();
        auto tags = compactIndexBuf_.Get<float>();
        auto extract = MembershipGatherParams();
        extract.repeatTimes = static_cast<uint8_t>(
            sortWidth * kPairWidth * sizeof(float) / 256);
        extract.src1RepeatStride = 0;
        uint64_t extracted = 0;
        AscendC::GatherMask(keys, src, static_cast<uint8_t>(1), false, 0U, extract, extracted);
        if (deduplicate_) {
            AscendC::GatherMask(tags, src, static_cast<uint8_t>(2), false, 0U, extract, extracted);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0F, sortWidth);
        AscendC::PipeBarrier<PIPE_V>();
        if (!deduplicate_) {
            AscendC::Cast(tokens, keys, AscendC::RoundMode::CAST_ROUND, selected);
            AscendC::Duplicate(members, static_cast<int16_t>(1), selected);
            // The intersection reuses keys for its MTE2 destination.
            Sync<AscendC::HardEvent::V_S>();
            return selected;
        }

        // Pad the comparisons, not the sort. GatherMask consumes only the
        // selected prefix, even when Sort32 left a padded final group.
        const uint32_t width = MembershipAlignUp(sortWidth, kMembershipCompareLanes);
        if (width > sortWidth) {
            AscendC::Duplicate(keys[sortWidth], -1.0F, width - sortWidth);
            AscendC::Duplicate(tags[sortWidth], 0.0F, width - sortWidth);
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto neighbor = tmp;
        auto offsets = tmp[shardCapacity_].ReinterpretCast<int32_t>();
        auto heads = selectedMaskBuf_.Get<uint8_t>();
        auto keepTag = nonNegativeMaskBuf_.Get<uint8_t>();
        auto sameTag = nextOwnerMaskBuf_.Get<uint8_t>();
        AscendC::CreateVecIndex(offsets, static_cast<int32_t>(-1), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(offsets, offsets, static_cast<int32_t>(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(neighbor, keys, offsets.ReinterpretCast<uint32_t>(), 0U, width);
        Sync<AscendC::HardEvent::V_S>();
        neighbor.SetValue(0, -1.0F);
        Sync<AscendC::HardEvent::S_V>();
        AscendC::Compare(heads, keys, neighbor, AscendC::CMPMODE::NE, width);
        AscendC::CreateVecIndex(offsets, static_cast<int32_t>(1), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(offsets, offsets, static_cast<int32_t>(selected - 1), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(neighbor, keys, offsets.ReinterpretCast<uint32_t>(), 0U, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(keepTag, keys, neighbor, AscendC::CMPMODE::NE, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(neighbor, tags, offsets.ReinterpretCast<uint32_t>(), 0U, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(sameTag, tags, neighbor, AscendC::CMPMODE::EQ, width);
        AscendC::PipeBarrier<PIPE_V>();
        // OR of two one-hot tags is 3 iff they differ. A last lane compared
        // with itself keeps its own tag. No invalid next-lane read is needed.
        AscendC::Or(keepTag.ReinterpretCast<uint16_t>(), keepTag.ReinterpretCast<uint16_t>(),
            sameTag.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(neighbor, keepTag, tags, 3.0F,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, width);
        auto keysInt = src.ReinterpretCast<int32_t>();
        // Sort padding may contain the float-rounded INT32_MAX sentinel.
        // Only valid keys are converted back to int32.
        AscendC::Cast(keysInt, keys, AscendC::RoundMode::CAST_ROUND, selected);
        AscendC::PipeBarrier<PIPE_V>();
        const auto params = MembershipGatherParams();
        uint64_t count = 0;
        uint64_t tagged = 0;
        AscendC::GatherMask(tokens, keysInt, heads.ReinterpretCast<uint32_t>(), true, selected, params, count);
        AscendC::GatherMask(tags, neighbor, heads.ReinterpretCast<uint32_t>(), true, selected, params, tagged);
        Sync<AscendC::HardEvent::V_S>();
        AscendC::Cast(members, tags, AscendC::RoundMode::CAST_ROUND, static_cast<uint32_t>(count));
        // Both compact input buffers are reused by the resident intersection.
        Sync<AscendC::HardEvent::V_S>();
        return static_cast<uint32_t>(count);
    }
#endif

#if RESIDENT_EXPERIMENT_VECTOR_INTERSECTION
    __aicore__ inline uint32_t IntersectionWidth(uint32_t count)
    {
        // A2 Compare requires 256 bytes: 64 int32 lanes, not a 32-lane sort group.
        return (count + 63U) & ~63U;
    }

    // Inputs are sorted unique int32 tokens. Searches use only existing dead
    // row/sort scratch; low retains each query's lower_bound on return.
    __aicore__ inline void IntersectionMasks(
        AscendC::LocalTensor<int32_t> queries, uint32_t count,
        AscendC::LocalTensor<int32_t> target, uint32_t targetCount)
    {
        const uint32_t width = IntersectionWidth(count);
        auto low = workBuf_.Get<int32_t>();
        auto high = clampedBuf_.Get<int32_t>();
        auto mid = indexBuf_.Get<int32_t>();
        auto offsets = inputBuf_.Get<int32_t>();
        auto candidate = sortSrcBuf_.Get<int32_t>()[shardCapacity_];
        auto hit = shardMaskBuf_.Get<uint8_t>();
        auto valid = nonNegativeMaskBuf_.Get<uint8_t>();
        auto less = beforeBoundaryMaskBuf_.Get<uint8_t>();
        auto missing = selectedMaskBuf_.Get<uint8_t>();
        AscendC::CreateVecIndex(mid, static_cast<int32_t>(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(candidate, mid, static_cast<int32_t>(count - 1), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(valid, candidate, mid, AscendC::CMPMODE::EQ, width);
        AscendC::PipeBarrier<PIPE_V>();
        if (targetCount == 0) {
            AscendC::Duplicate(hit.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), width / 16);
            AscendC::And(missing.ReinterpretCast<uint16_t>(), valid.ReinterpretCast<uint16_t>(),
                valid.ReinterpretCast<uint16_t>(), width / 16);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        AscendC::Duplicate(low, static_cast<int32_t>(0), width);
        AscendC::Duplicate(high, static_cast<int32_t>(targetCount), width);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t remaining = targetCount; remaining > 0; remaining >>= 1) {
            AscendC::Add(mid, low, high, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(mid, mid, static_cast<int32_t>(1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(offsets, mid, static_cast<int32_t>(targetCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, static_cast<int32_t>(4), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(candidate, target, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
            // A2 int32 Compare supports EQ only. a < b iff min(a,b) != b;
            // this preserves all int32 values without overflow or float rounding.
            AscendC::Min(offsets, candidate, queries, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(less, offsets, queries, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Not(less.ReinterpretCast<uint16_t>(), less.ReinterpretCast<uint16_t>(), width / 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(offsets, mid, static_cast<int32_t>(1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(offsets, offsets, static_cast<int32_t>(targetCount), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(low.ReinterpretCast<float>(), less, offsets.ReinterpretCast<float>(),
                low.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
            AscendC::Select(high.ReinterpretCast<float>(), less, high.ReinterpretCast<float>(),
                mid.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mins(offsets, low, static_cast<int32_t>(targetCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offsets, offsets, static_cast<int32_t>(4), width); AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(candidate, target, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(hit, candidate, queries, AscendC::CMPMODE::EQ, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Not(missing.ReinterpretCast<uint16_t>(), hit.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(hit.ReinterpretCast<uint16_t>(), hit.ReinterpretCast<uint16_t>(), valid.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::And(missing.ReinterpretCast<uint16_t>(), missing.ReinterpretCast<uint16_t>(), valid.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void VectorIntersection(
        AscendC::LocalTensor<int32_t> current, AscendC::LocalTensor<int32_t> old,
        AscendC::LocalTensor<int16_t> oldSlots, AscendC::LocalTensor<int16_t> prior,
        AscendC::LocalTensor<int32_t> misses, AscendC::LocalTensor<int16_t> positions,
        AscendC::LocalTensor<int16_t> evictable, uint32_t count, uint32_t oldCount,
        uint32_t& missCount, uint32_t& evictableCount)
    {
        Sync<AscendC::HardEvent::MTE2_V>();
        Sync<AscendC::HardEvent::S_V>();
        auto slotsFloat = sortTmpBuf_.Get<float>()[shardCapacity_];
        auto values = sortSrcBuf_.Get<float>()[shardCapacity_];
        auto offsets = inputBuf_.Get<int32_t>();
        auto indices = indexBuf_.Get<int32_t>();
        auto low = workBuf_.Get<int32_t>();
        auto missing = selectedMaskBuf_.Get<uint8_t>();
        AscendC::GatherMaskParams params;
        params.repeatTimes = 1; params.src0BlockStride = 1;
        params.src0RepeatStride = 8; params.src1RepeatStride = 8;
        if (oldCount > 0) {
            AscendC::Cast(slotsFloat, oldSlots, AscendC::RoundMode::CAST_NONE, IntersectionWidth(oldCount));
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (count > 0) {
            const uint32_t width = IntersectionWidth(count);
            IntersectionMasks(current, count, old, oldCount);
            if (oldCount > 0) {
                AscendC::Mins(offsets, low, static_cast<int32_t>(oldCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(offsets, offsets, static_cast<int32_t>(4), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(values, slotsFloat, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(values, shardMaskBuf_.Get<uint8_t>(), values, -1.0F,
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(prior, values, AscendC::RoundMode::CAST_ROUND, width);
            } else {
                AscendC::Duplicate(prior, static_cast<int16_t>(-1), width);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CreateVecIndex(indices, static_cast<int32_t>(0), width);
            AscendC::Duplicate(offsets, static_cast<int32_t>(0), width);
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t tokenCount = 0, positionCount = 0;
            AscendC::GatherMask(misses, current, missing.ReinterpretCast<uint32_t>(), true, width, params, tokenCount);
            AscendC::GatherMask(offsets, indices, missing.ReinterpretCast<uint32_t>(), true, width, params, positionCount);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_S>();
            missCount = static_cast<uint32_t>(tokenCount);
            if (missCount > 0) {
                AscendC::Cast(values, offsets, AscendC::RoundMode::CAST_NONE, IntersectionWidth(missCount));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(positions, values, AscendC::RoundMode::CAST_ROUND, IntersectionWidth(missCount));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (oldCount > 0) {
            const uint32_t width = IntersectionWidth(oldCount);
            IntersectionMasks(old, oldCount, current, count);
            AscendC::Duplicate(offsets.ReinterpretCast<float>(), 0.0F, width); AscendC::PipeBarrier<PIPE_V>();
            uint64_t compactCount = 0;
            AscendC::GatherMask(offsets.ReinterpretCast<float>(), slotsFloat, missing.ReinterpretCast<uint32_t>(),
                true, width, params, compactCount);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_S>();
            evictableCount = static_cast<uint32_t>(compactCount);
            if (evictableCount > 0) {
                AscendC::Cast(evictable, offsets.ReinterpretCast<float>(), AscendC::RoundMode::CAST_ROUND, IntersectionWidth(evictableCount));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        Sync<AscendC::HardEvent::V_S>();
    }
#endif

    __aicore__ inline uint32_t VectorDeduplicateAndMap(
        AscendC::LocalTensor<float>& src, AscendC::LocalTensor<float>& tmp,
        AscendC::LocalTensor<int32_t>& sortedTokens,
        AscendC::LocalTensor<int16_t>& mapping,
        uint32_t selected, uint32_t width, uint32_t request)
    {
        if (selected == 0) return 0;
        // Sorting is finished. Its temporary buffers and compact inputs may
        // now be reused. The output union and mapping remain live afterward.
        Sync<AscendC::HardEvent::S_V>();
        auto keys = compactTokenBuf_.Get<float>();
        auto ints = compactIndexBuf_.Get<int32_t>();
        auto previous = tmp;
        auto offsets = tmp[shardCapacity_].ReinterpretCast<int32_t>();
        auto heads = selectedMaskBuf_.Get<uint8_t>();
        auto valid = nonNegativeMaskBuf_.Get<uint8_t>();
        AscendC::GatherMaskParams extract;
        extract.repeatTimes = static_cast<uint8_t>(width * kPairWidth * sizeof(float) / 256);
        extract.src0BlockStride = 1;
        extract.src0RepeatStride = 8;
        extract.src1RepeatStride = 0;
        uint64_t extracted = 0;
        AscendC::GatherMask(keys, src, static_cast<uint8_t>(1), false,
            static_cast<uint32_t>(0), extract, extracted);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0F, width);
        AscendC::PipeBarrier<PIPE_V>();
        uint32_t count = selected;
        if (deduplicate_) {
            AscendC::CreateVecIndex(offsets, static_cast<int32_t>(-1), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(offsets, offsets, static_cast<int32_t>(0), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(previous, keys, offsets.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0), width);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_S>();
            previous.SetValue(0, -1.0F);
            Sync<AscendC::HardEvent::S_V>();
            AscendC::Compare(heads, keys, previous, AscendC::CMPMODE::NE, width);
            AscendC::CreateVecIndex(offsets, static_cast<int32_t>(0), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(ints, offsets, static_cast<int32_t>(selected - 1), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(valid, ints, offsets, AscendC::CMPMODE::EQ, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(heads.ReinterpretCast<uint16_t>(), heads.ReinterpretCast<uint16_t>(),
                valid.ReinterpretCast<uint16_t>(), width / 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ints, keys, AscendC::RoundMode::CAST_ROUND, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::GatherMaskParams gather;
            gather.repeatTimes = 1;
            gather.src0BlockStride = 1;
            gather.src0RepeatStride = 8;
            gather.src1RepeatStride = 8;
            uint64_t unique = 0;
            AscendC::GatherMask(sortedTokens, ints, heads.ReinterpretCast<uint32_t>(),
                true, width, gather, unique);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_S>();
            count = static_cast<uint32_t>(unique);
        } else {
            AscendC::Cast(sortedTokens, keys, AscendC::RoundMode::CAST_ROUND, width);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // 910B has no local vector Scatter. Recover each original token's
        // union rank with a bounded vector lower_bound instead of scalar
        // GetValue/SetValue for every sorted occurrence. Negative/unselected
        // values remain -1, and each MTP row keeps its own split boundary.
        auto input = inputBuf_.Get<int32_t>();
        auto low = workBuf_.Get<int32_t>();
        auto high = clampedBuf_.Get<int32_t>();
        auto mid = indexBuf_.Get<int32_t>();
        auto gatherOffsets = src.ReinterpretCast<int32_t>();
        auto candidate = src[rowWidth_].ReinterpretCast<int32_t>();
        auto candidateFloat = tmp;
        for (uint32_t q = 0; q < rowsPerRequest_; ++q) {
            const uint32_t row = request * rowsPerRequest_ + q;
            if (ReadGlobalScalarFresh(rowReqIndices_, row) != static_cast<int32_t>(request)) continue;
            const int32_t boundary = ReadGlobalScalarFresh(splitBoundary_, row);
            Sync<AscendC::HardEvent::V_MTE2>();
            AscendC::DataCopy(input, topkIndices_[static_cast<uint64_t>(row) * rowWidth_], rowWidth_);
            Sync<AscendC::HardEvent::MTE2_V>();
            AscendC::Duplicate(low, static_cast<int32_t>(0), rowWidth_);
            AscendC::Duplicate(high, static_cast<int32_t>(count), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t remaining = count; remaining > 0; remaining >>= 1) {
                AscendC::Add(mid, low, high, rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ShiftRight(mid, mid, static_cast<int32_t>(1), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(gatherOffsets, mid, static_cast<int32_t>(count - 1), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(gatherOffsets, gatherOffsets, static_cast<int32_t>(sizeof(int32_t)), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(candidate, sortedTokens, gatherOffsets.ReinterpretCast<uint32_t>(),
                    static_cast<uint32_t>(0), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Min(gatherOffsets, candidate, input, rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(heads, gatherOffsets, input, AscendC::CMPMODE::EQ, rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Not(heads.ReinterpretCast<uint16_t>(), heads.ReinterpretCast<uint16_t>(), rowWidth_ / 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(gatherOffsets, mid, static_cast<int32_t>(1), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                // Saturate completed searches at count; Gather always clamps.
                AscendC::Mins(gatherOffsets, gatherOffsets, static_cast<int32_t>(count), rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(low.ReinterpretCast<float>(), heads, gatherOffsets.ReinterpretCast<float>(),
                    low.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, rowWidth_);
                AscendC::Select(high.ReinterpretCast<float>(), heads, high.ReinterpretCast<float>(),
                    mid.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, rowWidth_);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mins(gatherOffsets, low, static_cast<int32_t>(count - 1), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(gatherOffsets, gatherOffsets, static_cast<int32_t>(sizeof(int32_t)), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(candidate, sortedTokens, gatherOffsets.ReinterpretCast<uint32_t>(),
                static_cast<uint32_t>(0), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(heads, candidate, input, AscendC::CMPMODE::EQ, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(candidate, input, boundary - 1, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(valid, candidate, input, AscendC::CMPMODE::EQ, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::And(heads.ReinterpretCast<uint16_t>(), heads.ReinterpretCast<uint16_t>(),
                valid.ReinterpretCast<uint16_t>(), rowWidth_ / 16);
            AscendC::Cast(candidateFloat, low, AscendC::RoundMode::CAST_NONE, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(candidateFloat, heads, candidateFloat, -1.0F,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mapping[q * rowWidth_], candidateFloat, AscendC::RoundMode::CAST_ROUND, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        Sync<AscendC::HardEvent::V_S>();
        return count;
    }

    __aicore__ inline uint32_t SortElementCount(uint32_t count)
    {
        uint32_t groups =
            (count + kSortGroup - 1) / kSortGroup;
        groups = groups == 0 ? 1 : groups;
        if constexpr (RESIDENT_EXPERIMENT_VECTOR_UNION) {
            // Vector dedup Compare needs a multiple of 64 float lanes. Round
            // odd 32-element group counts up (including the 96-element case).
            groups = (groups + 1U) & ~1U;
        }
        uint32_t scale = 1;
        while (groups > kMergeWays) {
            groups = (groups + kMergeWays - 1) / kMergeWays;
            scale *= kMergeWays;
        }
        return groups * scale * kSortGroup;
    }

    __aicore__ inline void SortAll(
        AscendC::LocalTensor<float>& src,
        AscendC::LocalTensor<float>& tmp,
        uint32_t sortElements)
    {
        const uint32_t repeats = sortElements / kSortGroup;
        AscendC::Sort32(
            tmp,
            src,
            src[sortElements].ReinterpretCast<uint32_t>(),
            repeats);
        AscendC::PipeBarrier<PIPE_V>();
        uint32_t groups = repeats;
        uint32_t elements = kSortGroup;
        uint32_t pass = 0;
        while (groups > 1) {
            auto input = pass % 2 == 0 ? tmp : src;
            auto output = pass % 2 == 0 ? src : tmp;
            AscendC::MrgSort4Info params;
            params.elementLengths[0] = elements;
            params.elementLengths[1] = elements;
            params.elementLengths[2] = elements;
            params.elementLengths[3] = elements;
            params.ifExhaustedSuspension = false;
            params.validBit = 0b1111;
            if (groups <= kMergeWays) {
                params.repeatTimes = 1;
                params.validBit =
                    groups == 2 ? 0b0011
                    : groups == 3 ? 0b0111
                                  : 0b1111;
            } else {
                params.repeatTimes = groups / kMergeWays;
            }
            AscendC::MrgSortSrcList<float> list;
            list.src1 = input;
            list.src2 = input[kPairWidth * elements];
            list.src3 = input[2 * kPairWidth * elements];
            list.src4 = input[3 * kPairWidth * elements];
            AscendC::MrgSort<float>(output, list, params);
            AscendC::PipeBarrier<PIPE_V>();
            groups =
                groups <= kMergeWays ? 1 : groups / kMergeWays;
            elements *= kMergeWays;
            ++pass;
        }
        if (pass % 2 == 0) {
            AscendC::DataCopy(
                src, tmp, sortElements * kPairWidth);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    AscendC::GlobalTensor<int32_t> topkIndices_;
    AscendC::GlobalTensor<int32_t> splitBoundary_;
    AscendC::GlobalTensor<int32_t> rowReqIndices_;
    AscendC::GlobalTensor<int32_t> shardPacked_;
    AscendC::GlobalTensor<int16_t> shardMapping_;
    AscendC::GlobalTensor<int32_t> shardCounts_;
    AscendC::GlobalTensor<int32_t> requestStateIndices_;
    AscendC::GlobalTensor<int64_t> requestStateGenerations_;
    AscendC::GlobalTensor<int32_t> stateTokens_;
    AscendC::GlobalTensor<int16_t> stateSlots_;
    AscendC::GlobalTensor<int32_t> stateCounts_;
    AscendC::GlobalTensor<int64_t> stateGenerations_;
    AscendC::GlobalTensor<int16_t> priorSlots_;
    AscendC::GlobalTensor<int32_t> shardMissTokens_;
    AscendC::GlobalTensor<int16_t> shardMissPositions_;
    AscendC::GlobalTensor<int16_t> shardEvictableSlots_;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> clampedBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> indexBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> compactTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> compactIndexBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sortSrcBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sortTmpBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sortedTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mappingBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shardMaskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        nonNegativeMaskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        beforeBoundaryMaskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectedMaskBuf_;
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
    AscendC::TBuf<AscendC::TPosition::VECCALC> nextOwnerMaskBuf_;
#endif
    uint32_t requestCount_ = 0;
    uint32_t stateRowCount_ = 0;
    uint32_t dummyStateBase_ = 0;
    uint32_t rowsPerRequest_ = 0;
    uint32_t rowWidth_ = 0;
    uint32_t requestWidth_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t shardCapacity_ = 0;
    uint32_t shardCountStride_ = 0;
    uint32_t shardCountRequestStride_ = 0;
    uint32_t generationStride_ = 0;
    uint32_t shardBits_ = 0;
#ifdef RESIDENT_DCP_SHARDING
    uint32_t dcpBits_ = 0;
    uint32_t dcpRank_ = 0;
#endif
    bool deduplicate_ = false;
};

// Test-only read probe. It never mutates resident state. For every shard it
// records the count observed by raw scalar GM access, DCCI-protected scalar
// access, and MTE2 bulk access. It also publishes the complete active
// prior-slot payload after the same GM-to-UB copy used by the production
// finalize kernel, so tests can compare every element on the host.
class DSAResidentSortedReadProbeKernel {
public:
    __aicore__ inline void Init(
        __gm__ int32_t* shardCounts,
        __gm__ int16_t* priorSlots,
        __gm__ int32_t* debugInfo,
        __gm__ int16_t* priorReadback,
        uint32_t requestCount,
        uint32_t shardCount,
        uint32_t capacity,
        uint32_t shardCountStride,
        uint32_t shardCountRequestStride)
    {
        requestCount_ = requestCount;
        shardCount_ = shardCount;
        capacity_ = capacity;
        shardCountStride_ = shardCountStride;
        shardCountRequestStride_ = shardCountRequestStride;
        shardCounts_.SetGlobalBuffer(
            shardCounts,
            static_cast<uint64_t>(requestCount_)
                * shardCountRequestStride_);
        priorSlots_.SetGlobalBuffer(
            priorSlots,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * capacity_);
        debugInfo_.SetGlobalBuffer(
            debugInfo,
            static_cast<uint64_t>(requestCount_)
                * kResidentProbeDebugInts);
        priorReadback_.SetGlobalBuffer(
            priorReadback,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * capacity_);
        pipe_.InitBuffer(countBuf_, kDataBlockBytes);
        pipe_.InitBuffer(
            priorBuf_, capacity_ * sizeof(int16_t));
        pipe_.InitBuffer(
            debugBuf_,
            kResidentProbeDebugInts * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t request = AscendC::GetBlockIdx();
             request < requestCount_;
             request += physicalBlockCount) {
            ProcessRequest(request);
        }
    }

    __aicore__ inline void ProcessRequest(uint32_t request)
    {
        auto countLocal = countBuf_.Get<int32_t>();
        auto priorLocal = priorBuf_.Get<int16_t>();
        auto debug = debugBuf_.Get<int32_t>();
        AscendC::Duplicate(
            debug,
            static_cast<int32_t>(0),
            kResidentProbeDebugInts);
        AscendC::PipeBarrier<PIPE_V>();
        Sync<AscendC::HardEvent::V_S>();
        debug.SetValue(0, static_cast<int32_t>(0x52535031));
        debug.SetValue(1, static_cast<int32_t>(shardCount_));
        debug.SetValue(2, static_cast<int32_t>(capacity_));

        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint64_t countOffset =
                static_cast<uint64_t>(request)
                    * shardCountRequestStride_
                + shard * shardCountStride_;
            const int32_t rawCount =
                shardCounts_.GetValue(countOffset);
            const int32_t freshCount =
                ReadGlobalScalarFresh(shardCounts_, countOffset);
            AscendC::DataCopy(
                countLocal,
                shardCounts_[countOffset],
                kInt32PerDataBlock);
            Sync<AscendC::HardEvent::MTE2_S>();
            const int32_t bulkCount = countLocal.GetValue(0);
            const uint32_t safeCount =
                bulkCount > 0 &&
                    static_cast<uint32_t>(bulkCount) <= capacity_
                ? static_cast<uint32_t>(bulkCount)
                : 0U;
            const uint64_t priorOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            if (safeCount > 0) {
                CopyGlobalToLocalExact(
                    priorLocal,
                    priorSlots_[priorOffset],
                    safeCount);
            }
            Sync<AscendC::HardEvent::MTE2_S>();
            uint32_t bulkNegative = 0;
            uint32_t bulkNonnegative = 0;
            if (safeCount > 0) {
                for (uint32_t index = 0; index < safeCount; ++index) {
                    if (priorLocal.GetValue(index) < 0) {
                        ++bulkNegative;
                    } else {
                        ++bulkNonnegative;
                    }
                }
            }
            if (safeCount > 0) {
                Sync<AscendC::HardEvent::S_MTE3>();
                CopyLocalToGlobalExact(
                    priorReadback_[priorOffset],
                    priorLocal,
                    safeCount);
            }
            const uint32_t base = 4 + shard * 7;
            debug.SetValue(base, rawCount);
            debug.SetValue(base + 1, freshCount);
            debug.SetValue(base + 2, bulkCount);
            debug.SetValue(base + 3, safeCount > 0
                ? static_cast<int32_t>(priorLocal.GetValue(0))
                : static_cast<int32_t>(0x7FFF));
            debug.SetValue(base + 4, safeCount > 0
                ? static_cast<int32_t>(
                    priorLocal.GetValue(safeCount - 1))
                : static_cast<int32_t>(0x7FFF));
            debug.SetValue(
                base + 5, static_cast<int32_t>(bulkNegative));
            debug.SetValue(
                base + 6, static_cast<int32_t>(bulkNonnegative));
            if (safeCount > 0) {
                Sync<AscendC::HardEvent::MTE3_MTE2>();
            } else {
                Sync<AscendC::HardEvent::S_MTE2>();
            }
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(
            debugInfo_[
                static_cast<uint64_t>(request)
                    * kResidentProbeDebugInts],
            debug,
            kResidentProbeDebugInts);
        // A physical AIV may process another request next. Complete the
        // debug-buffer write before that request reuses the same UB.
        Sync<AscendC::HardEvent::MTE3_S>();
    }

private:
    AscendC::GlobalTensor<int32_t> shardCounts_;
    AscendC::GlobalTensor<int16_t> priorSlots_;
    AscendC::GlobalTensor<int32_t> debugInfo_;
    AscendC::GlobalTensor<int16_t> priorReadback_;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> countBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> priorBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> debugBuf_;
    uint32_t requestCount_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t capacity_ = 0;
    uint32_t shardCountStride_ = 0;
    uint32_t shardCountRequestStride_ = 0;
};

class DSAResidentSortedFinalizeKernel {
public:
    __aicore__ inline void Init(
        __gm__ int32_t* shardPacked,
        __gm__ int32_t* shardCounts,
        __gm__ int16_t* priorSlots,
        __gm__ int32_t* shardMissTokens,
        __gm__ int16_t* shardMissPositions,
        __gm__ int16_t* shardEvictableSlots,
        __gm__ int32_t* missTokens,
        __gm__ int32_t* missCounts,
        __gm__ int64_t* targetSlots,
        __gm__ int32_t* requestBlockTable,
        __gm__ int32_t* debugInfo,
        uint32_t requestCount,
        uint32_t shardCount,
        uint32_t capacity,
        uint32_t shardCountStride,
        uint32_t shardCountRequestStride,
        uint32_t missCountStride,
        uint32_t blockTableWidth,
        uint32_t blockSize,
        uint32_t debugStage)
    {
        requestCount_ = requestCount;
        shardCount_ = shardCount;
        capacity_ = capacity;
        shardCountStride_ = shardCountStride;
        shardCountRequestStride_ = shardCountRequestStride;
        missCountStride_ = missCountStride;
        blockTableWidth_ = blockTableWidth;
        blockSize_ = blockSize;
        debugStage_ = debugStage;
        blockTableEntries_ =
            (capacity_ + blockSize_ - 1) / blockSize_;
        const uint64_t requestShardElements =
            static_cast<uint64_t>(requestCount_) * shardCount_
            * capacity_;
        const uint64_t requestElements =
            static_cast<uint64_t>(requestCount_) * capacity_;
        shardPacked_.SetGlobalBuffer(
            shardPacked, requestShardElements);
        shardCounts_.SetGlobalBuffer(
            shardCounts,
            static_cast<uint64_t>(requestCount_)
                * shardCountRequestStride_);
        priorSlots_.SetGlobalBuffer(
            priorSlots, requestShardElements);
        shardMissTokens_.SetGlobalBuffer(
            shardMissTokens, requestShardElements);
        shardMissPositions_.SetGlobalBuffer(
            shardMissPositions, requestShardElements);
        shardEvictableSlots_.SetGlobalBuffer(
            shardEvictableSlots, requestShardElements);
        missTokens_.SetGlobalBuffer(
            missTokens, requestElements);
        missCounts_.SetGlobalBuffer(
            missCounts,
            static_cast<uint64_t>(requestCount_)
                * missCountStride_);
        targetSlots_.SetGlobalBuffer(
            targetSlots, requestElements);
        requestBlockTable_.SetGlobalBuffer(
            requestBlockTable,
            static_cast<uint64_t>(requestCount_)
                * blockTableWidth_);
        debugInfo_.SetGlobalBuffer(
            debugInfo,
            static_cast<uint64_t>(requestCount_)
                * kResidentFinalizeDebugInts);

        const uint32_t packedElements =
            capacity_ + shardCount_ * kInt16PerDataBlock;
        pipe_.InitBuffer(
            protectedBuf_, packedElements * sizeof(int16_t));
        pipe_.InitBuffer(
            freeSlotBuf_, packedElements * sizeof(int16_t));
        pipe_.InitBuffer(
            packedTokenBuf_, packedElements * sizeof(int32_t));
        pipe_.InitBuffer(
            packedPriorSlotBuf_, packedElements * sizeof(int16_t));
        pipe_.InitBuffer(
            missTokenBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(
            targetSlotBuf_, capacity_ * sizeof(int64_t));
        const uint32_t blockTableBytes =
            (blockTableEntries_ * sizeof(int32_t)
                + kDataBlockBytes - 1)
            & ~(kDataBlockBytes - 1);
        pipe_.InitBuffer(blockTableBuf_, blockTableBytes);
    }

    __aicore__ inline void Process()
    {
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t request = AscendC::GetBlockIdx();
             request < requestCount_;
             request += physicalBlockCount) {
            ProcessRequest(request);
        }
    }

    __aicore__ inline void ProcessRequest(uint32_t request)
    {
        if (debugStage_ == 0) {
            ProcessCompact(request);
            return;
        }
        const uint64_t requestOffset =
            static_cast<uint64_t>(request) * capacity_;
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        auto protectedSlots = protectedBuf_.Get<int16_t>();
        auto freeSlots = freeSlotBuf_.Get<int16_t>();
        auto packedTokens = packedTokenBuf_.Get<int32_t>();
        auto packedPriorSlots =
            packedPriorSlotBuf_.Get<int16_t>();
        auto missTokens = missTokenBuf_.Get<int32_t>();
        auto targetSlots = targetSlotBuf_.Get<int64_t>();
        auto blockTable = blockTableBuf_.Get<int32_t>();
        AscendC::Duplicate(
            protectedSlots, static_cast<int16_t>(0), capacity_);
        AscendC::PipeBarrier<PIPE_V>();

        const AscendC::DataCopyParams blockTableCopy{
            1,
            static_cast<uint16_t>(
                blockTableEntries_ * sizeof(int32_t)),
            0,
            0};
        AscendC::DataCopyPad(
            blockTable,
            requestBlockTable_[
                static_cast<uint64_t>(request) * blockTableWidth_],
            blockTableCopy,
            {});
        uint32_t shardCounts[kMaxResidentShards] = {};
        uint32_t shardOffsets[kMaxResidentShards] = {};
        uint32_t packedEnd = 0;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = static_cast<uint32_t>(
                ReadGlobalScalarFresh(
                    shardCounts_,
                    static_cast<uint64_t>(request)
                        * shardCountRequestStride_
                    + shard * shardCountStride_));
            const uint32_t localOffset =
                (packedEnd + kInt16PerDataBlock - 1)
                & ~(kInt16PerDataBlock - 1);
            const uint64_t shardOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            shardCounts[shard] = count;
            shardOffsets[shard] = localOffset;
            if (count > 0) {
                CopyGlobalToLocalExact(
                    packedTokens[localOffset],
                    shardPacked_[shardOffset],
                    count);
                CopyGlobalToLocalExact(
                    packedPriorSlots[localOffset],
                    priorSlots_[shardOffset],
                    count);
            }
            packedEnd = localOffset + count;
        }
        Sync<AscendC::HardEvent::MTE2_S>();
        Sync<AscendC::HardEvent::V_S>();
        if (debugStage_ == 1) {
            PublishDebug(
                blockTable, request, packedEnd,
                0, 0, 0, 0x7FFF, 0x7FFF,
                0x7FFFFFFF, 0x7FFFFFFF, -1, -1);
            return;
        }

        uint32_t protectedCount = 0;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = shardCounts[shard];
            const uint32_t localOffset = shardOffsets[shard];
            if (count > 0) {
                for (uint32_t index = 0; index < count; ++index) {
                    const int16_t slot =
                        packedPriorSlots.GetValue(
                            localOffset + index);
                    if (slot >= 0) {
                        protectedSlots.SetValue(
                            static_cast<uint32_t>(slot),
                            static_cast<int16_t>(1));
                        ++protectedCount;
                    }
                }
            }
        }
        if (debugStage_ == 2) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, 0, 0, 0x7FFF, 0x7FFF,
                0x7FFFFFFF, 0x7FFFFFFF, -1, -1);
            return;
        }
        if (debugStage_ == 3) {
            Sync<AscendC::HardEvent::S_MTE3>();
            CopyLocalToGlobalExact(
                priorSlots_[requestShardBase],
                protectedSlots,
                capacity_);
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, 0, 0, 0x7FFF, 0x7FFF,
                0x7FFFFFFF, 0x7FFFFFFF, -1, -1);
            return;
        }

        uint32_t freeCount = 0;
        for (uint32_t slot = 0; slot < capacity_; ++slot) {
            if (protectedSlots.GetValue(slot) == 0) {
                freeSlots.SetValue(
                    freeCount++, static_cast<int16_t>(slot));
            }
        }
        if (debugStage_ == 4) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, 0, 0x7FFF, 0x7FFF,
                0x7FFFFFFF, 0x7FFFFFFF, -1, -1);
            return;
        }
        if (debugStage_ == 5) {
            Sync<AscendC::HardEvent::S_MTE3>();
            if (freeCount > 0) {
                CopyLocalToGlobalExact(
                    priorSlots_[requestShardBase],
                    freeSlots,
                    freeCount);
            }
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, 0, 0x7FFF, 0x7FFF,
                0x7FFFFFFF, 0x7FFFFFFF, -1, -1);
            return;
        }

        uint32_t missCount = 0;
        int32_t firstAssignedSlot = 0x7FFF;
        int32_t lastAssignedSlot = 0x7FFF;
        int32_t firstMissToken = 0x7FFFFFFF;
        int32_t lastMissToken = 0x7FFFFFFF;
        int32_t firstTarget = -1;
        int32_t lastTarget = -1;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = shardCounts[shard];
            const uint32_t localOffset = shardOffsets[shard];
            if (count > 0) {
                for (uint32_t index = 0; index < count; ++index) {
                    int16_t slot =
                        packedPriorSlots.GetValue(
                            localOffset + index);
                    if (slot < 0) {
                        slot = freeSlots.GetValue(missCount);
                        const int32_t token =
                            packedTokens.GetValue(localOffset + index);
                        missTokens.SetValue(missCount, token);
                        const uint32_t logicalSlot =
                            static_cast<uint32_t>(slot);
                        const uint32_t logicalBlock =
                            logicalSlot / blockSize_;
                        const uint32_t blockOffset =
                            logicalSlot % blockSize_;
                        const int32_t physicalBlock =
                            blockTable.GetValue(logicalBlock);
                        targetSlots.SetValue(
                            missCount,
                            static_cast<int64_t>(physicalBlock)
                                    * blockSize_
                                + blockOffset);
                        const int32_t target =
                            physicalBlock
                                * static_cast<int32_t>(blockSize_)
                            + static_cast<int32_t>(blockOffset);
                        if (missCount == 0) {
                            firstAssignedSlot =
                                static_cast<int32_t>(slot);
                            firstMissToken = token;
                            firstTarget = target;
                        }
                        lastAssignedSlot =
                            static_cast<int32_t>(slot);
                        lastMissToken = token;
                        lastTarget = target;
                        ++missCount;
                    }
                    packedPriorSlots.SetValue(
                        localOffset + index, slot);
                }
            }
        }
        if (debugStage_ == 6) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
            return;
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = shardCounts[shard];
            if (count == 0) {
                continue;
            }
            const uint64_t shardOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            CopyLocalToGlobalExact(
                priorSlots_[shardOffset],
                packedPriorSlots[shardOffsets[shard]],
                count);
        }
        if (debugStage_ == 7) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
            return;
        }
        if (debugStage_ == 8) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
            return;
        }
        if (missCount > 0) {
            CopyLocalToGlobalExact(
                missTokens_[requestOffset],
                missTokens,
                missCount);
        }
        if (debugStage_ == 9) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
            return;
        }
        if (missCount > 0) {
            CopyLocalToGlobalExact(
                targetSlots_[requestOffset],
                targetSlots,
                missCount);
        }
        // Consumers use missCounts as the publication record for all three
        // MTE3 payloads above, so the payload must complete first.
        Sync<AscendC::HardEvent::MTE3_S>();
        if (debugStage_ == 10) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
            return;
        }
        // One cacheline per request prevents count false sharing.
        WriteGlobalScalarVisible(
            missCounts_,
            static_cast<uint64_t>(request) * missCountStride_,
            static_cast<int32_t>(missCount));
        if (debugStage_ == 11) {
            PublishDebug(
                blockTable, request, packedEnd,
                protectedCount, freeCount, missCount,
                firstAssignedSlot, lastAssignedSlot,
                firstMissToken, lastMissToken,
                firstTarget, lastTarget);
        }
    }

private:
    __aicore__ inline void ProcessCompact(uint32_t request)
    {
        const uint64_t requestOffset =
            static_cast<uint64_t>(request) * capacity_;
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        auto missPositions = protectedBuf_.Get<int16_t>();
        auto evictableSlots = freeSlotBuf_.Get<int16_t>();
        auto inputMissTokens = packedTokenBuf_.Get<int32_t>();
        auto packedPriorSlots = packedPriorSlotBuf_.Get<int16_t>();
        auto outputMissTokens = missTokenBuf_.Get<int32_t>();
        auto targetSlots = targetSlotBuf_.Get<int64_t>();
        auto blockTable = blockTableBuf_.Get<int32_t>();

        const AscendC::DataCopyParams blockTableCopy{
            1,
            static_cast<uint16_t>(
                blockTableEntries_ * sizeof(int32_t)),
            0,
            0};
        if constexpr (!RESIDENT_EXPERIMENT_SKIP_UNCHANGED) {
            AscendC::DataCopyPad(
                blockTable,
                requestBlockTable_[
                    static_cast<uint64_t>(request) * blockTableWidth_],
                blockTableCopy,
                {});
        }

        uint32_t currentCounts[kMaxResidentShards] = {};
        uint32_t missCounts[kMaxResidentShards] = {};
        uint32_t evictableCounts[kMaxResidentShards] = {};
        uint32_t selectedEvictCounts[kMaxResidentShards] = {};
        uint32_t priorOffsets[kMaxResidentShards] = {};
        uint32_t missOffsets[kMaxResidentShards] = {};
        uint32_t evictableOffsets[kMaxResidentShards] = {};
        uint32_t priorEnd = 0;
        uint32_t missEnd = 0;
        uint32_t evictableEnd = 0;
        uint32_t totalMissCount = 0;
        uint32_t totalEvictableCount = 0;
        uint32_t totalOldCount = 0;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint64_t countOffset =
                static_cast<uint64_t>(request)
                    * shardCountRequestStride_
                + shard * shardCountStride_;
            // The union producer runs on one AICore per shard. Refresh this
            // record once, then read the remaining fields from the same line.
            const uint32_t currentCount = static_cast<uint32_t>(
                ReadGlobalScalarFresh(
                    shardCounts_,
                    countOffset + kShardCurrentCount));
            const uint32_t shardMissCount = static_cast<uint32_t>(
                shardCounts_.GetValue(
                    countOffset + kShardMissCount));
            const uint32_t evictableCount = static_cast<uint32_t>(
                shardCounts_.GetValue(
                    countOffset + kShardEvictableCount));
            const uint32_t oldCount = static_cast<uint32_t>(
                shardCounts_.GetValue(
                    countOffset + kShardOldCount));
            const uint32_t priorOffset =
                (priorEnd + kInt16PerDataBlock - 1)
                & ~(kInt16PerDataBlock - 1);
            const uint32_t missOffset =
                (missEnd + kInt16PerDataBlock - 1)
                & ~(kInt16PerDataBlock - 1);
            const uint64_t shardOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            currentCounts[shard] = currentCount;
            missCounts[shard] = shardMissCount;
            evictableCounts[shard] = evictableCount;
            priorOffsets[shard] = priorOffset;
            missOffsets[shard] = missOffset;
            if (currentCount > 0 &&
                (!RESIDENT_EXPERIMENT_SKIP_UNCHANGED || shardMissCount > 0)) {
                CopyGlobalToLocalExact(
                    packedPriorSlots[priorOffset],
                    priorSlots_[shardOffset],
                    currentCount);
            }
            if (shardMissCount > 0) {
                CopyGlobalToLocalExact(
                    inputMissTokens[missOffset],
                    shardMissTokens_[shardOffset],
                    shardMissCount);
                CopyGlobalToLocalExact(
                    missPositions[missOffset],
                    shardMissPositions_[shardOffset],
                    shardMissCount);
            }
            priorEnd = priorOffset + currentCount;
            missEnd = missOffset + shardMissCount;
            totalMissCount += shardMissCount;
            totalEvictableCount += evictableCount;
            totalOldCount += oldCount;
        }

        if constexpr (RESIDENT_EXPERIMENT_SKIP_UNCHANGED) {
            if (totalMissCount == 0) {
                // Union already wrote every hit's prior slot. Clear stale
                // eviction decisions from the previous replay, but do not
                // copy payloads or read the block table for a zero-miss plan.
                for (uint32_t shard = 0; shard < shardCount_; ++shard) {
                    const uint64_t offset =
                        static_cast<uint64_t>(request) * shardCountRequestStride_
                        + shard * shardCountStride_;
                    shardCounts_.SetValue(offset + kShardSelectedEvictCount, 0);
                    PublishGlobalCacheLine(shardCounts_, offset);
                }
                WriteGlobalScalarVisible(
                    missCounts_,
                    static_cast<uint64_t>(request) * missCountStride_, 0);
                return;
            }
            AscendC::DataCopyPad(
                blockTable,
                requestBlockTable_[
                    static_cast<uint64_t>(request) * blockTableWidth_],
                blockTableCopy,
                {});
        }

        // Finalize consumes evictable slots shard-major. Only copy the
        // prefix that can actually be paired with a miss. Each UB segment
        // remains 32-byte aligned for DataCopy/DataCopyPad; the small gaps
        // are covered by packedElements' per-shard padding allowance.
#if RESIDENT_FREE_SLOT_FIRST
        ASSERT(totalOldCount <= capacity_);
        const uint32_t unused = capacity_ - totalOldCount;
        const uint32_t freshCount = totalMissCount < unused ? totalMissCount : unused;
        const uint32_t evictionCount = totalMissCount - freshCount;
        ASSERT(evictionCount <= totalEvictableCount);
        uint32_t remainingEvictions = evictionCount;
#else
        uint32_t remainingEvictions = totalMissCount < totalEvictableCount
            ? totalMissCount
            : totalEvictableCount;
#endif
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t selectedCount =
                evictableCounts[shard] < remainingEvictions
                ? evictableCounts[shard]
                : remainingEvictions;
            const uint32_t evictableOffset =
                (evictableEnd + kInt16PerDataBlock - 1)
                & ~(kInt16PerDataBlock - 1);
            const uint64_t shardOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            const uint64_t countOffset =
                static_cast<uint64_t>(request)
                    * shardCountRequestStride_
                + shard * shardCountStride_;
            selectedEvictCounts[shard] = selectedCount;
            evictableOffsets[shard] = evictableOffset;
            if (selectedCount > 0) {
                CopyGlobalToLocalExact(
                    evictableSlots[evictableOffset],
                    shardEvictableSlots_[shardOffset],
                    selectedCount);
            }
            shardCounts_.SetValue(
                countOffset + kShardSelectedEvictCount,
                static_cast<int32_t>(selectedCount));
            PublishGlobalCacheLine(shardCounts_, countOffset);
            evictableEnd = evictableOffset + selectedCount;
            remainingEvictions -= selectedCount;
        }
#if !RESIDENT_FREE_SLOT_FIRST
        const uint32_t totalSelectedEvictCount =
            totalMissCount < totalEvictableCount
            ? totalMissCount
            : totalEvictableCount;
#endif
        Sync<AscendC::HardEvent::MTE2_S>();
        Sync<AscendC::HardEvent::V_S>();

        uint32_t globalMiss = 0;
        uint32_t evictableShard = 0;
        uint32_t evictableIndex = 0;
        if (totalMissCount > 0) {
            for (uint32_t shard = 0; shard < shardCount_; ++shard) {
                const uint32_t shardMissCount = missCounts[shard];
                if (shardMissCount == 0) {
                    continue;
                }
                for (uint32_t localMiss = 0;
                     localMiss < shardMissCount;
                     ++localMiss) {
                    int16_t slot;
#if RESIDENT_FREE_SLOT_FIRST
                    if (globalMiss >= freshCount) {
#else
                    if (globalMiss < totalSelectedEvictCount) {
#endif
                        while (
                            evictableShard < shardCount_ &&
                            evictableIndex >=
                                selectedEvictCounts[evictableShard]) {
                            ++evictableShard;
                            evictableIndex = 0;
                        }
                        slot = evictableSlots.GetValue(
                            evictableOffsets[evictableShard]
                                + evictableIndex);
                        ++evictableIndex;
                    } else {
#if RESIDENT_FREE_SLOT_FIRST
                        // Consume the unused dense-prefix tail before replacing
                        // old tokens. Hit slots and miss ordering are unchanged.
                        slot = static_cast<int16_t>(totalOldCount + globalMiss);
#else
                        // Resident allocation preserves a dense occupied
                        // prefix. Every old entry not present in the current
                        // union is emitted above as an evictable slot; after
                        // pooling all shards, any remaining miss grows the
                        // prefix from totalOldCount. Therefore the global
                        // candidate count is always capacity - hitCount.
                        slot = static_cast<int16_t>(
                            totalOldCount
                            + globalMiss
                            - totalSelectedEvictCount);
#endif
                    }
                    const uint32_t position = static_cast<uint32_t>(
                        missPositions.GetValue(
                            missOffsets[shard] + localMiss));
                    packedPriorSlots.SetValue(
                        priorOffsets[shard] + position, slot);
                    const int32_t token = inputMissTokens.GetValue(
                        missOffsets[shard] + localMiss);
                    outputMissTokens.SetValue(globalMiss, token);
                    const uint32_t logicalSlot =
                        static_cast<uint32_t>(slot);
                    const uint32_t logicalBlock =
                        logicalSlot / blockSize_;
                    const uint32_t blockOffset =
                        logicalSlot % blockSize_;
                    const int32_t physicalBlock =
                        blockTable.GetValue(logicalBlock);
                    targetSlots.SetValue(
                        globalMiss,
                        static_cast<int64_t>(physicalBlock)
                                * blockSize_
                            + blockOffset);
                    ++globalMiss;
                }
            }
        }

        Sync<AscendC::HardEvent::S_MTE3>();
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t currentCount = currentCounts[shard];
            if (currentCount == 0 ||
                (RESIDENT_EXPERIMENT_SKIP_UNCHANGED && missCounts[shard] == 0)) {
                continue;
            }
            const uint64_t shardOffset =
                requestShardBase
                + static_cast<uint64_t>(shard) * capacity_;
            CopyLocalToGlobalExact(
                priorSlots_[shardOffset],
                packedPriorSlots[priorOffsets[shard]],
                currentCount);
        }
        if (totalMissCount > 0) {
            CopyLocalToGlobalExact(
                missTokens_[requestOffset],
                outputMissTokens,
                totalMissCount);
            CopyLocalToGlobalExact(
                targetSlots_[requestOffset],
                targetSlots,
                totalMissCount);
        }
        // State update and LMCache consume these buffers by the count written
        // below. Preserve payload-before-metadata ordering across kernels.
        Sync<AscendC::HardEvent::MTE3_S>();
        WriteGlobalScalarVisible(
            missCounts_,
            static_cast<uint64_t>(request) * missCountStride_,
            static_cast<int32_t>(totalMissCount));
    }

    __aicore__ inline void PublishDebug(
        AscendC::LocalTensor<int32_t> debug,
        uint32_t request,
        uint32_t packedEnd,
        uint32_t protectedCount,
        uint32_t freeCount,
        uint32_t missCount,
        int32_t firstAssignedSlot,
        int32_t lastAssignedSlot,
        int32_t firstMissToken,
        int32_t lastMissToken,
        int32_t firstTarget,
        int32_t lastTarget)
    {
        debug.SetValue(0, static_cast<int32_t>(0x52534631));
        debug.SetValue(1, static_cast<int32_t>(debugStage_));
        debug.SetValue(2, static_cast<int32_t>(shardCount_));
        debug.SetValue(3, static_cast<int32_t>(capacity_));
        debug.SetValue(4, static_cast<int32_t>(packedEnd));
        debug.SetValue(5, static_cast<int32_t>(protectedCount));
        debug.SetValue(6, static_cast<int32_t>(freeCount));
        debug.SetValue(7, static_cast<int32_t>(missCount));
        debug.SetValue(8, firstAssignedSlot);
        debug.SetValue(9, lastAssignedSlot);
        debug.SetValue(10, firstMissToken);
        debug.SetValue(11, lastMissToken);
        debug.SetValue(12, firstTarget);
        debug.SetValue(13, lastTarget);
        debug.SetValue(14, static_cast<int32_t>(blockTableEntries_));
        debug.SetValue(15, static_cast<int32_t>(blockSize_));
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(
            debugInfo_[
                static_cast<uint64_t>(request)
                    * kResidentFinalizeDebugInts],
            debug,
            kResidentFinalizeDebugInts);
        Sync<AscendC::HardEvent::MTE3_S>();
    }

    AscendC::GlobalTensor<int32_t> shardPacked_;
    AscendC::GlobalTensor<int32_t> shardCounts_;
    AscendC::GlobalTensor<int16_t> priorSlots_;
    AscendC::GlobalTensor<int32_t> shardMissTokens_;
    AscendC::GlobalTensor<int16_t> shardMissPositions_;
    AscendC::GlobalTensor<int16_t> shardEvictableSlots_;
    AscendC::GlobalTensor<int32_t> missTokens_;
    AscendC::GlobalTensor<int32_t> missCounts_;
    AscendC::GlobalTensor<int64_t> targetSlots_;
    AscendC::GlobalTensor<int32_t> requestBlockTable_;
    AscendC::GlobalTensor<int32_t> debugInfo_;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> protectedBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> freeSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> packedTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        packedPriorSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> missTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> targetSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> blockTableBuf_;
    uint32_t requestCount_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t capacity_ = 0;
    uint32_t shardCountStride_ = 0;
    uint32_t shardCountRequestStride_ = 0;
    uint32_t missCountStride_ = 0;
    uint32_t blockTableWidth_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t blockTableEntries_ = 0;
    uint32_t debugStage_ = 0;
};

class DSAResidentSortedUpdateKernel {
public:
#ifdef RESIDENT_DCP_SHARDING
    __aicore__ inline void InitDcp(uint32_t bits, uint32_t rank,
        __gm__ int32_t* origins, __gm__ int32_t* counts)
    {
        dcpBits_ = bits;
        dcpRank_ = rank;
        liveOrigins_.SetGlobalBuffer(origins);
        selectedCounts_.SetGlobalBuffer(counts);
    }
#endif
    __aicore__ inline void Init(
        __gm__ int32_t* topkIndices,
        __gm__ int32_t* shardPacked,
        __gm__ int16_t* shardMapping,
        __gm__ int32_t* shardCounts,
        __gm__ int16_t* priorSlots,
        __gm__ int32_t* requestStateIndices,
        __gm__ int64_t* requestStateGenerations,
        __gm__ int32_t* stateTokens,
        __gm__ int16_t* stateSlots,
        __gm__ int32_t* stateCounts,
        __gm__ int64_t* stateGenerations,
        uint32_t requestCount,
        uint32_t stateRowCount,
        uint32_t dummyStateBase,
        uint32_t rowsPerRequest,
        uint32_t rowWidth,
        uint32_t shardCount,
        uint32_t capacity,
        uint32_t shardCountStride,
        uint32_t shardCountRequestStride,
        uint32_t generationStride)
    {
        requestCount_ = requestCount;
        stateRowCount_ = stateRowCount;
        dummyStateBase_ = dummyStateBase;
        rowsPerRequest_ = rowsPerRequest;
        rowWidth_ = rowWidth;
        requestWidth_ = rowsPerRequest_ * rowWidth_;
        shardCount_ = shardCount;
        capacity_ = capacity;
        shardCountStride_ = shardCountStride;
        shardCountRequestStride_ = shardCountRequestStride;
        generationStride_ = generationStride;
        const uint64_t requestElements =
            static_cast<uint64_t>(requestCount_) * requestWidth_;
        const uint64_t requestShardElements =
            static_cast<uint64_t>(requestCount_) * shardCount_
            * capacity_;
        const uint64_t stateShardElements =
            static_cast<uint64_t>(stateRowCount_)
            * shardCount_ * capacity_;
        topkIndices_.SetGlobalBuffer(topkIndices, requestElements);
        shardPacked_.SetGlobalBuffer(
            shardPacked, requestShardElements);
        shardMapping_.SetGlobalBuffer(
            shardMapping,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * requestWidth_);
        shardCounts_.SetGlobalBuffer(
            shardCounts,
            static_cast<uint64_t>(requestCount_)
                * shardCountRequestStride_);
        priorSlots_.SetGlobalBuffer(
            priorSlots, requestShardElements);
        requestStateIndices_.SetGlobalBuffer(
            requestStateIndices, requestCount_);
        requestStateGenerations_.SetGlobalBuffer(
            requestStateGenerations, requestCount_);
        stateTokens_.SetGlobalBuffer(
            stateTokens, stateShardElements);
        stateSlots_.SetGlobalBuffer(
            stateSlots, stateShardElements);
        stateCounts_.SetGlobalBuffer(
            stateCounts,
            static_cast<uint64_t>(stateRowCount_)
                * shardCountRequestStride_);
        stateGenerations_.SetGlobalBuffer(
            stateGenerations,
            static_cast<uint64_t>(stateRowCount_)
                * generationStride_);

        pipe_.InitBuffer(
            oldTokenBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(
            oldSlotBuf_, capacity_ * sizeof(int16_t));
        pipe_.InitBuffer(
            currentTokenBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(
            priorSlotBuf_, capacity_ * sizeof(int16_t));
        pipe_.InitBuffer(
            selectedMaskBuf_, capacity_ * sizeof(uint8_t));
        pipe_.InitBuffer(
            survivorTokenBuf_, capacity_ * sizeof(int32_t));
        const uint32_t compactInt16Bytes =
            capacity_ * sizeof(int16_t);
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        // A row job uses the remap buffers for aligned segments and one
        // final compaction. At most one alignment gap per history shard.
        const uint32_t assemblyBytes = MembershipAlignUp(
            rowWidth_ + shardCount_ * (kMembershipMaskLanes - 1),
            kMembershipMaskLanes) * sizeof(int32_t);
        pipe_.InitBuffer(survivorSlotBuf_, compactInt16Bytes);
#else
        // Remap reinterprets the survivor slot buffer as int32. For MTP=1
        // with one shard, remapPartWidth equals capacity, so an int16-only
        // allocation would expose only half the required elements.
        const uint32_t remapPartWidth = requestWidth_ / shardCount_;
        const uint32_t remapInt32Bytes =
            remapPartWidth * sizeof(int32_t);
        const uint32_t survivorSlotBytes =
            remapInt32Bytes > compactInt16Bytes
                ? remapInt32Bytes
                : compactInt16Bytes;
        pipe_.InitBuffer(survivorSlotBuf_, survivorSlotBytes);
#endif
        pipe_.InitBuffer(
            mergedTokenBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(mergedSlotBuf_, compactInt16Bytes);
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        pipe_.InitBuffer(remapOffsetBuf_, assemblyBytes);
        pipe_.InitBuffer(remapGatheredBuf_, assemblyBytes);
#else
        // State writeback consumes the merged buffers through MTE3 while
        // remap starts vector work. Keep the remap temporaries disjoint so
        // both pipelines can overlap without remap overwriting MTE3 input.
        pipe_.InitBuffer(remapOffsetBuf_, remapInt32Bytes);
        pipe_.InitBuffer(remapGatheredBuf_, remapInt32Bytes);
#endif
#if RESIDENT_EXPERIMENT_VECTOR_STATE
        // Keep the 4096-entry/single-shard case on its original UB footprint.
        if (VectorStateCapacity()) pipe_.InitBuffer(vectorStateBuf_, 6 * kStateWidth * sizeof(int32_t));
#endif
    }

    __aicore__ inline void Process()
    {
        const uint32_t logicalBlockCount = requestCount_ * shardCount_;
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t block = AscendC::GetBlockIdx();
             block < logicalBlockCount;
             block += physicalBlockCount) {
            ProcessBlock(block);
        }
    }

#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
    __aicore__ inline void ProcessMembership()
    {
        const uint32_t stateBlocks = requestCount_ * shardCount_;
        const uint32_t rowBlocks = requestCount_ * rowsPerRequest_;
        const uint32_t physicalBlocks = AscendC::GetBlockNum();
        for (uint32_t block = AscendC::GetBlockIdx();
             block < stateBlocks + rowBlocks; block += physicalBlocks) {
            if (block < stateBlocks) {
                ProcessBlock(block);
            } else {
                AssembleQueryRow(block - stateBlocks);
            }
        }
    }

    __aicore__ inline void MarkAssemblySegment(
        AscendC::LocalTensor<uint32_t> mask, uint32_t begin, uint32_t count)
    {
        // Each nonempty segment starts at a fresh mask word. Full words
        // and the partial last word cover the whole active mask prefix.
        uint32_t word = begin / kMembershipMaskLanes;
        for (; count >= kMembershipMaskLanes; count -= kMembershipMaskLanes) {
            mask.SetValue(word++, 0xFFFFFFFFU);
        }
        if (count != 0) {
            mask.SetValue(word, (1U << count) - 1U);
        }
    }

    __aicore__ inline void AssembleQueryRow(uint32_t row)
    {
        const uint32_t request = row / rowsPerRequest_;
        const uint32_t query = row % rowsPerRequest_;
        const uint64_t countBase = static_cast<uint64_t>(request) * shardCountRequestStride_;
        const uint32_t firstCount = static_cast<uint32_t>(ReadGlobalScalarFresh(shardCounts_, countBase));
        const uint32_t validRows = static_cast<uint32_t>(shardCounts_.GetValue(countBase + kMembershipValidRows));
        if ((validRows & (1U << query)) == 0) {
            // The union's shard zero already cleared the padding row.
#ifdef RESIDENT_DCP_SHARDING
            WriteGlobalScalarVisible(selectedCounts_, static_cast<uint64_t>(row) * kDcpCountStride, 0);
#endif
            return;
        }
        const uint64_t rowOffset = static_cast<uint64_t>(row) * rowWidth_;
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        const int32_t boundary = shardCounts_.GetValue(countBase + kMembershipBoundary + query);

        // These buffers are private to the AIV. This task does not read any
        // resident state written by sibling tasks in the same launch.
        auto bits = survivorTokenBuf_.Get<int16_t>();
        auto members = oldSlotBuf_.Get<int16_t>();
        auto slots = priorSlotBuf_.Get<int16_t>();
        auto compactSlots = survivorSlotBuf_.Get<int16_t>();
        auto floats = currentTokenBuf_.Get<float>();
        auto zeros = mergedTokenBuf_.Get<float>();
        auto predicate = selectedMaskBuf_.Get<uint8_t>();
        auto segmentMask = mergedSlotBuf_.Get<uint32_t>();
        auto packed = remapOffsetBuf_.Get<int32_t>();
        auto output = remapGatheredBuf_.Get<int32_t>();
        const auto params = MembershipGatherParams();
        uint32_t packedEnd = 0;
        if (rowsPerRequest_ == 2) {
            AscendC::Duplicate(bits, static_cast<int16_t>(1U << query), capacity_);
            AscendC::Duplicate(zeros, 0.0F, capacity_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = shard == 0 ? firstCount : static_cast<uint32_t>(
                ReadGlobalScalarFresh(shardCounts_, countBase + shard * shardCountStride_));
            if (count == 0) {
                continue;
            }
            const uint64_t offset = requestShardBase + static_cast<uint64_t>(shard) * capacity_;
            CopyGlobalToLocalExact(slots, priorSlots_[offset], count);
            if (rowsPerRequest_ == 2) {
                CopyGlobalToLocalExact(members, shardMapping_[offset], count);
            }
            Sync<AscendC::HardEvent::MTE2_V>();
            uint32_t selected = count;
            auto selectedSlots = slots;
            if (rowsPerRequest_ == 2) {
                const uint32_t width = MembershipAlignUp(count, kMembershipCompareLanes);
                AscendC::And(members, members, bits, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(floats, members, AscendC::RoundMode::CAST_NONE, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(predicate, floats, zeros, AscendC::CMPMODE::NE, width);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t compactCount = 0;
                AscendC::GatherMask(compactSlots, slots, predicate.ReinterpretCast<uint16_t>(),
                    true, count, params, compactCount);
                Sync<AscendC::HardEvent::V_S>();
                selected = static_cast<uint32_t>(compactCount);
                selectedSlots = compactSlots;
            }
            if (selected != 0) {
                const uint32_t begin = MembershipAlignUp(packedEnd, kMembershipMaskLanes);
                AscendC::Cast(floats, selectedSlots, AscendC::RoundMode::CAST_NONE, selected);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(packed[begin], floats, AscendC::RoundMode::CAST_ROUND, selected);
                AscendC::PipeBarrier<PIPE_V>();
                MarkAssemblySegment(segmentMask, begin, selected);
                packedEnd = begin + selected;
            }
            // A one-row task casts directly from the slot input. In either
            // case the next shard may overwrite the MTE2 destinations.
            Sync<AscendC::HardEvent::V_MTE2>();
        }

        // Collect live entries from the original query. Prewarmed
        // prompt ranges can also be addressed directly from global token IDs.
        auto input = oldTokenBuf_.Get<int32_t>();
        auto clamped = currentTokenBuf_.Get<int32_t>();
        AscendC::DataCopy(input, topkIndices_[rowOffset], rowWidth_);
        Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Mins(clamped, input, boundary > 0 ? boundary - 1 : -1, rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(predicate, clamped, input, AscendC::CMPMODE::EQ, rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Not(predicate.ReinterpretCast<uint16_t>(), predicate.ReinterpretCast<uint16_t>(), rowWidth_ / 16);
        AscendC::PipeBarrier<PIPE_V>();
#ifdef RESIDENT_FIXED_PROMPT
        const int32_t headEnd = shardCounts_.GetValue(countBase + kMembershipHeadEnd);
        const int32_t tailStart = shardCounts_.GetValue(countBase + kMembershipTailStart);
        const int32_t tailEnd = shardCounts_.GetValue(countBase + kMembershipTailEnd);
        const int32_t headHistoryEnd = headEnd < boundary ? headEnd : boundary;
        const int32_t tailHistoryEnd = tailEnd < boundary ? tailEnd : boundary;
        auto headMask = oldSlotBuf_.Get<uint8_t>();
        auto tailMask = survivorTokenBuf_.Get<uint8_t>();
        if (headHistoryEnd > 0) {
            IncludeFixedRange(predicate, headMask, input, clamped, 0, headHistoryEnd, rowWidth_);
        }
        if (tailHistoryEnd > tailStart) {
            IncludeFixedRange(predicate, tailMask, input, clamped, tailStart, tailHistoryEnd, rowWidth_);
        }
#ifdef RESIDENT_DCP_SHARDING
        KeepDcpOwner(predicate, priorSlotBuf_.Get<uint8_t>(), input, clamped, output,
            dcpBits_, dcpRank_, rowWidth_);
        // Translate global positions to rank-local positions, then apply the
        // offset for the fixed or live region. Miss source IDs stay global.
        AscendC::ShiftRight(clamped, input, static_cast<int32_t>(kDcpBlockBits), rowWidth_);
        AscendC::ShiftRight(output, input, static_cast<int32_t>(kDcpBlockBits + dcpBits_), rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(clamped, clamped, static_cast<int32_t>(kDcpBlockSize), rowWidth_);
        AscendC::Muls(output, output, static_cast<int32_t>(kDcpBlockSize), rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(input, input, clamped, rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(input, input, output, rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
#endif
        if (headHistoryEnd > 0) {
            AscendC::Adds(clamped, input, shardCounts_.GetValue(countBase + kMembershipHeadSlotBias), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (tailHistoryEnd > tailStart) {
            AscendC::Adds(output, input, shardCounts_.GetValue(countBase + kMembershipTailSlotBias), rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
#ifdef RESIDENT_DCP_SHARDING
        AscendC::Adds(input, input, ReadGlobalScalarFresh(liveOrigins_, request), rowWidth_);
        AscendC::PipeBarrier<PIPE_V>();
#endif
        if (headHistoryEnd > 0) {
            AscendC::Select(input.ReinterpretCast<float>(), headMask, clamped.ReinterpretCast<float>(),
                input.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (tailHistoryEnd > tailStart) {
            AscendC::Select(input.ReinterpretCast<float>(), tailMask, output.ReinterpretCast<float>(),
                input.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, rowWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
#endif
        uint64_t directCount = 0;
        AscendC::GatherMask(output, input, predicate.ReinterpretCast<uint32_t>(),
            true, rowWidth_, params, directCount);
        Sync<AscendC::HardEvent::V_S>();
        uint64_t kept = directCount;
        if (packedEnd != 0) {
            if (directCount != 0) {
                const uint32_t begin = MembershipAlignUp(packedEnd, kMembershipMaskLanes);
                AscendC::Adds(packed[begin], output, static_cast<int32_t>(0), static_cast<uint32_t>(directCount));
                AscendC::PipeBarrier<PIPE_V>();
                MarkAssemblySegment(segmentMask, begin, static_cast<uint32_t>(directCount));
                packedEnd = begin + static_cast<uint32_t>(directCount);
            }
            Sync<AscendC::HardEvent::S_V>();
            AscendC::GatherMask(output, packed, segmentMask, true, packedEnd, params, kept);
            Sync<AscendC::HardEvent::V_S>();
        }

        // A query contributes at most its original K entries. Only the
        // compacted prefix is defined by GatherMask; explicitly write -1
        // to the tail before the single aligned GM row store.
        const uint32_t end = static_cast<uint32_t>(kept);
        const uint32_t alignedEnd = MembershipAlignUp(end, kInt32PerDataBlock);
        for (uint32_t i = end; i < alignedEnd; ++i) {
            output.SetValue(i, -1);
        }
        if (alignedEnd < rowWidth_) {
            AscendC::Duplicate(output[alignedEnd], static_cast<int32_t>(-1), rowWidth_ - alignedEnd);
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        Sync<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(topkIndices_[rowOffset], output, rowWidth_);
        Sync<AscendC::HardEvent::MTE3_S>();
#ifdef RESIDENT_DCP_SHARDING
        WriteGlobalScalarVisible(selectedCounts_, static_cast<uint64_t>(row) * kDcpCountStride,
            static_cast<int32_t>(kept));
#endif
    }
#endif

    __aicore__ inline void ProcessBlock(uint32_t block)
    {
        const uint32_t request = block / shardCount_;
        const uint32_t shard = block % shardCount_;
        const int32_t state =
            ReadGlobalScalarFresh(requestStateIndices_, request);
        const bool realState =
            state >= 0 &&
            state < static_cast<int32_t>(dummyStateBase_);
        const uint32_t safeState = realState
            ? static_cast<uint32_t>(state)
            : dummyStateBase_ + request;
        const uint64_t requestCountOffset =
            static_cast<uint64_t>(request)
                * shardCountRequestStride_
            + shard * shardCountStride_;
        const int64_t requestedGeneration =
            ReadGlobalScalarFresh(requestStateGenerations_, request);
        // Union already resolved the request generation and published the
        // authoritative old prefix length in this invocation's private
        // workspace. Do not re-read the persistent count here: on generation
        // rollover another AICore can still hold the previous graph replay's
        // scalar cacheline and resurrect a stale count after union reset it.
        // Refresh the workspace cacheline once, then consume all fields from
        // that same immutable invocation record.
        const uint32_t currentCount = static_cast<uint32_t>(
            ReadGlobalScalarFresh(shardCounts_, requestCountOffset));
        const uint32_t selectedEvictCount = static_cast<uint32_t>(
            shardCounts_.GetValue(
                requestCountOffset + kShardSelectedEvictCount));
        const uint32_t oldCount = static_cast<uint32_t>(
            shardCounts_.GetValue(
                requestCountOffset + kShardOldCount));
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        const uint64_t requestShardOffset =
            requestShardBase
            + static_cast<uint64_t>(shard) * capacity_;
        const uint64_t oldStateOffset =
            (static_cast<uint64_t>(safeState) * shardCount_ + shard)
            * capacity_;

        if constexpr (RESIDENT_EXPERIMENT_SKIP_UNCHANGED) {
            const uint32_t missCount = static_cast<uint32_t>(
                shardCounts_.GetValue(requestCountOffset + kShardMissCount));
            if (missCount == 0 && selectedEvictCount == 0) {
                // Current is a subset of resident, and no resident entry was
                // selected for eviction. Preserve state bytes/counts, while
                // still remapping every top-k partition and publishing the
                // request generation (including empty/dummy requests).
#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
                RemapPositionPartition(request, shard, requestShardBase);
#endif
                if (shard == 0) {
                    PublishStateGeneration(safeState, requestedGeneration);
                }
                Sync<AscendC::HardEvent::MTE3_S>();
                return;
            }
        }

        auto oldTokens = oldTokenBuf_.Get<int32_t>();
        auto oldSlots = oldSlotBuf_.Get<int16_t>();
        auto currentTokens = currentTokenBuf_.Get<int32_t>();
        auto priorSlots = priorSlotBuf_.Get<int16_t>();
        auto mergedTokens = mergedTokenBuf_.Get<int32_t>();
        auto mergedSlots = mergedSlotBuf_.Get<int16_t>();

        if (oldCount > 0) {
            CopyGlobalToLocalExact(
                oldTokens, stateTokens_[oldStateOffset], oldCount);
            CopyGlobalToLocalExact(
                oldSlots, stateSlots_[oldStateOffset], oldCount);
        }
        if (currentCount > 0) {
            CopyGlobalToLocalExact(
                currentTokens,
                shardPacked_[requestShardOffset],
                currentCount);
            CopyGlobalToLocalExact(
                priorSlots,
                priorSlots_[requestShardOffset],
                currentCount);
        }
        Sync<AscendC::HardEvent::MTE2_S>();

        // Rebuild the sorted resident state in one merge. Finalize consumes
        // each shard's evictable list from the beginning and publishes that
        // prefix length above. Therefore the first selectedEvictCount old
        // tokens absent from current are removed; later absent old tokens
        // remain resident, hits retain their old slot, and misses already
        // carry their newly assigned slot in priorSlots.
        uint32_t oldIndex = 0;
        uint32_t currentIndex = 0;
        uint32_t evictableIndex = 0;
        uint32_t mergedCount = 0;
#if RESIDENT_EXPERIMENT_VECTOR_STATE
        if (VectorStateCapacity() && oldCount + currentCount <= kStateWidth) {
            mergedCount = VectorStateMerge(oldCount, currentCount, selectedEvictCount);
        } else
#endif
        {
        if (oldCount > 0 || currentCount > 0) {
            while (oldIndex < oldCount ||
                   currentIndex < currentCount) {
                const bool haveOld = oldIndex < oldCount;
                const bool haveCurrent = currentIndex < currentCount;
                const int32_t oldToken = haveOld
                    ? oldTokens.GetValue(oldIndex)
                    : static_cast<int32_t>(0x7FFFFFFF);
                const int32_t currentToken = haveCurrent
                    ? currentTokens.GetValue(currentIndex)
                    : static_cast<int32_t>(0x7FFFFFFF);
                if (haveOld &&
                    (!haveCurrent || oldToken < currentToken)) {
                    if (evictableIndex >= selectedEvictCount) {
                        mergedTokens.SetValue(mergedCount, oldToken);
                        mergedSlots.SetValue(
                            mergedCount, oldSlots.GetValue(oldIndex));
                        ++mergedCount;
                    }
                    ++evictableIndex;
                    ++oldIndex;
                } else if (haveCurrent &&
                           (!haveOld || currentToken < oldToken)) {
                    mergedTokens.SetValue(mergedCount, currentToken);
                    mergedSlots.SetValue(
                        mergedCount,
                        priorSlots.GetValue(currentIndex));
                    ++currentIndex;
                    ++mergedCount;
                } else {
                    // Equal token: preserve the resident slot and consume
                    // both sorted inputs exactly once.
                    mergedTokens.SetValue(mergedCount, currentToken);
                    mergedSlots.SetValue(
                        mergedCount, oldSlots.GetValue(oldIndex));
                    ++oldIndex;
                    ++currentIndex;
                    ++mergedCount;
                }
            }
        }

        }

        Sync<AscendC::HardEvent::S_MTE3>();
        if (mergedCount > 0) {
            CopyLocalToGlobalExact(
                stateTokens_[oldStateOffset],
                mergedTokens,
                mergedCount);
            CopyLocalToGlobalExact(
                stateSlots_[oldStateOffset],
                mergedSlots,
                mergedCount);
        }
        const uint64_t newCountOffset =
            static_cast<uint64_t>(safeState)
                * shardCountRequestStride_
            + shard * shardCountStride_;
        WriteGlobalScalarVisible(
            stateCounts_, newCountOffset,
            static_cast<int32_t>(mergedCount));

#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
        RemapPositionPartition(request, shard, requestShardBase);
#endif

        // Every shard copied its complete old list to private UB before
        // overwriting its own disjoint GM range. Generation mismatches were
        // materialized as zero counts by the fused union kernel, so
        // sibling blocks do not re-read this generation publication.
        if (shard == 0) {
            PublishStateGeneration(safeState, requestedGeneration);
        }
        // Do not let the kernel retire after publishing the new count while
        // state token/slot (and remapped top-k) MTE3 writes are still in
        // flight. The following invocation treats count as the valid prefix.
        Sync<AscendC::HardEvent::MTE3_S>();
    }

    // Split-path diagnostic uses the same state-merge selection as the fused
    // kernel. The serving/default build retains the original scalar path.
    __aicore__ inline void ProcessStateOnly()
    {
        const uint32_t logicalBlockCount = requestCount_ * shardCount_;
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t block = AscendC::GetBlockIdx();
             block < logicalBlockCount;
             block += physicalBlockCount) {
            ProcessStateBlock(block);
        }
    }

    __aicore__ inline void ProcessStateBlock(uint32_t block)
    {
        const uint32_t request = block / shardCount_;
        const uint32_t shard = block % shardCount_;
        const int32_t state =
            ReadGlobalScalarFresh(requestStateIndices_, request);
        const bool realState =
            state >= 0 &&
            state < static_cast<int32_t>(dummyStateBase_);
        const uint32_t safeState = realState
            ? static_cast<uint32_t>(state)
            : dummyStateBase_ + request;
        const uint64_t requestCountOffset =
            static_cast<uint64_t>(request)
                * shardCountRequestStride_
            + shard * shardCountStride_;
        const int64_t requestedGeneration =
            ReadGlobalScalarFresh(requestStateGenerations_, request);
        // Match Process(): union's per-invocation old count is authoritative,
        // especially when a generation rollover invalidates persistent state.
        const uint32_t currentCount = static_cast<uint32_t>(
            ReadGlobalScalarFresh(shardCounts_, requestCountOffset));
        const uint32_t selectedEvictCount = static_cast<uint32_t>(
            shardCounts_.GetValue(
                requestCountOffset + kShardSelectedEvictCount));
        const uint32_t oldCount = static_cast<uint32_t>(
            shardCounts_.GetValue(
                requestCountOffset + kShardOldCount));
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;
        const uint64_t requestShardOffset =
            requestShardBase
            + static_cast<uint64_t>(shard) * capacity_;
        const uint64_t oldStateOffset =
            (static_cast<uint64_t>(safeState) * shardCount_ + shard)
            * capacity_;

        auto oldTokens = oldTokenBuf_.Get<int32_t>();
        auto oldSlots = oldSlotBuf_.Get<int16_t>();
        auto currentTokens = currentTokenBuf_.Get<int32_t>();
        auto priorSlots = priorSlotBuf_.Get<int16_t>();
        auto mergedTokens = mergedTokenBuf_.Get<int32_t>();
        auto mergedSlots = mergedSlotBuf_.Get<int16_t>();

        if (oldCount > 0) {
            CopyGlobalToLocalExact(
                oldTokens, stateTokens_[oldStateOffset], oldCount);
            CopyGlobalToLocalExact(
                oldSlots, stateSlots_[oldStateOffset], oldCount);
        }
        if (currentCount > 0) {
            CopyGlobalToLocalExact(
                currentTokens,
                shardPacked_[requestShardOffset],
                currentCount);
            CopyGlobalToLocalExact(
                priorSlots,
                priorSlots_[requestShardOffset],
                currentCount);
        }
        Sync<AscendC::HardEvent::MTE2_S>();

        // Rebuild the sorted resident state in one merge. Finalize consumes
        // each shard's evictable list from the beginning and publishes that
        // prefix length above. Therefore the first selectedEvictCount old
        // tokens absent from current are removed; later absent old tokens
        // remain resident, hits retain their old slot, and misses already
        // carry their newly assigned slot in priorSlots.
        uint32_t oldIndex = 0;
        uint32_t currentIndex = 0;
        uint32_t evictableIndex = 0;
        uint32_t mergedCount = 0;
#if RESIDENT_EXPERIMENT_VECTOR_STATE
        if (VectorStateCapacity() && oldCount + currentCount <= kStateWidth) {
            mergedCount = VectorStateMerge(oldCount, currentCount, selectedEvictCount);
        } else
#endif
        {
        if (oldCount > 0 || currentCount > 0) {
            while (oldIndex < oldCount ||
                   currentIndex < currentCount) {
                const bool haveOld = oldIndex < oldCount;
                const bool haveCurrent = currentIndex < currentCount;
                const int32_t oldToken = haveOld
                    ? oldTokens.GetValue(oldIndex)
                    : static_cast<int32_t>(0x7FFFFFFF);
                const int32_t currentToken = haveCurrent
                    ? currentTokens.GetValue(currentIndex)
                    : static_cast<int32_t>(0x7FFFFFFF);
                if (haveOld &&
                    (!haveCurrent || oldToken < currentToken)) {
                    if (evictableIndex >= selectedEvictCount) {
                        mergedTokens.SetValue(mergedCount, oldToken);
                        mergedSlots.SetValue(
                            mergedCount, oldSlots.GetValue(oldIndex));
                        ++mergedCount;
                    }
                    ++evictableIndex;
                    ++oldIndex;
                } else if (haveCurrent &&
                           (!haveOld || currentToken < oldToken)) {
                    mergedTokens.SetValue(mergedCount, currentToken);
                    mergedSlots.SetValue(
                        mergedCount,
                        priorSlots.GetValue(currentIndex));
                    ++currentIndex;
                    ++mergedCount;
                } else {
                    // Equal token: preserve the resident slot and consume
                    // both sorted inputs exactly once.
                    mergedTokens.SetValue(mergedCount, currentToken);
                    mergedSlots.SetValue(
                        mergedCount, oldSlots.GetValue(oldIndex));
                    ++oldIndex;
                    ++currentIndex;
                    ++mergedCount;
                }
            }
        }

        }

        Sync<AscendC::HardEvent::S_MTE3>();
        if (mergedCount > 0) {
            CopyLocalToGlobalExact(
                stateTokens_[oldStateOffset],
                mergedTokens,
                mergedCount);
            CopyLocalToGlobalExact(
                stateSlots_[oldStateOffset],
                mergedSlots,
                mergedCount);
        }
        const uint64_t newCountOffset =
            static_cast<uint64_t>(safeState)
                * shardCountRequestStride_
            + shard * shardCountStride_;
        WriteGlobalScalarVisible(
            stateCounts_, newCountOffset,
            static_cast<int32_t>(mergedCount));

        if (shard == 0) {
            PublishStateGeneration(safeState, requestedGeneration);
        }
        // ProcessStateOnly has no remap work after state writeback to hide the
        // MTE3 latency. Explicitly complete both state copies before return;
        // otherwise the visible count can describe unwritten UB garbage.
        Sync<AscendC::HardEvent::MTE3_S>();
    }

private:
    __aicore__ inline void PublishStateGeneration(uint32_t state, int64_t generation)
    {
        const uint64_t record = static_cast<uint64_t>(state) * generationStride_;
#ifdef RESIDENT_FIXED_PROMPT
        // The prewarm copy can update other lanes between launches. Refresh
        // before a scalar write so flushing lane 0 preserves the descriptor.
        if (ReadGlobalScalarFresh(stateGenerations_, record) == generation) {
            return;
        }
#endif
        WriteGlobalScalarVisible(stateGenerations_, record, generation);
    }

#ifdef RESIDENT_DCP_SHARDING
    AscendC::GlobalTensor<int32_t> liveOrigins_;
    AscendC::GlobalTensor<int32_t> selectedCounts_;
    uint32_t dcpBits_ = 0;
    uint32_t dcpRank_ = 0;
#endif
#if RESIDENT_EXPERIMENT_VECTOR_STATE
    static constexpr uint32_t kStateWidth = 2048;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vectorStateBuf_;

    __aicore__ inline bool VectorStateCapacity()
    {
        return capacity_ >= kStateWidth && (capacity_ == kStateWidth || shardCount_ > 1);
    }
    __aicore__ inline uint32_t StateWidth(uint32_t n) { return (n + 63U) & ~63U; }
    __aicore__ inline void StateLess(AscendC::LocalTensor<uint8_t> mask,
        AscendC::LocalTensor<int32_t> a, AscendC::LocalTensor<int32_t> b,
        AscendC::LocalTensor<int32_t> tmp, uint32_t width)
    {
        AscendC::Min(tmp, a, b, width); AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(mask, tmp, b, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
        AscendC::Not(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void StateAnd(AscendC::LocalTensor<uint8_t> a,
        AscendC::LocalTensor<uint8_t> b, uint32_t width)
    {
        AscendC::And(a.ReinterpretCast<uint16_t>(), a.ReinterpretCast<uint16_t>(), b.ReinterpretCast<uint16_t>(), width / 16);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline uint32_t VectorStateMerge(uint32_t oldCount, uint32_t currentCount, uint32_t evictions)
    {
        if (oldCount + currentCount == 0) return 0;
        Sync<AscendC::HardEvent::MTE2_V>();
        auto low = vectorStateBuf_.Get<int32_t>(); auto high = low[kStateWidth];
        auto mid = high[kStateWidth]; auto offsets = mid[kStateWidth];
        auto a = offsets[kStateWidth]; auto b = a[kStateWidth];
        auto missing = selectedMaskBuf_.Get<uint8_t>(); auto valid = missing[256];
        auto less = valid[256]; auto validB = less[256]; auto chooseA = validB[256];
        auto old = oldTokenBuf_.Get<int32_t>(); auto oldSlots = oldSlotBuf_.Get<int16_t>();
        auto current = currentTokenBuf_.Get<int32_t>(); auto currentSlots = priorSlotBuf_.Get<int16_t>();
        auto survivors = survivorTokenBuf_.Get<int32_t>(); auto survivorSlots = survivorSlotBuf_.Get<int16_t>();
        auto output = mergedTokenBuf_.Get<int32_t>(); auto outputSlots = mergedSlotBuf_.Get<int16_t>();
        uint32_t retained = 0;
        if (oldCount > 0) {
            const uint32_t width = StateWidth(oldCount);
            AscendC::CreateVecIndex(mid, static_cast<int32_t>(0), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(a, mid, static_cast<int32_t>(oldCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(valid, a, mid, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
            if (currentCount == 0) {
                AscendC::And(missing.ReinterpretCast<uint16_t>(), valid.ReinterpretCast<uint16_t>(), valid.ReinterpretCast<uint16_t>(), width / 16);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Duplicate(low, static_cast<int32_t>(0), width);
                AscendC::Duplicate(high, static_cast<int32_t>(currentCount), width); AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t remaining = currentCount; remaining; remaining >>= 1) {
                    AscendC::Add(mid, low, high, width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ShiftRight(mid, mid, 1, width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(offsets, mid, static_cast<int32_t>(currentCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Gather(a, current, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
                    StateLess(less, a, old, offsets, width);
                    AscendC::Adds(offsets, mid, 1, width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(offsets, offsets, static_cast<int32_t>(currentCount), width); AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(low.ReinterpretCast<float>(), less, offsets.ReinterpretCast<float>(), low.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
                    AscendC::Select(high.ReinterpretCast<float>(), less, high.ReinterpretCast<float>(), mid.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Mins(offsets, low, static_cast<int32_t>(currentCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(a, current, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(missing, a, old, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Not(missing.ReinterpretCast<uint16_t>(), missing.ReinterpretCast<uint16_t>(), width / 16); AscendC::PipeBarrier<PIPE_V>();
                StateAnd(missing, valid, width);
            }
            // Stable compaction preserves finalize's eviction-prefix order.
            AscendC::Cast(b.ReinterpretCast<float>(), oldSlots, AscendC::RoundMode::CAST_NONE, width);
            AscendC::Duplicate(a.ReinterpretCast<float>(), 0.0F, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::GatherMaskParams p;
            p.repeatTimes = 1; p.src0BlockStride = 1; p.src0RepeatStride = 8; p.src1RepeatStride = 8;
            uint64_t count = 0, slotCount = 0;
            AscendC::GatherMask(survivors, old, missing.ReinterpretCast<uint32_t>(), true, width, p, count);
            AscendC::GatherMask(a.ReinterpretCast<float>(), b.ReinterpretCast<float>(), missing.ReinterpretCast<uint32_t>(), true, width, p, slotCount);
            AscendC::PipeBarrier<PIPE_V>(); Sync<AscendC::HardEvent::V_S>();
            const uint32_t absent = static_cast<uint32_t>(count);
            retained = absent > evictions ? absent - evictions : 0;
            if (retained > 0) {
                AscendC::Cast(survivorSlots, a.ReinterpretCast<float>(), AscendC::RoundMode::CAST_ROUND, StateWidth(absent)); AscendC::PipeBarrier<PIPE_V>();
                const uint32_t w = StateWidth(retained);
                AscendC::CreateVecIndex(offsets, static_cast<int32_t>(evictions), w); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(offsets, offsets, static_cast<int32_t>(absent - 1), w); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(offsets, offsets, 4, w); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(old, survivors, offsets.ReinterpretCast<uint32_t>(), 0, w); AscendC::PipeBarrier<PIPE_V>();
                AscendC::ShiftRight(offsets, offsets, 1, w); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(oldSlots, survivorSlots, offsets.ReinterpretCast<uint32_t>(), 0, w); AscendC::PipeBarrier<PIPE_V>();
            }
        }
        const uint32_t total = currentCount + retained;
        if (total == 0) return 0;
        const uint32_t width = StateWidth(total);
        if (currentCount == 0 || retained == 0) {
            AscendC::DataCopy(output, currentCount ? current : old, width);
            AscendC::DataCopy(outputSlots, currentCount ? currentSlots : oldSlots, width);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Merge-path: find the current/retained partition for each output
            // position. Inputs are disjoint sorted sets; no vector Scatter or
            // floating-point token conversion is needed.
            AscendC::CreateVecIndex(mid, static_cast<int32_t>(0), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(low, mid, -static_cast<int32_t>(retained), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(low, low, 0, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(high, mid, static_cast<int32_t>(currentCount), width); AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t remaining = currentCount; remaining; remaining >>= 1) {
                AscendC::Add(mid, low, high, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::ShiftRight(mid, mid, 1, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(offsets, mid, static_cast<int32_t>(currentCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(valid, offsets, mid, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(a, current, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::CreateVecIndex(offsets, static_cast<int32_t>(0), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(offsets, offsets, mid, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(b, offsets, 1, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compare(validB, b, offsets, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(offsets, offsets, -1, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(offsets, offsets, 0, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(offsets, offsets, static_cast<int32_t>(retained - 1), width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(b, old, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
                StateLess(less, a, b, offsets, width); StateAnd(less, valid, width); StateAnd(less, validB, width);
                AscendC::Adds(offsets, mid, 1, width); AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(low.ReinterpretCast<float>(), less, offsets.ReinterpretCast<float>(), low.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
                AscendC::Select(high.ReinterpretCast<float>(), less, high.ReinterpretCast<float>(), mid.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mins(offsets, low, static_cast<int32_t>(currentCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(valid, offsets, low, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(a, current, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::CreateVecIndex(mid, static_cast<int32_t>(0), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(mid, mid, low, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(offsets, mid, static_cast<int32_t>(retained - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(validB, offsets, mid, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, 4, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(b, old, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(offsets, static_cast<int32_t>(0x7fffffff), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(a.ReinterpretCast<float>(), valid, a.ReinterpretCast<float>(), offsets.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
            AscendC::Select(b.ReinterpretCast<float>(), validB, b.ReinterpretCast<float>(), offsets.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Min(offsets, a, b, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(chooseA, offsets, a, AscendC::CMPMODE::EQ, width); AscendC::PipeBarrier<PIPE_V>();
            StateAnd(chooseA, valid, width);
            AscendC::Select(output.ReinterpretCast<float>(), chooseA, a.ReinterpretCast<float>(), b.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(offsets, low, static_cast<int32_t>(currentCount - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, 2, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(a.ReinterpretCast<int16_t>(), currentSlots, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(b.ReinterpretCast<float>(), a.ReinterpretCast<int16_t>(), AscendC::RoundMode::CAST_NONE, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(offsets, mid, static_cast<int32_t>(retained - 1), width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(offsets, offsets, 2, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(a.ReinterpretCast<int16_t>(), oldSlots, offsets.ReinterpretCast<uint32_t>(), 0, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(offsets.ReinterpretCast<float>(), a.ReinterpretCast<int16_t>(), AscendC::RoundMode::CAST_NONE, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(offsets.ReinterpretCast<float>(), chooseA, b.ReinterpretCast<float>(), offsets.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width); AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outputSlots, offsets.ReinterpretCast<float>(), AscendC::RoundMode::CAST_ROUND, width); AscendC::PipeBarrier<PIPE_V>();
        }
        Sync<AscendC::HardEvent::V_MTE3>();
        Sync<AscendC::HardEvent::V_S>();
        return total;
    }
#endif

    __aicore__ inline void RemapPositionPartition(
        uint32_t request,
        uint32_t part,
        uint64_t requestShardBase)
    {
        if constexpr (RESIDENT_EXPERIMENT_COMPACT_REMAP) {
            RemapPositionPartitionCompact(request, part, requestShardBase);
            return;
        }
        const uint32_t partWidth = requestWidth_ / shardCount_;
        const uint32_t begin = part * partWidth;
        const uint64_t requestOffset =
            static_cast<uint64_t>(request) * requestWidth_;
        const uint64_t mappingBase =
            static_cast<uint64_t>(request) * shardCount_
            * requestWidth_;

        // Use the same vector Gather+Select algorithm as the established
        // resident row remapper, adapted to shard-local int16 ranks/slots.
        // The dedicated offset/gather buffers must remain disjoint from the
        // merged state buffers, which can still be MTE3 writeback sources.
        auto input = oldTokenBuf_.Get<int32_t>();
        auto mappingOrGathered = oldSlotBuf_.Get<int16_t>();
        auto rankFloatOrCandidate = currentTokenBuf_.Get<float>();
        auto shardSlots = priorSlotBuf_.Get<int16_t>();
        auto ranksOrOutput = survivorTokenBuf_.Get<int32_t>();
        auto accumulatedSlots = survivorSlotBuf_.Get<int32_t>();
        auto clampedOffsets = remapOffsetBuf_.Get<int32_t>();
        auto gatheredFloat = remapGatheredBuf_.Get<float>();
        auto selectedMask = selectedMaskBuf_.Get<uint8_t>();

        // The scalar pipeline has finished consuming the buffers reused by
        // MTE2/vector remap. Merged buffers are deliberately not reused here,
        // so their state writeback can remain in flight on MTE3.
        Sync<AscendC::HardEvent::S_MTE2>();
        Sync<AscendC::HardEvent::S_V>();

        CopyGlobalToLocalExact(
            input,
            topkIndices_[requestOffset + begin],
            partWidth);
        Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Duplicate(
            accumulatedSlots, static_cast<int32_t>(-1), partWidth);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = static_cast<uint32_t>(
                ReadGlobalScalarFresh(
                    shardCounts_,
                    static_cast<uint64_t>(request)
                        * shardCountRequestStride_
                    + shard * shardCountStride_));
            if (count == 0) {
                continue;
            }
            CopyGlobalToLocalExact(
                mappingOrGathered,
                shardMapping_[
                    mappingBase
                    + static_cast<uint64_t>(shard) * requestWidth_
                    + begin],
                partWidth);
            CopyGlobalToLocalExact(
                shardSlots,
                priorSlots_[
                    requestShardBase
                    + static_cast<uint64_t>(shard) * capacity_],
                count);
            Sync<AscendC::HardEvent::MTE2_V>();
            Sync<AscendC::HardEvent::MTE2_S>();

            // Atlas A2 has no direct int16 -> int32 Cast. Convert through
            // float, which exactly represents every int16 rank and slot.
            AscendC::Cast(
                rankFloatOrCandidate,
                mappingOrGathered,
                AscendC::RoundMode::CAST_NONE,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                ranksOrOutput,
                rankFloatOrCandidate,
                AscendC::RoundMode::CAST_ROUND,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Maxs(
                clampedOffsets,
                ranksOrOutput,
                static_cast<int32_t>(0),
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(
                selectedMask,
                clampedOffsets,
                ranksOrOutput,
                AscendC::CMPMODE::EQ,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(
                clampedOffsets,
                clampedOffsets,
                static_cast<int32_t>(count - 1),
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                clampedOffsets,
                clampedOffsets,
                static_cast<int32_t>(sizeof(int16_t)),
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Gather(
                mappingOrGathered,
                shardSlots,
                clampedOffsets.ReinterpretCast<uint32_t>(),
                static_cast<uint32_t>(0),
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                gatheredFloat,
                mappingOrGathered,
                AscendC::RoundMode::CAST_NONE,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                rankFloatOrCandidate.ReinterpretCast<int32_t>(),
                gatheredFloat,
                AscendC::RoundMode::CAST_ROUND,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();

            // Exactly one value shard owns each selected original position.
            // Invalid (-1) mappings leave the accumulated slot unchanged.
            AscendC::Select(
                accumulatedSlots.ReinterpretCast<float>(),
                selectedMask,
                rankFloatOrCandidate,
                accumulatedSlots.ReinterpretCast<float>(),
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                partWidth);
            AscendC::PipeBarrier<PIPE_V>();
            // The next iteration reuses both int16 MTE2 destinations after
            // the vector pipeline has consumed them.
            Sync<AscendC::HardEvent::V_MTE2>();
        }

        // Preserve unselected/split-boundary positions exactly as the old
        // resident remapper does; selected positions receive their slot.
        AscendC::Maxs(
            clampedOffsets,
            accumulatedSlots,
            static_cast<int32_t>(0),
            partWidth);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(
            selectedMask,
            clampedOffsets,
            accumulatedSlots,
            AscendC::CMPMODE::EQ,
            partWidth);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(
            ranksOrOutput.ReinterpretCast<float>(),
            selectedMask,
            accumulatedSlots.ReinterpretCast<float>(),
            input.ReinterpretCast<float>(),
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            partWidth);
        AscendC::PipeBarrier<PIPE_V>();

        Sync<AscendC::HardEvent::V_MTE3>();
        CopyLocalToGlobalExact(
            topkIndices_[requestOffset + begin],
            ranksOrOutput,
            partWidth);
    }

    // Existing state-merge scratch is dead here; merged writeback buffers stay
    // untouched. Pack prior slots once, select one index per input position,
    // then perform one slot Gather rather than one Gather per value shard.
    __aicore__ inline void RemapPositionPartitionCompact(
        uint32_t request, uint32_t part, uint64_t requestShardBase)
    {
        const uint32_t width = requestWidth_ / shardCount_;
        const uint32_t begin = part * width;
        const uint64_t inputOffset = static_cast<uint64_t>(request) * requestWidth_ + begin;
        const uint64_t mappingBase = static_cast<uint64_t>(request) * shardCount_ * requestWidth_;
        auto input = oldTokenBuf_.Get<int32_t>();
        auto mapping = oldSlotBuf_.Get<int16_t>();
        // 2*capacity int16 elements cover sum(counts)<=capacity plus the
        // <=15-element alignment gap per shard, for every supported shape.
        auto slots = currentTokenBuf_.Get<int16_t>();
        auto ranks = survivorTokenBuf_.Get<int32_t>();
        auto compact = survivorSlotBuf_.Get<int32_t>();
        auto offsets = remapOffsetBuf_.Get<int32_t>();
        auto floats = remapGatheredBuf_.Get<float>();
        auto mask = selectedMaskBuf_.Get<uint8_t>();
        Sync<AscendC::HardEvent::S_MTE2>();
        Sync<AscendC::HardEvent::S_V>();
        CopyGlobalToLocalExact(input, topkIndices_[inputOffset], width);
        AscendC::Duplicate(compact, static_cast<int32_t>(-1), width);
        AscendC::PipeBarrier<PIPE_V>();
        uint32_t slotEnd = 0;
        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = static_cast<uint32_t>(ReadGlobalScalarFresh(
                shardCounts_, static_cast<uint64_t>(request) * shardCountRequestStride_
                    + shard * shardCountStride_));
            if (count == 0) continue;
            const uint32_t base = (slotEnd + kInt16PerDataBlock - 1) & ~(kInt16PerDataBlock - 1);
            CopyGlobalToLocalExact(slots[base],
                priorSlots_[requestShardBase + static_cast<uint64_t>(shard) * capacity_], count);
            CopyGlobalToLocalExact(mapping,
                shardMapping_[mappingBase + static_cast<uint64_t>(shard) * requestWidth_ + begin], width);
            Sync<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(floats, mapping, AscendC::RoundMode::CAST_NONE, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(offsets, floats, AscendC::RoundMode::CAST_ROUND, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(ranks, offsets, static_cast<int32_t>(0), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(mask, ranks, offsets, AscendC::CMPMODE::EQ, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(ranks, ranks, static_cast<int32_t>(count - 1), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ranks, ranks, static_cast<int32_t>(base), width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(compact.ReinterpretCast<float>(), mask,
                ranks.ReinterpretCast<float>(), compact.ReinterpretCast<float>(),
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_MTE2>();
            slotEnd = base + count;
        }
        if (slotEnd == 0) {
            // No selected token: retain original (or union-zeroed padding)
            // values. Finish outstanding input DMA before UB is reused.
            Sync<AscendC::HardEvent::MTE2_S>();
            return;
        }
        AscendC::Maxs(offsets, compact, static_cast<int32_t>(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(mask, offsets, compact, AscendC::CMPMODE::EQ, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offsets, offsets, static_cast<int32_t>(sizeof(int16_t)), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(mapping, slots, offsets.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0), width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(floats, mapping, AscendC::RoundMode::CAST_NONE, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ranks, floats, AscendC::RoundMode::CAST_ROUND, width);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(offsets.ReinterpretCast<float>(), mask,
            ranks.ReinterpretCast<float>(), input.ReinterpretCast<float>(),
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
        AscendC::PipeBarrier<PIPE_V>();
        Sync<AscendC::HardEvent::V_MTE3>();
        CopyLocalToGlobalExact(topkIndices_[inputOffset], offsets, width);
    }

    AscendC::GlobalTensor<int32_t> topkIndices_;
    AscendC::GlobalTensor<int32_t> shardPacked_;
    AscendC::GlobalTensor<int16_t> shardMapping_;
    AscendC::GlobalTensor<int32_t> shardCounts_;
    AscendC::GlobalTensor<int16_t> priorSlots_;
    AscendC::GlobalTensor<int32_t> requestStateIndices_;
    AscendC::GlobalTensor<int64_t> requestStateGenerations_;
    AscendC::GlobalTensor<int32_t> stateTokens_;
    AscendC::GlobalTensor<int16_t> stateSlots_;
    AscendC::GlobalTensor<int32_t> stateCounts_;
    AscendC::GlobalTensor<int64_t> stateGenerations_;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oldTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oldSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> currentTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> priorSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectedMaskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> survivorTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> survivorSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mergedTokenBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mergedSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> remapOffsetBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> remapGatheredBuf_;
    uint32_t requestCount_ = 0;
    uint32_t stateRowCount_ = 0;
    uint32_t dummyStateBase_ = 0;
    uint32_t rowsPerRequest_ = 0;
    uint32_t rowWidth_ = 0;
    uint32_t requestWidth_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t capacity_ = 0;
    uint32_t shardCountStride_ = 0;
    uint32_t shardCountRequestStride_ = 0;
    uint32_t generationStride_ = 0;
};

// Split-path remap. One AIV owns one contiguous 1024-position partition,
// so output cachelines have a single writer. Unlike the fused fallback, this
// kernel uses dedicated UB and has no dependency on state-update UB reuse.
class DSAResidentSortedRemapKernel {
public:
    __aicore__ inline void Init(
        __gm__ int32_t* topkIndices,
        __gm__ int16_t* shardMapping,
        __gm__ int32_t* shardCounts,
        __gm__ int16_t* priorSlots,
        uint32_t requestCount,
        uint32_t rowsPerRequest,
        uint32_t rowWidth,
        uint32_t shardCount,
        uint32_t capacity,
        uint32_t shardCountStride,
        uint32_t shardCountRequestStride)
    {
        requestCount_ = requestCount;
        requestWidth_ = rowsPerRequest * rowWidth;
        shardCount_ = shardCount;
        capacity_ = capacity;
        partWidth_ = requestWidth_ / shardCount_;
        shardCountStride_ = shardCountStride;
        shardCountRequestStride_ = shardCountRequestStride;
        topkIndices_.SetGlobalBuffer(
            topkIndices,
            static_cast<uint64_t>(requestCount_) * requestWidth_);
        shardMapping_.SetGlobalBuffer(
            shardMapping,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * requestWidth_);
        shardCounts_.SetGlobalBuffer(
            shardCounts,
            static_cast<uint64_t>(requestCount_)
                * shardCountRequestStride_);
        priorSlots_.SetGlobalBuffer(
            priorSlots,
            static_cast<uint64_t>(requestCount_) * shardCount_
                * capacity_);

        pipe_.InitBuffer(
            inputBuf_, partWidth_ * sizeof(int32_t));
        pipe_.InitBuffer(
            mappingBuf_, partWidth_ * sizeof(int16_t));
        pipe_.InitBuffer(
            rankFloatBuf_, partWidth_ * sizeof(float));
        pipe_.InitBuffer(
            shardSlotBuf_, capacity_ * sizeof(int16_t));
        pipe_.InitBuffer(
            rankBuf_, partWidth_ * sizeof(int32_t));
        pipe_.InitBuffer(
            accumulatedBuf_, partWidth_ * sizeof(int32_t));
        pipe_.InitBuffer(
            offsetBuf_, partWidth_ * sizeof(int32_t));
        pipe_.InitBuffer(
            gatheredFloatBuf_, partWidth_ * sizeof(float));
        pipe_.InitBuffer(selectedMaskBuf_, partWidth_ / 8);
    }

    __aicore__ inline void Process()
    {
        const uint32_t logicalBlockCount = requestCount_ * shardCount_;
        const uint32_t physicalBlockCount = AscendC::GetBlockNum();
        for (uint32_t block = AscendC::GetBlockIdx();
             block < logicalBlockCount;
             block += physicalBlockCount) {
            ProcessBlock(block);
        }
    }

    __aicore__ inline void ProcessBlock(uint32_t block)
    {
        const uint32_t request = block / shardCount_;
        const uint32_t part = block % shardCount_;
        const uint32_t begin = part * partWidth_;
        const uint64_t requestOffset =
            static_cast<uint64_t>(request) * requestWidth_;
        const uint64_t mappingBase =
            static_cast<uint64_t>(request) * shardCount_
            * requestWidth_;
        const uint64_t requestShardBase =
            static_cast<uint64_t>(request) * shardCount_ * capacity_;

        auto input = inputBuf_.Get<int32_t>();
        auto mappingOrGathered = mappingBuf_.Get<int16_t>();
        auto rankFloatOrCandidate = rankFloatBuf_.Get<float>();
        auto shardSlots = shardSlotBuf_.Get<int16_t>();
        auto ranksOrOutput = rankBuf_.Get<int32_t>();
        auto accumulatedSlots = accumulatedBuf_.Get<int32_t>();
        auto clampedOffsets = offsetBuf_.Get<int32_t>();
        auto gatheredFloat = gatheredFloatBuf_.Get<float>();
        auto selectedMask = selectedMaskBuf_.Get<uint8_t>();

        CopyGlobalToLocalExact(
            input,
            topkIndices_[requestOffset + begin],
            partWidth_);
        Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Duplicate(
            accumulatedSlots,
            static_cast<int32_t>(-1),
            partWidth_);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t shard = 0; shard < shardCount_; ++shard) {
            const uint32_t count = static_cast<uint32_t>(
                ReadGlobalScalarFresh(
                    shardCounts_,
                    static_cast<uint64_t>(request)
                        * shardCountRequestStride_
                    + shard * shardCountStride_));
            if (count == 0) {
                continue;
            }

            CopyGlobalToLocalExact(
                mappingOrGathered,
                shardMapping_[
                    mappingBase
                    + static_cast<uint64_t>(shard) * requestWidth_
                    + begin],
                partWidth_);
            CopyGlobalToLocalExact(
                shardSlots,
                priorSlots_[
                    requestShardBase
                    + static_cast<uint64_t>(shard) * capacity_],
                count);
            Sync<AscendC::HardEvent::MTE2_V>();

            AscendC::Cast(
                rankFloatOrCandidate,
                mappingOrGathered,
                AscendC::RoundMode::CAST_NONE,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                ranksOrOutput,
                rankFloatOrCandidate,
                AscendC::RoundMode::CAST_ROUND,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(
                clampedOffsets,
                ranksOrOutput,
                static_cast<int32_t>(0),
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(
                selectedMask,
                clampedOffsets,
                ranksOrOutput,
                AscendC::CMPMODE::EQ,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(
                clampedOffsets,
                clampedOffsets,
                static_cast<int32_t>(count - 1),
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                clampedOffsets,
                clampedOffsets,
                static_cast<int32_t>(sizeof(int16_t)),
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(
                mappingOrGathered,
                shardSlots,
                clampedOffsets.ReinterpretCast<uint32_t>(),
                static_cast<uint32_t>(0),
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                gatheredFloat,
                mappingOrGathered,
                AscendC::RoundMode::CAST_NONE,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(
                rankFloatOrCandidate.ReinterpretCast<int32_t>(),
                gatheredFloat,
                AscendC::RoundMode::CAST_ROUND,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(
                accumulatedSlots.ReinterpretCast<float>(),
                selectedMask,
                rankFloatOrCandidate,
                accumulatedSlots.ReinterpretCast<float>(),
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                partWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            Sync<AscendC::HardEvent::V_MTE2>();
        }

        AscendC::Maxs(
            clampedOffsets,
            accumulatedSlots,
            static_cast<int32_t>(0),
            partWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(
            selectedMask,
            clampedOffsets,
            accumulatedSlots,
            AscendC::CMPMODE::EQ,
            partWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(
            ranksOrOutput.ReinterpretCast<float>(),
            selectedMask,
            accumulatedSlots.ReinterpretCast<float>(),
            input.ReinterpretCast<float>(),
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            partWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        Sync<AscendC::HardEvent::V_MTE3>();
        CopyLocalToGlobalExact(
            topkIndices_[requestOffset + begin],
            ranksOrOutput,
            partWidth_);
        // Sparse attention may consume top-k immediately after this kernel.
        Sync<AscendC::HardEvent::MTE3_S>();
    }

private:
    AscendC::GlobalTensor<int32_t> topkIndices_;
    AscendC::GlobalTensor<int16_t> shardMapping_;
    AscendC::GlobalTensor<int32_t> shardCounts_;
    AscendC::GlobalTensor<int16_t> priorSlots_;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> mappingBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rankFloatBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shardSlotBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rankBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumulatedBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsetBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatheredFloatBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectedMaskBuf_;
    uint32_t requestCount_ = 0;
    uint32_t requestWidth_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t capacity_ = 0;
    uint32_t partWidth_ = 0;
    uint32_t shardCountStride_ = 0;
    uint32_t shardCountRequestStride_ = 0;
};

extern "C" __global__ __aicore__ void
dsa_resident_sharded_union_kernel(
    __gm__ int32_t* topkIndices,
    __gm__ int32_t* splitBoundary,
    __gm__ int32_t* rowReqIndices,
    __gm__ int32_t* shardPacked,
    __gm__ int16_t* shardMapping,
    __gm__ int32_t* shardCounts,
    __gm__ int32_t* requestStateIndices,
    __gm__ int64_t* requestStateGenerations,
    __gm__ int32_t* stateTokens,
    __gm__ int16_t* stateSlots,
    __gm__ int32_t* stateCounts,
    __gm__ int64_t* stateGenerations,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* shardMissTokens,
    __gm__ int16_t* shardMissPositions,
    __gm__ int16_t* shardEvictableSlots,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t shardCapacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride
#ifdef RESIDENT_DCP_SHARDING
    , uint32_t dcpBits, uint32_t dcpRank
#endif
    )
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentShardedUnionKernel op;
    op.Init(
        topkIndices, splitBoundary, rowReqIndices,
        shardPacked, shardMapping, shardCounts,
        requestStateIndices, requestStateGenerations,
        stateTokens, stateSlots, stateCounts, stateGenerations,
        priorSlots, shardMissTokens, shardMissPositions,
        shardEvictableSlots,
        requestCount, stateRowCount, dummyStateBase,
        rowsPerRequest, rowWidth, shardCount, shardCapacity,
        shardCountStride, shardCountRequestStride, generationStride);
#ifdef RESIDENT_DCP_SHARDING
    op.InitDcp(dcpBits, dcpRank);
#endif
    op.Process();
}

#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
extern "C" __global__ __aicore__ void
dsa_resident_sorted_read_probe_kernel(
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* debugInfo,
    __gm__ int16_t* priorReadback,
    uint32_t requestCount,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedReadProbeKernel op;
    op.Init(
        shardCounts, priorSlots, debugInfo, priorReadback,
        requestCount, shardCount, capacity,
        shardCountStride, shardCountRequestStride);
    op.Process();
}
#endif

extern "C" __global__ __aicore__ void
dsa_resident_sorted_finalize_kernel(
    __gm__ int32_t* shardPacked,
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* shardMissTokens,
    __gm__ int16_t* shardMissPositions,
    __gm__ int16_t* shardEvictableSlots,
    __gm__ int32_t* missTokens,
    __gm__ int32_t* missCounts,
    __gm__ int64_t* targetSlots,
    __gm__ int32_t* requestBlockTable,
    __gm__ int32_t* debugInfo,
    uint32_t requestCount,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t missCountStride,
    uint32_t blockTableWidth,
    uint32_t blockSize,
    uint32_t debugStage)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedFinalizeKernel op;
    op.Init(
        shardPacked, shardCounts, priorSlots,
        shardMissTokens, shardMissPositions, shardEvictableSlots,
        missTokens, missCounts, targetSlots,
        requestBlockTable, debugInfo,
        requestCount, shardCount, capacity,
        shardCountStride, shardCountRequestStride, missCountStride,
        blockTableWidth, blockSize, debugStage);
    op.Process();
}

#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
extern "C" __global__ __aicore__ void
dsa_resident_sorted_update_kernel(
    __gm__ int32_t* topkIndices,
    __gm__ int32_t* shardPacked,
    __gm__ int16_t* shardMapping,
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* requestStateIndices,
    __gm__ int64_t* requestStateGenerations,
    __gm__ int32_t* stateTokens,
    __gm__ int16_t* stateSlots,
    __gm__ int32_t* stateCounts,
    __gm__ int64_t* stateGenerations,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedUpdateKernel op;
    op.Init(
        topkIndices, shardPacked, shardMapping, shardCounts,
        priorSlots,
        requestStateIndices, requestStateGenerations,
        stateTokens, stateSlots, stateCounts, stateGenerations,
        requestCount, stateRowCount,
        dummyStateBase, rowsPerRequest, rowWidth, shardCount,
        capacity, shardCountStride, shardCountRequestStride,
        generationStride);
    op.Process();
}

#else
extern "C" __global__ __aicore__ void
dsa_resident_sorted_membership_update_kernel(
    __gm__ int32_t* topkIndices,
    __gm__ int32_t* shardPacked,
    __gm__ int16_t* shardMapping,
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* requestStateIndices,
    __gm__ int64_t* requestStateGenerations,
    __gm__ int32_t* stateTokens,
    __gm__ int16_t* stateSlots,
    __gm__ int32_t* stateCounts,
    __gm__ int64_t* stateGenerations,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride
#ifdef RESIDENT_DCP_SHARDING
    , uint32_t dcpBits, uint32_t dcpRank,
    __gm__ int32_t* liveOrigins, __gm__ int32_t* selectedCounts
#endif
    )
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedUpdateKernel op;
    op.Init(
        topkIndices, shardPacked, shardMapping, shardCounts,
        priorSlots, requestStateIndices, requestStateGenerations,
        stateTokens, stateSlots, stateCounts, stateGenerations,
        requestCount, stateRowCount, dummyStateBase, rowsPerRequest,
        rowWidth, shardCount, capacity, shardCountStride,
        shardCountRequestStride, generationStride);
#ifdef RESIDENT_DCP_SHARDING
    op.InitDcp(dcpBits, dcpRank, liveOrigins, selectedCounts);
#endif
    op.ProcessMembership();
}
#endif

#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
extern "C" __global__ __aicore__ void
dsa_resident_sorted_state_update_kernel(
    __gm__ int32_t* topkIndices,
    __gm__ int32_t* shardPacked,
    __gm__ int16_t* shardMapping,
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    __gm__ int32_t* requestStateIndices,
    __gm__ int64_t* requestStateGenerations,
    __gm__ int32_t* stateTokens,
    __gm__ int16_t* stateSlots,
    __gm__ int32_t* stateCounts,
    __gm__ int64_t* stateGenerations,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedUpdateKernel op;
    op.Init(
        topkIndices, shardPacked, shardMapping, shardCounts,
        priorSlots,
        requestStateIndices, requestStateGenerations,
        stateTokens, stateSlots, stateCounts, stateGenerations,
        requestCount, stateRowCount,
        dummyStateBase, rowsPerRequest, rowWidth, shardCount,
        capacity, shardCountStride, shardCountRequestStride,
        generationStride);
    op.ProcessStateOnly();
}

extern "C" __global__ __aicore__ void
dsa_resident_sorted_remap_kernel(
    __gm__ int32_t* topkIndices,
    __gm__ int16_t* shardMapping,
    __gm__ int32_t* shardCounts,
    __gm__ int16_t* priorSlots,
    uint32_t requestCount,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DSAResidentSortedRemapKernel op;
    op.Init(
        topkIndices, shardMapping, shardCounts, priorSlots,
        requestCount, rowsPerRequest, rowWidth, shardCount,
        capacity, shardCountStride, shardCountRequestStride);
    op.Process();
}
#endif

}  // namespace

namespace vllm_ascend {

#ifdef RESIDENT_DCP_SHARDING
int64_t resident_prompt_record_width()
{
    return kHeadSlotBias - kFixedGeneration + 1;
}
#endif

namespace {

inline uint32_t ResidentPhysicalBlockCount(
    uint32_t logicalBlockCount,
    uint32_t coreCount)
{
    return logicalBlockCount < coreCount
        ? logicalBlockCount
        : coreCount;
}

}  // namespace

void dsa_resident_sharded_union_impl(
    void* stream,
    void* topkIndices,
    void* splitBoundary,
    void* rowReqIndices,
    void* shardPacked,
    void* shardMapping,
    void* shardCounts,
    void* requestStateIndices,
    void* requestStateGenerations,
    void* stateTokens,
    void* stateSlots,
    void* stateCounts,
    void* stateGenerations,
    void* priorSlots,
    void* shardMissTokens,
    void* shardMissPositions,
    void* shardEvictableSlots,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t shardCapacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride,
    uint32_t coreCount, [[maybe_unused]] uint32_t dcpBits, [[maybe_unused]] uint32_t dcpRank)
{
    const uint32_t logicalBlockCount = requestCount * shardCount;
    dsa_resident_sharded_union_kernel<<<
        ResidentPhysicalBlockCount(logicalBlockCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(topkIndices),
        static_cast<int32_t*>(splitBoundary),
        static_cast<int32_t*>(rowReqIndices),
        static_cast<int32_t*>(shardPacked),
        static_cast<int16_t*>(shardMapping),
        static_cast<int32_t*>(shardCounts),
        static_cast<int32_t*>(requestStateIndices),
        static_cast<int64_t*>(requestStateGenerations),
        static_cast<int32_t*>(stateTokens),
        static_cast<int16_t*>(stateSlots),
        static_cast<int32_t*>(stateCounts),
        static_cast<int64_t*>(stateGenerations),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(shardMissTokens),
        static_cast<int16_t*>(shardMissPositions),
        static_cast<int16_t*>(shardEvictableSlots),
        requestCount, stateRowCount, dummyStateBase, rowsPerRequest,
        rowWidth, shardCount, shardCapacity, shardCountStride,
        shardCountRequestStride, generationStride
#ifdef RESIDENT_DCP_SHARDING
        , dcpBits, dcpRank
#endif
        );
}

void dsa_resident_sorted_plan_impl(
    void* stream,
    void* topkIndices,
    void* shardPacked,
    void* shardMapping,
    void* shardCounts,
    void* requestBlockTable,
    void* requestStateIndices,
    void* requestStateGenerations,
    void* stateTokens,
    void* stateSlots,
    void* stateCounts,
    void* stateGenerations,
    void* priorSlots,
    void* shardMissTokens,
    void* shardMissPositions,
    void* shardEvictableSlots,
    void* missTokens,
    void* missCounts,
    void* targetSlots,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t missCountStride,
    uint32_t generationStride,
    uint32_t blockTableWidth,
    uint32_t blockSize,
    uint32_t coreCount, [[maybe_unused]] uint32_t dcpBits, [[maybe_unused]] uint32_t dcpRank,
    [[maybe_unused]] void* liveOrigins, [[maybe_unused]] void* selectedCounts)
{
    dsa_resident_sorted_finalize_kernel<<<
        ResidentPhysicalBlockCount(requestCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(shardPacked),
        static_cast<int32_t*>(shardCounts),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(shardMissTokens),
        static_cast<int16_t*>(shardMissPositions),
        static_cast<int16_t*>(shardEvictableSlots),
        static_cast<int32_t*>(missTokens),
        static_cast<int32_t*>(missCounts),
        static_cast<int64_t*>(targetSlots),
        static_cast<int32_t*>(requestBlockTable),
        static_cast<int32_t*>(missCounts),
        requestCount, shardCount, capacity, shardCountStride,
        shardCountRequestStride, missCountStride,
        blockTableWidth, blockSize, 0);
#if RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
    const uint32_t logicalBlockCount = requestCount * (shardCount + rowsPerRequest);
    dsa_resident_sorted_membership_update_kernel<<<
#else
    const uint32_t logicalBlockCount = requestCount * shardCount;
    dsa_resident_sorted_update_kernel<<<
#endif
        ResidentPhysicalBlockCount(logicalBlockCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(topkIndices),
        static_cast<int32_t*>(shardPacked),
        static_cast<int16_t*>(shardMapping),
        static_cast<int32_t*>(shardCounts),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(requestStateIndices),
        static_cast<int64_t*>(requestStateGenerations),
        static_cast<int32_t*>(stateTokens),
        static_cast<int16_t*>(stateSlots),
        static_cast<int32_t*>(stateCounts),
        static_cast<int64_t*>(stateGenerations),
        requestCount, stateRowCount, dummyStateBase,
        rowsPerRequest, rowWidth, shardCount, capacity,
        shardCountStride, shardCountRequestStride,
        generationStride
#ifdef RESIDENT_DCP_SHARDING
        , dcpBits, dcpRank, static_cast<int32_t*>(liveOrigins), static_cast<int32_t*>(selectedCounts)
#endif
        );
}

#if !RESIDENT_EXPERIMENT_QUERY_MEMBERSHIP
void dsa_resident_sorted_update_debug_impl(
    void* stream,
    void* topkIndices,
    void* shardPacked,
    void* shardMapping,
    void* shardCounts,
    void* priorSlots,
    void* requestStateIndices,
    void* requestStateGenerations,
    void* stateTokens,
    void* stateSlots,
    void* stateCounts,
    void* stateGenerations,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t generationStride,
    uint32_t coreCount)
{
    const uint32_t logicalBlockCount = requestCount * shardCount;
    dsa_resident_sorted_update_kernel<<<
        ResidentPhysicalBlockCount(logicalBlockCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(topkIndices),
        static_cast<int32_t*>(shardPacked),
        static_cast<int16_t*>(shardMapping),
        static_cast<int32_t*>(shardCounts),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(requestStateIndices),
        static_cast<int64_t*>(requestStateGenerations),
        static_cast<int32_t*>(stateTokens),
        static_cast<int16_t*>(stateSlots),
        static_cast<int32_t*>(stateCounts),
        static_cast<int64_t*>(stateGenerations),
        requestCount, stateRowCount, dummyStateBase,
        rowsPerRequest, rowWidth, shardCount, capacity,
        shardCountStride, shardCountRequestStride,
        generationStride);
}

void dsa_resident_sorted_plan_no_remap_impl(
    void* stream,
    void* topkIndices,
    void* shardPacked,
    void* shardMapping,
    void* shardCounts,
    void* requestBlockTable,
    void* requestStateIndices,
    void* requestStateGenerations,
    void* stateTokens,
    void* stateSlots,
    void* stateCounts,
    void* stateGenerations,
    void* priorSlots,
    void* shardMissTokens,
    void* shardMissPositions,
    void* shardEvictableSlots,
    void* missTokens,
    void* missCounts,
    void* targetSlots,
    uint32_t requestCount,
    uint32_t stateRowCount,
    uint32_t dummyStateBase,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t missCountStride,
    uint32_t generationStride,
    uint32_t blockTableWidth,
    uint32_t blockSize,
    uint32_t coreCount, uint32_t, uint32_t, void*, void*)
{
    dsa_resident_sorted_finalize_kernel<<<
        ResidentPhysicalBlockCount(requestCount, coreCount),
        nullptr, stream>>>(
            static_cast<int32_t*>(shardPacked),
            static_cast<int32_t*>(shardCounts),
            static_cast<int16_t*>(priorSlots),
            static_cast<int32_t*>(shardMissTokens),
            static_cast<int16_t*>(shardMissPositions),
            static_cast<int16_t*>(shardEvictableSlots),
            static_cast<int32_t*>(missTokens),
            static_cast<int32_t*>(missCounts),
            static_cast<int64_t*>(targetSlots),
            static_cast<int32_t*>(requestBlockTable),
            static_cast<int32_t*>(missCounts),
            requestCount, shardCount, capacity, shardCountStride,
            shardCountRequestStride, missCountStride,
            blockTableWidth, blockSize, 0);
    const uint32_t logicalBlockCount = requestCount * shardCount;
    dsa_resident_sorted_state_update_kernel<<<
        ResidentPhysicalBlockCount(logicalBlockCount, coreCount),
        nullptr, stream>>>(
            static_cast<int32_t*>(topkIndices),
            static_cast<int32_t*>(shardPacked),
            static_cast<int16_t*>(shardMapping),
            static_cast<int32_t*>(shardCounts),
            static_cast<int16_t*>(priorSlots),
            static_cast<int32_t*>(requestStateIndices),
            static_cast<int64_t*>(requestStateGenerations),
            static_cast<int32_t*>(stateTokens),
            static_cast<int16_t*>(stateSlots),
            static_cast<int32_t*>(stateCounts),
            static_cast<int64_t*>(stateGenerations),
            requestCount, stateRowCount, dummyStateBase,
            rowsPerRequest, rowWidth, shardCount, capacity,
            shardCountStride, shardCountRequestStride,
            generationStride);
}

void dsa_resident_sorted_remap_impl(
    void* stream,
    void* topkIndices,
    void* shardMapping,
    void* shardCounts,
    void* priorSlots,
    uint32_t requestCount,
    uint32_t rowsPerRequest,
    uint32_t rowWidth,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t coreCount)
{
    const uint32_t logicalBlockCount = requestCount * shardCount;
    dsa_resident_sorted_remap_kernel<<<
        ResidentPhysicalBlockCount(logicalBlockCount, coreCount),
        nullptr, stream>>>(
            static_cast<int32_t*>(topkIndices),
            static_cast<int16_t*>(shardMapping),
            static_cast<int32_t*>(shardCounts),
            static_cast<int16_t*>(priorSlots),
            requestCount, rowsPerRequest, rowWidth, shardCount,
            capacity, shardCountStride, shardCountRequestStride);
}

void dsa_resident_sorted_read_probe_impl(
    void* stream,
    void* shardCounts,
    void* priorSlots,
    void* debugInfo,
    void* priorReadback,
    uint32_t requestCount,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t coreCount)
{
    dsa_resident_sorted_read_probe_kernel<<<
        ResidentPhysicalBlockCount(requestCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(shardCounts),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(debugInfo),
        static_cast<int16_t*>(priorReadback),
        requestCount, shardCount, capacity,
        shardCountStride, shardCountRequestStride);
}

void dsa_resident_sorted_finalize_debug_impl(
    void* stream,
    void* shardPacked,
    void* shardCounts,
    void* priorSlots,
    void* shardMissTokens,
    void* shardMissPositions,
    void* shardEvictableSlots,
    void* missTokens,
    void* missCounts,
    void* targetSlots,
    void* requestBlockTable,
    void* debugInfo,
    uint32_t requestCount,
    uint32_t shardCount,
    uint32_t capacity,
    uint32_t shardCountStride,
    uint32_t shardCountRequestStride,
    uint32_t missCountStride,
    uint32_t blockTableWidth,
    uint32_t blockSize,
    uint32_t debugStage,
    uint32_t coreCount)
{
    // Test-only boundary isolation: launch the exact production finalize
    // kernel without launching the following state-update/remap kernel.
    dsa_resident_sorted_finalize_kernel<<<
        ResidentPhysicalBlockCount(requestCount, coreCount),
        nullptr, stream>>>(
        static_cast<int32_t*>(shardPacked),
        static_cast<int32_t*>(shardCounts),
        static_cast<int16_t*>(priorSlots),
        static_cast<int32_t*>(shardMissTokens),
        static_cast<int16_t*>(shardMissPositions),
        static_cast<int16_t*>(shardEvictableSlots),
        static_cast<int32_t*>(missTokens),
        static_cast<int32_t*>(missCounts),
        static_cast<int64_t*>(targetSlots),
        static_cast<int32_t*>(requestBlockTable),
        static_cast<int32_t*>(debugInfo),
        requestCount, shardCount, capacity, shardCountStride,
        shardCountRequestStride, missCountStride,
        blockTableWidth, blockSize, debugStage);
}

#endif

}  // namespace vllm_ascend
