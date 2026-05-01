// FIBI storage: full-vector re-rank from base.fbin on SSD. Implementation.
//
// One io_uring batched read per query: read RERANK_R sectors covering the
// candidate vectors, compute exact L2, return top K sorted by distance.
//
// base.fbin layout:
//   [0]   uint32 num_points
//   [4]   uint32 dim
//   [8..] num_points × dim × 4 bytes (float32)
//
// Vector i lives at byte offset 8 + i * dim * 4 in base.fbin. We round down
// to a 4 KB sector boundary, read up to two sectors (one is enough when
// `dim*4 + (offset & 4095) <= 4096`), and copy out the vector for L2.

#include "fibi_rerank.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "fibi_aligned_reader.h"
#include "fibi_workspace.h"

namespace fibi {

namespace {
constexpr size_t BASE_FBIN_HEADER_BYTES = 8;     // [npts:u32][dim:u32]
}

uint32_t rerank_topk(AlignedReader& reader,
                     AlignedReader::Context* ctx,
                     const float* query,
                     uint32_t dim,
                     const std::vector<std::pair<NodeId, float>>& candidates,
                     uint32_t K,
                     SearchWorkspace& ws,
                     NodeId* out_ids,
                     float* out_dists,
                     uint32_t rerank_r) {
    // Default-fill outputs so the caller never sees stale entries.
    auto fill_empty_tail = [&](uint32_t from) {
        for (uint32_t i = from; i < K; i++) {
            out_ids[i]   = UINT32_MAX;
            out_dists[i] = std::numeric_limits<float>::max();
        }
    };

    const size_t R = std::min<size_t>(candidates.size(), (size_t)rerank_r);
    if (R == 0) {
        fill_empty_tail(0);
        return 0;
    }

    // Per-vector byte length, and the worst-case sector count for one vector.
    const size_t vec_bytes = (size_t)dim * sizeof(float);
    const size_t sectors_per_vec = (vec_bytes + 2 * SECTOR_LEN - 1) / SECTOR_LEN;
    const size_t scratch_bytes_per_req = sectors_per_vec * SECTOR_LEN;

    ensure_sector_scratch(ws.rerank_io_scratch, ws.rerank_io_scratch_bytes,
                          scratch_bytes_per_req * R);

    // Build the read requests using the per-thread scratch in `ws`.
    ws.rerank_reqs.clear();
    ws.rerank_in_sector_offset.clear();
    ws.rerank_slot_idx.clear();

    size_t valid = 0;
    for (size_t i = 0; i < R; i++) {
        NodeId id = candidates[i].first;
        if (id == UINT32_MAX) continue;
        uint64_t byte_off = BASE_FBIN_HEADER_BYTES + (uint64_t)id * vec_bytes;
        uint64_t algn_off = sector_floor(byte_off);
        uint64_t algn_end = sector_ceil(byte_off + vec_bytes);
        size_t   read_len = (size_t)(algn_end - algn_off);
        if (read_len > scratch_bytes_per_req) read_len = scratch_bytes_per_req;
        AlignedReader::Req r;
        r.off = algn_off;
        r.len = read_len;
        r.buf = ws.rerank_io_scratch + valid * scratch_bytes_per_req;
        ws.rerank_in_sector_offset.push_back(byte_off - algn_off);
        ws.rerank_slot_idx.push_back(i);
        ws.rerank_reqs.push_back(r);
        valid++;
    }

    if (valid == 0) {
        fill_empty_tail(0);
        return 0;
    }

    reader.read_batch(ctx, ws.rerank_reqs);

    // Compute exact L2 for each fetched vector.
    ws.rerank_exact.clear();
    for (size_t r = 0; r < valid; r++) {
        const char*  buf = ws.rerank_reqs[r].buf;
        const float* v   = reinterpret_cast<const float*>(
            buf + ws.rerank_in_sector_offset[r]);
        float d = 0.0f;
        for (uint32_t k = 0; k < dim; k++) {
            float diff = query[k] - v[k];
            d += diff * diff;
        }
        ws.rerank_exact.push_back({d, candidates[ws.rerank_slot_idx[r]].first});
    }

    std::sort(ws.rerank_exact.begin(), ws.rerank_exact.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint32_t out_count = (uint32_t)std::min<size_t>(ws.rerank_exact.size(), (size_t)K);
    for (uint32_t i = 0; i < out_count; i++) {
        out_ids[i]   = ws.rerank_exact[i].second;
        out_dists[i] = ws.rerank_exact[i].first;
    }
    fill_empty_tail(out_count);

    return out_count;
}

}  // namespace fibi
