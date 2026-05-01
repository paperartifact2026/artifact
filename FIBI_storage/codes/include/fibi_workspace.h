// FIBI storage: per-thread search scratch.
//
// One SearchWorkspace per OMP thread, allocated once at the start of search
// and reused across every query on that thread. Holds all PQ/LSSG/rerank
// scratch buffers so the hot path never mallocs.

#ifndef FIBI_WORKSPACE_H
#define FIBI_WORKSPACE_H

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fibi_aligned_reader.h"
#include "fibi_profile_timers.h"
#include "fibi_types.h"
#include <unordered_set>

namespace fibi {

struct SearchWorkspace {
    // Profile-mode timers. nullptr in regular search (default); points to a
    // per-query slot in profile mode. All timing inserts in the search code
    // are gated by `if (ws.timers) ...` so this field is invisible to
    // existing callers.
    ProfileTimers* timers = nullptr;

    // ---- PQ distance lookup table (n_chunks * 256 floats) ----
    std::vector<float> dist_table;

    // ---- LSSG beam search ----
    struct PoolEntry {
        NodeId  id;
        float   dist;
        uint8_t expanded;
    };
    std::vector<PoolEntry>     pool;
    std::unordered_set<NodeId> visited;
    std::vector<NodeId>        frontier;
    std::vector<float>         dists_buf;

    struct SliceReq {
        uint32_t node_id;
        uint32_t subset_id;
        uint64_t slice_off;
        uint64_t algn_off;
    };
    std::vector<SliceReq>           raw_reqs;
    std::vector<size_t>             req_to_slot;
    std::vector<AlignedReader::Req> lssg_io_batch;

    char*  lssg_io_scratch       = nullptr;
    size_t lssg_io_scratch_bytes = 0;

    // ---- Rerank ----
    std::vector<AlignedReader::Req>       rerank_reqs;
    std::vector<uint64_t>                 rerank_in_sector_offset;
    std::vector<size_t>                   rerank_slot_idx;
    std::vector<std::pair<float, NodeId>> rerank_exact;

    char*  rerank_io_scratch       = nullptr;
    size_t rerank_io_scratch_bytes = 0;

    SearchWorkspace() = default;
    SearchWorkspace(const SearchWorkspace&) = delete;
    SearchWorkspace& operator=(const SearchWorkspace&) = delete;
    SearchWorkspace(SearchWorkspace&&) = default;
    SearchWorkspace& operator=(SearchWorkspace&&) = default;

    ~SearchWorkspace() {
        if (lssg_io_scratch)   std::free(lssg_io_scratch);
        if (rerank_io_scratch) std::free(rerank_io_scratch);
    }
};

// Grow a sector-aligned scratch buffer in place if it's smaller than `needed`.
inline void ensure_sector_scratch(char*& buf, size_t& cap, size_t needed) {
    if (cap >= needed) return;
    if (buf) {
        std::free(buf);
        buf = nullptr;
        cap = 0;
    }
    size_t rounded = (needed + SECTOR_LEN - 1) & ~(SECTOR_LEN - 1);
    void* p = nullptr;
    if (posix_memalign(&p, SECTOR_LEN, rounded) != 0)
        throw std::runtime_error("ensure_sector_scratch: posix_memalign failed");
    buf = reinterpret_cast<char*>(p);
    cap = rounded;
}

}  // namespace fibi

#endif  // FIBI_WORKSPACE_H
