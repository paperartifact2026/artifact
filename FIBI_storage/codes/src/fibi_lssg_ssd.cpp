// FIBI storage: LSSG SSD reader + beam search. Implementation.

#include "fibi_lssg_ssd.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fibi {

namespace {
// Profile-mode helpers. When ws.timers is null all of these short-circuit so
// existing callers (which never set ws.timers) pay only a predictable null
// check. Hot path is unchanged.
using HRC = std::chrono::high_resolution_clock;
inline HRC::time_point hrc_now_if(bool active) {
    return active ? HRC::now() : HRC::time_point{};
}
inline uint64_t ns_since(HRC::time_point t0) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               HRC::now() - t0).count();
}
}  // namespace


namespace {

// Parse `key=value` lines out of meta.txt into a map.
void parse_meta(const std::string& path,
                uint32_t* num_nodes,
                uint32_t* slice_edges,
                uint32_t* medoid,
                uint32_t* dim) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("LssgSsdReader: cannot open " + path);
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        if (key == "num_nodes")        *num_nodes   = (uint32_t)std::stoul(val);
        else if (key == "slice_edges") *slice_edges = (uint32_t)std::stoul(val);
        else if (key == "medoid")      *medoid      = (uint32_t)std::stoul(val);
        else if (key == "dim")         *dim         = (uint32_t)std::stoul(val);
    }
}

// Sort, in place, by ascending pq distance and keep only the top L entries.
inline void truncate_topL(std::vector<std::pair<NodeId, float>>& v, size_t L) {
    if (v.size() <= L) {
        std::sort(v.begin(), v.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        return;
    }
    std::partial_sort(v.begin(), v.begin() + L, v.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
    v.resize(L);
}

}  // namespace

LssgSsdReader::~LssgSsdReader() = default;

void LssgSsdReader::load(const std::string& dir) {
    std::string meta_path        = dir + "/meta.txt";
    std::string node_base_path   = dir + "/node_base.bin";
    std::string subset_ids_path  = dir + "/subset_ids.bin";
    std::string slices_path      = dir + "/slices.bin";

    // ---- meta.txt ----
    parse_meta(meta_path, &_num_nodes, &_slice_edges, &_medoid, &_dim);
    if (_num_nodes == 0)
        throw std::runtime_error("LssgSsdReader: meta.txt missing num_nodes");
    if (_slice_edges == 0 || _slice_edges > SLICE_EDGES_MAX)
        throw std::runtime_error(
            "LssgSsdReader: meta.txt slice_edges (" + std::to_string(_slice_edges) +
            ") out of range [1, " + std::to_string(SLICE_EDGES_MAX) + "]");

    // ---- node_base.bin ----
    {
        std::ifstream f(node_base_path, std::ios::binary);
        if (!f.is_open())
            throw std::runtime_error("LssgSsdReader: cannot open " + node_base_path);
        _node_base.resize(_num_nodes);
        f.read(reinterpret_cast<char*>(_node_base.data()),
               (std::streamsize)_node_base.size() * sizeof(uint64_t));
        if (!f)
            throw std::runtime_error("LssgSsdReader: short read on " + node_base_path);
    }

    // ---- subset_ids.bin ----
    // File layout: [num_nodes + 1 uint64_t offsets] [concatenated u32 ids]
    // Built by fibi_build_lssg_ssd: writes (num_nodes + 1) offsets first, then
    // the flat id array.
    {
        std::ifstream f(subset_ids_path, std::ios::binary);
        if (!f.is_open())
            throw std::runtime_error("LssgSsdReader: cannot open " + subset_ids_path);
        _subset_ids_offset.resize((size_t)_num_nodes + 1);
        f.read(reinterpret_cast<char*>(_subset_ids_offset.data()),
               (std::streamsize)_subset_ids_offset.size() * sizeof(uint64_t));
        if (!f)
            throw std::runtime_error("LssgSsdReader: short read on offsets in " +
                                     subset_ids_path);
        size_t total = (size_t)_subset_ids_offset.back();
        _subset_ids_flat.resize(total);
        f.read(reinterpret_cast<char*>(_subset_ids_flat.data()),
               (std::streamsize)total * sizeof(uint32_t));
        if (!f)
            throw std::runtime_error("LssgSsdReader: short read on ids in " +
                                     subset_ids_path);
    }

    // ---- slices.bin ----
    _slices_reader = std::make_unique<AlignedReader>(slices_path);

    // ---- Per-subset entry-point map ----
    // Try to load medoids.txt (proper per-label medoids from the DiskANN build).
    // Falls back to a single-pass scan over subset_ids_flat (first-seen node)
    // if medoids.txt doesn't exist (old build format).
    std::string medoids_path = dir + "/medoids.txt";
    std::ifstream mf(medoids_path);
    _entry_for_subset.clear();
    if (mf.is_open()) {
        std::string line;
        while (std::getline(mf, line)) {
            auto comma = line.find(',');
            if (comma == std::string::npos) continue;
            LabelId s = (LabelId)std::stoul(line.substr(0, comma));
            NodeId  n = (NodeId)std::stoul(line.substr(comma + 1));
            if (n < _num_nodes) _entry_for_subset[s] = n;
        }
        std::cout << "  LSSG entry-point map: loaded " << _entry_for_subset.size()
                  << " medoids from medoids.txt" << std::endl;
    } else {
        // Fallback: first-seen-node scan.
        _entry_for_subset.reserve(_subset_ids_flat.size() / 16 + 1024);
        for (uint32_t node = 0; node < _num_nodes; node++) {
            uint64_t lo = _subset_ids_offset[node];
            uint64_t hi = _subset_ids_offset[node + 1];
            for (uint64_t i = lo; i < hi; i++) {
                LabelId s = _subset_ids_flat[i];
                _entry_for_subset.try_emplace(s, node);
            }
        }
        std::cout << "  LSSG entry-point map: first-seen scan, unique subsets="
                  << _entry_for_subset.size() << std::endl;
    }
}

NodeId LssgSsdReader::entry_for_subset(LabelId s) const {
    auto it = _entry_for_subset.find(s);
    return (it == _entry_for_subset.end()) ? UINT32_MAX : it->second;
}

int64_t LssgSsdReader::slice_offset(NodeId X, LabelId s) const {
    if (X >= _num_nodes) return -1;
    uint64_t lo = _subset_ids_offset[X];
    uint64_t hi = _subset_ids_offset[X + 1];
    if (lo == hi) return -1;
    // Binary search for s in _subset_ids_flat[lo..hi).
    const uint32_t* base = _subset_ids_flat.data() + lo;
    size_t n = (size_t)(hi - lo);
    size_t l = 0, r = n;
    while (l < r) {
        size_t m = (l + r) >> 1;
        if (base[m] < s)      l = m + 1;
        else if (base[m] > s) r = m;
        else {
            return (int64_t)_node_base[X] + (int64_t)m * (int64_t)(_slice_edges * 4);
        }
    }
    return -1;
}

// ----------------------------------------------------------------------
// Beam search
// ----------------------------------------------------------------------
//
// Caller pre-builds the per-query PQ distance table in `ws.dist_table`.
// All scratch lives in `ws` and is reused across queries on the same thread.

void LssgSsdReader::beam_search(const float* query,
                                const std::vector<LabelId>& query_subsets,
                                const std::vector<NodeId>& entry_points,
                                uint32_t L_search,
                                uint32_t beam_width,
                                const PQVectorStore& pq_store,
                                SearchWorkspace& ws,
                                std::vector<std::pair<NodeId, float>>& topL_out,
                                bool expand_sector) {
    (void)query;  // PQ table is already prepared in ws.dist_table by caller.

    topL_out.clear();
    if (_num_nodes == 0 || query_subsets.empty() || entry_points.empty()) return;

    // ---- 1. Reset reusable scratch (clear keeps capacity) ----
    ws.pool.clear();
    ws.visited.clear();
    if (ws.dists_buf.size() < _slice_edges) ws.dists_buf.assign(_slice_edges, 0.0f);

    const float* dist_table = ws.dist_table.data();

    // ---- 2. Initialize candidate pool with all entry points ----
    // Multi-entry seeding (overlap): the BFS is otherwise trapped in the
    // sub-graph reachable from a single label's medoid. Duplicates and
    // sentinels are skipped.
    {
        auto t = hrc_now_if(ws.timers != nullptr);
        for (NodeId ep : entry_points) {
            if (ep == UINT32_MAX) continue;
            if (!ws.visited.insert(ep).second) continue;  // dedupe
            float d = pq_store.compute_dist_one(dist_table, ep);
            ws.pool.push_back({ep, d, (uint8_t)0});
        }
        if (ws.timers) ws.timers->graph_compute_ns += ns_since(t);
        if (ws.pool.empty()) return;
        // Closest-first ordering for the beam loop's frontier picker.
        std::sort(ws.pool.begin(), ws.pool.end(),
                  [](const SearchWorkspace::PoolEntry& a,
                     const SearchWorkspace::PoolEntry& b) {
                      return a.dist < b.dist;
                  });
        if (ws.pool.size() > L_search) ws.pool.resize(L_search);
    }

    auto pool_insert = [&](NodeId id, float d) {
        auto it = std::lower_bound(
            ws.pool.begin(), ws.pool.end(), d,
            [](const SearchWorkspace::PoolEntry& e, float v) { return e.dist < v; });
        ws.pool.insert(it, SearchWorkspace::PoolEntry{id, d, (uint8_t)0});
        if (ws.pool.size() > L_search) ws.pool.resize(L_search);
    };

    // ---- 3. Ensure aligned scratch for io_uring is large enough ----
    size_t max_reqs_per_step = (size_t)beam_width * query_subsets.size();
    if (max_reqs_per_step == 0) return;
    ensure_sector_scratch(ws.lssg_io_scratch, ws.lssg_io_scratch_bytes,
                          max_reqs_per_step * SECTOR_LEN);
    auto* ctx = _slices_reader->get_context();

    // ---- 4. Beam loop ----
    while (true) {
        // Pick up to beam_width unexpanded candidates from the pool head.
        ws.frontier.clear();
        for (size_t i = 0; i < ws.pool.size() && ws.frontier.size() < beam_width; i++) {
            if (!ws.pool[i].expanded) {
                ws.pool[i].expanded = 1;
                ws.frontier.push_back(ws.pool[i].id);
            }
        }
        if (ws.frontier.empty()) break;

        // Build raw slice requests.
        ws.raw_reqs.clear();
        {
            auto t_csr = hrc_now_if(ws.timers != nullptr);
            for (NodeId X : ws.frontier) {
                for (LabelId s : query_subsets) {
                    int64_t off = slice_offset(X, s);
                    if (off < 0) continue;
                    SearchWorkspace::SliceReq sr;
                    sr.node_id   = X;
                    sr.subset_id = s;
                    sr.slice_off = (uint64_t)off;
                    sr.algn_off  = sector_floor((uint64_t)off);
                    ws.raw_reqs.push_back(sr);
                }
            }
            if (ws.timers) ws.timers->graph_csr_ns += ns_since(t_csr);
        }
        if (ws.raw_reqs.empty()) continue;

        // Sector dedup: sort by algn_off, assign each unique algn_off to one
        // sector slot in `ws.lssg_io_scratch`. Multiple raw_reqs can share a slot.
        std::sort(ws.raw_reqs.begin(), ws.raw_reqs.end(),
                  [](const SearchWorkspace::SliceReq& a,
                     const SearchWorkspace::SliceReq& b) {
                      return a.algn_off < b.algn_off;
                  });

        ws.lssg_io_batch.clear();
        if (ws.req_to_slot.size() < ws.raw_reqs.size())
            ws.req_to_slot.resize(ws.raw_reqs.size());

        size_t cur_slot = 0;
        uint64_t cur_aligned = UINT64_MAX;
        for (size_t i = 0; i < ws.raw_reqs.size(); i++) {
            if (ws.raw_reqs[i].algn_off != cur_aligned) {
                cur_aligned = ws.raw_reqs[i].algn_off;
                cur_slot    = ws.lssg_io_batch.size();
                AlignedReader::Req r;
                r.off = cur_aligned;
                r.len = SECTOR_LEN;
                r.buf = ws.lssg_io_scratch + cur_slot * SECTOR_LEN;
                ws.lssg_io_batch.push_back(r);
            }
            ws.req_to_slot[i] = cur_slot;
        }

        {
            auto t_ssd = hrc_now_if(ws.timers != nullptr);
            _slices_reader->read_batch(ctx, ws.lssg_io_batch);
            if (ws.timers) ws.timers->graph_ssd_ns += ns_since(t_ssd);
        }

        // Helper: process one 16-edge slice (no filter — all neighbors inserted).
        auto process_slice = [&](const char* sector_buf, uint64_t slice_off,
                                 uint64_t algn_off) {
            const uint32_t* nbrs = reinterpret_cast<const uint32_t*>(
                sector_buf + (slice_off - algn_off));
            {
                auto t_c = hrc_now_if(ws.timers != nullptr);
                pq_store.compute_dists(dist_table, nbrs, _slice_edges, ws.dists_buf.data());
                if (ws.timers) ws.timers->graph_compute_ns += ns_since(t_c);
            }
            for (uint32_t k = 0; k < _slice_edges; k++) {
                NodeId nid = nbrs[k];
                if (nid >= _num_nodes) continue;
                if (!ws.visited.insert(nid).second) continue;
                pool_insert(nid, ws.dists_buf[k]);
            }
        };

        // Helper: process one 16-edge slice with overlap filter — check label
        // match BEFORE PQ compute so we skip PQ work for irrelevant neighbors.
        auto process_slice_filtered = [&](const char* sector_buf, uint64_t slice_off,
                                          uint64_t algn_off) {
            const uint32_t* nbrs = reinterpret_cast<const uint32_t*>(
                sector_buf + (slice_off - algn_off));
            uint32_t pass_ids[SLICE_EDGES_MAX];
            uint32_t n_pass = 0;
            {
                auto t_cond = hrc_now_if(ws.timers != nullptr);
                for (uint32_t k = 0; k < _slice_edges; k++) {
                    NodeId nid = nbrs[k];
                    if (nid >= _num_nodes) continue;
                    if (!ws.visited.insert(nid).second) continue;
                    uint64_t nlo = _subset_ids_offset[nid];
                    uint64_t nhi = _subset_ids_offset[nid + 1];
                    bool match = false;
                    for (LabelId qs : query_subsets) {
                        if (std::binary_search(
                                _subset_ids_flat.data() + nlo,
                                _subset_ids_flat.data() + nhi, qs)) {
                            match = true;
                            break;
                        }
                    }
                    if (!match) continue;
                    pass_ids[n_pass++] = nid;
                }
                if (ws.timers) ws.timers->graph_condition_ns += ns_since(t_cond);
            }
            if (n_pass == 0) return;
            {
                auto t_c = hrc_now_if(ws.timers != nullptr);
                pq_store.compute_dists(dist_table, pass_ids, n_pass, ws.dists_buf.data());
                if (ws.timers) ws.timers->graph_compute_ns += ns_since(t_c);
            }
            for (uint32_t j = 0; j < n_pass; j++)
                pool_insert(pass_ids[j], ws.dists_buf[j]);
        };

        // Process each (node, subset) slice and insert its 16 neighbors.
        // When expand_sector is true (overlap), also process all other slices
        // of the same node that sit in the already-read sector — free extra
        // neighbors at zero I/O cost, but filtered by overlap predicate.
        for (size_t i = 0; i < ws.raw_reqs.size(); i++) {
            const auto& sr = ws.raw_reqs[i];
            const char* sector_buf = ws.lssg_io_batch[ws.req_to_slot[i]].buf;
            // Original queried slice: no filter needed (neighbors carry the
            // queried label by LSSG construction).
            process_slice(sector_buf, sr.slice_off, sr.algn_off);

            if (expand_sector) {
                // Find all of node X's slices that fall in [algn_off, algn_off + SECTOR_LEN).
                NodeId X = sr.node_id;
                uint64_t node_start = _node_base[X];
                uint64_t num_subsets_x = _subset_ids_offset[X + 1] - _subset_ids_offset[X];
                uint64_t node_end = node_start + num_subsets_x * (_slice_edges * 4);
                uint64_t sec_lo = sr.algn_off;
                uint64_t sec_hi = sr.algn_off + SECTOR_LEN;
                uint64_t range_lo = (node_start > sec_lo) ? node_start : sec_lo;
                uint64_t range_hi = (node_end < sec_hi) ? node_end : sec_hi;
                // Walk each 64-byte slice in the overlapping range; filter
                // neighbors by overlap predicate (must carry a query label).
                for (uint64_t off = range_lo; off + (_slice_edges * 4) <= range_hi; off += (_slice_edges * 4)) {
                    if (off == sr.slice_off) continue;  // already processed above
                    process_slice_filtered(sector_buf, off, sr.algn_off);
                }
            }
        }
    }

    // ---- 5. Export top-L_search by PQ distance ----
    topL_out.reserve(ws.pool.size());
    for (auto& e : ws.pool)
        topL_out.push_back({e.id, e.dist});
    truncate_topL(topL_out, (size_t)L_search);
}

}  // namespace fibi
