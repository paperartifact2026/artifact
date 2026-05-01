// FIBI storage search profile timers.
//
// One ProfileTimers instance is allocated per query in profile mode. The
// per-thread SearchWorkspace gets its `timers` pointer set to the current
// query's slot before process_one runs, then unset after. All timing inserts
// in the search code are gated by `if (ws.timers) ...` so existing callers
// (which never set the pointer) are unaffected.
//
// Bucketing rules (see also _search_breakdown plan):
//   TOTAL panel (5):  routing | hash_check | graph | scan | others
//                     Sum to total query wall time. `others` includes rerank.
//   GRAPH inner (6):  csr | ssd | compute | condition | rerank | others
//                     Populated when the graph (LSSG) path ran for this query.
//                     `rerank` is the same per-query rerank span as scan_rerank
//                     for queries that used both paths (overlap).
//   SCAN inner (6):   cache | ssd | compute | condition | rerank | others
//                     Populated when the scan (IL bruteforce) path ran.
//                     `scan_ssd_ns` is 0 in v1 (scan is fully RAM until rerank).
//
// Rerank attribution: rerank_topk() runs once per query. Its span is captured
// in `_rerank_span_ns` and copied to graph_rerank_ns and/or scan_rerank_ns
// based on which paths produced the candidates.

#ifndef FIBI_PROFILE_TIMERS_H
#define FIBI_PROFILE_TIMERS_H

#include <cstdint>

namespace fibi {

struct ProfileTimers {
    // ---- TOTAL panel (5 buckets) ----
    uint64_t routing_ns        = 0;   // PQ table prep + classifier dispatch
    uint64_t hash_check_ns     = 0;   // ic_cache lookup/insert (containment Group C)
    uint64_t graph_ns          = 0;   // entry-to-exit of lssg.beam_search()
    uint64_t scan_ns           = 0;   // IL intersect/union/get + pq_bruteforce_topL + post-filter
    uint64_t others_ns         = 0;   // merge, truncate, dispatch glue, rerank

    // ---- GRAPH inner (6 buckets, populated when graph path ran) ----
    uint64_t graph_csr_ns       = 0;  // slice_offset() walks
    uint64_t graph_ssd_ns       = 0;  // _slices_reader->read_batch()
    uint64_t graph_compute_ns   = 0;  // pq compute_dists/compute_dist_one
    uint64_t graph_condition_ns = 0;  // process_slice_filtered binary_search
    uint64_t graph_rerank_ns    = 0;  // rerank_topk() span, when graph produced candidates
    uint64_t graph_others_ns    = 0;  // graph_ns - sum(other graph buckets)

    // ---- SCAN inner (7 buckets, populated when scan path ran) ----
    uint64_t scan_cache_ns      = 0;  // ic_cache lookup/insert (mirror of hash_check_ns)
    uint64_t scan_ssd_ns        = 0;  // 0 in v1 (scan is fully RAM until rerank)
    uint64_t scan_compute_ns    = 0;  // pq_bruteforce_topL distance compute
    uint64_t scan_condition_ns  = 0;  // std::includes() post-filter (Group C)
    uint64_t scan_rerank_ns     = 0;  // rerank_topk() span, when scan produced candidates
    uint64_t scan_cache_miss_ns = 0;  // cold IL intersect+emplace on IC-cache miss (containment Group C)
    uint64_t scan_others_ns     = 0;  // IL intersect/union/get for non-cache paths (overlap rare, legacy fallback)

    // ---- Internal: per-query rerank span (single chrono pair around the
    // rerank_topk call). Copied into graph_rerank_ns/scan_rerank_ns by
    // process_one based on which path(s) ran. Not exported to CSV. ----
    uint64_t _rerank_span_ns   = 0;

    // ---- Per-query total (set at end of process_one). ----
    uint64_t total_ns          = 0;

    inline void reset() { *this = ProfileTimers{}; }
};

}  // namespace fibi

#endif  // FIBI_PROFILE_TIMERS_H
