// FIBI storage: full-vector re-rank from base.fbin on SSD.
//
// `RERANK_R` is now a runtime parameter (passed to rerank_topk and used by
// truncate_to_R / merge_two_topR in the search app). The constant below is a
// compile-time DEFAULT consumed when no `--rerank_r` flag is given.
//
// Each query's
// PQ-ranked candidate list is truncated to its top 40 entries; their full
// float vectors are pread'd from base.fbin via the AlignedReader; exact L2
// is computed; the top K by exact distance are written to the output.
//
// Reuse: this helper is the only place that touches base.fbin SSD. Group A
// (UNG-with-PQ), Group B (LSSG SSD beam search), and Group C (IL pivot path
// with PQ bruteforce) all call it as their final step.

#ifndef FIBI_RERANK_H
#define FIBI_RERANK_H

#include <cstdint>
#include <utility>
#include <vector>

#include "fibi_aligned_reader.h"
#include "fibi_types.h"
#include "fibi_workspace.h"

namespace fibi {

constexpr uint32_t RERANK_R = 40;       // default; override at runtime via --rerank_r / -rr

// Re-rank a list of PQ-ranked candidates by reading their full vectors
// from base.fbin and computing exact L2 distance.
//
//   reader      : an AlignedReader open on base.fbin
//   ctx         : per-thread io_uring context from reader->get_context()
//   query       : float[dim]   query vector
//   dim         : embedding dimension
//   candidates  : up to RERANK_R (node_id, pq_dist) pairs (any order)
//   K           : top-K to return
//   ws          : per-thread SearchWorkspace (rerank scratch + ns counters
//                 compute_ns / rerank_io_ns are updated in place)
//   out_ids     : NodeId[K] — written by the function
//   out_dists   : float[K]  — written by the function (exact L2)
//
// Returns the number of valid results (≤ K).
//
// Behavior:
//   - At most RERANK_R candidates are read; if `candidates.size() > RERANK_R`
//     the caller must have already truncated to the best 40 by PQ distance.
//   - Sentinel ids (UINT32_MAX) are skipped.
//   - The output is sorted ascending by exact L2 distance.
//   - All scratch buffers live in `ws` and are reused across calls.
//   - On any I/O error the function throws (caller's responsibility to catch).
uint32_t rerank_topk(AlignedReader& reader,
                     AlignedReader::Context* ctx,
                     const float* query,
                     uint32_t dim,
                     const std::vector<std::pair<NodeId, float>>& candidates,
                     uint32_t K,
                     SearchWorkspace& ws,
                     NodeId* out_ids,
                     float* out_dists,
                     uint32_t rerank_r = RERANK_R);

}  // namespace fibi

#endif  // FIBI_RERANK_H
