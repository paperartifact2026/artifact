// FIBI storage: LSSG SSD reader + beam search.
//
// On-disk format:
//   lssg/
//     meta.txt        # human-readable: num_nodes, slice_edges, medoid, dim
//     node_base.bin   # uint64_t[num_nodes]   ← in-RAM at search time
//     subset_ids.bin  # concatenated u32 lists, sorted within each node ← in-RAM
//     slices.bin      # 16-edge slices, packed by node, on SSD
//
// In-RAM index per node:
//   struct PerNode { uint64_t base; const uint32_t* subset_ids; uint32_t num_subsets; };
//
// Search-time API:
//   - slice_offset(X, s) → int64_t (or -1 if X doesn't have subset s)
//   - lssg_beam_search(...) → top-L_search PQ-ranked candidates
//
// Beam search builds io_uring batches from per-(node, subset) slice requests
// (NOT per-(node) record reads). Each request resolves to exactly one 4 KB
// sector. Sector dedup is applied at request-build time so multiple slices
// in the same sector trigger only one disk read.

#ifndef FIBI_LSSG_SSD_H
#define FIBI_LSSG_SSD_H

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "fibi_aligned_reader.h"
#include "fibi_pq_store.h"
#include "fibi_types.h"
#include "fibi_workspace.h"

namespace fibi {

// Maximum edges per slice (compile-time, for stack buffer sizing).
// The actual value is read from meta.txt at load time via slice_edges().
constexpr uint32_t SLICE_EDGES_MAX = 16;

class LssgSsdReader {
public:
    LssgSsdReader() = default;
    ~LssgSsdReader();

    LssgSsdReader(const LssgSsdReader&) = delete;
    LssgSsdReader& operator=(const LssgSsdReader&) = delete;

    // Load meta.txt + node_base.bin + subset_ids.bin into RAM and open
    // slices.bin via an AlignedReader. `dir` is the lssg/ directory.
    void load(const std::string& dir);

    uint32_t num_nodes()   const { return _num_nodes; }
    uint32_t medoid()      const { return _medoid; }
    uint32_t slice_edges() const { return _slice_edges; }
    size_t   slice_bytes() const { return (size_t)_slice_edges * sizeof(uint32_t); }

    // Look up the byte offset of node X's slice for subset s in slices.bin,
    // or -1 if node X doesn't carry subset s. O(log num_subsets) binary search.
    int64_t slice_offset(NodeId X, LabelId s) const;

    // Per-subset entry point: returns the medoid node for subset `s` (loaded
    // from medoids.txt at load time), or the first node seen carrying `s` as
    // fallback. Returns UINT32_MAX if `s` has no slices in the LSSG.
    NodeId entry_for_subset(LabelId s) const;

    // Approximate RAM usage of all in-memory LSSG index data (node_base,
    // subset_ids, entry-point map). Does NOT include slices.bin (on SSD).
    size_t ram_bytes() const {
        size_t b = _node_base.size() * sizeof(uint64_t);
        b += _subset_ids_flat.size() * sizeof(uint32_t);
        b += _subset_ids_offset.size() * sizeof(uint64_t);
        b += _entry_for_subset.size() * (sizeof(LabelId) + sizeof(NodeId) + 16); // approx bucket overhead
        return b;
    }

    // Beam search. The frontier expansion uses slices for subsets in
    // `query_subsets` (the labels or remap IDs the query asks for).
    //
    // `entry_points` may contain one or more seed nodes. For containment
    // (single synthetic remap ID) pass a one-element vector. For overlap pass
    // every popular label's medoid so the BFS starts simultaneously in each
    // label's region — without this, multi-label overlap queries can only
    // reach the first label's neighborhood and recall is severely bounded.
    // Duplicate entries are deduped via ws.visited; UINT32_MAX entries are
    // ignored.
    //
    // When `expand_sector` is true (overlap scenario), the search also
    // processes all OTHER slices of the same node that happen to sit in the
    // same 4 KB sector as the queried slice — at zero extra I/O cost. This
    // recovers cross-label neighbor paths needed for overlap (OR) semantics.
    //
    // Returns the top `L_search` (or fewer) candidates ranked by PQ distance.
    void beam_search(const float* query,
                     const std::vector<LabelId>& query_subsets,
                     const std::vector<NodeId>& entry_points,
                     uint32_t L_search,
                     uint32_t beam_width,
                     const PQVectorStore& pq_store,
                     SearchWorkspace& ws,
                     std::vector<std::pair<NodeId, float>>& topL_out,
                     bool expand_sector = false);

private:
    // ---- On-disk artifacts (loaded into RAM) ----
    uint32_t _num_nodes = 0;
    uint32_t _medoid    = 0;
    uint32_t _slice_edges = SLICE_EDGES_MAX;
    uint32_t _dim       = 0;               // for sanity logging only

    std::vector<uint64_t> _node_base;       // [num_nodes]
    std::vector<uint32_t> _subset_ids_flat; // concatenated, sorted within each node
    std::vector<uint64_t> _subset_ids_offset; // [num_nodes + 1]

    // subset_id → first node id seen carrying that subset, built at load time.
    std::unordered_map<LabelId, NodeId> _entry_for_subset;

    // ---- SSD reader ----
    std::unique_ptr<AlignedReader> _slices_reader;
};

}  // namespace fibi

#endif  // FIBI_LSSG_SSD_H
