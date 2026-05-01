// COPIED FROM in-mem/FIBI/codes/include/fibi_il_scan.h on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI inverted-list scan for Group C queries.
// Builds per-label posting lists, supports intersection-based brute-force k-NN.
#ifndef FIBI_IL_SCAN_H
#define FIBI_IL_SCAN_H

#include "fibi_types.h"

namespace fibi {

// Build per-label inverted lists from a base label file.
// Output: inverted_lists.bin laid out as
//   [num_labels: uint32]
//   for each label l in [0, num_labels]:
//     [count: uint32][node_ids: uint32 * count]    (sorted ascending)
// Labels with zero matching nodes still get a [0] entry to keep indexing simple.
void build_inverted_lists(const std::string& base_label_file,
                          LabelId max_label,
                          const std::string& output_path);

// In-memory inverted-list store (loaded once at search start).
class InvertedListStore {
public:
    void load(const std::string& path);

    // Sorted list of node IDs containing label l.
    const std::vector<NodeId>& get(LabelId l) const;

    // Intersect the inverted lists for the given labels (sorted ascending).
    std::vector<NodeId> intersect(const std::vector<LabelId>& labels) const;

    // Union of the inverted lists for the given labels (sorted, deduped ascending).
    // Used by the overlap scenario for the rare-label (IL-scan) side of the dispatch.
    std::vector<NodeId> union_of(const std::vector<LabelId>& labels) const;

    LabelId max_label() const { return _max_label; }

    // Approximate RAM usage of all inverted lists.
    size_t ram_bytes() const {
        size_t b = 0;
        for (auto& v : _lists) b += v.capacity() * sizeof(NodeId);
        return b;
    }

private:
    LabelId _max_label = 0;
    std::vector<std::vector<NodeId>> _lists;  // _lists[l]
    std::vector<NodeId> _empty;
};

// Brute-force k-NN over a list of candidate node IDs (already containment-valid).
//   query        — float[dim]
//   base_data    — float[num_points * dim] (loaded once into memory)
//   dim          — vector dimension
//   K            — top-K
//   out_ids      — uint32_t[K]
//   out_dists    — float[K]
// Returns the number of valid results.
uint32_t bruteforce_topk(const float* query,
                         const float* base_data,
                         uint32_t dim,
                         const std::vector<NodeId>& candidates,
                         uint32_t K,
                         NodeId* out_ids,
                         float* out_dists);

}  // namespace fibi

#endif  // FIBI_IL_SCAN_H
