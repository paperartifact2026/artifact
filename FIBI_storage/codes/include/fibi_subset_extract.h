// COPIED FROM in-mem/FIBI/codes/include/fibi_subset_extract.h on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI: extract the lt-bounded subset for the UNG popular graph.
// Writes ONLY a labels file and an id_mapping.bin (no duplicate base.fbin).
#ifndef FIBI_SUBSET_EXTRACT_H
#define FIBI_SUBSET_EXTRACT_H

#include "fibi_types.h"

namespace fibi {

struct SubsetExtractParams {
    std::string base_label_file;
    std::string output_dir;     // writes ung_subset_labels.txt + id_mapping.bin
    LabelId lt = 0;
};

// Returns the number of nodes kept (subset_count).
uint32_t extract_lt_bounded_subset(const SubsetExtractParams& params);

// Helper to load id_mapping.bin: returns the (subset_idx → original_idx) array.
std::vector<NodeId> load_id_mapping(const std::string& path);

}  // namespace fibi

#endif  // FIBI_SUBSET_EXTRACT_H
