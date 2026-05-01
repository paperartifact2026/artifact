// FIBI: expand base labels with synthetic IDs for popular multi-label sets.
// Reads frequent_sets.csv (from Apriori) and base labels; writes:
//   - expanded_labels.txt — original labels + synthetic IDs per node
//   - remap_table.csv     — multi-label set → synthetic ID
#ifndef FIBI_LABEL_EXPAND_H
#define FIBI_LABEL_EXPAND_H

#include "fibi_types.h"

namespace fibi {

struct LabelExpandParams {
    std::string base_label_file;
    std::string frequent_sets_csv;
    std::string output_label_file;   // expanded_labels.txt
    std::string output_remap_csv;    // remap_table.csv
    LabelId num_labels = 0;          // max original label ID (synthetic IDs start at num_labels+1)
    uint32_t max_depth = 3;
    uint32_t num_threads = 1;
};

void run_label_expand(const LabelExpandParams& params);

}  // namespace fibi

#endif  // FIBI_LABEL_EXPAND_H
