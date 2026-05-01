// FIBI Apriori frequent label set mining
// Mines ALL frequent label sets (no `lt` filter — different from the original profile_split.cpp).
#ifndef FIBI_APRIORI_H
#define FIBI_APRIORI_H

#include "fibi_types.h"

namespace fibi {

struct AprioriParams {
    std::string label_file;
    std::string output_dir;
    LabelId num_labels = 0;
    uint32_t lst = 0;        // support threshold (min containment count)
    uint32_t max_depth = 3;
    uint32_t num_threads = 1;
};

// Run Apriori mining and write outputs to params.output_dir:
//   - frequent_sets.csv (level, label_set, containment_count)
//   - group1_summary.csv
//   - full_il_stats.csv
//   - overall_stats.csv
void run_apriori(const AprioriParams& params);

}  // namespace fibi

#endif  // FIBI_APRIORI_H
