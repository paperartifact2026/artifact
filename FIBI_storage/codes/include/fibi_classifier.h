// COPIED FROM in-mem/FIBI/codes/include/fibi_classifier.h on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI query classifier — loads frequent_sets.csv + remap_table.csv,
// then routes each query into Group A / B / C.
#ifndef FIBI_CLASSIFIER_H
#define FIBI_CLASSIFIER_H

#include "fibi_types.h"

namespace fibi {

class Classifier {
public:
    void load(const std::string& frequent_sets_csv,
              const std::string& remap_table_csv);

    // Sets `lt` for Group A classification.
    void set_lt(LabelId lt) { _lt = lt; }

    // Classify a single query (input: sorted query labels).
    // Out params: `remapped_label` is set when group == B (the synthetic ID for the query's set
    // if it's multi-label, or the original label if it's a single-label set).
    QueryGroup classify(const std::vector<LabelId>& sorted_labels,
                        LabelId* remapped_label) const;

    // Try to find an LSSG label for a containment query over `sorted_labels`,
    // independent of A/B/C grouping.
    //   - Single label:          returns that label (all original labels live in LSSG)
    //   - Multi-label in remap:  returns the synthetic remap ID
    //   - Multi-label not in remap: returns false (caller should fall back to IL scan)
    bool lookup_lssg_label(const std::vector<LabelId>& sorted_labels,
                           LabelId* out_label) const;

    // True iff {l} was mined as a frequent single by Apriori, i.e. |IL(l)| ≥ lst.
    // Used by the overlap dispatcher to split a query's labels into popular vs rare.
    bool is_popular_label(LabelId l) const { return _frequent_singles.count(l) > 0; }

    // Find the "smallest" popular subset of `sorted_labels` — the subset of size
    // 1..max_depth that is in frequent_sets.csv and has the minimum containment
    // count (rarest). Used as the pivot for containment Group C's cached IL
    // intersection. Returns true iff any popular subset was found.
    bool find_smallest_popular_subset(const std::vector<LabelId>& sorted_labels,
                                      uint32_t max_depth,
                                      std::vector<LabelId>* out_labels) const;

    // Find the rarest popular SUBSET of size >= 2 (size 2 or 3 if max_depth == 3).
    // Optimized using Apriori antimonotonicity:
    //   1. First filter qlabels to only those in _frequent_singles — by
    //      antimonotonicity, any multi-label frequent set is a subset of these.
    //   2. If fewer than 2 popular singles, no multi-label pivot exists → return false.
    //   3. Only scan size-2/3 combinations of popular singles (much fewer candidates).
    // Returns true and sets out_labels iff a size-2 or size-3 popular subset exists.
    bool find_smallest_popular_subset_multi(
            const std::vector<LabelId>& sorted_labels,
            uint32_t max_depth,
            std::vector<LabelId>* out_labels) const;

    bool empty() const { return _frequent_set_lookup.empty(); }

private:
    LabelId _lt = 0;
    // Map: sorted label set → synthetic remapped ID (for multi-label sets)
    std::unordered_map<std::vector<LabelId>, LabelId, VecHash> _multi_label_remap;
    // Map: every label set in frequent_sets.csv → its containment count.
    // The count is used by find_smallest_popular_subset to pick the rarest pivot.
    std::unordered_map<std::vector<LabelId>, uint32_t, VecHash> _frequent_set_lookup;
    // Set of single-label frequent labels (for fast B-as-single-label check)
    std::unordered_set<LabelId> _frequent_singles;
};

}  // namespace fibi

#endif  // FIBI_CLASSIFIER_H
