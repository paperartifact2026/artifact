// COPIED FROM in-mem/FIBI/codes/src/fibi_classifier.cpp on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI query classifier implementation.
#include "fibi_classifier.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>

namespace fibi {

void Classifier::load(const std::string& frequent_sets_csv,
                      const std::string& remap_table_csv) {
    // ---- Load frequent_sets.csv ----
    // Format written by fibi_apriori: "level,\"l1;l2;...\",count"
    //   - labels are in the quoted middle field, separated by ';'
    //   - containment count is the unquoted field right after the closing quote
    {
        std::ifstream f(frequent_sets_csv);
        if (!f.is_open())
            throw std::runtime_error("Cannot open " + frequent_sets_csv);
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line)) {
            auto fq = line.find('"');
            auto lq = line.rfind('"');
            if (fq == std::string::npos || lq == std::string::npos || lq <= fq) continue;
            std::string label_str = line.substr(fq + 1, lq - fq - 1);
            // Parse the count field: everything after the closing quote and the
            // following comma.
            uint32_t count = 0;
            if (lq + 2 < line.size())
                count = (uint32_t)std::stoul(line.substr(lq + 2));

            std::vector<LabelId> labels;
            std::stringstream ss(label_str);
            std::string tok;
            while (std::getline(ss, tok, ';'))
                labels.push_back(std::stoul(tok));
            std::sort(labels.begin(), labels.end());

            if (labels.size() == 1)
                _frequent_singles.insert(labels[0]);
            _frequent_set_lookup[labels] = count;
        }
    }

    // ---- Load remap_table.csv: multi-label set → synthetic ID ----
    {
        std::ifstream f(remap_table_csv);
        if (!f.is_open())
            throw std::runtime_error("Cannot open " + remap_table_csv);
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line)) {
            auto comma = line.rfind(',');
            if (comma == std::string::npos) continue;
            std::string label_str = line.substr(0, comma);
            LabelId rid = std::stoul(line.substr(comma + 1));
            std::vector<LabelId> labels;
            std::stringstream ss(label_str);
            std::string tok;
            while (std::getline(ss, tok, ';'))
                labels.push_back(std::stoul(tok));
            std::sort(labels.begin(), labels.end());
            _multi_label_remap[labels] = rid;
        }
    }

    std::cout << "Classifier loaded: " << _frequent_set_lookup.size() << " frequent sets ("
              << _frequent_singles.size() << " singles, "
              << _multi_label_remap.size() << " multi-label remaps)" << std::endl;
}

QueryGroup Classifier::classify(const std::vector<LabelId>& sorted_labels,
                                LabelId* remapped_label) const {
    // Group A: every label ≤ lt
    bool all_small = true;
    for (auto l : sorted_labels) {
        if (l > _lt) { all_small = false; break; }
    }
    if (all_small) {
        // Set remapped to the largest label (or anything; UNG handles directly)
        if (remapped_label && !sorted_labels.empty())
            *remapped_label = sorted_labels[0];
        return QueryGroup::A;
    }

    // Group B: query label set is in frequent_sets.csv
    if (_frequent_set_lookup.count(sorted_labels)) {
        if (sorted_labels.size() == 1) {
            if (remapped_label) *remapped_label = sorted_labels[0];
        } else {
            auto it = _multi_label_remap.find(sorted_labels);
            if (it != _multi_label_remap.end()) {
                if (remapped_label) *remapped_label = it->second;
            } else {
                // Frequent but not in remap (single-label edge case is handled above)
                if (remapped_label) *remapped_label = sorted_labels[0];
            }
        }
        return QueryGroup::B;
    }

    return QueryGroup::C;
}

bool Classifier::find_smallest_popular_subset(
        const std::vector<LabelId>& sorted_labels,
        uint32_t max_depth,
        std::vector<LabelId>* out_labels) const {
    if (!out_labels || sorted_labels.empty()) return false;
    uint32_t n = (uint32_t)sorted_labels.size();
    uint32_t best_count = UINT32_MAX;
    bool found = false;
    std::vector<LabelId> sub;

    // Size 1
    if (max_depth >= 1) {
        for (uint32_t i = 0; i < n; i++) {
            sub = {sorted_labels[i]};
            auto it = _frequent_set_lookup.find(sub);
            if (it != _frequent_set_lookup.end() && it->second < best_count) {
                best_count = it->second;
                *out_labels = sub;
                found = true;
            }
        }
    }
    // Size 2
    if (max_depth >= 2) {
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i + 1; j < n; j++) {
                sub = {sorted_labels[i], sorted_labels[j]};
                auto it = _frequent_set_lookup.find(sub);
                if (it != _frequent_set_lookup.end() && it->second < best_count) {
                    best_count = it->second;
                    *out_labels = sub;
                    found = true;
                }
            }
        }
    }
    // Size 3
    if (max_depth >= 3) {
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i + 1; j < n; j++) {
                for (uint32_t k = j + 1; k < n; k++) {
                    sub = {sorted_labels[i], sorted_labels[j], sorted_labels[k]};
                    auto it = _frequent_set_lookup.find(sub);
                    if (it != _frequent_set_lookup.end() && it->second < best_count) {
                        best_count = it->second;
                        *out_labels = sub;
                        found = true;
                    }
                }
            }
        }
    }
    return found;
}

bool Classifier::find_smallest_popular_subset_multi(
        const std::vector<LabelId>& sorted_labels,
        uint32_t max_depth,
        std::vector<LabelId>* out_labels) const {
    if (!out_labels || sorted_labels.size() < 2 || max_depth < 2) return false;

    // ---- Apriori antimonotonicity pre-filter ----
    // Any frequent set of size >= 2 is a subset of the popular singles in Q,
    // because if {l1, l2} is frequent, then {l1} and {l2} must be frequent too.
    std::vector<LabelId> popular;
    popular.reserve(sorted_labels.size());
    for (auto l : sorted_labels)
        if (_frequent_singles.count(l)) popular.push_back(l);
    if (popular.size() < 2) return false;

    uint32_t n = (uint32_t)popular.size();
    uint32_t best_count = UINT32_MAX;
    bool found = false;
    std::vector<LabelId> sub;

    // Size 2 combinations of popular singles
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = i + 1; j < n; j++) {
            sub = {popular[i], popular[j]};
            auto it = _frequent_set_lookup.find(sub);
            if (it != _frequent_set_lookup.end() && it->second < best_count) {
                best_count = it->second;
                *out_labels = sub;
                found = true;
            }
        }
    }
    // Size 3 combinations of popular singles
    if (max_depth >= 3 && n >= 3) {
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i + 1; j < n; j++) {
                for (uint32_t k = j + 1; k < n; k++) {
                    sub = {popular[i], popular[j], popular[k]};
                    auto it = _frequent_set_lookup.find(sub);
                    if (it != _frequent_set_lookup.end() && it->second < best_count) {
                        best_count = it->second;
                        *out_labels = sub;
                        found = true;
                    }
                }
            }
        }
    }
    return found;
}

bool Classifier::lookup_lssg_label(const std::vector<LabelId>& sorted_labels,
                                   LabelId* out_label) const {
    if (sorted_labels.empty() || !out_label) return false;
    // Single-label queries: every original label lives in LSSG, so we can
    // always use the label itself as the filter (exact containment for size 1).
    if (sorted_labels.size() == 1) {
        *out_label = sorted_labels[0];
        return true;
    }
    // Multi-label queries: LSSG can only filter exactly for sets that got a
    // synthetic remap ID during the expansion step.
    auto it = _multi_label_remap.find(sorted_labels);
    if (it != _multi_label_remap.end()) {
        *out_label = it->second;
        return true;
    }
    return false;
}

}  // namespace fibi
