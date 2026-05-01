// COPIED FROM in-mem/FIBI/codes/include/fibi_types.h on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI common types
#ifndef FIBI_TYPES_H
#define FIBI_TYPES_H

#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace fibi {

using NodeId = uint32_t;
using LabelId = uint32_t;

// A frequent label set with its containment count
struct FrequentSet {
    std::vector<LabelId> labels;  // sorted
    uint32_t count;
};

// Hash functor for sorted label vectors (so we can use them as map keys)
struct VecHash {
    size_t operator()(const std::vector<LabelId>& v) const {
        size_t seed = v.size();
        for (auto x : v) seed ^= (x * 2654435761ULL) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

enum class QueryGroup : uint8_t {
    A = 0,  // all labels <= lt → UNG (or LSSG fallback)
    B = 1,  // label set is in frequent_sets → LSSG
    C = 2,  // otherwise → IL scan
};

}  // namespace fibi

#endif  // FIBI_TYPES_H
