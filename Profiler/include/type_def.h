#pragma once

#include <vector>
#include <set>
#include <map>
#include <cstdint>

namespace FIBI {

    // Basic type definitions
    using IdxType = uint32_t;
    using LabelType = uint16_t;  // 10-bit label type (max 1024 labels)
    using ConcatLabelType = uint64_t;  // For concatenated labels

    // Constant for label mask (10 bits = 0x3FF = 1023)
    constexpr LabelType LABEL_MASK = 0x3FF;
    constexpr int MAX_LABELS = 1020;

    // Error sentinel value for invalid node IDs
    constexpr int32_t ERROR = -1;

    // Minimum number of points required to build a graph index
    // Smaller datasets can cause infinite loops in the Vamana graph construction
    constexpr int GRAPH_BUILD_TRESH = 1000;
    constexpr int BF_SMALL_BATCH_SIZE = 16;
    constexpr int BF_LARGE_BATCH_SIZE = 64;

    // Collection types
    using LabelSet = std::set<LabelType>;
    using AtomMap = std::map<LabelType, std::set<IdxType>>;
    using FastAtomMap = std::map<ConcatLabelType, std::vector<IdxType>>;

    // Data type enumeration
    enum class DataType {
        FLOAT,
        INT8,
        UINT8
    };

    // Timing breakdown structure for search operations
    struct SearchTimingBreakdown {
        double io_time_ms = 0.0;           // I/O time in milliseconds
        double computation_time_ms = 0.0;  // Computation time in milliseconds
    };

    // Structure to hold label file metadata from header
    struct FilterMetadata {
        IdxType num_nodes;
        IdxType num_fields;
        IdxType num_categorical_fields;
        std::vector<IdxType> num_labels_per_field;
        
        // Range field information
        struct RangeFieldInfo {
            int field_idx;
            float min_val;
            float max_val;
            float bucket_size;
            int num_buckets;
            int label_offset;
        };
        std::vector<RangeFieldInfo> range_fields;

        FilterMetadata() : num_nodes(0), num_fields(0), num_categorical_fields(0) {}
    };

    struct item {
        uint32_t id;
        float dist;
    };

    // Structure to hold refine information for each ConcatLabel
    struct RefineConcatLabelInfo {
        std::vector<LabelType> field_labels;     // Labels from each field
        std::vector<IdxType> node_ids;           // Node IDs with this label combination
        // Metadata
        uint32_t entry_point;                    // Entry point for this concat label
        uint32_t start_sector = 0;               // Sector ID for disk layout
        uint32_t end_sector = 0;                 // End sector ID for disk layout
        uint32_t num_node = 0;                   // Number of nodes (node_ids.size())
    };

} // namespace FIBI
