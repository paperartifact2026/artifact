// lssg_size_predictor — predict exact LSSG SSD size for varying lst thresholds.
//
// Reads the base label file and frequent_sets.csv. For each candidate lst,
// filters to multi-label sets with count >= lst, then simulates the expansion
// (same logic as fibi_expand_labels) counting assignments without writing files.
//
// Usage:
//   lssg_size_predictor --base_labels <path> --frequent_sets <path> \
//       [--lst 500,1000,5000,10000] [--max_depth 3] [-T threads]

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

using LabelId = uint32_t;

struct VecHash {
    size_t operator()(const std::vector<LabelId>& v) const {
        size_t seed = v.size();
        for (auto x : v) seed ^= (x * 2654435761ULL) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

struct FreqSet {
    std::vector<LabelId> labels;  // sorted
    uint32_t count;
};

struct Args {
    std::string base_labels;
    std::string frequent_sets;
    std::vector<uint32_t> lst_values;
    uint32_t max_depth = 3;
    uint32_t out_degree = 16;
    int num_threads = 0;
};

void parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if      (s == "--base_labels"   && i+1 < argc) a.base_labels   = argv[++i];
        else if (s == "--frequent_sets" && i+1 < argc) a.frequent_sets = argv[++i];
        else if (s == "--max_depth"     && i+1 < argc) a.max_depth     = std::stoul(argv[++i]);
        else if (s == "--out_degree"   && i+1 < argc) a.out_degree    = std::stoul(argv[++i]);
        else if (s == "-T"             && i+1 < argc) a.num_threads   = std::stoi(argv[++i]);
        else if (s == "--lst"          && i+1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ','))
                a.lst_values.push_back(std::stoul(tok));
        }
        else { std::cerr << "Unknown arg: " << s << std::endl; std::exit(1); }
    }
    if (a.base_labels.empty() || a.frequent_sets.empty()) {
        std::cerr << "Usage: lssg_size_predictor --base_labels <path> --frequent_sets <path> "
                  << "[--lst 500,1000,5000] [--max_depth 3] [-T threads]" << std::endl;
        std::exit(1);
    }
}

std::string human_size(uint64_t bytes) {
    char buf[64];
    if (bytes >= (uint64_t)1e12) std::snprintf(buf, sizeof(buf), "%.1f TB", bytes / 1e12);
    else if (bytes >= (uint64_t)1e9) std::snprintf(buf, sizeof(buf), "%.1f GB", bytes / 1e9);
    else if (bytes >= (uint64_t)1e6) std::snprintf(buf, sizeof(buf), "%.1f MB", bytes / 1e6);
    else std::snprintf(buf, sizeof(buf), "%lu B", (unsigned long)bytes);
    return buf;
}

int main(int argc, char** argv) {
    Args args;
    parse_args(argc, argv, args);
    if (args.num_threads > 0) omp_set_num_threads(args.num_threads);

    auto t0 = std::chrono::high_resolution_clock::now();

    // ---- 1. Load base labels ----
    std::cout << "Loading base labels: " << args.base_labels << std::endl;
    std::vector<std::vector<LabelId>> node_labels;
    {
        std::ifstream f(args.base_labels);
        if (!f.is_open()) { std::cerr << "Cannot open " << args.base_labels << std::endl; return 1; }
        std::string line;
        while (std::getline(f, line)) {
            std::vector<LabelId> labels;
            if (!line.empty()) {
                std::stringstream ss(line);
                std::string tok;
                while (std::getline(ss, tok, ','))
                    labels.push_back(std::stoul(tok));
                std::sort(labels.begin(), labels.end());
            }
            node_labels.push_back(std::move(labels));
        }
    }
    uint32_t num_nodes = node_labels.size();

    // Original assignments (fixed, independent of lst).
    uint64_t original_assignments = 0;
    for (auto& v : node_labels) original_assignments += v.size();
    std::cout << "  " << num_nodes << " nodes, " << original_assignments
              << " original label assignments" << std::endl;

    // ---- 2. Load all multi-label frequent sets ----
    std::cout << "Loading frequent sets: " << args.frequent_sets << std::endl;
    std::vector<FreqSet> multi_sets;
    {
        std::ifstream f(args.frequent_sets);
        if (!f.is_open()) { std::cerr << "Cannot open " << args.frequent_sets << std::endl; return 1; }
        std::string line;
        std::getline(f, line); // header
        while (std::getline(f, line)) {
            auto fq = line.find('"');
            auto lq = line.rfind('"');
            if (fq == std::string::npos) continue;
            std::string label_str = line.substr(fq + 1, lq - fq - 1);
            // Parse the count (after the last comma)
            auto last_comma = line.rfind(',');
            uint32_t count = std::stoul(line.substr(last_comma + 1));
            // Parse labels
            std::vector<LabelId> labels;
            std::stringstream ss(label_str);
            std::string tok;
            while (std::getline(ss, tok, ';'))
                labels.push_back(std::stoul(tok));
            std::sort(labels.begin(), labels.end());
            if (labels.size() >= 2) {
                multi_sets.push_back({std::move(labels), count});
            }
        }
    }
    // Sort by count descending so we can incrementally add sets.
    std::sort(multi_sets.begin(), multi_sets.end(),
              [](const FreqSet& a, const FreqSet& b) { return a.count > b.count; });
    std::cout << "  " << multi_sets.size() << " multi-label frequent sets" << std::endl;

    // ---- 3. Determine lst sweep values ----
    if (args.lst_values.empty()) {
        // Auto sweep: powers of 2 from min count to max count.
        uint32_t lo = multi_sets.empty() ? 100 : multi_sets.back().count;
        uint32_t hi = multi_sets.empty() ? 100 : multi_sets.front().count;
        for (uint32_t v = lo; v <= hi; v *= 2)
            args.lst_values.push_back(v);
        if (args.lst_values.empty() || args.lst_values.back() < hi)
            args.lst_values.push_back(hi);
    }
    std::sort(args.lst_values.begin(), args.lst_values.end());

    auto t_load = std::chrono::high_resolution_clock::now();
    double load_sec = std::chrono::duration<double>(t_load - t0).count();
    std::cout << "  Loaded in " << std::fixed << std::setprecision(1)
              << load_sec << "s" << std::endl;

    // ---- 4. For each lst (descending), count exact multi-label assignments ----
    // We process lst values from largest to smallest. For each lst, the active
    // multi-label sets are those with count >= lst. As lst decreases, more sets
    // become active. We rebuild the remap table and re-count.
    std::cout << "\nCounting assignments for " << args.lst_values.size()
              << " lst values..." << std::endl;

    std::cout << "\n=== LSSG Size Prediction (exact, out_degree=" << args.out_degree << ") ===" << std::endl;
    std::cout << std::setw(12) << "lst"
              << std::setw(12) << "freq_sets"
              << std::setw(16) << "total_assign"
              << std::setw(14) << "slices.bin"
              << std::setw(16) << "subset_ids_RAM" << std::endl;
    std::cout << std::string(70, '-') << std::endl;

    // Process from largest lst to smallest.
    for (int li = (int)args.lst_values.size() - 1; li >= 0; li--) {
        uint32_t lst = args.lst_values[li];

        // Build remap table for this lst: multi-label sets with count >= lst.
        std::unordered_map<std::vector<LabelId>, LabelId, VecHash> remap;
        LabelId rid = 0;  // dummy IDs, we just need the set membership
        for (auto& fs : multi_sets) {
            if (fs.count < lst) break;  // sorted descending
            if (fs.labels.size() <= (size_t)args.max_depth)
                remap[fs.labels] = rid++;
        }

        // Count multi-label assignments in parallel.
        uint64_t multi_added = 0;
        #pragma omp parallel for schedule(dynamic, 1000) reduction(+:multi_added)
        for (int64_t nid = 0; nid < (int64_t)num_nodes; nid++) {
            auto& orig = node_labels[nid];
            uint32_t n = orig.size();
            uint32_t md = args.max_depth;

            if (md >= 2) {
                for (uint32_t i = 0; i < n; i++)
                    for (uint32_t j = i + 1; j < n; j++) {
                        std::vector<LabelId> sub = {orig[i], orig[j]};
                        if (remap.count(sub)) multi_added++;
                    }
            }
            if (md >= 3) {
                for (uint32_t i = 0; i < n; i++)
                    for (uint32_t j = i + 1; j < n; j++)
                        for (uint32_t k = j + 1; k < n; k++) {
                            std::vector<LabelId> sub = {orig[i], orig[j], orig[k]};
                            if (remap.count(sub)) multi_added++;
                        }
            }
        }

        uint64_t total = original_assignments + multi_added;
        uint64_t slices_bytes = total * (uint64_t)args.out_degree * 4;
        uint64_t subset_ram = total * 4;

        std::cout << std::setw(12) << lst
                  << std::setw(12) << remap.size()
                  << std::setw(16) << total
                  << std::setw(14) << human_size(slices_bytes)
                  << std::setw(16) << human_size(subset_ram) << std::endl;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t0).count();
    std::cout << "\nDone in " << std::fixed << std::setprecision(1) << total_sec << "s" << std::endl;

    return 0;
}
