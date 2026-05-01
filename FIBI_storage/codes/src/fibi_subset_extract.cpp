// COPIED FROM in-mem/FIBI/codes/src/fibi_subset_extract.cpp on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI: extract the lt-bounded subset for UNG.
// Aligned with prepare_partial_data.cpp:
//   - keep node iff at least one label <= lt
//   - strip the kept node's labels to ONLY the small (<= lt) labels
// Writes ung_subset_labels.txt + id_mapping.bin — no duplicate .fbin.
#include "fibi_subset_extract.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

namespace fibi {

uint32_t extract_lt_bounded_subset(const SubsetExtractParams& params) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::cout << "Extracting subset (any label <= " << params.lt
              << ", stripped)..." << std::endl;

    std::ifstream in(params.base_label_file);
    if (!in.is_open()) {
        std::cerr << "Cannot open " << params.base_label_file << std::endl;
        return 0;
    }

    std::string labels_out_path = params.output_dir + "/ung_subset_labels.txt";
    std::string idmap_out_path  = params.output_dir + "/id_mapping.bin";
    std::ofstream labels_out(labels_out_path);
    std::ofstream idmap_out(idmap_out_path, std::ios::binary);

    uint32_t subset_count = 0;
    idmap_out.write(reinterpret_cast<const char*>(&subset_count), sizeof(uint32_t));

    NodeId orig_id = 0;
    NodeId total = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::vector<LabelId> small_labels;
        bool has_small = false;
        if (!line.empty()) {
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                LabelId l = std::stoul(tok);
                if (l <= params.lt) {
                    small_labels.push_back(l);
                    has_small = true;
                }
            }
            std::sort(small_labels.begin(), small_labels.end());
        }

        if (has_small) {
            for (size_t j = 0; j < small_labels.size(); j++)
                labels_out << (j ? "," : "") << small_labels[j];
            labels_out << "\n";
            idmap_out.write(reinterpret_cast<const char*>(&orig_id), sizeof(NodeId));
            subset_count++;
        }
        orig_id++;
        total++;
    }

    idmap_out.seekp(0, std::ios::beg);
    idmap_out.write(reinterpret_cast<const char*>(&subset_count), sizeof(uint32_t));
    idmap_out.close();
    labels_out.close();

    auto sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "  Total nodes: " << total << std::endl;
    std::cout << "  Subset (any label <= " << params.lt << ", stripped): " << subset_count
              << " (" << (100.0 * subset_count / std::max(total, 1u)) << "%)" << std::endl;
    std::cout << "  Wrote " << labels_out_path << " (small labels only)" << std::endl;
    std::cout << "  Wrote " << idmap_out_path << " (no duplicate .fbin)" << std::endl;
    std::cout << "  Done in " << sec << "s" << std::endl;
    return subset_count;
}

std::vector<NodeId> load_id_mapping(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
        throw std::runtime_error("Cannot open id_mapping: " + path);
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(uint32_t));
    std::vector<NodeId> ids(count);
    in.read(reinterpret_cast<char*>(ids.data()), count * sizeof(NodeId));
    return ids;
}

}  // namespace fibi
