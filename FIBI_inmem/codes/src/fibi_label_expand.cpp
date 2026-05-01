// FIBI: label expansion — feeds expanded_labels.txt into the LSSG (variable-degree stitched) build.
// Re-implementation of build_popular_index.cpp's algorithm; processes ALL frequent sets (no `lt` gating).
#include "fibi_label_expand.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <atomic>
#include <iomanip>
#include <omp.h>

namespace fibi {

void run_label_expand(const LabelExpandParams& params) {
    omp_set_num_threads(params.num_threads);
    auto t0 = std::chrono::high_resolution_clock::now();

    std::cout << "Loading frequent sets from " << params.frequent_sets_csv << "..." << std::endl;
    std::unordered_map<std::vector<LabelId>, LabelId, VecHash> multi_label_remap;
    LabelId next_remap_id = params.num_labels + 1;
    uint32_t single_count = 0, multi_count = 0;
    {
        std::ifstream f(params.frequent_sets_csv);
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line)) {
            auto fq = line.find('"');
            auto lq = line.rfind('"');
            if (fq == std::string::npos) continue;
            std::string label_str = line.substr(fq + 1, lq - fq - 1);
            std::vector<LabelId> labels;
            std::stringstream ss(label_str);
            std::string tok;
            while (std::getline(ss, tok, ';'))
                labels.push_back(std::stoul(tok));
            std::sort(labels.begin(), labels.end());

            if (labels.size() == 1) {
                single_count++;
                // Single-label: no remap needed; the original label IS the index.
            } else {
                multi_label_remap[labels] = next_remap_id++;
                multi_count++;
            }
        }
    }
    std::cout << "  Single-label popular: " << single_count << " (keep original IDs)" << std::endl;
    std::cout << "  Multi-label popular:  " << multi_count
              << " (remapped to " << (params.num_labels + 1) << ".." << (next_remap_id - 1) << ")" << std::endl;

    {
        std::ofstream out(params.output_remap_csv);
        out << "label_set,remapped_id\n";
        for (auto& [labels, rid] : multi_label_remap) {
            for (size_t i = 0; i < labels.size(); i++)
                out << (i ? ";" : "") << labels[i];
            out << "," << rid << "\n";
        }
    }
    std::cout << "  Wrote remap table: " << params.output_remap_csv << std::endl;

    std::cout << "\nLoading base labels from " << params.base_label_file << "..." << std::endl;
    std::vector<std::vector<LabelId>> node_labels;
    {
        std::ifstream f(params.base_label_file);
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
    std::cout << "  " << num_nodes << " nodes loaded" << std::endl;

    std::cout << "Expanding labels with popular subset remaps..." << std::endl;
    std::vector<std::vector<LabelId>> expanded(num_nodes);
    std::atomic<uint64_t> total_added{0};
    auto expand_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 1000)
    for (uint32_t nid = 0; nid < num_nodes; nid++) {
        auto& orig = node_labels[nid];
        expanded[nid] = orig;
        uint32_t n = orig.size();
        uint32_t md = params.max_depth;
        uint32_t added = 0;

        if (md >= 2) {
            for (uint32_t i = 0; i < n; i++)
                for (uint32_t j = i + 1; j < n; j++) {
                    std::vector<LabelId> sub = {orig[i], orig[j]};
                    auto it = multi_label_remap.find(sub);
                    if (it != multi_label_remap.end()) {
                        expanded[nid].push_back(it->second);
                        added++;
                    }
                }
        }
        if (md >= 3) {
            for (uint32_t i = 0; i < n; i++)
                for (uint32_t j = i + 1; j < n; j++)
                    for (uint32_t k = j + 1; k < n; k++) {
                        std::vector<LabelId> sub = {orig[i], orig[j], orig[k]};
                        auto it = multi_label_remap.find(sub);
                        if (it != multi_label_remap.end()) {
                            expanded[nid].push_back(it->second);
                            added++;
                        }
                    }
        }
        std::sort(expanded[nid].begin(), expanded[nid].end());
        total_added += added;

        if (nid % 1000000 == 0 && nid > 0) {
            auto el = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::high_resolution_clock::now() - expand_start).count();
            double pct = 100.0 * nid / num_nodes;
            std::cout << "\r  " << nid << "/" << num_nodes << " (" << std::fixed
                      << std::setprecision(1) << pct << "%) " << el << "s" << std::flush;
        }
    }
    std::cout << "\r  Done. Total remapped labels added: " << total_added.load() << std::endl;

    std::cout << "Writing expanded label file: " << params.output_label_file << "..." << std::endl;
    {
        std::ofstream out(params.output_label_file);
        for (uint32_t nid = 0; nid < num_nodes; nid++) {
            auto& labels = expanded[nid];
            for (size_t i = 0; i < labels.size(); i++)
                out << (i ? "," : "") << labels[i];
            out << "\n";
        }
    }

    auto sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "Done in " << sec << "s" << std::endl;
}

}  // namespace fibi
