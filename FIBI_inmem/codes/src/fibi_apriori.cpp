// FIBI Apriori frequent label set mining
// Re-implementation of the algorithm in profile_split.cpp WITHOUT the `lt` preprocessing filter:
// every label set with containment count ≥ lst is mined, regardless of label values.
#include "fibi_apriori.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <atomic>
#include <iomanip>
#include <functional>
#include <omp.h>

namespace fibi {

namespace {

size_t hash_label_set(const std::vector<LabelId>& labels) {
    size_t h = labels.size();
    for (auto l : labels) h ^= std::hash<LabelId>{}(l) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
}

std::vector<NodeId> sorted_intersect(const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
    std::vector<NodeId> r;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { r.push_back(a[i]); i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return r;
}

}  // namespace

void run_apriori(const AprioriParams& params) {
    omp_set_num_threads(params.num_threads);
    auto t0 = std::chrono::high_resolution_clock::now();

    std::cout << "Loading label file: " << params.label_file << std::endl;
    std::vector<std::vector<LabelId>> node_labels;  // every node, no filter
    {
        std::ifstream f(params.label_file);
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
    uint32_t total_nodes = node_labels.size();
    std::cout << "Total nodes: " << total_nodes << " (no filter applied)" << std::endl;

    // Per-label inverted lists across ALL nodes
    std::unordered_map<LabelId, std::vector<NodeId>> il;
    for (NodeId i = 0; i < total_nodes; i++)
        for (auto l : node_labels[i])
            il[l].push_back(i);
    for (auto& [_, list] : il)
        std::sort(list.begin(), list.end());

    std::cout << "Inverted list: " << il.size() << " distinct labels" << std::endl;

    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "Step 1 done in "
              << std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count() << "s\n" << std::endl;

    // Apriori mining
    std::cout << "=== Apriori Mining (lst=" << params.lst
              << ", max_depth=" << params.max_depth << ") ===" << std::endl;

    std::vector<LabelId> frequent_singles;
    std::vector<FrequentSet> all_frequent;
    std::vector<FrequentSet> prev_level;

    std::cout << "  Level 1: scanning " << il.size() << " labels..." << std::flush;
    for (LabelId l = 0; l <= params.num_labels; l++) {
        auto it = il.find(l);
        if (it == il.end()) continue;
        uint32_t count = it->second.size();
        if (count >= params.lst) {
            frequent_singles.push_back(l);
            FrequentSet fs;
            fs.labels = {l};
            fs.count = count;
            prev_level.push_back(fs);
            all_frequent.push_back(fs);
        }
    }
    std::sort(frequent_singles.begin(), frequent_singles.end());
    std::cout << " done. " << frequent_singles.size() << " frequent singles" << std::endl;

    // Per-set node lists, used for intersection at the next level
    std::unordered_map<size_t, std::vector<NodeId>> freq_node_lists;
    for (auto& fs : prev_level)
        freq_node_lists[hash_label_set(fs.labels)] = il[fs.labels[0]];

    for (uint32_t depth = 2; depth <= params.max_depth; depth++) {
        size_t prev_size = prev_level.size();
        std::cout << "  Level " << depth << ": extending " << prev_size
                  << " sets x " << frequent_singles.size() << " singles..." << std::endl;

        std::vector<std::vector<FrequentSet>> thread_results(params.num_threads);
        std::vector<std::vector<std::pair<size_t, std::vector<NodeId>>>> thread_node_lists(params.num_threads);
        std::atomic<uint64_t> total_candidates{0}, total_frequent{0};
        std::atomic<uint64_t> progress{0};
        auto mining_start = std::chrono::high_resolution_clock::now();
        std::atomic<int64_t> next_print_time{2};

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t fi = 0; fi < prev_size; fi++) {
            int tid = omp_get_thread_num();
            auto& fs = prev_level[fi];
            LabelId max_label = fs.labels.back();
            auto prev_hash = hash_label_set(fs.labels);
            auto& prev_nodes = freq_node_lists[prev_hash];

            for (auto l : frequent_singles) {
                if (l <= max_label) continue;

                std::vector<LabelId> candidate = fs.labels;
                candidate.push_back(l);
                total_candidates++;

                // NOTE: no `lt` filter — accept any candidate. This is the key
                // difference from profile_split.cpp.
                auto& l_nodes = il[l];
                auto inter = sorted_intersect(prev_nodes, l_nodes);
                uint32_t count = inter.size();

                if (count >= params.lst) {
                    FrequentSet new_fs;
                    new_fs.labels = candidate;
                    new_fs.count = count;
                    thread_results[tid].push_back(new_fs);
                    thread_node_lists[tid].push_back({hash_label_set(candidate), std::move(inter)});
                    total_frequent++;
                }
            }

            uint64_t done = ++progress;
            auto elapsed_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::high_resolution_clock::now() - mining_start).count();
            int64_t expected = next_print_time.load();
            if (elapsed_s >= expected && next_print_time.compare_exchange_strong(expected, elapsed_s + 2)) {
                double pct = 100.0 * done / prev_size;
                double eta = (elapsed_s > 0 && pct > 0.01) ? (elapsed_s / pct * (100.0 - pct)) : 0;
                std::cout << "\r  Level " << depth << ": " << done << "/" << prev_size
                          << " (" << std::fixed << std::setprecision(1) << pct << "%) "
                          << total_frequent.load() << " frequent, " << elapsed_s << "s"
                          << " ETA " << (int)eta << "s    " << std::flush;
            }
        }

        std::vector<FrequentSet> cur_level;
        for (uint32_t t = 0; t < params.num_threads; t++) {
            for (auto& fs : thread_results[t]) {
                cur_level.push_back(std::move(fs));
                all_frequent.push_back(cur_level.back());
            }
            for (auto& [h, nodes] : thread_node_lists[t])
                freq_node_lists[h] = std::move(nodes);
        }

        std::cout << "\r  Level " << depth << ": " << total_candidates.load() << " candidates, "
                  << cur_level.size() << " frequent                    " << std::endl;

        if (cur_level.empty()) break;
        prev_level = std::move(cur_level);
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    std::cout << "Mining done: " << all_frequent.size() << " total frequent sets in "
              << std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count() << "s" << std::endl;

    // Write outputs
    std::cout << "\n=== Writing results ===" << std::endl;

    {
        std::ofstream out(params.output_dir + "/frequent_sets.csv");
        out << "level,label_set,containment_count\n";
        std::vector<size_t> order(all_frequent.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return all_frequent[a].count > all_frequent[b].count;
        });
        for (auto idx : order) {
            auto& fs = all_frequent[idx];
            out << fs.labels.size() << ",\"";
            for (size_t i = 0; i < fs.labels.size(); i++)
                out << (i ? ";" : "") << fs.labels[i];
            out << "\"," << fs.count << "\n";
        }
        std::cout << "  frequent_sets.csv: " << all_frequent.size() << " entries" << std::endl;
    }

    {
        std::ofstream out(params.output_dir + "/group1_summary.csv");
        out << "level,num_sets,avg_count,min_count,max_count\n";
        std::map<uint32_t, std::vector<uint32_t>> by_level;
        for (auto& fs : all_frequent)
            by_level[fs.labels.size()].push_back(fs.count);
        for (auto& [level, counts] : by_level) {
            float avg = std::accumulate(counts.begin(), counts.end(), 0.0f) / counts.size();
            uint32_t mn = *std::min_element(counts.begin(), counts.end());
            uint32_t mx = *std::max_element(counts.begin(), counts.end());
            out << level << "," << counts.size() << "," << avg << "," << mn << "," << mx << "\n";
            std::cout << "  Level " << level << ": " << counts.size() << " sets, avg=" << avg
                      << " min=" << mn << " max=" << mx << std::endl;
        }
    }

    {
        std::ofstream out(params.output_dir + "/full_il_stats.csv");
        out << "label,list_size\n";
        std::vector<LabelId> sorted_labels;
        for (auto& [l, _] : il) sorted_labels.push_back(l);
        std::sort(sorted_labels.begin(), sorted_labels.end());
        for (auto l : sorted_labels)
            out << l << "," << il[l].size() << "\n";
    }

    {
        std::ofstream out(params.output_dir + "/overall_stats.csv");
        out << "metric,value\n";
        out << "total_nodes," << total_nodes << "\n";
        out << "num_frequent_sets," << all_frequent.size() << "\n";
        out << "distinct_labels," << il.size() << "\n";
        out << "lst," << params.lst << "\n";
        out << "max_depth," << params.max_depth << "\n";
    }

    auto t3 = std::chrono::high_resolution_clock::now();
    std::cout << "Total time: "
              << std::chrono::duration_cast<std::chrono::seconds>(t3 - t0).count() << "s" << std::endl;
    std::cout << "Done. Results in " << params.output_dir << std::endl;
}

}  // namespace fibi
