// COPIED FROM in-mem/FIBI/codes/src/fibi_il_scan.cpp on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI inverted-list scan implementation.
#include "fibi_il_scan.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <queue>
#include <chrono>
#include <stdexcept>
#include <cstring>

namespace fibi {

void build_inverted_lists(const std::string& base_label_file,
                          LabelId max_label,
                          const std::string& output_path) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::cout << "Building inverted lists from " << base_label_file
              << " (max_label=" << max_label << ")..." << std::endl;

    std::vector<std::vector<NodeId>> lists(max_label + 1);

    std::ifstream in(base_label_file);
    if (!in.is_open())
        throw std::runtime_error("Cannot open " + base_label_file);

    NodeId nid = 0;
    std::string line;
    uint64_t total_entries = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                LabelId l = std::stoul(tok);
                if (l <= max_label) {
                    lists[l].push_back(nid);
                    total_entries++;
                }
            }
        }
        nid++;
    }
    in.close();

    // Sort each list (should already be sorted by node id since we appended in order)
    for (auto& v : lists)
        std::sort(v.begin(), v.end());

    std::ofstream out(output_path, std::ios::binary);
    if (!out.is_open())
        throw std::runtime_error("Cannot write " + output_path);

    uint32_t num_labels = max_label + 1;
    out.write(reinterpret_cast<const char*>(&num_labels), sizeof(uint32_t));
    for (uint32_t l = 0; l < num_labels; l++) {
        uint32_t cnt = lists[l].size();
        out.write(reinterpret_cast<const char*>(&cnt), sizeof(uint32_t));
        if (cnt > 0)
            out.write(reinterpret_cast<const char*>(lists[l].data()), cnt * sizeof(NodeId));
    }

    auto sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "  Wrote " << output_path << ": " << num_labels << " labels, "
              << total_entries << " entries, " << sec << "s" << std::endl;
}

void InvertedListStore::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
        throw std::runtime_error("Cannot open " + path);
    uint32_t num_labels = 0;
    in.read(reinterpret_cast<char*>(&num_labels), sizeof(uint32_t));
    _max_label = num_labels - 1;
    _lists.assign(num_labels, {});
    for (uint32_t l = 0; l < num_labels; l++) {
        uint32_t cnt = 0;
        in.read(reinterpret_cast<char*>(&cnt), sizeof(uint32_t));
        if (cnt > 0) {
            _lists[l].resize(cnt);
            in.read(reinterpret_cast<char*>(_lists[l].data()), cnt * sizeof(NodeId));
        }
    }
}

const std::vector<NodeId>& InvertedListStore::get(LabelId l) const {
    if (l > _max_label) return _empty;
    return _lists[l];
}

std::vector<NodeId> InvertedListStore::union_of(const std::vector<LabelId>& labels) const {
    if (labels.empty()) return {};
    std::vector<NodeId> out;
    size_t total = 0;
    for (auto l : labels) total += get(l).size();
    out.reserve(total);
    for (auto l : labels) {
        const auto& list = get(l);
        out.insert(out.end(), list.begin(), list.end());
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<NodeId> InvertedListStore::intersect(const std::vector<LabelId>& labels) const {
    if (labels.empty()) return {};

    // Start with the smallest list to minimize comparisons.
    std::vector<const std::vector<NodeId>*> lists;
    lists.reserve(labels.size());
    for (auto l : labels) lists.push_back(&get(l));
    std::sort(lists.begin(), lists.end(),
              [](const std::vector<NodeId>* a, const std::vector<NodeId>* b) {
                  return a->size() < b->size();
              });

    std::vector<NodeId> result = *lists[0];
    for (size_t i = 1; i < lists.size() && !result.empty(); i++) {
        auto& other = *lists[i];
        std::vector<NodeId> next;
        next.reserve(std::min(result.size(), other.size()));
        size_t a = 0, b = 0;
        while (a < result.size() && b < other.size()) {
            if (result[a] == other[b]) { next.push_back(result[a]); a++; b++; }
            else if (result[a] < other[b]) a++;
            else b++;
        }
        result = std::move(next);
    }
    return result;
}

uint32_t bruteforce_topk(const float* query,
                         const float* base_data,
                         uint32_t dim,
                         const std::vector<NodeId>& candidates,
                         uint32_t K,
                         NodeId* out_ids,
                         float* out_dists) {
    using P = std::pair<float, NodeId>;
    std::priority_queue<P> heap;  // max-heap by distance, holds top-K closest

    for (auto cid : candidates) {
        const float* v = base_data + (size_t)cid * dim;
        float d = 0.0f;
        for (uint32_t k = 0; k < dim; k++) {
            float diff = query[k] - v[k];
            d += diff * diff;
        }
        if (heap.size() < K) heap.push({d, cid});
        else if (d < heap.top().first) {
            heap.pop();
            heap.push({d, cid});
        }
    }

    uint32_t n = heap.size();
    std::vector<P> sorted_results;
    sorted_results.reserve(n);
    while (!heap.empty()) {
        sorted_results.push_back(heap.top());
        heap.pop();
    }
    std::sort(sorted_results.begin(), sorted_results.end(),
              [](const P& a, const P& b) { return a.first < b.first; });

    for (uint32_t i = 0; i < n; i++) {
        out_ids[i] = sorted_results[i].second;
        out_dists[i] = sorted_results[i].first;
    }
    return n;
}

}  // namespace fibi
