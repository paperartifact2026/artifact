// fibi_search — Unified search dispatcher.
// Loads UNG (popular subset, no-fbin), LSSG (DiskANN variable-degree stitched), and IL,
// classifies each query into Group A/B/C, and routes accordingly.
//
// Flag --use_ung 0 disables the UNG path so Group A is served by LSSG (validates the
// future SSD-tier setup where UNG is optional).

#include "fibi_classifier.h"
#include "fibi_il_scan.h"
#include "fibi_subset_extract.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <set>
#include <numeric>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <omp.h>

// UNG
#include "uni_nav_graph.h"
#include "storage.h"
#include "distance.h"

// DiskANN
#include "index.h"
#include "index_factory.h"
#include "utils.h"

namespace {

// Delegating view over the full query storage, exposing only a chosen subset
// of queries (for Group A dispatch to UNG). Safe because UNG calls only
// get_num_points / get_vector / get_label_set on the query storage — it
// does NOT do pointer arithmetic on it (that only happens on _base_storage).
class QuerySubsetStorage : public ANNS::IStorage {
public:
    QuerySubsetStorage(std::shared_ptr<ANNS::IStorage> orig,
                       std::vector<size_t> indices)
        : _orig(orig), _indices(std::move(indices)) {}

    void load_from_file(const std::string&, const std::string&, ANNS::IdxType) override {
        throw std::runtime_error("QuerySubsetStorage: load_from_file not supported");
    }
    void write_to_file(const std::string&, const std::string&) override {
        throw std::runtime_error("QuerySubsetStorage: write_to_file not supported");
    }
    void reorder_data(const std::vector<ANNS::IdxType>&) override {
        throw std::runtime_error("QuerySubsetStorage: reorder_data not supported");
    }

    ANNS::DataType get_data_type() const override { return _orig->get_data_type(); }
    ANNS::IdxType  get_num_points() const override { return (ANNS::IdxType)_indices.size(); }
    ANNS::IdxType  get_dim() const override { return _orig->get_dim(); }

    char* get_vector(ANNS::IdxType idx) override {
        return _orig->get_vector(_indices[idx]);
    }
    std::vector<ANNS::LabelType>& get_label_set(ANNS::IdxType idx) override {
        return _orig->get_label_set(_indices[idx]);
    }
    std::vector<ANNS::LabelType>* get_offseted_label_sets(ANNS::IdxType idx) override {
        // Not used by UNG's containment search path, but provide a safe value.
        return &_orig->get_label_set(_indices[idx]);
    }
    inline void prefetch_vec_by_id(ANNS::IdxType idx) const override {
        _orig->prefetch_vec_by_id(_indices[idx]);
    }
    void clean() override {}

    ANNS::IdxType choose_medoid(uint32_t, std::shared_ptr<ANNS::DistanceHandler>) override {
        throw std::runtime_error("QuerySubsetStorage: choose_medoid not supported");
    }

private:
    std::shared_ptr<ANNS::IStorage> _orig;
    std::vector<size_t> _indices;
};

std::vector<int> parse_int_list(const std::string& str) {
    std::vector<int> r;
    std::stringstream ss(str);
    std::string tok;
    while (std::getline(ss, tok, ',')) r.push_back(std::stoi(tok));
    return r;
}

std::vector<uint32_t> read_new_to_old_vec_ids(const std::string& path) {
    std::vector<uint32_t> ids;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    uint32_t id;
    while (f >> id) ids.push_back(id);
    return ids;
}

// Load query labels (one comma-separated set per line)
std::vector<std::vector<fibi::LabelId>> load_query_labels(const std::string& path) {
    std::vector<std::vector<fibi::LabelId>> out;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::string line;
    while (std::getline(f, line)) {
        std::vector<fibi::LabelId> v;
        if (!line.empty()) {
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ','))
                v.push_back(std::stoul(tok));
            std::sort(v.begin(), v.end());
        }
        out.push_back(std::move(v));
    }
    return out;
}

// Load groundtruth: for each query, K pairs of (uint32 id, float dist)
struct GTEntry { uint32_t id; float dist; };
std::vector<std::vector<GTEntry>> load_gt(const std::string& path, size_t nq, size_t K) {
    std::vector<std::vector<GTEntry>> gt(nq);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GT " + path);
    for (size_t q = 0; q < nq; q++) {
        gt[q].resize(K);
        for (size_t k = 0; k < K; k++) {
            f.read(reinterpret_cast<char*>(&gt[q][k].id), 4);
            f.read(reinterpret_cast<char*>(&gt[q][k].dist), 4);
        }
    }
    return gt;
}

// Compute recall: results[q*K + i] vs gt[q]
float compute_recall(const std::vector<std::vector<GTEntry>>& gt,
                     const std::vector<uint32_t>& result_ids,
                     size_t nq, size_t K) {
    uint64_t correct = 0, total = 0;
    for (size_t q = 0; q < nq; q++) {
        std::set<uint32_t> gt_set;
        for (size_t k = 0; k < K; k++) {
            if (gt[q][k].id != UINT32_MAX) gt_set.insert(gt[q][k].id);
        }
        for (size_t k = 0; k < K; k++) {
            uint32_t rid = result_ids[q * K + k];
            if (rid == UINT32_MAX) continue;
            if (gt_set.count(rid)) correct++;
        }
        total += gt_set.size();
    }
    return total ? 100.0f * correct / total : 0.0f;
}

}  // namespace

int main(int argc, char** argv) {
    // ---- args ----
    std::string base_bin_file, base_label_file;
    std::string query_bin_file, query_label_file;
    std::string gt_file, result_path;
    std::string ung_dir;            // contains ung/ + id_mapping.bin
    std::string lssg_index_path;    // {prefix} for DiskANN load
    std::string remap_table_csv;
    std::string frequent_sets_csv;
    std::string inverted_lists_path;
    std::string data_type = "float", dist_fn = "L2";
    std::string scenario = "containment";  // "containment" | "overlap"
    int K = 10;
    fibi::LabelId lt = 0;
    int use_ung = 1;
    int cache_enable = 1;   // 1 = pivot+cache path, 0 = legacy uncached path
    int num_threads = 32;
    std::vector<int> L_list;
    int ung_num_entry_points = 16;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--base_bin_file" && i+1 < argc)        base_bin_file = argv[++i];
        else if (a == "--base_label_file" && i+1 < argc) base_label_file = argv[++i];
        else if (a == "--query_bin_file" && i+1 < argc)  query_bin_file = argv[++i];
        else if (a == "--query_label_file" && i+1 < argc) query_label_file = argv[++i];
        else if (a == "--gt_file" && i+1 < argc)         gt_file = argv[++i];
        else if (a == "--ung_dir" && i+1 < argc)         ung_dir = argv[++i];
        else if (a == "--lssg_index_path" && i+1 < argc) lssg_index_path = argv[++i];
        else if (a == "--remap_table_csv" && i+1 < argc) remap_table_csv = argv[++i];
        else if (a == "--frequent_sets_csv" && i+1 < argc) frequent_sets_csv = argv[++i];
        else if (a == "--inverted_lists" && i+1 < argc)  inverted_lists_path = argv[++i];
        else if (a == "--K" && i+1 < argc)               K = std::stoi(argv[++i]);
        else if (a == "--lt" && i+1 < argc)              lt = std::stoul(argv[++i]);
        else if (a == "--use_ung" && i+1 < argc)         use_ung = std::stoi(argv[++i]);
        else if (a == "--num_threads" && i+1 < argc)     num_threads = std::stoi(argv[++i]);
        else if (a == "--L_list" && i+1 < argc)          L_list = parse_int_list(argv[++i]);
        else if (a == "--data_type" && i+1 < argc)       data_type = argv[++i];
        else if (a == "--dist_fn" && i+1 < argc)         dist_fn = argv[++i];
        else if (a == "--result_path" && i+1 < argc)     result_path = argv[++i];
        else if (a == "--scenario" && i+1 < argc)        scenario = argv[++i];
        else if (a == "--cache" && i+1 < argc)           cache_enable = std::stoi(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (scenario != "containment" && scenario != "overlap") {
        std::cerr << "--scenario must be 'containment' or 'overlap', got: " << scenario << std::endl;
        return 1;
    }
    if (base_bin_file.empty() || query_bin_file.empty() || query_label_file.empty() ||
        gt_file.empty() || lssg_index_path.empty() || remap_table_csv.empty() ||
        frequent_sets_csv.empty() || inverted_lists_path.empty() || lt == 0 ||
        L_list.empty() || result_path.empty() || base_label_file.empty()) {
        std::cerr << "Missing required arguments." << std::endl;
        return 1;
    }

    omp_set_num_threads(num_threads);
    std::cout << "=== FIBI Unified Search ===\n";
    std::cout << "scenario=" << scenario << " use_ung=" << use_ung
              << " cache=" << cache_enable
              << " lt=" << lt << " K=" << K
              << " threads=" << num_threads << std::endl;

    // ---- 1. Load classifier ----
    fibi::Classifier classifier;
    classifier.load(frequent_sets_csv, remap_table_csv);
    classifier.set_lt(lt);

    // ---- 2. Load full base storage (for IL scan) and query data ----
    std::cout << "Loading base storage..." << std::endl;
    auto base_storage = ANNS::create_storage(data_type);
    base_storage->load_from_file(base_bin_file, base_label_file);
    uint32_t dim = base_storage->get_dim();
    std::cout << "  base: " << base_storage->get_num_points() << " points, dim=" << dim << std::endl;

    // Aligned query data for DiskANN
    float* query_vecs = nullptr;
    size_t nq, qdim, query_aligned_dim;
    diskann::load_aligned_bin<float>(query_bin_file, query_vecs, nq, qdim, query_aligned_dim);
    std::cout << "  queries: " << nq << " (dim=" << qdim << ")" << std::endl;

    // Also load query storage for UNG
    auto query_storage = ANNS::create_storage(data_type);
    query_storage->load_from_file(query_bin_file, query_label_file);

    // Load query labels (sorted)
    auto query_labels = load_query_labels(query_label_file);

    // ---- 3. Load GT ----
    auto gt = load_gt(gt_file, nq, (size_t)K);

    // ---- 4. Load IL ----
    fibi::InvertedListStore il_store;
    il_store.load(inverted_lists_path);
    std::cout << "  IL: max_label=" << il_store.max_label() << std::endl;

    // ---- 5. Load LSSG (DiskANN) ----
    std::cout << "Loading LSSG index from " << lssg_index_path << "..." << std::endl;
    diskann::Metric metric = diskann::Metric::L2;
    const size_t num_frozen_pts = diskann::get_graph_num_frozen_points(lssg_index_path);
    auto config = diskann::IndexConfigBuilder()
                      .with_metric(metric)
                      .with_dimension(dim)
                      .with_max_points(0)
                      .with_data_load_store_strategy(diskann::DataStoreStrategy::MEMORY)
                      .with_graph_load_store_strategy(diskann::GraphStoreStrategy::MEMORY)
                      .with_data_type("float")
                      .with_label_type("uint")
                      .is_dynamic_index(false)
                      .is_enable_tags(false)
                      .is_pq_dist_build(false)
                      .is_use_opq(false)
                      .with_num_pq_chunks(0)
                      .with_num_frozen_pts(num_frozen_pts)
                      .build();
    auto index_factory = diskann::IndexFactory(config);
    auto abstract_index = index_factory.create_instance();
    uint32_t max_L = *std::max_element(L_list.begin(), L_list.end());
    abstract_index->load(lssg_index_path.c_str(), num_threads, max_L);
    auto* lssg = dynamic_cast<diskann::Index<float, uint32_t, uint32_t>*>(abstract_index.get());
    if (!lssg) { std::cerr << "Failed to cast LSSG index" << std::endl; return 1; }
    std::cout << "  LSSG loaded" << std::endl;

    // ---- 6. Load UNG (no-fbin pattern) ----
    ANNS::UniNavGraph ung;
    std::vector<fibi::NodeId> ung_id_mapping;  // subset_idx → original
    if (use_ung) {
        std::string ung_prefix = ung_dir + "/ung/";
        std::cout << "Loading UNG from " << ung_prefix << " via id_mapping..." << std::endl;
        ung_id_mapping = fibi::load_id_mapping(ung_dir + "/id_mapping.bin");
        auto new_to_old = read_new_to_old_vec_ids(ung_prefix + "new_to_old_vec_ids");
        std::vector<uint32_t> combined(new_to_old.size());
        for (size_t i = 0; i < new_to_old.size(); i++)
            combined[i] = ung_id_mapping[new_to_old[i]];
        ung.load(ung_prefix, data_type, base_bin_file, combined);
        std::cout << "  UNG loaded (" << ung_id_mapping.size() << " subset nodes)" << std::endl;
    }

    std::shared_ptr<ANNS::DistanceHandler> distance_handler =
        ANNS::get_distance_handler(data_type, dist_fn);

    // ---- 7. Pre-classify all queries ----
    std::vector<fibi::QueryGroup> groups(nq);
    std::vector<fibi::LabelId> remapped(nq, 0);                   // containment Group B
    std::vector<std::vector<fibi::LabelId>> q_popular(nq);        // overlap non-A
    std::vector<std::vector<fibi::LabelId>> q_rare(nq);           // overlap non-A
    uint32_t cnt_a = 0, cnt_b = 0, cnt_c = 0;
    if (scenario == "containment") {
        for (size_t q = 0; q < nq; q++) {
            groups[q] = classifier.classify(query_labels[q], &remapped[q]);
            if (groups[q] == fibi::QueryGroup::A) cnt_a++;
            else if (groups[q] == fibi::QueryGroup::B) cnt_b++;
            else cnt_c++;
        }
    } else {  // overlap
        for (size_t q = 0; q < nq; q++) {
            const auto& Q = query_labels[q];
            // Group A iff every label ≤ lt (or query empty). query_labels is sorted,
            // so the maximum label is at the back.
            if (Q.empty() || Q.back() <= lt) {
                groups[q] = fibi::QueryGroup::A;
                cnt_a++;
                continue;
            }
            // Split into popular (in _frequent_singles) vs rare for the per-label dispatch.
            for (auto l : Q) {
                if (classifier.is_popular_label(l)) q_popular[q].push_back(l);
                else                                q_rare[q].push_back(l);
            }
            // Group B = has at least one popular label (LSSG side will run);
            // Group C = all labels rare (only the IL side runs).
            if (q_popular[q].empty()) { groups[q] = fibi::QueryGroup::C; cnt_c++; }
            else                       { groups[q] = fibi::QueryGroup::B; cnt_b++; }
        }
    }
    std::cout << "Classification: A=" << cnt_a << " B=" << cnt_b << " C=" << cnt_c
              << " (total=" << nq << ")" << std::endl;

    // ---- 8. Search loop over L values ----
    std::ofstream rout(result_path);
    rout << "L,group_A_recall,group_B_recall,group_C_recall,total_recall,total_qps,use_ung\n";

    // Indices of queries by group, for batched dispatch
    std::vector<size_t> a_idx, b_idx, c_idx;
    for (size_t q = 0; q < nq; q++) {
        if (groups[q] == fibi::QueryGroup::A) a_idx.push_back(q);
        else if (groups[q] == fibi::QueryGroup::B) b_idx.push_back(q);
        else c_idx.push_back(q);
    }

    // Pull a raw float* view into base_storage for IL bruteforce
    const float* base_data_ptr = reinterpret_cast<const float*>(base_storage->get_vector(0));

    for (int L : L_list) {
        std::vector<uint32_t> result_ids(K * nq, UINT32_MAX);
        std::vector<float> result_dists(K * nq, std::numeric_limits<float>::max());

        // ---- Per-L lazy caches (reset each L for fair per-L QPS comparison) ----
        // containment Group C: GreedyDual-Size cache keyed on size-2/3 subsets of Q.
        // Each entry stores the intersection of its key labels plus bookkeeping for
        // eviction (uses = hit count, last_used_seq = monotonic LRU tiebreak).
        struct GCCacheEntry {
            std::vector<fibi::NodeId> list;
            uint32_t uses = 1;               // "grace hit" so new entries aren't evicted immediately
            uint64_t last_used_seq = 0;
        };
        std::unordered_map<std::vector<fibi::LabelId>, GCCacheEntry, fibi::VecHash> gc_cache;
        std::mutex gc_cache_mutex;
        uint64_t gc_bytes_used = 0;
        uint64_t gc_seq_counter = 0;
        constexpr uint64_t GC_BUDGET_BYTES = 2ULL * 1024 * 1024 * 1024;  // 2 GB
        std::atomic<uint32_t> gc_hits{0}, gc_misses{0}, gc_evictions{0};

        // overlap non-A IL side: Q_rare (size >= 2) → union_of(Q_rare)
        std::unordered_map<std::vector<fibi::LabelId>, std::vector<fibi::NodeId>, fibi::VecHash> union_cache;
        std::mutex union_cache_mutex;
        std::atomic<uint32_t> union_hits{0}, union_misses{0};

        // containment Group C diagnostic: per-phase CPU time summed across threads.
        std::atomic<uint64_t> groupc_intersect_ns{0}, groupc_bf_ns{0};
        std::atomic<uint64_t> groupc_candidates_total{0};

        // Eviction helper: called WHILE gc_cache_mutex is held. Linear scan of the
        // cache to find the entry with the smallest score = uses / size (GreedyDual-Size),
        // using last_used_seq as LRU tiebreak. Erases it and updates bytes/counter.
        auto evict_worst_entry = [&]() {
            if (gc_cache.empty()) return;
            auto worst = gc_cache.end();
            double worst_score = std::numeric_limits<double>::infinity();
            uint64_t worst_seq = UINT64_MAX;
            for (auto it = gc_cache.begin(); it != gc_cache.end(); ++it) {
                size_t sz = it->second.list.size();
                if (sz == 0) sz = 1;
                double score = (double)it->second.uses / (double)sz;
                if (score < worst_score ||
                    (score == worst_score && it->second.last_used_seq < worst_seq)) {
                    worst = it;
                    worst_score = score;
                    worst_seq = it->second.last_used_seq;
                }
            }
            if (worst == gc_cache.end()) return;
            gc_bytes_used -= worst->second.list.size() * sizeof(fibi::NodeId);
            gc_cache.erase(worst);
            gc_evictions.fetch_add(1, std::memory_order_relaxed);
        };

        auto t_start = std::chrono::high_resolution_clock::now();

        // ---- Group A: UNG (or LSSG fallback) ----
        if (!a_idx.empty()) {
            if (use_ung) {
                // Build a subset-view over query_storage that exposes ONLY Group A
                // queries. We cannot pass the full query_storage to UNG because
                // Group B/C queries have labels > lt, and UNG's trie lookup
                // (trie.cpp:84) indexes `_label_to_nodes` by the query's last
                // label — that vector is sized only up to the trie's max label
                // (≤ lt), so any label > lt is an out-of-bounds access → segfault.
                auto a_query_storage = std::make_shared<QuerySubsetStorage>(query_storage, a_idx);
                std::vector<std::pair<ANNS::IdxType, float>> ung_results(K * a_idx.size());
                std::vector<float> ung_cmps(a_idx.size(), 0);
                ung.search(a_query_storage, distance_handler, num_threads,
                           (ANNS::IdxType)L, ung_num_entry_points, scenario,
                           (ANNS::IdxType)K, ung_results.data(), ung_cmps);
                // Translate UNG's per-group-A result rows back to per-query rows
                // in the full result_ids/result_dists buffers, and map IDs from
                // subset space → original base space via ung_id_mapping.
                for (size_t qi = 0; qi < a_idx.size(); qi++) {
                    size_t q = a_idx[qi];
                    for (int k = 0; k < K; k++) {
                        ANNS::IdxType subset_id = ung_results[qi * K + k].first;
                        if (subset_id < ung_id_mapping.size())
                            result_ids[q * K + k] = ung_id_mapping[subset_id];
                        result_dists[q * K + k] = ung_results[qi * K + k].second;
                    }
                }
            } else if (scenario == "containment") {
                // use_ung=0 + containment: dispatch Group A queries with the same
                // semantics as Group B / Group C so we preserve the containment
                // predicate:
                //   - single-label query       → LSSG with that label
                //   - multi-label in remap     → LSSG with the synthetic remap ID
                //   - multi-label NOT in remap → IL scan (exact brute force)
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t qi = 0; qi < a_idx.size(); qi++) {
                    size_t q = a_idx[qi];
                    const auto& labels = query_labels[q];
                    fibi::LabelId lssg_label;
                    if (classifier.lookup_lssg_label(labels, &lssg_label)) {
                        try {
                            uint32_t conv = lssg->get_converted_label(std::to_string(lssg_label));
                            lssg->search_with_filters(
                                query_vecs + q * query_aligned_dim,
                                conv,
                                (size_t)K, (uint32_t)L,
                                result_ids.data() + q * K,
                                result_dists.data() + q * K);
                        } catch (...) { /* label missing in LSSG — leave UINT32_MAX */ }
                    } else {
                        // Multi-label Group A set with no synthetic remap → IL scan.
                        auto candidates = il_store.intersect(labels);
                        fibi::bruteforce_topk(
                            query_vecs + q * query_aligned_dim,
                            base_data_ptr, dim, candidates, (uint32_t)K,
                            result_ids.data() + q * K,
                            result_dists.data() + q * K);
                    }
                }
            } else {
                // use_ung=0 + overlap: route Group A through the same per-label
                // dispatcher used by overlap Groups B/C. We need q_popular/q_rare
                // for these queries — they were left empty during pre-classification
                // because Group A queries are normally handled by UNG. Populate now.
                for (size_t qi = 0; qi < a_idx.size(); qi++) {
                    size_t q = a_idx[qi];
                    if (!q_popular[q].empty() || !q_rare[q].empty()) continue;
                    for (auto l : query_labels[q]) {
                        if (classifier.is_popular_label(l)) q_popular[q].push_back(l);
                        else                                q_rare[q].push_back(l);
                    }
                }
                // The overlap non-A loop further down handles dispatch + writes
                // results into result_ids/result_dists; we just need to make sure
                // a_idx queries are included in the loop's index list.
            }
        }

        if (scenario == "containment") {
            // ---- Group B: LSSG with the remapped synthetic ID ----
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t qi = 0; qi < b_idx.size(); qi++) {
                size_t q = b_idx[qi];
                try {
                    uint32_t conv = lssg->get_converted_label(std::to_string(remapped[q]));
                    lssg->search_with_filters(
                        query_vecs + q * query_aligned_dim,
                        conv,
                        (size_t)K, (uint32_t)L,
                        result_ids.data() + q * K,
                        result_dists.data() + q * K);
                } catch (...) { /* label missing — leave UINT32_MAX */ }
            }

            // ---- Group C: IL scan + brute-force k-NN ----
            // Per-phase CPU time (summed across OMP threads, in nanoseconds) is
            // accumulated in groupc_intersect_ns / groupc_bf_ns, declared at the
            // top of the L iteration so the post-loop diagnostic print can read
            // them (their scope is the L iteration, not the scenario branch).
            if (!cache_enable) {
                // Legacy path: sort-merge intersect over all query labels, then bruteforce.
                // This is the baseline that `-cache 0` enables. Rolled back from the
                // scan-rarest variant because it regressed on 100M-laion (bigger dataset,
                // larger label data, random access to label_sets[] spilled out of cache).
                // Sort-merge is consistently fast across datasets.
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t qi = 0; qi < c_idx.size(); qi++) {
                    size_t q = c_idx[qi];
                    auto t0 = std::chrono::high_resolution_clock::now();
                    auto candidates = il_store.intersect(query_labels[q]);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    fibi::bruteforce_topk(
                        query_vecs + q * query_aligned_dim,
                        base_data_ptr, dim, candidates, (uint32_t)K,
                        result_ids.data() + q * K,
                        result_dists.data() + q * K);
                    auto t2 = std::chrono::high_resolution_clock::now();
                    groupc_intersect_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                    groupc_bf_ns        += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
                    groupc_candidates_total += candidates.size();
                }
            } else {
                // GreedyDual-Size cached path:
                //   For each query Q, enumerate size-2 and size-3 subsets of Q and look
                //   them up in a global cache keyed by sorted subset. On hit, use the
                //   smallest cached list as the scan list and post-filter by full Q.
                //   On miss, compute the rarest-pair intersection of Q (cheap — two small
                //   lists), insert it into the cache (evicting GreedyDual-Size victims if
                //   necessary), and use it as the scan list.
                //
                //   Cache is 2 GB capped, global across threads, protected by a single
                //   mutex. The expensive phases (intersection computation, post-filter,
                //   bruteforce) all run OUTSIDE the mutex.
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t qi = 0; qi < c_idx.size(); qi++) {
                    size_t q = c_idx[qi];
                    const auto& qlabels = query_labels[q];
                    auto t0 = std::chrono::high_resolution_clock::now();

                    // ---- Size-1 queries: fall back to legacy sort-merge + bruteforce. ----
                    if (qlabels.size() < 2) {
                        auto candidates = il_store.intersect(qlabels);
                        auto t1 = std::chrono::high_resolution_clock::now();
                        fibi::bruteforce_topk(
                            query_vecs + q * query_aligned_dim,
                            base_data_ptr, dim, candidates, (uint32_t)K,
                            result_ids.data() + q * K,
                            result_dists.data() + q * K);
                        auto t2 = std::chrono::high_resolution_clock::now();
                        groupc_intersect_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                        groupc_bf_ns        += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
                        groupc_candidates_total += candidates.size();
                        continue;
                    }

                    // ---- Phase 0: enumerate candidate subsets (sizes 2 and 3) ----
                    // qlabels is sorted, so any 2-label or 3-label selection is already sorted.
                    uint32_t n = (uint32_t)qlabels.size();
                    std::vector<std::vector<fibi::LabelId>> candidate_subsets;
                    candidate_subsets.reserve((size_t)n * (n - 1) / 2 + (size_t)n * (n - 1) * (n - 2) / 6);
                    for (uint32_t i = 0; i < n; i++)
                        for (uint32_t j = i + 1; j < n; j++)
                            candidate_subsets.push_back({qlabels[i], qlabels[j]});
                    if (n >= 3) {
                        for (uint32_t i = 0; i < n; i++)
                            for (uint32_t j = i + 1; j < n; j++)
                                for (uint32_t k = j + 1; k < n; k++)
                                    candidate_subsets.push_back({qlabels[i], qlabels[j], qlabels[k]});
                    }

                    // ---- Phase 1: cache lookup under lock ----
                    // On hit: pick the subset with the smallest cached list (cheapest post-filter)
                    // and copy its NodeId list out so we can release the lock.
                    std::vector<fibi::NodeId> scan_list_copy;
                    bool got_from_cache = false;
                    {
                        std::lock_guard<std::mutex> lk(gc_cache_mutex);
                        auto best_it = gc_cache.end();
                        size_t best_size = SIZE_MAX;
                        for (auto& sub : candidate_subsets) {
                            auto it = gc_cache.find(sub);
                            if (it == gc_cache.end()) continue;
                            if (it->second.list.size() < best_size) {
                                best_size = it->second.list.size();
                                best_it = it;
                            }
                        }
                        if (best_it != gc_cache.end()) {
                            best_it->second.uses += 1;
                            best_it->second.last_used_seq = ++gc_seq_counter;
                            scan_list_copy = best_it->second.list;   // copy out
                            got_from_cache = true;
                            gc_hits.fetch_add(1, std::memory_order_relaxed);
                        }
                    }

                    // ---- Phase 2: on miss, compute rarest pair, insert under lock ----
                    if (!got_from_cache) {
                        // Pick the two rarest query labels (smallest ILs).
                        fibi::LabelId r1 = qlabels[0];
                        fibi::LabelId r2 = qlabels[0];
                        size_t s1 = SIZE_MAX, s2 = SIZE_MAX;
                        for (auto l : qlabels) {
                            size_t sz = il_store.get(l).size();
                            if (sz < s1)       { s2 = s1; r2 = r1; s1 = sz; r1 = l; }
                            else if (sz < s2)  { s2 = sz; r2 = l; }
                        }
                        std::vector<fibi::LabelId> pair_key;
                        if (r1 <= r2) pair_key = {r1, r2};
                        else          pair_key = {r2, r1};

                        // Compute the pair intersection OUTSIDE the lock.
                        auto computed = il_store.intersect(pair_key);
                        size_t entry_bytes = computed.size() * sizeof(fibi::NodeId);

                        // Insert under lock; another thread may have inserted the same
                        // key in the meantime, in which case treat it as a hit.
                        {
                            std::lock_guard<std::mutex> lk(gc_cache_mutex);
                            auto it = gc_cache.find(pair_key);
                            if (it != gc_cache.end()) {
                                it->second.uses += 1;
                                it->second.last_used_seq = ++gc_seq_counter;
                                scan_list_copy = it->second.list;
                                gc_hits.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                while (gc_bytes_used + entry_bytes > GC_BUDGET_BYTES
                                       && !gc_cache.empty()) {
                                    evict_worst_entry();
                                }
                                GCCacheEntry ent;
                                ent.list = computed;   // keep a copy; we'll also scan `computed`
                                ent.uses = 1;
                                ent.last_used_seq = ++gc_seq_counter;
                                gc_cache.emplace(pair_key, std::move(ent));
                                gc_bytes_used += entry_bytes;
                                gc_misses.fetch_add(1, std::memory_order_relaxed);
                                scan_list_copy = std::move(computed);
                            }
                        }
                    }

                    auto t1 = std::chrono::high_resolution_clock::now();

                    // ---- Phase 3: post-filter by full containment ----
                    std::vector<fibi::NodeId> passing;
                    passing.reserve(std::min((size_t)1024, scan_list_copy.size()));
                    for (auto nid : scan_list_copy) {
                        const auto& node_labels = base_storage->get_label_set(nid);
                        if (std::includes(node_labels.begin(), node_labels.end(),
                                          qlabels.begin(), qlabels.end()))
                            passing.push_back(nid);
                    }

                    // ---- Phase 4: bruteforce_topk over the filtered candidates ----
                    fibi::bruteforce_topk(
                        query_vecs + q * query_aligned_dim,
                        base_data_ptr, dim, passing, (uint32_t)K,
                        result_ids.data() + q * K,
                        result_dists.data() + q * K);

                    auto t2 = std::chrono::high_resolution_clock::now();
                    groupc_intersect_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                    groupc_bf_ns        += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
                    groupc_candidates_total += passing.size();
                }
            }
        } else {
            // ---- Overlap non-A dispatch: per-label routing ----
            // Build the list of queries to dispatch through LSSG+IL.
            //   - When use_ung==1: only Group B and Group C (Group A handled by UNG above).
            //   - When use_ung==0: include Group A as well (UNG was skipped).
            std::vector<size_t> dispatch_idx;
            dispatch_idx.reserve(b_idx.size() + c_idx.size() + (use_ung ? 0 : a_idx.size()));
            if (!use_ung)
                dispatch_idx.insert(dispatch_idx.end(), a_idx.begin(), a_idx.end());
            dispatch_idx.insert(dispatch_idx.end(), b_idx.begin(), b_idx.end());
            dispatch_idx.insert(dispatch_idx.end(), c_idx.begin(), c_idx.end());

            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t di = 0; di < dispatch_idx.size(); di++) {
                size_t q = dispatch_idx[di];
                // Per-thread merge buffer: at most K from LSSG + K from IL = 2K candidates.
                std::vector<std::pair<float, fibi::NodeId>> merged;
                merged.reserve(2 * (size_t)K);

                // ---- LSSG side: popular labels via multi-label OR filter ----
                if (!q_popular[q].empty()) {
                    // Convert each popular label to LSSG's internal label id.
                    std::vector<uint32_t> lssg_filter;
                    lssg_filter.reserve(q_popular[q].size());
                    for (auto l : q_popular[q]) {
                        try {
                            lssg_filter.push_back(lssg->get_converted_label(std::to_string(l)));
                        } catch (...) { /* label missing in LSSG, drop it */ }
                    }
                    if (!lssg_filter.empty()) {
                        std::vector<uint32_t> ids((size_t)K);
                        std::vector<float>    dists((size_t)K);
                        try {
                            lssg->search_with_multi_label_filter(
                                query_vecs + q * query_aligned_dim,
                                lssg_filter,
                                (size_t)K, (uint32_t)L,
                                ids.data(), dists.data());
                            for (int k = 0; k < K; k++)
                                if (ids[k] != UINT32_MAX)
                                    merged.push_back({dists[k], ids[k]});
                        } catch (...) { /* leave LSSG side empty on failure */ }
                    }
                }

                // ---- IL side: rare labels via inverted-list union + brute force ----
                if (!q_rare[q].empty()) {
                    std::vector<fibi::NodeId> tmp_union;
                    const std::vector<fibi::NodeId>* candidates = nullptr;
                    if (q_rare[q].size() == 1) {
                        // Single rare label: read the existing IL directly, no copy.
                        candidates = &il_store.get(q_rare[q][0]);
                    } else if (cache_enable) {
                        // Multi-label rare set with caching enabled: lazy mutex cache
                        // keyed on q_rare[q]. Many queries share the same rare-label
                        // set even when their popular labels differ.
                        bool hit = false;
                        {
                            std::lock_guard<std::mutex> lock(union_cache_mutex);
                            auto it = union_cache.find(q_rare[q]);
                            if (it != union_cache.end()) {
                                candidates = &it->second;
                                hit = true;
                                union_hits++;
                            }
                        }
                        if (!hit) {
                            auto computed = il_store.union_of(q_rare[q]);
                            std::lock_guard<std::mutex> lock(union_cache_mutex);
                            auto [it, inserted] = union_cache.emplace(
                                q_rare[q], std::move(computed));
                            candidates = &it->second;
                            if (inserted) union_misses++;
                            else          union_hits++;  // race: another thread beat us
                        }
                    } else {
                        // Cache disabled: build the union inline (baseline path).
                        tmp_union  = il_store.union_of(q_rare[q]);
                        candidates = &tmp_union;
                    }
                    std::vector<fibi::NodeId> ids((size_t)K);
                    std::vector<float>        dists((size_t)K);
                    uint32_t n = fibi::bruteforce_topk(
                        query_vecs + q * query_aligned_dim,
                        base_data_ptr, dim, *candidates, (uint32_t)K,
                        ids.data(), dists.data());
                    for (uint32_t k = 0; k < n; k++)
                        merged.push_back({dists[k], ids[k]});
                }

                // ---- Merge: dedupe by id, sort by distance, take top-K ----
                std::sort(merged.begin(), merged.end(),
                          [](const std::pair<float, fibi::NodeId>& a,
                             const std::pair<float, fibi::NodeId>& b) {
                              return a.first < b.first;
                          });
                size_t out_k = 0;
                for (auto& p : merged) {
                    if (out_k == (size_t)K) break;
                    bool dup = false;
                    for (size_t j = 0; j < out_k; j++)
                        if (result_ids[q * K + j] == p.second) { dup = true; break; }
                    if (dup) continue;
                    result_ids[q * K + out_k]   = p.second;
                    result_dists[q * K + out_k] = p.first;
                    out_k++;
                }
            }
        }

        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - t_start).count();

        // Per-group recall
        auto recall_for = [&](const std::vector<size_t>& idx) -> float {
            if (idx.empty()) return 0.0f;
            uint64_t correct = 0, total = 0;
            for (auto q : idx) {
                std::set<uint32_t> gt_set;
                for (int k = 0; k < K; k++)
                    if (gt[q][k].id != UINT32_MAX) gt_set.insert(gt[q][k].id);
                for (int k = 0; k < K; k++) {
                    uint32_t rid = result_ids[q * K + k];
                    if (rid != UINT32_MAX && gt_set.count(rid)) correct++;
                }
                total += gt_set.size();
            }
            return total ? 100.0f * correct / total : 0.0f;
        };

        float ra = recall_for(a_idx);
        float rb = recall_for(b_idx);
        float rc = recall_for(c_idx);
        float total_recall = compute_recall(gt, result_ids, nq, (size_t)K);
        float qps = elapsed_ms > 0 ? 1000.0f * nq / elapsed_ms : 0.0f;

        std::cout << "\nL=" << L << "  time=" << elapsed_ms << "ms  qps=" << qps
                  << "\n  Group A recall: " << ra
                  << "\n  Group B recall: " << rb
                  << "\n  Group C recall: " << rc
                  << "\n  TOTAL recall:   " << total_recall << std::endl;

        // ---- Group C breakdown (containment cache=0 only) ----
        // CPU time is summed across threads. Divide by num_threads for wall estimate.
        if (scenario == "containment" && !cache_enable && !c_idx.empty()) {
            double i_ms  = groupc_intersect_ns.load() / 1e6;
            double bf_ms = groupc_bf_ns.load()        / 1e6;
            double sum   = i_ms + bf_ms;
            double i_pct  = sum > 0 ? 100.0 * i_ms  / sum : 0.0;
            double bf_pct = sum > 0 ? 100.0 * bf_ms / sum : 0.0;
            double avg_cand = c_idx.empty() ? 0 :
                              (double)groupc_candidates_total.load() / (double)c_idx.size();
            std::cout << "- Group C breakdown (cpu-ms summed over threads):"
                      << " intersect=" << i_ms  << "ms (" << i_pct  << "%)"
                      << " bruteforce=" << bf_ms << "ms (" << bf_pct << "%)"
                      << " avg_candidates=" << avg_cand
                      << " queries=" << c_idx.size() << std::endl;
        }

        // ---- Per-L cache stats ----
        if (cache_enable) {
            if (scenario == "containment") {
                uint32_t h = gc_hits.load();
                uint32_t m = gc_misses.load();
                uint32_t e = gc_evictions.load();
                double hit_rate = 100.0 * (double)h / (double)std::max(1u, h + m);
                double mb = (double)gc_bytes_used / (1024.0 * 1024.0);
                std::cout << "- Containment intersect cache: size=" << gc_cache.size()
                          << " hits=" << h << " misses=" << m
                          << " hit_rate=" << hit_rate << "%"
                          << " evictions=" << e
                          << " bytes=" << mb << "MB" << std::endl;
            } else {
                uint32_t h = union_hits.load();
                uint32_t m = union_misses.load();
                double hit_rate = 100.0 * (double)h / (double)std::max(1u, h + m);
                std::cout << "- Overlap union cache: size=" << union_cache.size()
                          << " hits=" << h << " misses=" << m
                          << " hit_rate=" << hit_rate << "%" << std::endl;
            }
        }

        rout << L << "," << ra << "," << rb << "," << rc << ","
             << total_recall << "," << qps << "," << use_ung << "\n";
    }

    rout.close();
    diskann::aligned_free(query_vecs);
    std::cout << "\nDone. Results -> " << result_path << std::endl;
    return 0;
}
