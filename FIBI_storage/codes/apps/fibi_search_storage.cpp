// fibi_search_storage — storage-resident search dispatcher.
//
// In-RAM components: classifier, IL store, label sets, PQ vectors, LSSG SSD
// index (node_base + subset_ids), UNG state (NOT loaded in this v1 — see below).
// SSD components: base.fbin (read only at re-rank time), slices.bin (LSSG).
//
// Search flow per query:
//   1. Pre-classify into A/B/C using the existing fibi::Classifier.
//   2. For each L value, dispatch:
//        - Containment Group A → routed through the same per-label LSSG/IL
//          fallback we already use in-mem when --use_ung 0 is set. UNG with
//          PQ is a follow-up; for v1 we run with use_ung=0.
//        - Containment Group B → LSSG SSD beam search (PQ distances).
//        - Containment Group C → in-mem FIBI's pivot/intersect path with
//          GreedyDual-Size cache, but bruteforce_topk uses PQ distances.
//        - Overlap (any group) → per-label LSSG SSD beam search (per popular
//          label) + PQ-bruteforce on the rare-label IL union, merged by PQ
//          distance.
//   3. Each per-query candidate list is fed through fibi::rerank_topk(), which
//      reads up to RERANK_R = 40 full vectors from base.fbin via io_uring and
//      returns top K by exact L2.
//
// Output: a CSV at <result_dir>/storage_search_<scenario>_use_ung<U>_cache<C>.csv
// with the same columns as in-mem fibi_search.cpp.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <omp.h>

#include "fibi_aligned_reader.h"
#include "fibi_classifier.h"
#include "fibi_il_scan.h"
#include "fibi_lssg_ssd.h"
#include "fibi_pq_store.h"
#include "fibi_profile_timers.h"
#include "fibi_rerank.h"
#include "fibi_types.h"
#include "fibi_workspace.h"

namespace {

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------

struct Args {
    std::string base_bin_file;
    std::string base_label_file;
    std::string query_bin_file;
    std::string query_label_file;
    std::string gt_file;
    std::string remap_table_csv;
    std::string frequent_sets_csv;
    std::string inverted_lists_path;
    std::string lssg_ssd_dir;
    std::string pq_pivots_bin;
    std::string pq_compressed_bin;
    std::string result_path;
    std::string memory_file;
    std::string scenario     = "containment";
    int         K            = 10;
    fibi::LabelId lt         = 0;
    int         use_ung      = 0;     // v1: only use_ung=0 is supported
    int         cache_enable = 1;
    int         num_threads  = 32;
    std::vector<int> L_list;
    int         beam_width   = 32;
    int         rerank_r     = (int)fibi::RERANK_R;   // overridable via --rerank_r / -rr

    // Cache=3 eviction (additive — defaults preserve current unbounded behavior).
    uint64_t    cache_max_bytes  = 0;       // 0 = unbounded (default)
    std::string eviction_policy  = "none";  // none | random | lru | flush
    uint64_t    flush_interval   = 5000;    // queries between full-cache flushes
                                            // (only used when policy == "flush")

    // Profile mode (additive — original execution path is unaffected when off).
    int         profile      = 0;       // 0 (default), 1 enables profile output
    std::string profile_csv;             // per-query timing CSV path
    int         max_queries  = 0;        // 0 = all; >0 truncates to first N queries
};

// ---------------------------------------------------------------------------
// Profile helpers (anon-namespace scope; same as the surrounding helpers).
// ---------------------------------------------------------------------------
using HRC = std::chrono::high_resolution_clock;
inline HRC::time_point hrc_now_if(bool active) {
    return active ? HRC::now() : HRC::time_point{};
}
inline uint64_t ns_since(HRC::time_point t0) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               HRC::now() - t0).count();
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> r;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) r.push_back(std::stoi(tok));
    return r;
}

void parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if      (s == "--base_bin_file"     && i+1 < argc) a.base_bin_file     = argv[++i];
        else if (s == "--base_label_file"   && i+1 < argc) a.base_label_file   = argv[++i];
        else if (s == "--query_bin_file"    && i+1 < argc) a.query_bin_file    = argv[++i];
        else if (s == "--query_label_file"  && i+1 < argc) a.query_label_file  = argv[++i];
        else if (s == "--gt_file"           && i+1 < argc) a.gt_file           = argv[++i];
        else if (s == "--remap_table_csv"   && i+1 < argc) a.remap_table_csv   = argv[++i];
        else if (s == "--frequent_sets_csv" && i+1 < argc) a.frequent_sets_csv = argv[++i];
        else if (s == "--inverted_lists"    && i+1 < argc) a.inverted_lists_path = argv[++i];
        else if (s == "--lssg_ssd_dir"      && i+1 < argc) a.lssg_ssd_dir      = argv[++i];
        else if (s == "--pq_pivots"         && i+1 < argc) a.pq_pivots_bin     = argv[++i];
        else if (s == "--pq_compressed"     && i+1 < argc) a.pq_compressed_bin = argv[++i];
        else if (s == "--result_path"       && i+1 < argc) a.result_path       = argv[++i];
        else if (s == "--memory_file"      && i+1 < argc) a.memory_file       = argv[++i];
        else if (s == "--scenario"          && i+1 < argc) a.scenario          = argv[++i];
        else if (s == "--K"                 && i+1 < argc) a.K                 = std::stoi(argv[++i]);
        else if (s == "--lt"                && i+1 < argc) a.lt                = (fibi::LabelId)std::stoul(argv[++i]);
        else if (s == "--use_ung"           && i+1 < argc) a.use_ung           = std::stoi(argv[++i]);
        else if (s == "--cache"             && i+1 < argc) a.cache_enable      = std::stoi(argv[++i]);
        else if (s == "--num_threads"       && i+1 < argc) a.num_threads       = std::stoi(argv[++i]);
        else if (s == "--beam_width"        && i+1 < argc) a.beam_width        = std::stoi(argv[++i]);
        else if ((s == "--rerank_r" || s == "-rr") && i+1 < argc) a.rerank_r   = std::stoi(argv[++i]);
        else if (s == "--cache_max_bytes"   && i+1 < argc) a.cache_max_bytes   = std::stoull(argv[++i]);
        else if (s == "--eviction_policy"   && i+1 < argc) a.eviction_policy   = argv[++i];
        else if (s == "--flush_interval"    && i+1 < argc) a.flush_interval    = std::stoull(argv[++i]);
        else if (s == "--L_list"            && i+1 < argc) a.L_list            = parse_int_list(argv[++i]);
        else if (s == "--profile"           && i+1 < argc) a.profile           = std::stoi(argv[++i]);
        else if (s == "--profile_csv"       && i+1 < argc) a.profile_csv       = argv[++i];
        else if (s == "--max_queries"       && i+1 < argc) a.max_queries       = std::stoi(argv[++i]);
        else { std::cerr << "Unknown arg: " << s << std::endl; std::exit(1); }
    }
    if (a.profile == 1 && a.profile_csv.empty()) {
        std::cerr << "--profile 1 requires --profile_csv <path>" << std::endl;
        std::exit(1);
    }
    if (a.scenario != "containment" && a.scenario != "overlap") {
        std::cerr << "--scenario must be containment or overlap" << std::endl;
        std::exit(1);
    }
    if (a.use_ung != 0) {
        std::cerr << "v1 storage FIBI only supports --use_ung 0 (UNG-with-PQ TBD)" << std::endl;
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Loaders
// ---------------------------------------------------------------------------

// Read query labels (one comma-separated set per line, sorted ascending).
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
                v.push_back((fibi::LabelId)std::stoul(tok));
            std::sort(v.begin(), v.end());
        }
        out.push_back(std::move(v));
    }
    return out;
}

// Read base label sets into RAM, one vector per node.
std::vector<std::vector<fibi::LabelId>> load_base_labels(const std::string& path) {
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
                v.push_back((fibi::LabelId)std::stoul(tok));
            std::sort(v.begin(), v.end());
        }
        out.push_back(std::move(v));
    }
    return out;
}

struct GTEntry { uint32_t id; float dist; };

std::vector<std::vector<GTEntry>> load_gt(const std::string& path, size_t nq, size_t K) {
    std::vector<std::vector<GTEntry>> gt(nq);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GT " + path);
    for (size_t q = 0; q < nq; q++) {
        gt[q].resize(K);
        for (size_t k = 0; k < K; k++) {
            f.read(reinterpret_cast<char*>(&gt[q][k].id),   4);
            f.read(reinterpret_cast<char*>(&gt[q][k].dist), 4);
        }
    }
    return gt;
}

// Read .fbin header (npts, dim) and the full vector array into a flat float array.
void load_query_vectors(const std::string& path,
                        std::vector<float>& out,
                        size_t& nq, size_t& dim) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    uint32_t n32 = 0, d32 = 0;
    f.read(reinterpret_cast<char*>(&n32), 4);
    f.read(reinterpret_cast<char*>(&d32), 4);
    if (!f) throw std::runtime_error("Short read on " + path);
    nq  = n32;
    dim = d32;
    out.resize(nq * dim);
    f.read(reinterpret_cast<char*>(out.data()),
           (std::streamsize)out.size() * sizeof(float));
    if (!f) throw std::runtime_error("Short read on body of " + path);
}

float compute_recall(const std::vector<std::vector<GTEntry>>& gt,
                     const std::vector<uint32_t>& result_ids,
                     size_t nq, size_t K) {
    uint64_t correct = 0, total = 0;
    for (size_t q = 0; q < nq; q++) {
        std::set<uint32_t> gset;
        for (size_t k = 0; k < K; k++)
            if (gt[q][k].id != UINT32_MAX) gset.insert(gt[q][k].id);
        for (size_t k = 0; k < K; k++) {
            uint32_t r = result_ids[q * K + k];
            if (r != UINT32_MAX && gset.count(r)) correct++;
        }
        total += gset.size();
    }
    return total ? 100.0f * (float)correct / (float)total : 0.0f;
}

// ---------------------------------------------------------------------------
// PQ-based bruteforce-topk over a candidate list (used by Group C and rare IL).
// Returns the top L_search by PQ distance as (id, pq_dist) pairs.
// ---------------------------------------------------------------------------

void pq_bruteforce_topL(const fibi::PQVectorStore& pq,
                        const float* dist_table,
                        const std::vector<fibi::NodeId>& candidates,
                        uint32_t L_search,
                        std::vector<std::pair<fibi::NodeId, float>>& out_topL) {
    out_topL.clear();
    if (candidates.empty()) return;
    std::vector<float> dists(candidates.size());
    pq.compute_dists(dist_table, candidates.data(), candidates.size(), dists.data());
    out_topL.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); i++)
        out_topL.push_back({candidates[i], dists[i]});
    if (out_topL.size() > L_search) {
        std::partial_sort(out_topL.begin(), out_topL.begin() + L_search, out_topL.end(),
                          [](const auto& a, const auto& b) { return a.second < b.second; });
        out_topL.resize(L_search);
    } else {
        std::sort(out_topL.begin(), out_topL.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
    }
}

// Truncate a candidate list to top-rerank_r, sorted by PQ distance ascending.
void truncate_to_R(std::vector<std::pair<fibi::NodeId, float>>& v, uint32_t rerank_r) {
    if (v.size() <= rerank_r) {
        std::sort(v.begin(), v.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        return;
    }
    std::partial_sort(v.begin(), v.begin() + rerank_r, v.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
    v.resize(rerank_r);
}

// Merge two PQ-ranked lists, dedup by id, take top-rerank_r.
void merge_two_topR(std::vector<std::pair<fibi::NodeId, float>>& a,
                    const std::vector<std::pair<fibi::NodeId, float>>& b,
                    uint32_t rerank_r) {
    std::unordered_map<fibi::NodeId, float> best;
    best.reserve(a.size() + b.size());
    for (auto& p : a) {
        auto it = best.find(p.first);
        if (it == best.end() || p.second < it->second) best[p.first] = p.second;
    }
    for (auto& p : b) {
        auto it = best.find(p.first);
        if (it == best.end() || p.second < it->second) best[p.first] = p.second;
    }
    a.clear();
    a.reserve(best.size());
    for (auto& kv : best) a.push_back({kv.first, kv.second});
    truncate_to_R(a, rerank_r);
}

}  // namespace

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    Args args;
    parse_args(argc, argv, args);
    omp_set_num_threads(args.num_threads);

    std::cout << "=== FIBI Storage Search ===\n"
              << "scenario=" << args.scenario
              << " use_ung=" << args.use_ung
              << " cache="   << args.cache_enable
              << " lt="      << args.lt
              << " K="       << args.K
              << " threads=" << args.num_threads
              << " R="       << args.rerank_r
              << std::endl;

    // ---- 1. Classifier ----
    fibi::Classifier classifier;
    classifier.load(args.frequent_sets_csv, args.remap_table_csv);
    classifier.set_lt(args.lt);

    // ---- 2. Base label sets (for Group C post-filter / overlap rare scan) ----
    std::cout << "Loading base labels..." << std::endl;
    auto base_labels = load_base_labels(args.base_label_file);

    // ---- 3. Query vectors + labels ----
    std::cout << "Loading queries..." << std::endl;
    std::vector<float> query_vecs;
    size_t nq = 0, dim = 0;
    load_query_vectors(args.query_bin_file, query_vecs, nq, dim);
    auto query_labels = load_query_labels(args.query_label_file);
    if (query_labels.size() != nq)
        throw std::runtime_error("query labels count != query vectors count");

    // ---- 4. GT ----
    auto gt = load_gt(args.gt_file, nq, (size_t)args.K);

    // Truncate query set when --max_queries N is set (profile mode helper).
    // Default 0 leaves the full set; non-profile runs are unaffected.
    if (args.max_queries > 0 && (size_t)args.max_queries < nq) {
        size_t new_nq = (size_t)args.max_queries;
        std::cout << "Truncating query set: " << nq << " -> " << new_nq
                  << " (--max_queries)" << std::endl;
        query_vecs.resize(new_nq * dim);
        query_labels.resize(new_nq);
        gt.resize(new_nq);
        nq = new_nq;
    }

    // ---- 5. IL store ----
    fibi::InvertedListStore il_store;
    il_store.load(args.inverted_lists_path);

    // ---- 6. PQ store ----
    std::cout << "Loading PQ store..." << std::endl;
    fibi::PQVectorStore pq;
    pq.load(args.pq_pivots_bin, args.pq_compressed_bin);
    if (pq.dim() != dim)
        throw std::runtime_error("PQ dim != query dim");
    std::cout << "  PQ: " << pq.num_points() << " pts, " << pq.n_chunks() << " chunks" << std::endl;

    // ---- 7. LSSG SSD reader ----
    std::cout << "Loading LSSG SSD index..." << std::endl;
    fibi::LssgSsdReader lssg;
    lssg.load(args.lssg_ssd_dir);
    std::cout << "  LSSG: " << lssg.num_nodes() << " nodes, medoid=" << lssg.medoid() << std::endl;

    // ---- 8. base.fbin AlignedReader for re-rank ----
    fibi::AlignedReader base_reader(args.base_bin_file);

    // ---- 8b. Per-thread search workspaces ----
    // One SearchWorkspace per OMP thread, allocated once and reused for every
    // query. Holds dist_table, beam-search scratch, rerank scratch and the
    // four ns timing accumulators (compute / edge_io / rerank_io / rest).
    std::vector<fibi::SearchWorkspace> workspaces(args.num_threads);
    for (auto& ws : workspaces) {
        ws.dist_table.assign((size_t)pq.n_chunks() * 256, 0.0f);
        ws.dists_buf.assign((size_t)lssg.slice_edges(), 0.0f);
        ws.visited.reserve(2048);
        ws.pool.reserve(2048);
        ws.frontier.reserve(64);
        ws.raw_reqs.reserve(2048);
        ws.req_to_slot.reserve(2048);
        ws.lssg_io_batch.reserve(2048);
        ws.rerank_reqs.reserve((size_t)args.rerank_r);
        ws.rerank_in_sector_offset.reserve((size_t)args.rerank_r);
        ws.rerank_slot_idx.reserve((size_t)args.rerank_r);
        ws.rerank_exact.reserve((size_t)args.rerank_r);
    }

    // ---- 9. Memory report ----
    // Compute and optionally write a memory breakdown to --memory_file.
    // Confirms that base.fbin and slices.bin are NOT loaded into RAM.
    {
        size_t pq_bytes        = pq.ram_bytes();
        size_t lssg_ram_bytes  = lssg.ram_bytes();
        size_t il_bytes        = il_store.ram_bytes();

        size_t base_labels_bytes = 0;
        for (auto& v : base_labels) base_labels_bytes += v.capacity() * sizeof(fibi::LabelId);

        size_t query_bytes = query_vecs.size() * sizeof(float);
        size_t query_label_bytes = 0;
        for (auto& v : query_labels) query_label_bytes += v.capacity() * sizeof(fibi::LabelId);

        size_t ws_bytes = 0;
        for (auto& ws : workspaces) {
            ws_bytes += ws.dist_table.capacity() * sizeof(float);
            ws_bytes += ws.dists_buf.capacity() * sizeof(float);
            ws_bytes += ws.lssg_io_scratch_bytes;
            ws_bytes += ws.rerank_io_scratch_bytes;
        }

        size_t total_ram = pq_bytes + lssg_ram_bytes + il_bytes + base_labels_bytes
                         + query_bytes + query_label_bytes + ws_bytes;

        auto mb = [](size_t b) { return (double)b / (1024.0 * 1024.0); };

        std::ostringstream mem;
        mem << "=== Storage FIBI Memory Breakdown ===\n";
        mem << "PQ vectors (codes + pivots + centroid):  " << mb(pq_bytes) << " MB\n";
        mem << "LSSG SSD index RAM (node_base + subset_ids + medoids):  " << mb(lssg_ram_bytes) << " MB\n";
        mem << "Inverted lists (IL store):  " << mb(il_bytes) << " MB\n";
        mem << "Base label sets:  " << mb(base_labels_bytes) << " MB\n";
        mem << "Query vectors:  " << mb(query_bytes) << " MB\n";
        mem << "Query labels:  " << mb(query_label_bytes) << " MB\n";
        mem << "Per-thread workspaces (" << args.num_threads << " threads):  " << mb(ws_bytes) << " MB\n";
        mem << "---\n";
        mem << "Total RAM:  " << mb(total_ram) << " MB\n";
        // Compute SSD file sizes.
        size_t base_fbin_bytes = 0;
        {
            std::ifstream bf(args.base_bin_file, std::ios::binary | std::ios::ate);
            if (bf.is_open()) base_fbin_bytes = (size_t)bf.tellg();
        }
        size_t slices_bin_bytes = 0;
        {
            std::string sp = args.lssg_ssd_dir + "/slices.bin";
            std::ifstream sf(sp, std::ios::binary | std::ios::ate);
            if (sf.is_open()) slices_bin_bytes = (size_t)sf.tellg();
        }

        mem << "\n";
        mem << "NOT in RAM (on SSD, accessed via io_uring):\n";
        mem << "  base.fbin (full vectors):  " << mb(base_fbin_bytes) << " MB  (" << args.base_bin_file << ")\n";
        mem << "  slices.bin (LSSG edges):   " << mb(slices_bin_bytes) << " MB  (" << args.lssg_ssd_dir << "/slices.bin)\n";

        std::string mem_str = mem.str();
        std::cout << mem_str;

        if (!args.memory_file.empty()) {
            std::ofstream mf(args.memory_file);
            mf << mem_str;
            std::cout << "Memory report written to " << args.memory_file << std::endl;
        }
    }

    // ---- 10. Pre-classify queries ----
    std::vector<fibi::QueryGroup> groups(nq);
    std::vector<fibi::LabelId>    remapped(nq, 0);
    std::vector<std::vector<fibi::LabelId>> q_popular(nq), q_rare(nq);
    uint32_t cnt_a = 0, cnt_b = 0, cnt_c = 0;
    for (size_t q = 0; q < nq; q++) {
        if (args.scenario == "containment") {
            groups[q] = classifier.classify(query_labels[q], &remapped[q]);
        } else {
            // overlap classifier (mirrors in-mem fibi_search overlap)
            const auto& Q = query_labels[q];
            if (Q.empty() || Q.back() <= args.lt) {
                groups[q] = fibi::QueryGroup::A;
            } else {
                for (auto l : Q) {
                    if (classifier.is_popular_label(l)) q_popular[q].push_back(l);
                    else                                q_rare[q].push_back(l);
                }
                groups[q] = q_popular[q].empty() ? fibi::QueryGroup::C : fibi::QueryGroup::B;
            }
        }
        if      (groups[q] == fibi::QueryGroup::A) cnt_a++;
        else if (groups[q] == fibi::QueryGroup::B) cnt_b++;
        else                                       cnt_c++;
    }
    std::cout << "Classification: A=" << cnt_a << " B=" << cnt_b << " C=" << cnt_c
              << " (total=" << nq << ")" << std::endl;

    // For containment, Group A/B queries do NOT need q_popular/q_rare anymore —
    // they're served by single-subset LSSG via classifier.lookup_lssg_label.
    // The q_popular/q_rare split is only needed by the overlap dispatcher.
    if (args.scenario == "overlap") {
        for (size_t q = 0; q < nq; q++) {
            if (groups[q] != fibi::QueryGroup::A) continue;
            for (auto l : query_labels[q]) {
                if (classifier.is_popular_label(l)) q_popular[q].push_back(l);
                else                                q_rare[q].push_back(l);
            }
        }
    }

    // Index lists per group.
    std::vector<size_t> a_idx, b_idx, c_idx;
    for (size_t q = 0; q < nq; q++) {
        if (groups[q] == fibi::QueryGroup::A) a_idx.push_back(q);
        else if (groups[q] == fibi::QueryGroup::B) b_idx.push_back(q);
        else c_idx.push_back(q);
    }
    // For storage v1, all groups are dispatched through the LSSG-SSD + IL
    // pathways (Group B/C dispatch), regardless of original group label.
    std::vector<size_t> dispatch_idx;
    dispatch_idx.reserve(nq);
    dispatch_idx.insert(dispatch_idx.end(), a_idx.begin(), a_idx.end());
    dispatch_idx.insert(dispatch_idx.end(), b_idx.begin(), b_idx.end());
    dispatch_idx.insert(dispatch_idx.end(), c_idx.begin(), c_idx.end());

    // ---- 10. Output CSV ----
    std::ofstream rout(args.result_path);
    rout << "L,group_A_recall,group_B_recall,group_C_recall,total_recall,total_qps,use_ung,cache,scenario\n";

    // ---- Profile-mode per-query timers + CSV ----
    // When --profile 1, each query gets its own ProfileTimers slot. Threads
    // write to disjoint slots indexed by query id (no locking). The slot
    // pointer is attached to the per-thread SearchWorkspace at the start of
    // each process_one call (and cleared at the end).
    std::vector<fibi::ProfileTimers> per_query_timers;
    std::ofstream pout;
    if (args.profile) {
        per_query_timers.resize(nq);
        pout.open(args.profile_csv);
        if (!pout) {
            std::cerr << "Cannot open --profile_csv " << args.profile_csv << std::endl;
            return 1;
        }
        pout << "L,q,scenario,total_us,recall,"
                "routing_us,hash_check_us,graph_us,scan_us,others_us,"
                "graph_csr_us,graph_ssd_us,graph_compute_us,graph_condition_us,"
                "graph_rerank_us,graph_others_us,"
                "scan_cache_us,scan_ssd_us,scan_compute_us,scan_condition_us,"
                "scan_rerank_us,scan_cache_miss_us,scan_others_us\n";
    }

    // ---- 11. L loop ----
    // We split the unified dispatch into three sequential per-group parallel
    // loops so we can measure each group's wall-clock time independently.
    // Total wall = sum of the three per-group walls (loss of cross-group load
    // balance, but clean per-group QPS for diagnostics).
    for (int L : args.L_list) {
        std::vector<uint32_t> result_ids(args.K * nq, UINT32_MAX);
        std::vector<float>    result_dists(args.K * nq, std::numeric_limits<float>::max());
        std::atomic<uint32_t> cache_hits{0}, cache_misses{0};
        std::unordered_map<std::vector<fibi::LabelId>,
                           std::vector<fibi::NodeId>,
                           fibi::VecHash> ic_cache;
        std::mutex ic_mutex;
        // cache=2 only: exact-query cache. Keyed by the full sorted query
        // label set; value is the IL intersect over those exact labels (i.e.
        // vectors that already satisfy full containment). Hits skip the
        // std::includes post-filter. Lives alongside ic_cache so cache=0/1
        // paths are byte-identical when cache=2 is unused.
        std::unordered_map<std::vector<fibi::LabelId>,
                           std::vector<fibi::NodeId>,
                           fibi::VecHash> eq_cache;
        std::mutex eq_mutex;
        // cache=3 only: hierarchical subset-lookup cache. Same map shape as
        // eq_cache but lookups try size-n exact, then size-3 subsets, then
        // size-2 subsets before falling through to a cold intersect. The
        // exact-Q answer is inserted whenever it's derived (full miss OR
        // after a triple/pair seed has been narrowed by sorted-merge), so
        // identical follow-up queries always hit the exact tier.
        std::unordered_map<std::vector<fibi::LabelId>,
                           std::vector<fibi::NodeId>,
                           fibi::VecHash> sub_cache;
        std::mutex sub_mutex;

        // ---- cache=3 eviction (additive). All state below is allocated cheaply
        // but never mutated unless `eviction_active` is true. Default Args
        // (cache_max_bytes=0, eviction_policy="none") leaves it inactive, so
        // the existing sub_cache code path is byte-identical to before. ----
        // Flush policy doesn't require a byte budget — the periodic full
        // wipe is the eviction. lru/random still require cache_max_bytes>0.
        const bool eviction_active = (args.cache_enable == 3 &&
                                      args.eviction_policy != "none" &&
                                      (args.cache_max_bytes > 0 ||
                                       args.eviction_policy == "flush"));
        size_t sub_cache_bytes = 0;
        std::list<std::vector<fibi::LabelId>> lru_list;        // front = MRU
        std::unordered_map<std::vector<fibi::LabelId>,
                           std::list<std::vector<fibi::LabelId>>::iterator,
                           fibi::VecHash> lru_pos;
        std::vector<std::vector<fibi::LabelId>> rand_keys;
        std::mt19937 evict_rng{42};
        std::atomic<uint64_t> evictions{0};
        // Flush-policy state. Counter is incremented per query in process_one.
        std::atomic<uint64_t> query_counter{0};
        std::atomic<uint64_t> flush_count{0};
        auto entry_bytes = [](const std::vector<fibi::LabelId>& k,
                              const std::vector<fibi::NodeId>& v) -> size_t {
            return k.capacity() * sizeof(fibi::LabelId)
                 + v.capacity() * sizeof(fibi::NodeId);
        };

        // ---- Eviction helpers ----
        // Caller MUST hold sub_mutex (which the existing code already does
        // around every sub_cache mutation). When eviction_active=false these
        // are no-ops / fall through to existing behavior.
        auto sub_cache_evict_to_fit = [&](size_t need) {
            if (!eviction_active) return;
            while (sub_cache_bytes + need > args.cache_max_bytes
                   && !sub_cache.empty()) {
                std::vector<fibi::LabelId> victim;
                if (args.eviction_policy == "lru") {
                    if (lru_list.empty()) break;
                    victim = std::move(lru_list.back());
                    lru_list.pop_back();
                    lru_pos.erase(victim);
                } else {  // random
                    if (rand_keys.empty()) break;
                    std::uniform_int_distribution<size_t> d(0, rand_keys.size() - 1);
                    size_t idx = d(evict_rng);
                    victim = std::move(rand_keys[idx]);
                    rand_keys[idx] = std::move(rand_keys.back());
                    rand_keys.pop_back();
                }
                auto it = sub_cache.find(victim);
                if (it != sub_cache.end()) {
                    sub_cache_bytes -= entry_bytes(it->first, it->second);
                    sub_cache.erase(it);
                    evictions.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        // Tracked emplace. Returns the pair from sub_cache.emplace; if the
        // entry exceeds budget even after evict-all, the entry is rejected
        // (not inserted) and second=false / first=end().
        auto sub_cache_emplace_tracked =
            [&](const std::vector<fibi::LabelId>& key,
                std::vector<fibi::NodeId> val)
            -> std::pair<decltype(sub_cache)::iterator, bool> {
            if (!eviction_active) {
                return sub_cache.emplace(key, std::move(val));
            }
            size_t need = key.size() * sizeof(fibi::LabelId)
                        + val.size() * sizeof(fibi::NodeId);

            // ---- flush policy: no per-entry eviction, just insert while
            // budget allows; periodic full clear handles cleanup. ----
            if (args.eviction_policy == "flush") {
                if (args.cache_max_bytes > 0
                    && sub_cache_bytes + need > args.cache_max_bytes) {
                    return {sub_cache.end(), false};
                }
                auto result = sub_cache.emplace(key, std::move(val));
                if (result.second) {
                    sub_cache_bytes += entry_bytes(result.first->first,
                                                   result.first->second);
                }
                return result;
            }

            // ---- random / lru: evict-to-fit, then insert. ----
            sub_cache_evict_to_fit(need);
            if (sub_cache_bytes + need > args.cache_max_bytes) {
                return {sub_cache.end(), false};
            }
            auto result = sub_cache.emplace(key, std::move(val));
            if (result.second) {
                sub_cache_bytes += entry_bytes(result.first->first, result.first->second);
                if (args.eviction_policy == "lru") {
                    lru_list.push_front(result.first->first);
                    lru_pos[result.first->first] = lru_list.begin();
                } else {  // random
                    rand_keys.push_back(result.first->first);
                }
            }
            return result;
        };
        // LRU touch on hit. No-op for random/none.
        auto sub_cache_touch = [&](const std::vector<fibi::LabelId>& key) {
            if (!eviction_active || args.eviction_policy != "lru") return;
            auto pit = lru_pos.find(key);
            if (pit != lru_pos.end()) {
                lru_list.splice(lru_list.begin(), lru_list, pit->second);
            }
        };

        // Process one query: PQ-rank, merge LSSG + IL, rerank, write result slot.
        // The per-thread workspace owns all scratch buffers reused across
        // queries on the same thread.
        auto process_one = [&](size_t q) {
            int tid = omp_get_thread_num();
            fibi::SearchWorkspace& ws = workspaces[tid];

            // ---- Profile-mode setup (no-op when args.profile == 0) ----
            // Attach the per-query timers slot. Existing search code uses
            // `ws.timers` only to decide whether to record timings; nullptr
            // (the legacy default) is the no-overhead fast path.
            HRC::time_point t_q0;
            if (args.profile) {
                ws.timers = &per_query_timers[q];
                ws.timers->reset();
                t_q0 = HRC::now();
            }
            bool graph_path_ran = false;
            bool scan_path_ran  = false;

            const float* qvec = query_vecs.data() + q * dim;
            {
                auto t = hrc_now_if(ws.timers != nullptr);
                pq.prepare_query(qvec, ws.dist_table.data());
                if (ws.timers) ws.timers->routing_ns += ns_since(t);
            }

            std::vector<std::pair<fibi::NodeId, float>> merged_topL;

            // ----- Helper: legacy IL intersect + PQ bruteforce + merge -----
            // Used by containment Group C (legacy fallback when no cache pivot)
            // and by Group A/B when lookup_lssg_label fails (multi-label set
            // with no synthetic remap — rare).
            auto run_il_fallback_legacy = [&]() {
                scan_path_ran = true;
                std::vector<fibi::NodeId> cand;
                {
                    auto t_int = hrc_now_if(ws.timers != nullptr);
                    cand = il_store.intersect(query_labels[q]);
                    if (ws.timers) {
                        uint64_t d = ns_since(t_int);
                        ws.timers->scan_ns        += d;
                        ws.timers->scan_others_ns += d;
                    }
                }
                if (cand.empty()) return;
                std::vector<std::pair<fibi::NodeId, float>> il_topL;
                {
                    auto t_pq = hrc_now_if(ws.timers != nullptr);
                    pq_bruteforce_topL(pq, ws.dist_table.data(), cand, (uint32_t)L, il_topL);
                    if (ws.timers) {
                        uint64_t d = ns_since(t_pq);
                        ws.timers->scan_ns         += d;
                        ws.timers->scan_compute_ns += d;
                    }
                }
                if (merged_topL.empty()) merged_topL = std::move(il_topL);
                else {
                    auto t_m = hrc_now_if(ws.timers != nullptr);
                    merge_two_topR(merged_topL, il_topL, (uint32_t)args.rerank_r);
                    if (ws.timers) ws.timers->others_ns += ns_since(t_m);
                }
            };

            if (args.scenario == "overlap") {
                // ----- Overlap -----
                if (!q_popular[q].empty()) {
                    // Seed the beam pool with the medoid of *every* popular
                    // label. With a single seed (the prior code), the BFS only
                    // reaches the first label's sub-graph and overlap recall is
                    // bounded well below 100% even at large L.
                    std::vector<fibi::NodeId> entries;
                    entries.reserve(q_popular[q].size());
                    for (auto l : q_popular[q]) {
                        fibi::NodeId e = lssg.entry_for_subset(l);
                        if (e != UINT32_MAX) entries.push_back(e);
                    }
                    if (!entries.empty()) {
                        graph_path_ran = true;
                        std::vector<std::pair<fibi::NodeId, float>> lssg_topL;
                        {
                            auto t_g = hrc_now_if(ws.timers != nullptr);
                            lssg.beam_search(qvec, q_popular[q],
                                             entries,
                                             (uint32_t)L,
                                             (uint32_t)args.beam_width,
                                             pq, ws, lssg_topL,
                                             /*expand_sector=*/true);
                            if (ws.timers) ws.timers->graph_ns += ns_since(t_g);
                        }
                        merged_topL = std::move(lssg_topL);
                    }
                }
                if (!q_rare[q].empty()) {
                    scan_path_ran = true;
                    std::vector<fibi::NodeId> cand;
                    {
                        auto t_il = hrc_now_if(ws.timers != nullptr);
                        if (q_rare[q].size() == 1) cand = il_store.get(q_rare[q][0]);
                        else                       cand = il_store.union_of(q_rare[q]);
                        if (ws.timers) {
                            uint64_t d = ns_since(t_il);
                            ws.timers->scan_ns        += d;
                            ws.timers->scan_others_ns += d;
                        }
                    }
                    std::vector<std::pair<fibi::NodeId, float>> il_topL;
                    {
                        auto t_pq = hrc_now_if(ws.timers != nullptr);
                        pq_bruteforce_topL(pq, ws.dist_table.data(), cand, (uint32_t)L, il_topL);
                        if (ws.timers) {
                            uint64_t d = ns_since(t_pq);
                            ws.timers->scan_ns         += d;
                            ws.timers->scan_compute_ns += d;
                        }
                    }
                    if (merged_topL.empty()) merged_topL = std::move(il_topL);
                    else {
                        auto t_m = hrc_now_if(ws.timers != nullptr);
                        merge_two_topR(merged_topL, il_topL, (uint32_t)args.rerank_r);
                        if (ws.timers) ws.timers->others_ns += ns_since(t_m);
                    }
                }
            } else if (groups[q] == fibi::QueryGroup::A ||
                       groups[q] == fibi::QueryGroup::B) {
                // ----- Containment Group A / B: single-subset LSSG -----
                // Mirror in-mem fibi_search.cpp:440-505 — call lookup_lssg_label
                // to get a single label or synthetic remap id, then run beam
                // search restricted to that one subset starting from a node
                // known to carry it. The LSSG construction guarantees that
                // every visited node satisfies containment for the queried
                // label set, so no post-filter is needed.
                fibi::LabelId lssg_label = 0;
                bool ok;
                {
                    auto t_r = hrc_now_if(ws.timers != nullptr);
                    ok = classifier.lookup_lssg_label(query_labels[q], &lssg_label);
                    if (ws.timers) ws.timers->routing_ns += ns_since(t_r);
                }
                bool produced = false;
                if (ok) {
                    fibi::NodeId entry = lssg.entry_for_subset(lssg_label);
                    if (entry != UINT32_MAX) {
                        graph_path_ran = true;
                        std::vector<fibi::LabelId> subsets = { lssg_label };
                        std::vector<fibi::NodeId>  entries = { entry };
                        auto t_g = hrc_now_if(ws.timers != nullptr);
                        lssg.beam_search(qvec, subsets, entries,
                                         (uint32_t)L,
                                         (uint32_t)args.beam_width,
                                         pq, ws, merged_topL);
                        if (ws.timers) ws.timers->graph_ns += ns_since(t_g);
                        produced = !merged_topL.empty();
                    }
                }
                if (!produced) {
                    // Multi-label set has no remap, OR the subset has no
                    // slices in the LSSG (shouldn't happen for popular
                    // labels). Fall through to the slow IL bruteforce.
                    run_il_fallback_legacy();
                }
            } else {
                // ----- Containment Group C (unchanged) -----
                // Cache pivot path or legacy intersect; both paths post-filter
                // candidates by full containment before PQ bruteforce.
                std::vector<fibi::LabelId> best_pivot;
                bool found_pivot = false;
                if (args.cache_enable == 1) {
                    auto t_r = hrc_now_if(ws.timers != nullptr);
                    found_pivot = classifier.find_smallest_popular_subset_multi(
                        query_labels[q], 3, &best_pivot);
                    if (ws.timers) ws.timers->routing_ns += ns_since(t_r);
                }
                std::vector<fibi::NodeId> cand;
                bool used_pivot = false;
                bool used_eq    = false;
                bool used_sub   = false;
                if (found_pivot && best_pivot.size() >= 2) {
                    used_pivot = true;
                    scan_path_ran = true;
                    bool hit = false;
                    {
                        auto t_h = hrc_now_if(ws.timers != nullptr);
                        std::lock_guard<std::mutex> lk(ic_mutex);
                        auto it = ic_cache.find(best_pivot);
                        if (it != ic_cache.end()) {
                            cand = it->second;
                            hit = true;
                            cache_hits++;
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_h);
                            ws.timers->hash_check_ns += d;
                            ws.timers->scan_cache_ns += d;
                        }
                    }
                    if (!hit) {
                        auto t_int = hrc_now_if(ws.timers != nullptr);
                        auto computed = il_store.intersect(best_pivot);
                        std::lock_guard<std::mutex> lk(ic_mutex);
                        auto [it, inserted] = ic_cache.emplace(best_pivot, std::move(computed));
                        cand = it->second;
                        if (inserted) cache_misses++;
                        else          cache_hits++;
                        if (ws.timers) {
                            uint64_t d = ns_since(t_int);
                            // Cache-miss intersect+emplace is scan work, not
                            // a hash check. Attribute solely to the scan
                            // bucket so TOTAL closes without double-counting.
                            ws.timers->scan_ns            += d;
                            ws.timers->scan_cache_miss_ns += d;
                        }
                    }
                    // Post-filter the pivot candidates by full containment.
                    // The cached value already guarantees `best_pivot ⊆ node`,
                    // so we only need to enforce the remaining query labels.
                    // Replace per-candidate std::includes (O(|cand|·|labels|)
                    // with random base_labels[] reads) by sorted-merge
                    // intersection against each remaining label's IL — same
                    // primitive il_store.intersect uses, O(|cand|+|IL|) per
                    // remaining label, and shrinks |cand| fast on zipf
                    // workloads where remaining labels are rare.
                    {
                        auto t_cond = hrc_now_if(ws.timers != nullptr);
                        const auto& qlabels = query_labels[q];
                        std::vector<fibi::LabelId> remaining;
                        remaining.reserve(qlabels.size());
                        std::set_difference(qlabels.begin(), qlabels.end(),
                                            best_pivot.begin(), best_pivot.end(),
                                            std::back_inserter(remaining));
                        std::vector<fibi::NodeId> next;
                        for (auto l : remaining) {
                            const auto& il = il_store.get(l);
                            next.clear();
                            next.reserve(std::min(cand.size(), il.size()));
                            size_t a = 0, b = 0;
                            while (a < cand.size() && b < il.size()) {
                                if      (cand[a] == il[b]) { next.push_back(cand[a]); a++; b++; }
                                else if (cand[a] <  il[b])   a++;
                                else                          b++;
                            }
                            cand.swap(next);
                            if (cand.empty()) break;
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_cond);
                            ws.timers->scan_ns           += d;
                            ws.timers->scan_condition_ns += d;
                        }
                    }
                    if (!cand.empty()) {
                        std::vector<std::pair<fibi::NodeId, float>> il_topL;
                        {
                            auto t_pq = hrc_now_if(ws.timers != nullptr);
                            pq_bruteforce_topL(pq, ws.dist_table.data(), cand, (uint32_t)L, il_topL);
                            if (ws.timers) {
                                uint64_t d = ns_since(t_pq);
                                ws.timers->scan_ns         += d;
                                ws.timers->scan_compute_ns += d;
                            }
                        }
                        if (merged_topL.empty()) merged_topL = std::move(il_topL);
                        else {
                            auto t_m = hrc_now_if(ws.timers != nullptr);
                            merge_two_topR(merged_topL, il_topL, (uint32_t)args.rerank_r);
                            if (ws.timers) ws.timers->others_ns += ns_since(t_m);
                        }
                    }
                }
                // ---- cache=2: exact-query cache path (additive) ----
                // Only fires when args.cache_enable == 2. Keyed by the full
                // sorted query label set; cache value is the same set of
                // candidates the legacy fallback would produce, so no
                // std::includes post-filter is needed on hit.
                if (!used_pivot && args.cache_enable == 2) {
                    used_eq = true;
                    scan_path_ran = true;
                    bool hit = false;
                    {
                        auto t_h = hrc_now_if(ws.timers != nullptr);
                        std::lock_guard<std::mutex> lk(eq_mutex);
                        auto it = eq_cache.find(query_labels[q]);
                        if (it != eq_cache.end()) {
                            cand = it->second;
                            hit = true;
                            cache_hits++;
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_h);
                            ws.timers->hash_check_ns += d;
                            ws.timers->scan_cache_ns += d;
                        }
                    }
                    if (!hit) {
                        auto t_int = hrc_now_if(ws.timers != nullptr);
                        auto computed = il_store.intersect(query_labels[q]);
                        std::lock_guard<std::mutex> lk(eq_mutex);
                        auto [it, inserted] = eq_cache.emplace(query_labels[q], std::move(computed));
                        cand = it->second;
                        if (inserted) cache_misses++;
                        else          cache_hits++;
                        if (ws.timers) {
                            uint64_t d = ns_since(t_int);
                            ws.timers->scan_ns            += d;
                            ws.timers->scan_cache_miss_ns += d;
                        }
                    }
                    if (!cand.empty()) {
                        std::vector<std::pair<fibi::NodeId, float>> il_topL;
                        {
                            auto t_pq = hrc_now_if(ws.timers != nullptr);
                            pq_bruteforce_topL(pq, ws.dist_table.data(), cand, (uint32_t)L, il_topL);
                            if (ws.timers) {
                                uint64_t d = ns_since(t_pq);
                                ws.timers->scan_ns         += d;
                                ws.timers->scan_compute_ns += d;
                            }
                        }
                        if (merged_topL.empty()) merged_topL = std::move(il_topL);
                        else {
                            auto t_m = hrc_now_if(ws.timers != nullptr);
                            merge_two_topR(merged_topL, il_topL, (uint32_t)args.rerank_r);
                            if (ws.timers) ws.timers->others_ns += ns_since(t_m);
                        }
                    }
                }
                // ---- cache=3: hierarchical subset-lookup cache (additive) ----
                // Only fires when args.cache_enable == 3. Lookup order:
                //   1) exact Q in sub_cache              -> use as-is
                //   2) any size-3 subset of Q (n>=4)     -> seed + sorted-merge filter remaining
                //   3) any size-2 subset of Q (n>=3)     -> seed + sorted-merge filter remaining
                //   4) cold intersect over Q
                // Steps 2/3/4 all insert sub_cache[Q] = exact-Q answer, so the
                // next identical query always hits step 1.
                if (!used_pivot && !used_eq && args.cache_enable == 3) {
                    used_sub = true;
                    scan_path_ran = true;
                    const auto& qlabels = query_labels[q];
                    const size_t nq = qlabels.size();
                    bool produced = false;
                    bool needs_filter = false;
                    std::vector<fibi::LabelId> seed_key;

                    bool already_in_cache = false;
                    // Step 1: exact lookup
                    {
                        auto t_h = hrc_now_if(ws.timers != nullptr);
                        std::lock_guard<std::mutex> lk(sub_mutex);
                        auto it = sub_cache.find(qlabels);
                        if (it != sub_cache.end()) {
                            cand = it->second;
                            cache_hits++;
                            produced = true;
                            already_in_cache = true;
                            sub_cache_touch(qlabels);
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_h);
                            ws.timers->hash_check_ns += d;
                            ws.timers->scan_cache_ns += d;
                        }
                    }

                    // Step 2: triples (only if no exact hit and n >= 4)
                    if (!produced && nq >= 4) {
                        auto t_h = hrc_now_if(ws.timers != nullptr);
                        std::lock_guard<std::mutex> lk(sub_mutex);
                        std::vector<fibi::LabelId> sub3(3);
                        bool found = false;
                        for (size_t i = 0; i < nq && !found; i++) {
                            sub3[0] = qlabels[i];
                            for (size_t j = i + 1; j < nq && !found; j++) {
                                sub3[1] = qlabels[j];
                                for (size_t k = j + 1; k < nq && !found; k++) {
                                    sub3[2] = qlabels[k];
                                    auto it = sub_cache.find(sub3);
                                    if (it != sub_cache.end()) {
                                        cand = it->second;
                                        seed_key = sub3;
                                        found = true;
                                        sub_cache_touch(sub3);
                                    }
                                }
                            }
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_h);
                            ws.timers->hash_check_ns += d;
                            ws.timers->scan_cache_ns += d;
                        }
                        if (found) { produced = true; needs_filter = true; cache_hits++; }
                    }

                    // Step 3: pairs (only if no triple hit and n >= 3)
                    if (!produced && nq >= 3) {
                        auto t_h = hrc_now_if(ws.timers != nullptr);
                        std::lock_guard<std::mutex> lk(sub_mutex);
                        std::vector<fibi::LabelId> sub2(2);
                        bool found = false;
                        for (size_t i = 0; i < nq && !found; i++) {
                            sub2[0] = qlabels[i];
                            for (size_t j = i + 1; j < nq && !found; j++) {
                                sub2[1] = qlabels[j];
                                auto it = sub_cache.find(sub2);
                                if (it != sub_cache.end()) {
                                    cand = it->second;
                                    seed_key = sub2;
                                    found = true;
                                    sub_cache_touch(sub2);
                                }
                            }
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_h);
                            ws.timers->hash_check_ns += d;
                            ws.timers->scan_cache_ns += d;
                        }
                        if (found) { produced = true; needs_filter = true; cache_hits++; }
                    }

                    // Step 4: full miss — cold intersect, no filter needed.
                    // Insert under the lock and use the `inserted` flag to
                    // adjudicate concurrent races on the same Q (mirrors the
                    // accounting cache=2 does at its emplace site).
                    if (!produced) {
                        auto t_int = hrc_now_if(ws.timers != nullptr);
                        auto computed = il_store.intersect(qlabels);
                        if (ws.timers) {
                            uint64_t d = ns_since(t_int);
                            ws.timers->scan_ns            += d;
                            ws.timers->scan_cache_miss_ns += d;
                        }
                        std::lock_guard<std::mutex> lk(sub_mutex);
                        // We need the cold-intersect result regardless of
                        // whether the cache accepts the entry, so we save a
                        // copy first; sub_cache_emplace_tracked may reject
                        // the entry under a tight budget.
                        auto cold_result = computed;
                        auto [it, inserted] = sub_cache_emplace_tracked(qlabels, std::move(computed));
                        if (it != sub_cache.end()) {
                            cand = it->second;
                            if (inserted) cache_misses++;
                            else          cache_hits++;
                            already_in_cache = true;
                        } else {
                            // Cache rejected the entry (won't fit even after
                            // evict-all). Still serve the query from the
                            // cold-computed answer; just don't cache.
                            cand = std::move(cold_result);
                            cache_misses++;
                            already_in_cache = true;  // skip the later promote
                        }
                        produced = true;
                    }

                    // Steps 2/3 only: narrow the seed to the exact-Q answer
                    // by sorted-merge against the remaining labels.
                    if (needs_filter) {
                        auto t_cond = hrc_now_if(ws.timers != nullptr);
                        std::vector<fibi::LabelId> remaining;
                        remaining.reserve(qlabels.size());
                        std::set_difference(qlabels.begin(), qlabels.end(),
                                            seed_key.begin(), seed_key.end(),
                                            std::back_inserter(remaining));
                        std::vector<fibi::NodeId> next;
                        for (auto l : remaining) {
                            const auto& il = il_store.get(l);
                            next.clear();
                            next.reserve(std::min(cand.size(), il.size()));
                            size_t a = 0, b = 0;
                            while (a < cand.size() && b < il.size()) {
                                if      (cand[a] == il[b]) { next.push_back(cand[a]); a++; b++; }
                                else if (cand[a] <  il[b])   a++;
                                else                          b++;
                            }
                            cand.swap(next);
                            if (cand.empty()) break;
                        }
                        if (ws.timers) {
                            uint64_t d = ns_since(t_cond);
                            ws.timers->scan_ns           += d;
                            ws.timers->scan_condition_ns += d;
                        }
                    }

                    // Promote the now-exact-Q answer into the cache for any
                    // path that derived it (steps 2/3/4). Step 1 already had
                    // it, so we only emplace when not an exact hit.
                    if (!already_in_cache) {
                        std::lock_guard<std::mutex> lk(sub_mutex);
                        sub_cache_emplace_tracked(qlabels, cand);
                    }


                    if (!cand.empty()) {
                        std::vector<std::pair<fibi::NodeId, float>> il_topL;
                        {
                            auto t_pq = hrc_now_if(ws.timers != nullptr);
                            pq_bruteforce_topL(pq, ws.dist_table.data(), cand, (uint32_t)L, il_topL);
                            if (ws.timers) {
                                uint64_t d = ns_since(t_pq);
                                ws.timers->scan_ns         += d;
                                ws.timers->scan_compute_ns += d;
                            }
                        }
                        if (merged_topL.empty()) merged_topL = std::move(il_topL);
                        else {
                            auto t_m = hrc_now_if(ws.timers != nullptr);
                            merge_two_topR(merged_topL, il_topL, (uint32_t)args.rerank_r);
                            if (ws.timers) ws.timers->others_ns += ns_since(t_m);
                        }
                    }
                }
                if (!used_pivot && !used_eq && !used_sub) {
                    run_il_fallback_legacy();
                }
            }

            {
                auto t_t = hrc_now_if(ws.timers != nullptr);
                truncate_to_R(merged_topL, (uint32_t)args.rerank_r);
                if (ws.timers) ws.timers->others_ns += ns_since(t_t);
            }
            if (!merged_topL.empty()) {
                auto* rctx = base_reader.get_context();
                auto t_rk = hrc_now_if(ws.timers != nullptr);
                fibi::rerank_topk(base_reader, rctx, qvec, (uint32_t)dim,
                                  merged_topL, (uint32_t)args.K,
                                  ws,
                                  result_ids.data() + q * args.K,
                                  result_dists.data() + q * args.K,
                                  (uint32_t)args.rerank_r);
                if (ws.timers) {
                    uint64_t d = ns_since(t_rk);
                    ws.timers->_rerank_span_ns = d;
                    // rerank rolls into TOTAL `others` so the 5 TOTAL buckets close.
                    ws.timers->others_ns      += d;
                    // Mirror into inner panel(s) of whichever path produced
                    // the candidates. For overlap (both ran) the same value
                    // appears in both panels — readers must not add them.
                    if (graph_path_ran) ws.timers->graph_rerank_ns = d;
                    if (scan_path_ran)  ws.timers->scan_rerank_ns  = d;
                }
            }

            // ---- Profile-mode finalize ----
            if (args.profile) {
                fibi::ProfileTimers* t = ws.timers;
                t->total_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  HRC::now() - t_q0).count();
                // graph_others_ns = graph_ns - sum(measured graph inner buckets).
                uint64_t g_inner = t->graph_csr_ns + t->graph_ssd_ns
                                 + t->graph_compute_ns + t->graph_condition_ns
                                 + t->graph_rerank_ns;
                t->graph_others_ns = (t->graph_ns > g_inner) ? (t->graph_ns - g_inner) : 0;
                // scan_others_ns: scan_ns − (cache + ssd + compute + condition + rerank).
                // The intersect/union/get work was added to scan_others_ns at
                // measurement time; here we ensure non-negative under the new
                // post-rerank attribution by subtracting any rerank that was
                // mirrored in.
                // No further adjustment needed for scan_others — accumulated as we go.
                ws.timers = nullptr;  // detach so subsequent legacy callers (if any) are unaffected
            }

            // ---- Flush policy: count this query and, every flush_interval
            // queries, take sub_mutex and clear the entire cache. ----
            if (eviction_active && args.eviction_policy == "flush"
                && args.flush_interval > 0) {
                uint64_t c = query_counter.fetch_add(1, std::memory_order_relaxed) + 1;
                if (c % args.flush_interval == 0) {
                    std::lock_guard<std::mutex> lk(sub_mutex);
                    sub_cache.clear();
                    sub_cache_bytes = 0;
                    flush_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        auto run_group = [&](const std::vector<size_t>& idx) -> double {
            if (idx.empty()) return 0.0;
            auto t0 = std::chrono::high_resolution_clock::now();
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < idx.size(); i++) process_one(idx[i]);
            auto t1 = std::chrono::high_resolution_clock::now();
            return (double)std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        };

        double t_a_ms = run_group(a_idx);
        double t_b_ms = run_group(b_idx);
        double t_c_ms = run_group(c_idx);
        double total_ms = t_a_ms + t_b_ms + t_c_ms;

        auto recall_for = [&](const std::vector<size_t>& idx) -> float {
            if (idx.empty()) return 0.0f;
            uint64_t correct = 0, total = 0;
            for (auto q : idx) {
                std::set<uint32_t> gs;
                for (int k = 0; k < args.K; k++)
                    if (gt[q][k].id != UINT32_MAX) gs.insert(gt[q][k].id);
                for (int k = 0; k < args.K; k++) {
                    uint32_t r = result_ids[q * args.K + k];
                    if (r != UINT32_MAX && gs.count(r)) correct++;
                }
                total += gs.size();
            }
            return total ? 100.0f * (float)correct / (float)total : 0.0f;
        };
        auto qps_for = [&](size_t n, double ms) -> double {
            return (ms > 0.0) ? 1000.0 * (double)n / ms : 0.0;
        };

        float ra = recall_for(a_idx);
        float rb = recall_for(b_idx);
        float rc = recall_for(c_idx);
        float total = compute_recall(gt, result_ids, nq, (size_t)args.K);
        double total_qps = qps_for(nq, total_ms);
        double qa = qps_for(a_idx.size(), t_a_ms);
        double qb = qps_for(b_idx.size(), t_b_ms);
        double qc = qps_for(c_idx.size(), t_c_ms);

        std::cout << "\nL=" << L << "  total_time=" << (uint64_t)total_ms
                  << "ms  total_qps=" << total_qps
                  << "\n  Group A: n=" << a_idx.size()
                  << " time=" << (uint64_t)t_a_ms << "ms"
                  << " qps="  << qa
                  << " recall=" << ra
                  << "\n  Group B: n=" << b_idx.size()
                  << " time=" << (uint64_t)t_b_ms << "ms"
                  << " qps="  << qb
                  << " recall=" << rb
                  << "\n  Group C: n=" << c_idx.size()
                  << " time=" << (uint64_t)t_c_ms << "ms"
                  << " qps="  << qc
                  << " recall=" << rc
                  << "\n  TOTAL recall: " << total << std::endl;
        if (args.scenario == "containment" && args.cache_enable) {
            uint32_t h = cache_hits.load();
            uint32_t m = cache_misses.load();
            double hit_rate = 100.0 * (double)h / (double)std::max(1u, h + m);
            // Approximate in-memory footprint: sum of (key buffer + value
            // buffer) bytes across all entries. Ignores unordered_map's
            // bucket array and node overhead — those are O(size) but tiny
            // compared to the value buffers (NodeId lists).
            auto cache_bytes = [](const auto& m) -> size_t {
                size_t total = 0;
                for (const auto& kv : m) {
                    total += kv.first.capacity()
                             * sizeof(typename std::remove_reference<decltype(kv.first)>::type::value_type);
                    total += kv.second.capacity()
                             * sizeof(typename std::remove_reference<decltype(kv.second)>::type::value_type);
                }
                return total;
            };
            size_t sz =
                (args.cache_enable == 3) ? sub_cache.size() :
                (args.cache_enable == 2) ? eq_cache.size()  :
                                           ic_cache.size();
            size_t bytes =
                (args.cache_enable == 3) ? cache_bytes(sub_cache) :
                (args.cache_enable == 2) ? cache_bytes(eq_cache)  :
                                           cache_bytes(ic_cache);
            double mem_gb = (double)bytes / (1024.0 * 1024.0 * 1024.0);
            double mem_mb = (double)bytes / (1024.0 * 1024.0);
            const char* tag =
                (args.cache_enable == 3) ? "subset"       :
                (args.cache_enable == 2) ? "exact-query"  :
                                           "intersect";
            std::cout << "- Containment " << tag << " cache: size=" << sz
                      << " mem=" << mem_gb << " GB (" << mem_mb << " MB)"
                      << " hits=" << h << " misses=" << m
                      << " hit_rate=" << hit_rate << "%";
            if (eviction_active) {
                std::cout << " evictions=" << evictions.load()
                          << " policy=" << args.eviction_policy
                          << " budget_bytes=" << args.cache_max_bytes;
                if (args.eviction_policy == "flush") {
                    std::cout << " flush_interval=" << args.flush_interval
                              << " flushes=" << flush_count.load();
                }
            }
            std::cout << std::endl;
        }

        rout << L << "," << ra << "," << rb << "," << rc << ","
             << total << "," << total_qps << ","
             << args.use_ung << "," << args.cache_enable << "," << args.scenario << "\n";

        // ---- Profile CSV dump (after all run_group iterations for this L) ----
        if (args.profile) {
            auto us = [](uint64_t ns) {
                return (double)ns / 1000.0;
            };
            // Per-query recall in [0, 100].
            auto per_query_recall = [&](size_t q) -> float {
                std::set<uint32_t> gs;
                for (int k = 0; k < args.K; k++)
                    if (gt[q][k].id != UINT32_MAX) gs.insert(gt[q][k].id);
                if (gs.empty()) return 0.0f;
                uint32_t correct = 0;
                for (int k = 0; k < args.K; k++) {
                    uint32_t r = result_ids[q * args.K + k];
                    if (r != UINT32_MAX && gs.count(r)) correct++;
                }
                return 100.0f * (float)correct / (float)gs.size();
            };
            for (size_t q = 0; q < nq; q++) {
                const fibi::ProfileTimers& tt = per_query_timers[q];
                pout << L << "," << q << "," << args.scenario << ","
                     << us(tt.total_ns) << "," << per_query_recall(q) << ","
                     << us(tt.routing_ns) << "," << us(tt.hash_check_ns) << ","
                     << us(tt.graph_ns) << "," << us(tt.scan_ns) << ","
                     << us(tt.others_ns) << ","
                     << us(tt.graph_csr_ns) << "," << us(tt.graph_ssd_ns) << ","
                     << us(tt.graph_compute_ns) << "," << us(tt.graph_condition_ns) << ","
                     << us(tt.graph_rerank_ns) << "," << us(tt.graph_others_ns) << ","
                     << us(tt.scan_cache_ns) << "," << us(tt.scan_ssd_ns) << ","
                     << us(tt.scan_compute_ns) << "," << us(tt.scan_condition_ns) << ","
                     << us(tt.scan_rerank_ns) << "," << us(tt.scan_cache_miss_ns) << ","
                     << us(tt.scan_others_ns)
                     << "\n";
            }
            pout.flush();
            std::cout << "  [profile] wrote " << nq << " rows for L=" << L
                      << " to " << args.profile_csv << std::endl;
        }
    }

    std::cout << "\nDone. Results -> " << args.result_path << std::endl;
    if (args.profile) std::cout << "Profile rows -> " << args.profile_csv << std::endl;
    return 0;
}
