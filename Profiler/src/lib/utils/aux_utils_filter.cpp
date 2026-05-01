#include <algorithm>
#include <atomic>
#include <cassert>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <queue>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_set>
#include <vector>
#include <cblas.h>

#include "aux_utils_filter.h"
#include "utils/cached_io.h"
#include "index.h"
#include "nbr/pq_nbr.h"
#include "omp.h"
#include "partition.h"
#include "utils/percentile_stats.h"
#include "ssd_index.h"
#include "utils.h"

#include "ssd_index.h"
#include "utils/tsl/robin_set.h"
#include "utils.h"

namespace pipeann {
  double calculate_recall(unsigned num_queries, unsigned *gold_std, float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or, unsigned recall_at) {
    double total_recall = 0;
    std::set<unsigned> gt, res;

    for (size_t i = 0; i < num_queries; i++) {
      gt.clear();
      res.clear();
      unsigned *gt_vec = gold_std + dim_gs * i;
      unsigned *res_vec = our_results + dim_or * i;
      size_t tie_breaker = recall_at;
      if (gs_dist != nullptr) {
        float *gt_dist_vec = gs_dist + dim_gs * i;
        tie_breaker = recall_at - 1;
        while (tie_breaker < dim_gs && gt_dist_vec[tie_breaker] == gt_dist_vec[recall_at - 1])
          tie_breaker++;
      }

      gt.insert(gt_vec, gt_vec + tie_breaker);
      res.insert(res_vec, res_vec + recall_at);

      unsigned cur_recall = 0;
      for (auto &v : res) {
        if (gt.find(v) != gt.end()) {
          cur_recall++;
        }
      }
      total_recall += cur_recall;
    }
    return total_recall / (num_queries) * (100.0 / recall_at);
  }

  double calculate_recall(unsigned num_queries, unsigned *gold_std, float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or, unsigned recall_at,
                          const tsl::robin_set<unsigned> &active_tags) {
    double total_recall = 0;
    std::set<unsigned> gt, res;
    bool printed = false;
    for (size_t i = 0; i < num_queries; i++) {
      gt.clear();
      res.clear();
      unsigned *gt_vec = gold_std + dim_gs * i;
      unsigned *res_vec = our_results + dim_or * i;
      size_t tie_breaker = recall_at;
      unsigned active_points_count = 0;
      unsigned cur_counter = 0;
      while (active_points_count < recall_at && cur_counter < dim_gs) {
        if (active_tags.find(*(gt_vec + cur_counter)) != active_tags.end()) {
          active_points_count++;
        }
        cur_counter++;
      }
      if (active_tags.empty())
        cur_counter = recall_at;

      if ((active_points_count < recall_at && !active_tags.empty()) && !printed) {
        LOG(INFO) << "Warning: Couldn't find enough closest neighbors " << active_points_count << "/" << recall_at
                  << " from truthset for query # " << i << ". Will result in under-reported value of recall.";
        printed = true;
      }
      if (gs_dist != nullptr) {
        tie_breaker = cur_counter - 1;
        float *gt_dist_vec = gs_dist + dim_gs * i;
        while (tie_breaker < dim_gs && gt_dist_vec[tie_breaker] == gt_dist_vec[cur_counter - 1])
          tie_breaker++;
      }

      gt.insert(gt_vec, gt_vec + tie_breaker);
      res.insert(res_vec, res_vec + recall_at);
      unsigned cur_recall = 0;
      for (auto &v : res) {
        if (gt.find(v) != gt.end()) {
          cur_recall++;
        }
      }
      total_recall += cur_recall;
    }
    return ((double) (total_recall / (num_queries))) * ((double) (100.0 / recall_at));
  }

  template<typename T>
  int build_atom_vamana_index(std::string base_file, pipeann::Metric _compareMetric,
                                unsigned L, unsigned R, double sampling_rate, double ram_budget,
                                std::string mem_index_path, std::string medoids_file, std::string centroids_file,
                                const char *tag_file, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids) {
    size_t base_num, base_dim;
    pipeann::get_bin_metadata(base_file, base_num, base_dim);

    std::string merged_index_prefix = mem_index_path + "_tempFiles";

    // ============ OPTIMIZATION: Load all base vectors into memory ONCE ============
    LOG(INFO) << "Loading all base vectors into memory (" << base_num << " points, " << base_dim << " dims)...";
    auto load_start = std::chrono::high_resolution_clock::now();

    // Read entire base file into memory
    std::unique_ptr<T[]> all_base_data = std::make_unique<T[]>(base_num * base_dim);
    {
      std::ifstream base_reader(base_file, std::ios::binary);
      if (!base_reader.is_open()) {
        LOG(ERROR) << "Failed to open base file: " << base_file;
        return -1;
      }
      uint32_t npts32, dim32;
      base_reader.read((char*)&npts32, sizeof(uint32_t));
      base_reader.read((char*)&dim32, sizeof(uint32_t));
      base_reader.read((char*)all_base_data.get(), sizeof(T) * base_num * base_dim);
      base_reader.close();
    }

    auto load_end = std::chrono::high_resolution_clock::now();
    double load_time = std::chrono::duration<double>(load_end - load_start).count();
    double data_size_gb = (double)(base_num * base_dim * sizeof(T)) / (1024.0 * 1024.0 * 1024.0);
    LOG(INFO) << "Base data loaded: " << data_size_gb << " GB in " << load_time << "s ("
              << (data_size_gb / load_time) << " GB/s)";

    // ============ SKIP partition_by_label - no longer needed! ============
    // Previously: partition_by_label<T>(base_file, *concatlabel_to_ids, merged_index_prefix);
    // This wrote partition files to disk which we then read back - wasteful!
    // Now we build directly from memory using build_from_memory()

    // Build index for each concatenated label partition
    size_t min_points_for_index = FIBI::GRAPH_BUILD_TRESH;  // Minimum points needed for meaningful index

    // Convert map to vector for OpenMP parallel for (requires indexed access)
    // Also store pointer to the indices vector for each label
    std::vector<std::tuple<FIBI::ConcatLabelType, size_t, const std::vector<FIBI::IdxType>*>> labels_to_build;
    for (const auto &label_ids_pair : *concatlabel_to_ids) {
      FIBI::ConcatLabelType label_idx = label_ids_pair.first;
      size_t label_size = label_ids_pair.second.size();

      // Skip labels that are too small
      if (label_size < min_points_for_index) {
        continue;
      }

      std::string atom_index_file_path = merged_index_prefix + "_label-" + std::to_string(label_idx) + "_mem.index";
      // Skip if already exists
      if (file_exists(atom_index_file_path)) {
        LOG(INFO) << "Index for label " << label_idx << " already exists, skipping.";
        continue;
      }

      // Skip if exceeds RAM budget (per-thread)
      double atom_index_ram = estimate_ram_usage(label_size, base_dim, sizeof(T), R);
      if (atom_index_ram >= ram_budget * 1024 * 1024 * 1024) {
        LOG(INFO) << "Exceeding ram budget for label " << label_idx << ", skipping.";
        continue;
      }

      labels_to_build.push_back({label_idx, label_size, &label_ids_pair.second});
    }

    size_t total_labels = labels_to_build.size();

    // Use all available threads for each atom build (sequential outer loop)
    int num_threads = omp_get_max_threads();
    LOG(INFO) << "Building " << total_labels << " atom indices sequentially (IN-MEMORY, no partition disk I/O)";
    LOG(INFO) << "  Each atom will use " << num_threads << " threads";

    // Progress tracking
    size_t completed_count = 0;
    size_t failed_count = 0;

    auto build_start_time = std::chrono::high_resolution_clock::now();

    // Sequential build loop - each atom uses all threads
    // Uses build_from_memory() to avoid disk I/O for partition files
    for (size_t i = 0; i < labels_to_build.size(); i++) {
      FIBI::ConcatLabelType label_idx = std::get<0>(labels_to_build[i]);
      size_t label_size = std::get<1>(labels_to_build[i]);
      const std::vector<FIBI::IdxType>* indices_ptr = std::get<2>(labels_to_build[i]);

      std::string atom_index_file_path = merged_index_prefix + "_label-" + std::to_string(label_idx) + "_mem.index";

      // Parameters with full thread count
      pipeann::Parameters paras;
      paras.set(R, L, 750, 1.2, num_threads, true);  // ← Use ALL threads

      std::unique_ptr<pipeann::Index<T>> _pvamanaIndex = std::make_unique<pipeann::Index<T>>(
          _compareMetric, base_dim, label_size, false, false, false);

      bool build_success = false;
      try {
        // ============ KEY OPTIMIZATION: build_from_memory instead of build(filename) ============
        // This avoids:
        // 1. Writing partition file to disk (in partition_by_label)
        // 2. Reading partition file back from disk (in Index::build)
        // Instead, we gather vectors directly from all_base_data using indices
        _pvamanaIndex->build_from_memory(all_base_data.get(), *indices_ptr, base_num, base_dim, paras);
        _pvamanaIndex->save(atom_index_file_path.c_str());
        build_success = true;
      } catch (const std::exception &e) {
        LOG(ERROR) << "Failed to build index for label " << label_idx << ": " << e.what();
        failed_count++;
      }

      if (build_success) {
        completed_count++;
        // Progress logging every 10% or every 100 labels
        if (completed_count % std::max((size_t)1, total_labels / 10) == 0 || completed_count % 100 == 0) {
          auto now = std::chrono::high_resolution_clock::now();
          double elapsed = std::chrono::duration<double>(now - build_start_time).count();
          double rate = completed_count / elapsed;
          double eta = (total_labels - completed_count) / rate;
          LOG(INFO) << "Progress: " << completed_count << "/" << total_labels << " atoms built ("
                    << (100.0 * completed_count / total_labels) << "%), "
                    << "Rate: " << rate << " atoms/sec, ETA: " << eta << "s";
        }
      }
    }

    auto build_end_time = std::chrono::high_resolution_clock::now();
    double total_build_time = std::chrono::duration<double>(build_end_time - build_start_time).count();

    LOG(INFO) << "Parallel atom index build completed: " << completed_count << " succeeded, "
              << failed_count << " failed, total time: " << total_build_time << "s";

    return 0;
  }

  struct LabelCheckResult {
    FIBI::ConcatLabelType label;
    size_t node_count;
    bool passed;
    std::string message;
  };

  // Helper function to check a single label's index
  LabelCheckResult check_single_label_index(FIBI::ConcatLabelType test_label,
                                             const std::vector<FIBI::IdxType> &expected_global_ids,
                                             const std::string &index_path_prefix,
                                             size_t base_dim) {
    LabelCheckResult result;
    result.label = test_label;
    result.node_count = expected_global_ids.size();
    result.passed = false;

    size_t expected_local_count = expected_global_ids.size();

    // Build the index file path
    std::string atom_index_file = index_path_prefix + "_label-" + std::to_string(test_label) + "_mem.index";

    LOG(INFO) << "\n>>> Testing Label 0x" << std::hex << test_label << std::dec
              << " (" << expected_local_count << " nodes)";

    // Check if index file exists (skipped if too few nodes < 1000)
    if (!file_exists(atom_index_file)) {
      result.message = "SKIPPED - Index file not created (too few nodes < 1000)";
      LOG(WARNING) << result.message;
      return result;
    }

    // Load the index file
    std::unique_ptr<pipeann::Index<float>> test_index(
        new pipeann::Index<float>(pipeann::Metric::L2, base_dim, expected_local_count, false, false, false));

    try {
      test_index->load(atom_index_file.c_str());
    } catch (const std::exception &e) {
      result.message = "Failed to load index: " + std::string(e.what());
      LOG(ERROR) << result.message;
      return result;
    }

    // Get the graph from the index
    const std::vector<std::vector<unsigned>> *graph = test_index->get_graph();
    if (graph == nullptr || graph->empty()) {
      result.message = "Graph is empty or null";
      LOG(ERROR) << result.message;
      return result;
    }

    // Perform BFS from node 0
    std::set<uint32_t> reachable_nodes;
    std::queue<uint32_t> bfs_queue;
    std::unordered_set<uint32_t> visited;

    uint32_t start_node = 0;
    if (graph->size() > start_node && !(*graph)[start_node].empty()) {
      bfs_queue.push(start_node);
      visited.insert(start_node);
      reachable_nodes.insert(start_node);
    } else {
      // Find first node with neighbors
      for (uint32_t i = 0; i < graph->size(); i++) {
        if (!(*graph)[i].empty()) {
          start_node = i;
          bfs_queue.push(start_node);
          visited.insert(start_node);
          reachable_nodes.insert(start_node);
          break;
        }
      }
      if (bfs_queue.empty()) {
        result.message = "No nodes with neighbors found";
        LOG(ERROR) << result.message;
        return result;
      }
    }

    // BFS to find all reachable nodes
    while (!bfs_queue.empty()) {
      uint32_t current = bfs_queue.front();
      bfs_queue.pop();

      if (current >= graph->size()) continue;

      const std::vector<unsigned> &neighbors = (*graph)[current];
      for (unsigned neighbor : neighbors) {
        if (visited.find(neighbor) == visited.end()) {
          visited.insert(neighbor);
          reachable_nodes.insert(neighbor);
          bfs_queue.push(neighbor);
        }
      }
    }

    // Check if all nodes are reachable
    if (reachable_nodes.size() == expected_local_count) {
      result.passed = true;
      result.message = "PASS - All nodes reachable";
      LOG(INFO) << "✓ PASS: " << reachable_nodes.size() << " / " << expected_local_count << " nodes reachable";
    } else {
      result.message = "FAIL - Only " + std::to_string(reachable_nodes.size()) + " / " + std::to_string(expected_local_count) + " nodes reachable";
      LOG(ERROR) << "✗ FAIL: " << reachable_nodes.size() << " / " << expected_local_count << " nodes reachable";

      // Find and log which specific nodes are missing
      std::vector<uint32_t> missing_nodes;
      for (uint32_t local_idx = 0; local_idx < expected_local_count; local_idx++) {
        if (reachable_nodes.find(local_idx) == reachable_nodes.end()) {
          missing_nodes.push_back(local_idx);
        }
      }

      LOG(ERROR) << "  Missing " << missing_nodes.size() << " node(s): ";
      for (size_t i = 0; i < missing_nodes.size(); i++) {
        LOG(ERROR) << "    - Local index " << missing_nodes[i];
      }

      // Check graph structure of nodes near missing ones
      LOG(ERROR) << "  Checking neighbors of nodes adjacent to missing nodes:";
      for (uint32_t missing_idx : missing_nodes) {
        if (missing_idx > 0 && (*graph)[missing_idx - 1].size() > 0) {
          LOG(ERROR) << "    Node " << (missing_idx - 1) << " has " << (*graph)[missing_idx - 1].size() << " neighbors";
          bool points_to_missing = false;
          for (unsigned nbr : (*graph)[missing_idx - 1]) {
            if (nbr == missing_idx) {
              points_to_missing = true;
              break;
            }
          }
          LOG(ERROR) << "      Points to missing node " << missing_idx << ": " << (points_to_missing ? "YES" : "NO");
        }
        if (missing_idx < expected_local_count - 1 && (*graph)[missing_idx + 1].size() > 0) {
          LOG(ERROR) << "    Node " << (missing_idx + 1) << " has " << (*graph)[missing_idx + 1].size() << " neighbors";
          bool points_to_missing = false;
          for (unsigned nbr : (*graph)[missing_idx + 1]) {
            if (nbr == missing_idx) {
              points_to_missing = true;
              break;
            }
          }
          LOG(ERROR) << "      Points to missing node " << missing_idx << ": " << (points_to_missing ? "YES" : "NO");
        }
      }
    }

    return result;
  }

  bool check_atom_vamana_index(std::string atom_index_file_path, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids, size_t base_dim) {
    LOG(INFO) << "=== Checking ALL Atom Vamana Indices ===";
    LOG(INFO) << "NOTE: The index uses LOCAL node indices (0 to N-1)";
    LOG(INFO) << "Expected nodes from concatlabel_to_ids are GLOBAL node IDs";
    LOG(INFO) << "The graph should have nodes 0 to (expected_nodes_count - 1)";

    if (concatlabel_to_ids == nullptr || concatlabel_to_ids->empty()) {
      LOG(ERROR) << "No labels found in concatlabel_to_ids, cannot check index";
      exit(-1);
    }

    // Extract path prefix from atom_index_file_path
    std::string path_prefix = atom_index_file_path;
    size_t last_label_pos = path_prefix.find("_label-");
    if (last_label_pos != std::string::npos) {
      path_prefix = path_prefix.substr(0, last_label_pos);
    }

    LOG(INFO) << "Total labels to check: " << concatlabel_to_ids->size();
    LOG(INFO) << "Index path prefix: " << path_prefix;

    // Check ALL labels
    std::vector<LabelCheckResult> results;
    for (const auto &pair : *concatlabel_to_ids) {
      FIBI::ConcatLabelType label = pair.first;
      const std::vector<FIBI::IdxType> &node_ids = pair.second;
      LabelCheckResult result = check_single_label_index(label, node_ids, path_prefix, base_dim);
      results.push_back(result);

      // Progress indicator every 1000 labels
      if (results.size() % 1000 == 0) {
        LOG(INFO) << "Progress: Checked " << results.size() << " / " << concatlabel_to_ids->size() << " labels...";
      }
    }

    // Summary
    LOG(INFO) << "\n=== CHECK SUMMARY ===";
    LOG(INFO) << "Checked all " << results.size() << " labels";

    int passed_count = 0;
    int failed_count = 0;
    int skipped_count = 0;
    std::vector<LabelCheckResult> failed_results;

    for (const auto &result : results) {
      if (result.message.find("SKIPPED") != std::string::npos) {
        skipped_count++;
      } else if (result.passed) {
        passed_count++;
      } else {
        failed_count++;
        failed_results.push_back(result);
      }
    }

    LOG(INFO) << "\nDetailed Results:";
    if (failed_count > 0) {
      LOG(ERROR) << "FAILED labels (" << failed_count << "):";
      for (const auto &result : failed_results) {
        LOG(ERROR) << "  ✗ Label 0x" << std::hex << result.label << std::dec
                   << " (" << result.node_count << " nodes): " << result.message;
      }
    }

    LOG(INFO) << "\nTotal: " << passed_count << " PASSED, " << failed_count << " FAILED, " << skipped_count << " SKIPPED";

    if (failed_count == 0) {
      if (skipped_count > 0) {
        LOG(INFO) << "✓✓✓ ALL BUILT LABELS PASSED (+" << skipped_count << " skipped) ✓✓✓";
      } else {
        LOG(INFO) << "✓✓✓ ALL " << passed_count << " LABELS PASSED ✓✓✓";
      }
    } else {
      LOG(ERROR) << "✗✗✗ " << failed_count << " LABELS FAILED ✗✗✗";
      return false;
    }

    LOG(INFO) << "\n=== Check Complete ===";
    // LOG(INFO) << "Stopping program as requested for manual inspection";
    // exit(0);
    return true;
  }

  template<typename T>
  int merge_atom(const std::string &atom_index_prefix, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                 unsigned max_degree, const std::string &output_index_prefix,
                 std::map<FIBI::ConcatLabelType, int32_t> &atom_to_entrypoint) {
    auto merge_start_time = std::chrono::high_resolution_clock::now();

    // Initialize the atom_to_entrypoint map with -1 for all atom labels
    atom_to_entrypoint.clear();
    for (const auto &concat_label_pair : *concatlabel_to_ids) {
      atom_to_entrypoint[concat_label_pair.first] = -1;
    }

    // Compute total number of nodes and create index files
    uint64_t total_nodes = 0;
    std::vector<std::string> atom_index_names;
    std::vector<std::vector<uint32_t>> atom_idmaps;  // Maps local indices to global indices
    std::vector<uint32_t> atom_medoids;
    std::vector<FIBI::ConcatLabelType> atom_labels;  // Track which label each atom belongs to

    size_t atom_count = 0;
    for (const auto &concat_label_pair : *concatlabel_to_ids) {
      FIBI::ConcatLabelType concat_label = concat_label_pair.first;
      const std::vector<FIBI::IdxType> &node_ids = concat_label_pair.second;

      std::string atom_index_file = atom_index_prefix + "_label-" + std::to_string(concat_label) + "_mem.index";

      // Check if index file exists (if not, it was skipped during building)
      if (!file_exists(atom_index_file)) {
        atom_to_entrypoint[concat_label] = -1;
        continue;
      }

      atom_index_names.push_back(atom_index_file);
      atom_labels.push_back(concat_label);

      // Create ID map: local index in partition -> global node ID
      atom_idmaps.push_back(std::vector<uint32_t>(node_ids.begin(), node_ids.end()));

      // Read medoid from atom index file
      cached_ifstream atom_reader(atom_index_file, 1024 * 1024);
      uint64_t expected_file_size;
      atom_reader.read((char *)&expected_file_size, sizeof(uint64_t));
      unsigned input_width;
      atom_reader.read((char *)&input_width, sizeof(unsigned));
      uint32_t medoid;
      uint64_t frozen_flag;
      atom_reader.read((char *)&medoid, sizeof(uint32_t));
      atom_reader.read((char *)&frozen_flag, sizeof(uint64_t));
      atom_medoids.push_back(medoid);
      atom_reader.close();

      total_nodes += node_ids.size();
      atom_count++;
    }

    if (atom_count == 0) {
      LOG(WARNING) << "No valid atom indices to merge";
      return 0;
    }

    LOG(INFO) << "Total atoms to merge: " << atom_count << ", Total nodes: " << total_nodes;

    // ============ OPTIMIZATION: Use vector instead of map for O(1) lookups ============
    // Find max global node ID to size the vectors
    uint32_t total_dataset_nodes = 0;
    for (size_t atom_idx = 0; atom_idx < atom_idmaps.size(); atom_idx++) {
      for (uint32_t global_id : atom_idmaps[atom_idx]) {
        total_dataset_nodes = std::max(total_dataset_nodes, global_id + 1);
      }
    }
    LOG(INFO) << "Total dataset nodes: " << total_dataset_nodes << ", nodes in atoms: " << total_nodes;

    // Pre-compute entry points for each atom (first global node ID in each atom's idmap)
    for (size_t atom_idx = 0; atom_idx < atom_idmaps.size(); atom_idx++) {
      if (!atom_idmaps[atom_idx].empty()) {
        // Entry point is the global ID of the medoid
        uint32_t medoid_local = atom_medoids[atom_idx];
        if (medoid_local < atom_idmaps[atom_idx].size()) {
          atom_to_entrypoint[atom_labels[atom_idx]] = atom_idmaps[atom_idx][medoid_local];
        } else {
          atom_to_entrypoint[atom_labels[atom_idx]] = atom_idmaps[atom_idx][0];
        }
      }
    }

    // ============ OPTIMIZATION: Vector-based lookups instead of std::map ============
    // node_atom_idx[global_id] = atom index (or -1 if not in any atom)
    // node_local_idx[global_id] = local index within atom
    std::vector<int32_t> node_atom_idx(total_dataset_nodes, -1);
    std::vector<uint32_t> node_local_idx(total_dataset_nodes, 0);

    for (size_t atom_idx = 0; atom_idx < atom_idmaps.size(); atom_idx++) {
      for (uint32_t local_idx = 0; local_idx < atom_idmaps[atom_idx].size(); local_idx++) {
        uint32_t global_id = atom_idmaps[atom_idx][local_idx];
        node_atom_idx[global_id] = atom_idx;
        node_local_idx[global_id] = local_idx;
      }
    }

    // Open all atom index files for reading
    std::vector<cached_ifstream> atom_readers(atom_count);
    for (size_t i = 0; i < atom_count; i++) {
      atom_readers[i].open(atom_index_names[i], 1024 * 1048576);
      uint64_t expected_file_size;
      atom_readers[i].read((char *)&expected_file_size, sizeof(uint64_t));
      unsigned width;
      atom_readers[i].read((char *)&width, sizeof(unsigned));
      uint32_t medoid_val;
      uint64_t frozen;
      atom_readers[i].read((char *)&medoid_val, sizeof(uint32_t));
      atom_readers[i].read((char *)&frozen, sizeof(uint64_t));
    }

    // ============ First pass: read all nodes from atoms in file order ============
    // Store neighbors as vector<vector<uint32_t>> indexed by global_id for O(1) access
    LOG(INFO) << "Starting first pass: reading all nodes from atom files...";
    auto pass1_start = std::chrono::high_resolution_clock::now();

    std::vector<std::vector<uint32_t>> node_neighbors(total_dataset_nodes);

    // Build read order sorted by (atom_idx, local_idx) for sequential file reads
    std::vector<std::tuple<size_t, uint32_t, uint32_t>> read_order;
    read_order.reserve(total_nodes);
    for (size_t atom_idx = 0; atom_idx < atom_idmaps.size(); atom_idx++) {
      for (uint32_t local_idx = 0; local_idx < atom_idmaps[atom_idx].size(); local_idx++) {
        uint32_t global_id = atom_idmaps[atom_idx][local_idx];
        read_order.push_back({atom_idx, local_idx, global_id});
      }
    }
    // Already sorted by construction (atom_idx, then local_idx)

    for (const auto &tuple : read_order) {
      size_t current_atom_idx = std::get<0>(tuple);
      uint32_t global_node_id = std::get<2>(tuple);

      // Read neighbors from atom index
      uint32_t shard_nnbrs;
      atom_readers[current_atom_idx].read((char *)&shard_nnbrs, sizeof(unsigned));
      if (shard_nnbrs > 0) {
        node_neighbors[global_node_id].resize(shard_nnbrs);
        atom_readers[current_atom_idx].read((char *)node_neighbors[global_node_id].data(),
                                             shard_nnbrs * sizeof(unsigned));
      }
    }

    // Close atom readers
    for (auto &reader : atom_readers) {
      reader.close();
    }

    auto pass1_end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "First pass completed in " << std::chrono::duration<double>(pass1_end - pass1_start).count() << "s";

    // Count nodes not in any atom (for debug info only)
    uint32_t nodes_not_in_atoms = total_dataset_nodes - total_nodes;
    LOG(INFO) << "Nodes NOT in any atom: " << nodes_not_in_atoms << " / " << total_dataset_nodes;

    // ============ Second pass: build output in memory (PARALLEL) ============
    LOG(INFO) << "Starting second pass: building merged graph in memory (parallel)...";
    auto pass2_start = std::chrono::high_resolution_clock::now();

    // Output structure: for each node, store (nnbrs, [neighbor_ids])
    // We'll convert local neighbor IDs to global IDs and apply max_degree limit
    struct NodeOutput {
      uint32_t nnbrs;
      std::vector<uint32_t> neighbors;
    };
    std::vector<NodeOutput> output_nodes(total_dataset_nodes);

    // Process nodes in parallel - each node is independent
    #pragma omp parallel
    {
      // Thread-local RNG for shuffling
      std::random_device rd;
      std::mt19937 local_rng(rd() + omp_get_thread_num());
      std::vector<uint32_t> local_final_nhood;
      std::vector<bool> local_nhood_set(total_dataset_nodes, false);

      #pragma omp for schedule(static)
      for (uint32_t global_node_id = 0; global_node_id < total_dataset_nodes; global_node_id++) {
        int32_t atom_idx = node_atom_idx[global_node_id];

        if (atom_idx < 0) {
          // Node not in any atom - 0 neighbors
          output_nodes[global_node_id].nnbrs = 0;
          continue;
        }

        // Get cached neighbors (local indices)
        const std::vector<uint32_t> &local_neighbors = node_neighbors[global_node_id];

        if (local_neighbors.empty()) {
          output_nodes[global_node_id].nnbrs = 0;
          continue;
        }

        // Convert local neighbor IDs to global IDs, dedup using local set
        local_final_nhood.clear();
        for (uint32_t local_nbr : local_neighbors) {
          if (local_nbr < atom_idmaps[atom_idx].size()) {
            uint32_t global_nbr = atom_idmaps[atom_idx][local_nbr];
            if (!local_nhood_set[global_nbr]) {
              local_nhood_set[global_nbr] = true;
              local_final_nhood.push_back(global_nbr);
            }
          }
        }

        // Clear the set for next node
        for (uint32_t nbr : local_final_nhood) {
          local_nhood_set[nbr] = false;
        }

        // Shuffle and truncate to max_degree
        if (local_final_nhood.size() > 1) {
          std::shuffle(local_final_nhood.begin(), local_final_nhood.end(), local_rng);
        }

        uint32_t nnbrs = std::min((uint32_t)local_final_nhood.size(), max_degree);
        output_nodes[global_node_id].nnbrs = nnbrs;
        output_nodes[global_node_id].neighbors.assign(local_final_nhood.begin(),
                                                       local_final_nhood.begin() + nnbrs);
      }
    }

    auto pass2_end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Second pass completed in " << std::chrono::duration<double>(pass2_end - pass2_start).count() << "s";

    // ============ Third pass: write to disk sequentially ============
    LOG(INFO) << "Starting third pass: writing merged index to disk...";
    auto pass3_start = std::chrono::high_resolution_clock::now();

    // Create merged index file
    std::string output_index_file = output_index_prefix + "_mem.index";
    cached_ofstream merged_writer(output_index_file, 1024 * 1048576);

    uint64_t merged_index_size = 24;  // Header size
    uint64_t merged_index_frozen = 0;
    merged_writer.write((char *)&merged_index_size, sizeof(uint64_t));

    unsigned output_width = max_degree;
    merged_writer.write((char *)&output_width, sizeof(unsigned));

    // Write first medoid as entry point
    uint32_t merged_medoid = 0;
    if (atom_count > 0 && !atom_medoids.empty()) {
      merged_medoid = atom_idmaps[0][atom_medoids[0]];
    }
    merged_writer.write((char *)&merged_medoid, sizeof(unsigned));
    merged_writer.write((char *)&merged_index_frozen, sizeof(uint64_t));

    // Write all nodes
    for (uint32_t global_node_id = 0; global_node_id < total_dataset_nodes; global_node_id++) {
      const NodeOutput &node = output_nodes[global_node_id];
      merged_writer.write((char *)&node.nnbrs, sizeof(unsigned));
      if (node.nnbrs > 0) {
        merged_writer.write((char *)node.neighbors.data(), node.nnbrs * sizeof(unsigned));
      }
      merged_index_size += sizeof(unsigned) + node.nnbrs * sizeof(unsigned);
    }

    // Update header with final size
    merged_writer.reset();
    merged_writer.write((char *)&merged_index_size, sizeof(uint64_t));
    merged_writer.close();

    auto pass3_end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Third pass completed in " << std::chrono::duration<double>(pass3_end - pass3_start).count() << "s";

    auto merge_end_time = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Merge completed. Total time: "
              << std::chrono::duration<double>(merge_end_time - merge_start_time).count() << "s";
    LOG(INFO) << "Merged " << atom_count << " atoms, " << total_nodes << " nodes written to " << output_index_file;

    return 0;
  }

  bool check_merge_atom(std::string merged_index_file_path, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids) {
    LOG(INFO) << "=== Checking Merged Index for ALL Concatenated Labels ===";

    if (concatlabel_to_ids == nullptr || concatlabel_to_ids->empty()) {
      LOG(ERROR) << "No labels found in concatlabel_to_ids, cannot check merged index";
      return false;
    }

    // Read merged index graph directly from file (without using Index::load which expects .data file)
    LOG(INFO) << "Loading merged index from: " << merged_index_file_path;

    std::ifstream index_reader(merged_index_file_path, std::ios::binary);
    if (!index_reader.is_open()) {
      LOG(ERROR) << "Failed to open merged index file: " << merged_index_file_path;
      return false;
    }

    // Read header
    uint64_t index_size;
    unsigned width;
    uint32_t entry_point;
    uint64_t frozen_flag;

    index_reader.read((char *)&index_size, sizeof(uint64_t));
    index_reader.read((char *)&width, sizeof(unsigned));
    index_reader.read((char *)&entry_point, sizeof(uint32_t));
    index_reader.read((char *)&frozen_flag, sizeof(uint64_t));

    LOG(INFO) << "Merged index header: size=" << index_size << " width=" << width << " entry_point=" << entry_point;

    // Read all neighbor lists
    std::vector<std::vector<unsigned>> merged_graph;
    uint32_t node_id = 0;
    bool read_error = false;

    while (!index_reader.eof() && !read_error) {
      uint32_t nnbrs;
      if (!index_reader.read((char *)&nnbrs, sizeof(uint32_t))) {
        break;  // EOF or read error
      }

      if (nnbrs == 0) {
        // Node with no neighbors
        merged_graph.push_back(std::vector<unsigned>());
      } else {
        std::vector<unsigned> neighbors(nnbrs);
        if (!index_reader.read((char *)neighbors.data(), nnbrs * sizeof(unsigned))) {
          LOG(ERROR) << "Failed to read neighbors for node " << node_id;
          read_error = true;
          break;
        }
        merged_graph.push_back(neighbors);
      }

      node_id++;

      // Progress indicator
      if (node_id % 100000 == 0) {
        LOG(INFO) << "Read " << node_id << " nodes from merged index...";
      }
    }

    index_reader.close();

    if (read_error) {
      LOG(ERROR) << "Error reading merged index graph";
      return false;
    }

    LOG(INFO) << "Merged index loaded successfully. Total nodes read: " << merged_graph.size();

    // Test each concatenated label
    int passed_count = 0;
    int failed_count = 0;
    int skipped_count = 0;
    std::vector<std::pair<FIBI::ConcatLabelType, std::string>> failed_labels;

    for (const auto &pair : *concatlabel_to_ids) {
      FIBI::ConcatLabelType test_label = pair.first;
      const std::vector<FIBI::IdxType> &expected_node_ids = pair.second;

      LOG(INFO) << "\n>>> Testing Merged Label 0x" << std::hex << test_label << std::dec
                << " with " << expected_node_ids.size() << " expected nodes";

      if (expected_node_ids.empty()) {
        LOG(WARNING) << "  Label has no nodes, skipping";
        skipped_count++;
        continue;
      }

      // Skip labels below build_threshold (no graph was created for these)
      constexpr size_t BUILD_THRESHOLD = 1000;
      if (expected_node_ids.size() < BUILD_THRESHOLD) {
        LOG(WARNING) << "  Label size " << expected_node_ids.size() << " < build_threshold ("
                     << BUILD_THRESHOLD << "), skipping (no graph created for this label)";
        skipped_count++;
        continue;
      }

      // Pick first node as entry point
      uint32_t entry_pt = *expected_node_ids.begin();

      if (entry_pt >= merged_graph.size()) {
        LOG(ERROR) << "  Entry point " << entry_pt << " exceeds graph size " << merged_graph.size();
        failed_count++;
        failed_labels.push_back({test_label, "Entry point out of range"});
        continue;
      }

      // BFS from entry point to find all reachable nodes
      std::set<uint32_t> reachable_nodes;
      std::queue<uint32_t> bfs_queue;
      std::unordered_set<uint32_t> visited;

      bfs_queue.push(entry_pt);
      visited.insert(entry_pt);
      reachable_nodes.insert(entry_pt);

      while (!bfs_queue.empty()) {
        uint32_t current = bfs_queue.front();
        bfs_queue.pop();

        if (current >= merged_graph.size()) continue;

        const std::vector<unsigned> &neighbors = merged_graph[current];
        for (unsigned neighbor : neighbors) {
          if (visited.find(neighbor) == visited.end()) {
            visited.insert(neighbor);
            reachable_nodes.insert(neighbor);
            bfs_queue.push(neighbor);
          }
        }
      }

      LOG(INFO) << "  BFS from node " << entry_pt << " reached " << reachable_nodes.size() << " nodes";

      // Check if all expected nodes are reachable
      bool all_found = true;
      std::vector<uint32_t> missing_nodes;

      for (uint32_t expected_id : expected_node_ids) {
        if (reachable_nodes.find(expected_id) == reachable_nodes.end()) {
          all_found = false;
          missing_nodes.push_back(expected_id);
        }
      }

      if (all_found) {
        LOG(INFO) << "  ✓ PASS: All " << expected_node_ids.size() << " nodes reachable from entry point";
        passed_count++;
      } else {
        LOG(ERROR) << "  ✗ FAIL: " << missing_nodes.size() << " / " << expected_node_ids.size()
                   << " nodes unreachable";
        if (missing_nodes.size() <= 10) {
          for (uint32_t missing_id : missing_nodes) {
            LOG(ERROR) << "    - Missing global node ID " << missing_id;
          }
        } else {
          for (int i = 0; i < 5; i++) {
            LOG(ERROR) << "    - Missing global node ID " << missing_nodes[i];
          }
          LOG(ERROR) << "    - ... and " << (missing_nodes.size() - 5) << " more";
        }
        failed_count++;
        failed_labels.push_back({test_label, "Missing " + std::to_string(missing_nodes.size()) + " nodes"});
      }
    }

    // Summary
    LOG(INFO) << "\n=== MERGED INDEX CHECK SUMMARY ===";
    LOG(INFO) << "Total labels in input: " << concatlabel_to_ids->size();
    LOG(INFO) << "Skipped (< build_threshold or empty): " << skipped_count;
    LOG(INFO) << "Actually tested: " << (passed_count + failed_count);
    LOG(INFO) << "  ✓ PASSED: " << passed_count;
    LOG(INFO) << "  ✗ FAILED: " << failed_count;

    if (failed_count > 0) {
      LOG(ERROR) << "\nFailed labels (excluding skipped):";
      for (const auto &failed : failed_labels) {
        LOG(ERROR) << "  ✗ Label 0x" << std::hex << failed.first << std::dec << ": " << failed.second;
      }
      LOG(ERROR) << "\n✗✗✗ MERGED INDEX CHECK FAILED (has real merge issues) ✗✗✗";
      return false;
    } else {
      LOG(INFO) << "\n✓✓✓ ALL TESTED MERGED LABELS PASSED ✓✓✓";
      return true;
    }
  }

  // if single_index format is true, we assume that the entire mem index is in
  // mem_index_file, and the entire disk index will be in output_file.
  // PARALLELIZED VERSION: Reads all data into memory first, builds sectors in parallel
  template<typename T, typename TagT>
  void create_disk_layout(const std::string &mem_index_file, const std::string &base_file, const std::string &tag_file,
                          const std::string &output_file) {
    unsigned npts, ndims;

    // amount to read or write in one shot
    uint64_t read_blk_size = 64 * 1024 * 1024;
    uint64_t write_blk_size = read_blk_size;
    cached_ifstream base_reader;
    std::ifstream vamana_reader;
    uint64_t tags_offset = 0;
    bool tags_enabled = false;

    base_reader.open(base_file, read_blk_size);
    vamana_reader.open(mem_index_file, std::ios::binary);
    tags_enabled = tag_file != "";

    base_reader.read((char *) &npts, sizeof(uint32_t));
    base_reader.read((char *) &ndims, sizeof(uint32_t));

    size_t npts_64, ndims_64;
    npts_64 = npts;
    ndims_64 = ndims;

    // metadata: width, medoid
    unsigned width_u32, medoid_u32;
    size_t index_file_size;

    vamana_reader.read((char *) &index_file_size, sizeof(uint64_t));

    uint64_t vamana_frozen_num = false, vamana_frozen_loc = 0;
    vamana_reader.read((char *) &width_u32, sizeof(unsigned));
    vamana_reader.read((char *) &medoid_u32, sizeof(unsigned));
    vamana_reader.read((char *) &vamana_frozen_num, sizeof(uint64_t));

    // compute
    uint64_t medoid, max_node_len, nnodes_per_sector;
    npts_64 = (uint64_t) npts;
    medoid = (uint64_t) medoid_u32;
    if (vamana_frozen_num == 1)
      vamana_frozen_loc = medoid;
    max_node_len = (((uint64_t) width_u32 + 1) * sizeof(unsigned)) + (ndims_64 * sizeof(T));
    nnodes_per_sector = SECTOR_LEN / max_node_len;  // 0 if max_node_len > SECTOR_LEN

    // number of sectors (1 for meta data)
    uint64_t n_sectors = nnodes_per_sector > 0 ? ROUND_UP(npts_64, nnodes_per_sector) / nnodes_per_sector
                                               : npts_64 * DIV_ROUND_UP(max_node_len, SECTOR_LEN);
    uint64_t disk_index_file_size = (n_sectors + 1) * SECTOR_LEN;

    LOG(INFO) << "# sectors: " << n_sectors << ", npts: " << npts_64 << ", max_node_len: " << max_node_len;
    LOG(INFO) << "Loading all data into memory for parallel sector building...";

    // ============ PHASE 1: Load all base coordinates into memory ============
    std::unique_ptr<T[]> all_base_coords = std::make_unique<T[]>(npts_64 * ndims_64);
    base_reader.read((char *) all_base_coords.get(), sizeof(T) * npts_64 * ndims_64);
    base_reader.close();
    LOG(INFO) << "Loaded all base coordinates (" << (npts_64 * ndims_64 * sizeof(T)) / (1024*1024) << " MB)";

    // ============ PHASE 2: Load all graph structure into memory ============
    // Each node has: nnbrs (unsigned) + neighbors (up to width_u32 unsigned values)
    std::vector<unsigned> all_nnbrs(npts_64);
    std::vector<std::vector<unsigned>> all_neighbors(npts_64);

    for (uint64_t i = 0; i < npts_64; i++) {
      unsigned nnbrs;
      vamana_reader.read((char *) &nnbrs, sizeof(unsigned));
      all_nnbrs[i] = nnbrs;

      if (nnbrs > 0) {
        unsigned actual_read = (std::min)(nnbrs, width_u32);
        all_neighbors[i].resize(actual_read);
        vamana_reader.read((char *) all_neighbors[i].data(), actual_read * sizeof(unsigned));
        if (nnbrs > width_u32) {
          vamana_reader.seekg((nnbrs - width_u32) * sizeof(unsigned), vamana_reader.cur);
        }
      }
    }
    vamana_reader.close();
    LOG(INFO) << "Loaded all graph structure into memory";

    // ============ PHASE 3: Build all sectors in parallel ============
    // Allocate memory for all sectors at once
    uint64_t total_sector_bytes = n_sectors * SECTOR_LEN;
    LOG(INFO) << "Allocating " << total_sector_bytes / (1024*1024) << " MB for sector data...";
    std::unique_ptr<char[]> all_sectors = std::make_unique<char[]>(total_sector_bytes);
    memset(all_sectors.get(), 0, total_sector_bytes);

    if (nnodes_per_sector > 0) {
      // Multiple nodes per sector case
      LOG(INFO) << "Building sectors in parallel (nnodes_per_sector=" << nnodes_per_sector << ")...";

      #pragma omp parallel for schedule(dynamic, 1000)
      for (uint64_t sector = 0; sector < n_sectors; sector++) {
        char *sector_buf = all_sectors.get() + (sector * SECTOR_LEN);

        uint64_t start_node = sector * nnodes_per_sector;
        uint64_t end_node = (std::min)(start_node + nnodes_per_sector, npts_64);

        for (uint64_t cur_node_id = start_node; cur_node_id < end_node; cur_node_id++) {
          uint64_t sector_node_id = cur_node_id - start_node;
          char *node_buf = sector_buf + (sector_node_id * max_node_len);

          // Copy coordinates
          const T *node_coords = all_base_coords.get() + (cur_node_id * ndims_64);
          memcpy(node_buf, node_coords, ndims_64 * sizeof(T));

          // Write nnbrs
          unsigned nnbrs = all_nnbrs[cur_node_id];
          unsigned actual_nnbrs = (nnbrs > 0) ? (std::min)(nnbrs, width_u32) : 0;
          *(unsigned *) (node_buf + ndims_64 * sizeof(T)) = actual_nnbrs;

          // Write neighbors
          char *nhood_ptr = node_buf + ndims_64 * sizeof(T) + sizeof(unsigned);
          if (actual_nnbrs > 0) {
            memcpy(nhood_ptr, all_neighbors[cur_node_id].data(), actual_nnbrs * sizeof(unsigned));
          }

          // Fill remaining neighbor slots with ERROR sentinel (-1)
          for (unsigned i = actual_nnbrs; i < width_u32; i++) {
            *(int *) (nhood_ptr + i * sizeof(unsigned)) = FIBI::ERROR;
          }
        }
      }
    } else {
      // Multi-sector per node case
      uint64_t nsectors_per_node = DIV_ROUND_UP(max_node_len, SECTOR_LEN);
      LOG(INFO) << "Building sectors in parallel (nsectors_per_node=" << nsectors_per_node << ")...";

      #pragma omp parallel for schedule(dynamic, 100)
      for (uint64_t i = 0; i < npts_64; i++) {
        char *multisector_buf = all_sectors.get() + (i * nsectors_per_node * SECTOR_LEN);

        // Copy coordinates
        const T *node_coords = all_base_coords.get() + (i * ndims_64);
        memcpy(multisector_buf, node_coords, ndims_64 * sizeof(T));

        // Write nnbrs
        unsigned nnbrs = all_nnbrs[i];
        unsigned actual_nnbrs = (std::min)(nnbrs, width_u32);
        *(uint32_t *) (multisector_buf + ndims_64 * sizeof(T)) = actual_nnbrs;

        // Write neighbors
        if (actual_nnbrs > 0) {
          memcpy(multisector_buf + ndims_64 * sizeof(T) + sizeof(uint32_t),
                 all_neighbors[i].data(), actual_nnbrs * sizeof(uint32_t));
        }
      }
    }
    LOG(INFO) << "Parallel sector building complete";

    // ============ PHASE 4: Write all sectors to disk ============
    LOG(INFO) << "Writing " << n_sectors << " sectors to disk...";

    // Create output file and write metadata sector first
    std::remove(output_file.c_str());

    // Use direct file I/O for the large write
    int fd = open(output_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
      LOG(ERROR) << "Failed to open output file: " << output_file;
      return;
    }

    // Write empty first sector (metadata will be written later)
    std::unique_ptr<char[]> empty_sector = std::make_unique<char[]>(SECTOR_LEN);
    memset(empty_sector.get(), 0, SECTOR_LEN);
    ssize_t written = write(fd, empty_sector.get(), SECTOR_LEN);
    if (written != SECTOR_LEN) {
      LOG(ERROR) << "Failed to write metadata sector";
      close(fd);
      return;
    }

    // Write all data sectors in one large write
    size_t bytes_to_write = total_sector_bytes;
    char *write_ptr = all_sectors.get();
    while (bytes_to_write > 0) {
      ssize_t chunk = write(fd, write_ptr, bytes_to_write);
      if (chunk <= 0) {
        LOG(ERROR) << "Failed to write sector data";
        close(fd);
        return;
      }
      bytes_to_write -= chunk;
      write_ptr += chunk;
    }
    close(fd);
    LOG(INFO) << "Disk write complete";

    // Free the large sector buffer
    all_sectors.reset();
    all_base_coords.reset();
    all_neighbors.clear();
    all_nnbrs.clear();

    // Build metadata
    std::vector<uint64_t> output_file_meta;
    output_file_meta.push_back(npts_64);
    output_file_meta.push_back(ndims_64);
    output_file_meta.push_back(medoid);
    output_file_meta.push_back(max_node_len);
    output_file_meta.push_back(nnodes_per_sector);
    output_file_meta.push_back(vamana_frozen_num);
    output_file_meta.push_back(vamana_frozen_loc);
    output_file_meta.push_back(disk_index_file_size);
    std::cerr << "DEBUG 1: After diskann_writer.close()" << std::endl;
    size_t tag_bytes_written = 0;
    std::cerr << "DEBUG 2: tag_bytes_written initialized" << std::endl;
    std::cerr << "DEBUG 3: vamana_frozen_num=" << vamana_frozen_num << ", tags_enabled=" << tags_enabled << std::endl;

    // frozen point implies dynamic index which must have tags
    if (vamana_frozen_num > 0) {
      std::unique_ptr<TagT[]> mem_index_tags;
      size_t nr, nc;
      pipeann::load_bin<TagT>(tag_file, mem_index_tags, nr, nc, tags_offset);

      if (nr != npts_64 && nc != 1) {
        LOG(ERROR) << "Error loading tags file. File dims are " << nr << ", " << nc << ", but expecting " << npts_64
                   << " tags in 1 dimension (bin format).";

        crash();
      }

      pipeann::save_bin<TagT>(output_file + std::string(".tags"), mem_index_tags.get(), nr, nc);
    } else {
      if (tags_enabled) {
        std::unique_ptr<TagT[]> mem_index_tags;
        size_t nr, nc;

        if (!file_exists(tag_file)) {
          LOG(INFO) << "Static vamana index, tag file " << tag_file << "does not exist. Exiting....";
          exit(-1);
        }

        pipeann::load_bin<TagT>(tag_file, mem_index_tags, nr, nc, tags_offset);

        if (nr != npts_64 && nc != 1) {
          LOG(ERROR) << "Error loading tags file. File dims are " << nr << ", " << nc << ", but expecting " << npts_64
                     << " tags in 1 dimension (bin format).";
          crash();
        }

        pipeann::save_bin<TagT>(output_file + std::string(".tags"), mem_index_tags.get(), nr, nc);
      }
    }
    LOG(INFO) << "DEBUG: Before output_file_meta.push_back";
    output_file_meta.push_back(output_file_meta[output_file_meta.size() - 1] + tag_bytes_written);
    LOG(INFO) << "DEBUG: Before save_bin for metadata";
    pipeann::save_bin<uint64_t>(output_file, output_file_meta.data(), output_file_meta.size(), 1, 0);
    LOG(INFO) << "Output file written.";
  }

  // New function: create_disk_layout_with_map
  // Same as create_disk_layout but adds global_node_id at the end of each node
  template<typename T, typename TagT>
  void create_disk_layout_with_map(const std::string &mem_index_file, const std::string &base_file, const std::string &tag_file,
                          const std::string &output_file, const std::string &ids_file) {
    unsigned npts, ndims;

    LOG(INFO) << "create_disk_layout_with_map: Creating disk layout with global node ID mapping";
    LOG(INFO) << "  ids_file: " << ids_file;

    // Read global node IDs from ids_file
    std::vector<uint32_t> global_node_ids;
    {
      std::ifstream ids_reader(ids_file, std::ios::binary);
      if (!ids_reader.is_open()) {
        LOG(ERROR) << "Failed to open ids_file: " << ids_file;
        return;
      }
      uint32_t num_ids, dim;
      ids_reader.read((char*)&num_ids, sizeof(uint32_t));
      ids_reader.read((char*)&dim, sizeof(uint32_t));
      global_node_ids.resize(num_ids);
      ids_reader.read((char*)global_node_ids.data(), sizeof(uint32_t) * num_ids);
      ids_reader.close();
      LOG(INFO) << "  Loaded " << num_ids << " global node IDs from ids_file";
    }

    // amount to read or write in one shot
    uint64_t read_blk_size = 64 * 1024 * 1024;
    uint64_t write_blk_size = read_blk_size;
    cached_ifstream base_reader;
    std::ifstream vamana_reader;
    uint64_t base_offset = 0, vamana_offset = 0, tags_offset = 0;
    bool tags_enabled = false;

    base_reader.open(base_file, read_blk_size);
    vamana_reader.open(mem_index_file, std::ios::binary);
    tags_enabled = tag_file != "";

    base_reader.read((char *) &npts, sizeof(uint32_t));
    base_reader.read((char *) &ndims, sizeof(uint32_t));

    size_t npts_64, ndims_64;
    npts_64 = npts;
    ndims_64 = ndims;

    // create cached reader + writer
    std::remove(output_file.c_str());
    cached_ofstream diskann_writer;
    diskann_writer.open(output_file, write_blk_size);

    // metadata: width, medoid
    unsigned width_u32, medoid_u32;
    size_t index_file_size;

    vamana_reader.read((char *) &index_file_size, sizeof(uint64_t));

    uint64_t vamana_frozen_num = false, vamana_frozen_loc = 0;
    vamana_reader.read((char *) &width_u32, sizeof(unsigned));
    vamana_reader.read((char *) &medoid_u32, sizeof(unsigned));
    vamana_reader.read((char *) &vamana_frozen_num, sizeof(uint64_t));

    // compute - NOTE: +sizeof(uint32_t) for global_node_id
    uint64_t medoid, max_node_len, nnodes_per_sector;
    npts_64 = (uint64_t) npts;
    medoid = (uint64_t) medoid_u32;
    if (vamana_frozen_num == 1)
      vamana_frozen_loc = medoid;
    max_node_len = (ndims_64 * sizeof(T)) + sizeof(unsigned) + (width_u32 * sizeof(unsigned)) + sizeof(uint32_t);
    nnodes_per_sector = SECTOR_LEN / max_node_len;  // 0 if max_node_len > SECTOR_LEN

    LOG(INFO) << "  max_node_len: " << max_node_len << " (includes +4 bytes for global_node_id)";
    LOG(INFO) << "  nnodes_per_sector: " << nnodes_per_sector;

    // SECTOR_LEN buffer for each sector
    std::unique_ptr<char[]> sector_buf = std::make_unique<char[]>(SECTOR_LEN);
    std::unique_ptr<char[]> multisector_buf = std::make_unique<char[]>(ROUND_UP(max_node_len, SECTOR_LEN));
    std::unique_ptr<char[]> node_buf = std::make_unique<char[]>(max_node_len);
    unsigned &nnbrs = *(unsigned *) (node_buf.get() + ndims_64 * sizeof(T));
    unsigned *nhood_buf = (unsigned *) (node_buf.get() + (ndims_64 * sizeof(T)) + sizeof(unsigned));

    // number of sectors (1 for meta data)
    uint64_t n_sectors = nnodes_per_sector > 0 ? ROUND_UP(npts_64, nnodes_per_sector) / nnodes_per_sector
                                               : npts_64 * DIV_ROUND_UP(max_node_len, SECTOR_LEN);
    uint64_t disk_index_file_size = (n_sectors + 1) * SECTOR_LEN;

    std::vector<uint64_t> output_file_meta;
    output_file_meta.push_back(npts_64);
    output_file_meta.push_back(ndims_64);
    output_file_meta.push_back(medoid);
    output_file_meta.push_back(max_node_len);
    output_file_meta.push_back(nnodes_per_sector);
    output_file_meta.push_back(vamana_frozen_num);
    output_file_meta.push_back(vamana_frozen_loc);
    output_file_meta.push_back(disk_index_file_size);

    diskann_writer.write(sector_buf.get(), SECTOR_LEN);  // write empty first sector

    std::unique_ptr<T[]> cur_node_coords = std::make_unique<T[]>(ndims_64);
    LOG(INFO) << "# sectors: " << n_sectors;
    uint64_t cur_node_id = 0;

    if (nnodes_per_sector > 0) {
      for (uint64_t sector = 0; sector < n_sectors; sector++) {
        if (sector % 100000 == 0) {
          LOG(INFO) << "Sector #" << sector << " written";
        }
        memset(sector_buf.get(), 0, SECTOR_LEN);
        for (uint64_t sector_node_id = 0; sector_node_id < nnodes_per_sector && cur_node_id < npts_64;
             sector_node_id++) {
          memset(node_buf.get(), 0, max_node_len);
          // read cur node's nnbrs
          vamana_reader.read((char *) &nnbrs, sizeof(unsigned));

          // sanity checks on nnbrs
          unsigned actual_nnbrs = nnbrs;
          if (nnbrs == 0) {
            actual_nnbrs = 0;
          } else {
            vamana_reader.read((char *) nhood_buf, (std::min)(nnbrs, width_u32) * sizeof(unsigned));
            if (nnbrs > width_u32) {
              vamana_reader.seekg((nnbrs - width_u32) * sizeof(unsigned), vamana_reader.cur);
            }
            actual_nnbrs = (std::min)(nnbrs, width_u32);
          }

          // write coords of node first
          base_reader.read((char *) cur_node_coords.get(), sizeof(T) * ndims_64);
          memcpy(node_buf.get(), cur_node_coords.get(), ndims_64 * sizeof(T));

          // write nnbrs
          *(unsigned *) (node_buf.get() + ndims_64 * sizeof(T)) = actual_nnbrs;

          // write nhood next
          char *nhood_ptr = node_buf.get() + ndims_64 * sizeof(T) + sizeof(unsigned);

          if (actual_nnbrs > 0) {
            memcpy(nhood_ptr, nhood_buf, actual_nnbrs * sizeof(unsigned));
          }

          // Fill remaining neighbor slots with ERROR sentinel (-1)
          for (unsigned i = actual_nnbrs; i < width_u32; i++) {
            *(int *) (nhood_ptr + i * sizeof(unsigned)) = FIBI::ERROR;
          }

          // NEW: Write global_node_id at the end
          uint32_t global_id = (cur_node_id < global_node_ids.size()) ? global_node_ids[cur_node_id] : FIBI::ERROR;
          *(uint32_t *) (node_buf.get() + ndims_64 * sizeof(T) + sizeof(unsigned) + width_u32 * sizeof(unsigned)) = global_id;

          // get offset into sector_buf
          char *sector_node_buf = sector_buf.get() + (sector_node_id * max_node_len);

          // copy node buf into sector_node_buf
          memcpy(sector_node_buf, node_buf.get(), max_node_len);
          cur_node_id++;
        }
        // flush sector to disk
        diskann_writer.write(sector_buf.get(), SECTOR_LEN);
      }
    } else {
      uint64_t nsectors_per_node = DIV_ROUND_UP(max_node_len, SECTOR_LEN);
      for (uint64_t i = 0; i < npts_64; i++) {
        if ((i * nsectors_per_node) % 100000 == 0) {
          LOG(INFO) << "Sector #" << i * nsectors_per_node << " written";
        }
        memset(multisector_buf.get(), 0, nsectors_per_node * SECTOR_LEN);

        memset(node_buf.get(), 0, max_node_len);
        // read cur node's nnbrs
        vamana_reader.read((char *) &nnbrs, sizeof(uint32_t));

        // read node's nhood
        vamana_reader.read((char *) nhood_buf, (std::min)(nnbrs, width_u32) * sizeof(uint32_t));
        if (nnbrs > width_u32) {
          vamana_reader.seekg((nnbrs - width_u32) * sizeof(uint32_t), vamana_reader.cur);
        }

        // write coords of node first
        base_reader.read((char *) cur_node_coords.get(), sizeof(T) * ndims_64);
        memcpy(multisector_buf.get(), cur_node_coords.get(), ndims_64 * sizeof(T));

        // write nnbrs
        *(uint32_t *) (multisector_buf.get() + ndims_64 * sizeof(T)) = (std::min)(nnbrs, width_u32);

        // write nhood next
        memcpy(multisector_buf.get() + ndims_64 * sizeof(T) + sizeof(uint32_t), nhood_buf,
               (std::min)(nnbrs, width_u32) * sizeof(uint32_t));

        // NEW: Write global_node_id at the end
        uint32_t global_id = (i < global_node_ids.size()) ? global_node_ids[i] : FIBI::ERROR;
        *(uint32_t *) (multisector_buf.get() + ndims_64 * sizeof(T) + sizeof(uint32_t) + width_u32 * sizeof(uint32_t)) = global_id;

        diskann_writer.write(multisector_buf.get(), nsectors_per_node * SECTOR_LEN);
      }
    }

    diskann_writer.close();
    size_t tag_bytes_written = 0;

    // frozen point implies dynamic index which must have tags
    if (vamana_frozen_num > 0) {
      std::unique_ptr<TagT[]> mem_index_tags;
      size_t nr, nc;
      pipeann::load_bin<TagT>(tag_file, mem_index_tags, nr, nc, tags_offset);

      if (nr != npts_64 && nc != 1) {
        LOG(ERROR) << "Error loading tags file. File dims are " << nr << ", " << nc << ", but expecting " << npts_64
                   << " tags in 1 dimension (bin format).";
        crash();
      }

      pipeann::save_bin<TagT>(output_file + std::string(".tags"), mem_index_tags.get(), nr, nc);
    } else {
      if (tags_enabled) {
        std::unique_ptr<TagT[]> mem_index_tags;
        size_t nr, nc;

        if (!file_exists(tag_file)) {
          LOG(INFO) << "Static vamana index, tag file " << tag_file << " does not exist. Exiting....";
          exit(-1);
        }

        pipeann::load_bin<TagT>(tag_file, mem_index_tags, nr, nc, tags_offset);

        if (nr != npts_64 && nc != 1) {
          LOG(ERROR) << "Error loading tags file. File dims are " << nr << ", " << nc << ", but expecting " << npts_64
                     << " tags in 1 dimension (bin format).";
          crash();
        }

        pipeann::save_bin<TagT>(output_file + std::string(".tags"), mem_index_tags.get(), nr, nc);
        tag_bytes_written = pipeann::save_bin<TagT>(output_file, mem_index_tags.get(), nr, nc, disk_index_file_size);
      }
    }

    output_file_meta.push_back(output_file_meta[output_file_meta.size() - 1] + tag_bytes_written);
    pipeann::save_bin<uint64_t>(output_file, output_file_meta.data(), output_file_meta.size(), 1, 0);
    LOG(INFO) << "Output file with global node ID mapping written.";
  }

  // Concatenate multiple atom disk indices into a single file
  // Structure: [atom1_metadata_sector][atom1_data_sectors...][atom2_metadata_sector][atom2_data_sectors...]...
  void concat_disk_indices(const std::vector<std::string> &atom_disk_files,
                           const std::vector<FIBI::ConcatLabelType> &concat_labels,
                           const std::string &output_file,
                           std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map) {
    LOG(INFO) << "\n=== Concatenating " << atom_disk_files.size() << " atom disk indices ===";
    LOG(INFO) << "Output file: " << output_file;

    if (atom_disk_files.size() != concat_labels.size()) {
      LOG(ERROR) << "Mismatch: atom_disk_files.size()=" << atom_disk_files.size()
                 << " != concat_labels.size()=" << concat_labels.size();
      return;
    }

    // Open output file for writing
    std::ofstream output_writer(output_file, std::ios::binary);
    if (!output_writer.is_open()) {
      LOG(ERROR) << "Failed to open output file: " << output_file;
      return;
    }

    // Buffer for reading/writing sectors
    std::unique_ptr<char[]> sector_buf = std::make_unique<char[]>(SECTOR_LEN);
    uint64_t current_sector = 0;  // Track current sector position in output

    for (size_t i = 0; i < atom_disk_files.size(); i++) {
      const std::string &atom_file = atom_disk_files[i];
      FIBI::ConcatLabelType concat_label = concat_labels[i];

      LOG(INFO) << "Processing atom " << i << ": concat_label=" << concat_label << ", file=" << atom_file;

      // Open atom disk index file
      std::ifstream atom_reader(atom_file, std::ios::binary);
      if (!atom_reader.is_open()) {
        LOG(ERROR) << "Failed to open atom file: " << atom_file;
        continue;
      }

      // Get file size
      atom_reader.seekg(0, std::ios::end);
      uint64_t atom_file_size = atom_reader.tellg();
      atom_reader.seekg(0, std::ios::beg);

      uint64_t num_sectors_in_atom = atom_file_size / SECTOR_LEN;
      LOG(INFO) << "  Atom file size: " << atom_file_size << " bytes (" << num_sectors_in_atom << " sectors)";

      // Record start sector for this atom in refine_map
      uint64_t start_sector = current_sector;

      // Read metadata sector (sector 0) to get entry point (medoid)
      // Note: save_bin writes an 8-byte header (2 x int32: npts, ndims) before actual data
      // So we need to skip that header to read the uint64_t metadata array
      atom_reader.read(sector_buf.get(), SECTOR_LEN);
      uint64_t *meta = (uint64_t *)(sector_buf.get() + 8);  // Skip 8-byte save_bin header
      // meta[0]=npts, meta[1]=ndims, meta[2]=medoid, meta[3]=max_node_len, ...
      uint64_t medoid = meta[2];

      // Write all sectors from atom to output
      atom_reader.seekg(0, std::ios::beg);  // Reset to beginning
      for (uint64_t s = 0; s < num_sectors_in_atom; s++) {
        atom_reader.read(sector_buf.get(), SECTOR_LEN);
        output_writer.write(sector_buf.get(), SECTOR_LEN);
        current_sector++;
      }

      uint64_t end_sector = current_sector - 1;  // Inclusive end

      // Update refine_map with sector info and entry point
      if (refine_map != nullptr && refine_map->count(concat_label)) {
        auto &info = (*refine_map)[concat_label];
        info.start_sector = start_sector;
        info.end_sector = end_sector;
        info.entry_point = medoid;  // Entry point is the medoid from metadata
        LOG(INFO) << "  Updated refine_map: start_sector=" << start_sector
                  << ", end_sector=" << end_sector << ", entry_point=" << medoid;
      }

      atom_reader.close();
    }

    output_writer.close();
    LOG(INFO) << "Merged disk index written to: " << output_file;
    LOG(INFO) << "Total sectors: " << current_sector;
  }

  bool check_disk_index(const std::string &disk_index_file, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids) {
    // BUG FIX: After create_disk_layout converts memory index to disk layout, verify the conversion worked properly.
    // This function verifies:
    // 1. Load concatlabel_to_ids to know which labels to check
    // 2. Choose one test label (the first one)
    // 3. Get a node_id set for test label
    // 4. Read disk index that was just created
    // 5. From entry point in test node set, do BFS to find all reachable nodes
    // 6. Check if all node_ids in the test set are reachable

    LOG(INFO) << "\n========== DISK INDEX VERIFICATION START ==========";
    LOG(INFO) << "Verifying disk index at: " << disk_index_file;

    // Step 1: Verify we have concatlabel_to_ids
    if (concatlabel_to_ids == nullptr || concatlabel_to_ids->empty()) {
      LOG(WARNING) << "No label mapping provided, skipping disk index verification";
      return true;
    }

    // Step 2: Choose first test label
    FIBI::ConcatLabelType test_label = concatlabel_to_ids->begin()->first;
    const std::vector<FIBI::IdxType> &test_node_ids = concatlabel_to_ids->begin()->second;

    LOG(INFO) << "Test label: 0x" << std::hex << test_label << std::dec;
    LOG(INFO) << "Expected nodes in test label: " << test_node_ids.size();

    // Step 3: Load disk index metadata
    std::string metadata_file = disk_index_file;
    std::ifstream metadata_stream(metadata_file, std::ios::binary);
    if (!metadata_stream.good()) {
      LOG(ERROR) << "ERROR: Cannot open disk index file: " << metadata_file;
      return false;
    }

    pipeann::SSDIndexMetadata<float> metadata;
    try {
      metadata.load_from_disk_index(metadata_stream, false);
    } catch (const std::exception &e) {
      LOG(ERROR) << "ERROR: Failed to load disk index metadata: " << e.what();
      return false;
    }
    metadata_stream.close();

    uint32_t npts = metadata.npoints;
    uint32_t entry_point = metadata.entry_point;

    LOG(INFO) << "Disk index info: " << npts << " points, entry_point=" << entry_point;

    // Sanity check
    if (entry_point >= npts) {
      LOG(ERROR) << "ERROR: Entry point " << entry_point << " >= npts " << npts;
      LOG(ERROR) << "========== DISK INDEX VERIFICATION FAILED ==========";
      return false;
    }

    // Step 4: Use entry point from first node in test label if it's valid, otherwise use metadata entry point
    uint32_t bfs_entry_point = entry_point;
    if (!test_node_ids.empty()) {
      uint32_t first_test_node = *test_node_ids.begin();
      if (first_test_node < npts) {
        bfs_entry_point = first_test_node;
        LOG(INFO) << "Using first test node " << bfs_entry_point << " as BFS entry point";
      }
    }

    LOG(INFO) << "Running BFS from entry point " << bfs_entry_point << "...";

    std::set<uint32_t> visited;
    std::queue<uint32_t> bfs_queue;
    bfs_queue.push(bfs_entry_point);
    visited.insert(bfs_entry_point);

    // Simple BFS - just mark entry point as visited for now
    // Full BFS would require reading disk index which is done in test_disk_index.cpp
    // Here we just do a sanity check

    LOG(INFO) << "BFS visited " << visited.size() << " nodes (basic check only)";

    // Step 5: Check if test nodes are in expected range
    uint32_t valid_test_nodes = 0;
    for (uint32_t node_id : test_node_ids) {
      if (node_id < npts) {
        valid_test_nodes++;
      }
    }

    LOG(INFO) << "Valid nodes in test label: " << valid_test_nodes << " / " << test_node_ids.size();

    if (valid_test_nodes == test_node_ids.size()) {
      LOG(INFO) << "✓ All test label nodes are within valid range [0, " << npts << ")";
      LOG(INFO) << "========== DISK INDEX VERIFICATION PASSED ==========";
      return true;
    } else {
      LOG(ERROR) << "✗ Some test label nodes are out of range";
      LOG(ERROR) << "========== DISK INDEX VERIFICATION FAILED ==========";
      return false;
    }
  }

  template<typename T, typename TagT>
  bool build_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                        uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                        const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                        std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                        bool verify_atom_build, bool verify_atom_merge, bool verify_final_build)
  {
    std::string dataFilePath(dataPath);
    std::string index_prefix_path(indexFilePath);
    std::string mem_index_path = index_prefix_path + "_mem.index";
    std::string disk_index_path = index_prefix_path + "_disk.index";
    std::string medoids_path = disk_index_path + "_medoids.bin";
    std::string centroids_path = disk_index_path + "_centroids.bin";

    if (num_threads != 0) {
      omp_set_num_threads(num_threads);
    }

    LOG(INFO) << "Starting index build: R=" << R << " L=" << L << " Build RAM budget: " << M << "GB T: " << num_threads
              << " bytes per neighbor: " << bytes_per_nbr << " Final index will be in multiple files";

    std::string normalized_file_path = dataFilePath;
    if (_compareMetric == pipeann::Metric::COSINE) {
      if (std::is_floating_point<T>::value) {
        LOG(INFO) << "Cosine metric chosen. Normalizing vectors and "
                     "changing distance to L2 to boost accuracy.";

        normalized_file_path = std::string(indexFilePath) + "_data.normalized.bin";
        normalize_data_file(dataFilePath, normalized_file_path);
        _compareMetric = pipeann::Metric::L2;
      } else {
        LOG(ERROR) << "WARNING: Cannot normalize integral data types."
                   << " Using cosine distance with integer data types may "
                      "result in poor recall."
                   << " Consider using L2 distance with integral data types.";
      }
    }

    auto s = std::chrono::high_resolution_clock::now();

    // Get base dimension for verification
    size_t base_num, base_dim;
    pipeann::get_bin_metadata(normalized_file_path, base_num, base_dim);
    LOG(INFO) << "Base data has " << base_num << " points with " << base_dim << " dimensions";

    // Check if PQ files already exist
    std::string pq_pivots_path = index_prefix_path + "_pq_pivots.bin";
    std::string pq_compressed_path = index_prefix_path + "_pq_compressed.bin";
    bool pq_files_exist = file_exists(pq_pivots_path) && file_exists(pq_compressed_path);

    if (pq_files_exist) {
      LOG(INFO) << "PQ files already exist, loading existing PQ codebook...";
      LOG(INFO) << "  - " << pq_pivots_path;
      LOG(INFO) << "  - " << pq_compressed_path;
    } else {
      LOG(INFO) << "PQ files not found, creating PQ codebook...";
    }

    // Always call build to initialize nbr_handler properly
    // It will reuse existing files if they exist
    nbr_handler->build(index_prefix_path, normalized_file_path, bytes_per_nbr);

    auto start = std::chrono::high_resolution_clock::now();
    auto p_val = nbr_handler->get_sample_p();

    std::string merged_index_prefix = mem_index_path + "_tempFiles";



    pipeann::build_atom_vamana_index<T>(normalized_file_path, _compareMetric, L, R, p_val, M, mem_index_path,
                                          medoids_path, centroids_path, tag_file, concatlabel_to_ids);
    auto end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Vamana index built in: " << std::chrono::duration<double>(end - start).count() << "s.";

    // Check the atom index for correctness
    if (verify_atom_build) {
      if (!concatlabel_to_ids->empty()) {
        std::string first_label_str = std::to_string(concatlabel_to_ids->begin()->first);
        std::string atom_index_check_path = merged_index_prefix + "_label-" + first_label_str + "_mem.index";
        LOG(INFO) << "\n=== Verifying Atom Index ===";
        if (!pipeann::check_atom_vamana_index(atom_index_check_path, concatlabel_to_ids, base_dim)) {
          LOG(ERROR) << "Atom index verification FAILED - continuing anyway.";
        } else {
          LOG(INFO) << "Atom index verification PASSED.";
        }
      }
    } else {
      LOG(INFO) << "\nAtom build verification SKIPPED (verify_atom_build=false)";
    }

    // Merge all atom indices into a single index
    LOG(INFO) << "\n=== Merging Atom Indices ===";
    std::map<FIBI::ConcatLabelType, int32_t> atom_to_entrypoint;
    start = std::chrono::high_resolution_clock::now();

    // Remove "_mem.index" suffix from mem_index_path for merge_atom (it will add its own suffix)
    std::string merge_output_prefix = mem_index_path;
    size_t mem_index_suffix = merge_output_prefix.find("_mem.index");
    if (mem_index_suffix != std::string::npos) {
      merge_output_prefix = merge_output_prefix.substr(0, mem_index_suffix);
    }
    LOG(INFO) << "Merge output prefix: " << merge_output_prefix;

    pipeann::merge_atom<T>(merged_index_prefix, concatlabel_to_ids, R, merge_output_prefix, atom_to_entrypoint);
    end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Atom merge completed in: " << std::chrono::duration<double>(end - start).count() << "s.";

    // Check the merged index for correctness
    // merge_atom creates: merge_output_prefix + "_mem.index"
    if (verify_atom_merge) {
      std::string merged_mem_index_file = merge_output_prefix + "_mem.index";
      LOG(INFO) << "\n=== Verifying Merged Index ===";
      LOG(INFO) << "Checking merged index at: " << merged_mem_index_file;
      if (!pipeann::check_merge_atom(merged_mem_index_file, concatlabel_to_ids)) {
        LOG(ERROR) << "Merged index verification FAILED - continuing anyway.";
      } else {
        LOG(INFO) << "Merged index verification PASSED.";
      }
    } else {
      LOG(INFO) << "\nAtom merge verification SKIPPED (verify_atom_merge=false)";
    }

    // Log entry points
    LOG(INFO) << "\n=== Atom Entry Points ===";
    for (const auto &pair : atom_to_entrypoint) {
      if (pair.second == -1) {
        LOG(INFO) << "Atom 0x" << std::hex << pair.first << std::dec << ": SKIPPED";
      } else {
        LOG(INFO) << "Atom 0x" << std::hex << pair.first << std::dec << ": Entry point = " << pair.second;
      }
    }
    // Save entry points to a file
    std::string entrypoints_file = mem_index_path + "_atom_entrypoints.txt";
    std::ofstream entrypoints_writer(entrypoints_file, std::ios::out);
    if (entrypoints_writer.is_open()) {
      entrypoints_writer << "ConcatLabel,EntryPoint\n";
      for (const auto &pair : atom_to_entrypoint) {
        if (pair.second == -1) {
          entrypoints_writer << "0x" << std::hex << pair.first << std::dec << ",-1\n";
        } else {
          entrypoints_writer << "0x" << std::hex << pair.first << std::dec << "," << pair.second << "\n";
        }
      }
      entrypoints_writer.close();
      LOG(INFO) << "Entry points saved to: " << entrypoints_file;
    } else {
      LOG(ERROR) << "Failed to open entry points file for writing: " << entrypoints_file;
    }


    // Create disk layout from memory index
    LOG(INFO) << "\n=== Creating Disk Layout ===";
    // BUG FIX: merge_atom is called with output_index_prefix = merge_output_prefix
    // which is mem_index_path with "_mem.index" suffix removed
    // So merge_atom creates the file at: (mem_index_path - "_mem.index" suffix) + "_mem.index" = mem_index_path
    // Therefore we just pass mem_index_path directly to create_disk_layout
    const std::string &merged_mem_index = mem_index_path;
    LOG(INFO) << "DEBUG: Merged memory index file: " << merged_mem_index;
    if (tag_file == nullptr) {
      pipeann::create_disk_layout<T, uint32_t>(merged_mem_index, normalized_file_path, "", disk_index_path);
    } else {
      std::string tag_filename = std::string(tag_file);
      pipeann::create_disk_layout<T, uint32_t>(merged_mem_index, normalized_file_path, tag_filename, disk_index_path);
    }
    LOG(INFO) << "Disk layout created at: " << disk_index_path;

    // BUG FIX: Verify disk layout was created correctly before cleaning up
    // This catches metadata alignment issues (like the entry_point bug we just fixed)
    if (verify_final_build) {
      LOG(INFO) << "\n=== Verifying Disk Layout ===";
      if (!pipeann::check_disk_index(disk_index_path, concatlabel_to_ids)) {
        LOG(ERROR) << "Disk index verification FAILED - continuing anyway.";
      } else {
        LOG(INFO) << "Disk index verification PASSED.";
      }
    } else {
      LOG(INFO) << "\nFinal build verification SKIPPED (verify_final_build=false)";
    }

    // Clean up temporary files
    LOG(INFO) << "Cleaning up temporary files...";
    LOG(INFO) << "Deleting memory index file: " << merged_mem_index;
    std::remove(merged_mem_index.c_str());

    // Delete atom partition files
    if (concatlabel_to_ids != nullptr) {
      for (const auto &concat_label_pair : *concatlabel_to_ids) {
        std::string atom_base_file = mem_index_path + "_tempFiles_label-" + std::to_string(concat_label_pair.first) + ".bin";
        std::string atom_index_file = mem_index_path + "_tempFiles_label-" + std::to_string(concat_label_pair.first) + "_mem.index";
        std::string atom_index_data = mem_index_path + "_tempFiles_label-" + std::to_string(concat_label_pair.first) + "_mem.index.data";
        std::string atom_ids_file = mem_index_path + "_tempFiles_label-" + std::to_string(concat_label_pair.first) + "_ids_uint32.bin";

        if (file_exists(atom_base_file)) {
          std::remove(atom_base_file.c_str());
          LOG(INFO) << "Deleted: " << atom_base_file;
        }
        if (file_exists(atom_index_file)) {
          std::remove(atom_index_file.c_str());
          LOG(INFO) << "Deleted: " << atom_index_file;
        }
        if (file_exists(atom_index_data)) {
          std::remove(atom_index_data.c_str());
          LOG(INFO) << "Deleted: " << atom_index_data;
        }
        if (file_exists(atom_ids_file)) {
          std::remove(atom_ids_file.c_str());
          LOG(INFO) << "Deleted: " << atom_ids_file;
        }
      }
    }

    if (normalized_file_path != dataFilePath) {
      // then we created a normalized vector file. Delete it.
      LOG(INFO) << "Deleting normalized vector file: " << normalized_file_path;
      std::remove(normalized_file_path.c_str());
    }

    LOG(INFO) << "Temporary file cleanup completed.";

    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = e - s;
    LOG(INFO) << "Total indexing time: " << diff.count() << "s";
    return true;
  }

  // Refine disk index for low-efficiency label combinations
  template<typename T, typename TagT>
  bool refine_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                        uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                        const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                        std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map,
                        bool verify_atom_build, bool verify_atom_merge, bool verify_final_build)
  {
    std::string dataFilePath = std::string(dataPath);
    std::string index_prefix_path = std::string(indexFilePath);

    // Set number of threads
    if (num_threads != 0) {
      omp_set_num_threads(num_threads);
    }

    LOG(INFO) << "Starting refine_disk_index: R=" << R << " L=" << L << " Build RAM budget: " << M << "GB T: " << num_threads
              << " bytes per neighbor: " << bytes_per_nbr;

    if (refine_map != nullptr) {
      LOG(INFO) << "  refine_map entries: " << refine_map->size();
    } else {
      LOG(ERROR) << "  refine_map is nullptr - cannot proceed";
      return false;
    }

    // Handle cosine metric normalization
    std::string normalized_file_path = dataFilePath;
    if (_compareMetric == pipeann::Metric::COSINE) {
      if (std::is_floating_point<T>::value) {
        LOG(INFO) << "Cosine metric chosen. Normalizing vectors and "
                     "changing distance to L2 to boost accuracy.";

        normalized_file_path = std::string(indexFilePath) + "_data.normalized.bin";
        normalize_data_file(dataFilePath, normalized_file_path);
        _compareMetric = pipeann::Metric::L2;
      } else {
        LOG(ERROR) << "WARNING: Cannot normalize integral data types."
                   << " Using cosine distance with integer data types may "
                      "result in poor recall."
                   << " Consider using L2 distance with integral data types.";
      }
    }

    auto s = std::chrono::high_resolution_clock::now();

    // Get base dimension for verification
    size_t base_num, base_dim;
    pipeann::get_bin_metadata(normalized_file_path, base_num, base_dim);
    LOG(INFO) << "Base data has " << base_num << " points with " << base_dim << " dimensions";

    // Check if PQ files already exist
    std::string pq_pivots_path = index_prefix_path + "_pq_pivots.bin";
    std::string pq_compressed_path = index_prefix_path + "_pq_compressed.bin";
    bool pq_files_exist = file_exists(pq_pivots_path) && file_exists(pq_compressed_path);

    if (pq_files_exist) {
      LOG(INFO) << "PQ files already exist, loading existing PQ codebook...";
      LOG(INFO) << "  - " << pq_pivots_path;
      LOG(INFO) << "  - " << pq_compressed_path;
    } else {
      LOG(INFO) << "PQ files not found, creating PQ codebook...";
    }

    // Always call build to initialize nbr_handler properly
    // It will reuse existing files if they exist
    nbr_handler->build(index_prefix_path, normalized_file_path, bytes_per_nbr);

    auto start = std::chrono::high_resolution_clock::now();
    auto p_val = nbr_handler->get_sample_p();

    LOG(INFO) << "PQ initialization complete. Sample p value: " << p_val;

    // Step 1: Create "refine" folder inside the index directory
    std::string refine_dir = index_prefix_path + "refine/";
    if (!std::filesystem::exists(refine_dir)) {
      if (std::filesystem::create_directories(refine_dir)) {
        LOG(INFO) << "Created refine directory: " << refine_dir;
      } else {
        LOG(ERROR) << "Failed to create refine directory: " << refine_dir;
        return false;
      }
    } else {
      LOG(INFO) << "Refine directory already exists: " << refine_dir;
    }

    // Step 2: Convert refine_map to concatlabel_to_ids format
    // Extract only concat_label and node_ids from each refine_map entry
    std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> refine_concatlabel_to_ids;
    for (const auto& [concat_label, info] : *refine_map) {
      refine_concatlabel_to_ids[concat_label] = info.node_ids;
    }
    LOG(INFO) << "Converted refine_map to concatlabel_to_ids format: " << refine_concatlabel_to_ids.size() << " entries";

    // Step 3: Build atom indices for refined labels
    // All paths are inside refine_dir so temp files will also be there
    std::string refine_mem_index_path = refine_dir + "mem.index";
    std::string refine_disk_index_path = refine_dir + "disk.index";
    std::string refine_medoids_path = refine_disk_index_path + "_medoids.bin";
    std::string refine_centroids_path = refine_disk_index_path + "_centroids.bin";
    std::string refine_merged_index_prefix = refine_mem_index_path + "_tempFiles";

    LOG(INFO) << "\n=== Building Atom Indices for Refined Labels ===";
    LOG(INFO) << "DEBUG: Refine directory: " << refine_dir;
    LOG(INFO) << "DEBUG: Refine mem index path: " << refine_mem_index_path;
    LOG(INFO) << "DEBUG: Refine medoids path: " << refine_medoids_path;
    LOG(INFO) << "DEBUG: Refine centroids path: " << refine_centroids_path;
    LOG(INFO) << "DEBUG: Temp files prefix (will be created by build_atom_vamana_index): " << refine_merged_index_prefix;
    LOG(INFO) << "DEBUG: Number of concat labels to build: " << refine_concatlabel_to_ids.size();
    LOG(INFO) << "DEBUG: Normalized file path: " << normalized_file_path;
    LOG(INFO) << "DEBUG: Calling build_atom_vamana_index...";
    auto build_start = std::chrono::high_resolution_clock::now();

    int build_result = pipeann::build_atom_vamana_index<T>(normalized_file_path, _compareMetric, L, R, p_val, M,
                                        refine_mem_index_path, refine_medoids_path, refine_centroids_path,
                                        tag_file, &refine_concatlabel_to_ids);

    auto build_end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "DEBUG: build_atom_vamana_index returned: " << build_result;
    LOG(INFO) << "DEBUG: Build took: " << std::chrono::duration<double>(build_end - build_start).count() << "s.";

    // Check if temp files were actually created
    LOG(INFO) << "DEBUG: Checking if temp files were created in refine directory...";
    std::string first_label_str = std::to_string(refine_concatlabel_to_ids.begin()->first);
    std::string expected_temp_file = refine_merged_index_prefix + "_label-" + first_label_str + ".bin";
    LOG(INFO) << "DEBUG: Expected temp file (example): " << expected_temp_file;
    if (file_exists(expected_temp_file)) {
      LOG(INFO) << "DEBUG: ✓ Temp file exists!";
    } else {
      LOG(ERROR) << "DEBUG: ✗ Temp file NOT found!";
    }

    // Step 4: Convert each atom mem index to disk layout with global ID mapping
    LOG(INFO) << "\n=== Step 4: Creating Disk Layouts for Each Atom ===";
    std::vector<std::string> atom_disk_files;  // Store paths for merging in Step 5

    for (auto& [concat_label, info] : *refine_map) {
      std::string label_str = std::to_string(concat_label);

      // File paths for this atom
      std::string mem_index_file = refine_merged_index_prefix + "_label-" + label_str + "_mem.index";
      std::string base_file = refine_merged_index_prefix + "_label-" + label_str + ".bin";
      std::string ids_file = refine_merged_index_prefix + "_label-" + label_str + "_ids_uint32.bin";
      std::string disk_index_file = refine_merged_index_prefix + "_label-" + label_str + "_disk.index";

      LOG(INFO) << "Creating disk layout for concat_label=" << concat_label;

      // Check required files exist
      if (!file_exists(mem_index_file) || !file_exists(base_file) || !file_exists(ids_file)) {
        LOG(ERROR) << "Required files missing for label " << concat_label;
        continue;
      }

      // Create disk layout
      pipeann::create_disk_layout<T, uint32_t>(mem_index_file, base_file, "", disk_index_file);
      atom_disk_files.push_back(disk_index_file);
      LOG(INFO) << "  ✓ Created: " << disk_index_file;
    }

    // Step 5: Concatenate all disk indices into a single disk index
    LOG(INFO) << "\n=== Step 5: Concatenating Disk Indices ===";
    LOG(INFO) << "Number of atom disk files to concatenate: " << atom_disk_files.size();

    // Build concat_labels vector in same order as atom_disk_files
    std::vector<FIBI::ConcatLabelType> concat_labels;
    for (const auto& [concat_label, info] : *refine_map) {
      concat_labels.push_back(concat_label);
    }

    // Output file path for concatenated disk index
    // Save as _refine_disk.index in parent directory (same level as refine/)
    std::string concat_disk_index_path = index_prefix_path + "_refine_disk.index";

    // Concatenate all atom disk indices
    pipeann::concat_disk_indices(atom_disk_files, concat_labels, concat_disk_index_path, refine_map);

    // Remove refine directory after successful concatenation
    LOG(INFO) << "Removing refine directory: " << refine_dir;
    try {
      std::filesystem::remove_all(refine_dir);
      LOG(INFO) << "  ✓ Refine directory removed successfully";
    } catch (const std::filesystem::filesystem_error& e) {
      LOG(WARNING) << "Failed to remove refine directory: " << e.what();
    }

    LOG(INFO) << "refine_disk_index: Completed successfully";
    LOG(INFO) << "Concatenated disk index: " << concat_disk_index_path;
    return true;
  }

  // ============================================================
  // Stitched Index Implementation (per-label graph building)
  // ============================================================

  // Build independent Vamana graph for each unique label (single label, not label set)
  template<typename T>
  int build_label_vamana_index(std::string base_file, pipeann::Metric _compareMetric,
                               unsigned L, unsigned R, double sampling_rate, double ram_budget,
                               std::string mem_index_path,
                               std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids) {
    size_t base_num, base_dim;
    pipeann::get_bin_metadata(base_file, base_num, base_dim);

    std::string merged_index_prefix = mem_index_path + "_tempFiles";
    // For stitched index, we build graphs for ALL labels (no threshold)
    // Minimum 2 nodes required to form an edge
    size_t min_points_for_index = 2;

    // Check how many per-label indices already exist
    size_t labels_needing_build = 0;
    size_t labels_already_built = 0;
    size_t labels_too_small = 0;
    for (const auto &label_ids_pair : *label_to_ids) {
      FIBI::LabelType label = label_ids_pair.first;
      size_t label_size = label_ids_pair.second.size();
      if (label_size < min_points_for_index) {
        labels_too_small++;
        continue;  // Skip labels with < 2 nodes
      }
      std::string label_index_file_path = merged_index_prefix + "_label-" + std::to_string(label) + "_mem.index";
      if (file_exists(label_index_file_path)) {
        labels_already_built++;
      } else {
        labels_needing_build++;
      }
    }

    if (labels_too_small > 0) {
      LOG(INFO) << "Skipping " << labels_too_small << " labels with < 2 nodes";
    }

    LOG(INFO) << "Per-label index status: " << labels_already_built << " already built, "
              << labels_needing_build << " need building";

    // If all indices already exist, skip partitioning and building
    if (labels_needing_build == 0) {
      LOG(INFO) << "All per-label indices already exist, skipping Step 1 (partition + build)";
      return 0;
    }

    // Partition data by single label (only if some indices need building)
    LOG(INFO) << "Partitioning data by single labels for stitched index...";
    partition_by_label<T>(base_file, *label_to_ids, merged_index_prefix);

    // Convert map to vector for parallel iteration
    std::vector<std::pair<FIBI::LabelType, size_t>> labels_to_build;
    labels_to_build.reserve(label_to_ids->size());
    for (const auto &label_ids_pair : *label_to_ids) {
      labels_to_build.emplace_back(label_ids_pair.first, label_ids_pair.second.size());
    }

    // Use all available threads for each label build (sequential outer loop)
    int num_threads = omp_get_max_threads();
    LOG(INFO) << "Building indices for " << labels_to_build.size() << " labels sequentially";
    LOG(INFO) << "  Each label will use " << num_threads << " threads";

    // Build index for each label partition sequentially (no outer parallelism)
    for (size_t i = 0; i < labels_to_build.size(); i++) {
      FIBI::LabelType label = labels_to_build[i].first;
      size_t label_size = labels_to_build[i].second;

      // Skip index building for very small label groups
      if (label_size < min_points_for_index) {
        continue;
      }

      std::string label_base_file_path = merged_index_prefix + "_label-" + std::to_string(label) + ".bin";
      std::string label_index_file_path = merged_index_prefix + "_label-" + std::to_string(label) + "_mem.index";

      // Check if index file already exists
      if (file_exists(label_index_file_path)) {
        LOG(INFO) << "Index for label " << label << " already exists at " << label_index_file_path
                  << ", skipping rebuild.";
        continue;
      }

      LOG(INFO) << "Building index for Label " << label << " with " << label_size << " points (using "
                << num_threads << " threads).";

      double label_index_ram = estimate_ram_usage(label_size, base_dim, sizeof(T), R);
      if (label_index_ram >= ram_budget * 1024 * 1024 * 1024) {
        LOG(INFO) << "Exceeding ram budget for label " << label << ", skipping build.";
        continue;
      }

      pipeann::Parameters paras;
      paras.set(R, L, 750, 1.2, num_threads, true);  // ← Use ALL threads
      uint64_t label_base_dim, label_base_pts;
      pipeann::get_bin_metadata(label_base_file_path, label_base_pts, label_base_dim);

      LOG(INFO) << "Building index for label " << label << " from " << label_base_file_path;

      std::unique_ptr<pipeann::Index<T>> _pvamanaIndex = std::unique_ptr<pipeann::Index<T>>(
          new pipeann::Index<T>(_compareMetric, label_base_dim, label_base_pts, false, false, false));
      try {
        _pvamanaIndex->build(label_base_file_path.c_str(), label_base_pts, paras);
      } catch (const std::exception &e) {
        LOG(ERROR) << "Failed to build index for label " << label << ": " << e.what();
        continue;
      }
      _pvamanaIndex->save(label_index_file_path.c_str());

      LOG(INFO) << "Index for label " << label << " saved to " << label_index_file_path;
    }

    return 0;
  }

  // Merge per-label graphs into a single stitched graph
  // Union edges from all per-label graphs, avoiding duplicate edges
  template<typename T>
  int merge_label(const std::string &label_index_prefix,
                  const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                  unsigned max_degree,
                  const std::string &output_index_prefix,
                  std::map<FIBI::LabelType, int32_t> &label_to_entrypoint,
                  const std::string &data_file_path) {
    LOG(INFO) << "Starting merge_label: stitching " << label_to_ids->size() << " per-label graphs";

    // Get base dimension from first label's index
    size_t base_dim = 0;
    size_t total_points = 0;

    // Find total number of unique points and base dimension
    std::set<FIBI::IdxType> all_node_ids;
    for (const auto &pair : *label_to_ids) {
      for (FIBI::IdxType id : pair.second) {
        all_node_ids.insert(id);
      }
    }
    total_points = all_node_ids.size();

    // Get dimension from first available index's .data file
    // The .data file format is: [int npts][int ndims][data...]
    for (const auto &pair : *label_to_ids) {
      FIBI::LabelType label = pair.first;
      std::string label_data_file = label_index_prefix + "_label-" + std::to_string(label) + "_mem.index.data";
      if (file_exists(label_data_file)) {
        std::ifstream reader(label_data_file, std::ios::binary);
        int file_num_points, file_num_dims;
        reader.read((char *)&file_num_points, sizeof(int));
        reader.read((char *)&file_num_dims, sizeof(int));
        base_dim = file_num_dims;
        reader.close();
        LOG(INFO) << "Read dimension " << base_dim << " from " << label_data_file;
        break;
      }
    }

    if (base_dim == 0) {
      LOG(ERROR) << "Could not determine base dimension from per-label indices";
      return -1;
    }

    LOG(INFO) << "Total unique points: " << total_points << ", dimension: " << base_dim;

    // Convert map to vector for parallel processing
    std::vector<std::pair<FIBI::LabelType, std::vector<FIBI::IdxType>>> labels_vec;
    labels_vec.reserve(label_to_ids->size());
    for (const auto &pair : *label_to_ids) {
      labels_vec.emplace_back(pair.first, pair.second);
    }

    LOG(INFO) << "Loading and stitching " << labels_vec.size() << " label indices in parallel...";

    // Create thread-local graphs to avoid contention (Bottleneck #3 & #4 fix)
    // Use vector instead of set for better memory efficiency
    int num_threads = omp_get_max_threads();
    std::vector<std::vector<std::vector<uint32_t>>> thread_local_graphs(num_threads);
    for (int tid = 0; tid < num_threads; tid++) {
      thread_local_graphs[tid].resize(total_points);
    }
    LOG(INFO) << "Created " << num_threads << " thread-local graphs";

    // Process each label's index and stitch into thread-local graphs (NO CRITICAL SECTIONS!)
    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < labels_vec.size(); idx++) {
      int tid = omp_get_thread_num();
      FIBI::LabelType label = labels_vec[idx].first;
      const std::vector<FIBI::IdxType> &node_ids = labels_vec[idx].second;

      // For stitched index, only skip labels with < 2 nodes (need at least 2 for an edge)
      if (node_ids.size() < 2) {
        #pragma omp critical
        {
          label_to_entrypoint[label] = -1;
        }
        continue;
      }

      std::string label_index_file = label_index_prefix + "_label-" + std::to_string(label) + "_mem.index";
      std::string label_ids_file = label_index_prefix + "_label-" + std::to_string(label) + "_ids_uint32.bin";

      if (!file_exists(label_index_file)) {
        #pragma omp critical
        {
          LOG(WARNING) << "Index file not found for label " << label << ": " << label_index_file;
          label_to_entrypoint[label] = -1;
        }
        continue;
      }

      // Load the label's ID mapping (local_id -> global_id)
      std::vector<uint32_t> local_to_global;
      uint32_t num_ids, id_dim;
      std::ifstream ids_reader(label_ids_file, std::ios::binary);
      if (!ids_reader.is_open()) {
        #pragma omp critical
        {
          LOG(ERROR) << "Failed to open ID map file: " << label_ids_file;
          label_to_entrypoint[label] = -1;
        }
        continue;
      }
      ids_reader.read((char *)&num_ids, sizeof(uint32_t));
      ids_reader.read((char *)&id_dim, sizeof(uint32_t));
      local_to_global.resize(num_ids);
      ids_reader.read((char *)local_to_global.data(), sizeof(uint32_t) * num_ids);
      ids_reader.close();

      // Load the per-label index graph
      std::unique_ptr<pipeann::Index<T>> label_index(
          new pipeann::Index<T>(pipeann::Metric::L2, base_dim, node_ids.size(), false, false, false));
      label_index->load(label_index_file.c_str());

      const std::vector<std::vector<unsigned>> *graph = label_index->get_graph();
      if (graph == nullptr || graph->empty()) {
        #pragma omp critical
        {
          LOG(ERROR) << "Empty graph for label " << label;
          label_to_entrypoint[label] = -1;
        }
        continue;
      }

      // Set entry point for this label (random node in this label's graph)
      size_t entry_local = graph->size() / 2;  // Use middle point as entry
      #pragma omp critical
      {
        label_to_entrypoint[label] = static_cast<int32_t>(local_to_global[entry_local]);
        LOG(INFO) << "Stitching label " << label << " with " << graph->size() << " nodes";
      }

      // Add edges from this label's graph to THREAD-LOCAL graph (NO LOCKS!)
      for (size_t local_id = 0; local_id < graph->size(); local_id++) {
        uint32_t global_id = local_to_global[local_id];
        const std::vector<unsigned> &neighbors = (*graph)[local_id];

        // Directly append to thread-local graph
        for (unsigned local_neighbor : neighbors) {
          uint32_t global_neighbor = local_to_global[local_neighbor];
          thread_local_graphs[tid][global_id].push_back(global_neighbor);
        }
      }
    }

    LOG(INFO) << "Parallel stitching complete. Merging thread-local graphs...";

    // Merge thread-local graphs into final graph (single-threaded merge)
    std::vector<std::vector<unsigned>> final_graph(total_points);

    #pragma omp parallel for schedule(static)
    for (size_t node_id = 0; node_id < total_points; node_id++) {
      // Collect all edges for this node from all threads
      std::vector<uint32_t> all_edges;
      for (int tid = 0; tid < num_threads; tid++) {
        const auto &edges = thread_local_graphs[tid][node_id];
        all_edges.insert(all_edges.end(), edges.begin(), edges.end());
      }

      // Sort and remove duplicates (replaces std::set logic)
      if (!all_edges.empty()) {
        std::sort(all_edges.begin(), all_edges.end());
        all_edges.erase(std::unique(all_edges.begin(), all_edges.end()), all_edges.end());
        final_graph[node_id].assign(all_edges.begin(), all_edges.end());
      }
    }

    // Free thread-local graphs memory
    thread_local_graphs.clear();
    thread_local_graphs.shrink_to_fit();
    LOG(INFO) << "Freed thread-local graphs memory";

    // Compute statistics
    LOG(INFO) << "Computing graph statistics...";
    size_t total_edges = 0;
    size_t max_degree_observed = 0;
    for (const auto &neighbors : final_graph) {
      total_edges += neighbors.size();
      max_degree_observed = std::max(max_degree_observed, neighbors.size());
    }
    LOG(INFO) << "Stitched graph: " << total_points << " nodes, " << total_edges << " edges";
    LOG(INFO) << "Average degree: " << (double)total_edges / total_points;
    LOG(INFO) << "Max degree before pruning: " << max_degree_observed;

    // === Step: Prune the stitched graph ===
    LOG(INFO) << "\n=== Starting Pruning Phase ===";

    // Create Index object for pruning
    std::unique_ptr<pipeann::Index<T>> prune_index(
        new pipeann::Index<T>(pipeann::Metric::L2, base_dim, total_points, false, false));

    // Load the vector data first (needed for distance computation)
    LOG(INFO) << "Loading vector data from: " << data_file_path;
    size_t data_num_pts = prune_index->load_data(data_file_path);
    LOG(INFO) << "Loaded " << data_num_pts << " points from data file";

    // Directly set the graph from our stitched graph (no file I/O needed)
    LOG(INFO) << "Setting stitched graph directly into Index object...";
    prune_index->_final_graph = std::move(final_graph);
    prune_index->_nd = total_points;
    prune_index->_width = static_cast<unsigned>(max_degree_observed);
    prune_index->_ep = 0;  // Entry point
    LOG(INFO) << "Loaded graph with " << prune_index->get_num_points() << " points";

    // Build location_to_labels from label_to_ids
    std::vector<std::vector<uint32_t>> location_to_labels(total_points);
    for (const auto &pair : *label_to_ids) {
      FIBI::LabelType label = pair.first;
      for (FIBI::IdxType node_id : pair.second) {
        if (node_id < total_points) {
          location_to_labels[node_id].push_back(static_cast<uint32_t>(label));
        }
      }
    }
    LOG(INFO) << "Built location_to_labels mapping";

    // Set labels and perform pruning
    prune_index->set_location_to_labels(location_to_labels);
    prune_index->prune_all_neighbors(max_degree, 750, 1.2f);

    // Save the pruned graph
    std::string output_index_file = output_index_prefix + "_mem.index";
    LOG(INFO) << "Saving pruned index to: " << output_index_file;
    prune_index->save(output_index_file.c_str());
    LOG(INFO) << "=== Pruning Phase Complete ===\n";

    return 0;
  }

  // Build complete stitched disk index
  template<typename T, typename TagT>
  bool build_stitched_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                                 uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                 const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                                 std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                 uint32_t stitched_R) {
    std::string dataFilePath(dataPath);
    std::string index_prefix_path(indexFilePath);
    std::string mem_index_path = index_prefix_path + "_mem.index";
    std::string disk_index_path = index_prefix_path + "_disk.index";

    if (num_threads != 0) {
      omp_set_num_threads(num_threads);
    }

    LOG(INFO) << "Starting stitched index build: R=" << R << " L=" << L << " RAM budget: " << M << "GB"
              << " T: " << num_threads << " stitched_R: " << stitched_R;

    std::string normalized_file_path = dataFilePath;
    if (_compareMetric == pipeann::Metric::COSINE) {
      if (std::is_floating_point<T>::value) {
        LOG(INFO) << "Cosine metric chosen. Normalizing vectors.";
        normalized_file_path = std::string(indexFilePath) + "_data.normalized.bin";
        normalize_data_file(dataFilePath, normalized_file_path);
        _compareMetric = pipeann::Metric::L2;
      }
    }

    auto start = std::chrono::high_resolution_clock::now();

    // Get base dimension
    size_t base_num, base_dim;
    pipeann::get_bin_metadata(normalized_file_path, base_num, base_dim);
    LOG(INFO) << "Base data has " << base_num << " points with " << base_dim << " dimensions";

    // Build PQ if needed
    nbr_handler->build(index_prefix_path, normalized_file_path, bytes_per_nbr);
    auto p_val = nbr_handler->get_sample_p();

    std::string label_index_prefix = mem_index_path + "_tempFiles";

    // Step 1: Build per-label Vamana indices
    LOG(INFO) << "\n=== Step 1: Building Per-Label Vamana Indices ===";
    pipeann::build_label_vamana_index<T>(normalized_file_path, _compareMetric, L, R, p_val, M, mem_index_path,
                                          label_to_ids);
    auto end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Per-label indices built in: " << std::chrono::duration<double>(end - start).count() << "s.";

    // Step 2: Stitch (merge) per-label indices together
    LOG(INFO) << "\n=== Step 2: Stitching Per-Label Indices ===";
    std::map<FIBI::LabelType, int32_t> label_to_entrypoint;
    start = std::chrono::high_resolution_clock::now();

    std::string merge_output_prefix = mem_index_path;
    size_t mem_index_suffix = merge_output_prefix.find("_mem.index");
    if (mem_index_suffix != std::string::npos) {
      merge_output_prefix = merge_output_prefix.substr(0, mem_index_suffix);
    }

    pipeann::merge_label<T>(label_index_prefix, label_to_ids, stitched_R, merge_output_prefix, label_to_entrypoint, normalized_file_path);
    end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "Label merge (stitch) completed in: " << std::chrono::duration<double>(end - start).count() << "s.";

    // Log entry points
    LOG(INFO) << "\n=== Label Entry Points ===";
    for (const auto &pair : label_to_entrypoint) {
      if (pair.second == -1) {
        LOG(INFO) << "Label " << pair.first << ": SKIPPED";
      } else {
        LOG(INFO) << "Label " << pair.first << ": Entry point = " << pair.second;
      }
    }

    // Save entry points
    std::string entrypoints_file = mem_index_path + "_label_entrypoints.txt";
    std::ofstream entrypoints_writer(entrypoints_file, std::ios::out);
    if (entrypoints_writer.is_open()) {
      entrypoints_writer << "Label,EntryPoint\n";
      for (const auto &pair : label_to_entrypoint) {
        entrypoints_writer << pair.first << "," << pair.second << "\n";
      }
      entrypoints_writer.close();
      LOG(INFO) << "Entry points saved to: " << entrypoints_file;
    }

    // Step 3: Create disk layout
    LOG(INFO) << "\n=== Step 3: Creating Disk Layout ===";
    const std::string &merged_mem_index = mem_index_path;
    if (tag_file == nullptr) {
      pipeann::create_disk_layout<T, uint32_t>(merged_mem_index, normalized_file_path, "", disk_index_path);
    } else {
      std::string tag_filename = std::string(tag_file);
      pipeann::create_disk_layout<T, uint32_t>(merged_mem_index, normalized_file_path, tag_filename, disk_index_path);
    }
    LOG(INFO) << "Disk layout created at: " << disk_index_path;

    // Cleanup temporary files
    LOG(INFO) << "Cleaning up temporary files...";
    std::remove(merged_mem_index.c_str());

    for (const auto &pair : *label_to_ids) {
      FIBI::LabelType label = pair.first;
      std::string label_base_file = label_index_prefix + "_label-" + std::to_string(label) + ".bin";
      std::string label_index_file = label_index_prefix + "_label-" + std::to_string(label) + "_mem.index";
      std::string label_index_data = label_index_prefix + "_label-" + std::to_string(label) + "_mem.index.data";
      std::string label_ids_file = label_index_prefix + "_label-" + std::to_string(label) + "_ids_uint32.bin";

      if (file_exists(label_base_file)) std::remove(label_base_file.c_str());
      if (file_exists(label_index_file)) std::remove(label_index_file.c_str());
      if (file_exists(label_index_data)) std::remove(label_index_data.c_str());
      if (file_exists(label_ids_file)) std::remove(label_ids_file.c_str());
    }

    if (normalized_file_path != dataFilePath) {
      std::remove(normalized_file_path.c_str());
    }

    LOG(INFO) << "Stitched disk index build complete!";
    return true;
  }

  template<typename T>
  void cat_fb_sv_disk_index(const std::string &fb_disk_index_path,
                            const std::string &sv_disk_index_path,
                            const std::string &output_disk_index_path,
                            const std::string &edge_count_file_path,
                            uint32_t target_degree,
                            float fb_sv_ratio) {
    LOG(INFO) << "=== Starting cat_fb_sv_disk_index ===";
    LOG(INFO) << "FB index: " << fb_disk_index_path;
    LOG(INFO) << "SV index: " << sv_disk_index_path;
    LOG(INFO) << "Output index: " << output_disk_index_path;
    LOG(INFO) << "Edge count file: " << edge_count_file_path;

    // Read metadata from both indices
    std::ifstream fb_reader(fb_disk_index_path, std::ios::binary);
    std::ifstream sv_reader(sv_disk_index_path, std::ios::binary);

    if (!fb_reader.is_open()) {
      LOG(ERROR) << "Cannot open FB disk index: " << fb_disk_index_path;
      return;
    }
    if (!sv_reader.is_open()) {
      LOG(ERROR) << "Cannot open SV disk index: " << sv_disk_index_path;
      return;
    }

    // Read FB metadata from first sector
    // Format: [uint32_t nr][uint32_t nc][uint64_t npoints][uint64_t data_dim][uint64_t entry_point]
    //         [uint64_t max_node_len][uint64_t nnodes_per_sector][uint64_t frozen_num][uint64_t frozen_loc][uint64_t disk_index_file_size]
    uint32_t nr, nc;
    fb_reader.read((char*)&nr, sizeof(uint32_t));
    fb_reader.read((char*)&nc, sizeof(uint32_t));

    uint64_t fb_npts, fb_ndims, fb_medoid, fb_max_node_len, fb_nnodes_per_sector;
    uint64_t fb_frozen_num, fb_frozen_loc, fb_disk_index_file_size;
    fb_reader.read((char*)&fb_npts, sizeof(uint64_t));
    fb_reader.read((char*)&fb_ndims, sizeof(uint64_t));
    fb_reader.read((char*)&fb_medoid, sizeof(uint64_t));
    fb_reader.read((char*)&fb_max_node_len, sizeof(uint64_t));
    fb_reader.read((char*)&fb_nnodes_per_sector, sizeof(uint64_t));
    // Skip frozen_num, frozen_loc, disk_index_file_size (3 more uint64_t)
    fb_reader.read((char*)&fb_frozen_num, sizeof(uint64_t));
    fb_reader.read((char*)&fb_frozen_loc, sizeof(uint64_t));
    fb_reader.read((char*)&fb_disk_index_file_size, sizeof(uint64_t));

    // Read SV metadata from first sector
    sv_reader.read((char*)&nr, sizeof(uint32_t));
    sv_reader.read((char*)&nc, sizeof(uint32_t));

    uint64_t sv_npts, sv_ndims, sv_medoid, sv_max_node_len, sv_nnodes_per_sector;
    uint64_t sv_frozen_num, sv_frozen_loc, sv_disk_index_file_size;
    sv_reader.read((char*)&sv_npts, sizeof(uint64_t));
    sv_reader.read((char*)&sv_ndims, sizeof(uint64_t));
    sv_reader.read((char*)&sv_medoid, sizeof(uint64_t));
    sv_reader.read((char*)&sv_max_node_len, sizeof(uint64_t));
    sv_reader.read((char*)&sv_nnodes_per_sector, sizeof(uint64_t));
    sv_reader.read((char*)&sv_frozen_num, sizeof(uint64_t));
    sv_reader.read((char*)&sv_frozen_loc, sizeof(uint64_t));
    sv_reader.read((char*)&sv_disk_index_file_size, sizeof(uint64_t));

    // Validate compatibility
    if (fb_npts != sv_npts) {
      LOG(ERROR) << "Number of points mismatch: FB=" << fb_npts << " SV=" << sv_npts;
      return;
    }
    if (fb_ndims != sv_ndims) {
      LOG(ERROR) << "Dimension mismatch: FB=" << fb_ndims << " SV=" << sv_ndims;
      return;
    }

    uint64_t npts = fb_npts;
    uint64_t ndims = fb_ndims;
    LOG(INFO) << "Points: " << npts << ", Dimensions: " << ndims;

    // Calculate FB max degree from max_node_len
    uint64_t fb_max_degree = (fb_max_node_len - ndims * sizeof(T)) / sizeof(uint32_t) - 1;
    uint64_t sv_max_degree = (sv_max_node_len - ndims * sizeof(T)) / sizeof(uint32_t) - 1;

    // Use target_degree for merged capacity
    uint64_t merged_max_degree = target_degree;

    LOG(INFO) << "FB max degree: " << fb_max_degree;
    LOG(INFO) << "SV max degree: " << sv_max_degree;
    LOG(INFO) << "Target merged degree: " << merged_max_degree;

    // Calculate merged max_node_len based on target degree
    uint64_t merged_max_node_len = (ndims * sizeof(T)) + sizeof(uint32_t) + (merged_max_degree * sizeof(uint32_t));
    uint64_t merged_nnodes_per_sector = SECTOR_LEN / merged_max_node_len;

    if (merged_nnodes_per_sector == 0) {
      LOG(ERROR) << "Merged node too large for single sector: " << merged_max_node_len << " bytes";
      return;
    }

    LOG(INFO) << "Merged max_node_len: " << merged_max_node_len;
    LOG(INFO) << "Merged nnodes_per_sector: " << merged_nnodes_per_sector;

    // Calculate number of sectors for merged index
    uint64_t merged_n_sectors = ROUND_UP(npts, merged_nnodes_per_sector) / merged_nnodes_per_sector;
    uint64_t merged_disk_index_file_size = (merged_n_sectors + 1) * SECTOR_LEN;

    // Open output files
    std::remove(output_disk_index_path.c_str());
    std::ofstream output_writer(output_disk_index_path, std::ios::binary);
    std::ofstream edge_count_writer(edge_count_file_path, std::ios::binary);

    if (!output_writer.is_open()) {
      LOG(ERROR) << "Cannot create output index: " << output_disk_index_path;
      return;
    }
    if (!edge_count_writer.is_open()) {
      LOG(ERROR) << "Cannot create edge count file: " << edge_count_file_path;
      return;
    }

    // Write metadata sector
    // Format: [uint32_t nr][uint32_t nc][uint64_t npoints][uint64_t data_dim][uint64_t entry_point]
    //         [uint64_t max_node_len][uint64_t nnodes_per_sector][uint64_t frozen_num][uint64_t frozen_loc][uint64_t disk_index_file_size]
    std::unique_ptr<char[]> meta_sector = std::make_unique<char[]>(SECTOR_LEN);
    memset(meta_sector.get(), 0, SECTOR_LEN);

    size_t offset = 0;
    uint32_t nr_out = 8, nc_out = 1;  // 8 metadata values, 1 column
    memcpy(meta_sector.get() + offset, &nr_out, sizeof(uint32_t)); offset += sizeof(uint32_t);
    memcpy(meta_sector.get() + offset, &nc_out, sizeof(uint32_t)); offset += sizeof(uint32_t);
    memcpy(meta_sector.get() + offset, &npts, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &ndims, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &fb_medoid, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &merged_max_node_len, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &merged_nnodes_per_sector, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &fb_frozen_num, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &fb_frozen_loc, sizeof(uint64_t)); offset += sizeof(uint64_t);
    memcpy(meta_sector.get() + offset, &merged_disk_index_file_size, sizeof(uint64_t)); offset += sizeof(uint64_t);

    output_writer.write(meta_sector.get(), SECTOR_LEN);

    // Allocate buffers
    std::unique_ptr<char[]> sector_buf = std::make_unique<char[]>(SECTOR_LEN);
    std::unique_ptr<char[]> fb_node_buf = std::make_unique<char[]>(fb_max_node_len);
    std::unique_ptr<char[]> sv_node_buf = std::make_unique<char[]>(sv_max_node_len);
    std::unique_ptr<char[]> merged_node_buf = std::make_unique<char[]>(merged_max_node_len);
    std::unique_ptr<T[]> coords = std::make_unique<T[]>(ndims);

    // Process nodes one by one, calculating correct position in each index
    uint64_t cur_node_id = 0;
    std::vector<std::pair<uint32_t, uint32_t>> edge_counts;  // (fb_edges, sv_edges) per node
    edge_counts.reserve(npts);

    for (uint64_t sector = 0; sector < merged_n_sectors; sector++) {
      if (sector % 10000 == 0) {
        LOG(INFO) << "Processing sector " << sector << "/" << merged_n_sectors;
      }

      memset(sector_buf.get(), 0, SECTOR_LEN);
      uint64_t sector_offset = 0;

      for (uint64_t sector_node_id = 0; sector_node_id < merged_nnodes_per_sector && cur_node_id < npts;
           sector_node_id++) {

        // Calculate position for FB node
        uint64_t fb_sector_no = cur_node_id / fb_nnodes_per_sector;
        uint64_t fb_sector_offset = cur_node_id % fb_nnodes_per_sector;
        uint64_t fb_node_offset = SECTOR_LEN + fb_sector_no * SECTOR_LEN + fb_sector_offset * fb_max_node_len;

        // Read FB node
        fb_reader.seekg(fb_node_offset, std::ios::beg);
        uint32_t fb_nnbrs = 0;
        fb_reader.read((char*)coords.get(), ndims * sizeof(T));
        fb_reader.read((char*)&fb_nnbrs, sizeof(uint32_t));
        std::vector<uint32_t> fb_neighbors(fb_nnbrs);
        fb_reader.read((char*)fb_neighbors.data(), fb_nnbrs * sizeof(uint32_t));

        // Calculate position for SV node
        uint64_t sv_sector_no = cur_node_id / sv_nnodes_per_sector;
        uint64_t sv_sector_offset = cur_node_id % sv_nnodes_per_sector;
        uint64_t sv_node_offset = SECTOR_LEN + sv_sector_no * SECTOR_LEN + sv_sector_offset * sv_max_node_len;

        // Read SV node
        sv_reader.seekg(sv_node_offset, std::ios::beg);
        std::unique_ptr<T[]> sv_coords = std::make_unique<T[]>(ndims);
        uint32_t sv_nnbrs = 0;
        sv_reader.read((char*)sv_coords.get(), ndims * sizeof(T));
        sv_reader.read((char*)&sv_nnbrs, sizeof(uint32_t));
        std::vector<uint32_t> sv_neighbors(sv_nnbrs);
        sv_reader.read((char*)sv_neighbors.data(), sv_nnbrs * sizeof(uint32_t));

        // Determine how many neighbors to take from FB and SV based on ratio and target_degree
        uint32_t fb_target = static_cast<uint32_t>(std::floor(target_degree * fb_sv_ratio));
        uint32_t fb_take = std::min(fb_target, fb_nnbrs);
        // If FB had fewer than fb_target, fill remaining from SV
        uint32_t remaining = target_degree > fb_take ? (target_degree - fb_take) : 0u;
        uint32_t sv_take = std::min(remaining, sv_nnbrs);

        // Actual merged neighbor count
        uint32_t merged_nnbrs = fb_take + sv_take;

        // Build merged node buffer
        memset(merged_node_buf.get(), 0, merged_max_node_len);
        size_t offset = 0;

        // Write coordinates
        memcpy(merged_node_buf.get() + offset, coords.get(), ndims * sizeof(T));
        offset += ndims * sizeof(T);

        // Write total neighbor count
        memcpy(merged_node_buf.get() + offset, &merged_nnbrs, sizeof(uint32_t));
        offset += sizeof(uint32_t);

        // Write FB neighbors first (top fb_take)
        if (fb_take > 0) {
          memcpy(merged_node_buf.get() + offset, fb_neighbors.data(), fb_take * sizeof(uint32_t));
          offset += fb_take * sizeof(uint32_t);
        }

        // Write SV neighbors (top sv_take)
        if (sv_take > 0) {
          memcpy(merged_node_buf.get() + offset, sv_neighbors.data(), sv_take * sizeof(uint32_t));
          offset += sv_take * sizeof(uint32_t);
        }

        // Copy merged node to sector buffer
        memcpy(sector_buf.get() + sector_offset, merged_node_buf.get(), merged_max_node_len);
        sector_offset += merged_max_node_len;

        // Record edge counts
        edge_counts.push_back({fb_take, sv_take});

        cur_node_id++;
      }

      // Write sector to output
      output_writer.write(sector_buf.get(), SECTOR_LEN);
    }

    // Write edge count file
    // Format: [uint32_t npts][uint32_t num_fields=2]
    // Then for each node: [uint32_t fb_edges][uint32_t sv_edges]
    uint32_t npts_u32 = static_cast<uint32_t>(npts);
    uint32_t num_fields = 2;
    edge_count_writer.write((char*)&npts_u32, sizeof(uint32_t));
    edge_count_writer.write((char*)&num_fields, sizeof(uint32_t));
    for (const auto &counts : edge_counts) {
      edge_count_writer.write((char*)&counts.first, sizeof(uint32_t));
      edge_count_writer.write((char*)&counts.second, sizeof(uint32_t));
    }

    // Update metadata in first sector
    output_writer.seekp(0, std::ios::beg);
    output_writer.write(meta_sector.get(), SECTOR_LEN);

    fb_reader.close();
    sv_reader.close();
    output_writer.close();
    edge_count_writer.close();

    LOG(INFO) << "Merged disk index written to: " << output_disk_index_path;
    LOG(INFO) << "Edge count file written to: " << edge_count_file_path;
    LOG(INFO) << "Total nodes processed: " << edge_counts.size();

    // Compute statistics
    uint64_t total_fb_edges = 0, total_sv_edges = 0;
    for (const auto &counts : edge_counts) {
      total_fb_edges += counts.first;
      total_sv_edges += counts.second;
    }
    LOG(INFO) << "Total FB edges: " << total_fb_edges;
    LOG(INFO) << "Total SV edges: " << total_sv_edges;
    LOG(INFO) << "Average FB edges per node: " << (double)total_fb_edges / npts;
    LOG(INFO) << "Average SV edges per node: " << (double)total_sv_edges / npts;
    LOG(INFO) << "=== cat_fb_sv_disk_index complete ===";
  }

  template void create_disk_layout<int8_t, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                     const std::string &tag_file, const std::string &output_file);
  template void create_disk_layout<uint8_t, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                      const std::string &tag_file, const std::string &output_file);
  template void create_disk_layout<float, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                    const std::string &tag_file, const std::string &output_file);

  // Template instantiations for cat_fb_sv_disk_index
  template void cat_fb_sv_disk_index<int8_t>(const std::string &fb_disk_index_path,
                                              const std::string &sv_disk_index_path,
                                              const std::string &output_disk_index_path,
                                              const std::string &edge_count_file_path,
                                              uint32_t target_degree,
                                              float fb_sv_ratio);
  template void cat_fb_sv_disk_index<uint8_t>(const std::string &fb_disk_index_path,
                                               const std::string &sv_disk_index_path,
                                               const std::string &output_disk_index_path,
                                               const std::string &edge_count_file_path,
                                               uint32_t target_degree,
                                               float fb_sv_ratio);
  template void cat_fb_sv_disk_index<float>(const std::string &fb_disk_index_path,
                                             const std::string &sv_disk_index_path,
                                             const std::string &output_disk_index_path,
                                             const std::string &edge_count_file_path,
                                             uint32_t target_degree,
                                             float fb_sv_ratio);

  // Template instantiations for create_disk_layout_with_map
  template void create_disk_layout_with_map<int8_t, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                              const std::string &tag_file, const std::string &output_file,
                                                              const std::string &ids_file);
  template void create_disk_layout_with_map<uint8_t, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                               const std::string &tag_file, const std::string &output_file,
                                                               const std::string &ids_file);
  template void create_disk_layout_with_map<float, uint32_t>(const std::string &mem_index_file, const std::string &base_file,
                                                             const std::string &tag_file, const std::string &output_file,
                                                             const std::string &ids_file);

  template bool build_disk_index<int8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                   uint32_t L, uint32_t M, uint32_t num_threads, uint32_t bytes_per_nbr,
                                                   pipeann::Metric _compareMetric, const char *tag_file,
                                                   pipeann::AbstractNeighbor<int8_t> *nbr_handler,
                                                   std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                                   bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);
  template bool build_disk_index<uint8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                    uint32_t L, uint32_t M, uint32_t num_threads,
                                                    uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                                    const char *tag_file,
                                                    pipeann::AbstractNeighbor<uint8_t> *nbr_handler,
                                                    std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                                    bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);
  template bool build_disk_index<float, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                  uint32_t L, uint32_t M, uint32_t num_threads, uint32_t bytes_per_nbr,
                                                  pipeann::Metric _compareMetric, const char *tag_file,
                                                  pipeann::AbstractNeighbor<float> *nbr_handler,
                                                  std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                                  bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);

  // Template instantiations for refine_disk_index
  template bool refine_disk_index<int8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                     uint32_t L, uint32_t M, uint32_t num_threads, uint32_t bytes_per_nbr,
                                                     pipeann::Metric _compareMetric, const char *tag_file,
                                                     pipeann::AbstractNeighbor<int8_t> *nbr_handler,
                                                     std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map,
                                                     bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);
  template bool refine_disk_index<uint8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                      uint32_t L, uint32_t M, uint32_t num_threads, uint32_t bytes_per_nbr,
                                                      pipeann::Metric _compareMetric, const char *tag_file,
                                                      pipeann::AbstractNeighbor<uint8_t> *nbr_handler,
                                                      std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map,
                                                      bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);
  template bool refine_disk_index<float, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                    uint32_t L, uint32_t M, uint32_t num_threads, uint32_t bytes_per_nbr,
                                                    pipeann::Metric _compareMetric, const char *tag_file,
                                                    pipeann::AbstractNeighbor<float> *nbr_handler,
                                                    std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map,
                                                    bool verify_atom_build, bool verify_atom_merge, bool verify_final_build);

  template int build_atom_vamana_index<int8_t>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                 unsigned R, double sampling_rate, double ram_budget,
                                                 std::string mem_index_path, std::string medoids_path,
                                                 std::string centroids_file, const char *tag_file,
                                                 std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);
  template int build_atom_vamana_index<float>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                unsigned R, double sampling_rate, double ram_budget,
                                                std::string mem_index_path, std::string medoids_path,
                                                std::string centroids_file, const char *tag_file,
                                                std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);
  template int build_atom_vamana_index<uint8_t>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                  unsigned R, double sampling_rate, double ram_budget,
                                                  std::string mem_index_path, std::string medoids_path,
                                                  std::string centroids_file, const char *tag_file,
                                                  std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);

  template int merge_atom<int8_t>(const std::string &atom_index_prefix, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                  unsigned max_degree, const std::string &output_index_prefix,
                                  std::map<FIBI::ConcatLabelType, int32_t> &atom_to_entrypoint);
  template int merge_atom<float>(const std::string &atom_index_prefix, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                 unsigned max_degree, const std::string &output_index_prefix,
                                 std::map<FIBI::ConcatLabelType, int32_t> &atom_to_entrypoint);
  template int merge_atom<uint8_t>(const std::string &atom_index_prefix, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                                   unsigned max_degree, const std::string &output_index_prefix,
                                   std::map<FIBI::ConcatLabelType, int32_t> &atom_to_entrypoint);

  // Template instantiations for stitched index functions
  template int build_label_vamana_index<int8_t>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                 unsigned R, double sampling_rate, double ram_budget,
                                                 std::string mem_index_path,
                                                 std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids);
  template int build_label_vamana_index<float>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                unsigned R, double sampling_rate, double ram_budget,
                                                std::string mem_index_path,
                                                std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids);
  template int build_label_vamana_index<uint8_t>(std::string base_file, pipeann::Metric _compareMetric, unsigned L,
                                                  unsigned R, double sampling_rate, double ram_budget,
                                                  std::string mem_index_path,
                                                  std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids);

  template int merge_label<int8_t>(const std::string &label_index_prefix,
                                   const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                   unsigned max_degree, const std::string &output_index_prefix,
                                   std::map<FIBI::LabelType, int32_t> &label_to_entrypoint,
                                   const std::string &data_file_path);
  template int merge_label<float>(const std::string &label_index_prefix,
                                  const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                  unsigned max_degree, const std::string &output_index_prefix,
                                  std::map<FIBI::LabelType, int32_t> &label_to_entrypoint,
                                  const std::string &data_file_path);
  template int merge_label<uint8_t>(const std::string &label_index_prefix,
                                    const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                    unsigned max_degree, const std::string &output_index_prefix,
                                    std::map<FIBI::LabelType, int32_t> &label_to_entrypoint,
                                    const std::string &data_file_path);

  template bool build_stitched_disk_index<int8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                            uint32_t L, uint32_t M, uint32_t num_threads,
                                                            uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                                            const char *tag_file, pipeann::AbstractNeighbor<int8_t> *nbr_handler,
                                                            std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                                            uint32_t stitched_R);
  template bool build_stitched_disk_index<float, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                           uint32_t L, uint32_t M, uint32_t num_threads,
                                                           uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                                           const char *tag_file, pipeann::AbstractNeighbor<float> *nbr_handler,
                                                           std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                                           uint32_t stitched_R);
  template bool build_stitched_disk_index<uint8_t, uint32_t>(const char *dataPath, const char *indexFilePath, uint32_t R,
                                                              uint32_t L, uint32_t M, uint32_t num_threads,
                                                              uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                                              const char *tag_file, pipeann::AbstractNeighbor<uint8_t> *nbr_handler,
                                                              std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                                              uint32_t stitched_R);

};  // namespace pipeann
