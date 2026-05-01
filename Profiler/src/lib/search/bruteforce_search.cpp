#include "aligned_file_reader.h"
#include "ssd_index.h"
#include <algorithm>
#include <omp.h>
#include <chrono>
#include <queue>
#include <iomanip>
#include "utils/timer.h"
#include "utils.h"

#include "flag.h"

namespace pipeann {
  
  template<typename T, typename TagT>
  size_t SSDIndex<T, TagT>::filter_bruteforce_search(
      const T *query1,
      const uint64_t k_search,
      const std::vector<uint32_t> &node_set,
      std::vector<FIBI::item> &result_items
    ) {

    // Get query buffer for aligned memory
    auto query_buf = pop_query_buf(query1);
    void *ctx = reader->get_ctx();
    const T *query = query_buf->aligned_query_T;
    query_buf->reset();

    // Data buffers
    T *data_buf = query_buf->coord_scratch;
    float *dist_scratch = query_buf->aligned_dist_scratch;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // Initialize neighbor handler for distance computations
    nbr_handler->initialize_query(query, query_buf);

    // Step 1: Scan only nodes in node_set using PQ vectors (compressed distances)
    std::vector<std::pair<float, uint32_t>> pq_distances;  // (pq_dist, node_id)
    pq_distances.reserve(node_set.size());

    // Process nodes in batches using PQ distance computation
    const uint32_t batch_size = 256;
    std::vector<uint32_t> batch_ids(batch_size);
    std::vector<float> batch_dists(batch_size);

    // Convert node_set to vector for batch processing
    std::vector<uint32_t> filtered_nodes(node_set.begin(), node_set.end());

    // Process filtered nodes in batches
    for (uint32_t batch_start = 0; batch_start < filtered_nodes.size(); batch_start += batch_size) {
      uint32_t batch_end = std::min(batch_start + batch_size, (uint32_t)filtered_nodes.size());
      uint32_t batch_actual_size = batch_end - batch_start;

      // Fill batch IDs from filtered nodes
      for (uint32_t i = 0; i < batch_actual_size; i++) {
        batch_ids[i] = filtered_nodes[batch_start + i];
      }

      // Compute PQ distances for batch
      nbr_handler->compute_dists(query_buf, batch_ids.data(), batch_actual_size);

      // Copy distances from query buffer
      for (uint32_t i = 0; i < batch_actual_size; i++) {
        pq_distances.push_back({query_buf->aligned_dist_scratch[i], batch_ids[i]});
      }
    }

    // Step 2: Partial sort using nth_element for O(n) complexity instead of O(n log n)
    // This extracts top-k*2 candidates without full sorting, much faster
    uint32_t num_to_fetch = std::min((uint32_t) k_search, (uint32_t) filtered_nodes.size());
    num_to_fetch = std::min(num_to_fetch, (uint32_t) pq_distances.size());

    // Use partial_sort for O(n log k) partial sorting
    if (pq_distances.size() > num_to_fetch) {
      // partial_sort: sorts the first num_to_fetch elements
      std::partial_sort(pq_distances.begin(), pq_distances.begin() + num_to_fetch, pq_distances.end());
    } else {
      // If we have fewer than top-k*2, just sort all
      std::sort(pq_distances.begin(), pq_distances.end());
    }

    // Step 5: Use PQ distances directly as final results (no full vector fetch)
    // Copy top-k results from pq_distances (already partially sorted)
    uint64_t result_count = 0;
    for (size_t i = 0; i < pq_distances.size() && result_count < k_search; i++) {
      result_items.push_back({id2tag(pq_distances[i].second), pq_distances[i].first});
      result_count++;
    }

    push_query_buf(query_buf);

    return result_count;
  }

  // Refine results by fetching full vectors and computing exact distances for top-fetch_size candidates
  // Input: res_tags and res_dists from PQ search, num_results, fetch_size (number of top results to refine)
  // Output: res_tags and res_dists reordered with exact distances
  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::refine_with_exact_distance(const T *query1, std::vector<FIBI::item> &all_results, uint64_t fetch_size) {

    // Validate inputs
    if (all_results.empty() || fetch_size == 0) {
      return;
    }

    // partial reorder all_results to get top fetch_size candidates
    std::partial_sort(
        all_results.begin(),
        all_results.begin() + fetch_size,
        all_results.end(),
        [](const FIBI::item &a, const FIBI::item &b) { return a.dist < b.dist; }
    );

    // Get query buffer for aligned memory
    auto query_buf = pop_query_buf(query1);
    void *ctx = reader->get_ctx();
    const T *query = query_buf->aligned_query_T;
    query_buf->reset();

    // Data buffers
    T *data_buf = query_buf->coord_scratch;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // Step 1: Prepare I/O requests for top fetch_size candidates
    std::vector<std::pair<float, TagT>> candidates;  // (exact_dist, tag)
    std::vector<IORequest> read_reqs;
    char *sector_scratch = query_buf->sector_scratch;
    uint64_t sector_idx = 0;

    // Convert ids to node_ids for I/O
    for (uint64_t i = 0; i < fetch_size; i++) {
      uint32_t node_id = all_results[i].id;

      uint32_t loc = id2loc(node_id);
      uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;
      auto sector_buf = sector_scratch + sector_idx * size_per_io;

      if (sector_idx < MAX_N_SECTOR_READS) {
        read_reqs.emplace_back(
            IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len, sector_scratch));
        sector_idx++;
      }
    }

    // Step 2: Read all candidate vectors from SSD
    if (!read_reqs.empty()) {
      reader->read_alloc(read_reqs, ctx, nullptr);
    }

    // Step 3: Compute exact distances for fetched vectors and collect candidates
    for (size_t i = 0; i < fetch_size; i++) {
      uint32_t node_id = all_results[i].id;
      uint32_t loc = id2loc(node_id);
      char *node_disk_buf = offset_to_loc(sector_scratch + i * size_per_io, loc);
      T *node_fp_coords = offset_to_node_coords(node_disk_buf);

      // Copy and compute exact distance
      T *node_fp_coords_copy = data_buf;
      memcpy(node_fp_coords_copy, node_fp_coords, data_dim * sizeof(T));
      float exact_dist = dist_cmp->compare(query, node_fp_coords_copy, (unsigned) aligned_dim);

      // Store with id for result mapping
      candidates.push_back({exact_dist, node_id});
    }

    // Step 4: Sort candidates by exact distance (counted as computation)
    std::sort(candidates.begin(), candidates.end());

    // Step 5: Replace all_results with refined results (only fetch_size items)
    all_results.clear();
    all_results.reserve(fetch_size);
    for (size_t i = 0; i < fetch_size; i++) {
      all_results.push_back({candidates[i].second, candidates[i].first});
    }

    push_query_buf(query_buf);
  }

  // ============================================================================
  // ============================================================================
  // ============================================================================

  template<typename T, typename TagT>
  size_t SSDIndex<T, TagT>::bruteforce_search(const T *query1, const uint64_t k_search, TagT *res_tags,
                                              float *res_dists, QueryStats *stats, uint64_t fetch_size) {
    Timer query_timer;

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    // Timing breakdown variables
    auto breakdown_total_start = std::chrono::high_resolution_clock::now();
    uint64_t breakdown_io_us = 0;
    uint64_t breakdown_computation_us = 0;
    auto breakdown_io_timer = std::chrono::high_resolution_clock::now();
    auto breakdown_computation_timer = std::chrono::high_resolution_clock::now();
    #endif

    // Get query buffer for aligned memory
    auto query_buf = pop_query_buf(query1);
    void *ctx = reader->get_ctx();
    const T *query = query_buf->aligned_query_T;
    query_buf->reset();

    // Data buffers
    T *data_buf = query_buf->coord_scratch;
    float *dist_scratch = query_buf->aligned_dist_scratch;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // Initialize neighbor handler for distance computations
    nbr_handler->initialize_query(query, query_buf);

    if (stats != nullptr) {
      stats->n_hops = 0;
      stats->n_ios = 0;
      stats->n_cmps = 0;
    }

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    breakdown_computation_timer = std::chrono::high_resolution_clock::now();
    #endif

    // Scan all nodes using PQ vectors (compressed distances)
    std::vector<std::pair<float, uint32_t>> pq_distances;  // (pq_dist, node_id)
    pq_distances.reserve(num_points);

    // Process all nodes in batches using PQ distance computation
    const uint32_t batch_size = 256;
    std::vector<uint32_t> batch_ids(batch_size);
    std::vector<float> batch_dists(batch_size);

    for (uint32_t start_id = 0; start_id < num_points; start_id += batch_size) {
      uint32_t end_id = std::min(start_id + batch_size, (uint32_t)num_points);
      uint32_t batch_actual_size = end_id - start_id;

      // Fill batch IDs
      for (uint32_t i = 0; i < batch_actual_size; i++) {
        batch_ids[i] = start_id + i;
      }

      // Compute PQ distances for batch
      nbr_handler->compute_dists(query_buf, batch_ids.data(), batch_actual_size);

      // Copy distances from query buffer
      for (uint32_t i = 0; i < batch_actual_size; i++) {
        pq_distances.push_back({query_buf->aligned_dist_scratch[i], batch_ids[i]});
        if (stats != nullptr) {
          stats->n_cmps++;
        }
      }
    }

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    auto breakdown_computation_end = std::chrono::high_resolution_clock::now();
    breakdown_computation_us += std::chrono::duration_cast<std::chrono::microseconds>(breakdown_computation_end - breakdown_computation_timer).count();
    #endif

    // Determine how many candidates to fetch from disk for exact reranking
    uint64_t num_to_fetch = (fetch_size > 0) ? fetch_size : k_search;
    num_to_fetch = std::min(num_to_fetch, (uint64_t) pq_distances.size());
    num_to_fetch = std::min(num_to_fetch, (uint64_t) MAX_N_SECTOR_READS);

    // Partial sort to get top num_to_fetch by PQ distance
    if (pq_distances.size() > num_to_fetch) {
      std::partial_sort(pq_distances.begin(), pq_distances.begin() + num_to_fetch, pq_distances.end());
    } else {
      std::sort(pq_distances.begin(), pq_distances.end());
    }

    if (stats != nullptr) {
      stats->num_to_fetch = num_to_fetch;
    }

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    breakdown_io_timer = std::chrono::high_resolution_clock::now();
    #endif

    // Fetch top candidates from disk and compute exact distances
    std::vector<IORequest> read_reqs;
    char *sector_scratch = query_buf->sector_scratch;

    for (uint64_t i = 0; i < num_to_fetch; i++) {
      uint32_t node_id = pq_distances[i].second;
      uint32_t loc = id2loc(node_id);
      uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;
      auto sector_buf = sector_scratch + i * size_per_io;
      read_reqs.emplace_back(
          IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len, sector_scratch));
    }

    if (!read_reqs.empty()) {
      reader->read_alloc(read_reqs, ctx, nullptr);
    }

    if (stats != nullptr) {
      stats->n_ios += num_to_fetch;
    }

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    auto breakdown_io_end = std::chrono::high_resolution_clock::now();
    breakdown_io_us += std::chrono::duration_cast<std::chrono::microseconds>(breakdown_io_end - breakdown_io_timer).count();
    breakdown_computation_timer = std::chrono::high_resolution_clock::now();
    #endif

    // Compute exact distances and collect candidates
    std::vector<std::pair<float, uint32_t>> candidates;
    candidates.reserve(num_to_fetch);

    for (uint64_t i = 0; i < num_to_fetch; i++) {
      uint32_t node_id = pq_distances[i].second;
      uint32_t loc = id2loc(node_id);
      char *node_disk_buf = offset_to_loc(sector_scratch + i * size_per_io, loc);
      T *node_fp_coords = offset_to_node_coords(node_disk_buf);

      T *node_fp_coords_copy = data_buf;
      memcpy(node_fp_coords_copy, node_fp_coords, data_dim * sizeof(T));
      float exact_dist = dist_cmp->compare(query, node_fp_coords_copy, (unsigned) aligned_dim);

      candidates.push_back({exact_dist, node_id});
    }

    // Sort by exact distance
    std::sort(candidates.begin(), candidates.end());

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    breakdown_computation_end = std::chrono::high_resolution_clock::now();
    breakdown_computation_us += std::chrono::duration_cast<std::chrono::microseconds>(breakdown_computation_end - breakdown_computation_timer).count();
    #endif

    // Return top-k results
    uint64_t result_count = std::min(k_search, (uint64_t) candidates.size());
    for (uint64_t i = 0; i < result_count; i++) {
      res_tags[i] = id2tag(candidates[i].second);
      if (res_dists != nullptr) {
        res_dists[i] = candidates[i].first;
      }
    }

    push_query_buf(query_buf);

    #if FILTER_BRUTEFORCE_SEARCH_BREAKDOWN
    auto breakdown_total_end = std::chrono::high_resolution_clock::now();
    uint64_t breakdown_total_us = std::chrono::duration_cast<std::chrono::microseconds>(breakdown_total_end - breakdown_total_start).count();
    if (stats != nullptr) {
      stats->io_us = breakdown_io_us;
      stats->cpu_us = breakdown_computation_us;
    }
    #endif

    if (stats != nullptr) {
      stats->total_us = (double) query_timer.elapsed();
    }

    return result_count;
  }
  // Template instantiations
  template class SSDIndex<float>;
  template class SSDIndex<int8_t>;
  template class SSDIndex<uint8_t>;
}  // namespace pipeann
