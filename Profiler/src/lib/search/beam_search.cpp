#include "aligned_file_reader.h"
#include "utils/libcuckoo/cuckoohash_map.hh"
#include "ssd_index.h"
#include <malloc.h>
#include <algorithm>
#include <filesystem>

#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <iomanip>
#include "utils/timer.h"
#include "utils/tsl/robin_map.h"
#include "utils.h"
#include "utils/page_cache.h"

#include <unistd.h>
#include <sys/syscall.h>
#include "linux_aligned_file_reader.h"

#include "flag.h"

namespace pipeann {

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::do_beam_search_with_entry(const T *query1, uint32_t entry_point, uint32_t mem_L,
                                                     uint32_t l_search, const uint32_t beam_width,
                                                     std::vector<Neighbor> &expanded_nodes_info,
                                                     QueryStats *stats) {

    uint32_t original_l_search = l_search;

    auto query_buf = pop_query_buf(query1);

    void *ctx = reader->get_ctx();

    const T *query = query_buf->aligned_query_T;

    // reset query
    query_buf->reset();

    // pointers to current vector for comparison
    T *data_buf = query_buf->coord_scratch;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // sector scratch
    char *sector_scratch = query_buf->sector_scratch;
    uint64_t &sector_scratch_idx = query_buf->sector_idx;

    nbr_handler->initialize_query(query, query_buf);
    float *dist_scratch = query_buf->aligned_dist_scratch;

    std::vector<Neighbor> retset;
    retset.resize(mem_L + 10 * l_search);
    tsl::robin_set<uint64_t> visited(4096);

    // re-naming `expanded_nodes_info` to not change rest of the code
    std::vector<Neighbor> &full_retset = expanded_nodes_info;
    full_retset.reserve(10 * l_search);

    unsigned cur_list_size = 0;
    auto compute_and_add_to_retset = [&](const unsigned *node_ids, const uint64_t n_ids) {
      nbr_handler->compute_dists(query_buf, node_ids, n_ids);
      for (uint64_t i = 0; i < n_ids; ++i) {
        retset[cur_list_size].id = node_ids[i];
        retset[cur_list_size].distance = dist_scratch[i];
        retset[cur_list_size++].flag = true;
        visited.insert(node_ids[i]);
      }
    };

    // Initialize with entry point
    compute_and_add_to_retset(&entry_point, 1);
    
    std::sort(retset.begin(), retset.begin() + cur_list_size);

    // cleared every iteration
    std::vector<unsigned> frontier;     // 다음에 탐색할 노드 ID들
    using fnhood_t = std::tuple<unsigned, unsigned, char *>;
    std::vector<fnhood_t> frontier_nhoods;  // frontier의 이웃 정보들
    std::vector<IORequest> frontier_read_reqs; // frontier의 I/O 요청들
    std::vector<uint32_t> vec_rdlocks;

    std::vector<uint64_t> page_ref{};

    unsigned k = 0;
    int iteration = 0;
    while (k < cur_list_size) {
      iteration++;

      // clear iteration state
      frontier.clear();
      frontier_nhoods.clear();
      frontier_read_reqs.clear();
      vec_rdlocks.clear();
      sector_scratch_idx = 0;
      // find new beam
      // 여기서 frontier 채우기, beam_width 개수만큼, 아직 처리되지 않은 노드들로, 앞에서부터
      uint32_t marker = k;
      uint32_t num_seen = 0;
      while (marker < cur_list_size && frontier.size() < beam_width && num_seen < beam_width) {
        if (retset[marker].flag) {
          num_seen++;
          frontier.push_back(retset[marker].id);
          retset[marker].flag = false;
        }
        marker++;
      }

      // read nhoods of frontier ids
      std::vector<uint32_t> locked;
      if (!frontier.empty()) {
        if (stats != nullptr)
          stats->n_hops++;
        // locked = this->lock_idx(idx_lock_table, kInvalidID, frontier, true);
        for (uint64_t i = 0; i < frontier.size(); i++) {
          uint32_t id = frontier[i];
          uint32_t loc = this->id2loc(id);
          uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;
          auto sector_buf = sector_scratch + sector_scratch_idx * size_per_io;
          fnhood_t fnhood = std::make_tuple(id, loc, sector_buf);
          sector_scratch_idx++;
          frontier_nhoods.push_back(fnhood);
          // 디스트에서 이 노드ㅡ이 정보 읽기 요청 준비
          frontier_read_reqs.emplace_back(
              IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len, sector_scratch));
          if (stats != nullptr) {
            stats->n_4k++;
            stats->n_ios++;
          }
        }
        // 한번에 읽기
        reader->read_alloc(frontier_read_reqs, ctx, &page_ref);
        // this->unlock_idx(idx_lock_table, locked);
      }

      auto nk = cur_list_size;
      unsigned prev_cur_list_size = cur_list_size;
      // frontier 노드들 처리
      for (auto &frontier_nhood : frontier_nhoods) {
        auto [id, loc, sector_buf] = frontier_nhood;
        char *node_disk_buf = offset_to_loc(sector_buf, loc);
        // 노드의 이웃들 확인
        unsigned *node_buf = offset_to_node_nhood(node_disk_buf);
        uint64_t nnbrs = (uint64_t) (*node_buf);
        T *node_fp_coords = offset_to_node_coords(node_disk_buf);

        // exact distance 계산해서 full_retset에 추가
        T *node_fp_coords_copy = data_buf;
        memcpy(node_fp_coords_copy, node_fp_coords, data_dim * sizeof(T));
        float cur_expanded_dist = dist_cmp->compare(query, node_fp_coords_copy, (unsigned) aligned_dim);
        full_retset.push_back(Neighbor(id, cur_expanded_dist, true));

        // 이웃들 pq 거리 계산
        unsigned *node_nbrs = (node_buf + 1);
        // compute node_nbrs <-> query dist in PQ space
        nbr_handler->compute_dists(query_buf, node_nbrs, nnbrs);

        // process prefetch-ed nhood
        for (uint64_t m = 0; m < nnbrs; ++m) {
          unsigned id = node_nbrs[m];
          if (unlikely(id > this->cur_id)) {
            LOG(ERROR) << "ID is larger than current ID, " << id << " vs " << this->cur_id;
            crash();
          }
          // Operation 4: Visited set lookup and update
          if (visited.find(id) != visited.end()) {
            continue;
          } else {
            visited.insert(id);
            float dist = dist_scratch[m];
  
            if (dist >= retset[cur_list_size - 1].distance && (cur_list_size == l_search))
              continue;
            Neighbor nn(id, dist, true);
            // variable search_L for deleted nodes.
            // Return position in sorted list where nn inserted.

            // Operation 5: Insert into result pool (includes binary search)
            auto r = InsertIntoPool(retset.data(), cur_list_size, nn);

            if (cur_list_size < l_search) {
              ++cur_list_size;
              if (unlikely(cur_list_size >= retset.size())) {
                retset.resize(2 * cur_list_size);
              }
            }

            if (r < nk)
              nk = r;
          }
        }
      }

      // update best inserted position
      if (nk <= k)
        k = nk;
      else
        ++k;
    }

    // re-sort by distance
    std::sort(full_retset.begin(), full_retset.end(),
              [](const Neighbor &left, const Neighbor &right) { return left < right; });

    reader->deref(&page_ref, ctx);

    push_query_buf(query_buf);

  }

  template<typename T, typename TagT>
  size_t SSDIndex<T, TagT>::filter_beam_search(const T *query, const uint64_t k_search, const uint32_t entry_point,
                                               const uint32_t mem_L, const uint64_t l_search, const uint64_t beam_width, std::vector<FIBI::item> &result_items,
                                               QueryStats *stats
                                               ) {
    // iterate to fixed point
    // std::shared_lock lk(merge_lock);
    std::vector<Neighbor> expanded_nodes_info;
    this->do_beam_search_with_entry(query, entry_point, mem_L, (uint32_t) l_search, (uint32_t) beam_width,
                                    expanded_nodes_info, stats);
    uint64_t res_count = 0;
    for (uint32_t i = 0; i < l_search && res_count < k_search && i < expanded_nodes_info.size(); i++) {
      result_items.push_back({id2tag(expanded_nodes_info[i].id), expanded_nodes_info[i].distance});
      res_count++;
    }
    return res_count;
  }


  // ===========================================================================
  // ===========================================================================
  // ===========================================================================


  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::do_beam_search(const T *query1, uint32_t mem_L, uint32_t l_search, const uint32_t beam_width,
                                         std::vector<Neighbor> &expanded_nodes_info,
                                         tsl::robin_map<uint32_t, T *> *coord_map, T *coord_buf, QueryStats *stats,
                                         tsl::robin_set<uint32_t> *exclude_nodes /* tags */, bool dyn_search_l,
                                         std::vector<uint64_t> *passthrough_page_ref, uint32_t allowed_degree) {
    uint32_t original_l_search = l_search;

    // Timing breakdown variables
    auto breakdown_total_start = std::chrono::high_resolution_clock::now();
    uint64_t breakdown_io_us = 0;
    uint64_t breakdown_computation_us = 0;
    auto breakdown_io_timer = std::chrono::high_resolution_clock::now();
    auto breakdown_computation_timer = std::chrono::high_resolution_clock::now();

    auto diskSearchBegin = std::chrono::high_resolution_clock::now();

    auto query_buf = pop_query_buf(query1);
    void *ctx = reader->get_ctx();

    const T *query = query_buf->aligned_query_T;

    // reset query
    query_buf->reset();

    // pointers to current vector for comparison
    T *data_buf = query_buf->coord_scratch;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // sector scratch
    char *sector_scratch = query_buf->sector_scratch;
    uint64_t &sector_scratch_idx = query_buf->sector_idx;

    nbr_handler->initialize_query(query, query_buf);
    float *dist_scratch = query_buf->aligned_dist_scratch;

    Timer query_timer, io_timer, cpu_timer;
    std::vector<Neighbor> retset;
    retset.resize(mem_L + 10 * l_search);
    tsl::robin_set<uint64_t> visited(4096);

    // re-naming `expanded_nodes_info` to not change rest of the code
    std::vector<Neighbor> &full_retset = expanded_nodes_info;
    full_retset.reserve(10 * l_search);

    unsigned cur_list_size = 0;
    auto compute_and_add_to_retset = [&](const unsigned *node_ids, const uint64_t n_ids) {
      nbr_handler->compute_dists(query_buf, node_ids, n_ids);
      for (uint64_t i = 0; i < n_ids; ++i) {
        retset[cur_list_size].id = node_ids[i];
        retset[cur_list_size].distance = dist_scratch[i];
        retset[cur_list_size++].flag = true;
        visited.insert(node_ids[i]);
      }
    };

    if (mem_L) {
      std::vector<unsigned> mem_tags(mem_L);
      std::vector<float> mem_dists(mem_L);
      mem_index_->search_with_tags(query, mem_L, mem_L, mem_tags.data(), mem_dists.data());
      compute_and_add_to_retset(mem_tags.data(), std::min((unsigned) mem_L, (unsigned) l_search));
    } else {
      // Do not use optimized start point.
      compute_and_add_to_retset(&medoid, 1);
    }

    std::sort(retset.begin(), retset.begin() + cur_list_size);

    unsigned cmps = 0;
    unsigned hops = 0;
    unsigned num_ios = 0;
    unsigned k = 0;

    // cleared every iteration
    std::vector<unsigned> frontier;
    using fnhood_t = std::tuple<unsigned, unsigned, char *>;
    std::vector<fnhood_t> frontier_nhoods;
    std::vector<IORequest> frontier_read_reqs;
    std::vector<uint32_t> vec_rdlocks;

    std::vector<uint64_t> new_page_ref{};
    std::vector<uint64_t> &page_ref = passthrough_page_ref ? *passthrough_page_ref : new_page_ref;

    uint64_t coord_buf_idx = 0;  // used by coord_map
    while (k < cur_list_size) {
      auto nk = cur_list_size;
      // clear iteration state
      frontier.clear();
      frontier_nhoods.clear();
      frontier_read_reqs.clear();
      vec_rdlocks.clear();
      sector_scratch_idx = 0;
      // find new beam
      // WAS: uint64_t marker = k - 1;
      uint32_t marker = k;
      uint32_t num_seen = 0;
      while (marker < cur_list_size && frontier.size() < beam_width && num_seen < beam_width) {
        if (retset[marker].flag) {
          num_seen++;
          frontier.push_back(retset[marker].id);
          retset[marker].flag = false;
        }
        marker++;
      }

      // read nhoods of frontier ids
      std::vector<uint32_t> locked;
      if (!frontier.empty()) {
        if (stats != nullptr)
          stats->n_hops++;
        locked = this->lock_idx(idx_lock_table, kInvalidID, frontier, true);
        for (uint64_t i = 0; i < frontier.size(); i++) {
          uint32_t id = frontier[i];
          uint32_t loc = this->id2loc(id);
          uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;
          auto sector_buf = sector_scratch + sector_scratch_idx * size_per_io;
          fnhood_t fnhood = std::make_tuple(id, loc, sector_buf);
          sector_scratch_idx++;
          frontier_nhoods.push_back(fnhood);
          frontier_read_reqs.emplace_back(
              IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len, sector_scratch));
          if (stats != nullptr) {
            stats->n_4k++;
            stats->n_ios++;
          }
          num_ios++;
        }
        breakdown_io_timer = std::chrono::high_resolution_clock::now();
        io_timer.reset();
        reader->read_alloc(frontier_read_reqs, ctx, &page_ref);

        auto breakdown_io_end = std::chrono::high_resolution_clock::now();
        breakdown_io_us += std::chrono::duration_cast<std::chrono::microseconds>(breakdown_io_end - breakdown_io_timer).count();

        if (stats != nullptr) {
          stats->io_us += (double) io_timer.elapsed();
        }
        this->unlock_idx(idx_lock_table, locked);
      }

      breakdown_computation_timer = std::chrono::high_resolution_clock::now();

      for (auto &frontier_nhood : frontier_nhoods) {
        auto [id, loc, sector_buf] = frontier_nhood;
        char *node_disk_buf = offset_to_loc(sector_buf, loc);
        unsigned *node_buf = offset_to_node_nhood(node_disk_buf);
        uint64_t nnbrs = (uint64_t) (*node_buf);
        T *node_fp_coords = offset_to_node_coords(node_disk_buf);

        T *node_fp_coords_copy = data_buf;
        memcpy(node_fp_coords_copy, node_fp_coords, data_dim * sizeof(T));
        float cur_expanded_dist = dist_cmp->compare(query, node_fp_coords_copy, (unsigned) aligned_dim);

        if (coord_map != nullptr) {
          if (unlikely(coord_buf == nullptr || coord_buf_idx > this->l_index * 10)) {
            LOG(ERROR) << "Please allocate larger coord_buf.";
            crash();
          }
          T *coord_ptr = coord_buf + coord_buf_idx * aligned_dim;
          memcpy(coord_ptr, node_fp_coords, data_dim * sizeof(T));
          coord_map->insert(std::make_pair(id, node_fp_coords_copy));
          coord_buf_idx++;
        }
        full_retset.push_back(Neighbor(id, cur_expanded_dist, true));

        unsigned *node_nbrs = (node_buf + 1);

        // Limit the number of neighbors if allowed_degree is set
        uint64_t nnbrs_to_use = nnbrs;
        if (allowed_degree > 0 && allowed_degree < nnbrs) {
          nnbrs_to_use = allowed_degree;
        }

        // compute node_nbrs <-> query dist in PQ space
        cpu_timer.reset();
        nbr_handler->compute_dists(query_buf, node_nbrs, nnbrs_to_use);
        if (stats != nullptr) {
          stats->n_cmps += (double) nnbrs_to_use;
          stats->cpu_us += (double) cpu_timer.elapsed();
        }

        cpu_timer.reset();
        // process prefetch-ed nhood
        for (uint64_t m = 0; m < nnbrs_to_use; ++m) {
          unsigned id = node_nbrs[m];
          if (unlikely(id > this->cur_id)) {
            LOG(ERROR) << "ID is larger than current ID, " << id << " vs " << this->cur_id;
            crash();
          }
          if (visited.find(id) != visited.end()) {
            continue;
          } else {
            visited.insert(id);
            cmps++;
            float dist = dist_scratch[m];
            if (stats != nullptr) {
              stats->n_cmps++;
            }
            if (dist >= retset[cur_list_size - 1].distance && (cur_list_size == l_search))
              continue;
            Neighbor nn(id, dist, true);
            // variable search_L for deleted nodes.
            // Return position in sorted list where nn inserted.

            auto r = InsertIntoPool(retset.data(), cur_list_size, nn);

            if (cur_list_size < l_search) {
              ++cur_list_size;
              if (unlikely(cur_list_size >= retset.size())) {
                retset.resize(2 * cur_list_size);
              }
            }

            if (r < nk)
              nk = r;  // nk logs the best position in the retset that was
                       // updated due to neighbors of n.
          }
        }

        if (dyn_search_l) {
          // TODO(gh): contention still exists in id2tag(x)
          // O(n), but it is not slow as L is typically smaller than 300.
          // l_search monotonically increases to handle deleted nodes.
          uint32_t tot = 0, cur = 0;
          for (cur = 0; cur < cur_list_size; ++cur) {
            uint32_t tag = id2tag(retset[cur].id);
            if (exclude_nodes->find(tag) == exclude_nodes->end()) {
              ++tot;
              if (tot == original_l_search) {
                break;
              }
            }
          }
          // cur is the stopped index (cur + 1 is the length it should be)
          l_search = std::max(original_l_search, cur + 1);
        }

        if (stats != nullptr) {
          stats->cpu_us += (double) cpu_timer.elapsed();
        }
      }

      auto breakdown_computation_end = std::chrono::high_resolution_clock::now();
      breakdown_computation_us += std::chrono::duration_cast<std::chrono::microseconds>(breakdown_computation_end - breakdown_computation_timer).count();

      // update best inserted position
      //

      if (nk <= k)
        k = nk;  // k is the best position in retset updated in this round.
      else
        ++k;

      hops++;
      if (stats != nullptr && stats->n_current_used != 0) {
        auto diskSearchEnd = std::chrono::high_resolution_clock::now();
        double elapsedSeconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(diskSearchEnd - diskSearchBegin).count();
        if (elapsedSeconds >= stats->n_current_used)
          break;
      }
    }
    // re-sort by distance
    std::sort(full_retset.begin(), full_retset.end(),
              [](const Neighbor &left, const Neighbor &right) { return left < right; });

    if (passthrough_page_ref == nullptr) {
      reader->deref(&page_ref, ctx);
    }

    push_query_buf(query_buf);

    // Store timing breakdown in stats
    auto breakdown_total_end = std::chrono::high_resolution_clock::now();
    uint64_t breakdown_total_us = std::chrono::duration_cast<std::chrono::microseconds>(breakdown_total_end - breakdown_total_start).count();
    if (stats != nullptr) {
      stats->total_us = (double) query_timer.elapsed();
      stats->io_us = breakdown_io_us;
      stats->cpu_us = breakdown_computation_us;
    }
  }

  template<typename T, typename TagT>
  size_t SSDIndex<T, TagT>::beam_search(const T *query, const uint64_t k_search, const uint32_t mem_L,
                                        const uint64_t l_search, TagT *res_tags, float *distances,
                                        const uint64_t beam_width, QueryStats *stats,
                                        tsl::robin_set<uint32_t> *deleted_nodes, bool dyn_search_l,
                                        uint32_t allowed_degree) {
    // iterate to fixed point
    std::shared_lock lk(merge_lock);
    std::vector<Neighbor> expanded_nodes_info;
    this->do_beam_search(query, mem_L, (uint32_t) l_search, (uint32_t) beam_width, expanded_nodes_info, nullptr,
                         nullptr, stats, deleted_nodes, dyn_search_l, nullptr, allowed_degree);
    uint64_t res_count = 0;
    for (uint32_t i = 0; i < l_search && res_count < k_search && i < expanded_nodes_info.size(); i++) {
      res_tags[res_count] = id2tag(expanded_nodes_info[i].id);
      distances[res_count] = expanded_nodes_info[i].distance;
      res_count++;
    }
    return res_count;
  }

  template class SSDIndex<float>;
  template class SSDIndex<int8_t>;
  template class SSDIndex<uint8_t>;
}  // namespace pipeann
