#pragma once
#include <fcntl.h>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <malloc.h>

#include <unistd.h>

#include "type_def.h"
#include "nbr/abstract_nbr.h"
#include "utils/tsl/robin_set.h"
#include "utils.h"

namespace pipeann {
  template<typename T, typename TagT>
  class SSDIndex;

  double calculate_recall(unsigned num_queries, unsigned *gold_std, float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or, unsigned recall_at);

  double calculate_recall(unsigned num_queries, unsigned *gold_std, float *gs_dist, unsigned dim_gs,
                          unsigned *our_results, unsigned dim_or, unsigned recall_at,
                          const tsl::robin_set<unsigned> &active_tags);

  void read_idmap(const std::string &fname, std::vector<unsigned> &ivecs);

  int merge_shards(const std::string &vamana_prefix, const std::string &vamana_suffix, const std::string &idmaps_prefix,
                   const std::string &idmaps_suffix, const uint64_t nshards, unsigned max_degree,
                   const std::string &output_vamana, const std::string &medoids_file);

  template<typename T>
  int build_merged_vamana_index(std::string base_file, pipeann::Metric _compareMetric,
                                unsigned L, unsigned R, double sampling_rate, double ram_budget,
                                std::string mem_index_path, std::string medoids_file, std::string centroids_file,
                                const char *tag_file, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);

  template<typename T, typename TagT = uint32_t>
  bool build_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                        uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                        const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                        std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids = nullptr,
                        bool verify_atom_build = true, bool verify_atom_merge = true, bool verify_final_build = true);

  template<typename T, typename TagT = uint32_t>
  bool refine_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                        uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                        const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                        std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map = nullptr,
                        bool verify_atom_build = true, bool verify_atom_merge = true, bool verify_final_build = true);

  template<typename T, typename TagT = uint32_t>
  void create_disk_layout(const std::string &mem_index_file, const std::string &base_file, const std::string &tag_file,
                          const std::string &output_file);

  template<typename T, typename TagT = uint32_t>
  void create_disk_layout_with_map(const std::string &mem_index_file, const std::string &base_file, const std::string &tag_file,
                          const std::string &output_file, const std::string &ids_file);

  // Concatenate multiple atom disk indices into a single file
  // Structure: [atom1_metadata_sector][atom1_data_sectors...][atom2_metadata_sector][atom2_data_sectors...]...
  // Updates refine_map with start_sector, end_sector for each atom
  void concat_disk_indices(const std::vector<std::string> &atom_disk_files,
                           const std::vector<FIBI::ConcatLabelType> &concat_labels,
                           const std::string &output_file,
                           std::map<FIBI::ConcatLabelType, FIBI::RefineConcatLabelInfo> *refine_map);

  template<typename T>
  int merge_atom(const std::string &atom_index_prefix, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids,
                 unsigned max_degree, const std::string &output_index_prefix,
                 std::map<FIBI::ConcatLabelType, int32_t> &atom_to_entrypoint);

  bool check_atom_vamana_index(std::string atom_index_file_path, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);

  bool check_merge_atom(std::string merged_index_file_path, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);

  bool check_disk_index(const std::string &disk_index_file, std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>> *concatlabel_to_ids);

  // ============================================================
  // Stitched Index Functions (per-label graph building)
  // ============================================================

  // Build independent Vamana graph for each unique label (not label set)
  // Input: label_to_ids maps each single label -> vector of node IDs
  // Output: Creates per-label indices at index_prefix_label-{label}_mem.index
  template<typename T>
  int build_label_vamana_index(std::string base_file, pipeann::Metric _compareMetric,
                               unsigned L, unsigned R, double sampling_rate, double ram_budget,
                               std::string mem_index_path,
                               std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids);

  // Merge per-label graphs into a single stitched graph
  // Union edges from all per-label graphs, avoiding duplicate edges
  // Output: Creates merged index at output_index_prefix_mem.index
  template<typename T>
  int merge_label(const std::string &label_index_prefix,
                  const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                  unsigned max_degree,
                  const std::string &output_index_prefix,
                  std::map<FIBI::LabelType, int32_t> &label_to_entrypoint,
                  const std::string &data_file_path);

  // Build complete stitched disk index
  // 1. Calls build_label_vamana_index to build per-label graphs
  // 2. Calls merge_label to stitch them together
  // 3. Creates disk layout from merged index
  template<typename T, typename TagT = uint32_t>
  bool build_stitched_disk_index(const char *dataPath, const char *indexFilePath, uint32_t R, uint32_t L, uint32_t M,
                                 uint32_t num_threads, uint32_t bytes_per_nbr, pipeann::Metric _compareMetric,
                                 const char *tag_file, pipeann::AbstractNeighbor<T> *nbr_handler,
                                 std::map<FIBI::LabelType, std::vector<FIBI::IdxType>> *label_to_ids,
                                 uint32_t stitched_R = 100);

  // Merge FB (FiBi) and SV (Stitched Vamana) disk indices into a single combined index
  // Reads _disk.index files from both FB and SV directories and creates a merged index where:
  // - Each node has identical coordinates (taken from FB)
  // - Edges are concatenated: FB edges first, then SV edges
  // - Total edges per node = num_fb_edges + num_sv_edges
  // Also writes an edge count file containing the number of FB and SV edges per node
  template<typename T>
  void cat_fb_sv_disk_index(const std::string &fb_disk_index_path,
                            const std::string &sv_disk_index_path,
                            const std::string &output_disk_index_path,
                            const std::string &edge_count_file_path,
                            uint32_t target_degree,
                            float fb_sv_ratio);

}  // namespace pipeann
