#pragma once
#include <cassert>
#include <string>
#include <memory>
#include <vector>
#include <map>
#include <set>
#include "type_def.h"

const uint32_t NUM_PQ_CENTERS = 256;
const uint32_t NUM_K_MEANS_ITERS = 15;

template<typename T>
void gen_random_slice(const std::string base_file, const std::string output_prefix, double sampling_rate,
                      size_t offset = 0);

template<typename T>
void gen_random_slice(const std::string data_file, double p_val, std::unique_ptr<float[]> &sampled_data,
                      size_t &slice_size, size_t &ndims);

template<typename T>
void gen_random_slice(const std::string data_file, double p_val, float *&sampled_data, size_t &slice_size,
                      size_t &ndims);

template<typename T>
void gen_random_slice(const T *inputdata, size_t npts, size_t ndims, double p_val, float *&sampled_data,
                      size_t &slice_size);

template<typename T>
int estimate_cluster_sizes(const std::string data_file, float *pivots, const size_t num_centers, const size_t dim,
                           const size_t k_base, std::vector<size_t> &cluster_sizes);

template<typename T>
int shard_data_into_clusters(const std::string data_file, float *pivots, const size_t num_centers, const size_t dim,
                             const size_t k_base, std::string prefix_path);

template<typename T>
int partition_with_ram_budget(const std::string data_file, const double sampling_rate, double ram_budget,
                              size_t graph_degree, const std::string prefix_path, size_t k_base);

// ===== Added =====
// Partition vectors by label: create separate binary files for each label group
// node_ids_per_label: inverted index map (label -> {node_ids...})
// Returns: number of labels (partitions created)
template<typename T>
int partition_by_label(const std::string data_file, const std::map<FIBI::LabelType, std::vector<FIBI::IdxType>>& node_ids_per_label,
                       const std::string prefix_path);

// Overload for concatenated labels
// node_ids_per_concatlabel: inverted index map (concatenated_label -> {node_ids...})
// Returns: number of concatenated label partitions created
template<typename T>
int partition_by_label(const std::string data_file, const std::map<FIBI::ConcatLabelType, std::vector<FIBI::IdxType>>& node_ids_per_concatlabel,
                       const std::string prefix_path);
