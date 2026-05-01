#include <cstring>
#include <omp.h>
#include <ssd_index.h>
#include <string.h>
#include <time.h>
#include <iomanip>

#include "utils/log.h"
#include "nbr/abstract_nbr.h"
#include "nbr/pq_nbr.h"
#include "utils/timer.h"
#include "utils.h"
#include "aux_utils.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <unistd.h>
#include "linux_aligned_file_reader.h"

template<typename T>
int search_bruteforce(int argc, char **argv) {
  // load query bin
  T *query = nullptr;
  unsigned *gt_ids = nullptr;
  float *gt_dists = nullptr;
  uint32_t *tags = nullptr;
  size_t query_num, query_dim, gt_num, gt_dim;

  bool tags_flag = true;

  int index = 2;
  std::string index_prefix_path(argv[index++]);
  uint32_t num_threads = std::atoi(argv[index++]);
  std::string query_bin(argv[index++]);
  std::string truthset_bin(argv[index++]);
  uint64_t recall_at = std::atoi(argv[index++]);
  std::string dist_metric(argv[index++]);
  std::string nbr_type = (argv[index++]);
  uint32_t num_queries_to_profile = (argc > index) ? std::atoi(argv[index++]) : 0;  // 0 means use all queries

  // Parse L values (remaining arguments)
  std::vector<uint64_t> Lvec;
  for (int ctr = index; ctr < argc; ctr++) {
    uint64_t curL = std::atoi(argv[ctr]);
    Lvec.push_back(curL);
  }

  // If no L values provided, use default k_search * 2
  if (Lvec.size() == 0) {
    Lvec.push_back((uint64_t) recall_at * 2);
  }

  pipeann::Metric m = dist_metric == "cosine" ? pipeann::Metric::COSINE : pipeann::Metric::L2;
  if (dist_metric != "l2" && m == pipeann::Metric::L2) {
    std::cout << "Unknown distance metric: " << dist_metric << ". Using default(L2) instead." << std::endl;
  }

  std::string disk_index_tag_file = index_prefix_path + "_disk.index.tags";

  bool calc_recall_flag = false;

  pipeann::load_bin<T>(query_bin, query, query_num, query_dim);

  if (file_exists(truthset_bin)) {
    pipeann::load_truthset(truthset_bin, gt_ids, gt_dists, gt_num, gt_dim, &tags);
    if (gt_num != query_num) {
      std::cout << "Error. Mismatch in number of queries and ground truth data" << std::endl;
    }
    calc_recall_flag = true;
  }

  std::shared_ptr<AlignedFileReader> reader = nullptr;
  reader.reset(new LinuxAlignedFileReader());
  pipeann::AbstractNeighbor<T> *nbr_handler = nullptr;
  if (nbr_type == "pq") {
    nbr_handler = new pipeann::PQNeighbor<T>();
  } else {
    std::cout << "Unknown nbr type: " << nbr_type << std::endl;
    return -1;
  }
  std::unique_ptr<pipeann::SSDIndex<T>> _pFlashIndex(new pipeann::SSDIndex<T>(m, reader, nbr_handler, tags_flag));

  int res = _pFlashIndex->load(index_prefix_path.c_str(), num_threads, true, false);
  if (res != 0) {
    return res;
  }

  omp_set_num_threads(num_threads);

  // Determine actual number of queries to profile
  uint32_t queries_to_profile = query_num;
  if (num_queries_to_profile > 0 && num_queries_to_profile < query_num) {
    queries_to_profile = num_queries_to_profile;
  }

  std::vector<uint32_t> query_result_ids(recall_at * query_num);
  std::vector<uint32_t> query_result_tags(recall_at * query_num);
  std::vector<float> query_result_dists(recall_at * query_num);

  std::vector<uint32_t> query_result_tags_32(recall_at * query_num);

  std::cout << "Running Bruteforce Search..." << std::endl;
  std::cout << "Total Queries: " << query_num << ", Profiling: " << queries_to_profile << " queries, Recall@" << recall_at << std::endl;
  std::cout << "Testing " << Lvec.size() << " fetch sizes (L values): ";
  for (auto L : Lvec) std::cout << L << " ";
  std::cout << std::endl << std::endl;

  // Print header for results table
  std::cout.setf(std::ios_base::fixed, std::ios_base::floatfield);
  std::cout.precision(2);
  std::string recall_string = "Recall@" + std::to_string(recall_at);
  std::cout << std::setw(18) << "L"
            << std::setw(12) << "Fetch"
            << std::setw(14) << "AvgLat(us)"
            << std::setw(14) << "AvgIO(us)"
            << std::setw(14) << "AvgComp(us)"
            << std::setw(12) << recall_string << std::endl;
  std::cout << std::string(84, '-') << std::endl;

  // Loop through each L value
  for (uint32_t test_id = 0; test_id < Lvec.size(); test_id++) {
    uint64_t L = Lvec[test_id];

    // Timing breakdown vectors for this L value
    std::vector<double> query_total_times(queries_to_profile);
    std::vector<double> query_io_times(queries_to_profile);
    std::vector<double> query_compute_times(queries_to_profile);
    uint32_t num_to_fetch = 0;  // Captured from first query

    auto s = std::chrono::high_resolution_clock::now();

#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < (int64_t) query_num; i++) {
      pipeann::QueryStats *stats = new pipeann::QueryStats[1];
      _pFlashIndex->bruteforce_search(query + (i * query_dim), (uint64_t) recall_at,
                                      query_result_tags_32.data() + (i * recall_at),
                                      query_result_dists.data() + (i * recall_at), stats, L);

      // Store timing information (only for profiled queries)
      if ((uint32_t)i < queries_to_profile) {
        query_total_times[i] = stats->total_us;  // Keep in microseconds
        query_io_times[i] = stats->io_us;        // Keep in microseconds
        query_compute_times[i] = stats->cpu_us;  // Keep in microseconds
        // Capture num_to_fetch from first query (same for all queries in this L iteration)
        if (i == 0) {
          num_to_fetch = (uint32_t)stats->num_to_fetch;
        }
      }

      delete[] stats;
    }

    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = e - s;

    // Calculate statistics
    double total_io_time = 0.0, total_compute_time = 0.0, total_latency = 0.0;
    for (uint32_t i = 0; i < queries_to_profile; i++) {
      total_io_time += query_io_times[i];
      total_compute_time += query_compute_times[i];
      total_latency += query_total_times[i];
    }

    double avg_latency = (queries_to_profile > 0) ? (total_latency / queries_to_profile) : 0.0;
    double avg_io_time = (queries_to_profile > 0) ? (total_io_time / queries_to_profile) : 0.0;
    double avg_compute_time = (queries_to_profile > 0) ? (total_compute_time / queries_to_profile) : 0.0;

    float recall = 0;
    if (calc_recall_flag) {
      recall = (float) pipeann::calculate_recall((uint32_t) query_num, gt_ids, gt_dists, (uint32_t) gt_dim,
                                                 query_result_tags_32.data(), (uint32_t) recall_at,
                                                 (uint32_t) recall_at);
    }

    // Print results row
    std::string L_label = (test_id == 0) ? std::to_string(L) + " (Warmup)" : std::to_string(L);
    std::cout << std::setw(18) << L_label
              << std::setw(12) << num_to_fetch
              << std::setw(14) << avg_latency
              << std::setw(14) << avg_io_time
              << std::setw(14) << avg_compute_time
              << std::setw(12) << recall << std::endl;
  }

  std::cout << std::string(84, '-') << std::endl;

  return 0;
}

int main(int argc, char **argv) {
  if (argc < 8) {
    std::cout << "Usage: " << argv[0]
              << " <index_type (float/int8/uint8)> <index_prefix_path>"
                 " <num_threads> <query_file.bin> <truthset.bin (use \"null\" for none)>"
                 " <K> <similarity (cosine/l2)> <nbr_type (pq/rabitq)>"
                 " [num_queries_to_profile (optional, 0 or omit for all)]"
                 " [L_values... (optional, default is K*2)]"
              << std::endl;
    exit(-1);
  }

  if (std::string(argv[1]) == std::string("float"))
    search_bruteforce<float>(argc, argv);
  else if (std::string(argv[1]) == std::string("int8"))
    search_bruteforce<int8_t>(argc, argv);
  else if (std::string(argv[1]) == std::string("uint8"))
    search_bruteforce<uint8_t>(argc, argv);
  else
    std::cout << "Unsupported index type. Use float or int8 or uint8" << std::endl;
}
