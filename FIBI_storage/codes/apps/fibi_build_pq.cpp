// fibi_build_pq — generate PQ pivots and compressed codes from base.fbin.
//
// Thin wrapper around diskann::generate_pq_pivots / generate_pq_data_from_pivots.
// Output files:
//   <output_prefix>_pq_pivots.bin
//   <output_prefix>_pq_compressed.bin
//
// These are then loaded into RAM by fibi::PQVectorStore at search time.
//
// Defaults:
//   num_pq_centers = 256
//   num_pq_chunks  = dim / 4   (per the storage FIBI plan)
//   sampling_rate  = 0.01      (1% of base used for k-means)
//   opq            = false     (plain PQ, no OPQ rotation)

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "math_utils.h"
#include "partition.h"
#include "pq.h"
#include "utils.h"

namespace {

struct Args {
    std::string data_path;
    std::string output_prefix;
    uint32_t    n_chunks_override = 0;   // 0 → use dim/4
    float       sampling_rate     = 0.01f;
};

void parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if      (s == "--data_path"     && i+1 < argc) a.data_path     = argv[++i];
        else if (s == "--output_prefix" && i+1 < argc) a.output_prefix = argv[++i];
        else if (s == "--n_chunks"      && i+1 < argc) a.n_chunks_override = (uint32_t)std::stoul(argv[++i]);
        else if (s == "--sampling_rate" && i+1 < argc) a.sampling_rate = std::stof(argv[++i]);
        else { std::cerr << "fibi_build_pq: unknown arg " << s << std::endl; std::exit(1); }
    }
    if (a.data_path.empty() || a.output_prefix.empty()) {
        std::cerr << "Usage: fibi_build_pq --data_path <base.fbin> --output_prefix <prefix> "
                  << "[--n_chunks N] [--sampling_rate 0.01]" << std::endl;
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    parse_args(argc, argv, args);

    // Read base dimension to compute n_chunks = dim / 4 unless overridden.
    size_t num_points = 0, dim = 0;
    diskann::get_bin_metadata(args.data_path, num_points, dim);
    std::cout << "fibi_build_pq: " << num_points << " points, dim=" << dim << std::endl;

    uint32_t n_chunks = args.n_chunks_override;
    if (n_chunks == 0) n_chunks = (uint32_t)(dim / 4);
    if (n_chunks == 0) n_chunks = 1;
    if (n_chunks > dim) n_chunks = (uint32_t)dim;
    std::cout << "fibi_build_pq: n_chunks = " << n_chunks
              << " (dim/" << (dim / n_chunks) << ")" << std::endl;

    const std::string pq_pivots_path     = args.output_prefix + "_pq_pivots.bin";
    const std::string pq_compressed_path = args.output_prefix + "_pq_compressed.bin";

    // Sample training data, run k-means, write pivots.
    {
        size_t train_size = 0, train_dim = 0;
        float* train_data = nullptr;
        gen_random_slice<float>(args.data_path, args.sampling_rate, train_data, train_size, train_dim);
        std::cout << "fibi_build_pq: training pivots on " << train_size << " sampled rows" << std::endl;
        diskann::generate_pq_pivots(train_data, train_size, (uint32_t)train_dim,
                                    (uint32_t)256, n_chunks,
                                    /*kmeans_iters=*/15, pq_pivots_path);
        delete[] train_data;
    }

    // Quantize the full base data into PQ codes.
    diskann::generate_pq_data_from_pivots<float>(args.data_path, 256, n_chunks,
                                                 pq_pivots_path, pq_compressed_path,
                                                 /*opq=*/false);

    std::cout << "fibi_build_pq: wrote " << pq_pivots_path << " and "
              << pq_compressed_path << std::endl;
    return 0;
}
