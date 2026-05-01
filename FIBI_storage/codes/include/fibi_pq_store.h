// FIBI storage: PQ-compressed vector store, fully in RAM.
//
// Loads pq_pivots.bin + pq_compressed.bin in the FIBI_SOSP/DiskANN format,
// supports per-query lookup-table construction (256 × n_chunks floats), and
// computes PQ distances for batches of node ids by table lookup.
//
// File formats (matches FIBI_SOSP `pipeann::PQNeighbor::save`):
//
//   pq_pivots.bin
//     [0]                       : 5-uint64 cumul-bytes header (saved as bin
//                                  with npts=5, cols=1, total 48 bytes), then
//                                  zero-padded to METADATA_SIZE (4096 bytes).
//     [METADATA_SIZE]           : pivots [256 × dim] floats, saved as bin
//                                  with npts=256, cols=dim.
//     [cumul_bytes[1]]          : centroid [dim] floats, saved as bin with
//                                  npts=dim, cols=1.
//     [cumul_bytes[2]]          : rearrangement [dim] uint32, saved as bin
//                                  with npts=dim, cols=1.
//     [cumul_bytes[3]]          : chunk_offsets [n_chunks+1] uint32, saved as
//                                  bin with npts=n_chunks+1, cols=1.
//     end                       : cumul_bytes[4].
//
//   pq_compressed.bin
//     [0]   uint32_t num_points
//     [4]   uint32_t n_chunks
//     [8..] num_points × n_chunks bytes (one PQ code byte per chunk per point).

#ifndef FIBI_PQ_STORE_H
#define FIBI_PQ_STORE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fibi {

class PQVectorStore {
public:
    PQVectorStore() = default;
    ~PQVectorStore();

    PQVectorStore(const PQVectorStore&) = delete;
    PQVectorStore& operator=(const PQVectorStore&) = delete;

    // Load both files; throws std::runtime_error on any I/O or format issue.
    void load(const std::string& pq_pivots_bin,
              const std::string& pq_compressed_bin);

    uint32_t num_points() const { return _num_points; }
    uint32_t n_chunks()  const { return _n_chunks; }
    uint32_t dim()       const { return _dim; }

    // Approximate RAM usage of all in-memory PQ data.
    size_t ram_bytes() const {
        size_t b = _pq_codes.size();  // num_points * n_chunks
        for (auto& v : _pivot_chunks) b += v.size() * sizeof(float);
        b += _centroid.size() * sizeof(float);
        b += _rearrangement.size() * sizeof(uint32_t);
        b += _chunk_offsets.size() * sizeof(uint32_t);
        return b;
    }

    // Build the per-query distance lookup table.
    // dist_table_out must have room for 256 * n_chunks floats. After this
    // call, compute_dists() can be invoked using the same table.
    void prepare_query(const float* query, float* dist_table_out) const;

    // For each id in `ids[0..n)`, compute the PQ distance against the
    // already-prepared `dist_table` and write into `dists_out[0..n)`.
    // dists_out must have room for n floats.
    void compute_dists(const float* dist_table,
                       const uint32_t* ids,
                       size_t n,
                       float* dists_out) const;

    // Compute the PQ distance for a single id (convenience helper used by
    // beam-search entry-point initialization). `dist_table` must have been
    // prepared via prepare_query().
    float compute_dist_one(const float* dist_table, uint32_t id) const;

private:
    uint32_t _num_points = 0;
    uint32_t _n_chunks   = 0;
    uint32_t _dim        = 0;

    // Pivots in chunk-local layout. After load() the pivots are stored as
    // a [n_chunks][256][chunk_dim] array. We don't carry the original
    // 256 × dim layout from disk because the chunk-local form is what
    // distance computation needs.
    //
    // Total bytes ≈ 256 * dim * sizeof(float) ~ a few KB.
    std::vector<std::vector<float>> _pivot_chunks;       // [n_chunks][256 * chunk_dim]
    std::vector<float>              _centroid;           // [dim]
    std::vector<uint32_t>           _rearrangement;      // [dim]
    std::vector<uint32_t>           _chunk_offsets;      // [n_chunks + 1]

    // Compressed PQ codes: num_points * n_chunks bytes.
    std::vector<uint8_t>            _pq_codes;
};

}  // namespace fibi

#endif  // FIBI_PQ_STORE_H
