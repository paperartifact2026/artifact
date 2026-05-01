// FIBI storage: PQ-compressed vector store, fully in RAM. Implementation.
//
// Loads pq_pivots.bin + pq_compressed.bin in the FIBI_SOSP/DiskANN format
// and provides per-query distance computation via 256-entry lookup tables.

#include "fibi_pq_store.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fibi {

namespace {

constexpr size_t METADATA_SIZE = 4096;

// Read `npts*cols*sizeof(T)` bytes preceded by an 8-byte (uint32 npts, uint32 cols)
// header from `path` at byte offset `offset`. The output buffer is resized to
// fit npts*cols elements. Throws on any error.
template <typename T>
void load_bin_at(const std::string& path,
                 std::vector<T>& out,
                 uint64_t& npts,
                 uint64_t& cols,
                 uint64_t offset) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
        throw std::runtime_error("PQVectorStore: cannot open " + path);
    f.seekg((std::streamoff)offset, std::ios::beg);
    uint32_t n32 = 0, c32 = 0;
    f.read(reinterpret_cast<char*>(&n32), sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(&c32), sizeof(uint32_t));
    if (!f)
        throw std::runtime_error("PQVectorStore: short read on header in " + path);
    npts = n32;
    cols = c32;
    size_t total = (size_t)n32 * (size_t)c32;
    out.resize(total);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(total * sizeof(T)));
    if (!f)
        throw std::runtime_error("PQVectorStore: short read on body in " + path);
}

// Read the cumul-bytes header at offset 0 of pq_pivots.bin. DiskANN writes
// 4 entries (new format); FIBI_SOSP wrote 5 (old format, with rearrangement).
// Both formats are accepted; we return the actual `nr` so the caller can
// dispatch on it.
uint32_t load_cumul_bytes(const std::string& path, std::vector<uint64_t>& cumul_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
        throw std::runtime_error("PQVectorStore: cannot open " + path);
    uint32_t n32 = 0, c32 = 0;
    f.read(reinterpret_cast<char*>(&n32), sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(&c32), sizeof(uint32_t));
    if (!f || (n32 != 4 && n32 != 5) || c32 != 1)
        throw std::runtime_error("PQVectorStore: bad cumul header in " + path);
    cumul_out.resize(n32);
    f.read(reinterpret_cast<char*>(cumul_out.data()), (std::streamsize)n32 * sizeof(uint64_t));
    if (!f)
        throw std::runtime_error("PQVectorStore: short read on cumul body in " + path);
    return n32;
}

}  // namespace

PQVectorStore::~PQVectorStore() = default;

void PQVectorStore::load(const std::string& pq_pivots_bin,
                         const std::string& pq_compressed_bin) {
    // ---- 1. Read cumul_bytes header from pq_pivots.bin ----
    // DiskANN format has 4 entries [pivots, centroid, chunk_offsets, end].
    // FIBI_SOSP "old" format has 5 [pivots, centroid, rearrangement,
    // chunk_offsets, end]. We support both.
    std::vector<uint64_t> cumul;
    uint32_t n_cumul = load_cumul_bytes(pq_pivots_bin, cumul);
    if (cumul.empty() || cumul[0] != METADATA_SIZE)
        throw std::runtime_error("PQVectorStore: cumul[0] != METADATA_SIZE in " +
                                 pq_pivots_bin);
    const bool old_filetype = (n_cumul == 5);

    // ---- 2. Pivots: 256 × dim floats at offset cumul[0] ----
    std::vector<float> full_pivots;  // 256 × dim
    {
        uint64_t n = 0, c = 0;
        load_bin_at<float>(pq_pivots_bin, full_pivots, n, c, cumul[0]);
        if (n != 256)
            throw std::runtime_error("PQVectorStore: pivots npts != 256");
        _dim = (uint32_t)c;
    }

    // ---- 3. Centroid: dim floats at offset cumul[1] ----
    {
        uint64_t n = 0, c = 0;
        load_bin_at<float>(pq_pivots_bin, _centroid, n, c, cumul[1]);
        if (n != _dim || c != 1)
            throw std::runtime_error("PQVectorStore: centroid dim mismatch");
    }

    // ---- 4. (old filetype only) Rearrangement at cumul[2] ----
    // DiskANN new-format doesn't store this — the chunk layout is identity.
    uint32_t chunk_offsets_idx = 2;
    if (old_filetype) {
        uint64_t n = 0, c = 0;
        load_bin_at<uint32_t>(pq_pivots_bin, _rearrangement, n, c, cumul[2]);
        if (n != _dim || c != 1)
            throw std::runtime_error("PQVectorStore: rearrangement dim mismatch");
        chunk_offsets_idx = 3;
    } else {
        _rearrangement.clear();  // identity mapping
    }

    // ---- 5. chunk_offsets: (n_chunks+1) uint32 ----
    {
        uint64_t n = 0, c = 0;
        load_bin_at<uint32_t>(pq_pivots_bin, _chunk_offsets, n, c, cumul[chunk_offsets_idx]);
        if (n < 2 || c != 1)
            throw std::runtime_error("PQVectorStore: chunk_offsets bad shape");
        _n_chunks = (uint32_t)n - 1;
        if (_chunk_offsets[0] != 0 || _chunk_offsets[_n_chunks] != _dim)
            throw std::runtime_error(
                "PQVectorStore: chunk_offsets must start at 0 and end at dim");
    }

    // ---- 6. Reshape pivots into per-chunk slices ----
    // Disk layout is [256 × dim] in original (rearranged) coordinates.
    // We want [n_chunks][256 × chunk_dim] so distance computation walks
    // each chunk contiguously in memory.
    _pivot_chunks.assign(_n_chunks, {});
    for (uint32_t cidx = 0; cidx < _n_chunks; cidx++) {
        uint32_t cstart = _chunk_offsets[cidx];
        uint32_t cend   = _chunk_offsets[cidx + 1];
        uint32_t cdim   = cend - cstart;
        _pivot_chunks[cidx].resize((size_t)256 * cdim);
        for (uint32_t k = 0; k < 256; k++) {
            const float* src = full_pivots.data() + (size_t)k * _dim + cstart;
            float* dst = _pivot_chunks[cidx].data() + (size_t)k * cdim;
            std::memcpy(dst, src, sizeof(float) * cdim);
        }
    }

    // ---- 7. Compressed codes from pq_compressed.bin ----
    {
        std::ifstream f(pq_compressed_bin, std::ios::binary);
        if (!f.is_open())
            throw std::runtime_error("PQVectorStore: cannot open " + pq_compressed_bin);
        uint32_t n32 = 0, nc32 = 0;
        f.read(reinterpret_cast<char*>(&n32), sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(&nc32), sizeof(uint32_t));
        if (!f)
            throw std::runtime_error("PQVectorStore: short read on header of " +
                                     pq_compressed_bin);
        if (nc32 != _n_chunks)
            throw std::runtime_error(
                "PQVectorStore: compressed n_chunks (" + std::to_string(nc32) +
                ") != pivots n_chunks (" + std::to_string(_n_chunks) + ")");
        _num_points = n32;
        _pq_codes.resize((size_t)_num_points * (size_t)_n_chunks);
        f.read(reinterpret_cast<char*>(_pq_codes.data()),
               (std::streamsize)_pq_codes.size());
        if (!f)
            throw std::runtime_error("PQVectorStore: short read on codes of " +
                                     pq_compressed_bin);
    }
}

void PQVectorStore::prepare_query(const float* query, float* dist_table_out) const {
    // DiskANN's preprocess_query: q_centered[d] = query[d] - centroid[d].
    // For the old FIBI_SOSP format that has a rearrangement, we instead do
    //   q[d] = query[rearrangement[d]] - centroid[rearrangement[d]]
    // Then for each chunk c and centroid k:
    //   dist_table[c*256 + k] = sum over chunk dims of
    //       (q[d] - pivot_chunks[c][k*cdim + d_in_chunk])^2
    std::vector<float> q_proc(_dim);
    if (_rearrangement.empty()) {
        for (uint32_t d = 0; d < _dim; d++)
            q_proc[d] = query[d] - _centroid[d];
    } else {
        for (uint32_t d = 0; d < _dim; d++)
            q_proc[d] = query[_rearrangement[d]] - _centroid[_rearrangement[d]];
    }

    for (uint32_t c = 0; c < _n_chunks; c++) {
        uint32_t cstart = _chunk_offsets[c];
        uint32_t cend   = _chunk_offsets[c + 1];
        uint32_t cdim   = cend - cstart;
        const float* qchunk = q_proc.data() + cstart;
        const float* pivots = _pivot_chunks[c].data();
        float* out = dist_table_out + (size_t)c * 256;
        for (uint32_t k = 0; k < 256; k++) {
            const float* center = pivots + (size_t)k * cdim;
            float s = 0.0f;
            for (uint32_t d = 0; d < cdim; d++) {
                float diff = qchunk[d] - center[d];
                s += diff * diff;
            }
            out[k] = s;
        }
    }
}

void PQVectorStore::compute_dists(const float* dist_table,
                                  const uint32_t* ids,
                                  size_t n,
                                  float* dists_out) const {
    if (n == 0) return;
    std::memset(dists_out, 0, n * sizeof(float));
    for (uint32_t c = 0; c < _n_chunks; c++) {
        const float* chunk_table = dist_table + (size_t)c * 256;
        for (size_t i = 0; i < n; i++) {
            uint32_t id = ids[i];
            uint8_t code = _pq_codes[(size_t)id * _n_chunks + c];
            dists_out[i] += chunk_table[code];
        }
    }
}

float PQVectorStore::compute_dist_one(const float* dist_table, uint32_t id) const {
    float s = 0.0f;
    const uint8_t* codes = _pq_codes.data() + (size_t)id * _n_chunks;
    for (uint32_t c = 0; c < _n_chunks; c++)
        s += dist_table[(size_t)c * 256 + codes[c]];
    return s;
}

}  // namespace fibi
