// COPIED FROM in-mem/FIBI/codes/include/fibi_subset_storage.h on 2026-04-10.
// Re-copy from in-mem if you change the original.
// FIBI: IStorage adapter that materializes a contiguous local copy of the
// lt-bounded subset (vectors + stripped labels), pulling vectors from the
// underlying base storage at the indices listed in `node_ids`.
//
// Why a local copy (not a delegating wrapper):
//   UNG's group-storage view (storage.cpp:63-71) does pointer arithmetic from
//   `get_vector(start)` and `get_offseted_label_sets(start)`, treating them as
//   the start of `(end-start)` PHYSICALLY CONTIGUOUS vectors / label sets.
//   A delegating wrapper that scatters reads through the original storage
//   produces non-contiguous pointers, so the view reads garbage memory and
//   the build crashes (or produces a corrupt graph).
//
// We pay one extra ~|subset| × dim × sizeof(T) bytes of RAM during the build,
// but the underlying base storage can be DROPPED right after the constructor
// runs (we no longer reference it), so peak RAM is roughly max(|base|, |subset|)
// × dim × sizeof(T) — same order as the base itself.
#ifndef FIBI_SUBSET_STORAGE_H
#define FIBI_SUBSET_STORAGE_H

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xmmintrin.h>

#include "config.h"
#include "distance.h"
#include "storage.h"

namespace fibi {

class SubsetBaseStorage : public ANNS::IStorage {
public:
    SubsetBaseStorage(std::shared_ptr<ANNS::IStorage> original,
                      const uint32_t* node_ids,
                      std::vector<std::vector<ANNS::LabelType>> stripped_labels,
                      uint32_t count)
        : _data_type(original->get_data_type()),
          _dim(original->get_dim()),
          _count(count),
          _stripped_labels(std::move(stripped_labels)) {
        size_t elem = elem_size_bytes(_data_type);
        _vec_bytes = (size_t)_dim * elem;
        size_t total = (size_t)_count * _vec_bytes;
        // aligned_alloc requires size to be a multiple of alignment.
        size_t aligned_total = ((total + 31) / 32) * 32;
        _vecs = static_cast<char*>(std::aligned_alloc(32, aligned_total));
        if (!_vecs)
            throw std::runtime_error("SubsetBaseStorage: aligned_alloc failed for "
                                     + std::to_string(aligned_total) + " bytes");
        // Copy each subset vector from the underlying base storage at the
        // scattered original index `node_ids[i]` into our contiguous buffer.
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)_count; i++) {
            std::memcpy(_vecs + (size_t)i * _vec_bytes,
                        original->get_vector(node_ids[i]),
                        _vec_bytes);
        }
    }

    ~SubsetBaseStorage() override {
        if (_vecs) std::free(_vecs);
    }

    void load_from_file(const std::string&, const std::string&, ANNS::IdxType) override {
        throw std::runtime_error("SubsetBaseStorage: load_from_file not supported");
    }
    // UNG save() calls this with (vecs.bin, labels.txt). The FIBI search path
    // uses the no-fbin load overload, so it only needs labels.txt. We skip
    // writing vecs.bin to avoid wasting disk I/O on a file that would be deleted.
    void write_to_file(const std::string& /*bin_file*/, const std::string& label_file) override {
        std::ofstream out(label_file);
        if (!out) throw std::runtime_error("Cannot write " + label_file);
        for (uint32_t i = 0; i < _count; i++) {
            for (size_t j = 0; j < _stripped_labels[i].size(); j++)
                out << (j ? "," : "") << _stripped_labels[i][j];
            out << "\n";
        }
    }

    // Permute both the contiguous vector buffer and the stripped label array
    // in place: new position i takes the data previously at position new_to_old[i].
    void reorder_data(const std::vector<ANNS::IdxType>& new_to_old) override {
        if ((uint32_t)new_to_old.size() != _count)
            throw std::runtime_error("SubsetBaseStorage::reorder_data: size mismatch");
        size_t total = (size_t)_count * _vec_bytes;
        size_t aligned_total = ((total + 31) / 32) * 32;
        char* new_vecs = static_cast<char*>(std::aligned_alloc(32, aligned_total));
        if (!new_vecs)
            throw std::runtime_error("SubsetBaseStorage::reorder_data: aligned_alloc failed");
        std::vector<std::vector<ANNS::LabelType>> new_labels(_count);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)_count; i++) {
            ANNS::IdxType old_idx = new_to_old[i];
            std::memcpy(new_vecs + (size_t)i * _vec_bytes,
                        _vecs + (size_t)old_idx * _vec_bytes,
                        _vec_bytes);
        }
        // Move labels serially (vectors of vectors don't move-assign well in parallel).
        for (uint32_t i = 0; i < _count; i++)
            new_labels[i] = std::move(_stripped_labels[new_to_old[i]]);

        std::free(_vecs);
        _vecs = new_vecs;
        _stripped_labels = std::move(new_labels);
    }

    ANNS::DataType get_data_type() const override { return _data_type; }
    ANNS::IdxType get_num_points() const override { return _count; }
    ANNS::IdxType get_dim() const override { return _dim; }

    char* get_vector(ANNS::IdxType idx) override {
        return _vecs + (size_t)idx * _vec_bytes;
    }
    std::vector<ANNS::LabelType>& get_label_set(ANNS::IdxType idx) override {
        return _stripped_labels[idx];
    }
    std::vector<ANNS::LabelType>* get_offseted_label_sets(ANNS::IdxType idx) override {
        return _stripped_labels.data() + idx;
    }
    inline void prefetch_vec_by_id(ANNS::IdxType idx) const override {
        const char* p = _vecs + (size_t)idx * _vec_bytes;
        for (size_t d = 0; d < _vec_bytes; d += 64)
            _mm_prefetch(p + d, _MM_HINT_T0);
    }
    void clean() override {
        if (_vecs) { std::free(_vecs); _vecs = nullptr; }
        _stripped_labels.clear();
        _stripped_labels.shrink_to_fit();
    }

    ANNS::IdxType choose_medoid(uint32_t num_threads,
                                std::shared_ptr<ANNS::DistanceHandler> dist_handler) override {
        // Compute centroid in float, then find the closest subset vector.
        std::vector<float> centroid(_dim, 0.0f);
        if (_data_type == ANNS::DataType::FLOAT) {
            for (uint32_t i = 0; i < _count; i++) {
                const float* v = reinterpret_cast<const float*>(_vecs + (size_t)i * _vec_bytes);
                for (ANNS::IdxType d = 0; d < _dim; d++) centroid[d] += v[d];
            }
        } else {
            // generic byte-wise centroid is not meaningful; this binary only uses float.
            throw std::runtime_error("SubsetBaseStorage::choose_medoid: only FLOAT supported");
        }
        for (ANNS::IdxType d = 0; d < _dim; d++) centroid[d] /= (float)_count;

        float best_dist = std::numeric_limits<float>::max();
        ANNS::IdxType best_id = 0;
        #pragma omp parallel num_threads(num_threads)
        {
            float local_best = std::numeric_limits<float>::max();
            ANNS::IdxType local_id = 0;
            #pragma omp for nowait schedule(static)
            for (int64_t i = 0; i < (int64_t)_count; i++) {
                float dist = dist_handler->compute(
                    reinterpret_cast<const char*>(centroid.data()),
                    _vecs + (size_t)i * _vec_bytes,
                    _dim);
                if (dist < local_best) { local_best = dist; local_id = (ANNS::IdxType)i; }
            }
            #pragma omp critical
            {
                if (local_best < best_dist) { best_dist = local_best; best_id = local_id; }
            }
        }
        return best_id;
    }

private:
    static size_t elem_size_bytes(ANNS::DataType dt) {
        switch (dt) {
            case ANNS::DataType::FLOAT: return 4;
            case ANNS::DataType::INT8:  return 1;
            case ANNS::DataType::UINT8: return 1;
        }
        return 4;
    }

    ANNS::DataType _data_type;
    ANNS::IdxType  _dim;
    uint32_t       _count;
    size_t         _vec_bytes = 0;
    char*          _vecs = nullptr;
    std::vector<std::vector<ANNS::LabelType>> _stripped_labels;
};

}  // namespace fibi

#endif  // FIBI_SUBSET_STORAGE_H
