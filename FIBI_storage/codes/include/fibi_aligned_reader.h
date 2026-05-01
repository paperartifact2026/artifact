// FIBI storage: io_uring-based aligned-pread helper.
//
// One instance wraps a single open file (typically slices.bin or base.fbin).
// The interface is intentionally minimal: submit a batch of (offset, size,
// dst_buf) reads, all aligned to 4 KB sectors, then block until everything
// completes. The caller is responsible for sector-rounding the offsets and
// providing the destination buffers.
//
// Usage:
//   AlignedReader reader("/path/to/slices.bin");
//   std::vector<AlignedReader::Req> reqs = ...;        // build aligned reqs
//   reader.read_batch(reqs);                            // blocks until all done
//
// Thread-safety: each thread that issues reads should hold its own
// AlignedReader::Context (one ring per thread). Acquire via get_context().
#ifndef FIBI_ALIGNED_READER_H
#define FIBI_ALIGNED_READER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct io_uring;

namespace fibi {

constexpr uint64_t SECTOR_LEN  = 4096;
constexpr uint64_t SECTOR_MASK = SECTOR_LEN - 1;

inline uint64_t sector_floor(uint64_t off) { return off & ~SECTOR_MASK; }
inline uint64_t sector_ceil (uint64_t off) {
    return (off + SECTOR_LEN - 1) & ~SECTOR_MASK;
}

class AlignedReader {
public:
    // One read request: must be 4 KB-aligned in offset and length.
    struct Req {
        uint64_t off;     // file offset, multiple of SECTOR_LEN
        size_t   len;     // multiple of SECTOR_LEN
        char*    buf;     // destination, must be SECTOR_LEN-aligned
    };

    // Per-thread submission context. Holds an io_uring instance and its
    // submission/completion state. Acquire via get_context() and reuse.
    struct Context;

    AlignedReader(const std::string& path, size_t io_depth = 64);
    ~AlignedReader();

    AlignedReader(const AlignedReader&) = delete;
    AlignedReader& operator=(const AlignedReader&) = delete;

    // Allocate and return a per-thread Context. Caller owns the returned
    // pointer for the lifetime of its OMP region. Internally we keep one
    // context per OMP thread id; calling from the same thread returns the
    // same context.
    Context* get_context();

    // Issue a batch of reads through `ctx`'s io_uring. Blocks until all
    // requests complete. Caller-supplied buffers in `reqs[i].buf` are
    // filled in place.
    void read_batch(Context* ctx, const std::vector<Req>& reqs);

    int  fd() const { return _fd; }
    const std::string& path() const { return _path; }

private:
    std::string _path;
    int         _fd = -1;
    size_t      _io_depth;

    // Per-thread Context cache, indexed by omp_get_thread_num().
    // Sized to omp_get_max_threads() at construction.
    std::vector<std::unique_ptr<Context>> _per_thread_ctx;
    std::mutex _ctx_mutex;
};

}  // namespace fibi

#endif  // FIBI_ALIGNED_READER_H
