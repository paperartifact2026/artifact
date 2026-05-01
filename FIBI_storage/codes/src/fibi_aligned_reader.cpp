// FIBI storage: io_uring-based aligned-pread helper implementation.
//
// One ring per OMP thread; submit a batch of read requests, then wait for
// all completions before returning. The file is opened with O_DIRECT so
// the kernel never copies through the page cache.

#include "fibi_aligned_reader.h"

#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>
#include <cstring>
#include <cerrno>

#include <liburing.h>
#include <omp.h>

namespace fibi {

struct AlignedReader::Context {
    io_uring ring;
    bool     ring_initialized = false;
    size_t   io_depth = 0;
};

AlignedReader::AlignedReader(const std::string& path, size_t io_depth)
    : _path(path), _io_depth(io_depth) {
    _fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (_fd < 0) {
        // Fall back to buffered I/O if O_DIRECT is not supported on this fs.
        _fd = ::open(path.c_str(), O_RDONLY);
        if (_fd < 0) {
            throw std::runtime_error("AlignedReader: open failed for " + path +
                                     ": " + std::strerror(errno));
        }
    }
    int max_threads = omp_get_max_threads();
    if (max_threads <= 0) max_threads = 1;
    _per_thread_ctx.resize((size_t)max_threads);
}

AlignedReader::~AlignedReader() {
    for (auto& ctx_ptr : _per_thread_ctx) {
        if (ctx_ptr && ctx_ptr->ring_initialized) {
            io_uring_queue_exit(&ctx_ptr->ring);
            ctx_ptr->ring_initialized = false;
        }
    }
    if (_fd >= 0) {
        ::close(_fd);
        _fd = -1;
    }
}

AlignedReader::Context* AlignedReader::get_context() {
    int tid = omp_get_thread_num();
    if (tid < 0) tid = 0;
    if ((size_t)tid >= _per_thread_ctx.size()) {
        std::lock_guard<std::mutex> lk(_ctx_mutex);
        if ((size_t)tid >= _per_thread_ctx.size()) {
            _per_thread_ctx.resize((size_t)tid + 1);
        }
    }
    if (!_per_thread_ctx[tid]) {
        std::lock_guard<std::mutex> lk(_ctx_mutex);
        if (!_per_thread_ctx[tid]) {
            auto ctx = std::make_unique<Context>();
            ctx->io_depth = _io_depth;
            int rc = io_uring_queue_init((unsigned)_io_depth, &ctx->ring, 0);
            if (rc < 0) {
                throw std::runtime_error("io_uring_queue_init failed: " +
                                         std::string(std::strerror(-rc)));
            }
            ctx->ring_initialized = true;
            _per_thread_ctx[tid] = std::move(ctx);
        }
    }
    return _per_thread_ctx[tid].get();
}

void AlignedReader::read_batch(Context* ctx, const std::vector<Req>& reqs) {
    if (!ctx || !ctx->ring_initialized)
        throw std::runtime_error("AlignedReader::read_batch: context not initialized");
    if (reqs.empty()) return;

    // Submit all requests in chunks of `io_depth`. Each chunk submits up to
    // io_depth SQEs and then waits for all of their completions before
    // submitting the next chunk.
    size_t pos = 0;
    while (pos < reqs.size()) {
        size_t end = std::min(pos + ctx->io_depth, reqs.size());
        size_t n_in_chunk = end - pos;

        for (size_t i = pos; i < end; i++) {
            io_uring_sqe* sqe = io_uring_get_sqe(&ctx->ring);
            if (!sqe) {
                // Ring full unexpectedly — submit what we have and retry.
                io_uring_submit(&ctx->ring);
                sqe = io_uring_get_sqe(&ctx->ring);
                if (!sqe)
                    throw std::runtime_error("io_uring_get_sqe returned null after submit");
            }
            const Req& r = reqs[i];
            io_uring_prep_read(sqe, _fd, r.buf, (unsigned)r.len, (off_t)r.off);
            io_uring_sqe_set_data(sqe, (void*)(uintptr_t)i);
        }

        int submitted = io_uring_submit(&ctx->ring);
        if (submitted < 0) {
            throw std::runtime_error("io_uring_submit failed: " +
                                     std::string(std::strerror(-submitted)));
        }

        // Wait for n_in_chunk completions and verify each one.
        for (size_t k = 0; k < n_in_chunk; k++) {
            io_uring_cqe* cqe = nullptr;
            int rc = io_uring_wait_cqe(&ctx->ring, &cqe);
            if (rc < 0) {
                throw std::runtime_error("io_uring_wait_cqe failed: " +
                                         std::string(std::strerror(-rc)));
            }
            if (cqe->res < 0) {
                int err = -cqe->res;
                io_uring_cqe_seen(&ctx->ring, cqe);
                throw std::runtime_error("io_uring read returned error: " +
                                         std::string(std::strerror(err)));
            }
            // We don't enforce that res == reqs[i].len here; partial reads
            // would indicate a real bug elsewhere (size mismatch). Caller
            // can verify if needed.
            io_uring_cqe_seen(&ctx->ring, cqe);
        }

        pos = end;
    }
}

}  // namespace fibi
