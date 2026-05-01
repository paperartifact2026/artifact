// Stub bg_io_thread for BG_IO_THREAD support.
// The bg_io_thread is started during init_buffers but only processes
// insert/update write tasks. For read-only profiling it just waits
// until terminated during cleanup.

#include "ssd_index.h"

namespace pipeann {

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::bg_io_thread() {
    while (true) {
      auto task = bg_tasks.pop();
      while (task == nullptr) {
        this->bg_tasks.wait_for_push_notify();
        task = bg_tasks.pop();
      }

      if (unlikely(task->terminate)) {
        delete task;
        break;
      }

      // In read-only profiling mode, no write tasks should arrive.
      // Clean up if one does.
      if (task->thread_data && task->thread_data->update_buf) {
        aligned_free(task->thread_data->update_buf);
        task->thread_data->update_buf = nullptr;
      }
      this->push_query_buf(task->thread_data);
      delete task;
    }
  }

  template class SSDIndex<float>;
  template class SSDIndex<int8_t>;
  template class SSDIndex<uint8_t>;
}  // namespace pipeann
