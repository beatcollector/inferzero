// Opt-in two-tier Linux PLE table reader for InferZero (default: off / standard mmap path):
//   - ARC_PLE_IO=ram (or unset / 0 / mmap): upstream mmap + ARC_PLE_WARM path.
//   - ARC_PLE_IO=direct (or 1 / uring): raw-syscall Linux io_uring + O_DIRECT 4 KiB-aligned slab + 8-way
//     set-associative LRU RowCache + automatic persistent multi-thread pread O_DIRECT fallback (when container
//     seccomp blocks io_uring or ARC_PLE_URING=0), with MADV_DONTNEED + POSIX_FADV_DONTNEED eviction on the
//     per_layer_token_embd.weight range so 0 bytes of PLE pollute the Linux page cache.
//   - ARC_PLE_IO=auto: picks direct when spare RAM after load < ple_bytes + 4 GiB, else mmap.
// Zero external liburing dependency.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif
#endif

namespace ple_io {

static constexpr size_t kPageSize = 4096;
static constexpr size_t kCacheWays = 8;

enum class Mode { Auto, Ram, Direct };

inline Mode parse_mode_str(const char* e) {
  if (!e || !*e) return Mode::Ram;
  if (std::strcmp(e, "0") == 0 || std::strcmp(e, "ram") == 0 ||
      std::strcmp(e, "RAM") == 0 || std::strcmp(e, "mmap") == 0)
    return Mode::Ram;
  if (std::strcmp(e, "1") == 0 || std::strcmp(e, "direct") == 0 ||
      std::strcmp(e, "DIRECT") == 0 || std::strcmp(e, "uring") == 0)
    return Mode::Direct;
  if (std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0)
    return Mode::Auto;
  return Mode::Ram;
}

inline Mode parse_mode_env() {
  static const Mode m = parse_mode_str(std::getenv("ARC_PLE_IO"));
  return m;
}

inline size_t default_cache_rows() {
  static const char* e = std::getenv("ARC_PLE_CACHE_ROWS");
  if (!e || !*e) return 8192;  // 8192 x 90 B = ~720 KiB + tags (< 1 MiB host RAM)
  const long v = std::atol(e);
  return v <= 0 ? 0 : (size_t)v;
}

inline bool uring_enabled_env() {
  static const char* e = std::getenv("ARC_PLE_URING");
  return !e || !*e || std::atoi(e) != 0;
}

inline size_t worker_threads_env() {
  static const char* e = std::getenv("ARC_PLE_WORKERS");
  if (!e || !*e) return 4;
  return (size_t)std::clamp(std::atoi(e), 1, 16);
}

// 8-way set-associative LRU cache for hot PLE n-gram rows.
class RowCache {
 public:
  void init(size_t max_rows, size_t row_bytes) {
    row_bytes_ = row_bytes;
    hits_ = misses_ = clock_ = 0;
    if (max_rows == 0 || row_bytes == 0) {
      num_sets_ = 0;
      set_mask_ = 0;
      tags_.clear();
      lru_.clear();
      data_.clear();
      return;
    }
    const size_t min_sets = std::max<size_t>(1, (max_rows + kCacheWays - 1) / kCacheWays);
    size_t sets = 1;
    while (sets < min_sets) sets <<= 1;
    num_sets_ = sets;
    set_mask_ = sets - 1;
    tags_.assign(sets * kCacheWays, UINT32_MAX);
    lru_.assign(sets * kCacheWays, 0);
    data_.assign(sets * kCacheWays * row_bytes, 0);
  }

  bool enabled() const { return num_sets_ > 0; }
  size_t capacity_rows() const { return num_sets_ * kCacheWays; }
  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }

  const uint8_t* lookup(uint32_t row) {
    if (num_sets_ == 0) {
      ++misses_;
      return nullptr;
    }
    const size_t set_base = (hash_row(row) & set_mask_) * kCacheWays;
    for (size_t w = 0; w < kCacheWays; ++w) {
      if (tags_[set_base + w] == row) {
        lru_[set_base + w] = ++clock_;
        ++hits_;
        return &data_[(set_base + w) * row_bytes_];
      }
    }
    ++misses_;
    return nullptr;
  }

  void insert(uint32_t row, const uint8_t* src) {
    if (num_sets_ == 0) return;
    const size_t set_base = (hash_row(row) & set_mask_) * kCacheWays;
    for (size_t w = 0; w < kCacheWays; ++w) {
      if (tags_[set_base + w] == row) {
        lru_[set_base + w] = ++clock_;
        return;
      }
    }
    size_t victim = 0;
    uint32_t oldest = lru_[set_base];
    for (size_t w = 0; w < kCacheWays; ++w) {
      if (tags_[set_base + w] == UINT32_MAX) {
        victim = w;
        break;
      }
      if (lru_[set_base + w] < oldest) {
        oldest = lru_[set_base + w];
        victim = w;
      }
    }
    tags_[set_base + victim] = row;
    lru_[set_base + victim] = ++clock_;
    std::memcpy(&data_[(set_base + victim) * row_bytes_], src, row_bytes_);
  }

 private:
  static size_t hash_row(uint32_t r) {
    uint32_t x = r;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (size_t)x;
  }

  size_t num_sets_ = 0;
  size_t set_mask_ = 0;
  size_t row_bytes_ = 0;
  uint32_t clock_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  std::vector<uint32_t> tags_;
  std::vector<uint32_t> lru_;
  std::vector<uint8_t> data_;
};

#ifdef __linux__
inline int sys_io_uring_setup(unsigned entries, io_uring_params* p) {
  return (int)syscall(__NR_io_uring_setup, entries, p);
}
inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, (size_t)0);
}
inline int sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
  return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}
#endif

class PleDirectReader {
 public:
  struct Options {
    size_t num_slots = 64;   // 64 x 4 KiB = 256 KiB aligned slab
    size_t cache_rows = default_cache_rows();
    bool allow_uring = uring_enabled_env();
    size_t pread_workers = worker_threads_env();
  };

  PleDirectReader(const std::string& path,
                  uint64_t ple_offset,
                  uint64_t ple_nbytes,
                  size_t row_bytes,
                  uint64_t total_rows,
                  const uint8_t* mmap_ptr)
      : PleDirectReader(path, ple_offset, ple_nbytes, row_bytes, total_rows, mmap_ptr, Options{}) {}

  PleDirectReader(const std::string& path,
                  uint64_t ple_offset,
                  uint64_t ple_nbytes,
                  size_t row_bytes,
                  uint64_t total_rows,
                  const uint8_t* mmap_ptr,
                  const Options& opt)
      : path_(path),
        ple_offset_(ple_offset),
        ple_nbytes_(ple_nbytes),
        row_bytes_(row_bytes),
        total_rows_(total_rows),
        mmap_ptr_(mmap_ptr),
        num_slots_(std::max<size_t>(16, opt.num_slots)) {
    if (row_bytes_ == 0 || row_bytes_ > kPageSize)
      throw std::runtime_error("PleDirectReader: invalid row_bytes " + std::to_string(row_bytes_));
    if (total_rows_ == 0 || ple_nbytes_ < total_rows_ * row_bytes_)
      throw std::runtime_error("PleDirectReader: invalid table geometry");

#ifndef __linux__
    (void)mmap_ptr_;
    throw std::runtime_error("ARC_PLE_IO=direct is only supported on Linux");
#else
    struct stat st {};
    if (::stat(path_.c_str(), &st) != 0 || st.st_size <= 0)
      throw std::runtime_error("PleDirectReader: cannot stat " + path_);
    file_size_ = (uint64_t)st.st_size;
    if (ple_offset_ + ple_nbytes_ > file_size_)
      throw std::runtime_error("PleDirectReader: PLE range exceeds file size");

    // 1. Open O_DIRECT (clean fallback to O_RDONLY only on filesystems like tmpfs that reject O_DIRECT with EINVAL).
    int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
    fd_ = ::open(path_.c_str(), flags | O_DIRECT);
    if (fd_ >= 0) {
      o_direct_ = true;
    } else if (errno == EINVAL || errno == EOPNOTSUPP) {
      fd_ = ::open(path_.c_str(), flags);
      o_direct_ = false;
    }
#else
    fd_ = ::open(path_.c_str(), flags);
    o_direct_ = false;
#endif
    if (fd_ < 0)
      throw std::runtime_error("PleDirectReader: cannot open " + path_ + " (" + std::strerror(errno) + ")");

    // 2. Evict any PLE pages from Linux page cache on both the mmap range and the file descriptor
    //    (interior 4 KiB-aligned subrange so adjacent GGUF tensors sharing boundary pages stay untouched).
    evict_page_cache();

    // 3. Allocate 4 KiB-aligned DMA slab for O_DIRECT page reads.
    void* mem = nullptr;
    if (::posix_memalign(&mem, kPageSize, num_slots_ * kPageSize) != 0 || !mem) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("PleDirectReader: posix_memalign failed");
    }
    slab_ = (uint8_t*)mem;
    std::memset(slab_, 0, num_slots_ * kPageSize);

    // 4. Initialize 8-way set-associative LRU row cache.
    cache_.init(opt.cache_rows, row_bytes_);

    // 5. Try raw-syscall io_uring first; fall back cleanly to persistent multi-thread pread workers if unavailable.
    if (opt.allow_uring && init_uring()) {
      use_uring_ = true;
    } else {
      use_uring_ = false;
      init_pread_pool(opt.pread_workers);
    }
#endif
  }

  ~PleDirectReader() {
    if (inflight_) {
      try {
        finish_inflight_batch();
      } catch (...) {
      }
    }
    stop_pread_pool();
    teardown_uring();
    if (slab_) {
      std::free(slab_);
      slab_ = nullptr;
    }
#ifdef __linux__
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
  }

  PleDirectReader(const PleDirectReader&) = delete;
  PleDirectReader& operator=(const PleDirectReader&) = delete;

  bool is_uring() const { return use_uring_; }
  bool is_direct() const { return o_direct_; }
  size_t slab_bytes() const { return num_slots_ * kPageSize; }
  size_t cache_capacity_rows() const { return cache_.capacity_rows(); }
  uint64_t cache_hits() const { return cache_.hits(); }
  uint64_t cache_misses() const { return cache_.misses(); }
  uint64_t page_reads() const { return page_reads_; }

  const char* backend_name() const {
    if (use_uring_) return o_direct_ ? "io_uring O_DIRECT" : "io_uring buffered";
    return o_direct_ ? "pread O_DIRECT" : "pread buffered";
  }

  void evict_page_cache() const {
#ifdef __linux__
    const uint64_t p0 = (ple_offset_ + kPageSize - 1) & ~(uint64_t)(kPageSize - 1);
    const uint64_t p1 = (ple_offset_ + ple_nbytes_) & ~(uint64_t)(kPageSize - 1);
    if (p1 <= p0) return;
    const size_t len = (size_t)(p1 - p0);
    if (mmap_ptr_) {
      const uint8_t* aligned_ptr = mmap_ptr_ + (p0 - ple_offset_);
      (void)::madvise((void*)aligned_ptr, len, MADV_DONTNEED);
    }
#if defined(POSIX_FADV_DONTNEED)
    if (fd_ >= 0) {
      // Two-pass POSIX_FADV_DONTNEED after MADV_DONTNEED unmaps PTEs: pass 1 clears PG_referenced / active LRU on any
      // previously touched folios, pass 2 evicts the unmapped clean folios from i_pages.
      (void)::posix_fadvise(fd_, (off_t)p0, (off_t)len, POSIX_FADV_DONTNEED);
      (void)::posix_fadvise(fd_, (off_t)p0, (off_t)len, POSIX_FADV_DONTNEED);
    }
#endif
#endif
  }

  // Phase 1: check 8-way LRU cache, deduplicate 4 KiB pages (including page-straddling 90-byte rows),
  // and asynchronously submit the first batch of O_DIRECT page reads so NVMe DMA overlaps early layer setup.
  void issue(const uint32_t* rows, size_t count) {
    if (inflight_) finish_inflight_batch();
    req_rows_.assign(rows, rows + count);
    raw_staging_.resize(count * row_bytes_);
    miss_entries_.clear();
    unique_pages_.clear();
    next_page_cursor_ = 0;
    active_batch_pages_ = 0;

    if (count == 0) return;

    for (size_t i = 0; i < count; ++i) {
      const uint32_t r = rows[i];
      if ((uint64_t)r >= total_rows_)
        throw std::out_of_range("PleDirectReader::issue: row out of bounds");
      if (const uint8_t* hit = cache_.lookup(r)) {
        std::memcpy(&raw_staging_[i * row_bytes_], hit, row_bytes_);
        continue;
      }
      const uint64_t abs_off = ple_offset_ + (uint64_t)r * row_bytes_;
      const uint64_t pg0 = abs_off / kPageSize;
      const uint32_t in_pg = (uint32_t)(abs_off % kPageSize);
      const bool straddle = (size_t)in_pg + row_bytes_ > kPageSize;
      miss_entries_.push_back({(uint32_t)i, r, pg0, in_pg, straddle, 0});
      unique_pages_.push_back(pg0);
      if (straddle) unique_pages_.push_back(pg0 + 1);
    }

    if (unique_pages_.empty()) return;

    std::sort(unique_pages_.begin(), unique_pages_.end());
    unique_pages_.erase(std::unique(unique_pages_.begin(), unique_pages_.end()), unique_pages_.end());

    // Deterministic Fisher-Yates page scatter when multiple batches are needed.
    if (unique_pages_.size() > num_slots_) {
      uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t)unique_pages_.size();
      for (size_t i = unique_pages_.size() - 1; i > 0; --i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const size_t j = (size_t)((rng * 0x2545f4914f6cdd1dull) % (i + 1));
        std::swap(unique_pages_[i], unique_pages_[j]);
      }
    }

    submit_next_batch();
  }

  // Phase 2 (raw bytes): reap in-flight O_DIRECT reads (and stream any remaining batches for large prefill chunks),
  // populate 8-way LRU cache, and copy `count * row_bytes_` into `dst_raw`.
  void collect_raw(uint8_t* dst_raw) {
    resolve_all_misses();
    if (!raw_staging_.empty() && dst_raw)
      std::memcpy(dst_raw, raw_staging_.data(), raw_staging_.size());
  }

  // Phase 2 (direct dequantize into float staging, e.g. Engine::ple_host_):
  // `dequant_fn(row_index, src_row_bytes)` is invoked per gathered row.
  template <class DequantFn>
  void collect_into(DequantFn&& dequant_fn) {
    resolve_all_misses();
    const size_t n = req_rows_.size();
#pragma omp parallel for if (n > 256)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
      dequant_fn((size_t)i, &raw_staging_[(size_t)i * row_bytes_]);
    }
  }

 private:
  struct MissEntry {
    uint32_t req_idx;
    uint32_t row_id;
    uint64_t page0;
    uint32_t off_in_page0;
    bool straddle;
    uint8_t parts_done;  // bit 0: page0 copied, bit 1: page1 copied
  };

  void submit_next_batch() {
    if (next_page_cursor_ >= unique_pages_.size()) {
      active_batch_pages_ = 0;
      inflight_ = false;
      return;
    }
    const size_t n = std::min(num_slots_, unique_pages_.size() - next_page_cursor_);
    active_batch_start_ = next_page_cursor_;
    active_batch_pages_ = n;
    next_page_cursor_ += n;
    page_reads_ += n;

    if (use_uring_) {
      submit_uring_batch(active_batch_start_, n);
    } else {
      batch_already_filled_ = false;
      submit_pread_batch(active_batch_start_, n);
    }
    inflight_ = true;
  }

  void finish_inflight_batch() {
    if (!inflight_) return;
    struct ClearInflight {
      bool& f;
      bool& filled;
      ~ClearInflight() {
        f = false;
        filled = false;
      }
    } clr{inflight_, batch_already_filled_};
    if (!batch_already_filled_) {
      if (use_uring_) reap_uring_batch(active_batch_pages_);
      else reap_pread_batch();
    }

    // Scatter completed pages from the 4 KiB slab into miss_entries_'s staging slots.
    // Build small sorted (page_id -> slab_slot) lookup for O(log B) matching.
    std::pair<uint64_t, uint32_t> slot_map[256];
    const size_t B = active_batch_pages_;
    std::vector<std::pair<uint64_t, uint32_t>> heap_map;
    auto* mp = B <= 256 ? slot_map : (heap_map.resize(B), heap_map.data());
    for (size_t s = 0; s < B; ++s) mp[s] = {unique_pages_[active_batch_start_ + s], (uint32_t)s};
    std::sort(mp, mp + B, [](const auto& a, const auto& b) { return a.first < b.first; });

    auto find_slot = [&](uint64_t pg) -> int {
      size_t lo = 0, hi = B;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (mp[mid].first < pg) lo = mid + 1;
        else hi = mid;
      }
      return (lo < B && mp[lo].first == pg) ? (int)mp[lo].second : -1;
    };

    for (MissEntry& m : miss_entries_) {
      const uint8_t want_mask = m.straddle ? 3u : 1u;
      if (m.parts_done == want_mask) continue;
      uint8_t* dst = &raw_staging_[(size_t)m.req_idx * row_bytes_];
      if (!(m.parts_done & 1u)) {
        const int s0 = find_slot(m.page0);
        if (s0 >= 0) {
          const size_t first_n = m.straddle ? (kPageSize - m.off_in_page0) : row_bytes_;
          std::memcpy(dst, slab_ + (size_t)s0 * kPageSize + m.off_in_page0, first_n);
          m.parts_done |= 1u;
        }
      }
      if (m.straddle && !(m.parts_done & 2u)) {
        const int s1 = find_slot(m.page0 + 1);
        if (s1 >= 0) {
          const size_t first_n = kPageSize - m.off_in_page0;
          std::memcpy(dst + first_n, slab_ + (size_t)s1 * kPageSize, row_bytes_ - first_n);
          m.parts_done |= 2u;
        }
      }
    }
  }

  void resolve_all_misses() {
    while (inflight_ || next_page_cursor_ < unique_pages_.size()) {
      if (inflight_) finish_inflight_batch();
      if (next_page_cursor_ < unique_pages_.size()) submit_next_batch();
    }
    for (const MissEntry& m : miss_entries_) {
      const uint8_t want_mask = m.straddle ? 3u : 1u;
      if (m.parts_done != want_mask)
        throw std::runtime_error("PleDirectReader: incomplete page gather for row " + std::to_string(m.row_id));
      cache_.insert(m.row_id, &raw_staging_[(size_t)m.req_idx * row_bytes_]);
    }
    miss_entries_.clear();
    unique_pages_.clear();
  }

  // ---- Raw-syscall Linux io_uring backend
  bool init_uring() {
#ifdef __linux__
    io_uring_params p {};
    const unsigned entries = (unsigned)std::max<size_t>(64, [&] {
      size_t x = 1;
      while (x < num_slots_) x <<= 1;
      return x;
    }());
    ring_fd_ = sys_io_uring_setup(entries, &p);
    if (ring_fd_ < 0) return false;

    sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single_mmap_) sq_ring_sz_ = cq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);

    sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ptr_ == MAP_FAILED) {
      sq_ptr_ = nullptr;
      teardown_uring();
      return false;
    }
    if (single_mmap_) {
      cq_ptr_ = sq_ptr_;
    } else {
      cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                       ring_fd_, IORING_OFF_CQ_RING);
      if (cq_ptr_ == MAP_FAILED) {
        cq_ptr_ = nullptr;
        teardown_uring();
        return false;
      }
    }
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = (io_uring_sqe*)::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                   ring_fd_, IORING_OFF_SQES);
    if (sqes_ == (io_uring_sqe*)MAP_FAILED) {
      sqes_ = nullptr;
      teardown_uring();
      return false;
    }

    auto* sqb = (uint8_t*)sq_ptr_;
    auto* cqb = (uint8_t*)cq_ptr_;
    sq_head_ = (uint32_t*)(sqb + p.sq_off.head);
    sq_tail_ = (uint32_t*)(sqb + p.sq_off.tail);
    sq_mask_ = (uint32_t*)(sqb + p.sq_off.ring_mask);
    sq_array_ = (uint32_t*)(sqb + p.sq_off.array);
    cq_head_ = (uint32_t*)(cqb + p.cq_off.head);
    cq_tail_ = (uint32_t*)(cqb + p.cq_off.tail);
    cq_mask_ = (uint32_t*)(cqb + p.cq_off.ring_mask);
    cqes_ = (io_uring_cqe*)(cqb + p.cq_off.cqes);

    // Probe IORING_OP_READ + verify io_uring_enter isn't blocked by container seccomp.
    alignas(8) uint8_t probe_buf[sizeof(io_uring_probe) + 64 * sizeof(io_uring_probe_op)] = {};
    auto* pr = (io_uring_probe*)probe_buf;
    if (sys_io_uring_register(ring_fd_, IORING_REGISTER_PROBE, pr, 64) == 0) {
      if (IORING_OP_READ > pr->last_op || !(pr->ops[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED)) {
        teardown_uring();
        return false;
      }
    }
    if (sys_io_uring_enter(ring_fd_, 0, 0, 0) < 0) {
      teardown_uring();
      return false;
    }
    return true;
#else
    return false;
#endif
  }

  void teardown_uring() {
#ifdef __linux__
    if (sqes_) {
      ::munmap(sqes_, sqes_sz_);
      sqes_ = nullptr;
    }
    if (cq_ptr_ && !single_mmap_) {
      ::munmap(cq_ptr_, cq_ring_sz_);
      cq_ptr_ = nullptr;
    }
    if (sq_ptr_) {
      ::munmap(sq_ptr_, sq_ring_sz_);
      sq_ptr_ = nullptr;
      cq_ptr_ = nullptr;
    }
    if (ring_fd_ >= 0) {
      ::close(ring_fd_);
      ring_fd_ = -1;
    }
#endif
  }

  void fill_batch_sync_fallback(size_t start_idx, size_t n) {
    for (size_t s = 0; s < n; ++s) {
      read_page_fallback(unique_pages_[start_idx + s], slab_ + s * kPageSize);
    }
  }

  bool drain_submitted_before_teardown(unsigned submitted) {
#ifdef __linux__
    if (!submitted) return true;
    if (ring_fd_ < 0 || !cq_head_ || !cq_tail_ || !cq_mask_) return false;
    std::atomic_ref<uint32_t> cq_head_ref(*cq_head_);
    std::atomic_ref<uint32_t> cq_tail_ref(*cq_tail_);
    uint32_t head = cq_head_ref.load(std::memory_order_relaxed);
    unsigned reaped = 0;
    while (reaped < submitted) {
      const uint32_t tail = cq_tail_ref.load(std::memory_order_acquire);
      if (head == tail) {
        const int r = sys_io_uring_enter(ring_fd_, 0, submitted - reaped, IORING_ENTER_GETEVENTS);
        if (r < 0 && errno != EINTR) return false;
        continue;
      }
      while (head != tail && reaped < submitted) {
        ++head;
        ++reaped;
      }
      cq_head_ref.store(head, std::memory_order_release);
    }
    return true;
#else
    (void)submitted;
    return true;
#endif
  }

  void fallback_from_uring(const char* why, size_t start_idx, size_t n, unsigned submitted_inflight = 0) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      LOG_WRN("PleDirectReader: io_uring fallback to pread O_DIRECT (%s)\n", why);
    }
    // Wait for any already-submitted kernel reads to complete before unmapping ring or overwriting slab_.
    if (submitted_inflight > 0 && !drain_submitted_before_teardown(submitted_inflight)) {
      throw std::runtime_error(std::string("PleDirectReader: io_uring partial-submit drain failed: ") + why);
    }
    teardown_uring();
    use_uring_ = false;
    init_pread_pool(worker_threads_env());
    fill_batch_sync_fallback(start_idx, n);
  }

  void submit_uring_batch(size_t start_idx, size_t n) {
#ifdef __linux__
    batch_already_filled_ = false;
    std::atomic_ref<uint32_t> sq_tail_ref(*sq_tail_);
    uint32_t tail = sq_tail_ref.load(std::memory_order_relaxed);
    const uint32_t mask = *sq_mask_;
    for (size_t s = 0; s < n; ++s) {
      const uint32_t idx = tail & mask;
      io_uring_sqe& sqe = sqes_[idx];
      std::memset(&sqe, 0, sizeof(sqe));
      sqe.opcode = IORING_OP_READ;
      sqe.fd = fd_;
      sqe.off = unique_pages_[start_idx + s] * kPageSize;
      sqe.addr = (uint64_t)(uintptr_t)(slab_ + s * kPageSize);
      sqe.len = (uint32_t)kPageSize;
      sqe.user_data = (uint64_t)s;
      sq_array_[idx] = idx;
      ++tail;
    }
    sq_tail_ref.store(tail, std::memory_order_release);

    unsigned left = (unsigned)n;
    while (left > 0) {
      const int sub = sys_io_uring_enter(ring_fd_, left, 0, 0);
      if (sub < 0) {
        if (errno == EINTR) continue;
        // Drain any SQEs already accepted by the kernel before tearing down ring / refilling slab_.
        fallback_from_uring(std::strerror(errno), start_idx, n, (unsigned)n - left);
        batch_already_filled_ = true;
        return;
      }
      if (sub == 0) {
        // Drain any already-submitted SQEs before tearing down ring / refilling slab_.
        fallback_from_uring("io_uring_enter returned 0 with SQEs remaining", start_idx, n, (unsigned)n - left);
        batch_already_filled_ = true;
        return;
      }
      left -= (unsigned)sub;
    }
#else
    (void)start_idx;
    (void)n;
#endif
  }

  void reap_uring_batch(size_t n) {
#ifdef __linux__
    size_t done = 0;
    const uint32_t mask = *cq_mask_;
    std::atomic_ref<uint32_t> cq_head_ref(*cq_head_);
    std::atomic_ref<uint32_t> cq_tail_ref(*cq_tail_);
    uint32_t head = cq_head_ref.load(std::memory_order_relaxed);
    struct HeadGuard {
      std::atomic_ref<uint32_t>& ref;
      uint32_t& h;
      bool active = true;
      ~HeadGuard() {
        if (active) ref.store(h, std::memory_order_release);
      }
    } head_guard{cq_head_ref, head};

    bool had_error = false;
    std::string err_why;
    std::vector<size_t> bad_slots;
    while (done < n) {
      const uint32_t tail = cq_tail_ref.load(std::memory_order_acquire);
      if (head == tail) {
        const int r = sys_io_uring_enter(ring_fd_, 0, (unsigned)(n - done), IORING_ENTER_GETEVENTS);
        if (r < 0 && errno != EINTR) {
          had_error = true;
          err_why = std::strerror(errno);
          break;
        }
        continue;
      }
      while (head != tail && done < n) {
        const io_uring_cqe& cqe = cqes_[head & mask];
        const size_t slot = (size_t)cqe.user_data;
        const int32_t res = cqe.res;
        ++head;
        ++done;
        if (res < 0) {
          had_error = true;
          if (err_why.empty()) err_why = std::strerror(-res);
          if (slot < n) bad_slots.push_back(slot);
          continue;
        }
        if ((size_t)res < kPageSize && slot < n) {
          // Last page of file may be shorter than 4 KiB; zero-fill tail or retry short read via pread.
          const uint64_t off = unique_pages_[active_batch_start_ + slot] * kPageSize + (uint64_t)res;
          if (off < file_size_) {
            read_page_fallback(unique_pages_[active_batch_start_ + slot], slab_ + slot * kPageSize);
          } else {
            std::memset(slab_ + slot * kPageSize + (size_t)res, 0, kPageSize - (size_t)res);
          }
        }
      }
      cq_head_ref.store(head, std::memory_order_release);
    }
    if (had_error) {
      cq_head_ref.store(head, std::memory_order_release);
      head_guard.active = false;
      if (done < n) {
        // Incomplete CQ drain: tear down uring and re-read entire batch safely via pread fallback.
        fallback_from_uring(err_why.c_str(), active_batch_start_, n);
      } else {
        teardown_uring();
        use_uring_ = false;
        init_pread_pool(worker_threads_env());
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
          LOG_WRN("PleDirectReader: io_uring CQE error (%s); recovering via pread O_DIRECT\n",
                  err_why.c_str());
        }
        for (size_t slot : bad_slots) {
          read_page_fallback(unique_pages_[active_batch_start_ + slot], slab_ + slot * kPageSize);
        }
      }
    }
#else
    (void)n;
#endif
  }

  void read_page_fallback(uint64_t page_idx, uint8_t* dst) {
#ifdef __linux__
    const uint64_t base_off = page_idx * kPageSize;
    const size_t want = base_off + kPageSize <= file_size_ ? kPageSize : (size_t)(file_size_ - base_off);
    // O_DIRECT requires 4 KiB length even near EOF; pread returns up to EOF bytes.
    ssize_t r;
    do {
      r = ::pread(fd_, dst, kPageSize, (off_t)base_off);
    } while (r < 0 && errno == EINTR);
    if (r < 0)
      throw std::runtime_error(std::string("PleDirectReader: pread failed: ") + std::strerror(errno));
    if ((size_t)r < want) {
      // Never retry unaligned pread() on an O_DIRECT fd (fails EINVAL). Use a temporary buffered fd + DONTNEED.
      size_t got = (size_t)r;
      const int bfd = o_direct_ ? ::open(path_.c_str(), O_RDONLY | O_CLOEXEC) : fd_;
      if (bfd < 0) {
        throw std::runtime_error(std::string("PleDirectReader: buffered fallback open failed: ") +
                                 std::strerror(errno));
      }
      struct CloseTmp {
        int fd;
        bool own;
        uint64_t off;
        ~CloseTmp() {
          if (own && fd >= 0) {
#if defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(fd, (off_t)off, (off_t)kPageSize, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
          }
        }
      } close_tmp{bfd, o_direct_, base_off};
      while (got < want) {
        const ssize_t r2 = ::pread(bfd, dst + got, want - got, (off_t)(base_off + got));
        if (r2 < 0 && errno == EINTR) continue;
        if (r2 <= 0) throw std::runtime_error("PleDirectReader: unexpected EOF in pread");
        got += (size_t)r2;
      }
    }
    if (want < kPageSize) std::memset(dst + want, 0, kPageSize - want);
#else
    (void)page_idx;
    (void)dst;
#endif
  }

  // ---- Persistent multi-thread pread O_DIRECT fallback pool
  void init_pread_pool(size_t n_workers) {
    if (!workers_.empty()) return;
    pool_stop_ = false;
    const size_t nw = std::max<size_t>(1, n_workers);
    workers_.reserve(nw);
    for (size_t w = 0; w < nw; ++w) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  }

  void stop_pread_pool() {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(pool_mu_);
      pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
  }

  void submit_pread_batch(size_t start_idx, size_t n) {
    {
      std::lock_guard<std::mutex> lk(pool_mu_);
      pool_start_ = start_idx;
      pool_total_ = n;
      pool_next_.store(0, std::memory_order_relaxed);
      pool_done_ = 0;
      pool_err_.clear();
      ++pool_gen_;
    }
    pool_cv_.notify_all();
  }

  void reap_pread_batch() {
    std::unique_lock<std::mutex> lk(pool_mu_);
    pool_done_cv_.wait(lk, [&] { return pool_done_ >= pool_total_; });
    if (!pool_err_.empty()) throw std::runtime_error(pool_err_);
  }

  void worker_loop() {
    uint64_t seen_gen = 0;
    for (;;) {
      size_t start = 0, total = 0;
      {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_cv_.wait(lk, [&] { return pool_stop_ || pool_gen_ != seen_gen; });
        if (pool_stop_) return;
        seen_gen = pool_gen_;
        start = pool_start_;
        total = pool_total_;
      }
      for (;;) {
        const size_t s = pool_next_.fetch_add(1, std::memory_order_relaxed);
        if (s >= total) break;
        std::string err;
        try {
          read_page_fallback(unique_pages_[start + s], slab_ + s * kPageSize);
        } catch (const std::exception& e) {
          err = e.what();
        }
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!err.empty() && pool_err_.empty()) pool_err_ = std::move(err);
        if (++pool_done_ == total) pool_done_cv_.notify_one();
      }
    }
  }

  std::string path_;
  uint64_t ple_offset_ = 0;
  uint64_t ple_nbytes_ = 0;
  uint64_t file_size_ = 0;
  size_t row_bytes_ = 0;
  uint64_t total_rows_ = 0;
  const uint8_t* mmap_ptr_ = nullptr;

#ifdef __linux__
  int fd_ = -1;
#endif
  bool o_direct_ = false;
  bool use_uring_ = false;
  size_t num_slots_ = 64;
  uint8_t* slab_ = nullptr;
  RowCache cache_;
  uint64_t page_reads_ = 0;

  // Request & batch state
  std::vector<uint32_t> req_rows_;
  std::vector<uint8_t> raw_staging_;
  std::vector<MissEntry> miss_entries_;
  std::vector<uint64_t> unique_pages_;
  size_t next_page_cursor_ = 0;
  size_t active_batch_start_ = 0;
  size_t active_batch_pages_ = 0;
  bool inflight_ = false;
  bool batch_already_filled_ = false;

#ifdef __linux__
  int ring_fd_ = -1;
  bool single_mmap_ = false;
  void* sq_ptr_ = nullptr;
  void* cq_ptr_ = nullptr;
  size_t sq_ring_sz_ = 0;
  size_t cq_ring_sz_ = 0;
  io_uring_sqe* sqes_ = nullptr;
  size_t sqes_sz_ = 0;
  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t* sq_mask_ = nullptr;
  uint32_t* sq_array_ = nullptr;
  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t* cq_mask_ = nullptr;
  io_uring_cqe* cqes_ = nullptr;
#endif

  // Persistent fallback worker pool
  std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::condition_variable pool_done_cv_;
  std::vector<std::thread> workers_;
  bool pool_stop_ = false;
  uint64_t pool_gen_ = 0;
  size_t pool_start_ = 0;
  size_t pool_total_ = 0;
  size_t pool_done_ = 0;
  std::atomic<size_t> pool_next_{0};
  std::string pool_err_;
};

}  // namespace ple_io
