// Unit test for ple_io::PleDirectReader (zero/ple_direct.h):
//   - Raw-syscall Linux io_uring + O_DIRECT with cache_rows=0 across 1,000 random & 4 KiB-page-straddling gathers.
//   - mincore() check proving 0 interior PLE pages remain resident in the Linux page cache.
//   - 8-way set-associative LRU RowCache bit-exactness and hit rate.
//   - Persistent multi-thread pread O_DIRECT fallback (allow_uring=false).
// Build (Linux): ./build.sh test_ple_direct && ./bin/test_ple_direct
#include "../zero/ple_direct.h"

#include <cstdio>

#ifndef __linux__
int main() {
  std::printf("test_ple_direct: skipped (Linux only)\n");
  return 0;
}
#else

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

static void check(bool ok, const std::string& what) {
  if (ok) {
    ++g_passed;
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
  }
}

int main() {
  namespace fs = std::filesystem;
  const fs::path tmp_path = fs::current_path() / "bin" / (".ple_direct_test_" + std::to_string(::getpid()) + ".bin");
  fs::create_directories(tmp_path.parent_path());
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code ec;
      fs::remove(p, ec);
    }
  } cleanup{tmp_path};

  // Unaligned offset (4123 B) + 8,192 rows of 90 bytes (heavily straddling 4096-byte page boundaries).
  constexpr uint64_t kPleOffset = 4123;
  constexpr size_t kRowBytes = 90;
  constexpr uint64_t kTotalRows = 8192;
  constexpr uint64_t kPleBytes = kTotalRows * kRowBytes;
  constexpr uint64_t kTailBytes = 3333;
  const uint64_t file_bytes = kPleOffset + kPleBytes + kTailBytes;

  std::vector<uint8_t> truth((size_t)file_bytes);
  std::mt19937_64 rng(0x123456789ABCDEF0ULL);
  for (size_t i = 0; i < truth.size(); i += 8) {
    uint64_t v = rng();
    const size_t n = std::min<size_t>(8, truth.size() - i);
    std::memcpy(&truth[i], &v, n);
  }
  {
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    check(f != nullptr, "create synthetic 90-byte/row PLE test file");
    if (!f) return 1;
    const size_t wr = std::fwrite(truth.data(), 1, truth.size(), f);
    std::fflush(f);
    ::fsync(::fileno(f));
    (void)::posix_fadvise(::fileno(f), 0, 0, POSIX_FADV_DONTNEED);
    std::fclose(f);
    check(wr == truth.size(), "write complete synthetic PLE file");
  }

  const int mfd = ::open(tmp_path.c_str(), O_RDONLY | O_CLOEXEC);
  check(mfd >= 0, "open mmap reference fd");
  if (mfd < 0) return 1;
  const uint8_t* map_base = (const uint8_t*)::mmap(nullptr, (size_t)file_bytes, PROT_READ, MAP_SHARED, mfd, 0);
  check(map_base != MAP_FAILED, "mmap reference PLE file");
  struct CleanMap {
    const uint8_t* p;
    size_t n;
    int fd;
    ~CleanMap() {
      if (p && p != MAP_FAILED) ::munmap((void*)p, n);
      if (fd >= 0) ::close(fd);
    }
  } clean_map{map_base, (size_t)file_bytes, mfd};
  if (map_base == MAP_FAILED) return 1;

  const uint8_t* ple_mmap = map_base + kPleOffset;

  std::vector<uint32_t> straddle_rows;
  for (uint32_t r = 0; r < (uint32_t)kTotalRows; ++r) {
    const uint64_t abs_off = kPleOffset + (uint64_t)r * kRowBytes;
    if ((abs_off % 4096) + kRowBytes > 4096) straddle_rows.push_back(r);
  }
  check(straddle_rows.size() > 150, "identified >150 4KiB-page-straddling 90-byte rows (" +
                                        std::to_string(straddle_rows.size()) + " found)");

  // 1. io_uring (or pread fallback in restricted containers) with cache_rows = 0.
  {
    ple_io::PleDirectReader::Options opt;
    opt.num_slots = 64;
    opt.cache_rows = 0;
    opt.allow_uring = true;
    ple_io::PleDirectReader rdr(tmp_path.string(), kPleOffset, kPleBytes, kRowBytes, kTotalRows, ple_mmap, opt);
    std::printf("     PleDirectReader backend: %s (uring=%d, o_direct=%d)\n",
                rdr.backend_name(), (int)rdr.is_uring(), (int)rdr.is_direct());

    auto count_resident_pages = [&]() -> size_t {
      const uint64_t p0 = (kPleOffset + 4095) & ~4095ULL;
      const uint64_t p1 = (kPleOffset + kPleBytes) & ~4095ULL;
      const size_t npages = (size_t)((p1 - p0) / 4096);
      std::vector<unsigned char> vec(npages, 0);
      if (::mincore((void*)(map_base + p0), npages * 4096, vec.data()) != 0) return SIZE_MAX;
      size_t res = 0;
      for (unsigned char v : vec) res += (v & 1u);
      return res;
    };
    const size_t res_before = count_resident_pages();
    check(res_before == 0, "MADV_DONTNEED + POSIX_FADV_DONTNEED evicted interior PLE pages (resident=" +
                               std::to_string(res_before) + ")");

    bool all_exact = true;
    std::uniform_int_distribution<uint32_t> row_dist(0, (uint32_t)kTotalRows - 1);
    std::uniform_int_distribution<int> batch_dist(1, 96);
    std::vector<uint8_t> got;

    for (int iter = 0; iter < 1000 && all_exact; ++iter) {
      const int n = (iter == 0) ? (int)straddle_rows.size() : batch_dist(rng);
      std::vector<uint32_t> rows((size_t)n);
      if (iter == 0) {
        rows = straddle_rows;
      } else {
        for (int i = 0; i < n; ++i) {
          rows[(size_t)i] = (i % 3 == 0) ? straddle_rows[(size_t)(iter + i) % straddle_rows.size()] : row_dist(rng);
        }
      }
      got.assign((size_t)n * kRowBytes, 0xEE);
      rdr.issue(rows.data(), rows.size());
      rdr.collect_raw(got.data());
      for (int i = 0; i < n; ++i) {
        const uint8_t* exp = &truth[kPleOffset + (size_t)rows[(size_t)i] * kRowBytes];
        if (std::memcmp(&got[(size_t)i * kRowBytes], exp, kRowBytes) != 0) {
          all_exact = false;
          break;
        }
      }
    }
    check(all_exact, "cache_rows=0: 1,000 random + page-straddling 90-byte gathers bit-exact");
    if (rdr.is_direct()) {
      const size_t res_after = count_resident_pages();
      check(res_after == 0, "0 PLE pages polluted Linux page cache after 1,000 O_DIRECT gathers (resident=" +
                                std::to_string(res_after) + ")");
    }
  }

  // 2. 8-way set-associative LRU RowCache (cache_rows = 512) bit-exactness + hit rate.
  {
    ple_io::PleDirectReader::Options opt;
    opt.num_slots = 64;
    opt.cache_rows = 512;
    opt.allow_uring = true;
    ple_io::PleDirectReader rdr(tmp_path.string(), kPleOffset, kPleBytes, kRowBytes, kTotalRows, ple_mmap, opt);
    bool all_exact = true;
    std::uniform_int_distribution<uint32_t> hot_dist(0, 255);
    std::uniform_int_distribution<uint32_t> cold_dist(0, (uint32_t)kTotalRows - 1);
    std::vector<uint8_t> got(16 * kRowBytes);

    for (int iter = 0; iter < 1000 && all_exact; ++iter) {
      uint32_t rows[16];
      for (int h = 0; h < 16; ++h) {
        rows[h] = (h < 12) ? straddle_rows[hot_dist(rng) % straddle_rows.size()] : cold_dist(rng);
      }
      rdr.issue(rows, 16);
      rdr.collect_raw(got.data());
      for (int h = 0; h < 16; ++h) {
        if (std::memcmp(&got[(size_t)h * kRowBytes], ple_mmap + (size_t)rows[h] * kRowBytes, kRowBytes) != 0)
          all_exact = false;
      }
    }
    check(all_exact && rdr.cache_hits() > 8000,
          "8-way LRU RowCache: 1,000 x 16-row gathers bit-exact vs mmap (hits=" +
              std::to_string(rdr.cache_hits()) + ", misses=" + std::to_string(rdr.cache_misses()) + ")");
  }

  // 3. Persistent multi-thread pread fallback (allow_uring = false).
  {
    ple_io::PleDirectReader::Options opt;
    opt.num_slots = 64;
    opt.cache_rows = 128;
    opt.allow_uring = false;
    opt.pread_workers = 4;
    ple_io::PleDirectReader rdr(tmp_path.string(), kPleOffset, kPleBytes, kRowBytes, kTotalRows, ple_mmap, opt);
    check(!rdr.is_uring(), "pread fallback active when allow_uring=false (" + std::string(rdr.backend_name()) + ")");
    bool all_exact = true;
    std::uniform_int_distribution<uint32_t> row_dist(0, (uint32_t)kTotalRows - 1);
    std::vector<uint8_t> got(32 * kRowBytes);
    for (int iter = 0; iter < 1000 && all_exact; ++iter) {
      uint32_t rows[32];
      for (int h = 0; h < 32; ++h)
        rows[h] = (h & 1) ? straddle_rows[(size_t)(iter + h) % straddle_rows.size()] : row_dist(rng);
      rdr.issue(rows, 32);
      rdr.collect_raw(got.data());
      for (int h = 0; h < 32; ++h) {
        if (std::memcmp(&got[(size_t)h * kRowBytes], ple_mmap + (size_t)rows[h] * kRowBytes, kRowBytes) != 0)
          all_exact = false;
      }
    }
    check(all_exact, "multi-thread pread fallback: 1,000 x 32-row gathers bit-exact vs mmap");
  }

  // 4. Default mode parsing (opt-in off unless explicitly requested).
  check(ple_io::parse_mode_str(nullptr) == ple_io::Mode::Ram, "default unset ARC_PLE_IO -> Ram (off)");
  check(ple_io::parse_mode_str("0") == ple_io::Mode::Ram, "ARC_PLE_IO=0 -> Ram");
  check(ple_io::parse_mode_str("ram") == ple_io::Mode::Ram, "ARC_PLE_IO=ram -> Ram");
  check(ple_io::parse_mode_str("1") == ple_io::Mode::Direct, "ARC_PLE_IO=1 -> Direct");
  check(ple_io::parse_mode_str("direct") == ple_io::Mode::Direct, "ARC_PLE_IO=direct -> Direct");
  check(ple_io::parse_mode_str("auto") == ple_io::Mode::Auto, "ARC_PLE_IO=auto -> Auto");

  std::printf("test_ple_direct: %d passed, %d failed\n", g_passed, g_failed);
  if (g_failed == 0) std::printf("test_ple_direct: ALL OK\n");
  return g_failed == 0 ? 0 : 1;
}
#endif
