// What the engine does when a kernel module has no kernel of the name asked for (src/kcache.h kernel_gone), the cache
// file it sets aside, and the seal behind every cached binary (src/kcache_seal.h). No GPU.
// Build: .\build.ps1 tests\test_kcache.cpp   Run: .\bin\test_kcache.exe   (prints ALL OK)
// test_kcache --time DIR: how long the .bin files of DIR take to read and to check, nothing written
#include "../src/kcache.h"
#include "../src/kcache_seal.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("FAILED: %s\n", what), ++bad;
}
static std::string text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static void put(const fs::path& p, const char* s) { std::ofstream(p, std::ios::binary) << s; }

static KcacheKey key_of() {
  KcacheKey k;
  k.source("__kernel void gemv() {}");
  k.opts = "-cl-std=CL3.0 -DN=4", k.device = "Intel(R) Arc(TM) A770 Graphics|26.44.40734.8";
  k.env = "IGC_EnableX=1\n", k.compiler = "libigc.so.2.42.6 105164152 17925\n";
  return k;
}
static void seals() {
  std::vector<uint8_t> bin(100003);  // (no whole number of the sum's steps)
  for (size_t i = 0; i < bin.size(); ++i) bin[i] = (uint8_t)(i * 7 + i / 251);
  const KcacheKey key = key_of();
  std::vector<uint8_t> sealed = bin;
  kcache_seal(sealed, key);
  const auto open = [&](std::vector<uint8_t> f, const KcacheKey& k) { return kcache_unseal(f, k); };
  std::vector<uint8_t> f = sealed;
  check(kcache_unseal(f, key) == KcacheFile::Ok && f == bin, "a matching file: the binary back, byte for byte");
  check(std::equal(bin.begin(), bin.end(), sealed.begin()), "the binary is in front, as it was");

  const auto other = [&](const char* what, auto change) {
    KcacheKey k = key_of();
    change(k);
    check(open(sealed, k) == KcacheFile::Other, what);
  };
  other("another source", [](KcacheKey& k) { k.source("__kernel void gemv() { }"); });
  other("another source hash", [](KcacheKey& k) { ++k.src_sum; });
  other("another source length", [](KcacheKey& k) { ++k.src_len; });
  other("other options", [](KcacheKey& k) { k.opts += " "; });
  other("another GPU", [](KcacheKey& k) { k.device = "Intel(R) Arc(TM) A750 Graphics|26.44.40734.8"; });
  other("another driver version", [](KcacheKey& k) { k.device.back() = '9'; });
  other("another setting", [](KcacheKey& k) { k.env = "IGC_EnableX=0\n"; });
  other("no setting", [](KcacheKey& k) { k.env.clear(); });
  other("another compiler", [](KcacheKey& k) { k.compiler = "libigc.so.2.42.7 105164152 17926\n"; });
  other("no compiler found", [](KcacheKey& k) { k.compiler.clear(); });
  other("a value moved to the next field", [](KcacheKey& k) { k.compiler = k.env + k.compiler, k.env.clear(); });

  bool all = true;
  for (size_t n = 0; n < sealed.size(); n += n < 200 || n + 700 > sealed.size() ? 1 : 997)
    all &= open(std::vector<uint8_t>(sealed.begin(), sealed.begin() + n), key) == KcacheFile::Damaged;
  check(all, "a file cut short, at any place");
  all = true;
  for (size_t n = 0; n < sealed.size(); n += n < 200 || n + 700 > sealed.size() ? 1 : 997) {
    f = sealed;
    f[n] ^= 1 << (n % 8);
    all &= kcache_unseal(f, key) == KcacheFile::Damaged;
  }
  check(all, "a flipped bit, at any place");
  f = sealed;
  f.push_back(0);
  check(open(f, key) == KcacheFile::Damaged, "a byte too many");
  check(open(bin, key) == KcacheFile::Damaged, "an old file, without a seal");
  check(open({}, key) == KcacheFile::Damaged, "an empty file");
  std::vector<uint8_t> none;
  kcache_seal(none, key);
  check(open(none, key) == KcacheFile::Damaged, "a seal without a binary");
}
static void settings() {
  const char* none[] = {"PATH=/bin", "NEO_CACHE_PERSISTENT=0", "ARC_IGC_X=1", "XIGC_A=1", "UseIgcAsFcl=1", nullptr};
  check(kcache_env(none).empty() && kcache_env(nullptr).empty(), "nothing that reaches the compiler");
  const char* a[] = {"IGC_B=2", "PATH=/bin", "NEO_FP64_EMULATION=1", "IGC_A=1", nullptr};
  const char* b[] = {"IGC_A=1", "IGC_B=2", "NEO_FP64_EMULATION=1", "HOME=/x", nullptr};
  check(kcache_env(a) == "IGC_A=1\nIGC_B=2\nNEO_FP64_EMULATION=1\n" && kcache_env(a) == kcache_env(b), "sorted");
  const char* d[] = {"NEO_UseIgcAsFcl=1", "NEOReadDebugKeys=1", "InjectInternalBuildOptions=-x", nullptr};
  check(kcache_env(d) == "InjectInternalBuildOptions=-x\nNEO_UseIgcAsFcl=1\n", "the driver's debug keys, once on");
  check(kcache_is_igc("/usr/lib/libigc.so.2") && !kcache_is_igc("/usr/lib/libigc-clang.so.23") &&
            !kcache_is_igc("/usr/lib/libigc.so.") && !kcache_is_igc("/usr/lib/libigc.so.2.42"),
        "the compiler's library by its name");
  check(kcache_compiler() == kcache_compiler(), "the compiler: the same each time");
}
static int timed(const char* dir) {
  using C = std::chrono::steady_clock;
  const auto ms = [](C::time_point t) { return std::chrono::duration<double, std::milli>(C::now() - t).count(); };
  double rd = 0, un = 0, bytes = 0;
  int n = 0;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (e.path().extension() != ".bin") continue;
    auto t = C::now();
    std::vector<uint8_t> f = kcache_read(e.path());
    rd += ms(t);
    bytes += (double)f.size(), ++n;
    kcache_seal(f, key_of());
    t = C::now();
    check(kcache_unseal(f, key_of()) == KcacheFile::Ok, "a file sealed and opened");
    un += ms(t);
  }
  const auto t = C::now();
  const std::string c = kcache_compiler();
  printf("%d files, %.1f MB: read %.1f ms, checked %.1f ms; the compiler looked up in %.2f ms:\n%s", n, bytes / 1e6, rd,
         un, ms(t), c.empty() ? "(none)\n" : c.c_str());
  return bad;
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--time") return timed(argv[2]);
  seals();
  settings();
  const std::string src =
      "// in place of moe_scan and moe_scatter\n__kernel void moe_route_rows(__global int* a) {}\n"
      "__kernel void moe_route1 (__global int* a) {}\n__kernel void gemv\n(__global int* a) {}\n";
  check(source_has_kernel(src, "moe_route_rows"), "a kernel of the source");
  check(source_has_kernel(src, "moe_route1"), "a space before the bracket");
  check(source_has_kernel(src, "gemv"), "a line end before the bracket");
  check(!source_has_kernel(src, "moe_route"), "the start of a longer name is not it");
  check(!source_has_kernel(src, "route1"), "nor is its end");
  check(!source_has_kernel(src, "moe_scan"), "nor a name in a comment");
  check(!source_has_kernel(src, "") && !source_has_kernel("", "gemv"), "no name, no source");

  check(kernel_gone(src, "gemv", true) == KernelGone::Recompile, "a cached file without its kernel: compiled again");
  check(kernel_gone(src, "gemv", false) == KernelGone::End, "compiled just now: the end, no second try");
  check(kernel_gone(src, "moe_new", true) == KernelGone::OldFiles, "not in the source: older kernel files");
  check(kernel_gone(src, "moe_new", false) == KernelGone::OldFiles, "the same without the cache");

  const fs::path dir = fs::temp_directory_path() / ("inferzero-test-kcache-" + std::to_string(plat::process_id()));
  fs::create_directories(dir);
  const fs::path file = dir / "0123456789abcdef.bin";
  put(file, "first");
  const fs::path aside = kcache_set_aside(file);
  check(aside.filename() == "0123456789abcdef.bin.bad", "its name");
  check(!fs::exists(file) && text(aside) == "first", "moved, its bytes kept");
  put(file, "second");
  check(kcache_set_aside(file) == aside && text(aside) == "second", "the newest one kept");
  check(kcache_set_aside(file).empty(), "a file that is gone");
  std::error_code ec;
  fs::remove_all(dir, ec);
  puts(bad ? "FAILED" : "ALL OK");
  return bad ? 1 : 0;
}
