// What a file of the kernel cache was made from, written behind its binary and checked when it is read (zero/clrt.h).
// Before 2026-12-27 a file was only found by its name, 64 bits of a hash of source, options, GPU and driver: a damaged
// file that still loaded, another compiler under the same driver version (on Linux Intel's compiler, IGC, is a package
// of its own) or a compiler setting of an earlier run went unnoticed.
//  - KcacheKey: the source's hash and length, the build options, the GPU and driver, the settings the compiler reads
//    (kcache_env), the compiler itself (kcache_compiler).
//  - kcache_seal: the binary, then the key as text, then KcacheTail: lengths and checksums. Behind it, not before:
//    the file is still an ELF file to ocloc and readelf.
//  - kcache_unseal: whether a file is whole and of this key. One that is not is compiled again, never an error.
#pragma once
#include "platform.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>
#ifndef _WIN32
#include <link.h>  // (dl_iterate_phdr)
#endif

// 64 bits over n bytes, eight at a time in four lanes. Every step is one to one in the word it takes, so a change
// inside one word always changes the result
inline uint64_t kcache_sum(const void* p, size_t n) {
  const auto mix = [](uint64_t h, uint64_t w) {
    h = (h ^ w) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
  };
  const unsigned char* b = (const unsigned char*)p;
  uint64_t h[4] = {1, 2, 3, 4}, w[4];
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    memcpy(w, b + i, 32);
    for (int k = 0; k < 4; ++k) h[k] = mix(h[k], w[k]);
  }
  uint64_t s = n;
  for (int k = 0; k < 4; ++k) s = mix(s, h[k]);
  for (; i < n; i += 8) {
    uint64_t t = 0;
    memcpy(&t, b + i, std::min<size_t>(8, n - i));
    s = mix(s, t);
  }
  return s;
}

struct KcacheKey {
  uint64_t src_sum = 0, src_len = 0;
  std::string opts, device, env, compiler;  // (device: its name and the driver's version)
  void source(const std::string& src) { src_sum = kcache_sum(src.data(), src.size()), src_len = src.size(); }
  std::string text() const {
    std::string s = "inferzero kernel 1\n";
    const auto add = [&](const char* name, const std::string& v) {  // (its length too: no value runs into the next)
      s += std::string(name) + " " + std::to_string(v.size()) + " " + v + "\n";
    };
    add("source", std::to_string(src_sum) + " " + std::to_string(src_len));
    add("options", opts), add("device", device), add("settings", env), add("compiler", compiler);
    return s;
  }
};

struct KcacheTail {
  uint64_t bin_len, bin_sum, key_len, key_sum;
  char magic[8];
};
static constexpr char kKcacheMagic[8] = {'I', 'Z', 'K', 'C', 'A', 'C', 'H', '1'};

inline void kcache_seal(std::vector<uint8_t>& bin, const KcacheKey& key) {
  const std::string k = key.text();
  KcacheTail t{bin.size(), kcache_sum(bin.data(), bin.size()), k.size(), kcache_sum(k.data(), k.size()), {}};
  memcpy(t.magic, kKcacheMagic, sizeof t.magic);
  bin.insert(bin.end(), k.begin(), k.end());
  const uint8_t* b = (const uint8_t*)&t;
  bin.insert(bin.end(), b, b + sizeof t);
}

// Ok: `file` is the binary alone now. Other: whole, but made from something else. Damaged: cut short, changed, or
// never sealed
enum class KcacheFile { Ok, Other, Damaged };
inline KcacheFile kcache_unseal(std::vector<uint8_t>& file, const KcacheKey& key) {
  KcacheTail t;
  if (file.size() < sizeof t) return KcacheFile::Damaged;
  const size_t body = file.size() - sizeof t;
  memcpy(&t, file.data() + body, sizeof t);
  if (memcmp(t.magic, kKcacheMagic, sizeof t.magic) != 0 || t.key_len > body || t.bin_len != body - t.key_len ||
      t.bin_len == 0 || kcache_sum(file.data() + t.bin_len, (size_t)t.key_len) != t.key_sum ||
      kcache_sum(file.data(), (size_t)t.bin_len) != t.bin_sum)
    return KcacheFile::Damaged;
  const std::string k = key.text();
  if (k.size() != t.key_len || memcmp(k.data(), file.data() + t.bin_len, k.size()) != 0) return KcacheFile::Other;
  file.resize((size_t)t.bin_len);
  return KcacheFile::Ok;
}

inline std::vector<uint8_t> kcache_read(const std::filesystem::path& path) {
  std::vector<uint8_t> v;
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return v;
  const std::streamoff n = f.tellg();
  if (n <= 0) return v;
  v.resize((size_t)n);
  f.seekg(0);
  if (!f.read((char*)v.data(), n)) v.clear();
  return v;
}

// The settings of the environment that reach Intel's compiler, sorted, a line each; empty: none is set, as nearly
// always. IGC_*: the compiler reads them itself. The others are the driver's that change what it asks the compiler for
// (compute-runtime, December 2026: Program::getInternalOptions, Program::build, CompilerInterface): two it always
// reads, and its debug keys, read only with NEOReadDebugKeys=1. Settings from Windows' registry are not seen here
inline std::string kcache_env(const char* const* env) {
  static const char* const always[] = {"NEO_FP64_EMULATION", "ONEAPI_PVC_SEND_WAR_WA"};
  static const char* const debug[] = {
      "InjectInternalBuildOptions", "InjectApiBuildOptions", "ForceLargeGrfCompilationMode",
      "DisableStatelessToStatefulOptimization", "EnableStatelessToStatefulBufferOffsetOpt",
      "EnableDivergentBarrierHandling", "UseIgcAsFcl", "ForceCompilerUsePlatform"};
  std::vector<std::string> out, keys;
  bool debug_on = false;
  for (; env && *env; ++env) {
    const std::string kv = *env;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || eq == 0) continue;
    const std::string name = kv.substr(0, eq);
    if (name == "NEOReadDebugKeys") debug_on = atoi(kv.c_str() + eq + 1) != 0;
    if (name.rfind("IGC_", 0) == 0) out.push_back(kv);
    for (const char* n : always)
      if (name == n) out.push_back(kv);
    std::string bare = name;
    for (const char* p : {"NEO_OCL_", "NEO_"})
      if (bare.rfind(p, 0) == 0) { bare = bare.substr(strlen(p)); break; }
    for (const char* n : debug)
      if (bare == n) keys.push_back(kv);
  }
  if (debug_on) out.insert(out.end(), keys.begin(), keys.end());
  std::sort(out.begin(), out.end());
  std::string s;
  for (const std::string& kv : out) s += kv + "\n";
  return s;
}

// a file as the driver's own cache knows its compiler: its size and its time; empty where there is none
inline std::string kcache_file_id(const std::filesystem::path& p) {
  std::error_code e1, e2;
  const uintmax_t n = std::filesystem::file_size(p, e1);
  const auto t = std::filesystem::last_write_time(p, e2);
  if (e1 || e2) return {};
  return p.filename().string() + " " + std::to_string(n) + " " + std::to_string(t.time_since_epoch().count());
}

// "/libigc.so.N" at the end of a path
inline bool kcache_is_igc(const std::string& path) {
  const std::string name = "/libigc.so.";
  const size_t at = path.rfind(name);
  return at != std::string::npos && at + name.size() < path.size() &&
         path.find_first_not_of("0123456789", at + name.size()) == std::string::npos;
}

// Which compiler the driver has. Windows: empty, its files (igc64.dll and others) are part of the driver's package, so
// the driver's version, in KcacheKey::device, covers them. Linux: the OpenCL driver's library as loaded, and every
// libigc.so.N where the loader looks (LD_LIBRARY_PATH, ld.so.cache, beside the driver, the usual folders). All of them,
// as which one is taken is the loader's choice; none is loaded for this: with other flags than the driver's own, its
// symbols could bind differently. Called once the OpenCL driver is loaded. Nothing found: empty, and nothing fails
inline std::string kcache_compiler() {
#ifdef _WIN32
  return {};
#else
  namespace fs = std::filesystem;
  try {
    std::set<std::string> dirs = {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/lib",
                                  "/usr/local/lib64"};
    std::set<std::string> files;  // (their real paths: one library under two names counts once)
    const auto add = [&](const std::string& p) {
      std::error_code ec;
      const fs::path r = fs::canonical(p, ec);
      if (!ec) files.insert(r.string());
    };
    std::vector<std::string> drivers;
    dl_iterate_phdr([](dl_phdr_info* i, size_t, void* v) {
      if (i->dlpi_name && strstr(i->dlpi_name, "libigdrcl")) ((std::vector<std::string>*)v)->push_back(i->dlpi_name);
      return 0;
    }, &drivers);
    for (const std::string& d : drivers) {
      add(d);
      const fs::path dir = fs::path(d).parent_path();
      dirs.insert(dir.string()), dirs.insert(dir.parent_path().string());
    }
    if (const char* e = getenv("LD_LIBRARY_PATH")) {
      std::string s = e;
      for (size_t a = 0; a <= s.size();) {
        const size_t b = std::min(s.find(':', a), s.size());
        if (b > a) dirs.insert(s.substr(a, b - a));
        a = b + 1;
      }
    }
    for (const std::string& d : dirs)
      for (int n = 1; n <= 9; ++n) add(d + "/libigc.so." + std::to_string(n));
    const std::vector<uint8_t> c = kcache_read("/etc/ld.so.cache");  // (its paths are strings, each ended by a 0)
    for (size_t a = 0; a < c.size();) {
      const size_t b = std::find(c.begin() + a, c.end(), 0) - c.begin();
      if (b - a > 12) {
        const std::string s(c.begin() + a, c.begin() + b);
        const size_t slash = s.find('/');
        if (slash != std::string::npos && kcache_is_igc(s)) add(s.substr(slash));
      }
      a = b + 1;
    }
    std::string s;
    for (const std::string& f : files)
      if (const std::string id = kcache_file_id(f); !id.empty()) s += id + "\n";
    return s;
  } catch (const std::exception&) {
    return {};
  }
#endif
}
