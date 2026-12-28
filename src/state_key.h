// The names of the saved system prompts' files (tools/server_cache.h) and what they are held to: a prompt's state is a
// result of the kernels that computed it. Until 2026-12-28 a file was found by its tokens alone, so after an update, or
// with another compiler, a chat went on from the numbers of the version before (found on issue #125).
// Plain functions without a GPU or a model: tests/test_state_key.cpp.
#pragma once
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

inline std::string state_hex(uint64_t v) {
  char b[17];
  snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
  return b;
}
// What the results depend on besides the model and the settings, as 16 digits: the GPU with its driver (on Windows the
// driver's version is also the compiler's), the compiler (Linux: kcache_compiler), its settings (kcache_env) and the
// kernel files (kernels_sum). The list of kernels to compile ahead goes by it too (zero/kernel_ahead.h)
inline std::string state_build_key(const std::string& device, const std::string& compiler, const std::string& settings,
                                   const std::string& kernels) {
  uint64_t h = 1469598103934665603ull;
  for (const unsigned char c : device + "\n" + compiler + "\n" + settings + "\n" + kernels)
    h = (h ^ c) * 1099511628211ull;
  return state_hex(h);
}

// "<prompt hash>-<tokens>", then the build's key: "<group><stem>-<key>.arcp". Releases before 2026-12-28 wrote
// "<group><stem>.arcp": those files are left to them, and go by the rule for the oldest (prune_prefix)
inline std::string prefix_stem(uint64_t hash, size_t n) { return state_hex(hash) + "-" + std::to_string(n); }
inline std::string prefix_name(const std::string& group, const std::string& stem, const std::string& key) {
  return group + stem + "-" + key + ".arcp";
}
inline bool state_is_hex16(const std::string& s) {
  if (s.size() != 16) return false;
  for (const unsigned char c : s)
    if (!isxdigit(c)) return false;
  return true;
}
// whether a file holds this prompt from another build: with another key, or from before there was one
inline bool prefix_other_build(const std::string& name, const std::string& group, const std::string& stem,
                               const std::string& key) {
  const std::string head = group + stem, ext = ".arcp";
  if (name.size() < head.size() + ext.size() || name.compare(0, head.size(), head) != 0 ||
      name.compare(name.size() - ext.size(), ext.size(), ext) != 0)
    return false;
  const std::string rest = name.substr(head.size(), name.size() - head.size() - ext.size());
  return rest.empty() || (rest[0] == '-' && state_is_hex16(rest.substr(1)) && rest.substr(1) != key);
}
// a file without a project folder: "<16 digits>-<n>.arcp" or "<16 digits>-<n>-<key>.arcp"
inline bool prefix_plain(const std::string& name) {
  const std::string ext = ".arcp";
  if (name.size() < 18 + ext.size() || name.compare(name.size() - ext.size(), ext.size(), ext) != 0) return false;
  if (!state_is_hex16(name.substr(0, 16)) || name[16] != '-') return false;
  const std::string rest = name.substr(17, name.size() - 17 - ext.size());
  size_t d = 0;
  while (d < rest.size() && isdigit((unsigned char)rest[d])) ++d;
  return d > 0 && (d == rest.size() || (rest[d] == '-' && state_is_hex16(rest.substr(d + 1))));
}
