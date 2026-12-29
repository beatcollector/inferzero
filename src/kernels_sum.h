// Whether the kernel files this program reads are the ones it was built with. They are read at run time, so a program
// copied without its zero/kernels runs with another version's: a kernel that is not there, or wrong answers (#125).
// build.ps1 and build.sh hash the folder (scripts/kernels-sum.ps1, .sh) and define INFERZERO_KERNELS=k<sum>; the start
// hashes what it reads (kernels_sum) and says so where the two differ (Engine::note_kernel_dir). The start goes on.
//  The sum: every *.cl below the folder, by its path with '/', in the order of the bytes: a line "PATH SHA256" each,
//  the file's hash taken without its carriage returns (a Windows checkout and a Linux one agree); then the first 16
//  digits of the SHA-256 of these lines.
#pragma once
#include "pbkdf2.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#define KERNELS_SUM_STR2(x) #x
#define KERNELS_SUM_STR(x) KERNELS_SUM_STR2(x)
#ifdef INFERZERO_KERNELS
// (the packages' check looks for this text in the program: scripts/make-package.ps1, make-package-linux.sh)
inline const char kKernelsBuilt[] = "inferzero-kernels:" KERNELS_SUM_STR(INFERZERO_KERNELS);
#else
inline const char kKernelsBuilt[] = "inferzero-kernels:k";
#endif

// the sum of the folder this program was built with; empty: built another way, not known
inline std::string kernels_built() { return kKernelsBuilt + strlen("inferzero-kernels:k"); }

inline std::string kernels_sha256(const std::string& s) {
  pbkdf2::Sha256 h;
  h.add((const uint8_t*)s.data(), s.size());
  uint8_t d[32];
  h.finish(d);
  std::string hex;
  for (const uint8_t b : d) hex += "0123456789abcdef"[b >> 4], hex += "0123456789abcdef"[b & 15];
  return hex;
}

// the sum of a folder; empty where it holds no kernel file or cannot be read
inline std::string kernels_sum(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  std::vector<std::pair<std::string, fs::path>> files;
  std::error_code ec;
  try {
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
      if (it->path().extension() == ".cl")
        files.emplace_back(it->path().lexically_relative(dir).generic_string(), it->path());
    if (ec || files.empty()) return "";
    std::sort(files.begin(), files.end());
    std::string lines;
    for (const auto& [name, path] : files) {
      std::ifstream f(path, std::ios::binary);
      if (!f) return "";
      std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
      lines += name + " " + kernels_sha256(s) + "\n";
    }
    return kernels_sha256(lines).substr(0, 16);
  } catch (const std::exception&) {  // (a name the narrow string cannot hold)
    return "";
  }
}

// the warning in words; empty where the two are equal or one is not known
inline std::string kernels_warning(const std::string& built, const std::string& here, const std::string& dir) {
  if (built.empty() || here.empty() || built == here) return "";
  return "the kernel files in " + dir + " are not the ones this program was built with (built with " + built +
         ", found " + here + "): it may stop, be slower or answer wrongly. Copy bin and zero/kernels together from the "
         "same release or build, or build again after changing a kernel file.";
}
