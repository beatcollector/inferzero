// The sum that tells whether a program and its kernel files belong together (src/kernels_sum.h, #125). No GPU.
// Build: .\build.ps1 tests\test_kernels_sum.cpp   Run from the project folder: .\bin\test_kernels_sum.exe   (ALL OK)
// It also holds the sum its build script took of zero/kernels against the one the program takes, and times it.
#include "../src/kernels_sum.h"
#include <chrono>
#include <cstdio>

namespace fs = std::filesystem;
static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("FAILED: %s\n", what), ++bad;
}
static void put(const fs::path& p, const std::string& s) {
  fs::create_directories(p.parent_path());
  std::ofstream(p, std::ios::binary) << s;
}

int main() {
  check(kernels_sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path dir = fs::temp_directory_path() / ("iz_kernels_sum_" + std::to_string(tick));
  const auto fill = [&](const char* name, const std::string& eol) {
    const fs::path d = dir / name;
    put(d / "a.cl", "kernel void a() {" + eol + "}" + eol);
    put(d / "b.cl", "// b" + eol);
    put(d / "sub" / "t.h.cl", "#define T 1" + eol);
    return d;
  };
  const fs::path lf = fill("lf", "\n"), crlf = fill("crlf", "\r\n");
  const std::string s = kernels_sum(lf);
  check(s.size() == 16, "16 digits");
  check(kernels_sum(crlf) == s, "CRLF and LF give the same sum");
  put(lf / "notes.txt", "x");
  check(kernels_sum(lf) == s, "a file that is no kernel file does not count");

  const auto differs = [&](const char* what, auto change) {
    const fs::path d = fill("other", "\n");
    check(kernels_sum(d) == s, "the copy before its change");
    change(d);
    const std::string t = kernels_sum(d);
    check(t.size() == 16 && t != s, what);
    fs::remove_all(d);
  };
  differs("one byte changed", [](const fs::path& d) { put(d / "b.cl", "// c\n"); });
  differs("one byte changed in a folder below", [](const fs::path& d) { put(d / "sub" / "t.h.cl", "#define T 2\n"); });
  differs("a file missing", [](const fs::path& d) { fs::remove(d / "b.cl"); });
  differs("a file more", [](const fs::path& d) { put(d / "c.cl", ""); });
  differs("a file renamed", [](const fs::path& d) { fs::rename(d / "b.cl", d / "b2.cl"); });
  differs("a file moved", [](const fs::path& d) { fs::rename(d / "b.cl", d / "sub" / "b.cl"); });
  differs("two files' contents swapped", [](const fs::path& d) {
    fs::rename(d / "a.cl", d / "x"), fs::rename(d / "b.cl", d / "a.cl"), fs::rename(d / "x", d / "b.cl");
  });
  fs::create_directories(dir / "empty");
  check(kernels_sum(dir / "empty").empty() && kernels_sum(dir / "none").empty(), "no kernel files: no sum");
  fs::remove_all(dir);

  check(kernels_warning("1", "1", "D").empty(), "equal: no warning");
  check(kernels_warning("", "1", "D").empty(), "built without the sum: no warning");
  check(kernels_warning("1", "", "D").empty(), "no folder read: no warning (the load says it)");
  check(kernels_warning("1", "2", "DIR").find("DIR") != std::string::npos, "not equal: a warning with the folder");

  const auto t0 = std::chrono::steady_clock::now();
  const std::string here = kernels_sum("zero/kernels");
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (here.empty()) printf("zero/kernels not here: not compared\n");
  else if (kernels_built().empty()) printf("built without the sum: not compared\n");
  else check(here == kernels_built(), "the build script's sum of zero/kernels is the program's");
  printf("zero/kernels %s, built with %s, %.1f ms\n", here.c_str(), kernels_built().c_str(), ms);
  if (bad) printf("%d FAILED\n", bad);
  else printf("ALL OK\n");
  return bad != 0;
}
