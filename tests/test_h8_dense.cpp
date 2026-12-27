// The rule for the dense products of MoE models in H8 (zero/gemm/h8_dense.h): which models and modes take it, and the
// shapes at the rule's edges. No GPU needed.
//   ./build.sh test_h8_dense && bin/test_h8_dense   (ALL OK)
#include "../zero/gemm/h8_dense.h"
#include <cstdio>

using namespace gemm;

int main() {
  int fails = 0, cases = 0;
  auto check = [&](bool ok, const char* what) {
    ++cases;
    if (!ok) ++fails, printf("FAIL %s\n", what);
  };
  // (model; taken in one pass, in two passes, in two passes with two planes)
  const struct { const char* name; H8DenseModel m; bool one, two, planes; } models[] = {
      {"a dense model", {}, false, false, false},
      {"Qwen3.6 35B-A3B, NemoChonk", {true}, true, false, true},
      {"Qwen4 / Flash Next", {true, true}, true, false, true},
      {"Inkling 2", {true, false, true}, true, false, true},
      {"DeepSeek-V4.1", {true, false, false, true}, false, false, false},
      {"Gemma 4, dense", {false, false, false, false, true, true}, true, false, true},
      {"Gemma 4 26B", {true, false, false, false, true, true}, true, false, true},
      {"a MoE model H8 is refused for", {true, false, false, false, false}, false, false, false},
  };
  for (const auto& t : models) {
    check(!h8_dense_refused(t.m, false, false) == t.one, t.name);
    check(!h8_dense_refused(t.m, true, false) == t.two, t.name);
    check(!h8_dense_refused(t.m, true, true) == t.planes, t.name);
  }
  for (int role = -1; role < 20; ++role) check(h8_dense_shape(role, 4096, 2048) == (role >= 0 && role <= 6), "role");
  for (int role = -1; role < 20; ++role)
    check(h8_dense_shape(role, 4096, 1536, true) == (role >= 0 && role <= 9), "Gemma 4's role");
  check(!h8_dense_shape(0, 1024, 1535, true), "Gemma 4, shorter rows");
  check(h8_dense_shape(0, 1024, 2048), "1,024 x 2,048");
  check(!h8_dense_shape(0, 1023, 2048), "fewer columns");
  check(!h8_dense_shape(0, 1024, 2047), "shorter rows");
  printf("test_h8_dense: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails ? 1 : 0;
}
