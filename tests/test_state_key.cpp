// What a saved system prompt's file is held to, and its name (src/state_key.h). No GPU, no model.
// Build: .\build.ps1 tests\test_state_key.cpp   Run: .\bin\test_state_key.exe   (ALL OK)
#include "../src/state_key.h"
#include <set>

static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("FAILED: %s\n", what), ++bad;
}

int main() {
  const std::string k = state_build_key("Arc A770|1.2", "libigc.so.2 10 20\n", "IGC_x=1\n", "00aa");
  check(state_is_hex16(k), "the key has 16 digits");
  check(k == state_build_key("Arc A770|1.2", "libigc.so.2 10 20\n", "IGC_x=1\n", "00aa"), "the same parts, one key");
  const std::set<std::string> all = {
      k,
      state_build_key("Arc A770|1.3", "libigc.so.2 10 20\n", "IGC_x=1\n", "00aa"),
      state_build_key("Arc B580|1.2", "libigc.so.2 10 20\n", "IGC_x=1\n", "00aa"),
      state_build_key("Arc A770|1.2", "libigc.so.2 10 21\n", "IGC_x=1\n", "00aa"),
      state_build_key("Arc A770|1.2", "libigc.so.2 10 20\n", "", "00aa"),
      state_build_key("Arc A770|1.2", "libigc.so.2 10 20\n", "IGC_x=1\n", "00ab")};
  check(all.size() == 6, "driver, GPU, compiler, its settings, kernel files: each gives another key");

  const std::string g = "app-0011aabb-", stem = prefix_stem(0x1234abcdull, 4096);
  const std::string other = state_build_key("", "", "", "");
  check(stem == "000000001234abcd-4096", "the prompt's hash and its tokens");
  const std::string mine = prefix_name(g, stem, k);
  check(mine == g + stem + "-" + k + ".arcp", "the name");
  check(!prefix_other_build(mine, g, stem, k), "this build's own file");
  check(prefix_other_build(prefix_name(g, stem, other), g, stem, k), "another build's file");
  check(prefix_other_build(g + stem + ".arcp", g, stem, k), "a file from before the key");
  check(!prefix_other_build(prefix_name(g, prefix_stem(0x1234abcdull, 40960), other), g, stem, k),
        "another prompt whose length starts with the same digits");
  check(!prefix_other_build(prefix_name(g, stem, other), "", stem, k), "another folder's file");
  check(!prefix_other_build(mine + ".123.tmp", g, stem, other), "a file still being written");
  check(!prefix_other_build("", g, stem, k), "no name");

  check(prefix_plain(prefix_name("", stem, k)) && prefix_plain(stem + ".arcp"), "no folder: both forms");
  check(!prefix_plain(mine) && !prefix_plain(g + stem + ".arcp"), "a folder's file is not without one");
  check(!prefix_plain(stem + "-12.arcp") && !prefix_plain(stem + "x.arcp") && !prefix_plain("000000001234abcd-.arcp") &&
            !prefix_plain(stem + ".arcs") && !prefix_plain(""),
        "other names");
  if (bad) printf("%d FAILED\n", bad);
  else printf("ALL OK\n");
  return bad != 0;
}
