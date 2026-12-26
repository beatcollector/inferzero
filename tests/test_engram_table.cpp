// DeepSeek-V4.1's Engram table in a GGUF of its own beside the model (GgufFile::find_table): found by its content,
// refused with one line that names the file to download when none or several fit. CPU only, on files it writes itself.
#include "../src/gguf.h"
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
template <typename T> static void put(std::string& s, T v) { s.append((const char*)&v, sizeof v); }
static void put_str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }

struct Out {
  std::string kv, ti, data;
  uint64_t nk = 0, nt = 0;
  void u32(const char* k, uint32_t v) { ++nk, put_str(kv, k), put<uint32_t>(kv, 4), put(kv, v); }
  void str(const char* k, const std::string& v) { ++nk, put_str(kv, k), put<uint32_t>(kv, 8), put_str(kv, v); }
  void ints(const char* k, std::initializer_list<int32_t> v) {
    ++nk, put_str(kv, k), put<uint32_t>(kv, 9), put<uint32_t>(kv, 5), put<uint64_t>(kv, v.size());
    for (int32_t x : v) put(kv, x);
  }
  void tensor(const char* n, uint64_t cols, uint64_t rows, float first) {
    ++nt, put_str(ti, n), put<uint32_t>(ti, 2), put(ti, cols), put(ti, rows), put<uint32_t>(ti, 0);
    put<uint64_t>(ti, data.size());
    for (uint64_t i = 0; i < cols * rows; ++i) put<float>(data, first + (float)i);
    data.resize((data.size() + 31) / 32 * 32);
  }
  void write(const fs::path& p, size_t cut = 0) {
    std::string s = "GGUF";
    put<uint32_t>(s, 3), put(s, nt), put(s, nk);
    s += kv + ti;
    s.resize((s.size() + 31) / 32 * 32);
    s += data;
    s.resize(s.size() - cut);
    std::ofstream(p, std::ios::binary) << s;
  }
};

// (hash columns of 5 and 7 rows, 8 values a row: a table of 12 rows)
static void model(const fs::path& p, bool whole, const char* base = "M-V2", uint32_t others = 1) {
  Out o;
  o.str("general.architecture", "deepseek41"), o.str("general.basename", base);
  o.ints("deepseek41.ple.head_offsets", {0, 5}), o.ints("deepseek41.ple.head_vocab_sizes", {5, 7});
  o.u32("deepseek41.embedding_length_per_layer_input", 8), o.u32("split.tensors.count", others);
  o.tensor("output_norm.weight", 8, 1, 1.0f);
  if (whole) o.tensor(GgufFile::kTable, 8, 12, 500.0f);
  o.write(p);
}
static void table(const fs::path& p, const char* name, uint64_t cols, uint64_t rows, uint32_t all, float first,
                  size_t cut = 0) {
  Out o;
  o.str("general.name", name), o.u32("split.no", 5), o.u32("split.count", 6), o.u32("split.tensors.count", all);
  o.tensor(GgufFile::kTable, cols, rows, first);
  o.write(p, cut);
}

static int g_bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("  FAILED: %s\n", what), ++g_bad;
}
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

int main() try {
  const fs::path dir = fs::temp_directory_path() / "inferzero-engram-table";
  fs::remove_all(dir), fs::create_directories(dir);
  const std::string m = (dir / "M-V2-IQ2_XXS.gguf").string();
  const fs::path t1 = dir / "M-V2-Engram-IQ4_NL.gguf", t2 = dir / "M-V1-Engram-IQ4_NL.gguf";
  model(m, false);
  {
    const GgufFile g(m);
    check(!g.find(GgufFile::kTable) && has(g.table_missing, "M-V2-Engram-*.gguf"),
          "none: the file to download is named");
    std::string e;
    try { g.get(GgufFile::kTable); } catch (const std::exception& x) { e = x.what(); }
    check(e == g.table_missing, "none: get() gives the same line");
  }
  table(t1, "M-V2 Engram tables", 8, 12, 2, 100.0f);
  {
    const GgufFile g(m);
    const GgufTensor& t = g.get(GgufFile::kTable);
    std::string file;
    uint64_t off = 0;
    check(g.table_missing.empty() && g.table_doubt.empty() && fs::equivalent(g.table_path(), t1), "one: found");
    check(((const float*)t.data)[95] == 195.0f && t.dims[1] == 12, "one: its rows");
    check(g.maps(t.data, t.nbytes) && g.locate(t.data, t.nbytes, file, off) && fs::equivalent(file, t1),
          "one: the file and offset of its rows");
    check(g.part_paths().empty() && g.tensors.size() == 2, "one: listed once, no part of the model");
  }
  check(GgufFile::is_table(t1.string()) && !GgufFile::is_table(m), "a table is no model, a model is no table");
  {
    const std::string w = (dir / "M-V2-Engram-Q2_K.gguf").string();  // (a whole model with Engram in its name)
    model(w, true);
    {
      const GgufFile g(w), h(m);
      check(g.table_path().empty() && ((const float*)g.get(GgufFile::kTable).data)[0] == 500.0f,
            "a whole model keeps its own");
      check(!GgufFile::is_table(w) && fs::equivalent(h.table_path(), t1), "a whole model is not taken for a table");
    }
    model(w, false);  // (and one without its table, which must not look into itself for ever)
    check(!GgufFile(w).table_path().empty(), "a model with Engram in its name finds the table");
    fs::remove(w);
  }
  table(t2, "M-V1 Engram tables", 8, 12, 2, 300.0f);
  check(fs::equivalent(GgufFile(m).table_path(), t1), "two versions: the one that names the model");
  {
    const std::string o = (dir / "other.gguf").string();
    model(o, false, "N");
    const GgufFile g(o);
    check(g.table_path().empty() && has(g.table_missing, "several") && has(g.table_missing, "M-V1-Engram-IQ4_NL.gguf"),
          "several: refused, all named");
    fs::remove(t2);
    check(has(GgufFile(o).table_doubt, "M-V2 Engram tables"), "one of another name: taken, and said");
  }
  table(t1, "M-V2 Engram tables", 8, 11, 2, 0.0f);
  check(has(GgufFile(m).table_missing, "another shape"), "too few rows");
  table(t1, "M-V2 Engram tables", 8, 12, 9, 0.0f);
  check(has(GgufFile(m).table_missing, "a model of 8 tensors, this one has 1"), "another model's count");
  table(t1, "M-V2 Engram tables", 8, 12, 2, 0.0f, 64);
  check(has(GgufFile(m).table_missing, "not downloaded whole"), "a file cut short");
  fs::remove_all(dir);
  puts(g_bad ? "test_engram_table: FAILED" : "test_engram_table: ALL OK");
  return g_bad ? 1 : 0;
} catch (const std::exception& e) {
  printf("test_engram_table: FAILED: %s\n", e.what());
  return 1;
}
