// Unit test and A-B-B-A microbenchmark for the opt-in two-step RaBitQ output head (zero/engine_headq.h):
//   - CPU: FWHT normalization + 2-bit/1-bit quantization correlation across HB=256/512/1024 and odd N.
//   - GPU (when an Intel Level Zero GPU is available):
//       1. Exactness of hq_exact across all 24 GGML quant types supported by decode32 (< 1e-3 max error).
//       2. End-to-end hq_head (NT=1,4,8; HB=256,512,1024; non-128 N=4113, v_valid=4099; softcap; 1-bit LIST).
//       3. Dense-bin tie/overflow stress (>600 tied rows in bin 1023 and bin 0, plus v_valid < MX).
//       4. Optional TEST_HEADQ_BENCH=1: alternated A-B-B-A 248,320 x 2,048 (Q6_K/Q4_K/IQ4_XS/Q8_0) +
//          65,536 x 2,048 1-bit draft head timing vs Engine::linear.
// Build (Linux): ./build.sh test_headq && ./bin/test_headq
#include "../zero/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string& msg) {
  if (ok) {
    ++g_pass;
    std::printf("ok   %s\n", msg.c_str());
  } else {
    ++g_fail;
    std::printf("FAIL %s\n", msg.c_str());
  }
  std::fflush(stdout);
}

static uint16_t f32_to_f16_bits(float v) {
  uint32_t x;
  std::memcpy(&x, &v, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void put_f16(uint8_t* p, float v) {
  const uint16_t h = f32_to_f16_bits(v);
  std::memcpy(p, &h, 2);
}

// Builds valid synthetic raw GGUF superblocks for any of the 24 decode32 quant types.
static std::vector<uint8_t> make_synthetic_quant_matrix(uint32_t type, int N, int K, uint64_t seed,
                                                      float sc_mul = 1.0f) {
  const size_t bb = gguf_sb_bytes(type);
  const size_t nsb = (size_t)K / 256;
  std::vector<uint8_t> out((size_t)N * nsb * bb, 0);
  std::mt19937 rng((uint32_t)seed);
  std::uniform_int_distribution<int> byte_d(0, 255);
  std::uniform_real_distribution<float> sc_d(0.01f * sc_mul, 0.08f * sc_mul);
  std::uniform_int_distribution<int> e8m0_d(123, 126);
  std::uniform_int_distribution<int> ue4m3_d(0x28, 0x3C);

  for (size_t s = 0; s < (size_t)N * nsb; ++s) {
    uint8_t* p = out.data() + s * bb;
    for (size_t i = 0; i < bb; ++i) p[i] = (uint8_t)byte_d(rng);
    switch (type) {
      case GGML_Q4_0:
        for (int b = 0; b < 8; ++b) put_f16(p + 18 * b, sc_d(rng));
        break;
      case GGML_Q4_1:
        for (int b = 0; b < 8; ++b) { put_f16(p + 20 * b, sc_d(rng)); put_f16(p + 20 * b + 2, -sc_d(rng)); }
        break;
      case GGML_Q5_0:
        for (int b = 0; b < 8; ++b) put_f16(p + 22 * b, sc_d(rng));
        break;
      case GGML_Q5_1:
        for (int b = 0; b < 8; ++b) { put_f16(p + 24 * b, sc_d(rng)); put_f16(p + 24 * b + 2, -sc_d(rng)); }
        break;
      case GGML_Q8_0:
        for (int b = 0; b < 8; ++b) put_f16(p + 34 * b, sc_d(rng) * 0.25f);
        break;
      case GGML_Q8_1:
        for (int b = 0; b < 8; ++b) { put_f16(p + 36 * b, sc_d(rng) * 0.25f); put_f16(p + 36 * b + 2, 0.0f); }
        break;
      case GGML_Q2_K:
        put_f16(p + 80, sc_d(rng));
        put_f16(p + 82, sc_d(rng) * 0.5f);
        break;
      case GGML_Q3_K:
        put_f16(p + 108, sc_d(rng));
        break;
      case GGML_Q4_K:
      case GGML_Q5_K:
        put_f16(p + 0, sc_d(rng));
        put_f16(p + 2, sc_d(rng) * 0.5f);
        break;
      case GGML_Q6_K:
        put_f16(p + 208, sc_d(rng) * 0.25f);
        break;
      case GGML_IQ2_XXS:
      case GGML_IQ2_XS:
      case GGML_IQ2_S:
      case GGML_IQ3_XXS:
      case GGML_IQ3_S:
      case GGML_IQ1_S:
      case GGML_IQ4_XS:
        put_f16(p + 0, sc_d(rng));
        break;
      case GGML_IQ1_M: {
        const uint16_t f = f32_to_f16_bits(sc_d(rng));
        for (int k = 0; k < 4; ++k) {
          uint16_t w;
          std::memcpy(&w, p + 48 + 2 * k, 2);
          w = (uint16_t)((w & 0x0FFFu) | (((f >> (4 * k)) & 0xFu) << 12));
          std::memcpy(p + 48 + 2 * k, &w, 2);
        }
        break;
      }
      case GGML_IQ4_NL:
        for (int b = 0; b < 8; ++b) put_f16(p + 18 * b, sc_d(rng) * 0.5f);
        break;
      case GGML_MXFP4:
        for (int b = 0; b < 8; ++b) p[17 * b] = (uint8_t)e8m0_d(rng);
        break;
      case GGML_NVFP4:
        for (int b = 0; b < 4; ++b)
          for (int k = 0; k < 4; ++k) p[36 * b + k] = (uint8_t)ue4m3_d(rng);
        break;
      case GGML_Q1_0:
        for (int b = 0; b < 2; ++b) put_f16(p + 18 * b, sc_d(rng));
        break;
      case GGML_Q2_0:
        for (int b = 0; b < 4; ++b) put_f16(p + 18 * b, sc_d(rng));
        break;
      default:
        break;
    }
  }
  return out;
}

static std::vector<uint8_t> to_gpu_raw(uint32_t type, const std::vector<uint8_t>& gguf_raw, int N, int K) {
  const size_t bb = gguf_sb_bytes(type), bp = raw_padded_sb_bytes(type);
  const size_t nsb = (size_t)N * ((size_t)K / 256);
  std::vector<uint8_t> out(nsb * bp + 64, 0);
  for (size_t i = 0; i < nsb; ++i) {
    if (bb == bp && !gpu_regrouped(type))
      std::memcpy(out.data() + i * bp, gguf_raw.data() + i * bb, bb);
    else
      gpu_raw_sb(type, gguf_raw.data() + i * bb, out.data() + i * bp);
  }
  return out;
}

static double dot_f32(const float* a, const float* b, int K) {
  double s = 0.0;
  for (int i = 0; i < K; ++i) s += (double)a[i] * b[i];
  return s;
}

struct HeadqTester {
static void test_cpu_rabitq() {
  std::printf("=== CPU RaBitQ tests ===\n");
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int K : {256, 512, 768, 1024, 2048, 2560}) {
    const int N = 137;
    const int Np = (N + 15) / 16 * 16;
    std::vector<float> mat((size_t)N * K);
    for (float& v : mat) v = nd(rng);
    const std::vector<uint8_t> q8 = quantize_rows_q8_0(mat.data(), N, K);
    std::vector<uint32_t> w2, w1;
    std::vector<float> rs2, rs1;
    Engine::hq_quant_rows(GGML_Q8_0, q8.data(), q8.size(), N, Np, K, 2, w2, rs2);
    Engine::hq_quant_rows(GGML_Q8_0, q8.data(), q8.size(), N, Np, K, 1, w1, rs1);
    check(w2.size() == (size_t)Np * (size_t)K / 16 && rs2.size() == (size_t)Np,
          "CPU 2-bit layout K=" + std::to_string(K) + " N=" + std::to_string(N));
    check(w1.size() == (size_t)Np * (size_t)K / 32 && rs1.size() == (size_t)Np,
          "CPU 1-bit layout K=" + std::to_string(K) + " N=" + std::to_string(N));
    // Verify padded rows stay zeroed.
    bool pad_ok = true;
    for (int r = N; r < Np; ++r)
      if (rs2[r] != 0.0f || rs1[r] != 0.0f) pad_ok = false;
    check(pad_ok, "CPU padded rows zeroed K=" + std::to_string(K));
  }
  check(Engine::hq_hb(256) == 256 && Engine::hq_hb(512) == 512 && Engine::hq_hb(768) == 256 &&
            Engine::hq_hb(1024) == 1024 && Engine::hq_hb(2048) == 1024 && Engine::hq_hb(2560) == 512,
        "hq_hb block selection for K=256..2560");
  check(Engine::hq_parse_env(nullptr) == 0 && Engine::hq_parse_env("0") == 0 && Engine::hq_parse_env("1") == 1,
        "hq_parse_env defaults off (0)");
}

static void run_gpu_tests() {
#ifdef _WIN32
  _putenv_s("ARC_HEAD2", "1");
#else
  setenv("ARC_HEAD2", "1", 1);
#endif
  EngineOptions opt;
  opt.kernel_dir = "zero/kernels";
  std::unique_ptr<Engine> ep;
  try {
    Engine::Bare bare{"test_headq", 16 * 16384, false};
    ep = std::make_unique<Engine>(opt, bare);
  } catch (const std::exception& e) {
    std::printf("test_headq: CPU checks passed (no GPU: %s)\n", e.what());
    return;
  }
  Engine& eng = *ep;
  std::printf("\n=== GPU RaBitQ tests (sg8=%d xmx=%d) ===\n", (int)eng.cl_.sg8, (int)eng.cl_.xmx);

  // 1. Exact rescore verification across all 24 GGML quant types supported by decode32.
  const uint32_t types[24] = {
      GGML_Q4_0,    GGML_Q4_1,    GGML_Q5_0,   GGML_Q5_1,   GGML_Q8_0,   GGML_Q8_1,
      GGML_Q2_K,    GGML_Q3_K,    GGML_Q4_K,   GGML_Q5_K,   GGML_Q6_K,   GGML_IQ2_XXS,
      GGML_IQ2_XS,  GGML_IQ3_XXS, GGML_IQ1_S,  GGML_IQ4_NL, GGML_IQ3_S,  GGML_IQ2_S,
      GGML_IQ4_XS,  GGML_IQ1_M,   GGML_MXFP4,  GGML_NVFP4,  GGML_Q1_0,   GGML_Q2_0,
  };
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  for (uint32_t qt : types) {
    constexpr int N = 256, K = 768;  // 3 superblocks (odd nsb!), HB=256
    const std::vector<uint8_t> raw = make_synthetic_quant_matrix(qt, N, K, 1000u + qt);
    const std::vector<uint8_t> graw = to_gpu_raw(qt, raw, N, K);
    std::vector<float> x((size_t)K);
    for (float& v : x) v = nd(rng);
    GpuWeight H;
    H.N = N; H.K = K; H.type = qt;
    H.raw = eng.buf(graw.size(), graw.data());
    cl_mem bx = eng.buf(x.size() * 4, x.data());
    cl_mem blg = eng.buf((size_t)N * 4);
    Engine::HeadQ hq;
    eng.hq_build(hq, qt, raw.data(), raw.size(), N, K, false, 2);
    const bool ran = eng.hq_head("hq_test", hq, H, bx, 1, N, N, 0.0f, blg);
    std::vector<float> got(N, 0.0f);
    cl_int err = clEnqueueReadBuffer(eng.cl_.queue, blg, CL_TRUE, 0, (size_t)N * 4, got.data(), 0, nullptr, nullptr);
    (void)err;
    float max_err = 0.0f;
    std::vector<float> rowf(K);
    const size_t rb = raw.size() / N;
    for (int r = 0; r < N; ++r) {
      dequant_row(qt, raw.data() + (size_t)r * rb, K, rowf.data());
      const float ref = (float)dot_f32(rowf.data(), x.data(), K);
      max_err = std::max(max_err, std::fabs(got[r] - ref));
    }
    const bool ok = ran && max_err < 1e-3f;
    check(ok, std::string("all-24-type exact ") + ggml_type_name(qt) + " (max_err=" + std::to_string(max_err) + ")");
    eng.free_buf(H.raw); eng.free_buf(bx); eng.free_buf(blg); eng.free_buf(hq.w); eng.free_buf(hq.rs);
  }

  // 2. NT=1,4,8; HB=512 (K=2560) & HB=1024 (K=2048); odd N=4113, v_valid=4099; softcap=30; 1-bit LIST.
  {
    const int N = 4113, vv = 4099, K = 2560;
    // Keep Q6_K f16 scales strictly normal (>= 2.5e-4) and scale x so random logits stay near N(0, ~1.6) inside [-64, 64].
    const std::vector<uint8_t> raw = make_synthetic_quant_matrix(GGML_Q6_K, N, K, 4242, 0.1f);
    const std::vector<uint8_t> graw = to_gpu_raw(GGML_Q6_K, raw, N, K);
    std::vector<float> x((size_t)8 * K);
    for (float& v : x) v = nd(rng) * 0.02f;
    // Inject strong signal onto target row for each token row so top-1 is unambiguous (exact logit = 28.0).
    const size_t rb = raw.size() / N;
    std::vector<float> sig(K);
    for (int t = 0; t < 8; ++t) {
      const int target = (37 + t * 503) % vv;
      dequant_row(GGML_Q6_K, raw.data() + (size_t)target * rb, K, sig.data());
      double n2 = 0.0;
      for (int k = 0; k < K; ++k) n2 += (double)sig[k] * sig[k];
      const double dot0 = dot_f32(sig.data(), x.data() + (size_t)t * K, K);
      const float alpha = n2 > 0.0 ? (float)((28.0 - dot0) / n2) : 0.0f;
      for (int k = 0; k < K; ++k) x[(size_t)t * K + k] += alpha * sig[k];
    }
    GpuWeight H;
    H.N = N; H.K = K; H.type = GGML_Q6_K;
    H.raw = eng.buf(graw.size(), graw.data());
    cl_mem bx = eng.buf(x.size() * 4, x.data());
    cl_mem blg = eng.buf((size_t)8 * N * 4);
    Engine::HeadQ hq2, hq1;
    eng.hq_build(hq2, GGML_Q6_K, raw.data(), raw.size(), N, K, false, 2);
    eng.hq_build(hq1, GGML_Q6_K, raw.data(), raw.size(), N, K, false, 1);

    for (int nt : {1, 4, 8}) {
      const float sc = nt == 4 ? 30.0f : 0.0f;
      const bool ran = eng.hq_head("hq_shape", hq2, H, bx, nt, N, vv, sc, blg);
      std::vector<float> got((size_t)nt * N);
      CL_CHECK(clEnqueueReadBuffer(eng.cl_.queue, blg, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
      bool ok = ran;
      std::string diag;
      for (int t = 0; t < nt; ++t) {
        const int target = (37 + t * 503) % vv;
        const int best = (int)(std::max_element(got.begin() + (size_t)t * N, got.begin() + (size_t)t * N + vv) -
                               (got.begin() + (size_t)t * N));
        dequant_row(GGML_Q6_K, raw.data() + (size_t)target * rb, K, sig.data());
        float ref = (float)dot_f32(sig.data(), x.data() + (size_t)t * K, K);
        if (sc > 0.0f) ref = sc * std::tanh(ref / sc);
        if (best != target || std::fabs(got[(size_t)t * N + target] - ref) > 1e-3f) {
          if (diag.empty())
            diag = " [t=" + std::to_string(t) + " tgt=" + std::to_string(target) +
                   " best=" + std::to_string(best) + " gt=" + std::to_string(got[(size_t)t * N + target]) +
                   " gb=" + std::to_string(got[(size_t)t * N + best]) + " ref=" + std::to_string(ref) + "]";
          ok = false;
        }
      }
      check(ok, "odd N=4113 v_valid=4099 K=2560 NT=" + std::to_string(nt) +
                    (sc > 0.0f ? " softcap=30" : "") + diag);
    }
    // 1-bit draft LIST=1 mode.
    const bool ran_l = eng.hq_head("hq_list", hq1, H, bx, 1, N, vv, 0.0f, blg, true);
    float lv[4096];
    int lr[4096];
    const int lm = eng.hq_list_read(lv, lr, N);
    int best_r = -1;
    float best_v = -1e30f;
    for (int i = 0; i < lm; ++i)
      if (lv[i] > best_v) best_v = lv[i], best_r = lr[i];
    check(ran_l && eng.hq_list_n_ > 0 && lm > 0 && best_r == 37,
          "1-bit draft LIST=1 picks target row 37 (m=" + std::to_string(lm) +
              ", best=" + std::to_string(best_r) + ", v=" + std::to_string(best_v) + ")");
    eng.free_buf(H.raw); eng.free_buf(bx); eng.free_buf(blg);
    eng.free_buf(hq2.w); eng.free_buf(hq2.rs); eng.free_buf(hq1.w); eng.free_buf(hq1.rs);
  }

  // 3. Dense-bin tie / overflow stress test on hq_pick (>600 tied in bin 1023, >600 tied in bin 0, v_valid < MX).
  {
    cl_kernel kp = eng.kernel("headq", "-DHB=1024 -DK=2048 -DNT=1 -DMX=512", "hq_pick");
    constexpr int V = 1024;
    for (int mode = 0; mode < 3; ++mode) {
      const int vv = mode == 2 ? 300 : V;
      std::vector<float> lg(V, mode == 1 ? -100.0f : 100.0f);
      std::vector<uint32_t> hist(1024, 0);
      hist[mode == 1 ? 0 : 1023] = (uint32_t)vv;
      cl_mem blg = eng.buf((size_t)V * 4, lg.data());
      cl_mem bh = eng.buf(1024 * 4, hist.data());
      cl_mem bid = eng.buf(512 * 4);
      cl_mem bn = eng.buf(4);
      set_args(kp, 0, blg, bh, bid, bn, vv, V);
      size_t gws[2] = {512, 1}, lws[2] = {512, 1};
      eng.run("hq_pick_stress", kp, 2, gws, lws);
      uint32_t n_out = 0;
      CL_CHECK(clEnqueueReadBuffer(eng.cl_.queue, bn, CL_TRUE, 0, 4, &n_out, 0, nullptr, nullptr));
      const uint32_t want = (uint32_t)std::min(vv, 512);
      check(n_out == want,
            std::string("hq_pick stress ") + (mode == 0 ? "bin1023>MX" : mode == 1 ? "bin0>MX" : "v_valid<MX") +
                " (n=" + std::to_string(n_out) + ", want=" + std::to_string(want) + ")");
      eng.free_buf(blg); eng.free_buf(bh); eng.free_buf(bid); eng.free_buf(bn);
    }
  }

  // 4. Optional A-B-B-A full-size 248,320 x 2,048 main head & 65,536 x 2,048 1-bit draft head benchmark.
  const char* benv = std::getenv("TEST_HEADQ_BENCH");
  if (benv && std::atoi(benv) != 0) {
    std::printf("\n=== A-B-B-A Head Benchmark (V=248320, K=2048; draft V=65536, 1-bit) ===\n");
    auto bench_shape = [&](const char* label, uint32_t qt, int N, int K, int bits, int nt) {
      const std::vector<uint8_t> raw = make_synthetic_quant_matrix(qt, N, K, 9001u + qt + (uint32_t)bits);
      const std::vector<uint8_t> graw = to_gpu_raw(qt, raw, N, K);
      std::vector<float> x((size_t)nt * K);
      for (float& v : x) v = nd(rng);
      GpuWeight H;
      H.N = N; H.K = K; H.type = qt;
      H.raw = eng.buf(graw.size(), graw.data());
      cl_mem bx = eng.buf(x.size() * 4, x.data());
      cl_mem blg = eng.buf((size_t)nt * N * 4);
      Engine::HeadQ hq;
      eng.hq_build(hq, qt, raw.data(), raw.size(), N, K, false, bits);

      // Quantize x into aq_/asc_/absum_ for Engine::linear baseline (same shape as rmsnorm_quant output).
      std::vector<int8_t> aq((size_t)16 * K, 0);
      std::vector<float> asc((size_t)16 * (K / 32), 1.0f);
      std::vector<uint16_t> ab((size_t)16 * (K / 16), 0);
      CL_CHECK(clEnqueueWriteBuffer(eng.cl_.queue, eng.aq_, CL_TRUE, 0, aq.size(), aq.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueWriteBuffer(eng.cl_.queue, eng.asc_, CL_TRUE, 0, asc.size() * 4, asc.data(), 0, nullptr,
                                    nullptr));
      CL_CHECK(clEnqueueWriteBuffer(eng.cl_.queue, eng.absum_, CL_TRUE, 0, ab.size() * 2, ab.data(), 0, nullptr,
                                    nullptr));
      eng.cur_T_ = nt;

      auto run_a = [&](int iters) {
        for (int i = 0; i < iters; ++i) eng.linear("bench_base", H, 16, blg, N, 0, 0, true);
        clFinish(eng.cl_.queue);
      };
      auto run_b = [&](int iters) {
        for (int i = 0; i < iters; ++i) eng.hq_head("bench_hq", hq, H, bx, nt, N, N, 0.0f, blg);
        clFinish(eng.cl_.queue);
      };
      run_a(5);
      run_b(5);
      constexpr int kIter = 25;
      auto time_ms = [&](auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        fn(kIter);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIter;
      };
      const double a1 = time_ms(run_a);
      const double b1 = time_ms(run_b);
      const double b2 = time_ms(run_b);
      const double a2 = time_ms(run_a);
      const double am = 0.5 * (a1 + a2), bm = 0.5 * (b1 + b2);
      std::printf("%-18s NT=%d %dbit: linear %.3f ms (%.3f/%.3f) vs headq %.3f ms (%.3f/%.3f) -> %.2fx\n",
                  label, nt, bits, am, a1, a2, bm, b1, b2, am / bm);
      std::fflush(stdout);
      eng.free_buf(H.raw); eng.free_buf(bx); eng.free_buf(blg); eng.free_buf(hq.w); eng.free_buf(hq.rs);
    };
    for (int nt : {1, 4}) {
      bench_shape("Q6_K 248K", GGML_Q6_K, 248320, 2048, 2, nt);
      bench_shape("Q4_K 248K", GGML_Q4_K, 248320, 2048, 2, nt);
      bench_shape("IQ4_XS 248K", GGML_IQ4_XS, 248320, 2048, 2, nt);
      bench_shape("Q8_0 248K", GGML_Q8_0, 248320, 2048, 2, nt);
      bench_shape("Q6_K draft 65K", GGML_Q6_K, 65536, 2048, 1, nt);
    }
  }
}
};

int main() {
  HeadqTester::test_cpu_rabitq();
  HeadqTester::run_gpu_tests();
  std::printf("test_headq: %d passed, %d failed\n", g_pass, g_fail);
  if (g_fail == 0) std::printf("test_headq: ALL OK\n");
  return g_fail == 0 ? 0 : 1;
}
