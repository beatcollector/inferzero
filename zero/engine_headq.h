// Opt-in two-step Walsh-Hadamard RaBitQ output head (zero/kernels/head_q.cl, ARC_HEAD2=1):
//   - Works across all model families, all 24 GGML quant types supported by decode32, and all Intel Arc GPU
//     kinds supporting 16-lane sub-group DP4a (Alchemist A770, B-series, 140V/130V, 140T/130T, Xe-LPG).
//   - Main head uses 2-bit rotated codes (4 levels: -3, -1, 1, 3); reduced MTP draft head uses 1-bit signs
//     (ARC_HEAD1=0 forces 2-bit) and writes a compact {score, row} host list when ARC_DRAFT_LIST!=0.
// Included inside class Engine (zero/engine.h). Off by default (ARC_HEAD2 unset or 0).
  friend struct HeadqTester;

  struct HeadQ {
    cl_mem w = nullptr, rs = nullptr;  // codes [Np/16][K*bits/32][16], row scales [Np]
    int N = 0, Np = 0, K = 0, bits = 2;
  } hq_main_, hq_draft_;
  cl_mem hq_qa_ = nullptr, hq_as_ = nullptr, hq_n_ = nullptr, hq_hist_ = nullptr, hq_id_ = nullptr;
  cl_mem hq_list_ = nullptr;
  int hq_qa_k_ = 0;
  int hq_list_n_ = 0;
  int hq_list_cap_ = 0;

  static int hq_parse_env(const char* e) {
    return e && *e ? (std::atoi(e) != 0 ? 1 : 0) : 0;
  }
  static int hq_env() {
    static const char* e = std::getenv("ARC_HEAD2");
    static const int v = hq_parse_env(e);
    return v;
  }
  static bool hq_one() {
    static const char* e = std::getenv("ARC_HEAD1");
    static const bool v = !e || !*e || std::atoi(e) != 0;
    return v;
  }
  static bool hq_list_on() {
    static const char* e = std::getenv("ARC_DRAFT_LIST");
    static const bool v = !e || !*e || std::atoi(e) != 0;
    return v;
  }
  static int hq_top(const HeadQ& h, bool draft) {
    static const char* e = std::getenv("ARC_HEAD2_TOP");
    static const int m = e && *e ? std::clamp(std::atoi(e), 16, 4096) : 512;
    return draft ? std::min(m, h.bits == 1 ? 256 : 128) : m;
  }
  static int hq_hb(int K, bool sg8 = false) {
    if (!sg8 && K % 1024 == 0) return 1024;
    if (K % 512 == 0) return 512;
    return 256;
  }
  static bool hq_type_ok(uint32_t t) {
    switch (t) {
      case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1:
      case GGML_Q8_0: case GGML_Q8_1:
      case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
      case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ3_XXS: case GGML_IQ1_S:
      case GGML_IQ4_NL: case GGML_IQ3_S: case GGML_IQ2_S: case GGML_IQ4_XS: case GGML_IQ1_M:
      case GGML_MXFP4: case GGML_NVFP4: case GGML_Q1_0: case GGML_Q2_0:
        return true;
      default:
        return false;
    }
  }
  bool hq_wanted() const { return hq_env() > 0 && !tp_on(); }

  static size_t hq_groups(int n) {
    const size_t thr = std::max<size_t>(64, zrt::hw_threads());
    size_t g = std::clamp<size_t>((thr + 63) / 64, 4, 64);
    if (n > 4) g = std::max<size_t>(2, g / 2);
    return g;
  }

  static void hq_fwht_norm(float* x, int HB, float un) {
    for (int len = 1; len < 8 && len < HB; len <<= 1) {
      for (int i = 0; i < HB; i += 2 * len) {
        for (int j = i; j < i + len; ++j) {
          const float p = x[j], q = x[j + len];
          x[j] = p + q;
          x[j + len] = p - q;
        }
      }
    }
#ifdef __AVX2__
    for (int len = 8; len < HB; len <<= 1) {
      for (int i = 0; i < HB; i += 2 * len) {
        for (int j = i; j < i + len; j += 8) {
          const __m256 p = _mm256_loadu_ps(x + j), q = _mm256_loadu_ps(x + j + len);
          _mm256_storeu_ps(x + j, _mm256_add_ps(p, q));
          _mm256_storeu_ps(x + j + len, _mm256_sub_ps(p, q));
        }
      }
    }
#else
    for (int len = 8; len < HB; len <<= 1) {
      for (int i = 0; i < HB; i += 2 * len) {
        for (int j = i; j < i + len; ++j) {
          const float p = x[j], q = x[j + len];
          x[j] = p + q;
          x[j + len] = p - q;
        }
      }
    }
#endif
    for (int i = 0; i < HB; ++i) x[i] *= un;
  }

  // CPU builder for the rotated 2-bit / 1-bit RaBitQ head copy (also used by tests/test_headq.cpp).
  static void hq_quant_rows(uint32_t type, const uint8_t* data, size_t nbytes, int N, int Np, int K, int bits,
                            std::vector<uint32_t>& w_out, std::vector<float>& rs_out, bool sg8 = false) {
    const size_t rb = nbytes / (size_t)N;
    const size_t words = (size_t)K * (size_t)bits / 32;
    const int HB = hq_hb(K, sg8);
    const float un = 1.0f / std::sqrt((float)HB);
    w_out.assign((size_t)Np * words, 0u);
    rs_out.assign((size_t)Np, 0.0f);
#pragma omp parallel for schedule(dynamic, 16)
    for (int g = 0; g < Np / 16; ++g) {
      std::vector<float> v((size_t)K);
      for (int r = 0; r < 16; ++r) {
        const int n = g * 16 + r;
        if (n >= N) continue;
        dequant_row(type, data + (size_t)n * rb, K, v.data());
        double ss = 0.0;
        for (int b = 0; b < K; b += HB) {
          hq_fwht_norm(v.data() + b, HB, un);
          for (int i = 0; i < HB; ++i) ss += (double)v[b + i] * v[b + i];
        }
        uint32_t* o = &w_out[((size_t)g * words) * 16 + r];
        if (bits == 1) {
          double vq = 0.0;
          for (size_t i = 0; i < words; ++i) {
            uint32_t u = 0;
            for (int j = 0; j < 32; ++j) {
              const float x = v[i * 32 + j];
              u |= (uint32_t)(x >= 0.0f) << j;
              vq += std::fabs(x);
            }
            o[i * 16] = u;
          }
          rs_out[n] = vq > 0.0 ? (float)(ss / vq) : 0.0f;
          continue;
        }
        const float sd = (float)std::sqrt(ss / (double)K);
        const float step = 0.9957f * sd, inv = step > 0.0f ? 1.0f / step : 0.0f;
        double vq = 0.0;
        for (size_t i = 0; i < words; ++i) {
          uint32_t u = 0;
          for (int j = 0; j < 16; ++j) {
            const float x = v[i * 16 + j];
            const int c = std::clamp((int)std::floor(x * inv) + 2, 0, 3);
            u |= (uint32_t)c << (2 * j);
            vq += (double)x * (2 * c - 3);
          }
          o[i * 16] = u;
        }
        rs_out[n] = vq > 0.0 ? (float)(ss / vq) : 0.0f;
      }
    }
  }

  void hq_build(HeadQ& h, uint32_t type, const uint8_t* data, size_t nbytes, int N, int K, bool host, int bits = 2) {
    if (!hq_wanted() || host || !hq_type_ok(type) || N <= 0 || K < 256 || K % 256 != 0 || K > 16384) return;
    if ((K / hq_hb(K, cl_.sg8)) * 16 > 512) return;
    const int Np = (N + 15) / 16 * 16;
    const size_t words = (size_t)K * (size_t)bits / 32;
    const size_t wbytes = (size_t)Np * words * 4;
    const size_t rbytes = (size_t)Np * 4;
    cl_mem bw = nullptr, br = nullptr;
    try {
      const zrt::OomThrows oom;
      bw = buf(wbytes);
      br = buf(rbytes);
    } catch (const zrt::GpuWaitError&) {
      throw;
    } catch (const std::exception& e) {
      if (bw) free_buf(bw);
      if (br) free_buf(br);
      LOG_WRN("ARC_HEAD2: no VRAM for %.1f MiB coarse head (%s); keeping full head\n",
              (wbytes + rbytes) / 1048576.0, e.what());
      return;
    }
    h.w = bw;
    h.rs = br;
    h.N = N;
    h.Np = Np;
    h.K = K;
    h.bits = bits;
    if (opt.dry) return;
    if (!data) {
      free_buf(h.w);
      free_buf(h.rs);
      h = HeadQ{};
      return;
    }
    std::vector<uint32_t> w;
    std::vector<float> rs;
    hq_quant_rows(type, data, nbytes, N, Np, K, bits, w, rs, cl_.sg8);
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h.w, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h.rs, CL_TRUE, 0, rs.size() * 4, rs.data(), 0, nullptr, nullptr));
    if (!opt.dry) {
      LOG_INF("inferzero: ARC_HEAD2: %s %d-bit RaBitQ head (%d x %d, HB=%d, %.1f MiB, top %d)\n",
              &h == &hq_draft_ ? "draft" : "main", bits, N, K, hq_hb(K, cl_.sg8), (wbytes + rbytes) / 1048576.0,
              hq_top(h, &h == &hq_draft_));
    }
  }

  int hq_list_read(float* v, int* row, int max_n = 0) {
    const int lim = max_n > 0 ? max_n : hq_draft_.N;
    if (!hq_list_ || !hq_list_->ptr || hq_list_n_ <= 0) {
      v[0] = 0.0f;
      row[0] = 0;
      return 1;
    }
    const zrt::WhyDefault why("read");
    zrt::sync();
    const char* p = hq_list_->ptr;
    int m = 0;
    for (int i = 0; i < hq_list_n_; ++i) {
      std::memcpy(&row[m], p + 8 * i + 4, 4);
      if (row[m] >= 0 && row[m] < lim) std::memcpy(&v[m++], p + 8 * i, 4);
    }
    if (!m) v[m] = 0.0f, row[m++] = 0;
    return m;
  }

  bool hq_can_run(const HeadQ& h, const GpuWeight& H, int n, int nl) const {
    return h.w && n >= 1 && n <= 8 && nl == h.N && H.N == h.N && H.K == h.K && H.raw && !H.host &&
           hq_type_ok(H.type) && !lend_takes(H, n, 16);
  }

  static std::string hq_softcap_def(float softcap) {
    if (!(softcap > 0.0f)) return std::string();
    char b[64];
    std::snprintf(b, sizeof b, " -DSOFTCAP=%.9g", softcap);
    return b;
  }

  bool hq_head(const char* name, const HeadQ& h, const GpuWeight& H, cl_mem x_in, int n, int nl, int v_valid,
               float softcap, cl_mem lg_out = nullptr, bool allow_list = false) {
    hq_list_n_ = 0;
    if (!hq_can_run(h, H, n, nl) || !x_in) return false;
    const int vv = std::clamp(v_valid > 0 ? v_valid : nl, 1, nl);
    const int top = hq_top(h, &h == &hq_draft_);
    const bool list = allow_list && n == 1 && hq_list_on() && !tp_on();
    if (!hq_qa_ || hq_qa_k_ < h.K) {
      free_buf(hq_qa_);
      hq_qa_ = buf(8 * (size_t)h.K);
      hq_qa_k_ = h.K;
    }
    if (!hq_as_) {
      hq_as_ = buf(8 * 8);
      hq_n_ = buf(8 * 4);
      hq_hist_ = buf(8 * 1024 * 4);
      hq_id_ = buf(8 * 4096 * 4);
    }
    if (list && (!hq_list_ || hq_list_cap_ < top)) {
      const size_t bytes = 4096 * 8;
      void* p = zrt::host_alloc(bytes);
      std::memset(p, 0, bytes);
      host_ptrs_.push_back(p);
      hq_list_ = zrt::wrap(p, bytes);
      mems_.push_back(hq_list_);
      hq_list_cap_ = 4096;
    }
    const cl_mem dst = lg_out ? lg_out : logits_;
    const std::string sc_def = hq_softcap_def(softcap);
    const int hb = hq_hb(h.K, cl_.sg8);
    const std::string d = "-DHB=" + std::to_string(hb) + " -DK=" + std::to_string(h.K) +
                          " -DNT=" + std::to_string(n) + " -DMX=" + std::to_string(top) +
                          (h.bits == 1 ? " -DBITS=1" : "") + sc_def;
    const bool need_pmin = !w8_mins_on() && (H.type == GGML_Q4_1 || H.type == GGML_Q5_1);
    const std::string de = "-DHEADQ_EXACT -DQT=" + std::to_string(H.type) +
                           (need_pmin ? " -DPMIN" : "") +
                           (H.type == GGML_NVFP4 ? " -DMOE_Q" : "") +
                           " -DK=" + std::to_string(h.K) + " -DNT=" + std::to_string(n) +
                           " -DMX=" + std::to_string(top) + sc_def + (list ? " -DLIST=1" : "");
    {
      cl_kernel k = kernel("headq", d, "hq_in");
      set_args(k, 0, x_in, hq_qa_, hq_as_, from(hq_as_, 32), hq_n_, hq_hist_);
      const size_t l = 16 * (size_t)(h.K / hb);
      size_t gws[2] = {l, (size_t)n}, lws[2] = {l, 1};
      run(name, k, 2, gws, lws);
    }
    {
      cl_kernel k = kernel("headq", d, "hq_score");
      set_args(k, 0, h.w, h.rs, hq_qa_, hq_as_, from(hq_as_, 32), dst, hq_hist_, vv, nl);
      const size_t g1 = hq_groups(n) * 512, l1 = 512;
      launch_bytes((uint64_t)h.Np * ((uint64_t)h.K * h.bits / 8 + 4) + (uint64_t)n * vv * 4);
      rd_bytes += (uint64_t)h.Np * ((uint64_t)h.K * h.bits / 8 + 4);
      run(name, k, 1, &g1, &l1);
    }
    {
      cl_kernel k = kernel("headq", d, "hq_pick");
      set_args(k, 0, dst, hq_hist_, hq_id_, hq_n_, vv, nl);
      size_t gws[2] = {512, (size_t)n}, lws[2] = {512, 1};
      launch_bytes((uint64_t)n * vv * 4);
      run(name, k, 2, gws, lws);
    }
    {
      cl_kernel k = kernel("headqe", de, "hq_exact");
      set_args(k, 0, H.raw, tabs_, x_in, hq_id_, hq_n_, list ? hq_list_ : dst, nl);
      if (list) hq_list_n_ = top;
      const size_t nwg = (size_t)(top + 3) / 4;
      size_t gws[2] = {nwg * 64, (size_t)n}, lws[2] = {64, 1};
      const uint64_t row_bytes = (uint64_t)(h.K / 256) * raw_padded_sb_bytes(H.type);
      launch_bytes((uint64_t)n * top * row_bytes);
      rd_bytes += (uint64_t)n * top * row_bytes;
      run(name, k, 2, gws, lws);
    }
    am_head_ = false;
    ++logits_gen_;
    return true;
  }
