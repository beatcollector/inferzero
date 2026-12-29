// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the drafter's Q8_0
// products over 9-16 rows on XMX (kernels/gemv_x.cl gemv_q8x), a form of the many-row GEMV's route (Route::GemvMt).
// Opt-in, ARC_GEMV_X=1, until an A770 and a B580 have timed it: Muse Glimmer's DFlash2 drafter, Q8_0, takes 57-60 ms a
// step on an A770 against 66 ms for the model's own check. gemv_mt reads all 16 tokens' activations again for each row.
// =2 / =3: DPAS emulated at 16 / 8 lanes, on any GPU (tests). ARC_GEMV_X_TILE=RGxKS: groups of 8 rows a sub-group (1,
// 2) and the sub-groups that share a tile's superblocks (1, 2, 4, 8).
static int gemv_x_mode() {
  static const int v = getenv("ARC_GEMV_X") ? std::clamp(atoi(getenv("ARC_GEMV_X")), 0, 3) : 0;
  return v;
}
int gemv_x_lanes() const { return gemv_x_mode() == 3 || (gemv_x_mode() == 1 && cl_.sg8) ? 8 : 16; }
// (8 lanes: 1 x 4 in 128 registers; 2 x 4 needs 256, at 128 it spills 4,896 bytes a thread (ocloc 26.40, acm-g10), and
//  256 halve the threads. 16 lanes: 2 x 4 in 128, no spill on bmg-g21)
std::pair<int, int> gemv_x_tile() const {
  static const std::pair<int, int> env = [] {
    const char* e = getenv("ARC_GEMV_X_TILE");
    int rg = 0, ks = 0;
    if (!e) return std::pair<int, int>{0, 0};
    if (sscanf(e, "%dx%d", &rg, &ks) == 2 && (rg == 1 || rg == 2) && (ks == 1 || ks == 2 || ks == 4 || ks == 8))
      return std::pair<int, int>{rg, ks};
    LOG_WRN("inferzero: ARC_GEMV_X_TILE=%s ignored: 1 or 2 row groups x 1, 2, 4 or 8 sub-groups\n", e);
    return std::pair<int, int>{0, 0};
  }();
  return env.first ? env : std::pair<int, int>{gemv_x_lanes() == 8 ? 1 : 2, 4};
}
// The plan's part (plan_dense, after plan_gemv_mt): lanes 0 keeps gemv_mt. The activations' scales in columns of 16
// (Mp), not the softcap's head, not the two-pass form; gemv_x_on_: asked for, and its check passed (gemv_x_ready)
void plan_gemv_x(const GpuWeight& w, int Mp, int acc, gemm::GemvMtParams& m) const {
  if (!gemv_x_on_ || cur_T_ <= 8 || cur_T_ > 16 || Mp != 16 || acc > 1 || m.fused || w.type != GGML_Q8_0 || !w.raw ||
      w.K % 256 || (m.head && hp.softcap > 0.0f))
    return;
  gemv_x_params(w.K, m);
}
void gemv_x_params(int K, gemm::GemvMtParams& m) const {
  const auto [rg, ks] = gemv_x_tile();
  m.lanes = gemv_x_lanes(), m.rows = 8 * rg, m.split = ks;
  while (m.split > 1 && m.split > K / 256) m.split /= 2;
  m.grf256 = (m.lanes == 8 && rg == 2) || gemv_x_mode() >= 2;
}
void mm_gemv_x(const char* name, const GpuWeight& w, const gemm::GemvMtParams& m, cl_mem C, int ldc, int c_off,
               int acc) {
  cl_kernel k = kernel("gemvx", std::string(m.grf256 ? "-cl-intel-256-GRF-per-thread " : "") +
                                    (gemv_x_mode() >= 2 ? "-DTILE_EMU " : "") + "-DSG=" + std::to_string(m.lanes) +
                                    " -DRG=" + std::to_string(m.rows / 8) + " -DKS=" + std::to_string(m.split),
                       "gemv_q8x");
  int N = w.N, K = w.K, T = cur_T_, a = acc;
  q2_fused_ = false;
  rd_bytes += raw_bytes(w);
  set_args(k, 0, w.raw, N, K, aq_, asc_, T, C, ldc, c_off, a);
  gemv_group_note(w.raw, C, ldc, c_off, N, T);
  size_t l = (size_t)m.split * m.lanes, g = (size_t)(N + m.rows - 1) / m.rows * l;
  launch_bytes(gemv_bytes(raw_bytes(w), K, N, T, a));
  run(name, k, 1, &g, &l);
}
bool gemv_x_on_ = false, gemv_x_tried_ = false;
// before a drafter's 9-16-row products: may they take gemv_q8x? Its first-use check against gemv_mt, once a device
void gemv_x_ready() {
  if (gemv_x_tried_) return;
  gemv_x_tried_ = true;
  if (!gemv_x_mode()) return;
  if (gemv_x_mode() == 1 && !cl_.xmx) {
    LOG_INF("inferzero: ARC_GEMV_X=1 left out: this GPU has no XMX\n");
    return;
  }
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + std::to_string(gemv_x_lanes());
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, gemv_x_check()).first;
  gemv_x_on_ = it->second;
}
// Random rows with scales of very different sizes, the last tile and the tokens incomplete, an output offset; the
// second round adds to what is there
bool gemv_x_check() {
  const int K = 1280, N = 37, n = 13, M = 16, off = 3, ldc = off + N, sb = 272;
  uint32_t seed = 71993;
  const auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) >> 8; };
  std::vector<uint8_t> R((size_t)N * (K / 256) * sb);
  for (size_t p = 0; p < R.size(); p += sb) {
    for (int b = 0; b < 8; ++b) {
      const uint16_t h = (uint16_t)(0x0C00 + rnd() % 0x2000);  // (f16 2^-12 .. 2^-4)
      memcpy(&R[p + 2 * b], &h, 2);
    }
    for (int i = 0; i < 256; ++i) R[p + 16 + i] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
  }
  std::vector<int8_t> A((size_t)M * K);
  for (int8_t& v : A) v = (int8_t)((int)(rnd() % 255) - 127);
  std::vector<float> S((size_t)(K / 32) * M);
  for (float& v : S) v = (float)(rnd() % 1000 + 1) * 1e-4f;
  const std::vector<uint16_t> B((size_t)(K / 16) * M, 0);
  const std::vector<float> C((size_t)M * ldc, 1.0f);
  struct Keep {  // (the engine as it was, whatever happens)
    Engine& e;
    cl_mem a, s, b;
    int T;
    bool q2;
    uint64_t rd;
    explicit Keep(Engine& en)
        : e(en), a(en.aq_), s(en.asc_), b(en.absum_), T(en.cur_T_), q2(en.q2_fused_), rd(en.rd_bytes) {}
    ~Keep() { e.aq_ = a, e.asc_ = s, e.absum_ = b, e.cur_T_ = T, e.q2_fused_ = q2, e.rd_bytes = rd; }
  } keep(*this);
  GpuWeight w;
  w.type = GGML_Q8_0, w.N = N, w.K = K;
  return enc_x_check("the drafter's Q8_0 products", "gemv_q8x", "gemv_mt", C, ldc, n, off, 2,
                     [&](int round, bool x, cl_mem out, const auto& mk) {
    if (!w.raw) {
      w.raw = mk(R.data(), R.size()), aq_ = mk(A.data(), A.size());
      asc_ = mk(S.data(), S.size() * 4), absum_ = mk(B.data(), B.size() * 2);
    }
    cur_T_ = n;
    gemm::GemvMtParams m;
    m.rows = 1, m.tb = n, m.grf256 = gemv_mt_grf256();
    if (x) gemv_x_params(K, m);
    mm_gemv_mt("gemv_x_check", w, m, M, out, ldc, off, round);
  });
}
