// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the float attention
// over two key sets (gemm::plan_float_attn_sets, kernels/ops_attn_g.cl -DFA_SETS), and the ring of its recent keys.
// A model file describes a layer's rows (FloatSets); K and V are the same rows.

struct FloatSets {
  gemm::FloatAttn a;           // its shape: window = cap = the ring's rows
  gemm::FloatSetKeys keys;     // its longest list, int8 rows or not
  cl_mem q = nullptr;          // the queries [T][nh][hd], f32, positions applied
  cl_mem rows = nullptr;       // this pass's keys, from position rows_from on
  int rows_from = 0;
  cl_mem ring = nullptr;       // the keys before them, position p at row p % cap
  cl_mem more = nullptr;       // the second set's rows (null: none) ...
  cl_mem sel = nullptr, nsel = nullptr;  // ... the indices chosen for each query [T][ldsel] and how many
  int ldsel = 1;
  cl_mem sinks = nullptr;      // a score a head whose key has no value
  cl_mem tab = nullptr;        // the output's RoPE taken back: (cos, sin) rows, query t at row t + toff ...
  int nrot = 0, toff = 0;      // ... for its last nrot values
  int groups = 1;              // the output [groups][Mp][heads of a group][hd]
};

// ARC_FA_SETS=1 (the default): prompt chunks here, up to 8 rows by the model's own kernels; 2: those too, by
// the split form (attn_fa_g -DFA_SPLIT, attn_fa_gc), and any head count: the sums in another order, KL-checked
static int fa_sets_env() {
  static const int e = getenv("ARC_FA_SETS") ? std::clamp(atoi(getenv("ARC_FA_SETS")), 1, 2) : 1;
  return e;
}
bool float_sets_ok(const gemm::FloatAttn& a, int T) const {
  if (fa_sets_env() < 2 && (T <= 8 || a.nh % 16)) return false;
  return gemm::plan_float_attn_sets(a, T, gemm::FloatAttnEnv{}, {T <= 8 ? 1 : 0, false}).form != gemm::FloatForm::Plain;
}
cl_mem fa_set_part_ = nullptr;  // (the split form's partials: [8][heads][kSetSplits][hd + 2])

// out = the attention of rows 0 .. T - 1, at positions p0 on
void float_sets(const FloatSets& d, int T, int Mp, int p0, cl_mem out) {
  float_sets_launch(d, T > 8 ? float_sets_x(d) : gemm::AttnFx16(), T, Mp, p0, out);
}
// The XMX form (gemm::FloatForm::XmxSets, attn_fx_sets) under ARC_FA_XMX, as the one-cache float attention's
// (float_x_mode): its shape for these heads, lanes 0 where it is off or its first-use check failed
gemm::AttnFx16 float_sets_x(const FloatSets& d) {
  const int mode = float_x_mode();
  if (!mode) return {};
  static const char* wg = getenv("ARC_FA_XMX_WG");
  const int lanes = mode == 3 || (mode == 1 && cl_.sg8) ? 8 : 16;
  const long slm = plan_dev_ ? (long)zrt::slm_bytes(plan_dev_->dev) : 0;
  const gemm::AttnFx16 f = gemm::attn_fx_sets_shape(d.a.hd, d.a.hpg(), lanes, wg, slm);
  if (!f.lanes) return f;
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + f.defs(d.a.hd, d.a.hpg()) +
                          (d.keys.i8 ? "|i8" : d.a.kf16 ? "|f16" : "");
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, float_sets_check(d, f)).first;
  return it->second ? f : gemm::AttnFx16();
}
// ... against attn_fa_gh on random rows: 37 queries from position 90 on, a window of 60 in a ring of 64 rows (the
// recent keys from the ring, around its end, and from this pass), lists of 0 to 23 rows of a second set, the output's
// last dims turned back
bool float_sets_check(const FloatSets& like, const gemm::AttnFx16& f) {
  FloatSets d;
  d.a = like.a, d.keys = like.keys;
  d.a.window = 60, d.a.cap = 64;
  const int n = 37, Mp = 48, p0 = 90, hd = d.a.hd, nh = d.a.nh, more = 50, ld = 24, nrot = hd / 4;
  uint32_t seed = 60913;
  const auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  // rows of keys in the layer's type (int8: a scale per 128 values behind each row)
  const auto rows = [&](int count) {
    const size_t rb = gemm::float_set_row_bytes(hd, d.a.kf16, d.keys.i8);
    std::vector<uint8_t> b(rb * count);
    for (int r = 0; r < count; ++r)
      for (int i = 0; i < hd; ++i) {
        const float v = rnd();
        uint8_t* p = b.data() + rb * r;
        if (d.keys.i8) {
          p[i] = (uint8_t)(int8_t)std::lround(v * 127.0f);
          const float sc = (1.0f + (float)(r % 3)) / 127.0f;
          if (i % 128 == 0) memcpy(p + hd + i / 128 * 4, &sc, 4);
        } else if (d.a.kf16) {
          const uint16_t h = f32_to_fp16(v);
          memcpy(p + 2 * i, &h, 2);
        } else {
          memcpy(p + 4 * i, &v, 4);
        }
      }
    return b;
  };
  // (rows with flat, middling and sharp scores)
  std::vector<float> q((size_t)n * nh * hd), sinks(nh), tab((size_t)(n + 3) * nrot), out((size_t)Mp * nh * hd, 0.0f);
  for (size_t i = 0; i < q.size(); ++i) q[i] = rnd() * 0.5f * (float)(1 << (i / ((size_t)nh * hd)) % 4);
  for (float& s : sinks) s = rnd();
  for (size_t i = 0; i < tab.size(); i += 2) {
    const float t = 3.0f * rnd();
    tab[i] = std::cos(t), tab[i + 1] = std::sin(t);
  }
  std::vector<int> sel((size_t)n * ld), nsel(n);
  for (int t = 0; t < n; ++t) {
    nsel[t] = t % ld;
    for (int i = 0; i < ld; ++i) sel[(size_t)t * ld + i] = (t * 7 + i * 2) % more;
  }
  const std::vector<uint8_t> now = rows(n), ring = rows(d.a.cap), second = rows(more);
  d.rows_from = p0, d.ldsel = ld, d.nrot = nrot, d.toff = 3, d.groups = 1;
  return enc_x_check("the float attention over two key sets", "attn_fx_sets", "attn_fa_gh", out, nh * hd, n, 0, 1,
                     [&](int, bool x, cl_mem o, const auto& mk) {
    if (!d.q) {
      d.q = mk(q.data(), q.size() * 4), d.rows = mk(now.data(), now.size()), d.ring = mk(ring.data(), ring.size());
      d.more = mk(second.data(), second.size()), d.sel = mk(sel.data(), sel.size() * 4);
      d.nsel = mk(nsel.data(), nsel.size() * 4), d.sinks = mk(sinks.data(), sinks.size() * 4);
      d.tab = mk(tab.data(), tab.size() * 4);
    }
    float_sets_launch(d, x ? f : gemm::AttnFx16(), n, Mp, p0, o);
  });
}
void float_sets_launch(const FloatSets& d, const gemm::AttnFx16& x, int T, int Mp, int p0, cl_mem out) {
  // (ARC_FA_FS / ARC_FA_HL: a prompt launch's sub-groups and q heads a work-group by hand, the same bits)
  static const gemm::FloatAttnEnv by_hand = gemm::float_attn_env_read();
  gemm::FloatAttnEnv env;
  if (T > 8) env.fs = by_hand.fs, env.hl = by_hand.hl;
  gemm::FloatLaunch l = gemm::plan_float_attn_sets(d.a, T, env, d.keys, x);
  if (l.form == gemm::FloatForm::Plain)  // (no form at that shape)
    l = gemm::plan_float_attn_sets(d.a, T, gemm::FloatAttnEnv{}, d.keys, x);
  const bool split = l.form == gemm::FloatForm::Split;
  const bool emu = l.xmx() && float_x_mode() > 1;
  cl_kernel k = kernel(l.program(), l.defs + (emu ? " -DATTN_XMX_EMU" : ""), l.kernel());
  int cap = d.a.cap, nh = d.a.nh, nk = d.a.nkv, pp = p0, n = T, w = d.a.window;
  set_args(k, 0, d.q, d.ring, d.ring, cap, nh, nk, pp, n, out, w);
  int from0 = d.rows_from, use2 = d.more ? 1 : 0, ls = d.ldsel, R = d.nrot, to = d.toff, hpo = nh / d.groups, MM = Mp;
  if (split) {
    if (!fa_set_part_) fa_set_part_ = buf((size_t)8 * nh * gemm::kSetSplits * (d.a.hd + 2) * 4);
    int ns = l.splits;
    set_args(k, 10, ns, fa_set_part_);
  }
  // (without a second set its arguments are never read: any buffer stands for them)
  set_args(k, split ? 12 : 10, d.rows, from0, d.more ? d.more : d.ring, d.sel, d.nsel, use2, ls, d.sinks, d.tab, R, to,
           hpo, MM);
  run("attention", k, 3, l.gws, l.lws);
  if (!split) return;
  cl_kernel kc = kernel("ops", l.defs, "attn_fa_gc");
  set_args(kc, 0, fa_set_part_, nh, pp, n, out, w, d.nsel, use2, d.tab, R, to, hpo, MM);
  size_t gws[3] = {(size_t)d.a.hd, (size_t)nh, (size_t)T};
  run("attention", kc, 3, gws, nullptr);
}
// the pass's rows into the ring, after its attention read the rows they replace
void float_ring_store(const FloatSets& d, int p0, int T) {
  const char* kdef = d.keys.i8 ? " -DK_I8" : d.a.kf16 ? " -DK_F16" : "";
  cl_kernel k = kernel("ops", std::string("-DFA_RING_STORE") + kdef, "fa_ring_store");
  int w = d.a.cap, ks = d.a.hd + (d.keys.i8 ? d.a.hd / 32 : 0), pp = p0, n = T;
  set_args(k, 0, d.rows, d.ring, w, ks, pp, n);
  size_t gws[2] = {(size_t)ks, (size_t)std::min(T, w)};
  run("ring_store", k, 2, gws, nullptr);
}
