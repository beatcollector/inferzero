// The float attention over two key sets, its plain part: a query reads the last `window` keys, from this pass's rows
// and a ring of the rows before them, and then rows of a second set chosen for it (kernels/ops_attn_g.cl -DFA_SETS; the
// Engine side: zero/gemm/strategies/attn_float_sets.h). DeepSeek-V4.1 runs it. The forms and their sizes, as
// float_attn.h has them for one cache; the choices of one Shared launch do not change its bits.
#pragma once
#include "float_attn.h"

namespace gemm {

// What the plan asks beyond FloatAttn (whose window and cap are both the ring's rows)
struct FloatSetKeys {
  int most = 0;     // the longest list a row of the launch can have, both sets together (0: no split form)
  bool i8 = false;  // the key rows in int8, a scale per 128 values behind each row (else f16 / f32, FloatAttn::kf16)
};
constexpr int kSetSplits = 8;  // (the split form's splits a row at most: -DFA_SMAX, the partials' buffer)
inline size_t float_set_row_bytes(int hd, bool kf16, bool i8) {
  return i8 ? (size_t)hd + hd / 32 : (size_t)hd * (kf16 ? 2 : 4);
}
// The XMX form's shape (attn_fx_sets): nh q heads a work-group, a multiple of 8, on op sub-groups; vw is all of a
// sub-group's dims at once. by_hand: ARC_FA_XMX_WG's "NT,NH,OP,VW", its NH and OP read alone; lanes 0: no form for
// these heads, or past slm bytes of local memory (0: not known)
inline AttnFx16 attn_fx_sets_shape(int hd, int hpg, int lanes, const char* by_hand = nullptr, long slm = 0) {
  AttnFx16 f;
  const auto ok = [&](int nh, int op) {
    const int pd = op > 0 && hd % (op * 16) == 0 ? hd / op : 0, vw = lanes ? pd / lanes : 0;
    return nh > 0 && nh % 8 == 0 && hpg % nh == 0 && pd <= 128 && (vw == 2 || vw == 4 || vw == 8) &&
           pd % lanes == 0 && (!slm || 2L * nh * hd + 128L * nh * op <= slm);
  };
  int nh = hpg % 16 ? 8 : 16, op = std::max(1, hd / 64), nt = 0, h = 0, o = 0;
  if (by_hand && sscanf(by_hand, "%d,%d,%d", &nt, &h, &o) == 3 && ok(h, o)) nh = h, op = o;
  if (!lanes || hd < 64 || hd > 512 || hd % 64 || !ok(nh, op)) return f;
  f.lanes = lanes, f.nt = 1, f.nh = nh, f.op = op, f.vw = hd / op / lanes;
  return f;
}
// up to 8 rows with keys.most set: the split form, else the prompt chunks' form; Plain: no form for these heads
// (x: the XMX form's shape, attn_fx_sets_shape, for more than 8 rows; lanes 0 where it is off)
inline FloatLaunch plan_float_attn_sets(const FloatAttn& a, int n, const FloatAttnEnv& env, FloatSetKeys keys = {},
                                        const AttnFx16& x = {}) {
  auto opt = [](const char* k, int v) { return " -D" + std::string(k) + "=" + std::to_string(v); };
  const int hd = a.hd, hpg = a.hpg();
  const std::string big = "-cl-intel-256-GRF-per-thread -DFA_SETS";
  const std::string kdef = keys.i8 ? " -DK_I8" : a.kf16 ? " -DK_F16" : "";
  FloatLaunch l;
  if (keys.i8 && hd % 128) return l;
  if (n <= 8 && keys.most > 0) {
    // (the lists are short, a few hundred keys: splits of at least 2 blocks of 16, not 8)
    if (hd % 256) return l;
    const int gq = float_gq(hpg, env.gq ? env.gq : hd >= 512 ? 2 : 4), bps = 2;
    l.form = FloatForm::Split;
    l.splits = std::clamp(((keys.most + 15) / 16 + bps - 1) / bps, 1, kSetSplits);
    l.defs = big + " -DFA_G -DFA_SPLIT" + opt("HD", hd) + opt("GQ", gq) + opt("FA_SMAX", kSetSplits) +
             opt("FA_BPS", bps) + kdef;
    l.gws[0] = 16, l.gws[1] = (size_t)(a.nh / gq), l.gws[2] = (size_t)n * l.splits;
    l.lws[0] = 16, l.lws[1] = l.lws[2] = 1;
    return l;
  }
  if (x.lanes && n > 8) {
    l.form = FloatForm::XmxSets;
    l.defs = x.defs(hd, hpg) + " -DFA_SETS" + kdef;
    l.gws[0] = l.lws[0] = (size_t)x.lanes * x.op;
    l.gws[1] = (size_t)a.nkv * (hpg / x.nh), l.gws[2] = (size_t)n;
    l.lws[1] = l.lws[2] = 1;
    return l;
  }
  // FS sub-groups a work-group; each lane holds `dims` output values of each of its q heads, at most 64 floats, so a kv
  // head with many q heads goes to several work-groups (512 values, 64 q heads: 8 sub-groups, 16 heads)
  const int fs = env.fs ? env.fs : hd >= 512 ? 8 : hd >= 256 ? 4 : 2, dims = hd / fs / 16;
  if (hd % (fs * 16) || (dims != 4 && dims != 8 && dims != 16)) return l;  // (Plain: no form for this head size)
  const int hl = env.hl > 0 && hpg % env.hl == 0 ? std::min(env.hl, hpg) : float_gq(hpg, 64 / dims);
  l.form = FloatForm::Shared;
  l.defs = big + " -DFA_GH" + opt("HD", hd) + opt("HPG", hpg) + opt("FS", fs) +
           opt("GR", 1) + (hl < hpg ? opt("HL", hl) : "") + opt("KB", 1) + kdef;
  l.gws[0] = l.lws[0] = (size_t)16 * fs;
  l.gws[1] = (size_t)a.nkv * (hpg / hl), l.gws[2] = (size_t)n;
  l.lws[1] = l.lws[2] = 1;
  return l;
}

}  // namespace gemm
