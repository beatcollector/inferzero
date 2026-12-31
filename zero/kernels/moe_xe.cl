// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V.
// A prompt chunk's experts of Qwen4 on the Arc 140V, a tile from its tokens' rows to its outputs in one work-group
// (ARC_MOE_XE; IQ4_XS gate and up, Q4_K down, records with 16 rows side by side, fast mode). moe_xm.cl does the same in
// four launches (xm_gather, xm_mm, xm_quant, xm_mm) and hands every step's result to the next through memory: 435 MB a
// layer beside the weights' 436. Here a work-group is a whole core (32 threads of 256 registers) and a tile's up to 64
// slots pass through its local memory:
//   1  the slots' input rows, at one scale a token, side by side (all 128 KB of it)
//   2  a thread: 16 rows of the gate and the same 16 of the up; silu(gate) up stays in its registers
//   3  each slot's largest value over the 32 threads, then the rows in int8 over the inputs, which nobody needs any
//   more 4  a thread: 2 x 32 rows of the down projection, out [slot][2048] halves times the slot's weight
// The steps, bounds and roundings are moe_xm.cl's, which explains the decoding and the products; a block's scales are
// unpacked in fewer instructions, their last bit may differ. What limits it (docs/qwen4-prefill-log.md): a thread
// issues one instruction in ~4 clocks, whatever it waits for, and there are four a vector engine at 256 registers, so
// the instructions a thread needs to decode its weights count, not the products and hardly the memory.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define EK 2048  // (the model's width: the gate's and the up's inputs, the down projection's outputs)
#define FK 512   // (an expert's width)
#define TS 64    // (slots a tile)
#define SS (TS * 32)  // (bytes of a piece: 32 values of each slot)
#define G_SBD 34  // (dwords of a superblock of 256 values: IQ4_XS)
#define D_SBD 36  // (Q4_K)

inline float xe_half(uint v) { return vload_half(0, (const __private half*)&v); }
#define XE_LD1(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" n "t flat[%1]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p) + (ulong)((x) * 64)));
#define XE_LD(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" n "t flat[%1]:a64\n" :: "rw"(v), \
    "rw"((ulong)(p) + (ulong)((x) * 64)));

// ---- a superblock's header: the gate's and up's (d, 8 scales of 6 bits), the down projection's (d, dmin, 8 scales, 8
// mins)
inline float g_d(uint2 h) { return xe_half(h.s0); }
// (a row's scale for both its values of a register: one move. The compiler's upsample took three, and all of a block's
//  scales a fifth of the decoding)
inline uint xe_two(float v) { uint d; const ushort h = as_ushort(convert_half(v));
    __asm__("{\n.decl DW v_type=G type=uw num_elts=32 alias=<%0,0>\nmov (M1_NM, 32) DW(0,0)<1> %1(0,0)<1;2,0>\n}\n"
    : "=rw"(d) : "rw"(h)); return d; }
inline uint3 g_m(uint2 h, int ib, float f) {
  const uint v = ((h.s1 >> (4 * ib)) & 15) | ((h.s0 >> (12 + 2 * ib)) & 0x30), m = xe_two((convert_float((int)v)
      - 32.0f) * f);
  uint a, b, c;
#define XE_HMUL(d, \
    k) __asm__("{\n.decl DH v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
               ".decl MH v_type=G type=hf num_elts=32 alias=<%1,0>\nmul (M1_NM, 32) DH(0,0)<1> MH(0,0)<1;1,0> " k \
        ":hf\n}\n" : "=rw"(d) : "rw"(m));
  XE_HMUL(a, "0x49AF") XE_HMUL(b, "0x2B81") XE_HMUL(c, "0x2D46")  // (11.37, 0.05863, 0.08237)
  return (uint3)(a, b, c);
}
inline float d_d(uint4 h) { return 1.0f; }
inline uint2 d_m(uint4 h, int ib, float f) {
  const int s = 8 * (ib & 3);
  uint sc, mn;
  if (ib < 4) sc = (h.s1 >> s) & 63, mn = (h.s2 >> s) & 63;
  else sc = ((h.s3 >> s) & 15) | ((h.s1 >> (s + 2)) & 0x30), mn = ((h.s3 >> (s + 4)) & 15) | ((h.s2 >> (s + 2)) & 0x30);
  const float x = convert_float((int)sc) * (xe_half(h.s0) * f), y = convert_float((int)mn) * (xe_half(h.s0 >> 16) * f);
  return (uint2)(xe_two(x), xe_two(-y - 16.0f * x));
}

// ---- 32 values of 16 rows from their codes (r) to int8 words (w), moe_xm.cl XM_DEC0 / XM_DEC1
#define XE_DECL                                                                                                \
  "{\n.decl R v_type=G type=uw num_elts=256 alias=<%1,0>\n.decl WH v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
  ".decl WB v_type=G type=ub num_elts=512 alias=<%0,0>\n"                                                      \
  ".decl X v_type=G type=hf num_elts=256 align=GRFx2\n.decl XW v_type=G type=uw num_elts=256 alias=<X,0>\n" \
  ".decl XB v_type=G type=ub num_elts=512 alias=<X,0>\n"
// IQ4_XS: the table as a cubic
#define G_DECC \
    ".decl C1 v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl C2 v_type=G type=hf num_elts=32 alias=<%3,0>\n" \
    ".decl C3 v_type=G type=hf num_elts=32 alias=<%4,0>\n"
#define G_JOIN(w, p) "mov (M1_NM, 32) WB(" w ",1)<2> XB(" p ",0)<2;1,0>\n"
// (four chains of dependent instructions a register: side by side, so that a thread need not wait for each result
//  before it can go on)
#define G_SH(v, r, op, n) op " (M1_NM, 32) XW(" v ",0)<1> R(" r ",0)<1;1,0> " n ":uw\n"
#define G_BF(v, s) "bfn.xF8 (M1_NM, 32) XW(" v ",0)<1> " s "<1;1,0> 0xF0:uw 0x5400:uw\n"
#define G_AD(y) "add (M1_NM, 32) X(" y ",0)<1> X(" y ",0)<1;1,0> 0xD47F:hf\n"
#define G_M1(y, p) "mad (M1_NM, 32) X(" p ",0)<1> X(" y ",0)<1;1,0> C3(0,0)<1;1,0> C2(0,0)<1;1,0>\n"
#define G_M2(y, p) "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> C1(0,0)<1;1,0>\n"
#define G_M3(d, y, p) "mad (M1_NM, 32) " d "<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> 0x6600:hf\n"
#define G_REG(r, w, w4)                                                                                        \
  G_SH("0", r, "shl", "0x4") G_SH("2", r, "shr", "0x4") G_SH("6", r, "shr", "0x8")                             \
  G_BF("4", "R(" r ",0)") G_BF("0", "XW(0,0)") G_BF("2", "XW(2,0)") G_BF("6", "XW(6,0)")                       \
  G_AD("4") G_AD("0") G_AD("2") G_AD("6")                                                                      \
  G_M1("4", "5") G_M1("0", "1") G_M1("2", "3") G_M1("6", "7")                                                  \
  G_M2("4", "5") G_M2("0", "1") G_M2("2", "3") G_M2("6", "7")                                                  \
  G_M3("WH(" w4 ",0)", "4", "5") G_M3("WH(" w ",0)", "0", "1") G_M3("X(3,0)", "2", "3") G_M3("X(7,0)", "6", "7") \
  G_JOIN(w, "3") G_JOIN(w4, "7")
#define G_DEC0(w, r, h, f, ib) { const uint3 m_ = g_m(h, ib, f); __asm__ volatile(XE_DECL G_DECC               \
  G_REG("0", "0", "4") G_REG("1", "1", "5") G_REG("2", "2", "6") G_REG("3", "3", "7") "}\n" :: "rw"(w), "rw"(r), \
      "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
#define G_DEC1(w, r, h, f, ib) { const uint3 m_ = g_m(h, ib, f); __asm__ volatile(XE_DECL G_DECC               \
  G_REG("4", "0", "4") G_REG("5", "1", "5") G_REG("6", "2", "6") G_REG("7", "3", "7") "}\n" :: "rw"(w), "rw"(r), \
      "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
// Q4_K: 16 + q, times the scale, less the min
#define D_DECC ".decl M v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl O v_type=G type=hf num_elts=32 alias=<%3,0>\n"
#define D_1(p) "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> M(0,0)<1;1,0> O(0,0)<1;1,0>\n"
// (two words of codes, four chains; s0, s1: the shifts of values 0 and 1)
#define D_SH(v, r, op, n) op " (M1_NM, 32) XW(" v ",0)<1> R(" r ",0)<1;1,0> " n ":uw\n"
#define D_BF(v) "bfn.xF8 (M1_NM, 32) XW(" v ",0)<1> XW(" v ",0)<1;1,0> 0x3C0:uw 0x4C00:uw\n"
#define D_TWO(w, w1, op0, n0, op1, n1)                                                                         \
  D_SH("0", w, op0, n0) D_SH("1", w, op1, n1) D_SH("2", w1, op0, n0) D_SH("3", w1, op1, n1)                    \
  D_BF("0") D_BF("1") D_BF("2") D_BF("3") D_1("0") D_1("1") D_1("2") D_1("3")                                  \
  "add (M1_NM, 32) WH(" w ",0)<1> X(0,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) X(1,0)<1> X(1,0)<1;1,0> 0x6600:hf\n" \
  "add (M1_NM, 32) WH(" w1 ",0)<1> X(2,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) X(3,0)<1> X(3,0)<1;1,0> 0x6600:hf\n" \
  "mov (M1_NM, 32) WB(" w ",1)<2> XB(1,0)<2;1,0>\nmov (M1_NM, 32) WB(" w1 ",1)<2> XB(3,0)<2;1,0>\n"
#define D_ALL4(op0, n0, op1, n1) D_TWO("0", "1", op0, n0, op1, n1) D_TWO("2", "3", op0, n0, op1, n1) D_TWO("4", "5", \
    op0, n0, op1, n1) D_TWO("6", "7", op0, n0, op1, n1)
#define D_LOW D_ALL4("shl", "0x6", "shr", "0x2")
#define D_HIGH D_ALL4("shl", "0x2", "shr", "0x6")
#define D_DEC0(w, r, h, f, ib) { const uint2 m_ = d_m(h, ib, f); \
    __asm__ volatile(XE_DECL D_DECC D_LOW "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }
#define D_DEC1(w, r, h, f, ib) { const uint2 m_ = d_m(h, ib, f); \
    __asm__ volatile(XE_DECL D_DECC D_HIGH "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }

// ---- the sums, inputs (from local memory: 16 slots by 32 values a message) and products
#define XE_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n"                   \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define XE_HEX(g) XE_HEX_(g)
#define XE_HEX_(g) XE_HEX##g
#define XE_HEX0 "0x0"
#define XE_HEX2 "0x200"
#define XE_HEX4 "0x400"
#define XE_HEX6 "0x600"
#define XE_ASK1(g, g1, w) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" XE_HEX(g) "]:a32\n" \
    : "=rw"(a##g) : "rw"(ap));
#define XE_ASK(g, g1, \
    w) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" XE_HEX(g) "]:a32\n" :: "rw"(a##g), "rw"(ap));
#define XE_MUL(cx, cy, g, w)                                                                                   \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                              \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n" "}\n"                                          \
          :: "rw"(cx), "rw"(cy), "rw"(a##g), "rw"(w));
#define XE_LO(g, g1, w) XE_MUL(c##g, c##g1, g, w)
#define XE_HI(g, g1, w) XE_MUL(d##g, d##g1, g, w)
#define XE_G2(M, x) M(0, 1, x)
#define XE_G4(M, x) XE_G2(M, x) M(2, 3, x)
#define XE_G6(M, x) XE_G4(M, x) M(4, 5, x)
#define XE_G8(M, x) XE_G6(M, x) M(6, 7, x)
#define XE_BOTH2 XE_G2(XE_LO, wa) XE_G2(XE_HI, wb)
#define XE_BOTH4 XE_G4(XE_LO, wa) XE_G4(XE_HI, wb)
#define XE_BOTH6 XE_G6(XE_LO, wa) XE_G6(XE_HI, wb)
#define XE_BOTH8 XE_G8(XE_LO, wa) XE_G8(XE_HI, wb)
#define XE_ACCS int8 c0, int8 c1, int8 c2, int8 c3, int8 c4, int8 c5, int8 c6, int8 c7, int8 d0, int8 d1, int8 d2, \
    int8 d3, int8 d4, int8 d5, int8 d6, int8 d7
#define XE_REFS c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
#define XE_DECLS int8 c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;                          \
  XE_DEF(c0) XE_DEF(c1) XE_DEF(c2) XE_DEF(c3) XE_DEF(c4) XE_DEF(c5) XE_DEF(c6) XE_DEF(c7)                      \
  XE_DEF(d0) XE_DEF(d1) XE_DEF(d2) XE_DEF(d3) XE_DEF(d4) XE_DEF(d5) XE_DEF(d6) XE_DEF(d7)
// P: the part, G (gate and up) or D (down): its codes' first dword SBQ, a superblock's dwords SBD, a row's values KK,
// its header's type and size
#define XE_TILEG(NAME, P, G, KK, SBQ, SBD, HDR, HN)                                                            \
  inline __attribute__((always_inline)) void NAME##G(__global const uchar* pa, __global const uchar* pb, uint ap, \
      const float ia, const float ib, XE_ACCS) { \
    ushort16 a0, a2, a4, a6;                                                                                   \
    int8 wa, wb;                                                                                               \
    uint8 ra, rb;                                                                                              \
    HDR ha = 0, hb = 0, na, nb;                                                                                \
    float fa_ = 0, fb_ = 0;                                                                                    \
    int x = 0, xq = SBQ;                                                                                       \
    XE_LD1(na, pa, x, HN) XE_LD1(nb, pb, x, HN) XE_LD1(ra, pa, xq, "64") XE_LD1(rb, pb, xq, "64")              \
    XE_G##G(XE_ASK1, 0)                                                                                        \
    XE_DEF(wa) XE_DEF(wb)                                                                                      \
    __attribute__((opencl_unroll_hint(P##_UN))) for (int t = 0; t < KK / 64; ++t) {                            \
      const int i2 = 2 * (t & 3);                                                                              \
      if (i2 == 0) {                                                                                           \
        ha = na, hb = nb, fa_ = P##_dd(ha) * ia, fb_ = P##_dd(hb) * ib, x += SBD;                              \
        XE_LD1(na, pa, x, HN) XE_LD1(nb, pb, x, HN)                                                            \
      }                                                                                                        \
      P##_DEC0(wa, ra, ha, fa_, i2) P##_DEC0(wb, rb, hb, fb_, i2)                                              \
      XE_BOTH##G ap += SS; XE_G##G(XE_ASK, 0)                                                                  \
      P##_DEC1(wa, ra, ha, fa_, i2 + 1) P##_DEC1(wb, rb, hb, fb_, i2 + 1)                                      \
      xq += i2 == 6 ? 8 + SBQ : 8;                                                                             \
      XE_LD(ra, pa, xq, "64") XE_LD(rb, pb, xq, "64")                                                          \
      XE_BOTH##G ap += SS; if (t + 1 < KK / 64) { XE_G##G(XE_ASK, 0) }                                         \
    }                                                                                                          \
  }
#define G_UN 1
#define D_UN 4
#define G_dd g_d
#define D_dd d_d
XE_TILEG(xe_gu, G, 2, EK, 2, G_SBD, uint2, "16")
XE_TILEG(xe_gu, G, 4, EK, 2, G_SBD, uint2, "16")
XE_TILEG(xe_gu, G, 6, EK, 2, G_SBD, uint2, "16")
XE_TILEG(xe_gu, G, 8, EK, 2, G_SBD, uint2, "16")
XE_TILEG(xe_dn, D, 2, FK, 4, D_SBD, uint4, "32")
XE_TILEG(xe_dn, D, 4, FK, 4, D_SBD, uint4, "32")
XE_TILEG(xe_dn, D, 6, FK, 4, D_SBD, uint4, "32")
XE_TILEG(xe_dn, D, 8, FK, 4, D_SBD, uint4, "32")
#define XE_RUN(NAME, ap) if (nr > 48) NAME##8(pa, pb, ap, 1.0f / xa, 1.0f / xb, XE_REFS); \
    else if (nr > 32) NAME##6(pa, pb, ap, 1.0f / xa, 1.0f / xb, XE_REFS); \
  else if (nr > 16) NAME##4(pa, pb, ap, 1.0f / xa, 1.0f / xb, XE_REFS); else NAME##2(pa, pb, ap, 1.0f / xa, 1.0f / xb, \
      XE_REFS);
#define XE_FLT(v, c)                                                                                           \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));

#define XE_EACH8(i) _Pragma("unroll") for (int i = 0; i < 8; ++i)
// silu(gate) up of 8 slots (o##g: 8 slots by 16 outputs), kept
#define XE_ACT(g, g1, x) XE_ACT1(g) XE_ACT1(g1)
#define XE_ACT1(g)                                                                                             \
  {                                                                                                            \
    float8 v, u;                                                                                               \
    XE_FLT(v, c##g) XE_FLT(u, d##g)                                                                            \
    XE_EACH8(i) {                                                                                              \
      const float fi = sub_group_broadcast(((float*)&fs4)[(g * 8 + i) / 16], (g * 8 + i) % 16);                \
      const float g_ = ((float*)&v)[i] * (xa * fi);                                                            \
      ((ushort*)&o##g)[i] = as_ushort(convert_half(g_ * (((float*)&u)[i] * (xb * fi)) * native_recip(1.0f \
          + native_exp(-g_)))); \
    }                                                                                                          \
  }
#define XE_MAX(g, g1, x) XE_MAX1(g) XE_MAX1(g1)
#define XE_MAX1(g)                                                                                             \
  XE_EACH8(i) { const half m_ = sub_group_reduce_max(fabs(as_half(((ushort*)&o##g)[i]))); if (lane == (g * 8 \
      + i) % 16) ((half*)&mx)[(g * 8 + i) / 16] = m_; }
// the down projection's input: a thread's 16 values of each slot
#define XE_INT8(g, g1, x) XE_INT81(g) XE_INT81(g1)
#define XE_INT81(g)                                                                                            \
  XE_EACH8(i) {                                                                                                \
    const float r_ = sub_group_broadcast(((float*)&rs)[(g * 8 + i) / 16], (g * 8 + i) % 16);                   \
    intel_sub_group_block_write_uc(hq + (g * 8 + i) * 32, \
        as_uchar(convert_char_rte(convert_float(as_half(((ushort*)&o##g)[i])) * r_))); \
  }
#define XE_ST8(o, x, \
    y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0,0xFFF,0xFFFFFF,0xFFF,%1,%2] %3:d16.32x8nn\n" :: \
    "rw"((ulong)out), "rw"(x), "rw"(y), "rw"(o));
#define XE_OUT(g, g1, x) XE_OUT1(g) XE_OUT1(g1)
#define XE_OUT1(g)                                                                                             \
  if (g * 8 < nr) {                                                                                            \
    float8 v, u;                                                                                               \
    ushort16 o;                                                                                                \
    const int h = min(8, nr - g * 8), y = r0 + g * 8;                                                          \
    XE_FLT(v, c##g) XE_FLT(u, d##g)                                                                            \
    XE_EACH8(i) {                                                                                              \
      const float fi = sub_group_broadcast(((float*)&fo)[(g * 8 + i) / 16], (g * 8 + i) % 16);                 \
      ((ushort*)&o)[2 * i] = as_ushort(convert_half(((float*)&v)[i] * (xa * fi))), ((ushort*)&o)[2 * i + 1] = \
          as_ushort(convert_half(((float*)&u)[i] * (xb * fi))); \
    }                                                                                                          \
    if (h == 8) { XE_ST8(o, x0, y) }                                                                           \
    else _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < h) intel_sub_group_block_write_us2(out + (size_t)(y \
        + i) * EK + x0, (ushort2)(((ushort*)&o)[2 * i], ((ushort*)&o)[2 * i + 1])); \
  }

// the slots' tokens' scales, asked for at the tile's start: they come while the inputs do
#define XE_FS float4 fs4; _Pragma("unroll") for (int j = 0; j < 4; ++j) ((float*)&fs4)[j] = fa[XE_TOK(min(j * 16 \
    + lane, nr - 1) + r0)];
// step 1: a slot's or token's row into local memory at one scale, two a thread
#define XE_GATHER                                                                                              \
    if (2 * th < nr) {                                                                                         \
      const int k0 = XE_TOK(r0 + 2 * th), k1 = XE_TOK(r0 + min(2 * th + 1, nr - 1));                           \
      __global const ushort *q0 = (__global const ushort*)(aq + (size_t)k0 * EK), *q1 = (__global const ushort*)(aq \
          + (size_t)k1 * EK); \
      ushort16 v0[4], v1[4];                                                                                   \
      half16 s0[4], s1[4];                                                                                     \
      _Pragma("unroll") for (int c = 0; c < 4; ++c)                                                            \
        v0[c] = intel_sub_group_block_read_us16(q0 + c * 256), v1[c] = intel_sub_group_block_read_us16(q1 + c * 256), \
        s0[c] = vload16(0, rt + (size_t)k0 * (EK / 32) + c * 16), s1[c] = vload16(0, rt + (size_t)k1 * (EK / 32) + c \
            * 16); \
      _Pragma("unroll") for (int c = 0; c < 4; ++c)                                                            \
        _Pragma("unroll") for (int j = 0; j < 16; ++j)                                                         \
          intel_sub_group_block_write_us2((__local ushort*)(sl + (c * 16 + j) * SS + th * 64),                 \
                                          (ushort2)(xe_rq(((ushort*)&v0[c])[j], ((half*)&s0[c])[j]), \
                                              xe_rq(((ushort*)&v1[c])[j], ((half*)&s1[c])[j]))); \
    }
// step 3: everybody done with the inputs, the slots' largest values from all threads, the rows in int8 over the inputs
#define XE_SCALES                                                                                              \
    half4 mx = 0.0h;                                                                                           \
    XE_G8(XE_MAX, 0)                                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
    intel_sub_group_block_write_us4((__local ushort*)(sl + th * 128), as_ushort4(mx));                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
    _Pragma("unroll") for (int j = 0; j < 32; ++j) mx = fmax(mx, \
        as_half4(intel_sub_group_block_read_us4((__local ushort*)(sl + j * 128)))); \
    const float4 am = fmax(convert_float4(mx), 1e-7f), rs = 127.0f / am;                                       \
    __local uchar* hq = sl + 4096 + (th / 2) * SS + (th & 1) * 16;                                             \
    XE_G8(XE_INT8, 0)

inline ushort xe_rq(ushort q, half r) { return as_ushort(convert_char2_rte(convert_half2(as_char2(q)) * r)); }

#ifndef XE_SH
#define XE_TOK(s) ix[s]
// xaddr: the experts' records, xo0 / xo1 / xo2 where the gate, the up, the down start in one; tiles: their number, then
// expert, first slot, slots; aq [token][EK] int8 with parts rt [token][EK / 32] of the token's scale fa; ix [slot] its
// token, fb [slot] its weight; xs: the rows' scales
// (moe_xm.cl xm_rows): gate and up [expert][2][FK], then down [expert][EK]; out [slot][EK] halves. grid (cores * 512),
//  local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xe_mm(__global const ulong* xaddr, int xo0, int xo1, int xo2, __global const int* tiles,
    __global const uchar* aq, __global const half* rt,
                    __global const float* fa, __global const int* ix, __global const float* fb,
                        __global const ushort* xs, __global const ushort* xsd,
                    __global ushort* out) {
  __local uchar sl[TS * EK] __attribute__((aligned(64)));
  const int th = get_sub_group_id(), lane = get_sub_group_local_id(), ng = get_num_groups(0), nt = tiles[0];
  const uint sb = (uint)(ulong)sl;
  __attribute__((opencl_unroll_hint(1))) for (int ti = get_group_id(0); ti < nt; ti += ng) {
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2];
    __global const uchar* rec = (__global const uchar*)xaddr[e];
    XE_FS
    float4 fb4;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) ((float*)&fb4)[j] = fb[min(j * 16 + lane, nr - 1) + r0];
    XE_GATHER
    barrier(CLK_LOCAL_MEM_FENCE);
    // ---- 2: gate and up
    ushort8 o0, o1, o2, o3, o4, o5, o6, o7;
    {
      const int x0 = th * 16;
      __global const uchar *pa = rec + xo0 + (size_t)x0 * (EK / 256 * G_SBD * 4), *pb = rec + xo1 + (size_t)x0
          * (EK / 256 * G_SBD * 4);
      __global const ushort* xp = xs + (size_t)e * 2 * FK + x0;
      const float xa = convert_float(as_half(intel_sub_group_block_read_us(xp))) * (1.0f / 4096.0f), xb =
          convert_float(as_half(intel_sub_group_block_read_us(xp + FK))) * (1.0f / 4096.0f);
      XE_DECLS
      XE_RUN(xe_gu, sb)
      XE_G8(XE_ACT, 0)
    }
    XE_SCALES
    const float4 fo = am * (1.0f / 127.0f) * fb4;
    barrier(CLK_LOCAL_MEM_FENCE);
    // ---- 4: down
    __attribute__((opencl_unroll_hint(1))) for (int b = 2 * th; b < 2 * th + 2; ++b) {
      const int x0 = b * 32;
      __global const uchar *pa = rec + xo2 + (size_t)x0 * (FK / 256 * D_SBD * 4), *pb = pa + 16 * (FK / 256 * D_SBD
          * 4);
      const ushort2 xv = intel_sub_group_block_read_us2(xsd + (size_t)e * EK + x0);
      const float xa = convert_float(as_half(xv.x)) * (1.0f / 4096.0f), xb = convert_float(as_half(xv.y))
          * (1.0f / 4096.0f);
      XE_DECLS
      XE_RUN(xe_dn, sb + 4096)
      XE_G8(XE_OUT, 0)
    }
    barrier(CLK_LOCAL_MEM_FENCE);  // (the next tile's inputs go over this one's)
  }
}
#else
#define XE_TOK(s) (s)
#endif

#ifdef XE_SH
// ---- The shared expert of a chunk the same way (ARC_MOE_XS): every token's, 64 tokens a tile. Its file has Q8_0 rows,
// a scale every 32 values; the products want one a row, so its three matrices are staged once a chunk:
// raw [N][S][68 dwords] (8 half scales, 256 values) to w [N / 16][S * 8 pieces of 32][8 words][16 rows] at one scale a
// row, sc [N]. grid (N), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xs_stage(__global const uint* raw, int S, __global uint* w, __global float* sc) {
  __global const uint* p = raw + (size_t)get_global_id(0) * S * 68;
  w += (size_t)get_group_id(0) * S * 8 * 128;
  float m = 1e-30f;
  __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < S; ++s) {
    const uint4 h = vload4(0, p + s * 68);
    _Pragma("unroll") for (int b = 0; b < 8; ++b) {
      const uint8 v = vload8(0, p + s * 68 + 4 + b * 8);
      uchar4 a = 0;
      _Pragma("unroll") for (int j = 0; j < 8; ++j) a = max(a, abs(as_char4(((uint*)&v)[j])));
      const uchar2 c = max(a.lo, a.hi);
      m = fmax(m, fabs(xe_half(((uint*)&h)[b / 2] >> (16 * (b & 1)))) * convert_float(max(c.x, c.y)));
    }
  }
  const float d = m * (1.0f / 127.0f), r = 1.0f / d;
  intel_sub_group_block_write((__global uint*)sc + get_group_id(0) * 16, as_uint(d));
  __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < S; ++s) {
    const uint4 h = vload4(0, p + s * 68);
    _Pragma("unroll") for (int b = 0; b < 8; ++b) {
      const uint8 v = vload8(0, p + s * 68 + 4 + b * 8);
      const float f = xe_half(((uint*)&h)[b / 2] >> (16 * (b & 1))) * r;
      uint8 o;
      _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&o)[j] =
          as_uint(convert_char4_rte(convert_float4(as_char4(((uint*)&v)[j])) * f));
      intel_sub_group_block_write8(w + (s * 8 + b) * 128, o);
    }
  }
}

// (the staged rows as they are: 32 values of 16 rows a message)
#define XS_TILEG(G)                                                                                            \
  inline __attribute__((always_inline)) void xs_tile##G(__global const uchar* pa, __global const uchar* pb, uint ap, \
      const int nk, XE_ACCS) { \
    ushort16 a0, a2, a4, a6;                                                                                   \
    int8 wa, wb;                                                                                               \
    XE_LD1(wa, pa, 0, "64") XE_LD1(wb, pb, 0, "64")                                                            \
    XE_G##G(XE_ASK1, 0)                                                                                        \
    __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < nk; ++k) {                                      \
      const int more = k + 1 < nk;                                                                             \
      XE_BOTH##G                                                                                               \
      ap += more ? SS : 0, pa += more ? 512 : 0, pb += more ? 512 : 0;                                         \
      XE_LD(wa, pa, 0, "64") XE_LD(wb, pb, 0, "64")                                                            \
      XE_G##G(XE_ASK, 0)                                                                                       \
    }                                                                                                          \
  }
XS_TILEG(2)
XS_TILEG(4)
XS_TILEG(6)
XS_TILEG(8)
#define XS_RUN(ap, nk) if (nr > 48) xs_tile8(pa, pb, ap, nk, XE_REFS); else if (nr > 32) xs_tile6(pa, pb, ap, nk, \
    XE_REFS); \
  else if (nr > 16) xs_tile4(pa, pb, ap, nk, XE_REFS); else xs_tile2(pa, pb, ap, nk, XE_REFS);

// aq, rt, fa: as xe_mm's; wg, wu, wd: the staged gate, up and down rows, their scales sg, su, sd; out [token][EK]
// halves. grid (cores * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xs_mm(__global const uchar* aq, __global const half* rt, __global const float* fa, int T,
    __global const uchar* wg, __global const uchar* wu,
                    __global const uchar* wd, __global const uint* sg, __global const uint* su, __global const uint* sd,
                        __global ushort* out) {
  __local uchar sl[TS * EK] __attribute__((aligned(64)));
  const int th = get_sub_group_id(), lane = get_sub_group_local_id(), ng = get_num_groups(0), nt = (T + TS - 1) / TS;
  const uint sb = (uint)(ulong)sl;
  __attribute__((opencl_unroll_hint(1))) for (int ti = get_group_id(0); ti < nt; ti += ng) {
    const int r0 = ti * TS, nr = min(TS, T - r0);
    XE_FS
    XE_GATHER
    barrier(CLK_LOCAL_MEM_FENCE);
    ushort8 o0, o1, o2, o3, o4, o5, o6, o7;
    {
      __global const uchar *pa = wg + (size_t)th * 16 * EK, *pb = wu + (size_t)th * 16 * EK;
      const float xa = as_float(intel_sub_group_block_read(sg + th * 16)), xb = as_float(intel_sub_group_block_read(su
          + th * 16));
      XE_DECLS
      XS_RUN(sb, EK / 32)
      XE_G8(XE_ACT, 0)
    }
    XE_SCALES
    float4 fo = am * (1.0f / 127.0f);
    barrier(CLK_LOCAL_MEM_FENCE);
    __attribute__((opencl_unroll_hint(1))) for (int b = 2 * th; b < 2 * th + 2; ++b) {
      const int x0 = b * 32;
      __global const uchar *pa = wd + (size_t)x0 * FK, *pb = pa + 16 * FK;
      const float xa = as_float(intel_sub_group_block_read(sd + x0)), xb = as_float(intel_sub_group_block_read(sd + x0
          + 16));
      XE_DECLS
      XS_RUN(sb + 4096, FK / 32)
      XE_G8(XE_OUT, 0)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
#endif
