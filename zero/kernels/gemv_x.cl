// The drafter's Q8_0 products over 9-16 rows on XMX (zero/gemm/strategies/gemv_x.h, ARC_GEMV_X, 2026-12-29), in
// gemv_mt's place: C[t * ldc + c_off + n] (+)= the raw row n times token t's int8 activations.
//
// The weights are DPAS's operand a, the tokens' activations operand b, a token a lane. A Q8_0 superblock (8 f16 scales,
// then 8 blocks of 32 int8, 272 bytes) lies in the file as operand a needs it: a block read a row, no transpose, no
// shuffle, no local memory. gemv_mt reads 16 tokens' activations for each weight row; here R rows share one read.
//
// -DSG=8 / 16: the lanes DPAS takes (Alchemist, the 140T; Xe2 / Xe3). -DRG: groups of 8 rows a sub-group, R = 8 RG.
// -DKS: the sub-groups that share a tile's superblocks, their sums added at the end. -DTILE_EMU: DPAS emulated.
// aq and asc hold 16 padded rows (M = 16): the rows from T on are read and not stored. The integer sums are gemv_mt's;
// the f32 ones run in another order, so not bit for bit: the drafts only, which the model's own pass checks.
// grid (KS x SG x ceil(N / R)), local (KS x SG). K a multiple of 256. kernels/gemm/tile.h.cl in front.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define GX_R (8 * RG)
#define GX_SB 272  // (a superblock's bytes)
#if SG == 8
#define GX_TG 2  // (groups of SG tokens)
#define GX_ROW uint4
#define GX_READ(p) intel_sub_group_block_read4((__global const uint*)(p))
#define GX_A(q, i) as_int((q)[i])
#define GX_AT int8
#ifdef TILE_EMU
inline int8 gx_mad(int8 a, int8 b) {
  const int ar[8] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7};
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  int c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      c[r] += dot_4x8packed_ss_int(as_uint(intel_sub_group_shuffle(ar[r], k)), as_uint(bw[k]));
  return (int8)(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}
#else
#define gx_mad(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (int8)(0))
#endif
#else
#define GX_TG 1
#define GX_ROW ushort4
#define GX_READ(p) intel_sub_group_block_read_us4((__global const ushort*)(p))
#define GX_A(q, i) as_short((q)[i])
#define GX_AT short8
#define gx_mad(a, b) tile_i8_r8((a), (b), (int8)(0))
#endif

__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(KS * SG, 1, 1)))
__kernel void gemv_q8x(__global const uchar* restrict raw, int N, int K, __global const char* restrict aq,
                       __global const float* restrict asc, int T, __global float* restrict C, int ldc, int c_off,
                       int accumulate) {
  __local float part[KS][GX_TG * GX_R][SG];
  const int lane = get_sub_group_local_id(), ks = get_sub_group_id(), n0 = get_group_id(0) * GX_R, nsb = K / 256;
  float acc[GX_TG][GX_R];
#pragma unroll
  for (int g = 0; g < GX_TG; ++g)
#pragma unroll
    for (int r = 0; r < GX_R; ++r) acc[g][r] = 0.0f;
  for (int s = ks; s < nsb; s += KS) {
    float d[GX_R];  // (row r's scale of block l on lane l)
#pragma unroll
    for (int r = 0; r < GX_R; ++r)
      d[r] = convert_float(as_half(intel_sub_group_block_read_us(
          (__global const ushort*)(raw + ((size_t)min(n0 + r, N - 1) * nsb + s) * GX_SB))));
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // (four blocks a read)
      GX_ROW q[GX_R];
#pragma unroll
      for (int r = 0; r < GX_R; ++r)
        q[r] = GX_READ(raw + ((size_t)min(n0 + r, N - 1) * nsb + s) * GX_SB + 16 + 128 * h);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ib = 4 * h + i, b = 8 * s + ib;
#pragma unroll
        for (int g = 0; g < GX_TG; ++g) {
          const int t = g * SG + lane;
          const int8 bm = as_int8(vload8(0, (__global const uint*)(aq + (size_t)t * K + 32 * b)));
          const float sa =
              as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)b * 16 + g * SG)));
#pragma unroll
          for (int v = 0; v < RG; ++v) {
            const int r0 = 8 * v;
            const GX_AT am = (GX_AT)(GX_A(q[r0], i), GX_A(q[r0 + 1], i), GX_A(q[r0 + 2], i), GX_A(q[r0 + 3], i),
                                     GX_A(q[r0 + 4], i), GX_A(q[r0 + 5], i), GX_A(q[r0 + 6], i), GX_A(q[r0 + 7], i));
            const int8 c = gx_mad(am, bm);
#pragma unroll
            for (int r = 0; r < 8; ++r)
              acc[g][r0 + r] += sa * sub_group_broadcast(d[r0 + r], ib) * convert_float(c[r]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < GX_TG; ++g)
#pragma unroll
    for (int r = 0; r < GX_R; ++r) part[ks][g * GX_R + r][lane] = acc[g][r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = ks; r < GX_R; r += KS)
#pragma unroll
    for (int g = 0; g < GX_TG; ++g) {
      const int n = n0 + r, t = g * SG + lane;
      float v = 0.0f;
#pragma unroll
      for (int k = 0; k < KS; ++k) v += part[k][g * GX_R + r][lane];
      if (n < N && t < T) {
        __global float* dst = C + (size_t)t * ldc + c_off + n;
        *dst = accumulate ? *dst + v : v;
      }
    }
}
