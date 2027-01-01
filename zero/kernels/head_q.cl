// Two-step Walsh-Hadamard RaBitQ output head (zero/engine_headq.h, ARC_HEAD2=1):
//   - Coarse pass (hq_in + hq_score + hq_pick, compiled with rot.cl in front): scores every token using a
//     2-bit (main head) or 1-bit (draft head, BITS=1) rotated RaBitQ copy via 16-lane sub-group DP4a,
//     then selects up to MX highest candidates in a single race-free work-group per row.
//   - Exact pass (hq_exact, compiled with -DHEADQ_EXACT and decode.cl's decode32 preamble in front): re-scores
//     the picked candidates directly from the model's quantized rows (all 24 GGML types supported by decode32)
//     against the float hidden state.
// Reference: Gao & Long, "RaBitQ", 2024 (https://arxiv.org/abs/2405.12497). Walsh-Hadamard rotation, 2-bit main
// head, DP4a kernels, universal decode32 exact pass, and two-phase boundary-bin pick are InferZero's.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef K
#define K 2048
#endif
#define BINS 1024
#ifndef BITS
#define BITS 2
#endif
#ifndef NT
#define NT 1
#endif
#ifndef MX
#define MX 512
#endif

#ifdef SOFTCAP
#define HQ_OUT(v) ((float)(SOFTCAP) * tanh((v) * (1.0f / (float)(SOFTCAP))))
#else
#define HQ_OUT(v) (v)
#endif

#ifndef HEADQ_EXACT
// ---- Coarse scoring pass (requires rot.cl prepended by Engine::kernel_source)

inline int hq_bin(float z) {
  return clamp(convert_int((z + 64.0f) * 8.0f), 0, BINS - 1);
}

// x [t][K] floats -> rotated int8 qa [t][K] with one scale as [t] and sum sa [t].
// grid (16 * K / HB, NT), local (16 * K / HB, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_in(__global const float* x, __global uchar* qa, __global float* as, __global int* sa,
                    __global uint* n, __global uint* hist) {
  const int t = get_group_id(1), bk = get_sub_group_id(), l = get_sub_group_local_id();
  float v[ROT_NV];
  __global const float* p = x + (size_t)t * K + bk * HB + 4 * l;
  _Pragma("unroll") for (int r = 0; r < ROT_NV / 4; ++r) {
    const float4 f = vload4(0, p + 64 * r);
    v[4 * r] = f.s0, v[4 * r + 1] = f.s1, v[4 * r + 2] = f.s2, v[4 * r + 3] = f.s3;
  }
  rot_block(v);
  const float m = fmax(work_group_reduce_max(rot_amax(v)), 1e-30f), r = 127.0f / m;
  int s = 0;
  __global uchar* o = qa + (size_t)t * K + bk * HB;
  _Pragma("unroll") for (int i = 0; i < ROT_NV; ++i) {
    const int q = convert_int_rte(v[i] * r);
    s += q;
#if BITS == 1
    o[(i / 4) * 64 + (l / 8) * 32 + ((l % 2) * 4 + i % 4) * 4 + (l % 8) / 2] = (uchar)(q & 255);
#else
    o[(i / 4) * 64 + (l / 4) * 16 + (i % 4) * 4 + l % 4] = (uchar)(q & 255);
#endif
  }
  s = work_group_reduce_add(s);
  if (bk == 0 && l == 0) as[t] = rot_scale(m), sa[t] = s, n[t] = 0;
  for (int i = get_local_id(0); i < BINS; i += get_local_size(0)) hist[t * BINS + i] = 0;
}

// Coarse logits lg [t][ldc] for rows [0, v_valid) and histogram hist [t][BINS].
// w2 [Np/16][K*BITS/32][16], rs [Np]. grid (groups * 512), local 512.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_score(__global const uint* w2, __global const float* rs, __global const uint* qa,
                       __global const float* as, __global const int* sa, __global float* lg,
                       __global uint* hist, int v_valid, int ldc) {
  __local uint lh[NT * BINS];
  const int L = get_local_size(0), nsg = get_num_sub_groups(), ng = get_num_groups(0);
  const int lane = get_sub_group_local_id();
  const int ngroups = (v_valid + 15) / 16;
  for (int i = get_local_id(0); i < NT * BINS; i += L) lh[i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  float at[NT], st[NT];
  _Pragma("unroll") for (int t = 0; t < NT; ++t)
    at[t] = 2.0f * as[t], st[t] = (BITS == 1 ? 0.5f : 1.5f) * sa[t];
  for (int g = get_group_id(0) + get_sub_group_id() * ng; g < ngroups; g += ng * nsg) {
    int acc[NT];
    _Pragma("unroll") for (int t = 0; t < NT; ++t) acc[t] = 0;
#if BITS == 1
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < K / 256; ++c) {
      const uint8 w = intel_sub_group_block_read8(w2 + ((size_t)g * (K / 256) + c) * 128);
      uint4 a[NT];
      _Pragma("unroll") for (int t = 0; t < NT; ++t)
        a[t] = intel_sub_group_block_read4(qa + (size_t)t * (K / 4) + c * 64);
      _Pragma("unroll") for (int i = 0; i < 8; ++i)
        _Pragma("unroll") for (int j = 0; j < 8; ++j) {
          const uint u = (((const uint*)&w)[i] >> j) & 0x01010101u;
          _Pragma("unroll") for (int t = 0; t < NT; ++t)
            acc[t] += dot_4x8packed_us_int(u, sub_group_broadcast(((const uint*)&a[t])[i / 2], (i % 2) * 8 + j));
        }
    }
#else
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < K / 128; ++c) {
      const uint8 w = intel_sub_group_block_read8(w2 + ((size_t)g * (K / 128) + c) * 128);
      uint2 a[NT];
      _Pragma("unroll") for (int t = 0; t < NT; ++t)
        a[t] = intel_sub_group_block_read2(qa + (size_t)t * (K / 4) + c * 32);
      _Pragma("unroll") for (int i = 0; i < 8; ++i)
        _Pragma("unroll") for (int j = 0; j < 4; ++j) {
          const uint u = (((const uint*)&w)[i] >> (2 * j)) & 0x03030303u;
          _Pragma("unroll") for (int t = 0; t < NT; ++t)
            acc[t] += dot_4x8packed_us_int(u, sub_group_broadcast(((const uint*)&a[t])[i / 4], (i % 4) * 4 + j));
        }
    }
#endif
    const float r = as_float(intel_sub_group_block_read((__global const uint*)rs + g * 16));
    const bool full = g * 16 + 16 <= v_valid;
    const int row = g * 16 + lane;
    _Pragma("unroll") for (int t = 0; t < NT; ++t) {
      const float zr = (convert_float(acc[t]) - st[t]) * (at[t] * r);
      const float z = HQ_OUT(zr);
      if (full) {
        intel_sub_group_block_write((__global uint*)lg + (size_t)t * ldc + g * 16, as_uint(z));
        atomic_inc(&lh[t * BINS + hq_bin(z)]);
      } else if (row < v_valid) {
        lg[(size_t)t * ldc + row] = z;
        atomic_inc(&lh[t * BINS + hq_bin(z)]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = get_local_id(0); i < NT * BINS; i += L)
    if (lh[i]) atomic_add(&hist[i], lh[i]);
}

// Single race-free work-group per row t selects up to MX highest-bin candidates:
//   Pass 1 emits all rows with bin > cut_at (guaranteed <= MX, zero lost top tokens).
//   Pass 2 (after barrier, if ln < MX) fills remaining slots from boundary bin == cut_at.
// Handles v_valid <= MX and > MX ties in bin 1023 (z >= 63.875) cleanly.
// grid (512, NT), local (512, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_pick(__global const float* lg, __global const uint* hist, __global int* id,
                      __global uint* n, int v_valid, int ldc) {
  const int t = get_group_id(1), li = get_local_id(0), L = get_local_size(0);
  const int sg = get_sub_group_id(), nsg = get_num_sub_groups(), lane = get_sub_group_local_id();
  __local uint lh[BINS];
  __local uint ln;
  __local int cut_at;
  __local int all_fit;
  for (int i = li; i < BINS; i += L) lh[i] = hist[t * BINS + i];
  if (li == 0) ln = 0, cut_at = 0, all_fit = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    uint s = 0;
    int at = 0;
    int fit = 0;
    for (int b = BINS / 16 - 1; b >= 0; --b) {
      const uint v = intel_sub_group_block_read(lh + b * 16);
      const uint q = sub_group_reduce_add(v);
      if (s + q > (uint)MX) {
        const uint up = s + q - sub_group_scan_exclusive_add(v);
        at = b * 16 + sub_group_reduce_max(up > (uint)MX ? (int)lane : 0);
        break;
      }
      s += q;
      if (b == 0) fit = 1;
    }
    if (li == 0) cut_at = at, all_fit = fit;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int hi_bin = all_fit ? -1 : cut_at;
  const int full_blocks = v_valid / 128;
  __global const float* row_lg = lg + (size_t)t * ldc;
  if (all_fit || hi_bin + 1 < BINS) {
    for (int g = sg; g < full_blocks; g += nsg) {
      const float8 z = as_float8(intel_sub_group_block_read8((__global const uint*)row_lg + g * 128));
      _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        if (hq_bin(((const float*)&z)[i]) > hi_bin) {
          const uint at = atomic_inc(&ln);
          if (at < (uint)MX) id[t * MX + at] = g * 128 + i * 16 + lane;
        }
      }
    }
    for (int r = full_blocks * 128 + li; r < v_valid; r += L) {
      if (hq_bin(row_lg[r]) > hi_bin) {
        const uint at = atomic_inc(&ln);
        if (at < (uint)MX) id[t * MX + at] = r;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!all_fit && ln < (uint)MX) {
    for (int g = sg; g < full_blocks; g += nsg) {
      const float8 z = as_float8(intel_sub_group_block_read8((__global const uint*)row_lg + g * 128));
      _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        if (hq_bin(((const float*)&z)[i]) == cut_at) {
          const uint at = atomic_inc(&ln);
          if (at < (uint)MX) id[t * MX + at] = g * 128 + i * 16 + lane;
        }
      }
    }
    for (int r = full_blocks * 128 + li; r < v_valid; r += L) {
      if (hq_bin(row_lg[r]) == cut_at) {
        const uint at = atomic_inc(&ln);
        if (at < (uint)MX) id[t * MX + at] = r;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (li == 0) n[t] = min(ln, (uint)MX);
}

#else
// ---- Universal exact rescore pass (requires decode.cl decode32 preamble prepended by Engine::kernel_source)

// Re-scores picked candidates id[t][0..n[t]) directly from raw quantized rows (all 24 GGML types in decode32).
// Each work-group holds 4 sub-groups of 16 (local 64, 1); codebooks stage once per work-group.
// Each sub-group stages 2 superblocks into __local memory so decode32 reads SLM with minimal register pressure.
// LIST (NT=1): writes float2(score, as_float(row)) to lg[i] (or row=-1 when i >= n[t]).
// grid (((MX + 3) / 4) * 64, NT), local (64, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_exact(__global const uchar* w, __global const uint* tabs, __global const float* x,
                       __global const int* id, __global const uint* n, __global float* lg, int ldc) {
  const int wgs = get_local_size(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int t = get_group_id(1), i = get_group_id(0) * 4 + sg;
#ifdef GRID_OFF
  __local uint lgrid[GRID_N];
  for (int j = get_local_id(0); j < GRID_N; j += wgs) lgrid[j] = tabs[GRID_OFF + j];
  const uint* grid = lgrid;
#else
  const uint* grid = tabs;
#endif
#ifdef AUX_OFF
  __local uint laux[AUX_N];
  for (int j = get_local_id(0); j < AUX_N; j += wgs) laux[j] = tabs[AUX_OFF + j];
  const uint* aux = laux;
#else
  const uint* aux = tabs;
#endif
  __local uint sb_win[4][2 * (BBP / 4)];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i >= min((int)n[t], MX)) {
#ifdef LIST
    if (i < MX && lane == 0) vstore2((float2)(0.0f, as_float(-1)), i, lg);
#endif
    return;
  }
  const int row = id[t * MX + i];
  const int nsb = K / 256;
  __global const uchar* rp = w + (size_t)row * nsb * BBP;
  __global const float* xp = x + (size_t)t * K;
  __local uint* win = sb_win[sg];
  const int sb_idx = lane >> 3, ib = lane & 7;
  float s = 0.0f;
  for (int b = 0; b < nsb; b += 2) {
    const int cnt = min(2, nsb - b);
    const int words = cnt * (BBP / 4);
    __global const uint* sp = (__global const uint*)(rp + (size_t)b * BBP);
    for (int j = lane; j < words; j += 16) win[j] = sp[j];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    if (sb_idx < cnt) {
      uint wv[8];
      int sc0, sc1, mn0, mn1;
      float d, dmin;
      decode32((const uchar*)win + sb_idx * BBP, ib, grid, aux, wv, &sc0, &sc1, &mn0, &mn1, &d, &dmin);
      __global const float* xblk = xp + (size_t)(b + sb_idx) * 256 + ib * 32;
#ifdef NV16
      const float a0 = d, a1 = dmin, b0 = 0.0f, b1 = 0.0f;
#else
      const float a0 = d * (float)sc0, b0 = dmin * (float)mn0;
      const float a1 = d * (float)sc1, b1 = dmin * (float)mn1;
#endif
      _Pragma("unroll") for (int k = 0; k < 4; ++k) {
        const float4 xv = vload4(k, xblk);
        const float4 qv = convert_float4(as_char4(wv[k])) * a0 - b0;
        s += dot(qv, xv);
      }
      _Pragma("unroll") for (int k = 4; k < 8; ++k) {
        const float4 xv = vload4(k, xblk);
        const float4 qv = convert_float4(as_char4(wv[k])) * a1 - b1;
        s += dot(qv, xv);
      }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
  s = sub_group_reduce_add(s);
  s = HQ_OUT(s);
#ifdef LIST
  if (lane == 0) vstore2((float2)(s, as_float(row)), i, lg);
#else
  if (lane == 0) lg[(size_t)t * ldc + row] = s;
#endif
}
#endif
