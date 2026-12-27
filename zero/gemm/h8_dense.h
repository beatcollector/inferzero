// Which dense products of a MoE model's prompt take the wide H8 tile (ARC_H8_DENSE): one rule by model and by shape,
// for every GPU kind. A kind's defaults only say where it is on without the switch (zero/gemm/kind_defaults.h). A plain
// header without the runtime, so tests/test_h8_dense.cpp tries every model on any PC.
#pragma once

namespace gemm {

// the model, as far as the rule depends on it
struct H8DenseModel {
  bool moe = false;      // experts beside its dense products (a dense model has the presets instead)
  bool hc = false;       // Qwen4, Flash Next
  bool inkling = false;  // Inkling 2
  bool ds41 = false;     // DeepSeek-V4.1: its own attention and mixes, not on the shared products yet
  bool h8_ok = true;     // its accuracy class lets H8 run (h8_model_ok)
  bool gemma4 = false;   // Gemma 4, its dense sizes too
};

// Why the model does not take it; null: it does. two_pass: its products run in two int8 passes; two_planes: H8 has the
// weights and activations in two planes for them, measured for Qwen4 (its precise modes) and Gemma 4.
// KL against f32, code / prose, without -> with, Qwen3.6 35B-A3B on an A770 (2026-12-26): 480 tokens 0.0087 / 0.0052 ->
// 0.0099 / 0.0073, 2,048 tokens 0.0135 / 0.0070 -> 0.0108 / 0.0099. NemoChonk: not measured yet
inline const char* h8_dense_refused(const H8DenseModel& m, bool two_pass, bool two_planes) {
  return !m.moe && !m.hc && !m.inkling && !m.gemma4 ? "for MoE models and Gemma 4 only"
         : m.ds41                      ? "not for DeepSeek-V4.1"
         : !m.h8_ok                    ? "not for this model's accuracy class"
         : two_pass && !two_planes     ? "not for a mode with two int8 passes"
                                       : nullptr;
}

// The matrices: the attention's and the DeltaNet's projections (weight_role 0-6), from 1,024 columns and rows of 2,048
// values: the tile's six measured shapes and the DeltaNet gate's 4,096 x 2,048 between them, not 512 x 2,048,
// 2,048 x 512 or 384 x 2,304, where it gained little
// Gemma 4: the feed-forward's products too (roles to 9), and rows from 1,536 values, its E2B's
inline int h8_dense_last_role(bool gemma4) { return gemma4 ? 9 : 6; }
inline int h8_dense_min_k(bool gemma4) { return gemma4 ? 1536 : 2048; }
inline bool h8_dense_shape(int role, int N, int K, bool gemma4 = false) {
  return role >= 0 && role <= h8_dense_last_role(gemma4) && N >= 1024 && K >= h8_dense_min_k(gemma4);
}

}  // namespace gemm
