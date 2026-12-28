// The three modes of every model (docs/design-three-modes.md): 0 fast, 1 precise, 2 balanced (the default);
// --mode, ARC_FN_PRECISE. One table, a model's kind and a mode -> the form that runs: the K/V cache, the int8
// passes and the experts' weights. The engine and its plans read the form, not the model. A mode that a model has no
// form of its own for names the one it runs instead (ModeForm::runs), and the load says so.
// The accuracy classes (accuracy.h) stay the floor under modes 1 and 2: a form asks for more passes than a model's
// class, never for fewer. Mode 0 may go below a class only by a row here with its KL in the design's ledger; none does.
// A plain header without the runtime, so tests/test_modes.cpp holds it to the rules it replaced.
#pragma once

namespace gemm {

enum class ModeKind : int {
  Qwen4,      // Qwen4-35B-A3B
  FlashNext,  // Qwen3.8 Flash Next
  NemoChonk,  // residual streams with small matrices
  NemotronH,  // one mixer a layer
  Qwen35Moe,  // Qwen3.6 35B-A3B and the other files of its architecture
  Gemma4,     // Gemma 4
  Other,      // one form for every mode so far
};
struct ModeModel {
  bool hc = false;         // Flash Next's blocks, Qwen4's too ...
  bool qwen4 = false;      // ... at Qwen4's shapes
  bool hc_lin = false;     // NemoChonk
  bool one_mixer = false;  // Nemotron-H
  bool qwen35moe = false;  // the GGUF architecture of Qwen3.6 35B-A3B
  bool gemma4 = false;     // Gemma 4
};
inline ModeKind mode_kind(const ModeModel& m) {
  return m.one_mixer ? ModeKind::NemotronH
         : m.hc      ? (m.qwen4 ? ModeKind::Qwen4 : ModeKind::FlashNext)
         : m.hc_lin    ? ModeKind::NemoChonk
         : m.qwen35moe ? ModeKind::Qwen35Moe
         : m.gemma4    ? ModeKind::Gemma4
                       : ModeKind::Other;
}

enum class KvForm : int {
  Own,         // the model's own rows: int8 with one scale a row, or a float attention's
  Int8Blocks,  // int8, four scale blocks a row (one where the rows are rotated, Engine::kv8r), and the last 128
               // tokens in f16 as well
  F16,         // f16 rows and float scores
};
struct ModeForm {
  int runs;        // the mode whose form this is
  KvForm kv;
  bool two_pass;   // every product twice, the second on what int8 rounded off; the small rows as the file has them
  bool one_scale;  // the prompt's experts with one weight scale a column, where the GPU kind's defaults have it
  bool h8_dense = false;  // the prompt's larger dense products in H8 (h8_dense.h), likewise
};

inline ModeForm mode_form(ModeKind k, int mode) {
  constexpr ModeForm kQwen4[3] = {
      {0, KvForm::Own, false, true}, {1, KvForm::F16, true, true}, {2, KvForm::Int8Blocks, true, true}};
  // (not one_scale: its experts are padded to 768 rows, which that tile does not take)
  constexpr ModeForm kFlashNext[3] = {
      {0, KvForm::Own, false, false}, {1, KvForm::F16, true, false}, {2, KvForm::Int8Blocks, true, false}};
  constexpr ModeForm kNemoChonk[3] = {
      {0, KvForm::Own, false, false}, {2, KvForm::F16, true, false}, {2, KvForm::F16, true, false}};
  // (Nemotron-H: one pass gave KL 0.0405 on 480 tokens of code, 92.2 % the same top token; mode 0's candidate)
  constexpr ModeForm kNemotronH = {2, KvForm::Own, true, false};
  // (H8 dense, UD-IQ4_XS on an A770, 2,048 tokens of code / prose: KL 0.0108 / 0.0099 and 97.6 / 97.4 % the same top
  //  token, inside mode 2's limits. Not mode 1's 98 %; its form of today reads 97.2 / 97.3 %, short of it too)
  constexpr ModeForm kQwen35Moe[3] = {{2, KvForm::Own, false, false, true},
                                      {1, KvForm::Own, false, false, false},
                                      {2, KvForm::Own, false, false, true}};
  // (Gemma 4: one pass gave KL 0.064 on the 12B, the old code's measurement. H8 there with the weights and the
  //  activations in two planes, three products in one launch: 0.00002 on 480 tokens of code, with one plane 0.085)
  constexpr ModeForm kGemma4[3] = {
      {0, KvForm::Own, false, false}, {1, KvForm::F16, true, false, true}, {2, KvForm::Own, true, false, true}};
  constexpr ModeForm kOther = {2, KvForm::Own, false, false};
  const int i = mode < 0 || mode > 2 ? 2 : mode;
  switch (k) {
    case ModeKind::Qwen4: return kQwen4[i];
    case ModeKind::FlashNext: return kFlashNext[i];
    case ModeKind::NemoChonk: return kNemoChonk[i];
    case ModeKind::NemotronH: return kNemotronH;
    case ModeKind::Qwen35Moe: return kQwen35Moe[i];
    case ModeKind::Gemma4: return kGemma4[i];
    default: return kOther;
  }
}
// The mode every model runs when none is asked for (Flash Next too since 2026-12-27, its int8 cache's KL measured on
// prose and code, #308)
constexpr int kModeDefault = 2;

// The end of the folder name of a mode's saved states (the server's system prompts and conversations): a chat never
// goes on from another mode's state. The default and the fast modes keep the names they had. F16 rows are not saved,
// but for Gemma 4's, whose fast mode has a name too (its default runs two passes on the same int8 rows).
inline const char* mode_states(ModeKind k, int mode) {
  const ModeForm f = mode_form(k, mode);
  if (k == ModeKind::Gemma4 && f.runs == 0) return "-fast";
  return f.kv == KvForm::Int8Blocks ? "-kv8" : f.runs == 1 ? "-precise" : "";
}

}  // namespace gemm
