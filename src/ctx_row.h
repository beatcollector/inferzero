// Whether a remembered --ctx auto row (ctx-auto.txt) still holds for the GPU memory and the RAM its plan would count
// now.
#pragma once
#include <algorithm>
#include <cstdint>

// row: the bytes the row's plan counted; now: what a plan counts now; moves: that figure is Windows' budget of a
// discrete card, which follows what other programs take, so it is hardly ever the same twice. Then the row holds while
// its plan still fits (up to 64 MiB less: the plans keep more than that free) and no more than 512 MiB came free since
// (more would give a larger context). Otherwise the two are one figure, to 1 MiB
inline bool ctx_row_holds(double row, double now, bool moves) {
  const double MiB = 1048576.0, d = now - row;
  return moves ? d >= -64 * MiB && d <= 512 * MiB : d >= -MiB && d <= MiB;
}

// The weights a tight plan (Engine::plan_tight) puts in host memory: `full` bytes, or fewer where the free RAM does
// not allow them all, at `per_byte` bytes of RAM for each with `floor` bytes left free. need: the free RAM from which
// the plan no longer depends on it, so a row made with at least that much gives the same plan whenever that much is
// free; cut: there was less. none_to: up to this much free RAM the plan puts no weight there, so below it too the plan
// is the same whatever is free
struct HostWant {
  double want = 0, need = 0;
  bool cut = false;
  double none_to = 0;
};
inline HostWant host_want(double full, double per_byte, double floor, double ram_free) {
  if (full <= 0) return {};
  const double want = std::max(0.0, std::min(full, (ram_free - floor) / per_byte));
  return {want, full * per_byte + floor, want < full, floor};
}
// need: the most free RAM one of a row's probes asked for (0: none put weights in host memory)
inline bool ctx_ram_holds(double need, double ram_free) { return need <= 0 || ram_free >= need; }

// The free RAM a row's probes, each with its plan, leave the row good for: from `need` on, as above, or, when none of
// them put a weight in host memory for want of RAM, up to `none_to`. Anything between depends on the RAM free then: not
// remembered. kCtxNeedNever: the need written for a row good below none_to only, so that a program which does not know
// that rule never takes it
constexpr double kCtxNeedNever = 9e18;
struct CtxRowRam {
  double need = 0, none_to = 0;
  bool cut = false, some = false;
  void add(const HostWant& p) {
    if (p.need <= 0) return;  // (every weight fits the GPU)
    need = std::max(need, p.need);
    if (p.cut && p.want <= 0) none_to = cut && none_to > 0 ? std::min(none_to, p.none_to) : p.none_to;
    else some = true;
    cut = cut || p.cut;
  }
  bool none() const { return cut && !some; }
  bool keeps() const { return !cut || none(); }  // (whether the row may be remembered)
};
inline bool ctx_none_holds(double none_to, double ram_free) { return ram_free <= none_to; }
