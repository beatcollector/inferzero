// When a remembered --ctx auto row is used again (src/ctx_row.h). No GPU.
#include "../src/ctx_row.h"
#include <cstdio>
#include <initializer_list>

int main() {
  const double MiB = 1048576.0, card = 15.9 * 1024 * MiB, budget = 14.8 * 1024 * MiB;
  struct Case { double row, now; bool moves, want; const char* what; };
  const Case cases[] = {
      {card, card, false, true, "a fixed figure, the same"},
      {card, card - 2 * MiB, false, false, "a fixed figure, another one"},
      {budget, card, false, false, "a budget's row against the whole card (the bug: every row computed again)"},
      {budget, budget, true, true, "a budget, the same"},
      {budget, budget - 40 * MiB, true, true, "a budget, a little less"},
      {budget, budget - 100 * MiB, true, false, "a budget, less than the plan's margin holds"},
      {budget, budget + 300 * MiB, true, true, "a budget, a little more"},
      {budget, budget + 800 * MiB, true, false, "a budget, room for a larger context"},
  };
  int bad = 0;
  for (const Case& c : cases)
    if (ctx_row_holds(c.row, c.now, c.moves) != c.want) printf("FAIL %s\n", c.what), ++bad;
  // the weights in host memory: from `need` bytes of free RAM on, the plan is the same whatever is free
  const double GiB = 1024 * MiB;
  const HostWant w = host_want(3 * GiB, 3.6, 4 * GiB, 32 * GiB);
  const auto expect = [&](bool ok, const char* what) {
    if (!ok) printf("FAIL %s\n", what), ++bad;
  };
  expect(w.want == 3 * GiB && !w.cut, "enough RAM: all the weights asked");
  expect(host_want(3 * GiB, 3.6, 4 * GiB, w.need + MiB).want == 3 * GiB, "just enough RAM: the same plan");
  expect(host_want(3 * GiB, 3.6, 4 * GiB, w.need - 100 * MiB).cut, "less RAM: fewer weights");
  expect(host_want(3 * GiB, 3.6, 4 * GiB, 2 * GiB).want == 0, "no RAM to spare: none");
  expect(host_want(-GiB, 1.0, 4 * GiB, 2 * GiB).need == 0, "every weight fits the GPU: no RAM needed");
  expect(ctx_ram_holds(w.need, w.need) && ctx_ram_holds(w.need, 64 * GiB) && !ctx_ram_holds(w.need, w.need - MiB) &&
             ctx_ram_holds(0, GiB), "a row holds while the RAM its plan needed is free");
  // a row's probes together: which free RAM the row is good for, and whether it may be remembered
  const auto row = [&](std::initializer_list<HostWant> ps) {
    CtxRowRam r;
    for (const HostWant& p : ps) r.add(p);
    return r;
  };
  const HostWant full = host_want(3 * GiB, 1.0, 24 * GiB, 32 * GiB), part = host_want(3 * GiB, 1.0, 24 * GiB, 25 * GiB),
                 none = host_want(3 * GiB, 1.0, 24 * GiB, 21 * GiB), other = host_want(GiB, 1.0, 22 * GiB, 21 * GiB),
                 fits = host_want(-GiB, 1.0, 24 * GiB, 21 * GiB);
  expect(row({fits, fits}).keeps() && !row({fits}).none() && row({fits}).need == 0,
         "every weight on the GPU: no RAM rule");
  expect(row({full, fits}).keeps() && !row({full}).none() && row({full}).need == 27 * GiB,
         "enough RAM: good from there on");
  expect(!row({part}).keeps() && !row({none, part}).keeps() && !row({part, none}).keeps(),
         "a part of it: not remembered");
  expect(!row({full, none}).keeps() && !row({none, full}).keeps(), "one probe with, one without: not remembered");
  expect(row({none, fits}).none() && row({none}).none_to == 24 * GiB, "none for want of RAM: good up to there");
  expect(row({none, other}).none_to == 22 * GiB && row({other, none}).none_to == 22 * GiB,
         "two of them: the lower one");
  expect(host_want(3 * GiB, 1.0, 24 * GiB, 24 * GiB).want == 0 && host_want(3 * GiB, 1.0, 24 * GiB, GiB).want == 0 &&
             host_want(3 * GiB, 1.0, 24 * GiB, 24 * GiB + MiB).want > 0, "none_to is where the plan changes");
  expect(ctx_none_holds(24 * GiB, 24 * GiB) && ctx_none_holds(24 * GiB, GiB) &&
             !ctx_none_holds(24 * GiB, 24 * GiB + MiB),
         "such a row holds up to none_to");
  expect(!ctx_ram_holds(kCtxNeedNever, 1024 * GiB), "a program from before never takes such a row");
  printf("test_ctx_row: %s\n", bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
