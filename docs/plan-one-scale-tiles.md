# One-scale tiles for every weight type, every model and Alchemist (2026-12-31)

Part of QUEUE.md's row of the same name. It starts from the kernels of a fork tuned on one Arc 140V for Qwen4
UD-IQ4_XS in Fast mode. On a B580 they read a 4K prompt 2.4 times as fast as ours (the first 16 of 40 layers, every
expert on the card: 10,290 -> 24,450 tok/s; generation 199 -> 267) at nearly the same KL (Fast, 4,096 positions
against f32: prose 0.0204 -> 0.0231, code 0.0232 -> 0.0270). A whole model that streams its experts gains less: no
kernel makes the copies from RAM faster.

The user's rules for it (2026-12-31):

- "for merging, tidying the codes to our format and write our own docs/comments", "so we can apply this to other
  models as well";
- "we still need to cover all quant";
- "keep the fastest one as fast mode within our KL threshold, then controlled KL to balanced, and so on";
- "don't forget to make for Alchemist too".

## What each part is

| Part | What changes | Who can use it |
|---|---|---|
| E, experts | one scale a row, a tile of up to 64 tokens in one launch, records turned for the read | every MoE model |
| M, mixers | 16-bit floats, the norm folded into the product, the streams kept as halves | Qwen4, Flash Next; the idea for NemoChonk's streams |
| D, dense products | long runs on rotated weights, inputs shared through the L1 cache | every model |
| S, state | the recurrence in blocks, updates kept in a list between tokens | DeltaNet hybrids; Mamba-2 (Nemotron-H) not tried |
| A, sparse attention | one list of key tiles for rows that see almost the same keys | Qwen4, Flash Next |
| H, output head | a 2-bit copy finds the best 512 tokens, those are scored exactly | every model with a large vocabulary |
| L, launches | small steps merged into their neighbours | every model |

## Experts: the weight types

The tile takes each of gate, up and down from one of two sources, chosen for each matrix when the model is loaded:
**decoded in the tile** (fastest, one decoder a type) or **int8 rows from today's decoders** (every type at once). So
all types run from the first merge on, and the decoders in the tile follow by use. A type that stays faster with
today's tile keeps it, with its numbers in docs/before-after.md.

What the files on the test box hold (gate / up, then down):

| Model | File | Gate / up | Down |
|---|---|---|---|
| Qwen4 35B-A3B | UD-IQ4_XS | IQ4_XS | Q4_K |
| | UD-IQ3_XXS | IQ3_XXS, some IQ4_XS and IQ3_S | IQ3_S, some Q4_K and IQ4_XS |
| | UD-IQ2_XXS | IQ2_XXS, some IQ2_XS and IQ2_S | IQ2_XS, some IQ2_S and IQ3_XXS |
| Qwen3.6 35B-A3B | UD-IQ4_XS | IQ3_S | IQ4_XS, some Q6_K |
| Flash Next | UD-IQ4_XS | IQ3_XXS, IQ4_XS, some IQ2_S | Q5_0, IQ4_NL, some Q2_0 |
| Inkling 2 Mini | UD-IQ4_XS | NVFP4, one matrix for both; some Q5_K | NVFP4, some Q5_0 |
| Nemotron 30B-A3B | IQ4_XS and IQ2_XXS | IQ4_NL, no gate | IQ4_NL |
| NemoChonk 95B-A7B | UD-IQ2_XXS | IQ2_XXS, some IQ2_XS, no gate | IQ1_S, IQ2_S, IQ2_XXS |
| | UD-Q4_K_XL | MXFP4, no gate | MXFP4 |
| Gemma 4 26B QAT | Q4_0 | Q4_0, one matrix for both | Q4_0 |

Decoders in the tile, in this order:

1. IQ4_XS, Q4_K (there), Q5_K;
2. the 4-bit types with a scale every 32 values, which share most of the code: IQ4_NL, Q4_0, MXFP4, NVFP4, Q5_0;
3. the codebook types: IQ3_XXS, IQ3_S, then IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S;
4. the rest (Q2_K, Q3_K, Q6_K, Q8_0, Q2_0 and the others) stay on the int8 rows unless a profile asks for more.

The tile's **shapes** are parameters too: with a gate or without (squared ReLU), gate and up apart or in one matrix, the
rows' widths, the experts' number, the tokens a tile holds.

## The GPU kinds

| Kind | Lanes | What decides the tile |
|---|---|---|
| B580, B60, B50, B70, 140V / 130V, B390 | 16 | threads and local memory of a core, asked from the driver |
| A770 and the other Alchemist cards | 8 | a tile of its own: the split form (DPASW) where two threads share inputs, its own registers and local memory |
| Arc 140T / 130T | 8 | from the A770's tile |
| iGPUs without XMX | - | only what needs no XMX: turned records, halves between steps, fewer launches |

No fixed sizes in the code: the kind's entry and the driver's answer give them, and a plan that does not fit falls
back to today's kernels before anything is laid out anew.

## The modes

Fast takes the fastest form whose KL stays within ~0.05. Balanced (KL <= 0.015, ~97 % the same top token) and Precise
(<= 0.015, >= 98 %) take the same tile with accuracy options: a second pass over the rounding error in the same launch,
a scale for 256 columns, the largest channel kept apart. A test with one part or group made exact at a time chooses
them. The user sees the table of forms before a mode changes. Each model has its own KL run: Qwen4's result does not
stand for another model.

## Order

Each step: bits or KL, A B B A, the launch budget, off by default first, then a default for each kind and model.

1. **Qwen4 on the B580:** E's bits against the fork's (s327), the table of accuracy parts, M (s328) with the block's
   output added in the same launch.
2. **E as shared code:** our style, both sources, shapes and sizes as parameters, chosen by the planner. Every weight
   type checked on synthetic matrices against the exact product. Then the merge, off by default.
3. **E on the other MoE models, B580:** Qwen3.6 35B first (gated like Qwen4), then Nemotron and NemoChonk (no gate,
   IQ4_NL / MXFP4), Inkling 2 and Gemma 4 26B (one matrix for gate and up, NVFP4 / Q4_0), Flash Next.
4. **E for Alchemist:** the 8-lane tile on Qwen4, then the same models; then the 140T / 130T.
5. **M merged for Qwen4 and Flash Next,** then for Alchemist; NemoChonk's streams.
6. **H, the output head in two steps:** no DPAS needed, so for every kind and every model; one-token generation gains.
7. **L and S:** the launches of a token, model by model; the state's updates in a list for the DeltaNet hybrids.
8. **D and A:** the dense products and the sparse attention, against our H8 and shared key lists; whichever is faster
   stays, for each kind.

Steps 4 and 6 do not wait for one another, and a step that waits for the box does not hold up the writing of the next.
Speeds are measured with every expert on the card (`--first-layers N`) for the kernels, and with the whole model for
what a user gets.
