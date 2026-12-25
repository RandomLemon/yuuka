# Qwen4exp GSQ-RCO prefill performance plan

Status: working plan for raising single-request `qwen4exp` prefill throughput
on the mixed-quantization `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` checkpoint toward
3000 token/s on `gfx1151`. The measured baseline and protocol are owned by the
[GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md); the
current route, fusion, and numerical contracts are owned by
[docs/kernels.md](../kernels.md). This document records the optimization
program, priority order, acceptance targets, and rejected routes. It does not
change runtime behavior by itself.

Primary target:

- Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` plus auxiliary
  PLE shard `Qwen4-35B-A3B-ngram-Q8_0.gguf` (hashes in the GSQ-RCO report).
- Workload: 2048-token prompt in one 2048-token fast-prefill chunk, F16 KV,
  greedy sampling, single request, production fast route.
- Baseline: p50 measured 2026-12-17 on the working tree after `d9d0675`,
  one warmup and three timed repetitions: `0.986 s` (`2078 token/s`); the
  best recorded cell in the GSQ-RCO report is `0.948 s` (`2161 token/s`).
- Target: `<= 0.683 s` p50 (`3000 token/s`), a reduction of about `303 ms`
  (`31%`) from the fresh attribution wall and `265 ms` (`28%`) from the
  recorded best cell.

Scope notes:

- Short prompts are a different regime: the recorded 128-token cell is
  weight-read bound (`1138 token/s`) and the 512-token cell is `1953 token/s`.
  The first target is the 2048-token chunk; short prompts keep their existing
  targets and must not regress.
- Long prompts (8192 and above) additionally pay growing QSA attention cost;
  the long-context target is a follow-up after the 2048-token cell. Raising
  the fast-prefill row cap and long-context attention work are tracked below.
- Tier-1 exact arithmetic remains the reproducibility oracle. Fast-route
  numerical changes are admitted only by the GSQ fast-route gates and documented
  cosine/PPL drift, never by weakening a test.

## 1. Measured baseline and attribution

Fresh attribution run on 2026-12-17 at the working tree after `d9d0675`:

```bash
MODEL="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-ngram-Q8_0.gguf"
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
  go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
    -benchtime=1x -v ./engine/gpu/qwen4exp
```

Device event time at 2048 rows (diagnostic attribution, not a release cell):
`wall 997 ms`, summed event time `988 ms`.

| Phase / bucket | Event ms | Share | Main contents and observation |
| --- | ---: | ---: | --- |
| Dense GEMM total | 338.6 | 34.3% | Wide F16 mixed attention/SSM projections ~235 ms; `hc_down` 40 ms; FP32 router 27.1 ms; shared experts 20 ms; BF16/int8 narrow projections ~16.5 ms |
| MoE F16 experts | 239.6 | 24.2% | `moe_gate_up_f16` 156.9 ms + `moe_down_f16` 82.7 ms; GSQ uses IQ codebooks only; about 16–17 TFLOPS |
| MoE routing | 43.1 | 4.4% | `moe_route`; 1.08 ms at 512 rows, 43.1 ms at 2048 rows (40x for 4x rows) |
| HC up projection + read-mix | 66.0 | 6.7% | `hc_up_read_mix_q8`; about 10 TFLOPS |
| Fused MoE reduce + HC combine | 63.3 | 6.4% | `moe_reduce_hc_combine_q8` |
| HC write-combine | 27.6 | 2.8% | `hc_write_combine`; attention residual update |
| HC norm/quant/inject | 12.0 | 1.2% | `hc_norm_quant_q8` |
| Other HC ops | 4.8 | 0.5% | `hc_scale_silu`, `hc_norm`, `hc_replicate` |
| Gated delta-net recurrent | 83.8 | 8.5% | `recurrent_chunk`, 30 layers |
| QSA attention + select/indexer | 44.4 | 4.5% | `qsa_attention` 43.3 ms at prefix 0 |
| Activation casts | 22.8 | 2.3% | `cast_f16` standalone launches |
| Paired beta/alpha | 14.9 | 1.5% | `prefill_q8_0_pair` |
| RMSNorm heads + RoPE | 13.0 | 1.3% | Separate batch kernels |
| PLE | 5.7 | 0.6% | One PLE layer |
| Other | ~10 | 1% | Embedding, quantization, small ops |

Ceiling/roofline facts from the model reports: F16 WMMA issue ceiling
55.06 TFLOPS, int8 WMMA issue 57.12 TOPS, VALU FP32 FMA 23.87 TFLOPS, DRAM read
241.78 GB/s. The wide F16 dense route reaches about 22 TFLOPS on GSQ shapes
(49% of the UD-cell reference 27 TFLOPS), routed F16 experts about 16–17
TFLOPS (29% of ceiling), the router 3.2 TFLOPS (13% of VALU), and `hc_down`
16.7 TOPS (29% of int8 ceiling).

## 2. Reference observations from `../gufo`

The sibling `gufo` reference checkout is useful as an independent design and
measurement reference on the same `gfx1151` target. Its Qwen4 records:

- `docs/models/qwen4-35b-a3b.md` and
  `docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md`: Qwen4-35B-A3B
  `UD-Q4_K_XL` prefill at prompt 2048 is 3,306–3,336 token/s at depth 0,
  3,166–3,280 at depth 8192, and 3,010–3,123 at depth 32768.
- `docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md`: retained changes include
  packed WMMA causal attention (+10% pp2048, +18% depth 8192), fused attention,
  SSM+conv, HC down, and HC mix prefill GEMMs (+7%), Q5_K in the 128-row routed
  down kernel (+15%), and ordering all 32 HC-up row tiles of a token tile
  together (3306 to 3335–3423 across runs). The same file records rejected
  changes that must not be repeated: UD-IQ4_XS support without a paired IQ
  WMMA kernel (pp2048 -30%), and F16 HC down reading an F16 norm (pp -18%,
  while the int8 tiled operand reached 26.4 TOP/s).
- Gufo uses a wide prefill chunk of 14,208 tokens plus a 128-row tail
  (`engine.cpp`), while yuuka currently caps the qwen4exp fast route at 2048
  rows.

Important qualification: gufo's 3306+ cell is measured on `UD-Q4_K_XL`
(dense Q8_0, routed Q4_K/Q5_K/Q8_0) and its fast routed kernel does not cover
yuuka's GSQ IQ codebooks. Gufo's own IQ4_XS rejection shows that an unpaired
IQ route loses about 30% prefill. The 3300-class numbers are therefore design
evidence and an upper-bound reference, not a performance claim for the GSQ
checkpoint. The transferable mechanisms are:

1. O(slots) expert scatter with 16-row padded buckets and precomputed
   occupied-tile launch lists (`RoutedPadBoundsKernel`,
   `RoutedScatterKernel`, `RoutedF16GEMMKernel`).
2. Producer epilogues that emit all downstream activation formats at once
   (FP32 + F16 + tiled Q8) instead of standalone cast/normalize/quantize
   passes (`HcMixF16Gemm`, `HcCombineVec4Kernel`, `HcCombineMoeF16Kernel`,
   `AttentionF16Gemm`).
3. W8A8 blocked int8 WMMA with 16-token x 32-K tiled Q8 activations, 256-thread
   eight-wave CTAs, two-stage register prefetch, grouped raster order, LDS
   transposed 128-byte stores, and a tail kernel
   (`W8A8BlockedWmmaGEMMKernel`); 26.4 TOP/s on the HC down shape.
4. Dense F16 GEMM structure with one-stage register prefetch and
   `sched_barrier`, swizzled LDS, transposed epilogue, register-resident SSM
   weights with lane exchange, and row-group raster launch order
   (`DenseF16GEMMKernel`).
5. Packed query x GQA-head attention with union mask in LDS, next K/V tile
   prefetch, transposed V in LDS, and `__launch_bounds__(256, 2)`
   (`WmmaCausalAttentionKernel`).
6. Row-split per-value-head DeltaNet prefill with a pipelined load window and
   fused gates/epilogue (`GdnPrefillKernel`), and a side stream that overlaps
   the Q8_0 shared expert with routed experts.

Gufo is MIT-licensed. Its design and measurements may be consulted, but code
must not be copied into yuuka without license review and attribution under
[AGENTS.md](../../AGENTS.md), and Gufo's `qwen4exp_mmq` has its own vendor
notice (`VENDOR.md`).

## 3. Work packages

Each package adds an A/B opt-out or forced-route switch following the existing
planner-option pattern, keeps the tier-1 exact path unchanged, and records the
attribution delta before the next package builds on it.

### P1. Routing and router (highest return, low risk)

**P1.1 Replace the per-expert serial scatter and improve MoE tile scheduling**

- Problem: `moe_route_scatter_kernel` in `kernels/hip/moe/moe.hip` assigns one
  thread per expert and scans all `rows*used` ids sequentially. At 2048 rows
  the 64 KiB ids array misses the small cache; `moe_route` grows from 1.08 ms
  at 512 rows to 43.1 ms at 2048 rows.
- Change:
  - Replace the scatter with an O(slots) deterministic pass: either a
    coalesced warp-per-expert ballot/popcount scan, or a block-histogram rank
    plus scatter. Preserve ascending `(row, slot)` order initially because the
    F16 WMMA expert route is not row-placement invariant; if P4 makes the IQ
    route row-independent, an atomic scatter like gufo's can be evaluated.
  - Add 16-row padded expert buckets with padding rows marked `-1`, and a
    compact list of occupied `(expert, token-tile)` descriptors so no block is
    launched for an empty bucket or an empty expert.
  - Launch one block per `(expert, token tile, output-channel tile)` instead of
    having one `(expert, channel tile)` CTA loop over all its assignment tiles
    serially. Keep blocks of one token tile adjacent in dispatch order so they
    share the gathered activation tile through L2.
- Files: `kernels/hip/moe/moe.hip`, `backend/hip/hip_plan_moe.go`,
  `backend/hip/bridge/bridge_moe.cpp`, `engine/gpu/qwen4exp/qwen4_prefill.go`,
  `engine/gpu/qwen4exp/plan_qwen4exp_prefill_ffn.go`.
- Acceptance target: `moe_route` 43.1 -> <= 8 ms; repeated prefill logits
  bit-identical; `TestRealQwen4MTPMatchesGreedy` diverse cells and native
  tile-invariance tests pass; an A/B switch restores the current scatter/tile
  builder for measurement.
- Landed 2026-12-17: warp-per-expert ballot scatter, 16-row-padded buckets with
  `-1` padding, ABI 37 F16 work-tile descriptors, and one CTA per
  `(expert, token tile, channel tile)`; `DisableMoETiles` /
  `YUUKA_QWEN4_NO_MOE_TILES=1` restores the legacy scatter and unpadded F16
  loop. Measured 2048-row attribution: `moe_route` 43.24 -> 5.51 ms, F16
  gate/up 161.20 -> 123.24 ms, F16 down 84.24 -> 77.35 ms, summed events
  997.0 -> 912.2 ms; real wall p50 0.910 s (2250.51 tok/s); repeated and legacy
  logits bit-identical. Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P1.2 Router FP32 GEMM tile**

- Problem: the measured router tile is 64 tokens x 64 channels with 16x16
  threads; at 2048 rows it reads the 16 MiB activation four times and the
  2 MiB weight 32 times (about 128 MB per layer, near 185 GB/s).
- Change: enlarge the tile (64x128 or 128x128 with 512 threads) or use a
  grouped raster/persistent row sweep that reuses the weight/activation block;
  keep one ascending-K FP32 accumulator per output so the result stays
  bit-identical to the current router and expert selections do not move.
  Evaluate a BF16 split-precision WMMA router with an exact near-tie fallback
  only after the tiled FP32 form is measured and only with an explicit route
  flag; it is not part of the first landing.
- Files: `kernels/hip/gemm/gemm.hip`, `engine/gpu/qwen4exp/plan_qwen4exp_prefill_ffn.go`.
- Acceptance target: router 27.1 -> 10–15 ms; router logits bit-identical on
  the real checkpoint; all greedy gates unchanged.
- Landed 2026-12-17: ABI 38 wide 104x256 416-thread router tile with one
  padded 32-K LDS stage and register prefetch of the next stage, selected from
  256 rows; the legacy 64x64 tile stays for shorter submissions and behind
  `Options.DisableRouterTile` / `YUUKA_QWEN4_NO_ROUTER_TILE=1` (both bit-
  identical). Alternating 2048-row attribution medians measured the router at
  27.42 -> 18.14 ms (-33.8%), with bit-identical repeated/legacy logits and
  unchanged CPU-parity, fast-route, and MTP greedy gates. The 10–15 ms target
  is not met; the measured gap and the deferred BF16 split-precision fallback
  evaluation are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P1.3 Optional top-k cleanup**

- If `moe_route` remains visible after P1.1, compare the existing warp-per-row
  top-k against a block-per-token form with shared probabilities (gufo's
  `RouterTopKKernel` shape). Keep the current top-k arithmetic and tie-break.
- Evaluated 2026-12-18, not landed: the warp-per-row top-k measured 20.95 µs
  per launch and the 256-thread block-per-token form 52.89 µs at 2048 rows
  (256 experts, top-8), so the top-k pass is about 0.82 ms over 39 layers and
  the block form is 2.5× slower. The planner keeps the warp-per-row form; the
  rejection is recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

Estimated P1 total: **50–60 ms**.

### P2. Multi-format producer epilogues and fused normalization

The goal is to remove standalone activation passes and intermediate global
round trips, following gufo's producer formats.

**P2.1 HC mix multi-format epilogue**

- Extend `hc_up_read_mix_q8_kernel` (or add an epilogue mode) so one pass
  writes the FP32 mixed row and the F16 copy and the 16-token x 32-K tiled Q8
  activation copy consumed by the following projections; fold inject partials
  into the same pass where it is numerically identical.
- This replaces the current separate `cast_f16` and `quantize_q8_1` work for
  the mixer outputs (the standalone cast bucket is 22.8 ms across the model).
- Files: `kernels/hip/gemm/wmma_gemm.hip`, `backend/hip/bridge/bridge_hc.cpp`,
  `engine/gpu/qwen4exp/plan_qwen4exp_prefill_hc.go`.
- Acceptance target: bit-identical F16/Q8 conversion values against the
  standalone cast/quantize paths; check all consumers see the same buffer and
  prefix/checkpoint paths still work.
- Evaluated 2026-12-18, not landed: the extended epilogue produced bit-identical
  F16/Q8 conversions and 2048-token logits, and removed about 14 ms of
  `cast_f16` and `quant_q8_1`, but the 512-row block loops and interleaved
  residual/norm/down ops evict the copies from the 32 MiB MALL. Consumers then
  pay more cold-activation time than the removed casts saved: the alternating
  2048-row attribution regressed from 916 ms legacy to 944 ms default
  (`dense_gemm` 333 to 366 ms) and real wall moved 919 to 952 ms. The
  experimental epilogue was reverted; the measurement is recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P2.2 Attention residual update + next HC norm/quant fusion**

- Add a fused op for the attention residual update and the next mixer's
  norm/quant/inject, analogous to the existing `MOE_REDUCE_HC_COMBINE_Q8`
  without the routed reduce. Stage the updated 4-stream residual row in LDS
  (32 KiB at hidden 2048) so the norm pass does not re-read 67 MB per layer
  from global memory.
- Targets the current `hc_write_combine` 27.6 ms + `hc_norm_quant_q8` 12.0 ms
  pair, which is already near 230 GB/s.
- Acceptance target: about 28–32 ms combined (10–12 ms saved), bit-identical
  to the split kernels, verified by a native correctness case and the
  real-model greedy/PPL gates.
- Landed 2026-12-18: ABI 39 adds `HC_WRITE_NORM_QUANT_Q8` (opcode 78), which
  stages the updated residual row in LDS and reproduces the split
  `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` arithmetic bit for bit; the planner
  selects it for the attention residual update and next mixer on the fast Q8
  route, behind `Options.DisablePrefillHCCombineNorm` /
  `YUUKA_QWEN4_NO_HC_COMBINE_NORM=1`. Native correctness covers 1/64/129/512
  rows, row offsets, stage/restage, injection alias, and all four injection
  dtypes; repeated/default-vs-legacy 2048-token logits are bit-identical and
  all greedy/PPL gates are unchanged. The 10–12 ms target is not met: the fused
  op measured 37.9 ms against the 39.5–39.9 ms split pair, but the unfused
  call sites keep the total pair at 39.7–39.9 ms, so the attribution total
  (915.9 vs 916.2 ms median) and wall cells stay neutral. The 512-row block
  loop already keeps the 16 MiB updated residual block inside the 32 MiB MALL,
  so the split norm/quant pass's residual re-read is an L2 hit rather than a
  67 MiB DRAM read per layer. Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P2.3 Attention projection epilogue fusion**

- Add wide-F16 epilogue modes for QSA projections that perform the existing
  RMSNorm-heads, RoPE, KV store, and indexer write operations on the tile
  before storing. Follow gufo's `AttentionF16Gemm` structure (row tiles for
  query/gate/key/value, grouped launch order sharing the activation tile) while
  respecting yuuka's separate GGUF tensors and paged KV layout.
- This removes the batch `rmsnorm_heads_batch`/`rope_batch`/KV-write passes
  (about 13 ms plus traffic) and avoids materializing intermediate FP32 Q/K/V.
- Acceptance target: bit-identical to the split operators (same norm reduction
  order and RoPE arithmetic); `hip_qsa_correctness` and the real-model
  fast-vs-exact gates pass.
- Landed 2026-12-18: ABI 40 adds `YUUKA_OP_FLAG_ATTN_NORM_ROPE` and
  `YUUKA_OP_FLAG_ATTN_KV_STORE` to the wide F16 dense GEMM. The query and
  indexer query projections apply head RMSNorm and RoPE in the 32-token
  epilogue window; the key projection applies norm, RoPE, and the paged KV
  store; the value projection stores directly to its KV pool. The head
  reduction reproduces `block_reduce_sum<256>` bit for bit and the RoPE uses
  the split expressions; native tests compare all outputs and F32/F16/Q8_0
  pools over 128/129 rows and nonzero positions, and real 128/512/2048-token
  fast logits are bit-identical to the split A/B arm. The 2048-row attribution
  median fell 917.73 -> 901.47 ms (-16.26 ms, -1.77%; alternating wall median
  926.27 -> 908.97 ms), and prompt-2048 wall p50 moved 0.905 -> 0.888 s
  (2306.86 tok/s). The split `rmsnorm_heads_batch` (6.54 ms), `rope_batch`
  (6.35 ms), and `kv_write_batch_paged` (0.73 ms) passes are removed at 2048
  rows (plan ops 2114 -> 2044); the query projection accounts for most of the
  gain (32.71 -> 24.74 ms total across the three query weight dtypes), while
  the fused key/value projections are individually slower (3.24 -> 4.82 ms and
  2.95 -> 4.26 ms) and only selected as the all-or-nothing pair that removes
  the shared KV write. `Options.DisablePrefillAttentionFusion` /
  `YUUKA_QWEN4_NO_ATTENTION_FUSION=1` keeps the split route for A/B. The
  128-wide `indexer.k_proj` and its block pooling (`QSA_INDEXER_WRITE`) stay
  split because the BF16 projection takes rocBLAS and the pool mean crosses
  arbitrary chunk starts and projection-tile boundaries. Details are recorded
  in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P2.4 Shared-expert SwiGLU format output**

- Let the shared-expert gate/up pair write the SwiGLU result directly in the
  F16 or tiled Q8 layout consumed by the down projection, skipping the
  separate `silu_mul` and quantize pass. Use the same tiled layout as P3.
- Landed 2026-12-18: ABI 41 adds `GEMM_SWIGLU_Q8_TILED` (opcode 79), a fused
  Q8_0 MMQ gate/up pair whose epilogue computes `silu(gate)*up` and writes the
  P3-compatible 576-byte tiled Q8 layout directly, plus
  `YUUKA_OP_FLAG_MMQ_TILED_ACT` for the Q8_0 MMQ down consumer. The pair's
  digits and scales and the down projection's FP32 output are bit-identical
  to the split MMQ pair + `SILU_MUL` + `QUANT_Q8_1` + row-major MMQ route over
  the native 64/129/512-row cases, and real 128/512/2048-token fast logits are
  bit-identical to the split A/B arm. For shared-expert routes whose down
  projection takes the wide F16 route, `YUUKA_OP_FLAG_SWIGLU_OUT_F16` on
  `GEMM_SWIGLU` and `YUUKA_OP_FLAG_SILU_OUT_F16` on `SILU_MUL` write the
  round-to-nearest F16 SwiGLU result directly, matching `CAST_F16` byte for
  byte in the native tests (not exercised on the Q8_0 GSQ shared experts).
  `Options.DisablePrefillSharedExpertFusion` /
  `YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1` restores the split route. At 2048
  rows the shared block's op count drops from five ops per layer to three
  (plan total 2044 -> 1927) and the shared block's summed attribution falls
  23.74 -> 21.91 ms (-1.83 ms): the fused gate/up pair is 13.06 ms against
  13.89 ms for the two split projections, and `silu_mul` (0.94 ms) and the
  shared-down `quant_q8_1` share (0.61 ms) are removed, but the current tiled
  down consumer measured +0.55 ms over the row-major direct tile (7.08 vs
  6.53 ms) pending P3's blocked W8A8 kernel. Three alternating 2048-row
  attribution pairs moved the whole-plan median 901.75 -> 896.78 ms (-4.96 ms,
  -0.55%; pairwise event deltas -1.16/-5.19/-3.18 ms) and wall median
  909.08 -> 904.02 ms; repeated wall p50 cells measured 0.890-0.896 s at
  prompt 2048, 0.258 s at 512, and 0.113 s at 128, so the 2048 wall cell is
  not distinguishable from the P2.3 0.888 s cell within the clock/thermal
  spread. Details and the unmet-target accounting are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

Estimated P2 total: **30–45 ms**.

### P3. W8A8 tiled Q8 WMMA for Q8_0 shapes

Adopt gufo's W8A8 operand layout and pipeline for the Q8_0 projections that
already use int8 MMQ (HC down, shared expert, narrow attention projections):

- Activation layout: 16 tokens x one 32-value K block, codes in WMMA fragment
  order (two 256-byte halves for the 16 tokens), followed by 16 per-token
  scales (576 bytes per tile). Producer epilogues (P2) write this layout
  directly.
- Kernel: 256 threads (8 waves), `BM=128 x BN=128` with `BK=2` or `4`;
  for `8192 -> 256` HC down use `BM=32 x BN=128 x BK=8` and fuse
  `HcScaledSilu` plus F16 output. Load the next stage into registers one stage
  ahead, use the `sched_barrier` pattern, swizzled LDS, a grouped 2D raster,
  and an LDS-transposed epilogue with 128-byte stores; add the short-tail
  kernel.
- `hc_down` target: 40 -> <= 25 ms (16.7 -> >= 26 TOPS on this shape).
  Shared expert target: 20 -> <= 15 ms.
- Do not switch HC down to an F16 norm: gufo measured 18% slower and yuuka's
  existing route is already int8.
- For dense Q4_K/Q5_K/Q6_K/IQ4_XS shapes, do not blindly enable
  `--prefill-reencode-q8`: the existing 128-token cell was slower, and a full
  GSQ Q8 prefill copy would add roughly 30+ GiB of residency and about 2.5x
  weight traffic for IQ3_S/Q4_K weights. First A/B a single shape or a
  prefill-only dense/expert subset at 2048 rows with admission accounting; keep
  the re-encode option off unless the real-model gain and memory cost are
  recorded.
- Landed 2026-12-19: ABI 42 adds the W8A8 blocked Q8_0 WMMA kernel and its
  short-tail kernel (`kernels/hip/gemm/mmq_gemm.hip`) plus the flags
  `YUUKA_OP_FLAG_MMQ_TILED_LEGACY`, `YUUKA_OP_FLAG_MMQ_SILU_F16`,
  `YUUKA_OP_FLAG_Q8_TILED_OUT`, and `YUUKA_OP_FLAG_HC_INPUT_F16`. The tiled Q8
  producers `QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`, `HC_NORM_QUANT_Q8`,
  `HC_WRITE_NORM_QUANT_Q8`, and `MOE_REDUCE_HC_COMBINE_Q8` now write the
  576-byte layout directly, the HC down projection fuses scaled-SiLU and F16
  output, and `HC_UP_READ_MIX_Q8` consumes the F16 low-rank rows. Every native
  W8A8/tiled-producer output is bit-identical to the P2.4 route, and real
  128/512/2048-token fast logits are bit-identical to the P2.4 A/B arm
  (`Options.DisablePrefillW8A8`, `YUUKA_QWEN4_NO_W8A8=1`). Three alternating
  2048-row attribution pairs moved the whole-plan event median 886.66 ->
  873.54 ms (pairwise deltas -12.35/-17.19/-11.67 ms, median -12.35 ms) and
  wall median 893.55 -> 879.47 ms (-13.18 ms); plan ops fell 1927 -> 1617 as
  the independent `HC_SCALE_SILU` passes were removed. `hc_down` fell 42.54 ->
  33.85 ms (-8.69 ms), `hc_scale_silu` 2.02 -> 0.01 ms,
  `hc_write_norm_quant_q8` 38.02 -> 36.24 ms, and `hc_up_read_mix_q8` 68.79 ->
  68.25 ms. Repeated wall p50 cells measured 0.874-0.876 s at prompt 2048,
  0.257 s at 512, and 0.109 s at 128. The targets are only partially met:
  `hc_down` remained above the <=25 ms target at 33.85 ms (the 512-row block
  grid on 20 CUs bounds occupancy), the shared expert did not reach <=15 ms,
  and W8A8 shared-expert variants measured slower (fused shared down 9.06 ms
  vs 6.9-7.0 ms direct/legacy; split shared block 23.1 ms vs 20.1 ms), so the
  shared Q8 pair keeps the legacy direct tiled down consumer. The Q8 prefill
  re-encode option stays off; no dense/expert subset re-encode was admitted.
  Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

Estimated P3 total: **15–25 ms** (HC down plus shared expert; re-encode is a
separate go/no-go experiment).

### P4. MoE F16 IQ expert kernel structural upgrade

GSQ routed experts are IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M; gufo's
paired F16 kernel only covers Q4_K/Q5_K/Q8_0/Q5_1. The existing yuuka F16 IQ
codebook route is the differentiator and must be optimized directly:

- Apply the P1.1 padded-bucket/tile-list grid so only occupied
  `(expert, token tile, channel tile)` blocks launch; keep all row blocks of a
  tile adjacent for L2 activation sharing.
- Add one-stage register prefetch for both packed weight spans and gather
  activations (weight decoding stays on the IQ codebook span path); evaluate
  double-buffered activation LDS with StepK32 to keep static LDS under 48 KiB.
- Evaluate the 512-thread wide-output CTA variant (gate/up 128+128 channels per
  CTA, down 256 channels per CTA) that shares one activation stage across twice
  the output channels; this halves activation gathers and CTA count while
  keeping per-wave accumulator count and K order unchanged.
- Investigate IQ decode cost with a focused probe before changing codebooks:
  measure `decode_iq_span8_words` stall/instruction share, block-header hoist,
  and whether a codebook LUT staged in LDS helps. Do not change the decode
  arithmetic unless the fast-route gates pass.
- Keep the kernel's per-row K accumulation order and run
  `hip_moe_f16_tile_invariance` over all nine instantiated IQ codebooks. A
  row-independent output is a stretch goal that would also permit gufo-style
  nondeterministic scatter; until then keep deterministic assignment order.
- Optional go/no-go experiment: a faster host conversion to a Q8_0 prefill
  copy for IQ experts (the existing `ReencodePrefillQ8` path is pure Go and
  off by default). The extra 30+ GiB and 2.5x weight traffic must be justified
  by a measured 2048-row gain before adoption.

Targets: gate/up 156.9 -> <= 110 ms and down 82.7 -> <= 60 ms (45–90 ms
saved; first milestone 15–25%).

- Landed 2026-12-19: ABI 43 adds `YUUKA_OP_FLAG_MOE_F16_WIDE` for the
  512-thread wide-output tiled route (128 gate + 128 up or 256 down channels
  per CTA) behind `Options.DisableMoEF16Wide` / `YUUKA_QWEN4_NO_MOE_F16_WIDE=1`.
  The wide kernel precomputes activation row offsets and swizzled LDS slots
  once per token tile, prefetches the next K64 activation and packed IQ weight
  metadata stage into registers, hoists the per-256-value block scale, stages
  the IQ2/IQ3 codebook grid and sign-mask tables in LDS (up to 10 KiB), and
  decodes 16 IQ values at a time with word-wise byte negation before one F16
  pack. IQ1_M/IQ4/Q2_0 and the K-quants keep the existing span decoders; the
  per-wave accumulator tile and K order are unchanged, so narrow, wide, and
  reference outputs are bit-identical. Three alternating 2048-row attribution
  pairs moved gate/up 125.82 -> 100.65 ms (-25.16 ms, -20.0%) and down
  78.97 -> 70.34 ms (-8.63 ms, -10.9%), with whole-plan event median
  886.43 -> 853.92 ms (median pairwise delta -31.95 ms) and wall median
  893.05 -> 859.84 ms (-31.82 ms median pairwise delta); real prompt-2048 wall
  p50 measured 0.848-0.849 s (2413-2416 tok/s), 512 0.239 s (2138 tok/s), and
  128 0.110 s (1164 tok/s). The gate/up <=110 ms target is met; the down
  <=60 ms target is not met because down is bound by its FP32 output writes and
  activation reads (`MemUnitBusy` 58-62%, L2 hit 64-69% in the isolated sweep),
  not decode instructions. The focused probe also rejected the 1024-thread
  CTA (single CTA per CU loses barrier overlap; 114.3/79.1 vs 108.1/71.0 ms),
  a direct fragment-store down epilogue (74.3 vs 71.0 ms), forcing
  `__launch_bounds__(512)` (199 VGPR, 7 waves/SIMD; 130.5/87.5 vs 103/70 ms),
  and half-wave metadata sharing via shuffles (slower than independent loads).
  Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

### P5. Dense wide F16, HC up, attention, and GDN structure

**P5.1 Wide F16 dense kernel structure**

- Add one-stage register prefetch with `sched_barrier` to
  `gemm_wmma_wide_kernel`, keeping the existing F16 activation cache and fused
  SSM convolution contract. Compare LDS-transpose epilogue with 128-byte
  contiguous stores against the current direct fragment stores.
- Evaluate gufo's register-resident SSM weight route (weights stay in registers
  across the K loop, only activations in LDS, lane exchange supplies the other
  half) for the fused-convolution shapes; keep the existing LDS form as the
  A/B arm and bit-exactness oracle.
- Evaluate the 256-channel x 256-token, StepK32, 512-thread tile variant as a
  separate A/B after the prefetch change; require VGPR/LDS resource checks and
  tile-invariance validation.
- Apply grouped row-tile raster order to the wide projections, matching the
  measured locality win from gufo's HC-up launch order.
- Landed 2026-12-19: ABI 44 adds `YUUKA_ROUTE_GEMM_F16_LEGACY` on the F16_128
  path; the default wide kernel prefetches the next K64 activation stage and
  decoded weight spans into registers while the current WMMA chain runs, with
  a `sched_barrier` before the matrix work and a commit at the stage boundary.
  Wide outputs of at least 16 channel blocks (4096 channels) group four channel
  blocks per token tile in launch order, while narrower outputs keep the
  weight-fastest order. `Options.DisablePrefillDensePrefetch` /
  `YUUKA_QWEN4_NO_DENSE_PREFETCH=1` select the pre-P5.1 kernel for A/B, and
  both forms are bit-identical. The per-wave accumulator tile, K order,
  F16 activation cache, fused SSM convolution, and attention epilogues are
  unchanged. Three alternating 2048-row attribution pairs moved `dense_gemm`
  308.84 -> 258.33 ms (-50.51 ms, -16.4%) and the whole prefill event median
  844.71 -> 796.76 ms (median pairwise delta -46.57 ms), wall median
  850.97 -> 802.73 ms (median pairwise delta -47.33 ms). Real prompt-2048
  wall p50 measured 0.797-0.799 s (2562.92-2569.45 tok/s), prompt 512
  0.234 s (2187.25 tok/s), and prompt 128 0.107 s (1196.04 tok/s); decode
  stayed 0.146 s. The focused probe rejected the 256x256 StepK32 512-thread
  tile (240 VGPR, 32768 B LDS, 6 waves/SIMD; slower on every measured shape),
  the LDS-transpose epilogue (4.36 vs 2.47 ms on Q5_K 2048->8192), the
  register-resident half-weight SSM prototype (StepK32 2.81 vs 2.24 ms Q5_K
  2048->8192 despite 9 waves/SIMD, and StepK64 slower still), and raster
  groups of 8 or all channel blocks (270.5 and 301.5 ms dense vs 259.9 ms for
  group 4). The LDS weight form stays the A/B arm and exactness oracle.
  Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).
**P5.2 HC up/read-mix retile**

- Evaluate 32 row tiles per token-tile launch order (the current grid is
  channel-fastest), a wider 512-thread CTA covering 64 hidden channels x four
  streams with two token waves, and folding `hc_scale_silu` into the input
  stage. Preserve the four-stream shuffles and per-row arithmetic.
- Target: 66.0 -> 45–50 ms.
- Landed 2026-12-19: ABI 45 adds `YUUKA_ROUTE_HC_MIX_LEGACY` (route 1) on
  `HC_UP_READ_MIX_Q8` and `YUUKA_HC_MIX_INPUT_SCALED_SILU` as the `u[1]`
  fused scaled-SiLU input mode. The production route keeps the 32-hidden
  channel, 256-thread, 128-token tile and K/WMMA accumulation chain, but stages
  16-token chunks of residual rows and sigmoid gates in the reused 32 KiB
  stage LDS and computes each 32-channel row with coalesced float4 gate and
  residual loads and coalesced FP32 output stores. It preserves the legacy
  four-stream reduction order `(v0 + v1) + (v2 + v3)` and per-row arithmetic
  bit for bit (an explicit rounding barrier prevents product/add contraction);
  the production epilogue replaces the lane-shuffle exchange with the
  equivalent per-thread reduction, while the legacy route retains the literal
  lane-shuffle epilogue. The FP32 input stage
  applies `hc_scaled_silu(value, f[0])` before F16 conversion for the
  non-tiled path and removes the standalone `HC_SCALE_SILU` pass, while
  `Options.DisablePrefillHCMixRetile` / `YUUKA_QWEN4_NO_HC_MIX_RETILE=1`
  restores both the lane-shuffle epilogue and the split pass for A/B. Three
  alternating 2048-row attribution pairs moved `hc_up_read_mix_q8`
  69.32 -> 44.80 ms (-24.53 ms, -35.4%), whole-plan event median
  799.23 -> 781.02 ms (median pairwise delta -15.93 ms), and wall median
  805.43 -> 787.03 ms (-16.50 ms median pairwise delta); real prompt-2048 wall
  p50 measured 0.776-0.777 s (2635-2651 tok/s), prompt 512 0.229 s, prompt 128
  0.105 s, and decode 0.146 s. The 512-thread 64-hidden-channel x two-token-wave
  tile (219-222 VGPR, 49,152 B LDS, 6 waves/SIMD; slower), a 512-thread
  256-token tile (54.0 vs 50.2 ms), weight-major launch order (57.9 vs
  50.2 ms), and register weight prefetch (neutral/slower) were measured slower
  and rejected; the magic Q8_0 decode was also not bit-identical on the real
  checkpoint's HC weights, so the production stage keeps scalar decode. Details
  are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P5.3 Packed attention**

- Compare the existing four-query QSA tile against gufo's packed query x GQA
  head tile with union mask in LDS, next K/V tile prefetch, transposed V in
  LDS, and two blocks per CU occupancy (`__launch_bounds__(256, 2)`).
- Target: `qsa_attention` 43.3 ms at prefix 0 improved by 10–25%; the long-context
  depth-2048/8192 cells must not regress and are the main reason to do this.
- Landed 2026-12-19: ABI 46 adds `YUUKA_ROUTE_QSA_LEGACY` (route 1) on
  `QSA_ATTENTION`. Route 0 runs the P5.3 software-pipelined F16 256-wide 8:1
  tiles on the fast prefill route: a 256-thread block covers a 32-row panel pair
  and 16-key tiles, with dense windows mapping each panel to 16 query rows of
  one head (two heads per block) and sparse windows packing four query rows over
  their selected-block union. Eight waves compute the four 64-value QK quarters
  and two 16-wide PV strips per panel, the four score partials are summed by a
  sixteen-lane softmax, K is XOR-swizzled and V is paired-key transposed in LDS,
  and the union bitmap/prefix scan reuses the K/V stage LDS before the first
  tile (the union mask is read directly from LDS without per-thread tile
  descriptors). Phase A overlaps the next tile's S product with the current
  tile's PV, phase B overlaps the next tile's softmax with staging V(next) and
  K(next+1) from registers prefetched one tile ahead, and the barriers wait only
  for LDS traffic (`s_waitcnt lgkmcnt(0)` + `s_barrier`) so they do not drain the
  outstanding global prefetch. Lane 0 computes each wave's paged-row division
  and broadcasts the row across the wave. The dense tile uses 182 VGPR, 26,368 B
  static LDS, zero spills, and 3 blocks/CU; the sparse tile uses 187 VGPR,
  34,612 B static LDS, zero spills, and 3 blocks/CU; both use
  `__launch_bounds__(256, 2)`. `Options.DisablePrefillQSAPipeline` /
  `YUUKA_QWEN4_NO_QSA_PIPELINE=1` keep the pre-P5.3 dense WMMA route and
  four-query sparse tile for A/B; the legacy routes have different rounding.
  The 4-wave half-K pipeline schedule (236 VGPR) was measured and replaced by
  the 8-quarter schedule because it regressed the depth-8192 cell, and a
  per-thread Tile descriptor copy spilled 52 B/lane until it was replaced by
  union-list cursors with zero scratch. Three alternating 2048-row attribution
  pairs moved `qsa_attention` 44.68 -> 34.60 ms (-10.08 ms, -22.6%), whole-plan
  event median 780.73 -> 772.64 ms (median pairwise delta -6.62 ms), and wall
  786.87 -> 779.03 ms (median pairwise delta -5.91 ms); the isolated sweep
  moved dense 2048 rows 4.1194 -> 3.3944 ms (-17.6%) and the long-context
  depth-2048/8192 cells
  2.5048 -> 2.2527 ms (-10.1%) and 3.5553 -> 3.1625 ms (-11.0%). Real
  prompt-2048 wall p50 measured 0.773-0.776 s (2640.57-2648.03 tok/s), prompt
  512 0.229 s, prompt 128 0.105 s, and decode 0.146 s. Details are recorded in
  the [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P5.4 Gated delta-net prefill comparison**

- A/B yuuka's chunkwise WY recurrence (`recurrent_chunk`) against a
  Gufo-style per-value-head row-split pipelined recurrence with fused gates and
  epilogue. Require identical tier-1 gates or a documented fast-route-only
  admission; keep the chunk route as fallback.
- Target: 83.8 ms improved by 10–20% if the measured kernel wins.
- Landed 2026-12-19: ABI 47 adds `YUUKA_ROUTE_GDN_ROWSPLIT` (route 1) on
  `RECURRENT_CHUNK`; route 0 keeps the existing chunkwise/prepared/split-register
  selection and the buf12 WY chunk path remains the fallback. The row-split
  kernel uses one 256-thread block per value head: eight waves split the 128
  value columns into sixteen columns per wave, each lane holds two adjacent
  value columns and one of four 32-row key slices in registers, four-token
  windows stage q/k (36-float padded key-slice stride), value, gate row, and
  decay/beta in LDS, and three windows of loads stay in flight in registers.
  q/k L2 normalization, gates, the state walk, and the gated RMSNorm epilogue
  run in one launch and match the prepared route bit for bit, including the
  FMA-contracted q/k reduction's lane-0 partial broadcast and scale order. The
  kernel uses 172 VGPR, 54 SGPR, 24,128 B static LDS, and zero spills.
  `Options.DisablePrefillGDNRowSplit` / `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` keep
  route 0 for A/B; route 1 requires state=128, an 8-byte aligned state offset,
  and no chunk/prepared scratch slots. Three alternating 2048-row attribution
  pairs moved `recurrent_chunk` 87.94 -> 65.89 ms (-22.05 ms, -25.1%),
  whole-plan event median 778.74 -> 757.61 ms (median pairwise delta -21.13 ms),
  and wall 785.03 -> 764.00 ms (median pairwise delta -21.03 ms). Long-context
  512-row chunk `recurrent_chunk` medians moved 19.55 -> 16.80 ms at depth
  2048 (-14.1%) and 20.69 -> 16.78 ms at depth 8192 (-18.9%), with wall
  medians -0.91% / -1.50%. The isolated `yuuka_prefill_sweep --gdn` medians at
  128/512/2048 rows are legacy prepared 0.1357/0.7397/3.3301 ms, default
  row-split 0.1385/0.5810/2.4894 ms, and WY chunk fallback
  0.7427/3.1079/14.9003 ms. Real prompt-2048 wall p50 measured 0.748-0.752 s
  (2723.95-2738.54 tok/s), prompt 512 0.227 s, prompt 128 0.105 s, and decode
  0.146 s. The row-split route is bit-identical to the prepared arm on the real
  model at 128/512/2048 and the depth-2048 512-row chunk and repeated prefill;
  tier-1 gates, top-10/greedy/PPL, and the recorded cosine range are unchanged.
  Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P5.5 Prefill chunk cap and long context**

- Evaluate raising `qwen4FastPrefillRowCap` above 2048 (with scratch admission
  and plan caching) after the 2048-row target is met. Gufo's 14,208+128 wide
  pass and its depth-8192/32768 results show that larger passes plus attention
  reuse are needed to hold 3000-class throughput at long depth.
- Acceptance: no regression at 2048, correct UMA admission/resize checks, and
  full attribution at 8192 and 32768 before changing the default cap.
- Evaluated 2026-12-19: the production `qwen4FastPrefillRowCap` stays 2048
  because 4096/8192/14208-row submissions measured slower per token at depth
  8192 and 32768 (prompt 8192 chunk 2048/4096/8192/14208 p50
  3.261/3.318/3.331/3.334 s; prompt 32768 14.008/14.207/14.288/14.175 s), so
  the default cap was not raised. `qwen4MaxPrefillChunk` (16384) is the
  measurement ceiling admitted through `Options.PrefillRowLimit` /
  `YUUKA_QWEN4_PREFILL_ROW_LIMIT`; resize checks the incremental UMA budget
  after a capped reserve and invalidates cached slot/tail plans, and the
  mixed-quant wide dense table plus router, GDN row-pair convolution, and
  packed HC GEMM row ceilings were raised to 16384. ABI 48 adds
  `YUUKA_ROUTE_QSA_PIPE_UNSPLIT` (route 2) and
  `Options.DisablePrefillQSADenseSplit` / `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1`
  for A/B; route 0 splits a budget-crossing QSA window into the dense pipeline
  for the pre-budget rows and the sparse packed tile for the remainder,
  bit-identical to separate launches. The wide F16 dense kernel groups every
  channel block when the cached F16 activation exceeds 24 MiB
  (`YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1` restores the four-block rule), also
  bit-identical. Three alternating 8192-row pairs moved dense_gemm
  1469.02 -> 1189.57 ms (median pairwise delta -278.68 ms) and wall
  3636.95 -> 3363.74 ms (-275.98 ms); split moved qsa_attention
  414.03 -> 404.80 ms (-10.44 ms) and wall 3373.00 -> 3360.41 ms (-11.59 ms).
  Full attribution is recorded at 8192 rows (wall 3366.71 ms; dense 1192.27,
  qsa 404.64, recurrent 243.71, moe_gate_up 393.66, moe_down 251.35,
  reduce/combine 253.90, hc read-mix 174.92), 14208 rows (wall 5972.56 ms),
  and depth-8192/32768 prefixes with 2048- and 4096-row chunks. Real
  prompt-2048 wall p50 stays 0.745-0.750 s (2730-2747 tok/s, no regression
  against P5.4's 0.748-0.752 s); prompt 8192 chunk 2048 measures 3.261 s
  (2512 tok/s) and prompt 32768 14.008 s (2339 tok/s), so the 3000-class
  long-context target is not reached. Tier-1/top-10/greedy/PPL gates and the
  recorded cosine range are unchanged. Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

**P5.6 Optional shared-expert side-stream overlap**

- Evaluate overlapping the Q8_0 shared expert with routed experts on a second
  HIP stream (fork/join events, graph-capture compatibility, no Go pointer
  lifetime changes), as gufo's `DefaultMoeFfn` does. Expected hidden time is at
  most the shared-expert cell (~15–20 ms) and may be lower under memory
  contention.
- Landed 2026-12-19: ABI 49 adds optional plan side-stream ranges
  (`yuuka_plan_add_parallel`, `yuuka_plan_execute_parallel`,
  `yuuka_plan_execute_profiled_parallel`, `yuuka_graph_create_parallel`): a
  plan owns ordered, non-overlapping `[begin, end)` fork/join ranges that
  execute on a caller-owned side stream, and plain execute/capture remains a
  serial bit-identical fallback. The Go wrapper exposes `Plan.AddParallel`,
  `ExecuteParallel`, `ExecuteProfiledParallel`, `CaptureGraphParallel`, and
  `ParallelRanges`. On the gfx1151 fast qwen4exp route one range per layer runs
  the Q8_0 shared-expert gate/up and down projections on the model side stream
  while the routed experts run on the main stream; the subIn quantization stays
  on the main stream, the fused or split reduce is the join operation, and no
  Go pointer or buffer lifetime changes. `Options.DisablePrefillSharedExpertOverlap`
  / `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` select the serial arm for A/B;
  both schedules are bit-identical natively and on the real model at
  128/512/2048 rows and repeated prefill. The serial shared-expert cell is
  20.37 ms at 2048 rows (13.18 gate/up + 7.18 down) and 70.94 ms at 8192 rows
  (46.44 + 24.50); UMA contention slowed the routed gate/up by 17.67 ms and the
  shared cells by 9.69 ms at 2048, and by 64.44 ms and 53.96 ms at 8192, so
  the measured wall gains are modest: CLI p50 default vs serial 0.103 vs
  0.105 s at prompt 128, 0.223 vs 0.225 s at 512, 0.739 vs 0.740 s at 2048
  (decode unchanged at 0.145-0.146 s), and 3.239 vs 3.259 s at 8192
  (-14 ms median pairwise). Attribution wall medians moved -1.77 ms at 2048
  and -2.44 ms at 8192, with the profiled event sums rising because side ops
  overlap in wall time. The overlap remains the gfx1151 fast-route default
  with the opt-out. Details are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

Estimated P5 total: **35–75 ms** (dense/HC 25–50, attention 5–15, GDN 5–15,
overlap 0–15; alternatives are not additive unless each passes its gate).

### P6. Minor projections and cleanup

- Landed 2026-12-19: ABI 50 adds `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1) on
  `PREFILL_Q8_0_PAIR`. Route 1 computes 32 channels of both beta and alpha
  matrices per wave (64 outputs) with four WMMA accumulators sharing one
  activation operand, panel-local accumulator arrays, and generic weight spans
  packed directly into the WMMA operand layout by bit-copying decoded half
  words; it supports every dense dtype of the op and requires a 32-aligned
  rank. Route 0 keeps the 16-channel paired kernel. The planner schedules the
  pair before the other GDN projections and selects route 1 for every 32-aligned
  rank except Q8_0 arms below 1024 rows, where route 0 is measured faster;
  `Options.DisablePrefillPairWide` / `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` keep
  route 0 for A/B. Both routes are bit-identical natively and on the real model
  at 128/512/2048 rows and repeated prefill. On the GSQ checkpoint at 2048 rows
  the 30 paired ops moved from 14.61-15.67 ms to 8.38-8.58 ms (target <= 8-9 ms
  met) with a -8.90 ms median pairwise wall delta. The detailed measurements
  are recorded in the
  [GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md#p6-ab-wide-betaalpha-pair-and-f16-expert-rows).
- Landed 2026-12-19: the `MOE_REDUCE_HC_COMBINE_Q8` F16 expert-row path reads
  eight columns per lane per iteration with a 16-byte nontemporal load unpacked
  into two float4 accumulators; the per-column arithmetic is bit-identical to
  the four-column fallback, and the fused down/reduce route now defaults to F16
  expert rows (`YUUKA_OP_FLAG_MOE_OUT_F16`) on the gfx1151 fast route with
  `Options.DisablePrefillMoEOutF16` / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` as the A/B
  opt-out. At 2048 rows the three-pair median moved down 72.16 -> 65.01 ms,
  reduce 64.22 -> 52.36 ms, and whole-plan wall -18.04 ms (median pairwise),
  exceeding the >= 10 ms threshold; the fast-route top-10, greedy, and teacher-forced PPL gates
  pass and the cosine range stays recorded as 0.988-0.997. The F16 rows are the
  round-to-nearest image of FP32 rows, so the route is not bit-identical;
  repeated prefill is exact and `TestRealQwen4ExpPrefillMoEOutF16Numerics` gates
  the fast-route numerics.
- ~~Fold `hc_scale_silu` into the HC up stage if P5.2 does not already remove
  it.~~ Landed in P5.2 as `YUUKA_HC_MIX_INPUT_SCALED_SILU` for the non-tiled
  FP32 input path; the W8A8 route stays fused in the MMQ F16 down epilogue.

Estimated P6 total: **5–10 ms**; measured at 2048 rows: pair wall median -8.90 ms
and F16 expert-row wall median -18.04 ms against the respective opt-outs.

## 4. Priority and expected milestones

The estimates below are planning ranges, not benchmark claims; every package
must land behind an A/B switch and be measured with the protocol in section 5.

| Milestone | Packages | Estimate from fresh 988 ms | tok/s at 2048 |
| --- | --- | ---: | ---: |
| M0 | Baseline/reproducibility harness | 988 ms | 2078 (record best 2161) |
| M1 | P1 routing scatter + router tile | ~930 ms | ~2200 |
| M2 | P2 producer epilogues + P3 HC W8A8 | ~885 ms | ~2310 |
| M3 | P4 MoE IQ kernel structure | ~810–830 ms | ~2470–2530 |
| M4 | P5 dense/HC/attention/GDN + P6 pair | ~720–760 ms | ~2700–2850 |
| M5 | Stretch: IQ LDS/prefetch, dense register/256 tile, attention packing, GDN, chunk cap | **~680–710 ms** | **~2880–3010** |

Implication: the conservative portfolio reaches about 2.6–2.8k; clearing 3000
requires most of P4/P5's upper estimates, fixed clocks/power, and likely the
M5 stretch items. The plan treats **<= 750 ms (2730 token/s)** as the first
hard acceptance gate and **<= 683 ms (3000 token/s)** as the stretch target,
with every intermediate route recorded in the GSQ report.

## 5. Validation and measurement protocol

For every package:

1. Run formatting, build, and static checks:
   `gofmt`, `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
   `go vet -tags hip ./...`.
2. Run focused native tests and the full `ctest --test-dir build
   --output-on-failure`: at minimum `hip_moe_f16_tile_invariance`,
   `hip_gemm_f16_tile_invariance`, `hip_hc_correctness`,
   `hip_plan_validation`, `hip_qsa_correctness`, `hip_iq_moe_correctness`,
   `hip_iq_moe_mmq_correctness`, and `hip_ssm_conv_f16_exact` when touched.
3. Run `go test ./...`, `go test -race ./...`, and the HIP Go tier
   `go test -tags hip -short ./engine/gpu/... ./backend/hip`.
4. Run the real-model GSQ gates with both `YUUKA_TEST_QWEN4_MODEL` and
   `YUUKA_TEST_QWEN4_SHARD`: `TestRealQwen4ExpGSQCPUPrefill`,
   `TestRealQwen4ExpGPUPrefillFastNumerics`, repeated prefill determinism on
   the same prompt, and `TestRealQwen4MTPMatchesGreedy` when routing or MoE
   changes.
5. Record the attribution at 2048 rows with the command in section 1 and the
   real wall cell:

   ```bash
   /tmp/opencode/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
     --backend hip --prompt-tokens 2048 --decode-tokens 8 \
     --warmup 1 --reps 3 --chunk-size 2048 --ctx 2176
   ```

6. Fix one GPU process, the power profile, and clock observations; record the
   starting clock/thermal state. Run alternating baseline/candidate repetitions
   because the current run-to-run spread between the fresh `0.986 s` and the
   recorded `0.948 s` is already about 4%. Attribution event sums are diagnostic
   and must not replace wall medians.
7. Keep the existing tolerances and gates; a new fast route may keep the
   recorded unmet 0.999 cosine criterion only with the same top-10, greedy
   continuation, and teacher-forced PPL evidence, and must not reduce those
   results. Update `docs/kernels.md`, the owning model report, and the route
   metadata in the same change.

## 6. Risks, open decisions, and rejected routes

Open decisions to resolve before or during implementation:

- Target prompt length: the 3000 target is defined for the 2048-token chunk.
  Confirm whether long-context 8192/32768 needs its own milestone after M4;
  short 128/512 prompts are weight-bound and are not expected to reach 3000
  under this plan. P5.5 measured prompt 8192 chunk 2048 at 2512 tok/s and
  prompt 32768 at 2339 tok/s; larger chunks were slower, so the long-context
  3000 target remains open.
- Fast-route numerical budget: P2/P3 format fusions and P4/P5 kernel changes
  should be bit-identical where possible; any move to F16 expert rows, BF16
  router, or re-encoded Q8 prefill requires a documented diverse-gate result
  first.
- Resource limits: 512-thread MoE/dense variants must fit gfx1151 VGPR/LDS
  limits without spilling; record `hipFuncGetAttributes` / resource output
  before keeping a tile. LDS is capped at 48 KiB static for the selected wide
  forms; use dynamic opt-in only with measured occupancy.
- Multi-stream overlap in P5.6 must fit the existing explicit stream/event/lifetime
  contract and graph capture; it is opt-in until measured. P5.6 measured the
  gfx1151 Q8_0 shared-expert overlap as bit-identical and selected it as the
  fast-route default with `DisablePrefillSharedExpertOverlap` as the opt-out;
  the measured gains are contention-limited (about 1-14 ms per prefill).
- A full GSQ Q8 prefill re-encode adds large resident memory and conversion
  time; it stays off unless a bounded per-shape A/B proves a gain that pays for
  the admission cost.

Rejected or do not repeat:

- F16 HC down projection reading an F16 norm: gufo measured pp2048 -18%; keep
  the int8 tiled HC-down operand and only improve its layout/kernel.
- Treating IQ codebooks as unsupported/int8-only: gufo measured pp2048 -30%
  for UD-IQ4_XS without a paired IQ WMMA kernel; improve the existing F16 IQ
  codebook route instead.
- `RmsNormCachedKernel` variants, wrapping the attention epilogue token loop,
  shrinking the sparse attention union-word list, or re-encoding a whole model
  without a memory/perf A/B: all are recorded rejections in gufo's Qwen4
  experiment log and are not part of this plan.
- Dense int8 MMQ direct-shape table extension on GSQ shapes was measured
  neutral (107.6 vs 109.0 ms dense at 512 rows) in the GSQ report; do not
  revisit without a different kernel structure.
- Our MoE F16 row placement is currently order-sensitive; do not switch to
  nondeterministic atomic scatter until the kernel passes a row-placement
  invariance test, otherwise repeated prefill can flip greedy tokens.
- The P2.1 producer multi-format epilogue is rejected: the copies are evicted
  by the 512-row block loops and interleaved projections, and consumers pay
  more cold-activation time than the removed cast/quantize passes saved. The
  plan keeps the standalone cast/quantize passes; see the P2.1 note above.
- The P1.3 block-per-token top-k is rejected: 52.89 µs versus 20.95 µs per
  2048-row launch for the warp-per-row router; keep the current warp-per-row
  top-k and tie-break.
- The P4 1024-thread wide F16 MoE CTA, direct fragment-store down epilogue,
  forced `__launch_bounds__(512)` (199 VGPR, 7 waves/SIMD), and half-wave
  metadata shuffle sharing are rejected: each measured slower than the
  512-thread 192-VGPR tiled wide route (see the P4 note above).
- The P5.1 256x256 StepK32 512-thread dense tile, LDS-transpose dense epilogue,
  register-resident half-weight SSM kernel, and raster groups of 2, 8, or all
  channel blocks are rejected at 2048 rows: each measured slower than the
  prefetched direct-store 256x128 tile with adaptive four-block wide-output
  raster order (see the P5.1 note above). The P5.5 all-channel group applies
  only when the F16 activation exceeds 24 MiB (above 6144 rows at 2048 input);
  it measured 278.68 ms faster on dense GEMM at 8192 rows and remains
  bit-identical.
- The P5.5 dense F16 row-block split (projecting in 2048-row blocks) was
  measured slower at 8192 rows (dense_gemm 1181 -> 1345 ms, wall
  3335 -> 3518 ms) and reverted. Raising `qwen4FastPrefillRowCap` above 2048
  was also rejected because larger chunks measured slower per token at depth
  8192 and 32768.
- The P5.2 512-thread 64-hidden-channel x four-stream tile, 512-thread
  256-token tile, weight-major launch order, register weight prefetch, and
  magic Q8_0 decode for HC weights are rejected: the tiles and launch order
  measured slower, the prefetch was neutral/slower, and the magic decoder was
  not bit-identical on the real checkpoint (see the P5.2 note above).

## 7. Reproduction references

- Baseline protocol and model hashes:
  [qwen4_35b_a3b_gsq_rco_iq3_xxs.md](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).
- Route and kernel contracts: [docs/kernels.md](../kernels.md).
- Benchmark protocol and metadata requirements: [docs/testing.md](../testing.md).
- Reference checkpoint and experiments in the sibling checkout:
  `../gufo/docs/models/qwen4-35b-a3b.md`,
  `../gufo/docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md`,
  `../gufo/docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md`,
  `../gufo/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp`,
  `kernels_attention.hip.cpp`, `kernels_gdn.hip.cpp`,
  `executor_layers.cpp`, and `engine.cpp`.
