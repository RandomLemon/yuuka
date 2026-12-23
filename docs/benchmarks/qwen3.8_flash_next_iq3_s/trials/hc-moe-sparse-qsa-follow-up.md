# HC, MoE and sparse QSA follow-up

[Back to the benchmark release record](../../qwen3.8_flash_next_iq3_s.md#hc-moe-and-sparse-qsa-follow-up), which owns the shared environment and protocol.

The December 1, 2026 measurements use the runtime in the commit that adds
this section. They use the same model shard hashes, strix revision,
gfx1151 AI container, ROCm 10.1.0, and Go 1.24.4 as the release comparison.
The CPU governor was `performance` and GPU DPM was `auto`. Each timed
comparison runs one request with F16 KV, one warmup, three measured
repetitions, and 64 greedy decode steps. Prefill and TTFT include return
to the host. The principal comparison sets both engines' chunk or batch
cap to 512.

The fixed raw-ID stream hashes to
`e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30`.
The diverse stream uses `docs/architecture.md`, `docs/kernels.md`,
`docs/gguf.md`, `docs/serving.md`, `docs/testing.md`, and `AGENTS.md`
from commit `c95d916` in that order. Join the file bytes with one LF
separator. The text SHA-256 is
`362d81a9a8e79f5bca875434a6faac0f45500e5bff23be7c02fc92465f74dd0f`.
Use the GGUF tokenizer's raw `Encode` and serialize its first 8192 IDs
as little-endian int32. The resulting `diverse.i32` SHA-256 is
`2670a440755edcf5b0a2c2cb187ac2995ff177428d416646f1d2e9397f8bb417`.

The HC inject trial with BF16 activations diverged from the preceding
runtime on diverse text. The retained FP32 path restored the same
greedy output at 347, 512, and 1337 tokens. The flattened MoE schedule
kept the dual buckets. The uniform J=16 schedule measured 575.19 tok/s
on the fixed 512-token input versus 647.37 tok/s for the retained
schedule. On diverse 1337-token input it measured 547.73 versus
586.62 tok/s. IQ2_S gate/up remains split because the skewed sweep
measured 5.77 ms split versus 6.75 ms fused including quantization.

A trial using a 16-byte LDS IQ4 lookup lowered the J=16 down kernel
from 159 to 87 VGPRs and the fused gate/up kernel from 118 to 112.
Both used zero VGPR spills and zero global byte loads. The skewed
512-row IQ4_XS/IQ4_NL sweep fell from 10.96 to 10.00 ms and the
native IQ MoE CTest passed. The 512-token end-to-end trial diverged
from the register path at the first generated token on both corpora,
with 0/64 fixed and 1/64 diverse matching positions and a different
final argmax in both cases. The measured 770.86 and 712.63 tok/s
are diagnostic for that rejected trial. The shipped kernel uses the
verified register lookup.

The native sparse kernel uses 20,144 bytes of static LDS in the gfx1151
code-object metadata. A second 8,192-byte KV tile would raise that to
28,336 bytes and lower the LDS residency limit from three workgroups to
two, so sparse QSA keeps one KV tile. The prepared GDN kernel remains selected.
The 20-run device median at 512 rows was 41.15 ms over 36 prepared
layers versus 154.44 ms for chunkwise WY on the same 48-head shape.
The down-projection trial with 32-row tiles used 101.28 ms at 512 rows
versus 64.96 ms for 64-row tiles in the same model profile. Four Split-K
slices with 64-row tiles took 72.79 ms. The retained path keeps the
64-row tiles and prior split policy.

### P6b HC, dense IQ4 and short-tail trial

The P6b runtime fuses the four-channel HC injection into the norm kernel,
stores the residual with a non-temporal hint, reads the up/mix norm as BF16
when the opt-in `HCNormBF16` option is set, stages dense IQ4 weights for the
direct int8 WMMA path, and lowers the dense direct-MMQ row gate from 128 to 64
rows. All numbers below use the 512-row prefill, position 0, chunk 512, F16
KV, and the same prompt IDs.

Uninstrumented prefill (two warmups, five timed repetitions):

| Build | Median, ms | Tokens/s |
| --- | ---: | ---: |
| P6a baseline | 671.5 | 762.5 |
| P6b default | 656.1 | 780.3 |
| P6b with `HCNormBF16` | 599.9 | 853.5 |

At 73 rows the same harness measured 340.5 tokens/s (214.4 ms).

Device attribution over the 95 HC sublayers:

| Norm source | Norm and combine, ms | `hc_up_read_mix`, ms | `hc_down`, ms |
| --- | ---: | ---: | ---: |
| FP32 (default) | 34.74 | 31.94 | 63.79 |
| BF16 | 25.25 | 22.68 | 50.43 |

The fused injection removes the standalone 21.0 ms projection. A separate
3-way isolation run measured `hc_write_norm` 31.1 ms, `hc_inject` 21.0 ms,
`hc_up_read_mix` 20.9 ms, and `hc_down` 61.0 ms; the non-temporal residual
store changed the chain by less than 1 ms, so the residual store policy alone
does not explain the in-chain `hc_down` cost.

Dense IQ4 dropped from 24.7 to 20.0 ms at 512 rows. The direct row gate at
64 / 73 / 96 / 127 rows measured:

| Cell | 64 | 73 | 96 | 127 |
| --- | ---: | ---: | ---: | ---: |
| Q6_K 2560 -> 10240, ms | 0.393 -> 0.172 | 0.405 -> 0.337 | 0.416 -> 0.315 | 0.431 -> 0.328 |
| IQ4_XS 2560 -> 12288, ms | 0.400 -> 0.219 | 0.406 -> 0.369 | 0.428 -> 0.353 | 0.445 -> 0.364 |
| IQ4_NL 640 -> 2560, ms | 0.0388 -> 0.0197 | 0.0417 -> 0.0250 | 0.0457 -> 0.0268 | 0.0514 -> 0.0338 |

Two changes were rejected by measurement and reverted: a one-stream-at-a-time
`hc_up_read_mix` loop (165 VGPRs but 20.6 -> 27.6 ms in the isolation chain
and 22.7 -> 39.1 ms in the model attribution) and aligned four-byte Q6_K span
loads (1-5% slower at 512 rows). The retained four-stream mix kernel uses 187
VGPRs with zero spills. Dense direct IQ4 kernels use 96-114 VGPRs with zero
spills and zero `global_load_u8`. `HCNormBF16` remains off by default. Its
three-prompt prefill output and 512-row top-1 match the FP32 norm, and the
P6c parity run verified the fixed ten-length and diverse eight-length gates:
fixed is exact, diverse forks at seven of eight lengths.

Reproduction: build the HIP library with `-DCMAKE_HIP_ARCHITECTURES=gfx1151`,
then run the attribution with
`go test -tags 'hip profile' ./engine/gpu -run '^$' -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v`
and `YUUKA_TEST_QWEN4_MODEL` plus `YUUKA_QWEN4_PROFILE_ROWS=512`, and the
throughput harness with
`go run -tags hip ./bench/prefill-compare -model "$MODEL" -tokens "$TOKENS" -prompt 512 -chunk 512 -warmup 2 -reps 5`.

### Fixed corpus, matched chunk 512

All ten lengths match strix and the P5a control at 64/64 greedy output
tokens and the same final argmax.

| Prompt tokens | Yuuka prefill, tok/s | Strix prefill, tok/s | Yuuka decode, tok/s | Strix decode, tok/s | Yuuka TTFT, ms | Strix TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 268.25 | 278.85 | 23.83 | 25.83 | 272.34 | 261.85 |
| 128 | 458.72 | 417.24 | 23.78 | 25.82 | 279.24 | 306.84 |
| 347 | 605.32 | 711.58 | 23.59 | 25.86 | 573.46 | 487.71 |
| 512 | 629.57 | 791.58 | 23.46 | 25.83 | 813.47 | 646.87 |
| 513 | 636.66 | 741.32 | 23.49 | 25.99 | 805.98 | 692.07 |
| 1337 | 638.81 | 740.02 | 22.86 | 25.92 | 2093.16 | 1806.75 |
| 2048 | 641.95 | 778.05 | 21.86 | 24.33 | 3190.52 | 2632.29 |
| 2113 | 602.03 | 729.66 | 21.86 | 24.40 | 3510.01 | 2895.92 |
| 4127 | 602.08 | 711.43 | 21.89 | 24.27 | 6854.74 | 5801.07 |
| 8192 | 637.11 | 728.63 | 21.80 | 24.02 | 12858.34 | 11243.01 |

The four canonical prompts remain below the 460, 820, 780, and 720 tok/s
targets. Yuuka leads strix at 128 tokens. The 8192-token result is
1.2% higher than the 512-token result.

A separate paired replay alternated P5a and P5b on the same inputs and
preserved both 64-token continuations and final argmaxes. At 512 tokens it
measured 653.05 versus 654.78 tok/s, and at 8192 it measured 623.94 versus
634.24 tok/s. This replay compares runtime versions. The matched strix
comparison uses the measurements in the table.

### Diverse corpus, matched chunk 512

All eight lengths match the P5a and P4b continuations at 64/64 positions
and the same final argmax. Strix measurements use the same recorded IDs
and the reference runs from the P5a verification. The last two columns
compare generated token positions against strix. The final argmax differs
from strix at each of these lengths.

| Prompt tokens | P5a prefill, tok/s | P5b prefill, tok/s | Strix prefill, tok/s | Matching output positions | First differing output position |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 240.61 | 246.27 | 260.63 | 19/64 | 20 |
| 347 | 553.37 | 551.91 | 607.90 | 62/64 | 63 |
| 512 | 614.79 | 624.66 | 752.72 | 30/64 | 31 |
| 1337 | 586.62 | 607.77 | 701.41 | 17/64 | 17 |
| 2048 | 623.06 | 622.49 | 724.24 | 4/64 | 5 |
| 2113 | 571.15 | 595.53 | 711.99 | 1/64 | 2 |
| 4127 | 584.44 | 560.51 | 670.15 | 15/64 | 16 |
| 8192 | 563.39 | 579.51 | 662.57 | 41/64 | 38 |

The diverse throughput and reference parity gates remain open.

### Graph replay, chunk 512

Both graph runs activated replay and matched direct execution at all 64
generated positions and the final argmax.

| Prompt tokens | Graph prefill, tok/s | Graph decode, tok/s | Graph TTFT, ms |
| ---: | ---: | ---: | ---: |
| 512 | 651.85 | 23.14 | 785.67 |
| 8192 | 605.72 | 21.60 | 13524.74 |

### Service mode, fixed corpus

This Yuuka-only comparison uses direct execution with F16 KV. All three
1024-row chunk runs match the corresponding 512-row runs at 64/64 output
tokens and the final argmax.

| Prompt tokens | Chunk 512 prefill, tok/s | Chunk 1024 prefill, tok/s | Chunk 512 TTFT, ms | Chunk 1024 TTFT, ms |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 641.95 | 665.71 | 3190.52 | 3076.64 |
| 4127 | 602.08 | 626.93 | 6854.74 | 6583.09 |
| 8192 | 637.11 | 636.40 | 12858.34 | 12872.61 |

The prefix-cache benchmark used 512 shared tokens, a 64-token suffix, and
16 outputs. Median TTFT was 1148.05 ms cold and 326.03 ms on a prefix hit.
Both modes peaked at 37 KV pages and retained 36 after the request. The
CLI graph chat smoke generated eight tokens and reached its stop condition.

### Device attribution

| Operation group | Profile condition | P5a, ms | P5b, ms |
| --- | --- | ---: | ---: |
| HC down | 512 rows, position 0 | 63.36 | 63.98 |
| SSM alpha and beta | 512 rows, position 0 | 11.27 | 4.73 |
| Sparse QSA | 512 rows, position 7680 | 56.56 | 60.32 |
| QSA selection | 512 rows, position 7680 | 7.25 | 7.68 |

The SSM projection sum meets the 6.5 ms limit. HC down and sparse
attention remain above 26 ms and 42 ms, respectively.

### P6c acceptance trial

The December 2, 2026 acceptance, on runtime commit `8e7cbec`, runs five
interleaved `yuuka` / `strix` rounds over the fixed and diverse streams with
`chunk = 512`, F16 KV, one warmup and three measured prefill repetitions per
engine per round, plus 64 greedy decode steps. Each value is the median
`tok/s` of the five round medians; the ratio is `yuuka / strix`.

| Corpus & length | Yuuka tok/s | Strix tok/s | Ratio | 1.10x gate |
| --- | ---: | ---: | ---: | --- |
| Fixed 73 | 348.0 | 288.7 | 1.205 | pass |
| Fixed 128 | 539.4 | 403.0 | 1.338 | pass |
| Fixed 512 | 768.6 | 774.9 | 0.992 | fail |
| Fixed 2048 | 758.9 | 769.8 | 0.986 | fail |
| Fixed 8192 | 738.1 | 693.3 | 1.065 | fail |
| Diverse 347 | 660.5 | 603.6 | 1.094 | fail |
| Diverse 512 | 727.6 | 719.5 | 1.011 | fail |
| Diverse 1337 | 696.8 | 677.4 | 1.029 | fail |
| Diverse 8192 | 705.4 | 681.4 | 1.035 | fail |

Greedy output matches `strix` at `64/64` in every round for the five fixed
lengths, and at `64/64` for all ten in the P6c.0 parity run. On the diverse
stream the counts are stable at `33/30/29/42` of 64 for 347/512/1337/8192
tokens, matching the corpus's recorded `strix` disagreement.

`HCNormBF16` stays off: fixed text is exact under it, but the diverse
continuation forks at seven of eight lengths. The HC register-cache A/B
measured no net wall gain and was reverted. The side-stream step was not
opened: the measured shared-expert share is 16.1..17.5 ms, a net overlap bound
of about 16 ms. The 4-row sparse QSA step was opened later, when the union
ratio was measured instead of assumed, and was refuted on timing (see the
P7.3/P7.4 trials below). No runtime changes remain from this phase; the
only code change is the attribution benchmark printing its rows to stdout,
because Go trims benchmark logs after ten newlines.

### P7.2C acceptance trial

The December 2, 2026 P7.2C trial, on the build with the reconstructed
hyper-connection norm, uses the same interleaved protocol (five AB/BA rounds,
`chunk = 512`, F16 KV, one warmup, three measured prefills, 64 greedy decode
steps).

| Corpus & length | Yuuka tok/s | Strix tok/s | Ratio | 1.10x gate |
| --- | ---: | ---: | ---: | --- |
| Fixed 73 | 346.1 | 290.6 | 1.191 | pass |
| Fixed 128 | 550.0 | 403.5 | 1.363 | pass |
| Fixed 512 | 806.9 | 805.6 | 1.002 | fail |
| Fixed 2048 | 813.2 | 806.8 | 1.008 | fail |
| Fixed 8192 | 750.9 | 702.2 | 1.069 | fail |
| Diverse 347 | 676.5 | 610.3 | 1.109 | pass |
| Diverse 512 | 755.1 | 724.7 | 1.042 | fail |
| Diverse 1337 | 728.2 | 683.2 | 1.066 | fail |
| Diverse 8192 | 734.5 | 670.4 | 1.096 | fail |

Greedy agreement with `strix` is unchanged: `64/64` on every fixed length in
every round, and `33/34/29/42` of 64 on the diverse stream. The same-day host
drift is the size of the reported movement at 8192, so the two long cells are
not attributed to the change: yuuka fixed 8192 improved 341 ms while strix
stayed within 6 ms, and strix diverse 8192 itself moved 382 ms slower than its
P6c median.

### P7.3 and P7.4 trials

Three further trials ran on top of the P7.2C build. None changed the runtime,
and each closed a measured candidate rather than a hypothesis:

| Trial | Measured | Outcome |
| --- | --- | --- |
| `hc_down` row tile 128 / split 4 / split 1 | down projection `52.1 / 47.4 / 99.9 ms` against `39.9 ms` for tile 64, split 2 | refuted, no dispatch change |
| Routed-expert assignment tile `J=64` | gate/up `3.09 ms` for IQ3_S but `3.45` for IQ2_S and `2.98` for IQ3_XXS against `3.32 / 2.87` at `J=32` | refuted, table unchanged |
| Four-row QSA union ratio | `0.201` at chunk end 2048, `0.307..0.331` at 4096, `0.351..0.400` at 7680 | measured, kernel attempted |
| Four-row union attention kernel | `187.7 / 189.6 ms` against `56.6 / 60.3 ms` at chunk end 7680 | refuted, reverted |

The union kernel failed on staging arithmetic rather than on correctness: it
merges the four rows' selections but still runs one row pass after another, so
it stages `4 x |union| = 5.6` row-lists where the per-row kernel stages `4`.
Its output stays within `6.6e-4` of the per-row kernel and the scalar reference,
and the native suite passes 19/19, but the attention bin grows from 8.2% to
21.7% of the chunk. A variant that pays would have to keep four rows' online
softmax state resident, about four times the 99 VGPRs of the current 12-head
kernel.

After these trials the hard-cell state is the P7.2C table above: three of nine
cells clear 1.10x and the deficits concentrate in dense GEMM (`56.9 ms` at fixed
512) and the routed-expert gate/up (`165 ms`).

