# Phase 5 — kernel ownership and measured-shape policy (S22-S23)

Status: **S22 landed with two recorded ownership exceptions; S23 blocked on
Q11.** Split from `yuuka-structure-optimization.md`
(revision 4) on 2026-12-08.
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S22, S23 |
| GPU | **Required** — both steps touch kernel translation units and must be validated with `ctest` and the measured cells. |
| Runtime behavior change | S22: none (pure code motion). **S23: dispatch semantics, deliberately** — the admitted shape set must not change, but the code that decides it moves. |
| Rough effort | ~3 days |
| Prerequisites | Phase 4 S25 preferred (so the file splits do not collide with S22's moves). **Do not land S23 in the same window as Phase 2 S14** — both change dispatch selection. |
| Blocking questions | Q11 (S23) — see index section 8. |

Ordering inside the phase is strict: **S22's documentation commit must precede
its move commit**, and **S23 is last**.

## 2. Guardrails for this phase

- **S22 is partly cosmetic.** Do the ownership table first and move only what the
  table says is misplaced. Do not reorganize the tree for aesthetics.
- **The `kernels/hip/` family split cannot become a build boundary**: cross-
  directory calls go both ways (`gemm/gemm_blas.hip:61,103` → `prefill/prefill.hip`;
  `attention/qsa.hip:1430` → `prefill/attention_wmma.hip`;
  `prefill/prefill.hip:1006,1013,1085` → `prefill/attention_wmma.hip` and
  `prefill/gdn_chunk.hip`; `gemm/lm_head.hip:425,506` → `gemv/gemv_row.hip`;
  `gemv/gemv_i8.hip:308` → `gemv/gemv_row.hip`). The single `yuuka_kernels.h`
  keeps the link graph unchanged, which is what makes the moves low risk.
- **S23 must not change which shapes are admitted.** It relocates policy; it does
  not revise it. Verify by comparing the served-shape sets before and after.
- Keep `mmq_tile.cuh`'s explicit "the layout itself must not diverge" contract
  and its `stage_weights_with` hook.
- Keep `yuuka_moe_tiles_compute_layout` as the single shared cross-language
  layout contract (Go via cgo, `bridge.cpp`, two kernel TUs, three tests, one
  bench).
- Do not split `yuuka_kernels.h`; do not unify the `quant.cuh` decoder families.

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| The `kernels/hip/` family split is not a dependency boundary and is documented nowhere. Misplacements: `hc_down_short_tail_kernel` in `gemm/wmma_gemm.hip:777`; `hc_up_read_mix_q8_kernel` in `gemm/wmma_gemm.hip:1401` (a second anonymous namespace opened at `:1345`); `moe_reduce_hc_combine_q8` in `ops/hc.hip:469`; `quantize_q8_1_kernel` and `silu_mul_quantize` in `gemm/mmq_gemm.hip:382`; 21 kernels spanning norm / rope / kv / embedding / attention / ssm / cast in `prefill/prefill.hip` (1,176 lines) | file read |
| `docs/kernels.md` (950 lines, with an operator inventory at section 4) mentions **zero** files under `kernels/hip/`; `docs/architecture.md` mentions zero; `AGENTS.md` section 7 says only `kernels/hip/  # Device kernels by operator family` without enumerating families | grep |
| `kernels/hip/**` is 36 files, 20,769 lines, 8 subdirectories; `yuuka_kernels.h` is 711 lines with 117 launchers | measured |
| Model-specific shape constants hard-coded in kernel TUs: `mmq_gemm.hip:47` `constexpr int64_t kDirectInput = 2560;`; `:744-750` `if (n_in == 2560 && (n_out == 10240 \|\| n_out == 12288))`; `:769-774` `packed_q6k_shape` (`n_in == 2560`, `n_out ∈ {6144,10240,12288}`); `:778-829` `measured_direct_shape` (~15 literal `(n_in, n_out)` pairs, comments naming "Qwen4 attention and GDN projections", "the qwen35moe prompt GEMMs", "Dense Qwen4 FFN projections"); `:831-834` `direct_q8_tile_j` ("the measured 8192->256 cell (the hyper-connection down projection)"); `hc.hip:11` `kHCMixWidth = 2560 / 4`; `hc.hip:753` `rows = 512, width = 2560 / 4`; `wmma_gemm.hip:772-773` `kHCShortK = 10240; kHCShortN = 320;`; `gemm_bf16_wmma.hip:325,328` literal `10240, 320` | file read |
| `measured_direct_shape` is exported to the bridge as `mmq_direct_serves` (`mmq_gemm.hip:997`) and consumed by `bridge.cpp:717` — i.e. the shape policy for a kernel route lives in the device-code TU | file read |
| `launch_hc_norm_packed_input` (`yuuka_kernels.h:291-294`) takes **no shape arguments at all** — its 512×2560×4 shape is implicit in the ABI, so the boundary cannot validate it and the bridge has to trust the caller (`validate_hc_packed_input_producer`, `bridge.cpp:948`) | file read |
| AGENTS.md 10.2: "Keep kernel code free of model-specific branches. Shape and quantization specialization belongs in dispatch." AGENTS.md 11.2: "Do not hard-code benchmark results into dispatch decisions without the measured table and version metadata." | AGENTS.md |

## 4. Steps

### S22 — Document kernel file ownership, then relocate only what is misplaced

- **Goal:** give `kernels/hip/` a contract, then make the tree match it.
- **Why:** the absence of a contract is the root cause of the misplacements —
  there is nothing to violate. `docs/kernels.md` names zero files under
  `kernels/hip/`.
- **Changes:**
  1. **Documentation commit (lands first):** add a file → operator ownership
     table covering all 36 kernel files to `docs/kernels.md` section 4, or a short
     `kernels/hip/README.md`. State the intended owner per file, and state
     explicitly that the family split is an ownership convention, not a build
     boundary.
  2. **Move commit (only what the table says is misplaced):** the two HC kernels
     to `ops/hc.hip`; `moe_reduce_hc_combine_q8` to `moe/`; split
     `prefill/prefill.hip` (casts → `ops/`, GDN chunk → consolidate with
     `prefill/gdn_chunk.hip`).
- **Acceptance:** the doc lands before the moves; the moves are pure code motion
  with `git diff -M` showing renames; the single `yuuka_kernels.h` keeps the link
  graph unchanged; `ctest` passes.
- **Risk:** low for the doc, low-medium for the moves. **Effort:** one day.
  **GPU:** yes.
- **Commit subjects:** `docs: record kernel file ownership in kernels.md`, then
  `kernels: move the misplaced kernels to their owning family`

**Outcome (2026-12-09):** the documentation commit landed earlier in
`09bca6b`/`6d10128`; the move commit landed as `fdbb513`. Moved verbatim: the
dense and paged KV row writers (prefill → attention, with their position mapping
into `kv.cuh`), the cast kernels and launchers (prefill → `gemm_blas.hip`), the
batched embedding gather (prefill → `embedding.hip`), and the fused MoE reduce +
hyper-connection combine (ops/hc → `moe/moe.hip`, with its F16 unpack helper and
`aligned16` shared through `common.cuh`). Two exceptions are recorded in the
ownership table instead of moved:

- The hyper-connection up-read-mix launchers stay with the GEMM files: their
  kernels are built on those files' WMMA/BF16 tile templates, so a move would
  first have to extract the tile machinery into a shared header.
- The GDN chunk kernels stay in `prefill/prefill.hip`: the recurrent-chunk entry
  also owns the SSM convolution, state update and gated norm, so consolidating
  them with `gdn_chunk.hip` needs a new internal interface.

`docs/kernels.md` no longer lists the moved kernels as misplacements.

### S23 — Relocate the measured-shape policy out of the kernel TUs

- **Goal:** satisfy AGENTS.md 10.2 and 11.2.
- **Why:** shape policy for a kernel route currently lives in device code, and
  one launcher takes no shape arguments at all, so the boundary cannot validate
  it.
- **Changes:**
  - Move `measured_direct_shape`, `packed_q6k_shape` and `direct_q8_tile_j` into
    a host-side dispatch translation unit (or the Go planner) as a documented
    measured-shape table carrying the ROCm/driver metadata AGENTS.md 11.2
    requires. Keep only the generic tile logic in `mmq_gemm.hip`.
  - Parameterize `launch_hc_norm_packed_input` on `hidden` / `streams` / `rows`
    and have the launcher return `hipErrorNotSupported` for shapes it does not
    serve, so `validate_hc_packed_input_producer` no longer has to trust the
    caller.
- **Blocking question (Q11):** host-side C++ TU or the Go planner? The planner is
  the AGENTS.md-consistent answer, but it moves the table across the cgo boundary.
- **Acceptance:** **the admitted shape set must not change** — verify by
  comparing the served-shape sets before and after, and by re-running the
  measured cells in `docs/benchmarks/*`; `ctest` passes; the shape table in
  `docs/kernels.md` records the environment metadata.
- **Risk:** medium-high — dispatch semantics, even though the admitted set is
  unchanged. **Effort:** 2 days. **GPU:** yes.
- **Commit subject:** `kernels: move the measured shape policy out of the device sources`

**Status (2026-12-09):** Q11 was resolved in favor of the host-side C++
translation unit. The measured direct-MMQ table and the Q8_0 token-tile rule
moved to `backend/hip/bridge/mmq_policy.cpp`/`.h`; the kernel TU receives
`direct` and `tile_j` from the bridge and keeps only the generic tile
selection. `launch_hc_norm_packed_input` now takes `hidden`/`streams`/`rows`
and returns `hipErrorNotSupported` for any other shape. The served-shape set
was verified unchanged by compiling the pre-move function bodies from `HEAD`
and the new policy TU into one grid program (10 dtypes × 13×13 widths × 11 row
counts = 18,590 cells, byte-identical output); `ctest -j4` passed 29/29 and the
HIP Go tier passed with `-count=1`. The `packed_q6k_shape` predicate named in
the original evidence no longer exists in the tree.

## 5. Phase verification

```bash
# GPU host required.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go vet -tags hip ./...
go test -race -short -tags hip ./...

# S22: git diff -M --stat must show renames only for the move commit.
# S23: dump the served-shape set before and after and diff it; re-run the
# measured cells recorded in docs/benchmarks/* and record the comparison.
```

## 6. Phase definition of done

- [ ] `docs/kernels.md` (or `kernels/hip/README.md`) names every kernel file and
      its owning operator family, and states that the split is an ownership
      convention rather than a build boundary.
- [ ] The misplaced HC, MoE and Q8_1 kernels live with their owning family; the
      move commit shows renames only.
- [ ] No kernel TU contains a model-named shape constant; the measured-shape
      table lives in a host-side TU or the planner and carries ROCm/driver
      metadata.
- [ ] `launch_hc_norm_packed_input` takes its shape as arguments and rejects
      unsupported shapes explicitly.
- [ ] The admitted shape set is unchanged, proven by a before/after diff and by
      re-running the measured cells.
- [ ] `mmq_tile.cuh`, `yuuka_moe_tiles_compute_layout` and the `quant.cuh`
      decoder families are untouched.
- [ ] No test was deleted, weakened, or re-pinned.
