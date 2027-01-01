# Qwen4exp UD-Q4_K_M MTP decode regression: the selected-expert verify route

Status: root cause identified, no fix landed. The UD MTP cells in
[benchmarks/qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md) were measured on
tree `5262df9` (2026-12-16) and are stale; they must be re-measured after a fix.

## Symptom

`BenchmarkRealQwen4GPUMTP` on `Qwen4-35B-A3B-UD-Q4_K_M`, prompt 128, 128
generated tokens, graph off, on an AMD Radeon 8060S (`gfx1151`, 20 CUs) with
HIP 7.16.26385:

| Config | Record (tree `5262df9`) | HEAD `4b61cc7` |
| --- | --- | --- |
| max draft 3 | 46.62 tok/s, decode 2745.49 ms, accepted 122 / 128 | 21.89-21.95 tok/s, decode ~5850 ms, accepted 121 / 129 |
| max draft 4 | 52.40 tok/s, decode 2442.97 ms, accepted 123 / 130 | 16.0-17.5 tok/s, decode 7300-7992 ms, accepted 112 / 146 |

Two further observations narrow the scope:

- Plain decode on the same checkpoint is unchanged: 43.46 tok/s at HEAD against
  the recorded 43.40 tok/s.
- The GSQ-RCO IQ3_XXS checkpoint is unaffected: 90.16-90.37 tok/s at HEAD
  against the recorded 89.63 tok/s.

Draft acceptance is essentially unchanged, so the regression is in the cost of
a verify step, not in draft quality.

## Root cause

Commit `2d4a9e0` (2026-12-17, "qwen4exp: add small-batch MTP verify routes")
routes the MTP verify block through the selected-expert MoE route whenever the
verify batch has two to eight rows:

```go
// engine/gpu/qwen4exp/plan_qwen4exp_prefill_ffn.go
const qwen4MoEVerifySelectedMaxRows = 8
if rows < 2 || rows > qwen4MoEVerifySelectedMaxRows || m.opts.Tuning.MoE.DisableVerifySelected {
    // grouped work-tile route
}
```

The predicate depends on the row count only. It ignores the expert weight
layout, so the route is applied to Q4_K expert weights (UD) where it is slower
than the grouped work-tile route it replaced. The opt-out is
`Options.Tuning.MoE.DisableVerifySelected`, exposed to the benchmark as
`YUUKA_QWEN4_MOE_VERIFY_SELECTED=0`.

### A/B on the opt-outs at HEAD

| Configuration | tok/s | decode |
| --- | --- | --- |
| default | 21.89 | 5846.35 ms |
| `YUUKA_QWEN4_DISABLE_VERIFY_STREAMING=1` | 20.68 | 6190.40 ms |
| `YUUKA_QWEN4_MOE_VERIFY_SELECTED=0` | **56.52** | **2264.68 ms** |
| both opt-outs | 49.29 | 2596.87 ms |

Disabling the selected-expert verify route recovers 2.58x and lands above the
recorded 46.62 tok/s, so the rest of the MTP work that landed with and after
`2d4a9e0` (draft graph capture, prefix snapshot reuse, verify streaming) is a net
gain. Verify streaming is not part of the regression.

## Bisection

`5262df9..72bf955` contains 13 commits, almost all of them MTP work. Each
candidate was built in its own worktree and measured with the command below;
`tok_s` is the first repetition of max draft 3.

| Commit | Date | tok/s | Verdict |
| --- | --- | --- | --- |
| `5262df9` | 2026-12-16 | 46.46 | reproduces the record |
| `1d6a055` | 2026-12-17 | 46.22 | last good |
| `2d4a9e0` | 2026-12-17 | 26.63 | **first bad** |
| `ad74baf` | 2026-12-17 | 26.69 | bad |
| `0762ee0` | 2026-12-17 | 27.74 | bad |
| `72bf955` | 2026-12-17 | 25.64 | bad |
| `4b61cc7` (HEAD) | - | 21.95 | bad |

The regression therefore predates the Phase 3 schema and planner work; the
kernel and plan-path sweeps measured during Phase 3 show no decode regression,
which is consistent with this finding.

## Why only the UD checkpoint

The selected-expert verify route skips the assignment bins and uses a four-row
warp tile in the selected down kernel. That trade is favourable for the
IQ3_XXS expert weights of the GSQ-RCO checkpoint and unfavourable for the Q4_K
expert weights of the UD checkpoint. Because the predicate ignores the weight
layout, both checkpoints take the same route, and only UD loses.

## Reproduction

```bash
YUUKA_TEST_QWEN4_MODEL=<UD shard 1 of 2> YUUKA_QWEN4_MTP_PROMPT=128 \
YUUKA_QWEN4_MTP_DECODE=128 YUUKA_QWEN4_MTP_DRAFT=3 \
go test -tags 'hip profile' ./engine/gpu/qwen4exp -run '^$' \
  -bench BenchmarkRealQwen4GPUMTP -benchtime=1x -v -timeout 3000s
```

Add `YUUKA_QWEN4_MOE_VERIFY_SELECTED=0` to recover about 56 tok/s. The GSQ-RCO
checkpoint needs `YUUKA_TEST_QWEN4_SHARD=<ngram Q8_0 shard>`; without it the
benchmark reader fails with "missing split shard 1".

## Fix options

1. Make the selected-expert verify route conditional on the weight layout, with
   the measurement above as the evidence for the per-layout decision.
2. Keep the route but gate it on a measured per-layout comparison instead of
   the row count alone, so a layout that does not benefit keeps the grouped
   work-tile route.
3. Revert the selected-expert verify route from `2d4a9e0` and keep the rest of
   that commit.

Whichever option lands, the UD MTP cells in the benchmark report must be
re-measured on the fixed tree, and the decision must stay reachable as an
explicit A/B switch rather than a silent default.

## Environment

AMD Radeon 8060S (`gfx1151`, 20 CUs) in an AMD Ryzen AI Max+ 395, HIP
7.16.26385. The kernel driver version was not exposed by the host and the power
profile was not recorded; the A/B numbers above were taken back to back in one
session, so the comparison does not depend on either.
