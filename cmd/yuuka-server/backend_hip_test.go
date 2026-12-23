//go:build hip && linux

package main

import "testing"

func TestQwen4ServerPrefillRowLimitEnv(t *testing.T) {
	t.Setenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT", "")
	if rows, err := qwen4PrefillRowLimitEnv(); err != nil || rows != 0 {
		t.Fatalf("empty override: rows=%d err=%v", rows, err)
	}
	t.Setenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT", "16384")
	if rows, err := qwen4PrefillRowLimitEnv(); err != nil || rows != 16384 {
		t.Fatalf("valid override: rows=%d err=%v", rows, err)
	}
	for _, text := range []string{"0", "-1", "nope"} {
		t.Setenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT", text)
		if _, err := qwen4PrefillRowLimitEnv(); err == nil {
			t.Fatalf("override %q accepted", text)
		}
	}
}

func TestQwen4ServerPrefillPairWideEnv(t *testing.T) {
	t.Setenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE", "")
	if qwen4DisablePrefillPairWideEnv() {
		t.Fatal("pair wide disabled with empty env")
	}
	t.Setenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE", "1")
	if !qwen4DisablePrefillPairWideEnv() {
		t.Fatal("pair wide not disabled with env 1")
	}
}

func TestQwen4ServerSharedExpertOverlapEnv(t *testing.T) {
	t.Setenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", "")
	if qwen4DisableSharedExpertOverlapEnv() {
		t.Fatal("overlap disabled with empty env")
	}
	t.Setenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", "1")
	if !qwen4DisableSharedExpertOverlapEnv() {
		t.Fatal("overlap not disabled with env 1")
	}
}

func TestQwen4ServerPrefillMoEOutF16Env(t *testing.T) {
	t.Setenv("YUUKA_QWEN4_NO_MOE_OUT_F16", "")
	if qwen4DisablePrefillMoEOutF16Env() {
		t.Fatal("F16 MoE output disabled with empty env")
	}
	t.Setenv("YUUKA_QWEN4_NO_MOE_OUT_F16", "1")
	if !qwen4DisablePrefillMoEOutF16Env() {
		t.Fatal("F16 MoE output not disabled with env 1")
	}
}

func TestQwen4ServerPrefillTailFastEnv(t *testing.T) {
	t.Setenv("YUUKA_QWEN4_NO_PREFILL_TAIL_FAST", "")
	if qwen4DisablePrefillTailFastEnv() {
		t.Fatal("fast tail disabled with empty env")
	}
	t.Setenv("YUUKA_QWEN4_NO_PREFILL_TAIL_FAST", "1")
	if !qwen4DisablePrefillTailFastEnv() {
		t.Fatal("fast tail not disabled with env 1")
	}
}
