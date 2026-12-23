package qwen4env

import (
	"strings"
	"testing"
)

func clearOverrideEnv(t *testing.T) {
	t.Helper()
	for _, name := range []string{
		"YUUKA_QWEN4_PREFILL_ROW_LIMIT",
		"YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP",
		"YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE",
		"YUUKA_QWEN4_NO_MOE_OUT_F16",
		"YUUKA_QWEN4_NO_PREFILL_TAIL_FAST",
	} {
		t.Setenv(name, "")
	}
}

func TestPrefillRowLimitEnv(t *testing.T) {
	clearOverrideEnv(t)
	got, err := FromEnv()
	if err != nil || got.PrefillRowLimit != 0 || got != (Overrides{}) {
		t.Fatalf("empty environment: %+v, err=%v", got, err)
	}
	for _, valid := range []string{"1", "8192", "16384"} {
		t.Setenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT", valid)
		got, err := FromEnv()
		if err != nil {
			t.Fatalf("row limit %q rejected: %v", valid, err)
		}
		want := Overrides{}
		switch valid {
		case "1":
			want.PrefillRowLimit = 1
		case "8192":
			want.PrefillRowLimit = 8192
		case "16384":
			want.PrefillRowLimit = 16384
		}
		if got != want {
			t.Fatalf("row limit %q: got %+v, want %+v", valid, got, want)
		}
	}
	for _, invalid := range []string{"0", "-5", "-1", "nope", " 8192"} {
		t.Setenv("YUUKA_QWEN4_PREFILL_ROW_LIMIT", invalid)
		if _, err := FromEnv(); err == nil || !strings.Contains(err.Error(), "YUUKA_QWEN4_PREFILL_ROW_LIMIT") {
			t.Fatalf("row limit %q error = %v, want named variable error", invalid, err)
		}
	}
}

func TestOptOutEnvFlags(t *testing.T) {
	flags := []struct {
		name string
		read func(Overrides) bool
	}{
		{"YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP", func(o Overrides) bool { return o.DisableSharedExpertOverlap }},
		{"YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE", func(o Overrides) bool { return o.DisablePrefillPairWide }},
		{"YUUKA_QWEN4_NO_MOE_OUT_F16", func(o Overrides) bool { return o.DisablePrefillMoEOutF16 }},
		{"YUUKA_QWEN4_NO_PREFILL_TAIL_FAST", func(o Overrides) bool { return o.DisablePrefillTailFast }},
	}
	for _, flag := range flags {
		for _, tc := range []struct {
			value string
			want  bool
		}{{"", false}, {"0", false}, {"true", false}, {"2", false}, {"1", true}} {
			clearOverrideEnv(t)
			t.Setenv(flag.name, tc.value)
			got, err := FromEnv()
			if err != nil {
				t.Fatalf("%s=%q returned error: %v", flag.name, tc.value, err)
			}
			if flag.read(got) != tc.want {
				t.Errorf("%s=%q: enabled=%t, want %t", flag.name, tc.value, flag.read(got), tc.want)
			}
		}
	}
}
