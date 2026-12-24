package qwen4exp

import "testing"

func TestConfigDefaultStopTokens(t *testing.T) {
	c := &Config{PLE: PLEConfig{EOSTokenID: 248044}}
	got := c.DefaultStopTokens()
	if len(got) != 1 || got[0] != 248044 {
		t.Fatalf("DefaultStopTokens = %v, want [248044]", got)
	}
	if nilCfg := (*Config)(nil); nilCfg.DefaultStopTokens() != nil {
		t.Fatal("nil config returned non-nil default stops")
	}
}
