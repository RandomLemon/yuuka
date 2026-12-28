//go:build hip && linux

package core

import "testing"

// TestProfileLeafName pins the leaf name both architectures' profiling code
// aggregates rows by.
func TestProfileLeafName(t *testing.T) {
	for _, tc := range []struct{ name, want string }{
		{"blk.3.attn_q.weight", "attn_q.weight"},
		{"attn_q.weight[1]", "attn_q.weight"},
		// The bracket suffix is removed first, so a name with both keeps its
		// layer prefix.
		{"blk.12.ffn_gate.weight[0]", "blk.12.ffn_gate.weight"},
		{"output.weight", "output.weight"},
		{"blk.7", "blk.7"},
		{"mtp.0.weight", "mtp.0.weight"},
	} {
		if got := ProfileLeafName(tc.name); got != tc.want {
			t.Errorf("ProfileLeafName(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}
}
