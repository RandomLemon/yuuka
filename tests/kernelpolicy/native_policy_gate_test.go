package kernelpolicy

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestNoPrefillAttentionPolicyInNativeDispatch asserts that the bridge no
// longer evaluates the measured paged-prefill attention predicate. The planner
// resolves the geometry into the tiled flag and writes the position thresholds
// into f[1..3]; dispatch compares those explicit fields against the execution
// position. A call to the native predicate would put a measured policy back
// into dispatch (AGENTS.md section 3.1: the planner owns every measured route,
// tile, split, and order selection).
func TestNoPrefillAttentionPolicyInNativeDispatch(t *testing.T) {
	dir := filepath.Join("..", "..", "backend", "hip", "bridge")
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || (!strings.HasSuffix(name, ".cpp") && !strings.HasSuffix(name, ".h")) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if strings.Contains(string(data), "attention_wmma_preferred") {
			t.Errorf("%s evaluates the measured paged-prefill attention predicate; the planner writes the tiled flag and the thresholds", name)
		}
	}
}
