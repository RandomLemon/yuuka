package opbindings

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	root := filepath.Join("..", "..")
	if _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil {
		t.Fatalf("locate repository root: %v", err)
	}
	return root
}

func readRepoFile(t *testing.T, root, rel string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	return string(data)
}

func parseIntConst(t *testing.T, pattern, text, label string) int {
	t.Helper()
	m := regexp.MustCompile(pattern).FindStringSubmatch(text)
	if len(m) < 2 {
		t.Fatalf("%s: constant not found (%s)", label, pattern)
	}
	raw := strings.TrimRight(m[1], "uUlL")
	value, err := strconv.ParseInt(raw, 0, 64)
	if err != nil {
		t.Fatalf("%s: parse %q: %v", label, m[1], err)
	}
	return int(value)
}

// TestFlashDecodeConstantsMatchKernel pins the hand-mirrored flash-decoding
// tile constants between engine/gpu/qwen35/model.go and
// kernels/hip/attention/attention.hip. A mismatch undersizes the decode
// attention scratch workspace (an out-of-bounds device write).
func TestFlashDecodeConstantsMatchKernel(t *testing.T) {
	root := repoRoot(t)
	goSrc := readRepoFile(t, root, "engine/gpu/qwen35/model.go")
	cuSrc := readRepoFile(t, root, "kernels/hip/attention/attention.hip")

	goWideContext := parseIntConst(t, `decodeAttentionWideContext\s*=\s*(\d+)`, goSrc, "qwen35 model.go")
	goTile := parseIntConst(t, `decodeAttentionTile\s*=\s*(\d+)`, goSrc, "qwen35 model.go")
	goWideTile := parseIntConst(t, `decodeAttentionWideTile\s*=\s*(\d+)`, goSrc, "qwen35 model.go")

	kMaxTile := parseIntConst(t, `constexpr\s+int\s+kFlashMaxTile\s*=\s*(\d+)`, cuSrc, "attention.hip")
	kWideContext := parseIntConst(t, `constexpr\s+int\s+kFlashWideContext\s*=\s*(\d+)`, cuSrc, "attention.hip")
	formula := regexp.MustCompile(`return\s+capacity\s*>\s*kFlashWideContext\s*\?\s*kFlashMaxTile\s*:\s*kFlashMaxTile\s*/\s*2\s*;`).FindString(cuSrc)
	if formula == "" {
		t.Fatal("attention.hip flash_tile formula is no longer the checked expression")
	}
	if goWideContext != kWideContext || goWideTile != kMaxTile || goTile != kMaxTile/2 {
		t.Fatalf("flash decode constants disagree: Go=(wideContext=%d tile=%d wideTile=%d) kernel=(wideContext=%d maxTile=%d tile=%d)",
			goWideContext, goTile, goWideTile, kWideContext, kMaxTile, kMaxTile/2)
	}
}

// TestF32RouterConstantsMatchNativeValidator pins the F32 router cell constants
// in backend/hip/route/paths.go against yuuka_types.h and the native alignment
// requirement in bridge_gemm.cpp.
func TestF32RouterConstantsMatchNativeValidator(t *testing.T) {
	root := repoRoot(t)
	goSrc := readRepoFile(t, root, "backend/hip/route/paths.go")
	hdr := readRepoFile(t, root, "backend/hip/bridge/yuuka_types.h")
	bridge := readRepoFile(t, root, "backend/hip/bridge/bridge_gemm.cpp")

	pairs := []struct {
		goName  string
		cName   string
		pattern string
	}{
		{"F32RouterMaxRows", "YUUKA_F32_ROUTER_MAX_ROWS", `#define\s+YUUKA_F32_ROUTER_MAX_ROWS\s+(\d+)u?`},
		{"F32RouterWideMinRows", "YUUKA_F32_ROUTER_WIDE_MIN_ROWS", `#define\s+YUUKA_F32_ROUTER_WIDE_MIN_ROWS\s+(\d+)u?`},
		{"F32RouterOrderRows", "YUUKA_F32_ROUTER_ORDER_ROWS", `#define\s+YUUKA_F32_ROUTER_ORDER_ROWS\s+(\d+)u?`},
	}
	for _, pair := range pairs {
		goValue := parseIntConst(t, `\b`+pair.goName+`\s*=\s*(\d+)`, goSrc, "paths.go")
		cValue := parseIntConst(t, pair.pattern, hdr, "yuuka_types.h")
		if goValue != cValue {
			t.Errorf("%s = %d, but %s = %d", pair.goName, goValue, pair.cName, cValue)
		}
	}
	goAlign := parseIntConst(t, `\bF32RouterAlign\s*=\s*(\d+)`, goSrc, "paths.go")
	alignMatch := regexp.MustCompile(`the F32 router tile forms require a (\d+)-byte aligned buffer`).FindStringSubmatch(bridge)
	if len(alignMatch) < 2 {
		t.Fatal("bridge_gemm.cpp F32 router alignment requirement not found")
	}
	cAlign, err := strconv.Atoi(alignMatch[1])
	if err != nil {
		t.Fatal(err)
	}
	if goAlign != cAlign {
		t.Errorf("F32RouterAlign = %d, but bridge_gemm.cpp requires %d-byte alignment", goAlign, cAlign)
	}
}
