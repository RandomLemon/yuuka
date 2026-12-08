package tensor

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"unicode"
)

// cxxIntArray extracts the initializer of a named C++ integer array. It is used
// only to pin the device codebooks to the Go reference tables, which are the
// source of truth for dequantization on both sides.
func cxxIntArray(t *testing.T, path, name string, want int) []int64 {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	pattern := regexp.MustCompile(`\b` + regexp.QuoteMeta(name) + `\s*(?:\[[^\]]*\])?\s*=\s*\{([^}]*)\}`)
	match := pattern.FindSubmatch(src)
	if match == nil {
		t.Fatalf("%s: array %s not found", path, name)
	}
	fields := strings.FieldsFunc(string(match[1]), func(r rune) bool {
		return r == ',' || unicode.IsSpace(r)
	})
	values := make([]int64, 0, len(fields))
	for _, field := range fields {
		field = strings.TrimSuffix(strings.TrimSuffix(field, "ull"), "ULL")
		field = strings.TrimSuffix(strings.TrimSuffix(field, "u"), "U")
		value, err := strconv.ParseInt(field, 0, 64)
		if err != nil {
			t.Fatalf("%s: parse %q: %v", name, field, err)
		}
		values = append(values, value)
	}
	if len(values) != want {
		t.Fatalf("%s has %d values, want %d", name, len(values), want)
	}
	return values
}

func compareTable(t *testing.T, name string, device, reference []int64) {
	t.Helper()
	if len(device) != len(reference) {
		t.Fatalf("%s has %d device values, want %d", name, len(device), len(reference))
	}
	for i := range device {
		if device[i] != reference[i] {
			t.Fatalf("%s[%d] = %d on the device, want the reference %d",
				name, i, device[i], reference[i])
		}
	}
}

// TestIQDeviceCodebooksMatchReference parses the codebook literals compiled
// into the HIP kernels and compares them element by element with the Go
// reference tables. The two copies exist because the device cannot use the Go
// data; this test is the link that keeps them identical.
func TestIQDeviceCodebooksMatchReference(t *testing.T) {
	deviceDir := filepath.Join("..", "kernels", "hip")
	decode := filepath.Join(deviceDir, "iq_decode.cuh")
	quant := filepath.Join(deviceDir, "quant.cuh")

	signs := cxxIntArray(t, decode, "k_ksigns_iq2xs", len(ksigns_iq2xs))
	signsRef := make([]int64, len(ksigns_iq2xs))
	for i, value := range ksigns_iq2xs {
		signsRef[i] = int64(value)
	}
	compareTable(t, "ksigns_iq2xs", signs, signsRef)

	iq2xxs := cxxIntArray(t, decode, "k_iq2xxs_grid", len(iq2xxs_grid))
	iq2xxsRef := make([]int64, len(iq2xxs_grid))
	for i, value := range iq2xxs_grid {
		iq2xxsRef[i] = int64(value)
	}
	compareTable(t, "iq2xxs_grid", iq2xxs, iq2xxsRef)

	iq2s := cxxIntArray(t, decode, "k_iq2s_grid", len(iq2s_grid))
	iq2sRef := make([]int64, len(iq2s_grid))
	for i, value := range iq2s_grid {
		iq2sRef[i] = int64(value)
	}
	compareTable(t, "iq2s_grid", iq2s, iq2sRef)

	iq3s := cxxIntArray(t, decode, "k_iq3s_grid", len(iq3s_grid))
	iq3sRef := make([]int64, len(iq3s_grid))
	for i, value := range iq3s_grid {
		iq3sRef[i] = int64(value)
	}
	compareTable(t, "iq3s_grid", iq3s, iq3sRef)

	iq3xxs := cxxIntArray(t, decode, "k_iq3xxs_grid", len(iq3xxs_grid))
	iq3xxsRef := make([]int64, len(iq3xxs_grid))
	for i, value := range iq3xxs_grid {
		iq3xxsRef[i] = int64(value)
	}
	compareTable(t, "iq3xxs_grid", iq3xxs, iq3xxsRef)

	iq4nl := cxxIntArray(t, quant, "k_values_iq4nl", len(kvalues_iq4nl))
	iq4nlRef := make([]int64, len(kvalues_iq4nl))
	for i, value := range kvalues_iq4nl {
		iq4nlRef[i] = int64(value)
	}
	compareTable(t, "values_iq4nl", iq4nl, iq4nlRef)
}
