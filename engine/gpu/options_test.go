//go:build hip && linux

package gpu

import (
	"reflect"
	"slices"
	"sort"
	"testing"
)

// optionFieldNames returns the exported field names of a model option struct.
func optionFieldNames(value any) []string {
	typ := reflect.TypeOf(value)
	names := make([]string, typ.NumField())
	for i := range names {
		names[i] = typ.Field(i).Name
	}
	sort.Strings(names)
	return names
}

// TestModelOptionPartition pins the partitioned option fields to the shared,
// qwen35, qwen4exp production, and qwen4exp tuning structs. A field that is
// dropped or duplicated fails here; a field placed in the wrong struct is a
// compile error at the call site because Open and OpenQwen4 take different
// option types.
func TestModelOptionPartition(t *testing.T) {
	sharedWant := []string{
		"Blocks", "BlockSize", "EnableGraph", "ForceDecodeGemv", "ForceMoEQ8",
		"GraphMinSteps", "KVType", "KVTypeSet", "LegacyDeltaNet", "NoPairFusion",
		"PrefillChunk",
	}
	qwen35Want := []string{
		"ForceTiledAttention", "Int8Matvec", "LegacyBlasAttention",
		"NoResidualFusion", "PrequantizedInt8",
	}
	qwen4Want := []string{
		"DisablePackedHCDown", "MTPAdaptiveDepth", "PackedHCDown",
		"PrefillFastNumerics", "ReencodePrefillQ8", "Tuning",
	}
	groups := []struct {
		name  string
		value any
		want  []string
	}{
		{"Prefill", PrefillTuning{}, []string{
			"DisableDenseF16", "DisableDenseLargeRaster", "DisableDenseMultiRow",
			"DisableDensePrefetch", "DisableGDNRowPair", "DisableGDNRowSplit",
			"DisablePairWide", "DisableSSMConv", "DisableTailFast",
			"DisableVerifyStreaming", "DisableW8A8", "DenseThreads", "DenseTile",
			"MMQDirectSwizzle", "MMQDirectTileJ", "RowLimit",
		}},
		{"MoE", MoETuning{}, []string{
			"DirectAllSchedule", "DisableF16Wide", "DisableMoEOutF16",
			"DisablePrefillF16", "DisableRouterTile", "DisableSharedExpertFusion",
			"DisableSharedExpertOverlap", "DisableTiles", "DisableVerifySelected",
			"ExpertRoute", "F16ReferenceRoute", "ForceF32Grouped", "RouterOrder",
			"VerifySelected",
		}},
		{"HC", HCTuning{}, []string{
			"CombineNormReRead", "DisableCombineNorm", "DisableMixRetile",
			"DisableQ8", "DisableRecon", "DisableReduceCombine", "NormBF16",
			"ReduceBlock", "ReduceRestage",
		}},
		{"Attention", AttentionTuning{}, []string{
			"DisableDenseSplit", "DisableFusion", "DisablePacked",
			"DisablePipeline", "TraceQSASelection",
		}},
		{"MTP", MTPTuning{}, []string{"Profile"}},
	}

	checkNames := func(label string, value any, want []string) []string {
		t.Helper()
		got := optionFieldNames(value)
		sort.Strings(want)
		if !slices.Equal(got, want) {
			t.Fatalf("%s option fields = %v, want %v", label, got, want)
		}
		return got
	}
	all := append([]string{}, checkNames("shared", Options{}, sharedWant)...)
	all = append(all, checkNames("qwen35", Qwen35Options{}, qwen35Want)...)
	all = append(all, checkNames("qwen4exp", Qwen4ExpOptions{}, qwen4Want)...)
	seen := map[string]string{}
	for _, item := range []struct {
		label string
		names []string
	}{{"shared", optionFieldNames(Options{})}, {"qwen35", optionFieldNames(Qwen35Options{})}, {"qwen4exp", optionFieldNames(Qwen4ExpOptions{})}} {
		for _, name := range item.names {
			if other, dup := seen[name]; dup {
				t.Fatalf("option field %s appears in both %s and %s", name, other, item.label)
			}
			seen[name] = item.label
		}
	}
	tuningSeen := map[string]string{}
	for _, g := range groups {
		names := checkNames("qwen4exp/"+g.name, g.value, g.want)
		for _, name := range names {
			if other, dup := tuningSeen[name]; dup {
				t.Fatalf("tuning field %s appears in both %s and %s", name, other, g.name)
			}
			if other, dup := seen[name]; dup {
				t.Fatalf("tuning field %s duplicates %s option field", name, other)
			}
			tuningSeen[name] = g.name
		}
	}
}

// TestModelOptionSignatures pins which option type each constructor accepts, so
// a qwen35-only option cannot be passed to the qwen4exp path or the reverse.
func TestModelOptionSignatures(t *testing.T) {
	check := func(name string, fn any, want reflect.Type) {
		t.Helper()
		typ := reflect.TypeOf(fn)
		if got := typ.In(typ.NumIn() - 1); got != want {
			t.Errorf("%s last parameter is %v, want %v", name, got, want)
		}
	}
	check("Open", Open, reflect.TypeOf(Qwen35Options{}))
	check("OpenQwen4", OpenQwen4, reflect.TypeOf(Qwen4ExpOptions{}))
	check("NewWithOptions", NewWithOptions, reflect.TypeOf(Qwen35Options{}))
	check("NewQwen4RuntimeWithOptions", NewQwen4RuntimeWithOptions, reflect.TypeOf(Qwen4ExpOptions{}))
}
