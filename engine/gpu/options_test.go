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

// TestModelOptionPartition pins the partitioned option fields to exactly one of
// the shared, qwen35, or qwen4exp structs. A field that is dropped or duplicated
// fails here; a field placed in the wrong struct is a compile error at the call
// site because Open and OpenQwen4 take different option types.
func TestModelOptionPartition(t *testing.T) {
	want := []string{
		"Blocks", "BlockSize", "DisableMoEPrefillF16", "DisableMoETiles",
		"DisableMoEVerifySelected",
		"DisablePackedHCDown", "DisablePrefillDenseF16", "DisablePrefillDenseMultiRow",
		"DisablePrefillDensePrefetch", "DisablePrefillHCMixRetile",
		"DisablePrefillAttentionFusion", "DisablePrefillHCCombineNorm", "DisablePrefillHCQ8", "DisablePrefillReduceCombine", "DisablePrefillSSMConv", "DisablePrefillW8A8",
		"DisablePrefillSharedExpertFusion", "DisablePrefillSharedExpertOverlap",
		"DisablePrefillPairWide",
		"DisablePrefillTailFast",
		"DisablePrefillQSAPipeline", "DisablePrefillQSADenseSplit", "DisablePrefillGDNRowSplit", "DisableQSAPacked", "DisableRouterTile", "DisableVerifyStreaming", "EnableGraph", "ForceDecodeGemv", "ForceMoEF32Grouped",
		"ForceMoEQ8", "ForceTiledAttention", "GraphMinSteps", "HCNormBF16",
		"Int8Matvec", "KVType", "KVTypeSet", "LegacyBlasAttention", "LegacyDeltaNet",
		"MTPAdaptiveDepth", "MoEF16ReferenceRoute", "MoEVerifySelected",
		"DisableMoEF16Wide",
		"NoPairFusion", "NoResidualFusion", "PackedHCDown", "PrefillChunk",
		"PrefillDenseThreads", "PrefillDenseTile", "PrefillExpertRoute",
		"DisablePrefillMoEOutF16", "PrefillFastNumerics", "PrefillRowLimit",
		"PrequantizedInt8", "ReencodePrefillQ8", "TraceQSASelection",
		"DisableDenseLargeRaster", "DisableGDNRowPair", "F32RouterOrder",
		"MMQDirectTileJ", "MMQDirectSwizzle", "MoEMMQDirectAllSchedule",
	}
	sort.Strings(want)
	got := append(optionFieldNames(Options{}),
		optionFieldNames(Qwen35Options{})...)
	got = append(got, optionFieldNames(Qwen4ExpOptions{})...)
	sort.Strings(got)
	if !slices.Equal(got, want) {
		t.Fatalf("option fields = %v, want %v", got, want)
	}
	shared := optionFieldNames(Options{})
	qwen35 := optionFieldNames(Qwen35Options{})
	qwen4 := optionFieldNames(Qwen4ExpOptions{})
	for _, pair := range [][2][]string{{shared, qwen35}, {shared, qwen4}, {qwen35, qwen4}} {
		for _, name := range pair[1] {
			if slices.Contains(pair[0], name) {
				t.Fatalf("option field %s appears in two option structs", name)
			}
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
