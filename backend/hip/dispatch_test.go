//go:build hip && linux

package hip

import (
	"errors"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestAddGemvRejectsUndersizedBuffer(t *testing.T) {
	dev := openTestDevice(t)
	plan, err := dev.NewPlan()
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	w, err := dev.Alloc(16)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	x, err := dev.Alloc(256 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	out, err := dev.Alloc(4 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if err := plan.AddGemv(w, x, out, 256, 4, tensor.Q4_K); err == nil {
		t.Fatal("undersized weight buffer was accepted")
	}
	if plan.OpCount() != 0 {
		t.Fatalf("rejected operation was added: %d", plan.OpCount())
	}
}

func TestAttentionHeadDimUnsupported(t *testing.T) {
	var plan Plan
	cases := []struct {
		name string
		err  error
	}{
		{
			name: "prefill",
			err:  plan.AddAttentionPrefillAt(nil, 0, nil, nil, nil, 0, 1, 1, 257, 257, 1, 1, 1),
		},
		{
			name: "paged decode",
			err:  plan.AddAttentionPagedAt(nil, nil, nil, nil, nil, nil, 1, 1, 257, 257, 1, 1, 1, 1),
		},
		{
			name: "paged prefill",
			err:  plan.AddAttentionPrefillPagedAt(nil, 0, nil, nil, nil, 0, nil, 1, 1, 257, 257, 1, 1, 1, 1),
		},
	}
	for _, tc := range cases {
		if !errors.Is(tc.err, ErrUnsupported) {
			t.Errorf("%s: error = %v, want ErrUnsupported", tc.name, tc.err)
		}
	}
}

func TestSelectPrefillPath(t *testing.T) {
	cases := []struct {
		name      string
		dtype     tensor.DType
		rows      int64
		nIn, nOut int64
		want      PrefillPath
	}{
		{"q4k wide single", tensor.Q4_K, 1, 2560, 9216, PrefillStreaming},
		{"q4 wide short", tensor.Q4_K, 4, 2560, 9216, PrefillStreaming},
		{"q4 tall short", tensor.Q4_K, 4, 9216, 2560, PrefillStreaming},
		{"q4 tall batch8", tensor.Q4_K, 8, 9216, 2560, PrefillStreaming},
		{"q4 wide cap+1", tensor.Q4_K, 17, 2560, 9216, PrefillWMMA},
		{"q5 narrow", tensor.Q5_K, 16, 2560, 1024, PrefillStreaming},
		{"q6 tall cap", tensor.Q6_K, 16, 9216, 2560, PrefillStreaming},
		{"q6 tall cap+1", tensor.Q6_K, 17, 9216, 2560, PrefillWMMA},
		{"q4 output too narrow", tensor.Q4_K, 2, 2560, 32, PrefillBatchedGemv},
		{"q4 input unaligned", tensor.Q4_K, 4, 128, 1024, PrefillWMMA},
		{"q8 wide", tensor.Q8_0, 4, 2560, 4096, PrefillWMMA},
		{"q8 narrow", tensor.Q8_0, 2, 2560, 32, PrefillBatchedGemv},
		{"q6 wide batch32", tensor.Q6_K, 32, 2560, 8192, PrefillWMMA},
		{"q4k wide 128", tensor.Q4_K, 128, 2560, 9216, PrefillMMQ},
		{"q4k wide 256", tensor.Q4_K, 256, 2560, 9216, PrefillMMQ},
		{"q4k wide cap", tensor.Q4_K, 16, 2560, 9216, PrefillStreaming},
		{"q6k tall 256", tensor.Q6_K, 256, 9216, 2560, PrefillMMQ},
		{"q6k tall 512", tensor.Q6_K, 512, 9216, 2560, PrefillMMQ},
		{"q4k wide 64", tensor.Q4_K, 64, 2560, 9216, PrefillMMQ},
		{"q4k narrow out 256", tensor.Q4_K, 256, 2560, 32, PrefillWMMA},
		{"f16 small", tensor.F16, 2, 2560, 9216, PrefillBatchedGemv},
		{"f16 tall rocblas", tensor.F16, 4, 9216, 2560, PrefillBLAS},
		{"f16 wide batch4", tensor.F16, 4, 2560, 9216, PrefillBatchedGemv},
		{"f16 wide wmma", tensor.F16, 8, 2560, 9216, PrefillWMMA},
		{"f16 tall large wmma", tensor.F16, 128, 9216, 2560, PrefillWMMA},
		{"f16 wide large rocblas", tensor.F16, 128, 2560, 9216, PrefillBLAS},
		{"f32 wide", tensor.F32, 8, 2560, 9216, PrefillWMMA},
		{"legacy bf16 router", tensor.BF16, 512, 2560, 512, PrefillWMMA},
		{"legacy iq4nl aligned", tensor.IQ4NL, 512, 640, 2560, PrefillWMMA},
	}
	for _, c := range cases {
		got := SelectPrefillPath(c.dtype, c.rows, c.nIn, c.nOut)
		t.Logf("%s: dtype=%v rows=%d K=%d N=%d path=%s", c.name, c.dtype,
			c.rows, c.nIn, c.nOut, got)
		if got != c.want {
			t.Errorf("%s: got path %d, want %d", c.name, got, c.want)
		}
	}
}

func TestSelectMoEPrefillPath(t *testing.T) {
	cases := []struct {
		name      string
		dtype     tensor.DType
		rows      int64
		used      int64
		experts   int64
		nIn, nOut int64
		forceQ8   bool
		want      MoEPrefillPath
		wantTile  int64
	}{
		// The int8 WMMA route is the measured default for every dtype it
		// decodes; the assignment tile comes from the measured table.
		{"q4k chunk 512", tensor.Q4_K, 512, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 32},
		{"q4k chunk forced q8", tensor.Q4_K, 512, 8, 256, 2048, 512, true,
			MoEPrefillF32Grouped, 0},
		{"q6k chunk 2048", tensor.Q6_K, 2048, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 32},
		{"q6k chunk 4096", tensor.Q6_K, 4096, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 64},
		{"q4k chunk 384", tensor.Q4_K, 384, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 16},
		{"q4k chunk 1024", tensor.Q4_K, 1024, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 32},
		{"q4k short chunk", tensor.Q4_K, 16, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 16},
		{"q4k below minimum rows", tensor.Q4_K, 8, 8, 256, 2048, 512, false,
			MoEPrefillF32Grouped, 0},
		{"q4k odd K width", tensor.Q4_K, 512, 8, 256, 2000, 512, false,
			MoEPrefillF32Grouped, 0},
		{"q4k output tail", tensor.Q4_K, 512, 8, 256, 2048, 500, false,
			MoEPrefillF32Grouped, 0},
		// The IQ codebooks take the same route at the same measured tiles.
		{"iq4nl K640", tensor.IQ4NL, 64, 10, 512, 640, 2560, false,
			MoEPrefillMMQ, 16},
		{"q2_0 K640", tensor.Q2_0, 64, 10, 512, 640, 2560, false,
			MoEPrefillMMQ, 16},
		{"iq4xs K640 rejected", tensor.IQ4XS, 64, 10, 512, 640, 2560, false,
			MoEPrefillF32Grouped, 0},
		{"iq3xxs compact chunk 512", tensor.IQ3XXS, 512, 10, 512, 2560, 640, false,
			MoEPrefillMMQ, 16},
		{"iq4nl compact chunk 1023", tensor.IQ4NL, 1023, 10, 512, 640, 2560, false,
			MoEPrefillMMQ, 16},
		{"iq4xs compact chunk 1024", tensor.IQ4XS, 1024, 10, 512, 2560, 640, false,
			MoEPrefillMMQ, 32},
		{"q2_0 compact chunk 2047", tensor.Q2_0, 2047, 10, 512, 640, 2560, false,
			MoEPrefillMMQ, 32},
		{"q2_0 compact chunk 2048", tensor.Q2_0, 2048, 10, 512, 640, 2560, false,
			MoEPrefillMMQ, 64},
		{"iq2xxs chunk 128", tensor.IQ2XXS, 128, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 16},
		{"iq2xxs chunk 512", tensor.IQ2XXS, 512, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 32},
		{"iq2s chunk 2048", tensor.IQ2S, 2048, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 32},
		{"iq3s chunk 8192", tensor.IQ3S, 8192, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 64},
		{"iq3s odd width", tensor.IQ3S, 512, 8, 256, 2048, 500, false,
			MoEPrefillF32Grouped, 0},
		{"iq2s short chunk", tensor.IQ2S, 16, 8, 256, 2048, 512, false,
			MoEPrefillMMQ, 16},
		// The forced Q8_1 route is what the route A/B harnesses use.
		{"iq2xxs chunk forced q8", tensor.IQ2XXS, 512, 8, 256, 2048, 512, true,
			MoEPrefillQ8, 0},
		// The cropped one-row FFN of the last prefill chunk keeps the FP32
		// grouped route; the quantized tile would be almost entirely padding.
		{"iq2xxs cropped row", tensor.IQ2XXS, 1, 8, 256, 2048, 512, false,
			MoEPrefillF32Grouped, 0},
		{"q4k cropped row", tensor.Q4_K, 1, 8, 256, 2048, 512, true,
			MoEPrefillF32Grouped, 0},
		{"f16 experts", tensor.F16, 512, 8, 256, 2048, 512, false,
			MoEPrefillF32Grouped, 0},
	}
	for _, c := range cases {
		got, tile := SelectMoEPrefillPath(c.dtype, c.rows, c.used, c.experts, c.nIn,
			c.nOut, c.forceQ8)
		t.Logf("%s: path=%s tile=%d", c.name, got, tile)
		if got != c.want {
			t.Errorf("%s: got path %s, want %s", c.name, got, c.want)
			continue
		}
		if (c.want == MoEPrefillMMQ || c.want == MoEPrefillF16) && tile != c.wantTile {
			t.Errorf("%s: got tile %d, want %d", c.name, tile, c.wantTile)
		}
	}
}

func TestSelectMoEPrefillPathForced(t *testing.T) {
	cases := []struct {
		name      string
		route     MoEPrefillRoute
		dtype     tensor.DType
		rows      int64
		used      int64
		experts   int64
		nIn, nOut int64
		want      MoEPrefillPath
		wantTile  int64
		wantErr   string
	}{
		{
			name: "auto matches measured q4k", route: MoEPrefillRouteAuto,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillMMQ, wantTile: 32,
		},
		{
			name: "auto matches measured q8 tail", route: MoEPrefillRouteAuto,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 500,
			want: MoEPrefillF32Grouped,
		},
		{
			name: "forced mmq q4k", route: MoEPrefillRouteMMQ,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillMMQ, wantTile: 32,
		},
		{
			name: "forced mmq iq4xs", route: MoEPrefillRouteMMQ,
			dtype: tensor.IQ4XS, rows: 1024, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillMMQ, wantTile: 32,
		},
		{
			name: "forced mmq odd K", route: MoEPrefillRouteMMQ,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2000, nOut: 512,
			wantErr: "route mmq needs",
		},
		{
			name: "forced mmq output tail", route: MoEPrefillRouteMMQ,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 500,
			wantErr: "route mmq needs",
		},
		{
			name: "forced q8 iq2xxs", route: MoEPrefillRouteQ8,
			dtype: tensor.IQ2XXS, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillQ8,
		},
		{
			name: "forced q8 q4k rejected", route: MoEPrefillRouteQ8,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			wantErr: "route q8 does not decode",
		},
		{
			name: "forced fp32", route: MoEPrefillRouteF32,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillF32Grouped,
		},
		{
			name: "forced fp32 one row", route: MoEPrefillRouteF32,
			dtype: tensor.Q4_K, rows: 1, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillF32Grouped,
		},
		{
			name: "forced f16 q4k", route: MoEPrefillRouteF16,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillF16, wantTile: MoEF16Tile,
		},
		{
			name: "forced f16 q8", route: MoEPrefillRouteF16,
			dtype: tensor.Q8_0, rows: 128, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillF16, wantTile: MoEF16Tile,
		},
		{
			name: "forced f16 iq4xs", route: MoEPrefillRouteF16,
			dtype: tensor.IQ4XS, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			want: MoEPrefillF16, wantTile: MoEF16Tile,
		},
		{
			name: "forced f16 below rows", route: MoEPrefillRouteF16,
			dtype: tensor.Q4_K, rows: 127, used: 8, experts: 256, nIn: 2048, nOut: 512,
			wantErr: "at least 128 rows",
		},
		{
			name: "forced f16 odd K", route: MoEPrefillRouteF16,
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2000, nOut: 512,
			wantErr: "route f16 needs",
		},
		{
			name: "forced mmq below rows", route: MoEPrefillRouteMMQ,
			dtype: tensor.Q4_K, rows: 8, used: 8, experts: 256, nIn: 2048, nOut: 512,
			wantErr: "at least 16 rows",
		},
		{
			name: "unknown route", route: MoEPrefillRoute(99),
			dtype: tensor.Q4_K, rows: 512, used: 8, experts: 256, nIn: 2048, nOut: 512,
			wantErr: "unknown expert route",
		},
	}
	for _, c := range cases {
		got, tile, err := SelectMoEPrefillPathForced(c.route, c.dtype, c.rows, c.used,
			c.experts, c.nIn, c.nOut)
		t.Logf("%s: path=%s tile=%d err=%v", c.name, got, tile, err)
		if c.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), c.wantErr) {
				t.Errorf("%s: got error %v, want substring %q", c.name, err, c.wantErr)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: unexpected error: %v", c.name, err)
			continue
		}
		if got != c.want {
			t.Errorf("%s: got path %s, want %s", c.name, got, c.want)
			continue
		}
		if (c.want == MoEPrefillMMQ || c.want == MoEPrefillF16) && tile != c.wantTile {
			t.Errorf("%s: got tile %d, want %d", c.name, tile, c.wantTile)
		}
	}
}

func TestAttentionPrefillWMMAPreferredQ8Prefix(t *testing.T) {
	for _, tc := range []struct {
		rows, position int64
		want           bool
	}{
		{512, 511, false},
		{512, 512, true},
		{1024, 2047, false},
		{1024, 2048, true},
		{2048, 512, true},
	} {
		got := AttentionPrefillWMMAPreferred(tensor.Q8_0, tc.rows, tc.position)
		if got != tc.want {
			t.Errorf("rows=%d position=%d: chose WMMA=%t, want %t", tc.rows, tc.position, got, tc.want)
		}
	}
	// The shared crossover applies to the other formats.
	for _, tc := range []struct {
		rows, position int64
		want           bool
	}{
		{63, 0, false},
		{64, 0, true},
		{16, 239, false},
		{16, 240, true},
	} {
		got := AttentionPrefillWMMAPreferred(tensor.F16, tc.rows, tc.position)
		if got != tc.want {
			t.Errorf("F16 rows=%d position=%d: chose WMMA=%t, want %t", tc.rows, tc.position, got, tc.want)
		}
	}
}

func TestSelectLMHeadNewDTypes(t *testing.T) {
	for _, dtype := range []tensor.DType{tensor.BF16, tensor.IQ4NL, tensor.IQ4XS} {
		if !SelectLMHeadPath(dtype, 16, 2560, 248320) {
			t.Errorf("LM head rejected %s", dtype)
		}
	}
	if !SelectLMHeadPath(tensor.BF16, 1, 320, 1024) || !SelectLMHeadPath(tensor.IQ4NL, 1, 640, 2560) {
		t.Error("LM head rejected aligned short-width projections")
	}
}
