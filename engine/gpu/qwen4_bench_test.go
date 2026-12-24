//go:build hip && linux && profile

package gpu

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func quickModelFingerprint(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	h := sha256.New()
	var sizeBuf [8]byte
	binary.LittleEndian.PutUint64(sizeBuf[:], uint64(info.Size()))
	h.Write(sizeBuf[:])
	// Hash the GGUF header and leading 4 MiB for a fast deterministic identifier.
	if _, err := io.CopyN(h, f, min(info.Size(), 4<<20)); err != nil && err != io.EOF {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

type moeLayerSnapshotMeta struct {
	ModelPath        string `json:"model_path"`
	ModelHash        string `json:"model_hash"`
	TokensPath       string `json:"tokens_path"`
	LayerIdx         int    `json:"layer_idx"`
	Rows             int    `json:"rows"`
	Prefix           int    `json:"prefix"`
	HiddenSize       int64  `json:"hidden_size"`
	ExpertFFNSize    int64  `json:"expert_ffn_size"`
	ExpertCount      int64  `json:"expert_count"`
	ExpertUsedCount  int64  `json:"expert_used_count"`
	GateDType        string `json:"gate_dtype"`
	UpDType          string `json:"up_dtype"`
	DownDType        string `json:"down_dtype"`
	GateDTypeID      uint32 `json:"gate_dtype_id"`
	UpDTypeID        uint32 `json:"up_dtype_id"`
	DownDTypeID      uint32 `json:"down_dtype_id"`
	GateShard        int    `json:"gate_shard"`
	GateAbsolute     uint64 `json:"gate_absolute"`
	GateBytes        uint64 `json:"gate_bytes"`
	UpShard          int    `json:"up_shard"`
	UpAbsolute       uint64 `json:"up_absolute"`
	UpBytes          uint64 `json:"up_bytes"`
	DownShard        int    `json:"down_shard"`
	DownAbsolute     uint64 `json:"down_absolute"`
	DownBytes        uint64 `json:"down_bytes"`
	GateFused        bool   `json:"gate_fused"`
	GateTileJ        int64  `json:"gate_tile_j"`
	DownTileJ        int64  `json:"down_tile_j"`
	AssignmentLayout string `json:"assignment_layout"`
}

func dumpQwen4MoELayerSnapshot(
	b *testing.B,
	reader *gguf.Reader,
	modelPath, tokensPath, dumpDir string,
	r *Qwen4Runtime,
	tokens []int32,
	prefix, rows, layerIdx int,
) {
	b.Helper()
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	c := r.model.config
	if layerIdx < 0 || layerIdx >= len(c.CompressRatios) {
		b.Fatalf("invalid YUUKA_QWEN4_DUMP_MOE_LAYER index %d (layers=%d)", layerIdx, len(c.CompressRatios))
	}
	pf := &r.model.prefill
	h, f, e, u := c.HiddenSize, c.ExpertFFNSize, c.ExpertCount, c.ExpertUsedCount
	r64 := int64(rows)
	pfx := fmt.Sprintf("blk.%d.", layerIdx)
	gateW := r.model.weights[pfx+"ffn_gate_exps.weight"]
	upW := r.model.weights[pfx+"ffn_up_exps.weight"]
	downW := r.model.weights[pfx+"ffn_down_exps.weight"]
	gatePath, gateTile, downPath, downTile, err := r.model.selectQwen4MoEPaths(
		gateW.dtype, downW.dtype, r64, u, e, h, f)
	require(err)
	path := gatePath
	if gatePath != downPath || r.model.opts.ForceMoEF32Grouped {
		path = hip.MoEPrefillF32Grouped
	}
	if path == hip.MoEPrefillF32Grouped || pf.moeQ8 == nil || pf.moeDS == nil {
		b.Fatalf("MoE snapshot layer %d requires a Q8/MMQ path (rows=%d > %d, gatePath=%v, downPath=%v, ffn=%d)",
			layerIdx, rows, maxSpecDraft, gatePath, downPath, f)
	}

	require(r.session.Reset())
	if prefix > 0 {
		_, err := r.session.Prefill(tokens[:prefix], false)
		require(err)
	}
	prevDiag := r.model.moeDiag
	r.model.moeDiag = &qwen4MoEDiag{dumpLayer: layerIdx, dumpActive: true}
	plan, err := r.model.buildPrefillPlan(r.session, rows, prefillLastLogit, 0)
	r.model.moeDiag = prevDiag
	require(err)
	defer func() { require(plan.Close()) }()

	chunkTokens := tokens[prefix : prefix+rows]
	_, err = r.session.stageChunk(chunkTokens, 0, nil)
	require(err)
	require(plan.Execute(r.model.stream, 0, uint32(r.session.position), true, r.model.event))
	require(r.model.event.Wait())

	tag := "default"
	if tokensPath != "" {
		tag = strings.TrimSuffix(filepath.Base(tokensPath), filepath.Ext(tokensPath))
	}
	outDir := filepath.Join(dumpDir, fmt.Sprintf("layer_%02d_%s_rows%d_prefix%d", layerIdx, tag, rows, prefix))
	require(os.MkdirAll(outDir, 0o755))

	writeDeviceBuf := func(name string, buf *hip.Buffer, nBytes uint64) {
		b.Helper()
		raw := make([]byte, nBytes)
		require(r.model.device.Download(raw, buf))
		require(os.WriteFile(filepath.Join(outDir, name), raw, 0o644))
	}

	slots := r64 * u
	writeDeviceBuf("sub_in.f32", pf.subIn, uint64(r64*h)*4)
	writeDeviceBuf("x_q8.i8", pf.xQ8, uint64(r64*h))
	writeDeviceBuf("x_ds.f32x2", pf.xDS, uint64(r64*(h/32))*8)
	writeDeviceBuf("moe_ids.i32", pf.moeIDs, uint64(slots)*4)
	writeDeviceBuf("moe_weights.f32", pf.moeWeights, uint64(slots)*4)
	writeDeviceBuf("moe_counts.i32", pf.moeCounts, uint64(e)*4)
	writeDeviceBuf("moe_offsets.i32", pf.moeOffsets, uint64(e)*4)
	writeDeviceBuf("assign_rows.i32", pf.moeAssignRows, uint64(slots)*4)
	writeDeviceBuf("assign_slots.i32", pf.moeAssignSlots, uint64(slots)*4)
	writeDeviceBuf("swiglu_fp32.f32", pf.moeGate, uint64(slots*f)*4)
	writeDeviceBuf("moe_q8.i8", pf.moeQ8, uint64(slots*f))
	writeDeviceBuf("moe_ds.f32x2", pf.moeDS, uint64(slots*(f/32))*8)
	writeDeviceBuf("moe_out_ref.f32", pf.moeOut, uint64(slots*h)*4)

	gateT, okG := reader.Tensor(pfx + "ffn_gate_exps.weight")
	upT, okU := reader.Tensor(pfx + "ffn_up_exps.weight")
	downT, okD := reader.Tensor(pfx + "ffn_down_exps.weight")
	if !okG || !okU || !okD {
		b.Fatalf("missing GGUF expert tensor metadata for %s", pfx)
	}
	modelHash, err := quickModelFingerprint(modelPath)
	require(err)
	layoutName := "compact_routing_slot_indexed_act"
	if path == hip.MoEPrefillMMQ && pf.moeTiles != nil {
		layoutName = "compact_routing_compact_act"
	}
	meta := moeLayerSnapshotMeta{
		ModelPath:        modelPath,
		ModelHash:        modelHash,
		TokensPath:       tokensPath,
		LayerIdx:         layerIdx,
		Rows:             rows,
		Prefix:           prefix,
		HiddenSize:       h,
		ExpertFFNSize:    f,
		ExpertCount:      e,
		ExpertUsedCount:  u,
		GateDType:        gateW.dtype.String(),
		UpDType:          upW.dtype.String(),
		DownDType:        downW.dtype.String(),
		GateDTypeID:      uint32(gateW.dtype),
		UpDTypeID:        uint32(upW.dtype),
		DownDTypeID:      uint32(downW.dtype),
		GateShard:        gateT.Shard,
		GateAbsolute:     gateT.Absolute,
		GateBytes:        gateT.Bytes,
		UpShard:          upT.Shard,
		UpAbsolute:       upT.Absolute,
		UpBytes:          upT.Bytes,
		DownShard:        downT.Shard,
		DownAbsolute:     downT.Absolute,
		DownBytes:        downT.Bytes,
		GateFused:        path == hip.MoEPrefillMMQ && (gateTile == 16 || gateTile == 32),
		GateTileJ:        gateTile,
		DownTileJ:        downTile,
		AssignmentLayout: layoutName,
	}
	encoded, err := json.MarshalIndent(meta, "", "  ")
	require(err)
	require(os.WriteFile(filepath.Join(outDir, "meta.json"), encoded, 0o644))
	b.Logf("dumped frozen MoE snapshot layer=%d gate=%s up=%s down=%s dir=%s",
		layerIdx, meta.GateDType, meta.UpDType, meta.DownDType, outDir)
}

// dumpDenseTensorSnapshot writes one real tensor's raw GGUF bytes and its
// location for the benchmark-only Q6_K prepack prototype.
func dumpDenseTensorSnapshot(b *testing.B, reader *gguf.Reader, modelPath, outDir, name string) {
	b.Helper()
	t, ok := reader.Tensor(name)
	if !ok {
		b.Fatalf("tensor %q not found", name)
	}
	shard := modelPath
	if t.Shard > 0 {
		const marker = "-00001-of-"
		pos := strings.Index(modelPath, marker)
		if pos < 0 {
			b.Fatalf("cannot resolve shard %d from %s", t.Shard, modelPath)
		}
		shard = modelPath[:pos] + fmt.Sprintf("-%05d-of-", t.Shard+1) + modelPath[pos+len(marker):]
	}
	raw := make([]byte, t.Bytes)
	f, err := os.Open(shard)
	if err != nil {
		b.Fatal(err)
	}
	_, err = f.ReadAt(raw, int64(t.Absolute))
	closeErr := f.Close()
	if err != nil {
		b.Fatal(err)
	}
	if closeErr != nil {
		b.Fatal(closeErr)
	}
	safe := strings.NewReplacer("/", "_", ".", "_").Replace(name)
	if err := os.WriteFile(filepath.Join(outDir, safe+".bin"), raw, 0o644); err != nil {
		b.Fatal(err)
	}
	meta := map[string]any{
		"name":       name,
		"dtype":      t.DType.String(),
		"dimensions": t.Dimensions,
		"shard":      t.Shard,
		"absolute":   t.Absolute,
		"bytes":      t.Bytes,
	}
	encoded, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		b.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outDir, safe+".json"), encoded, 0o644); err != nil {
		b.Fatal(err)
	}
	b.Logf("dumped dense tensor %s (%s, %d bytes) to %s", name, t.DType, t.Bytes, outDir)
}

func capturePerLayerMoECounts(b testing.TB, r *Qwen4Runtime, tokens []int32, prefix, rows int) [][]int32 {
	b.Helper()
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	c := r.model.config
	numLayers := len(c.CompressRatios)
	experts := int(c.ExpertCount)
	countsBuf, err := r.model.device.Alloc(uint64(numLayers*experts) * 4)
	require(err)
	defer func() { require(countsBuf.Close()) }()
	require(r.model.device.Upload(countsBuf, make([]byte, numLayers*experts*4)))

	require(r.session.Reset())
	if prefix > 0 {
		_, err := r.session.Prefill(tokens[:prefix], false)
		require(err)
	}
	prevDiag := r.model.moeDiag
	r.model.moeDiag = &qwen4MoEDiag{countsDst: countsBuf}
	plan, err := r.model.buildPrefillPlan(r.session, rows, prefillLastLogit, 0)
	r.model.moeDiag = prevDiag
	require(err)
	defer func() { require(plan.Close()) }()

	chunkTokens := tokens[prefix : prefix+rows]
	_, err = r.session.stageChunk(chunkTokens, 0, nil)
	require(err)
	require(plan.Execute(r.model.stream, 0, uint32(r.session.position), true, r.model.event))
	require(r.model.event.Wait())

	raw := make([]byte, numLayers*experts*4)
	require(r.model.device.Download(raw, countsBuf))
	flat := make([]int32, numLayers*experts)
	require(binary.Read(bytes.NewReader(raw), binary.LittleEndian, flat))
	perLayer := make([][]int32, numLayers)
	for l := range numLayers {
		perLayer[l] = flat[l*experts : (l+1)*experts]
	}
	return perLayer
}

// writeQwen4MoECounts writes one layer's routed-expert histogram in the
// whitespace-separated format consumed by build/yuuka_moe_sweep --counts:
// the expert count followed by one count per expert.
func writeQwen4MoECounts(dir string, rows, layer int, counts []int32) error {
	var text strings.Builder
	fmt.Fprintf(&text, "%d", len(counts))
	for _, count := range counts {
		fmt.Fprintf(&text, " %d", count)
	}
	text.WriteByte('\n')
	name := fmt.Sprintf("rows%d_layer%02d.counts", rows, layer)
	return os.WriteFile(filepath.Join(dir, name), []byte(text.String()), 0o644)
}

// BenchmarkRealQwen4MoECounts captures the checkpoint's real per-layer routing
// histograms at 128, 512, and 2048 rows for the native expert sweep. The files
// let bench/hip/moe_sweep.cpp run with the checkpoint's actual expert skew
// instead of a synthetic histogram, so a tile or dtype A/B uses the same
// distribution as the model. YUUKA_QWEN4_COUNTS_DIR selects the output
// directory; the default is /tmp/opencode/yuuka-moe-counts. Run with
// -benchtime=1x; the benchmark writes data and does not make a throughput
// claim.
func BenchmarkRealQwen4MoECounts(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	reader := openQwen4TestReader(b, path)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	const maxRows = 2048
	tokensPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS")
	var tokens []int32
	if tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, maxRows)
		require(err)
	} else {
		tokens, err = tok.Encode(strings.Repeat(
			"The quick brown fox jumps over the lazy dog. ", maxRows))
		require(err)
	}
	if len(tokens) < maxRows {
		b.Fatalf("token stream has %d tokens, need %d", len(tokens), maxRows)
	}
	tokens = tokens[:maxRows]
	r, err := NewQwen4RuntimeWithOptions(reader, model, maxRows+64, Options{
		PrefillChunk: maxRows,
	}, Qwen4ExpOptions{PrefillRowLimit: maxRows, PrefillFastNumerics: true})
	require(err)
	defer func() { require(r.Close()) }()

	dir := os.Getenv("YUUKA_QWEN4_COUNTS_DIR")
	if dir == "" {
		dir = "/tmp/opencode/yuuka-moe-counts"
	}
	require(os.MkdirAll(dir, 0o755))
	rowsSet := []int{128, 512, 2048}
	meta := fmt.Sprintf("model=%s\nlayers=%d\nexperts=%d\nused=%d\ntokens=%d\n",
		path, len(model.Config.CompressRatios), model.Config.ExpertCount,
		model.Config.ExpertUsedCount, maxRows)
	hash := sha256.New()
	var sizeBuf [8]byte
	binary.LittleEndian.PutUint64(sizeBuf[:], uint64(len(tokens)))
	hash.Write(sizeBuf[:])
	for _, token := range tokens {
		binary.LittleEndian.PutUint32(sizeBuf[:4], uint32(token))
		hash.Write(sizeBuf[:4])
	}
	meta += fmt.Sprintf("tokens_sha256=%x\n", hash.Sum(nil))
	require(os.WriteFile(filepath.Join(dir, "meta.txt"), []byte(meta), 0o644))

	b.StartTimer()
	for range b.N {
		for _, rows := range rowsSet {
			perLayer := capturePerLayerMoECounts(b, r, tokens, 0, rows)
			for layer, counts := range perLayer {
				require(writeQwen4MoECounts(dir, rows, layer, counts))
			}
		}
	}
}

// BenchmarkRealQwen4QSAUnion reports the four-row union ratio of the sparse
// QSA selection: for every group of four consecutive rows it prints
// |union(rows)| / (4 * budget), which bounds what a share-KV-union attention
// kernel can save. YUUKA_QWEN4_PROFILE_PREFIX selects the chunk end positions
// and the rows come from YUUKA_QWEN4_PROFILE_ROWS (default 512).
func BenchmarkRealQwen4QSAUnion(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	reader := openQwen4TestReader(b, path)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)

	rows := 512
	if text := os.Getenv("YUUKA_QWEN4_PROFILE_ROWS"); text != "" {
		rows, err = strconv.Atoi(text)
		require(err)
	}
	prefixes, err := parseProfilePrefixes(os.Getenv("YUUKA_QWEN4_PROFILE_PREFIX"))
	require(err)
	needTokens := slices.Max(prefixes)
	tokensPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS")
	var tokens []int32
	if tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, needTokens)
		require(err)
	} else {
		tok, err := tokenizer.NewFromGGUF(reader)
		require(err)
		tokens, err = tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", needTokens))
		require(err)
	}
	r, err := NewQwen4RuntimeWithOptions(reader, model, needTokens+64,
		Options{PrefillChunk: rows}, Qwen4ExpOptions{PrefillRowLimit: rows, TraceQSASelection: true})
	require(err)
	defer func() { require(r.Close()) }()

	cfg := model.Config
	for _, prefix := range prefixes {
		require(r.Reset())
		if start := prefix - rows; start > 0 {
			_, err = r.Forward(tokens[:start])
			require(err)
		}
		_, err = r.Forward(tokens[prefix-rows : prefix])
		require(err)
		var groupRatios []float64
		var group2Ratios []float64
		perLayer := make([]float64, len(cfg.CompressRatios))
		perLayer2 := make([]float64, len(cfg.CompressRatios))
		for layer, ratio := range cfg.CompressRatios {
			if ratio == 0 {
				continue
			}
			budget := int64(cfg.IndexerTopK) / int64(ratio)
			values, err := r.QSASelection(layer, rows, budget)
			require(err)
			var sum float64
			var sum2 float64
			groups := 0
			groups2 := 0
			seen := make(map[float32]struct{}, int(budget))
			for r0 := 0; r0+4 <= rows; r0 += 4 {
				clear(seen)
				for row := r0; row < r0+4; row++ {
					for _, id := range values[int64(row)*budget : int64(row+1)*budget] {
						seen[id] = struct{}{}
					}
				}
				ratio4 := float64(len(seen)) / float64(4*budget)
				sum += ratio4
				groups++
				groupRatios = append(groupRatios, ratio4)
			}
			for r0 := 0; r0+2 <= rows; r0 += 2 {
				clear(seen)
				for row := r0; row < r0+2; row++ {
					for _, id := range values[int64(row)*budget : int64(row+1)*budget] {
						seen[id] = struct{}{}
					}
				}
				ratio2 := float64(len(seen)) / float64(2*budget)
				sum2 += ratio2
				groups2++
				group2Ratios = append(group2Ratios, ratio2)
			}
			if groups > 0 {
				perLayer[layer] = sum / float64(groups)
			}
			if groups2 > 0 {
				perLayer2[layer] = sum2 / float64(groups2)
			}
		}
		slices.Sort(groupRatios)
		mean := 0.0
		if len(groupRatios) > 0 {
			for _, v := range groupRatios {
				mean += v
			}
			mean /= float64(len(groupRatios))
		}
		b.ReportMetric(mean, "union4_ratio")
		mean2 := 0.0
		if len(group2Ratios) > 0 {
			for _, v := range group2Ratios {
				mean2 += v
			}
			mean2 /= float64(len(group2Ratios))
		}
		b.ReportMetric(mean2, "union2_ratio")
		percentile := func(q float64) float64 {
			if len(groupRatios) == 0 {
				return 0
			}
			idx := int(q * float64(len(groupRatios)-1))
			return groupRatios[idx]
		}
		b.Logf("prefix=%d rows=%d union4 mean=%.3f p10=%.3f p50=%.3f p90=%.3f groups=%d",
			prefix, rows, mean, percentile(0.1), percentile(0.5), percentile(0.9), len(groupRatios))
		b.Logf("prefix=%d rows=%d union2 mean=%.3f groups=%d", prefix, rows, mean2,
			len(group2Ratios))
		for layer, ratio := range perLayer {
			if ratio > 0 {
				b.Logf("  layer=%d compress=%d union4=%.3f union2=%.3f", layer,
					cfg.CompressRatios[layer], ratio, perLayer2[layer])
			}
		}
	}
}

func BenchmarkRealQwen4GPUAttribution(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	reader := openQwen4TestReader(b, path)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)

	const defaultChunk = 512
	prefixes, err := parseProfilePrefixes(os.Getenv("YUUKA_QWEN4_PROFILE_PREFIX"))
	require(err)
	maxPrefix := slices.Max(prefixes)
	customRows := os.Getenv("YUUKA_QWEN4_PROFILE_ROWS")
	customRow := 0
	if customRows != "" {
		n, err := strconv.Atoi(customRows)
		require(err)
		if n <= 1 {
			b.Fatalf("YUUKA_QWEN4_PROFILE_ROWS=%d must be > 1", n)
		}
		customRow = n
	}
	rowsForPrefix := func(prefix int) []int {
		if customRow > 0 {
			return []int{customRow}
		}
		if prefix > 0 {
			return []int{defaultChunk}
		}
		return []int{128, defaultChunk}
	}
	maxProfileRow := defaultChunk
	if customRow > 0 {
		maxProfileRow = customRow
	}
	chunk := max(defaultChunk, maxProfileRow)
	needTokens := maxPrefix + maxProfileRow
	if int64(needTokens) > model.Config.ContextLength-64 {
		b.Fatalf("profile max prefix %d + rows %d exceeds model capacity %d", maxPrefix, maxProfileRow, model.Config.ContextLength)
	}

	tokensPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS")
	var tokens []int32
	if tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, needTokens)
		require(err)
	} else {
		tokens, err = tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", needTokens))
		require(err)
	}

	opts := Options{PrefillChunk: chunk}
	q4 := Qwen4ExpOptions{PrefillRowLimit: chunk}
	if os.Getenv("YUUKA_QWEN4_HC_NORM_BF16") == "1" {
		q4.HCNormBF16 = true
	}
	// YUUKA_QWEN4_FAST_NUMERICS=1 attributes the fast prefill route. It exists
	// for the attribution measurement; production sessions take the route from
	// the model options, not from the environment.
	q4.PrefillFastNumerics = os.Getenv("YUUKA_QWEN4_FAST_NUMERICS") == "1"
	q4.PrefillExpertRoute = qwen4ExpertRouteEnv(b)
	q4.DisableMoEPrefillF16 = os.Getenv("YUUKA_QWEN4_DISABLE_MOE_F16") == "1"
	q4.DisableQSAPacked = os.Getenv("YUUKA_QWEN4_DISABLE_QSA_PACKED") == "1"
	q4.MoEF16ReferenceRoute = os.Getenv("YUUKA_QWEN4_MOE_F16_REFERENCE") == "1"
	q4.DisableMoEF16Wide = os.Getenv("YUUKA_QWEN4_NO_MOE_F16_WIDE") == "1"
	// YUUKA_QWEN4_NO_MOE_F16_WIDE=1 is the P4 A/B arm: it keeps the 256-thread
	// narrow tiled F16 expert kernels instead of the 512-thread wide tile.
	q4.DisablePrefillDenseF16 = os.Getenv("YUUKA_QWEN4_DISABLE_DENSE_F16") == "1"
	// YUUKA_QWEN4_NO_DENSE_PREFETCH=1 is the P5.1 A/B arm: it keeps the
	// pre-P5.1 wide F16 dense loop and launch order without register prefetch.
	q4.DisablePrefillDensePrefetch = os.Getenv("YUUKA_QWEN4_NO_DENSE_PREFETCH") == "1"
	// YUUKA_QWEN4_NO_HC_MIX_RETILE=1 is the P5.2 A/B arm: it keeps the pre-P5.2
	// lane-shuffle up/read-mix epilogue and standalone scaled-SiLU pass.
	q4.DisablePrefillHCMixRetile = os.Getenv("YUUKA_QWEN4_NO_HC_MIX_RETILE") == "1"
	// YUUKA_QWEN4_NO_QSA_PIPELINE=1 is the P5.3 A/B arm: it keeps the pre-P5.3
	// dense WMMA attention route and four-query sparse packed tile.
	q4.DisablePrefillQSAPipeline = os.Getenv("YUUKA_QWEN4_NO_QSA_PIPELINE") == "1"
	// YUUKA_QWEN4_NO_GDN_ROWSPLIT=1 is the P5.4 A/B arm: it keeps the
	// prepared split-register recurrence and standalone gated RMSNorm pass.
	q4.DisablePrefillGDNRowSplit = os.Getenv("YUUKA_QWEN4_NO_GDN_ROWSPLIT") == "1"
	// YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1 keeps the P5.3 whole-window QSA
	// pipeline without the P5.5 pre-budget dense split for A/B measurement.
	q4.DisablePrefillQSADenseSplit = os.Getenv("YUUKA_QWEN4_NO_QSA_DENSE_SPLIT") == "1"
	// YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1 keeps the P5.6 Q8_0 shared expert
	// serial on the main stream instead of overlapping it with the routed
	// experts on the side stream.
	q4.DisablePrefillSharedExpertOverlap = os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP") == "1"
	// YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1 keeps the route-0 16-channel paired
	// kernel instead of the 64-output P6 wide pair kernel.
	q4.DisablePrefillPairWide = os.Getenv("YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE") == "1"
	if text := os.Getenv("YUUKA_QWEN4_DENSE_TILE"); text != "" {
		n, err := strconv.Atoi(text)
		require(err)
		q4.PrefillDenseTile = n
	}
	if text := os.Getenv("YUUKA_QWEN4_DENSE_THREADS"); text != "" {
		n, err := strconv.Atoi(text)
		require(err)
		q4.PrefillDenseThreads = n
	}
	q4.DisablePrefillHCQ8 = os.Getenv("YUUKA_QWEN4_DISABLE_HC_Q8") == "1"
	q4.DisablePrefillSSMConv = os.Getenv("YUUKA_QWEN4_DISABLE_SSM_CONV") == "1"
	q4.DisablePrefillReduceCombine = os.Getenv("YUUKA_QWEN4_DISABLE_REDUCE_COMBINE") == "1"
	q4.DisablePrefillHCCombineNorm = os.Getenv("YUUKA_QWEN4_NO_HC_COMBINE_NORM") == "1"
	// YUUKA_QWEN4_NO_HC_COMBINE_NORM=1 is the P2.2 A/B arm: it keeps the split
	// HC_WRITE_COMBINE and HC_NORM_QUANT_Q8 passes for the residual update.
	q4.DisablePrefillAttentionFusion = os.Getenv("YUUKA_QWEN4_NO_ATTENTION_FUSION") == "1"
	// YUUKA_QWEN4_NO_ATTENTION_FUSION=1 is the P2.3 A/B arm: it keeps the split
	// attention projection norm/RoPE and paged KV write passes.
	q4.DisablePrefillSharedExpertFusion = os.Getenv("YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION") == "1"
	// YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1 is the P2.4 A/B arm: it keeps the
	// split shared-expert gate/up pair, SwiGLU, and downstream format pass.
	q4.DisablePrefillW8A8 = os.Getenv("YUUKA_QWEN4_NO_W8A8") == "1"
	// YUUKA_QWEN4_NO_W8A8=1 is the P3 A/B arm: it keeps the P2.4 row-major
	// Q8_1 producers and legacy direct Q8_0 tiles.
	// YUUKA_QWEN4_NO_MOE_OUT_F16=1 is the P6 A/B arm: it keeps the routed
	// expert down rows in FP32 instead of F16 for the fused reduce.
	q4.DisablePrefillMoEOutF16 = os.Getenv("YUUKA_QWEN4_NO_MOE_OUT_F16") == "1"
	q4.DisableMoETiles = os.Getenv("YUUKA_QWEN4_NO_MOE_TILES") == "1"
	// YUUKA_QWEN4_NO_MOE_TILES=1 is the P1.1 A/B arm: it restores the legacy
	// scatter and the unpadded F16 loop for the attribution comparison.
	q4.DisableRouterTile = os.Getenv("YUUKA_QWEN4_NO_ROUTER_TILE") == "1"
	// YUUKA_QWEN4_NO_ROUTER_TILE=1 is the P1.2 A/B arm: it restores the legacy
	// 64x64 FP32 router tile for the attribution comparison.
	fmt.Printf("expert_route %s\n", q4.PrefillExpertRoute)
	switch value := os.Getenv("YUUKA_QWEN4_PACKED_HC_DOWN"); value {
	case "":
	case "0":
		q4.DisablePackedHCDown = true
	case "1":
		q4.PackedHCDown = true
	default:
		b.Fatalf("invalid YUUKA_QWEN4_PACKED_HC_DOWN %q (want 0 or 1)", value)
	}
	r, err := NewQwen4RuntimeWithOptions(reader, model, max(needTokens, chunk)+64, opts, q4)
	require(err)
	defer func() { require(r.Close()) }()

	moeDiag := os.Getenv("YUUKA_QWEN4_MOE_DIAG") != "" && os.Getenv("YUUKA_QWEN4_MOE_DIAG") != "0"
	hcDetail := os.Getenv("YUUKA_QWEN4_HC_DETAIL") == "1"
	dumpLayersEnv := os.Getenv("YUUKA_QWEN4_DUMP_MOE_LAYER")
	var dumpLayers []int
	if dumpLayersEnv != "" {
		for _, part := range strings.Split(dumpLayersEnv, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			l, err := strconv.Atoi(part)
			require(err)
			dumpLayers = append(dumpLayers, l)
		}
	}
	dumpDir := os.Getenv("YUUKA_QWEN4_DUMP_DIR")
	if dumpDir == "" {
		dumpDir = "/var/tmp/yuuka-moe-dump"
	}
	if name := os.Getenv("YUUKA_QWEN4_DUMP_DENSE_TENSOR"); name != "" {
		require(os.MkdirAll(dumpDir, 0o755))
		dumpDenseTensorSnapshot(b, reader, path, dumpDir, name)
	}

	weightNames := make(map[uintptr]string, len(r.model.weights))
	for name, w := range r.model.weights {
		weightNames[w.buf.ID()] = name
	}
	for name, packed := range r.model.packedHCDown {
		weightNames[packed.ID()] = name
	}
	hcNames := strings.NewReplacer("hc_attn_", "hc_", "hc_ffn_", "hc_")
	type shapeTiming struct {
		count int
		nanos uint64
	}
	type moeLayerDiag struct {
		gateDType, downDType   string
		fused                  bool
		gateTile, downTile     int64
		gateUpNanos, siluNanos uint64
		downNanos              uint64
		seen                   bool
	}
	logProfile := func(label string, rows int, ops []hip.OpTime, plan *hip.Plan, wall time.Duration, perLayerCounts [][]int32) {
		info := plan.Ops()
		if len(info) != len(ops) {
			b.Fatalf("%s returned %d timings for %d operations", label, len(ops), len(info))
		}
		var total uint64
		bins := make(map[string]uint64)
		shapes := make(map[string]shapeTiming)
		layers := make([]moeLayerDiag, len(model.Config.CompressRatios))
		lastGateLayer := -1
		for i, op := range ops {
			route := info[i].Route
			name := hip.OpRouteName(op.Code, route)
			switch {
			case strings.HasPrefix(name, "hc_") && !strings.HasPrefix(name, "hc_up_read_mix"):
				if !hcDetail {
					name = "hc"
				}
			case strings.HasPrefix(name, "ple_"):
				name = "ple"
			case name == "gemm" || name == "gemm_swiglu":
				tensorName := weightNames[info[i].Bufs[0]]
				if strings.HasPrefix(tensorName, "blk.") {
					_, tensorName, _ = strings.Cut(strings.TrimPrefix(tensorName, "blk."), ".")
				}
				projection := hcNames.Replace(strings.TrimSuffix(tensorName, ".weight"))
				key := fmt.Sprintf("%s %s %d->%d dtype=%d", name, projection,
					info[i].N[0], info[i].N[1], info[i].U[0])
				if op.Code == hip.OpGemm {
					key += fmt.Sprintf(" route=%d", info[i].U[1])
				}
				name = "dense_gemm"
				t := shapes[key]
				t.count++
				t.nanos += op.Nanos
				shapes[key] = t
			case name == "lm_head" && info[i].N[1] != model.Config.VocabSize:
				name = "streaming_gemv"
			}
			if moeDiag {
				switch op.Code {
				case hip.OpMoEGateUp:
					if route != hip.RouteMoEMMQ && route != hip.RouteMoEF16 {
						break
					}
					if tensorName := weightNames[info[i].Bufs[2]]; strings.HasPrefix(tensorName, "blk.") {
						numStr, _, _ := strings.Cut(strings.TrimPrefix(tensorName, "blk."), ".")
						if idx, err := strconv.Atoi(numStr); err == nil && idx >= 0 && idx < len(layers) {
							pfx := fmt.Sprintf("blk.%d.", idx)
							layers[idx].seen = true
							layers[idx].gateDType = r.model.weights[pfx+"ffn_gate_exps.weight"].dtype.String()
							layers[idx].fused = info[i].U[1] != 0
							layers[idx].gateTile = info[i].N[5]
							if route == hip.RouteMoEF16 {
								layers[idx].gateTile = hip.MoEF16Tile
							}
							layers[idx].gateUpNanos += op.Nanos
							lastGateLayer = idx
						}
					}
				case hip.OpSiluMulQuantQ8_1:
					if lastGateLayer >= 0 && lastGateLayer < len(layers) {
						layers[lastGateLayer].siluNanos += op.Nanos
					}
				case hip.OpMoEDown:
					if route != hip.RouteMoEMMQ && route != hip.RouteMoEF16 {
						break
					}
					downBuf := info[i].Bufs[2]
					if route == hip.RouteMoEF16 {
						downBuf = info[i].Bufs[1]
					}
					if tensorName := weightNames[downBuf]; strings.HasPrefix(tensorName, "blk.") {
						numStr, _, _ := strings.Cut(strings.TrimPrefix(tensorName, "blk."), ".")
						if idx, err := strconv.Atoi(numStr); err == nil && idx >= 0 && idx < len(layers) {
							pfx := fmt.Sprintf("blk.%d.", idx)
							layers[idx].seen = true
							layers[idx].downDType = r.model.weights[pfx+"ffn_down_exps.weight"].dtype.String()
							layers[idx].downTile = info[i].N[5]
							if route == hip.RouteMoEF16 {
								layers[idx].downTile = hip.MoEF16Tile
							}
							layers[idx].downNanos += op.Nanos
							lastGateLayer = -1
						}
					}
				}
			}
			bins[name] += op.Nanos
			total += op.Nanos
		}
		if total == 0 {
			b.Fatalf("%s returned no instrumented time", label)
		}
		names := make([]string, 0, len(bins))
		for name := range bins {
			names = append(names, name)
		}
		slices.Sort(names)
		b.Logf("%s ops=%d wall_ms=%.4f total_ms=%.4f", label, len(ops), float64(wall)/1e6, float64(total)/1e6)
		// Go trims a benchmark's log after ten newlines, which hides most of
		// the attribution rows. Print them to stdout instead; the benchmark
		// then needs -v.
		for _, name := range names {
			fmt.Printf("attribution %s %s ms=%.4f share=%.4f%%\n", label, name,
				float64(bins[name])/1e6, 100*float64(bins[name])/float64(total))
		}
		names = names[:0]
		for name := range shapes {
			names = append(names, name)
		}
		slices.Sort(names)
		for _, name := range names {
			t := shapes[name]
			fmt.Printf("attribution %s projection %s ops=%d ms=%.4f\n", label, name, t.count,
				float64(t.nanos)/1e6)
		}
		if moeDiag {
			e := int(model.Config.ExpertCount)
			u := int(model.Config.ExpertUsedCount)
			assignments := rows * u
			launchedSmall := min(e, assignments)
			launchedLarge32 := min((2*assignments)/33, e+assignments/32)
			launchedLarge64 := min(assignments/17, e+assignments/64)
			gateByDType := make(map[string]shapeTiming)
			downByDType := make(map[string]shapeTiming)
			for idx, ld := range layers {
				if !ld.seen {
					continue
				}
				mode := "split"
				if ld.fused {
					mode = "fused"
				}
				var activeExp, smallTiles, large32Tiles, large64Tiles, maxCnt int
				if idx < len(perLayerCounts) {
					for _, cnt := range perLayerCounts[idx] {
						c := int(cnt)
						if c <= 0 {
							continue
						}
						activeExp++
						if c > maxCnt {
							maxCnt = c
						}
						if c <= 16 {
							smallTiles++
						} else {
							large32Tiles += (c + 31) / 32
							large64Tiles += (c + 63) / 64
						}
					}
				}
				// Go trims a benchmark's log after ten newlines, which hides
				// per-layer rows; print them to stdout like the attribution rows.
				fmt.Printf("moe_diag %s moe_layer=%02d gate=%s(%s,J=%d) down=%s(J=%d) active_exp=%d/%d max=%d tiles_s16=%d/%d tiles_l32=%d/%d tiles_l64=%d/%d gate_up_ms=%.3f silu_ms=%.3f down_ms=%.3f\n",
					label, idx, ld.gateDType, mode, ld.gateTile, ld.downDType, ld.downTile,
					activeExp, e, maxCnt, smallTiles, launchedSmall, large32Tiles, launchedLarge32,
					large64Tiles, launchedLarge64,
					float64(ld.gateUpNanos)/1e6, float64(ld.siluNanos)/1e6, float64(ld.downNanos)/1e6)
				gKey := fmt.Sprintf("%s(%s)", ld.gateDType, mode)
				gt := gateByDType[gKey]
				gt.count++
				gt.nanos += ld.gateUpNanos + ld.siluNanos
				gateByDType[gKey] = gt
				dt := downByDType[ld.downDType]
				dt.count++
				dt.nanos += ld.downNanos
				downByDType[ld.downDType] = dt
			}
			for _, gKey := range sortedKeys(gateByDType) {
				t := gateByDType[gKey]
				fmt.Printf("moe_diag %s moe_gate_up_summary dtype=%s layers=%d ms=%.3f avg_ms=%.3f\n",
					label, gKey, t.count, float64(t.nanos)/1e6, float64(t.nanos)/1e6/float64(t.count))
			}
			for _, dKey := range sortedKeys(downByDType) {
				t := downByDType[dKey]
				fmt.Printf("moe_diag %s moe_down_summary dtype=%s layers=%d ms=%.3f avg_ms=%.3f\n",
					label, dKey, t.count, float64(t.nanos)/1e6, float64(t.nanos)/1e6/float64(t.count))
			}
		}
	}
	resetPrefix := func(prefix int) {
		require(r.session.Reset())
		if prefix > 0 {
			_, err := r.session.Prefill(tokens[:prefix], false)
			require(err)
		}
	}
	b.StartTimer()
	for range b.N {
		for _, prefix := range prefixes {
			for rowIdx, rows := range rowsForPrefix(prefix) {
				input := tokens[prefix : prefix+rows]
				resetPrefix(prefix)
				warm, err := r.Forward(input)
				require(err)
				next := qwen4Argmax(warm)
				resetPrefix(prefix)
				start := time.Now()
				ops, err := r.ProfileChunk(input, true)
				require(err)
				wall := time.Since(start)
				var perLayerCounts [][]int32
				if moeDiag {
					perLayerCounts = capturePerLayerMoECounts(b, r, tokens, prefix, rows)
					resetPrefix(prefix)
					_, err = r.Forward(input)
					require(err)
				}
				label := fmt.Sprintf("prefill%d", rows)
				if prefix > 0 {
					label = fmt.Sprintf("%s_at_%d", label, prefix)
				}
				logProfile(label, rows, ops, r.session.prefillPlans[rows], wall, perLayerCounts)
				if rowIdx == len(rowsForPrefix(prefix))-1 {
					start = time.Now()
					ops, err = r.ProfileStep(next)
					require(err)
					logProfile(fmt.Sprintf("decode%d", prefix+rows), 1, ops, r.session.plan, time.Since(start), nil)
				}
				for _, layerIdx := range dumpLayers {
					dumpQwen4MoELayerSnapshot(b, reader, path, tokensPath, dumpDir, r, tokens, prefix, rows, layerIdx)
				}
			}
		}
		if len(prefixes) != 1 || prefixes[0] > 0 || customRows != "" || len(dumpLayers) > 0 {
			continue
		}
		for _, disabled := range []bool{false, true} {
			r.model.disableLastLayerCrop = disabled
			require(r.session.closePrefillPlans())
			var samples [3]time.Duration
			for i := -1; i < len(samples); i++ {
				require(r.session.Reset())
				start := time.Now()
				_, err := r.Forward(tokens[:defaultChunk])
				require(err)
				if i >= 0 {
					samples[i] = time.Since(start)
				}
			}
			slices.Sort(samples[:])
			b.Logf("crop=%t rows=512 prefill_p50_ms=%.4f samples=%v", !disabled, float64(samples[1])/1e6, samples)
		}
	}
}

func parseProfilePrefixes(raw string) ([]int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []int{0}, nil
	}
	var prefixes []int
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		value, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("invalid YUUKA_QWEN4_PROFILE_PREFIX entry %q: %w", part, err)
		}
		if value < 0 {
			return nil, fmt.Errorf("YUUKA_QWEN4_PROFILE_PREFIX entry %d must be non-negative", value)
		}
		prefixes = append(prefixes, value)
	}
	if len(prefixes) == 0 {
		return nil, fmt.Errorf("YUUKA_QWEN4_PROFILE_PREFIX %q contains no prefixes", raw)
	}
	return prefixes, nil
}

func TestParseProfilePrefixes(t *testing.T) {
	got, err := parseProfilePrefixes("")
	if err != nil || !slices.Equal(got, []int{0}) {
		t.Fatalf("empty: got %v, err=%v", got, err)
	}
	got, err = parseProfilePrefixes("7680")
	if err != nil || !slices.Equal(got, []int{7680}) {
		t.Fatalf("single: got %v, err=%v", got, err)
	}
	got, err = parseProfilePrefixes("0, 2048, 4096, 7680")
	if err != nil || !slices.Equal(got, []int{0, 2048, 4096, 7680}) {
		t.Fatalf("multi: got %v, err=%v", got, err)
	}
	for _, bad := range []string{"-1", "0,-5", "abc", ","} {
		if _, err := parseProfilePrefixes(bad); err == nil {
			t.Errorf("expected error for %q, got nil", bad)
		}
	}
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// BenchmarkRealQwen4GPUMTP measures MTP speculative decode on the real
// checkpoint. It reports prefill and decode separately; run it with
// -benchtime=1x and parse the log lines.
func BenchmarkRealQwen4GPUMTP(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	envInt := func(name string, fallback int) int {
		raw := os.Getenv(name)
		if raw == "" {
			return fallback
		}
		n, err := strconv.Atoi(raw)
		require(err)
		return n
	}
	reader := openQwen4TestReader(b, path)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	promptLen := envInt("YUUKA_QWEN4_MTP_PROMPT", 128)
	gen := envInt("YUUKA_QWEN4_MTP_DECODE", 128)
	maxDraft := envInt("YUUKA_QWEN4_MTP_DRAFT", 3)
	chunk := envInt("YUUKA_QWEN4_MTP_CHUNK", 512)
	if promptLen <= 1 || gen <= 0 || maxDraft <= 0 || chunk <= 0 {
		b.Fatalf("invalid MTP sizes prompt=%d decode=%d draft=%d chunk=%d", promptLen, gen, maxDraft, chunk)
	}
	tokensPath := os.Getenv("YUUKA_QWEN4_MTP_TOKENS")
	var tokens []int32
	if tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, promptLen)
		require(err)
	} else {
		tokens, err = tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", promptLen))
		require(err)
	}
	if len(tokens) < promptLen {
		b.Fatalf("token stream has %d tokens, need %d", len(tokens), promptLen)
	}
	tokens = tokens[:promptLen]
	r, err := NewQwen4RuntimeWithOptions(reader, model, promptLen+gen+64, Options{
		PrefillChunk:  chunk,
		NoPairFusion:  os.Getenv("YUUKA_QWEN4_NO_PAIR_FUSION") == "1",
		EnableGraph:   os.Getenv("YUUKA_QWEN4_ENABLE_GRAPH") == "1",
		GraphMinSteps: 1,
	}, Qwen4ExpOptions{
		// The benchmark measures the production qwen4exp route by default; set
		// YUUKA_QWEN4_FAST_NUMERICS=0 to measure the tier-1 prefill route.
		PrefillFastNumerics:      os.Getenv("YUUKA_QWEN4_FAST_NUMERICS") != "0",
		MoEVerifySelected:        os.Getenv("YUUKA_QWEN4_MOE_VERIFY_SELECTED") == "1",
		DisableMoEVerifySelected: os.Getenv("YUUKA_QWEN4_MOE_VERIFY_SELECTED") == "0",
		DisableVerifyStreaming:   os.Getenv("YUUKA_QWEN4_DISABLE_VERIFY_STREAMING") == "1",
		MTPAdaptiveDepth:         os.Getenv("YUUKA_QWEN4_MTP_ADAPTIVE") == "1",
	})
	require(err)
	defer func() { require(r.Close()) }()

	for rep := 0; rep < 3; rep++ {
		out, drafted, accepted, prefill, decode, err := r.session.MTPDecodeTimed(tokens, gen, maxDraft)
		require(err)
		if len(out) != gen {
			b.Fatalf("MTP emitted %d tokens, want %d", len(out), gen)
		}
		tps := float64(gen) / decode.Seconds()
		b.Logf("yuuka-mtp prompt=%d gen=%d draft=%d prefill_ms=%.2f decode_ms=%.2f tok_s=%.2f drafted=%d accepted=%d first=%d",
			promptLen, gen, maxDraft, float64(prefill.Microseconds())/1000,
			float64(decode.Microseconds())/1000, tps, drafted, accepted, out[0])
	}
}

// BenchmarkRealQwen4MoEVerifyUnion reports the routed-expert union of a small
// verify batch: nonzero(counts)/(rows*used) averaged over layers. A ratio near
// 1.0 means the rows use disjoint experts, so a grouped verify cannot amortize
// the expert weight reads.
func BenchmarkRealQwen4MoEVerifyUnion(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	reader := openQwen4TestReader(b, path)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	promptLen := 128
	if raw := os.Getenv("YUUKA_QWEN4_MTP_PROMPT"); raw != "" {
		n, err := strconv.Atoi(raw)
		require(err)
		promptLen = n
	}
	tokensPath := os.Getenv("YUUKA_QWEN4_MTP_TOKENS")
	var tokens []int32
	if tokensPath != "" {
		tokens, err = loadProfileTokens(tokensPath, promptLen+16)
		require(err)
	} else {
		tokens, err = tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", promptLen+16))
		require(err)
	}
	r, err := NewQwen4RuntimeWithOptions(reader, model, promptLen+64, Options{PrefillChunk: 512}, Qwen4ExpOptions{})
	require(err)
	defer func() { require(r.Close()) }()
	used := int(model.Config.ExpertUsedCount)
	for _, rows := range []int{2, 3, 4} {
		perLayer := capturePerLayerMoECounts(b, r, tokens, promptLen, rows)
		var sum float64
		for layer := range perLayer {
			nonzero := 0
			for _, cnt := range perLayer[layer] {
				if cnt > 0 {
					nonzero++
				}
			}
			sum += float64(nonzero) / float64(rows*used)
		}
		b.Logf("rows=%d mean_union_ratio=%.3f", rows, sum/float64(len(perLayer)))
	}
}
