package qwen4exp

import (
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func openModel(t *testing.T, path string) *gguf.Reader {
	t.Helper()
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	return r
}

func openTinyModel(t *testing.T, omit ...string) *gguf.Reader {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp.gguf")
	if err := fixture.WriteTinyQwen4Exp(path, omit...); err != nil {
		t.Fatal(err)
	}
	return openModel(t, path)
}

func checkMapped(t *testing.T, r *gguf.Reader, name string, m tensor.Matrix) {
	t.Helper()
	packed, err := r.TensorData(name)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Data) != len(packed) || &m.Data[0] != &packed[0] {
		t.Fatalf("%s does not borrow its GGUF mapping", name)
	}
}

func TestLoadTinyModel(t *testing.T) {
	r := openTinyModel(t)
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Layers) != 2 || m.Layers[0].Recurrent == nil || m.Layers[0].QSA != nil ||
		m.Layers[1].QSA == nil || m.Layers[1].Recurrent != nil || m.Layers[1].PLE != nil {
		t.Fatal("unexpected layer topology")
	}
	ple := m.Layers[0].PLE
	if ple == nil || len(ple.Conv) != 128 || ple.Conv[0] != -0.75 {
		t.Fatal("PLE convolution was not decoded from F16")
	}
	layer := m.Layers[0]
	if len(layer.MoE.SharedGate) != 32 || layer.MoE.SharedGate[0] != 1.5 {
		t.Fatal("shared-expert gate was not decoded from BF16")
	}
	if layer.MoE.GateExps.Rows != 64 || layer.MoE.GateExps.Cols != 32 {
		t.Fatal("expert matrices must expose contiguous per-expert rows")
	}
	if !reflect.DeepEqual(m.Config.PLE.LayerMultipliers, []uint64{23703573157769, 20109073645365}) {
		t.Fatalf("PLE multipliers: %v", m.Config.PLE.LayerMultipliers)
	}
	if m.Config.SharedFFNSize != m.Config.ExpertFFNSize || m.Config.PLE.ImageTokenID != nil {
		t.Fatal("unexpected optional metadata defaults")
	}
	checkMapped(t, r, "token_embd.weight", m.Embedding)
	checkMapped(t, r, "output.weight", m.Output)
	checkMapped(t, r, "blk.0.ffn_gate_exps.weight", layer.MoE.GateExps)
	checkMapped(t, r, pleTableName, m.PLETable)
	budget := m.MemorySummary()
	var tensorBytes uint64
	for _, info := range r.Tensors() {
		tensorBytes += info.Bytes
	}
	if m.PLETable.Rows != 5 || budget.PLETableBytes != 90 || budget.BackboneBytes != tensorBytes-90 ||
		budget.KVF16BytesPerToken != 32 || budget.IndexerF16BytesByRatio[4] != 16 ||
		budget.IndexerF16BytesPerToken != 4 {
		t.Fatalf("unexpected memory budget: %+v", budget)
	}
}

func TestLoadTiedOutput(t *testing.T) {
	r := openTinyModel(t, "output.weight")
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	checkMapped(t, r, "token_embd.weight", m.Output)
}

func TestLoadTinyFusedMTP(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp-fused-mtp.gguf")
	if err := fixture.WriteTinyQwen4ExpFusedMTP(path); err != nil {
		t.Fatal(err)
	}
	r := openModel(t, path)
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	c := m.Config
	if c.BlockCount != 3 || c.TotalBlockCount != 4 || c.NextNPredictLayers != 1 ||
		c.MTPCompressRatio != 4 || len(c.CompressRatios) != 3 {
		t.Fatalf("unexpected trunk split: %d of %d blocks, %d MTP layers, ratio %d, ratios %v",
			c.BlockCount, c.TotalBlockCount, c.NextNPredictLayers, c.MTPCompressRatio, c.CompressRatios)
	}
	if len(m.Layers) != 3 || m.Layers[2].QSA == nil || m.Layers[0].Recurrent == nil || m.Layers[1].PLE == nil {
		t.Fatal("unexpected trunk topology")
	}
	if m.MTP == nil || m.MTP.Ratio != c.MTPCompressRatio || m.MTP.Block.QSA == nil || m.MTP.Block.Recurrent != nil {
		t.Fatalf("MTP draft block was not bound: %+v", m.MTP)
	}
	if m.MTP.EHProj.Rows != c.HiddenSize || m.MTP.EHProj.Cols != 2*c.HiddenSize ||
		len(m.MTP.ENorm) != int(c.HiddenSize) || len(m.MTP.HNorm) != int(c.hcWidth) {
		t.Fatalf("MTP projections: eh_proj %dx%d, enorm %d, hnorm %d",
			m.MTP.EHProj.Rows, m.MTP.EHProj.Cols, len(m.MTP.ENorm), len(m.MTP.HNorm))
	}
	if m.MTP.HeadHC.Down.Rows != c.HCLowRank || m.MTP.HeadHC.Down.Cols != c.hcWidth ||
		m.MTP.HeadHC.Up.Rows != c.hcWidth || m.MTP.HeadHC.Up.Cols != c.HCLowRank {
		t.Fatalf("MTP head HC down %dx%d up %dx%d",
			m.MTP.HeadHC.Down.Rows, m.MTP.HeadHC.Down.Cols, m.MTP.HeadHC.Up.Rows, m.MTP.HeadHC.Up.Cols)
	}
	layer := m.Layers[0]
	rec := layer.Recurrent
	if layer.AttnHC.Down.Rows != c.HCLowRank || layer.AttnHC.Inject.Rows != c.HCCount ||
		rec.QKV.Rows != c.convWidth || rec.Gate.Rows != c.SSMInnerSize ||
		rec.Beta.Rows != c.SSMTimeStepRank || rec.Alpha.Rows != c.SSMTimeStepRank ||
		rec.QKV.Cols != c.HiddenSize || rec.Beta.Cols != c.HiddenSize {
		t.Fatalf("fused rows: down %d, inject %d, qkv %d, gate %d, beta %d, alpha %d",
			layer.AttnHC.Down.Rows, layer.AttnHC.Inject.Rows, rec.QKV.Rows, rec.Gate.Rows,
			rec.Beta.Rows, rec.Alpha.Rows)
	}
	checkView := func(name string, view tensor.Matrix, start, rows int64) {
		t.Helper()
		packed, err := r.TensorData(name)
		if err != nil {
			t.Fatal(err)
		}
		rowBytes, err := view.DType.RowBytes(view.Cols)
		if err != nil {
			t.Fatal(err)
		}
		want := packed[uint64(start)*rowBytes : uint64(start+rows)*rowBytes]
		if view.Rows != rows || len(view.Data) != len(want) || &view.Data[0] != &want[0] {
			t.Fatalf("%s rows [%d,%d) do not alias the fused tensor", name, start, start+rows)
		}
	}
	checkView("blk.0.hc_attn_down_inject.weight", layer.AttnHC.Down, 0, c.HCLowRank)
	checkView("blk.0.hc_attn_down_inject.weight", layer.AttnHC.Inject, c.HCLowRank, c.HCCount)
	checkView("blk.0.attn_qkv_gate.weight", rec.QKV, 0, c.convWidth)
	checkView("blk.0.attn_qkv_gate.weight", rec.Gate, c.convWidth, c.SSMInnerSize)
	checkView("blk.0.ssm_beta_alpha.weight", rec.Beta, 0, c.SSMTimeStepRank)
	checkView("blk.0.ssm_beta_alpha.weight", rec.Alpha, c.SSMTimeStepRank, c.SSMTimeStepRank)

	var total, trunk, mtp uint64
	for _, info := range r.Tensors() {
		total += info.Bytes
		switch {
		case info.Name == pleTableName:
		case trunkTensor(info.Name, c.BlockCount):
			trunk += info.Bytes
		default:
			mtp += info.Bytes
		}
	}
	budget := m.MemorySummary()
	if mtp == 0 || budget.BackboneBytes != trunk || budget.PLETableBytes != total-trunk-mtp {
		t.Fatalf("budget %+v, want backbone %d with %d MTP bytes skipped", budget, trunk, mtp)
	}
}

func TestLoadMissingTensors(t *testing.T) {
	for _, name := range []string{pleTableName, "blk.0.ple_conv1d.weight", "blk.1.indexer.k_proj.weight", "blk.1.ffn_up_exps.weight"} {
		t.Run(name, func(t *testing.T) {
			r := openTinyModel(t, name)
			_, err := Load(r)
			if !errors.Is(err, gguf.ErrInvalidModel) || !strings.Contains(err.Error(), name) {
				t.Fatalf("missing %s: got %v", name, err)
			}
		})
	}
}

func TestInvalidMetadata(t *testing.T) {
	r := openTinyModel(t)
	u := func(n uint64) gguf.Value { return gguf.Value{Type: gguf.MetaUint64, Uint: n} }
	array := func(ns ...uint64) gguf.Value {
		v := gguf.Value{Type: gguf.MetaArray, ElemType: gguf.MetaUint64}
		for _, n := range ns {
			v.Array = append(v.Array, u(n))
		}
		return v
	}
	for _, tc := range []struct {
		key   string
		value gguf.Value
		want  string
	}{
		{"block_count", u(0), "block_count"},
		{"attention.head_count_kv", u(3), "head_count"},
		{"attention.value_length", u(7), "value_length"},
		{"rope.dimension_count", u(7), "dimension_count"},
		{"rope.dimension_sections", array(2, 2, 0, 1), "dimension_sections"},
		{"rope.scaling.type", gguf.Value{Type: gguf.MetaString, String: "yarn"}, "scaling.type"},
		{"ssm.inner_size", u(15), "ssm.inner_size"},
		{"expert_used_count", u(3), "expert_used_count"},
		{"expert_feed_forward_length", array(32, 64), "expert_feed_forward_length"},
		{"attention.compress_ratios", array(0), "compress_ratios"},
		{"attention.compress_ratios", array(4, 0), "compress_ratios"},
		{"attention.compress_ratios", array(0, 3), "compress_ratios"},
		{"ple.layers", array(0, 0), "ple.layers"},
		{"ple.layers", array(2), "ple.layers"},
		{"ple.layer_multipliers", array(1), "layer_multipliers"},
		{"ple.head_offsets", array(math.MaxUint64), "PLE row range"},
		{"ple.head_vocab_sizes", array(0), "PLE row range"},
	} {
		t.Run(tc.key+"/"+tc.want, func(t *testing.T) {
			md := maps.Clone(r.Metadata())
			md[metadataPrefix+tc.key] = tc.value
			_, err := loadConfig(md)
			if !errors.Is(err, gguf.ErrInvalidModel) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want invalid metadata error for %s, got %v", tc.want, err)
			}
		})
	}
	md := maps.Clone(r.Metadata())
	delete(md, "tokenizer.ggml.tokens")
	delete(md, metadataPrefix+"rope.dimension_sections")
	md[metadataPrefix+"vocab_size"] = u(257)
	md[metadataPrefix+"ple.image_token_id"] = u(42)
	cfg, err := loadConfig(md)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.VocabSize != 257 || cfg.RoPESections != nil || cfg.PLE.ImageTokenID == nil || *cfg.PLE.ImageTokenID != 42 {
		t.Fatalf("unexpected optional metadata: %+v", cfg)
	}
}

func TestLoadRealQwen4ExpShards(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first Qwen3.8-Flash-Next GGUF shard")
	}
	r := openModel(t, path)
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	qsa := 0
	for _, layer := range m.Layers {
		if layer.QSA != nil {
			qsa++
		}
	}
	c := m.Config
	wantTensors, wantLayers, wantQSA, wantRows := 1224, int64(48), 12, int64(320001536)
	wantBackbone, wantKV, wantIndexerRatio, wantIndexer := uint64(0), uint64(24576), uint64(3072), 768.0
	if c.NextNPredictLayers == 1 {
		// The Qwen4 checkpoint carries one MTP draft block after a 40-layer trunk.
		wantTensors, wantLayers, wantQSA, wantRows = 912, 40, 10, 160003584
		wantBackbone, wantKV, wantIndexerRatio, wantIndexer = 23059436032, 20480, 2560, 640
	}
	if len(r.Tensors()) != wantTensors || c.BlockCount != wantLayers ||
		int64(len(m.Layers)) != wantLayers || int64(qsa) != int64(wantQSA) || m.Layers[1].PLE == nil {
		t.Fatalf("unexpected model topology: %d tensors, %d of %d layers, %d QSA layers",
			len(r.Tensors()), len(m.Layers), c.BlockCount, qsa)
	}
	if _, ok := r.Tensor(pleTableName); !ok || m.PLETable.Rows != wantRows || m.PLETable.DType != tensor.IQ4NL {
		t.Fatalf("unexpected PLE table: shape [%d %d], dtype %s", m.PLETable.Cols, m.PLETable.Rows, m.PLETable.DType)
	}
	checkMapped(t, r, pleTableName, m.PLETable)
	checkMapped(t, r, "output.weight", m.Output)
	b := m.MemorySummary()
	const gib = 1 << 30
	pleRow, err := m.PLETable.DType.RowBytes(m.PLETable.Cols)
	if err != nil {
		t.Fatal(err)
	}
	if b.PLETableBytes != uint64(wantRows)*pleRow || b.PLETableBytes != uint64(len(m.PLETable.Data)) ||
		b.KVF16BytesPerToken != wantKV || b.IndexerF16BytesByRatio[4] != wantIndexerRatio ||
		b.IndexerF16BytesPerToken != wantIndexer {
		t.Fatalf("unexpected memory budget: %+v", b)
	}
	if wantBackbone == 0 {
		if b.BackboneBytes < 51*gib || b.BackboneBytes >= 53*gib {
			t.Fatalf("unexpected backbone bytes: %d", b.BackboneBytes)
		}
	} else if b.BackboneBytes != wantBackbone {
		t.Fatalf("backbone bytes %d, want %d", b.BackboneBytes, wantBackbone)
	}
	t.Logf("validated %d tensors, trunk %d layers with %d MTP blocks, backbone %.3f GiB, mapped PLE table %.3f GiB, KV %d B/token, indexer %d B/4 tokens",
		len(r.Tensors()), len(m.Layers), c.NextNPredictLayers, float64(b.BackboneBytes)/gib,
		float64(b.PLETableBytes)/gib, b.KVF16BytesPerToken, b.IndexerF16BytesByRatio[4])
}
