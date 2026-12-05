// Command roofline-probe prints the qwen4exp prefill roofline inputs of one
// checkpoint and the row sweep table for measured per-family bandwidth and
// compute peaks. It is a measurement helper, not part of the runtime.
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
)

func main() {
	path := flag.String("model", "", "first GGUF shard")
	denseGBps := flag.Float64("dense-gbps", 94, "measured dense weight-read bandwidth in GB/s")
	denseTOPS := flag.Float64("dense-tops", 2.8, "measured dense FP32 throughput in TFLOP/s")
	expertGBps := flag.Float64("expert-gbps", 178, "measured routed-expert weight-read bandwidth in GB/s")
	expertTOPS := flag.Float64("expert-tops", 1.13, "measured routed-expert FP32 throughput in TFLOP/s")
	denseTile := flag.Int("dense-tile", 16, "rows per dense weight pass in the tier-1 route")
	ratio := flag.Int64("ratio", 4, "QSA compression ratio of the sparse layers")
	flag.Parse()
	if *path == "" {
		fmt.Fprintln(os.Stderr, "set -model")
		os.Exit(2)
	}
	reader, err := gguf.Open(*path)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer func() { _ = reader.Close() }()
	model, err := qwen4exp.Load(reader)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	c := model.Config

	var routed, dense, shared, output uint64
	var denseElements uint64
	classes := map[string]uint64{}
	for _, t := range reader.Tensors() {
		name := t.Name
		switch {
		case strings.Contains(name, "ffn_gate_exps") || strings.Contains(name, "ffn_up_exps") ||
			strings.Contains(name, "ffn_down_exps"):
			routed += t.Bytes
		case strings.Contains(name, "_shexp"):
			shared += t.Bytes
		case name == "output.weight":
			output += t.Bytes
		case name == "per_layer_token_embd.weight" || name == "token_embd.weight":
		default:
			dense += t.Bytes
			denseElements += t.Elements()
			classes[t.DType.String()] += t.Bytes
		}
	}
	dtypes := make([]string, 0, len(classes))
	for k := range classes {
		dtypes = append(dtypes, k)
	}
	sort.Strings(dtypes)

	qsaLayers, gdnLayers := 0, 0
	for _, r := range c.CompressRatios {
		if r > 0 {
			qsaLayers++
		} else {
			gdnLayers++
		}
	}

	gib := func(v uint64) float64 { return float64(v) / (1 << 30) }
	fmt.Printf("model: %s\n", *path)
	fmt.Printf("layers=%d hidden=%d heads=%d head_dim=%d kv_heads=%d indexer_topk=%d\n",
		c.BlockCount, c.HiddenSize, c.HeadCount, c.HeadDim, c.KVHeadCount, c.IndexerTopK)
	fmt.Printf("experts=%d used=%d expert_ffn=%d shared_ffn=%d ssm_inner=%d ssm_state=%d\n",
		c.ExpertCount, c.ExpertUsedCount, c.ExpertFFNSize, c.SharedFFNSize, c.SSMInnerSize, c.SSMStateSize)
	fmt.Printf("qsa_layers=%d gdn_layers=%d ratio=%d\n", qsaLayers, gdnLayers, *ratio)
	fmt.Printf("bytes: routed=%.3f GiB dense=%.3f GiB shared=%.3f GiB output=%.3f GiB\n",
		gib(routed), gib(dense), gib(shared), gib(output))
	for _, d := range dtypes {
		fmt.Printf("  dense %-8s %.3f GiB\n", d, gib(classes[d]))
	}
	fmt.Printf("dense_elements=%d\n", denseElements)

	expertFlops := 2 * float64(c.BlockCount) * (float64(c.ExpertUsedCount)*3*float64(c.HiddenSize)*float64(c.ExpertFFNSize) +
		3*float64(c.HiddenSize)*float64(c.SharedFFNSize))
	denseFlops := 2*float64(denseElements) +
		4*float64(qsaLayers)*float64(c.HeadCount)*(float64(c.IndexerTopK)/float64(*ratio))*float64(c.HeadDim) +
		4*float64(gdnLayers)*float64(c.SSMInnerSize)*float64(c.SSMStateSize)
	fmt.Printf("per_row_flops: dense=%.3f GFLOP expert=%.3f GFLOP total=%.3f GFLOP\n",
		denseFlops/1e9, expertFlops/1e9, (denseFlops+expertFlops)/1e9)

	// The dense family re-reads its activation tile once per channel block, so
	// the activation traffic is part of its cost. A projection whose 16-row
	// route is the streaming head re-reads it once per 32 channels; the batched
	// GEMV launches one block per output row.
	type projection struct {
		name          string
		nIn, nOut     int64
		weightBytes   uint64
		elements      uint64
		streamingHead bool
		wsRoute       bool
	}
	var projections []projection
	for _, t := range reader.Tensors() {
		name := t.Name
		if strings.Contains(name, "ffn_gate_exps") || strings.Contains(name, "ffn_up_exps") ||
			strings.Contains(name, "ffn_down_exps") || strings.Contains(name, "_shexp") ||
			name == "output.weight" || name == "per_layer_token_embd.weight" ||
			name == "token_embd.weight" || !strings.HasPrefix(name, "blk.") {
			continue
		}
		if len(t.Dimensions) < 2 {
			continue
		}
		nIn, nOut := t.Columns(), int64(t.Dimensions[1])
		minOut := int64(1024)
		if d := t.DType.String(); d == "Q4_K" || d == "Q5_K" || d == "Q6_K" {
			minOut = 512
		}
		streaming := nOut >= minOut && nIn%256 == 0
		projections = append(projections, projection{name, nIn, nOut, t.Bytes, t.Elements(),
			streaming, streaming && nOut <= 2048})
	}
	denseBytes := float64(dense + shared + output)
	routedBytes := float64(routed)
	fmt.Printf("\nrows,dense_bytes_GiB,expert_bytes_GiB,dense_ms,expert_ms,total_ms,roofline_tok_s\n")
	type row struct {
		rows  int
		total float64
		toks  float64
	}
	var table []row
	best := 0.0
	for _, r := range []int{32, 64, 128, 256, 512, 1024} {
		touched := 1 - math.Pow(1-float64(c.ExpertUsedCount)/float64(c.ExpertCount), float64(r))
		db := denseBytes * math.Ceil(float64(r)/float64(*denseTile))
		var activation float64
		for _, p := range projections {
			channelsPerBlock := float64(1)
			tile := float64(*denseTile)
			if p.streamingHead {
				channelsPerBlock = 32
			}
			if p.wsRoute {
				tile = 32
			}
			db += float64(p.weightBytes) * (math.Ceil(float64(r)/tile) - math.Ceil(float64(r)/float64(*denseTile)))
			activation += math.Ceil(float64(p.nOut)/channelsPerBlock) * float64(r) * float64(p.nIn) * 4
		}
		db += activation
		eb := routedBytes * touched
		denseBW := db / (*denseGBps * 1e9)
		denseCompute := float64(r) * denseFlops / (*denseTOPS * 1e12)
		expertBW := eb / (*expertGBps * 1e9)
		expertCompute := float64(r) * expertFlops / (*expertTOPS * 1e12)
		denseMS := math.Max(denseBW, denseCompute) * 1e3
		expertMS := math.Max(expertBW, expertCompute) * 1e3
		total := denseMS + expertMS
		toks := float64(r) / (total / 1e3)
		table = append(table, row{r, total, toks})
		best = math.Max(best, toks)
		fmt.Printf("%d,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f\n", r, db/(1<<30), eb/(1<<30),
			denseMS, expertMS, total, toks)
	}
	star := 0
	for _, e := range table {
		if star == 0 && e.toks >= 0.95*best {
			star = e.rows
		}
	}
	fmt.Printf("R*=%d (smallest row count within 5%% of %.1f tok/s)\n", star, best)
}
