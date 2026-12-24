package ref

import (
	"bytes"
	qwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func sentinelMatrix(tag byte) tensor.Matrix {
	return tensor.Matrix{Data: []byte{tag}, Rows: 1, Cols: 1, DType: tensor.F32}
}

func TestCPUWeightFieldMapping(t *testing.T) {
	rec := &qwen35.Recurrent{
		QKV: sentinelMatrix(1), Gate: sentinelMatrix(2), Out: sentinelMatrix(3),
		Beta: sentinelMatrix(4), Alpha: sentinelMatrix(5),
		Conv: []float32{6}, DT: []float32{7}, A: []float32{8}, Norm: []float32{9},
	}
	g := toCPUGDNWeights(rec)
	if !bytes.Equal(g.QKV.Data, []byte{1}) || !bytes.Equal(g.Gate.Data, []byte{2}) ||
		!bytes.Equal(g.Out.Data, []byte{3}) || !bytes.Equal(g.Beta.Data, []byte{4}) ||
		!bytes.Equal(g.Alpha.Data, []byte{5}) ||
		g.Conv[0] != 6 || g.DT[0] != 7 || g.A[0] != 8 || g.Norm[0] != 9 {
		t.Fatalf("toCPUGDNWeights field mapping mismatch: %+v", g)
	}

	m := &qwen35.MoEFFN{
		Router: sentinelMatrix(10), SharedGate: []float32{11}, SharedGateMat: sentinelMatrix(12),
		SharedUp: sentinelMatrix(13), SharedDown: sentinelMatrix(14),
		GateExps: sentinelMatrix(15), UpExps: sentinelMatrix(16), DownExps: sentinelMatrix(17),
	}
	mw := toCPUMoEWeights(m)
	if !bytes.Equal(mw.Router.Data, []byte{10}) || mw.SharedGate[0] != 11 ||
		!bytes.Equal(mw.SharedGateMat.Data, []byte{12}) || !bytes.Equal(mw.SharedUp.Data, []byte{13}) ||
		!bytes.Equal(mw.SharedDown.Data, []byte{14}) || !bytes.Equal(mw.GateExps.Data, []byte{15}) ||
		!bytes.Equal(mw.UpExps.Data, []byte{16}) || !bytes.Equal(mw.DownExps.Data, []byte{17}) {
		t.Fatalf("toCPUMoEWeights field mapping mismatch: %+v", mw)
	}
}
