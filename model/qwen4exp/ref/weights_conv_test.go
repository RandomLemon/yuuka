package ref

import (
	"bytes"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestCPUMoEWeightsFieldMapping(t *testing.T) {
	m := &qwen4exp.MoE{
		Router:        tensor.Matrix{Data: []byte{10}},
		SharedGate:    []float32{11},
		SharedGateMat: tensor.Matrix{Data: []byte{12}}, SharedUp: tensor.Matrix{Data: []byte{13}},
		SharedDown: tensor.Matrix{Data: []byte{14}}, GateExps: tensor.Matrix{Data: []byte{15}},
		UpExps: tensor.Matrix{Data: []byte{16}}, DownExps: tensor.Matrix{Data: []byte{17}},
	}
	mw := toCPUMoEWeights(m)
	if !bytes.Equal(mw.Router.Data, []byte{10}) || mw.SharedGate[0] != 11 ||
		!bytes.Equal(mw.SharedGateMat.Data, []byte{12}) || !bytes.Equal(mw.SharedUp.Data, []byte{13}) ||
		!bytes.Equal(mw.SharedDown.Data, []byte{14}) || !bytes.Equal(mw.GateExps.Data, []byte{15}) ||
		!bytes.Equal(mw.UpExps.Data, []byte{16}) || !bytes.Equal(mw.DownExps.Data, []byte{17}) {
		t.Fatalf("toCPUMoEWeights field mapping mismatch: %+v", mw)
	}
}
