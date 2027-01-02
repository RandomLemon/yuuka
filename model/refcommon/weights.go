package refcommon

import (
	"github.com/yuuka-ai/yuuka/backend/cpu"
	qwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	qwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// Qwen35GDNWeights maps a qwen35 recurrent layer to the CPU reference weights.
func Qwen35GDNWeights(rec *qwen35.Recurrent) cpu.GDNWeights {
	return cpu.GDNWeights{
		QKV: rec.QKV, Gate: rec.Gate, Out: rec.Out,
		Beta: rec.Beta, Alpha: rec.Alpha,
		Conv: rec.Conv, DT: rec.DT, A: rec.A, Norm: rec.Norm,
	}
}

// Qwen4GDNWeights maps a qwen4exp recurrent layer to the CPU reference weights.
func Qwen4GDNWeights(rec *qwen4exp.Recurrent) cpu.GDNWeights {
	return cpu.GDNWeights{
		QKV: rec.QKV, Gate: rec.Gate, Out: rec.Out,
		Beta: rec.Beta, Alpha: rec.Alpha,
		Conv: rec.Conv, DT: rec.DT, A: rec.A, Norm: rec.Norm,
	}
}

// Qwen35MoEWeights maps a qwen35 MoE layer to the CPU reference weights.
func Qwen35MoEWeights(moe *qwen35.MoEFFN) cpu.MoEWeights {
	return cpu.MoEWeights{
		Router: moe.Router, SharedGate: moe.SharedGate, SharedGateMat: moe.SharedGateMat,
		SharedUp: moe.SharedUp, SharedDown: moe.SharedDown,
		GateExps: moe.GateExps, UpExps: moe.UpExps, DownExps: moe.DownExps,
	}
}

// Qwen4MoEWeights maps a qwen4exp MoE layer to the CPU reference weights.
func Qwen4MoEWeights(moe *qwen4exp.MoE) cpu.MoEWeights {
	return cpu.MoEWeights{
		Router: moe.Router, SharedGate: moe.SharedGate, SharedGateMat: moe.SharedGateMat,
		SharedUp: moe.SharedUp, SharedDown: moe.SharedDown,
		GateExps: moe.GateExps, UpExps: moe.UpExps, DownExps: moe.DownExps,
	}
}
