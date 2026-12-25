//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"io"
	"sort"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// qwen4VerifyProfileBucket is one aggregated verify-plan diagnostic row.
type qwen4VerifyProfileBucket struct {
	key   string
	count int
	nanos uint64
}

// qwen4VerifyProfileNames maps plan buffer identities to weight leaf names so
// the opcode buckets can be split by projection and shape.
func (s *Qwen4Session) qwen4VerifyProfileNames() map[uintptr]string {
	m := s.model
	names := make(map[uintptr]string, len(m.weights)+len(m.prefillWeights)+len(m.packedHCDown))
	add := func(b *hip.Buffer, name string) {
		if b == nil {
			return
		}
		if id := b.ID(); id != 0 {
			names[id] = qwen4ProfileLeafName(name)
		}
	}
	for name, w := range m.weights {
		add(w.buf, name)
	}
	for name, w := range m.prefillWeights {
		add(w.buf, name)
	}
	for name, buf := range m.packedHCDown {
		add(buf, name)
	}
	return names
}

// qwen4ProfileLeafName removes the per-layer "blk.N." prefix so every layer's
// copy of one projection aggregates into one row.
func qwen4ProfileLeafName(name string) string {
	if bracket := strings.IndexByte(name, '['); bracket >= 0 {
		return name[:bracket]
	}
	if !strings.HasPrefix(name, "blk.") {
		return name
	}
	if dot := strings.Index(name[len("blk."):], "."); dot >= 0 {
		return name[len("blk.")+dot+1:]
	}
	return name
}

// qwen4VerifyProfileDType reports whether an opcode's u[0] carries a weight
// dtype and, when it does, returns its name.
func qwen4VerifyProfileDType(code uint32, u uint32) (string, bool) {
	switch code {
	case hip.OpGemv, hip.OpGemm, hip.OpLMHead, hip.OpGemvQ8_1,
		hip.OpGemmSwiglu, hip.OpGemvResidual, hip.OpGemvPair,
		hip.OpPrefillQ8Pair, hip.OpMoEGateUp, hip.OpMoEDown:
		return tensor.DType(u).String(), true
	default:
		return "", false
	}
}

// qwen4VerifyProfileKey formats the diagnostic key of one verify operation:
// opcode, route, weight dtype, shape, activation row count, and weight leaf.
func qwen4VerifyProfileKey(info hip.OpInfo, names map[uintptr]string) string {
	weight := "-"
	for slot := range info.Bufs {
		if info.Roles[slot] != hip.RoleWeight {
			continue
		}
		if name := names[info.Bufs[slot]]; name != "" {
			weight = name
			break
		}
	}
	dtype, _ := qwen4VerifyProfileDType(info.Code, info.U[0])
	rows := info.N[2]
	// GEMV_PAIR carries the second output width in n[2] and the activation row
	// block in n[3] (zero on the single-row form), so read the row count from
	// there instead of misreporting the second matrix width as rows.
	if info.Code == hip.OpGemvPair {
		if info.N[3] > 0 {
			rows = info.N[3]
		} else {
			rows = 1
		}
	}
	var b strings.Builder
	fmt.Fprintf(&b, "op=%s route=%d", hip.OpRouteName(info.Code, info.Route), info.Route)
	if dtype != "" {
		fmt.Fprintf(&b, " dtype=%s", dtype)
	}
	fmt.Fprintf(&b, " shape=%d->%d rows=%d weight=%s", info.N[0], info.N[1], rows, weight)
	return b.String()
}

// printQwen4MTPProfile writes one all-rows-style plan attribution split by
// opcode, route, shape, row count, and projection. label is the diagnostic
// header prefix (verify, draft, or rebuild). plan provides the route, shape,
// and buffer identities; ops are the profiled timings in the same order. When
// the plan is unavailable the caller still gets the opcode bucket view.
func printQwen4MTPProfile(w io.Writer, s *Qwen4Session, label string, rows int, ops []hip.OpTime, plan *hip.Plan) {
	if len(ops) == 0 {
		return
	}
	var total uint64
	raw := make(map[string]uint64)
	counts := make(map[string]int)
	var shadow []hip.OpInfo
	if plan != nil {
		shadow = plan.Ops()
	}
	names := s.qwen4VerifyProfileNames()
	for i, op := range ops {
		total += op.Nanos
		var key string
		if i < len(shadow) {
			key = qwen4VerifyProfileKey(shadow[i], names)
		} else {
			key = "op=" + hip.OpRouteName(op.Code, 0)
		}
		raw[key] += op.Nanos
		counts[key]++
	}
	buckets := make([]qwen4VerifyProfileBucket, 0, len(raw))
	for key, nanos := range raw {
		buckets = append(buckets, qwen4VerifyProfileBucket{key: key, count: counts[key], nanos: nanos})
	}
	sort.Slice(buckets, func(i, j int) bool {
		if buckets[i].nanos != buckets[j].nanos {
			return buckets[i].nanos > buckets[j].nanos
		}
		return buckets[i].key < buckets[j].key
	})
	fmt.Fprintf(w, "mtp-%s-profile total=%.2fms rows=%d ops=%d buckets=%d\n",
		label, float64(total)/1e6, rows, len(ops), len(buckets))
	for _, bucket := range buckets {
		share := 0.0
		if total != 0 {
			share = 100 * float64(bucket.nanos) / float64(total)
		}
		fmt.Fprintf(w, "  %8.3fms %5.1f%% ops=%-4d %s\n",
			float64(bucket.nanos)/1e6, share, bucket.count, bucket.key)
	}
}

// printQwen4VerifyProfile writes the verify attribution.
func printQwen4VerifyProfile(w io.Writer, s *Qwen4Session, rows int, ops []hip.OpTime, plan *hip.Plan) {
	printQwen4MTPProfile(w, s, "verify", rows, ops, plan)
}
