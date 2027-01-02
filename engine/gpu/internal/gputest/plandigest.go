//go:build hip && linux

package gputest

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// PlanDigest serializes every operation of a plan into a canonical string for
// plan-equivalence checks. It includes the op code, flags, route, canonical
// buffer-slot identities (first-seen ordinals so pointer values do not vary
// across runs), slot offsets, n[], u[], and f[] bit patterns, plus any parallel
// ranges. The result is deterministic for a given plan topology.
func PlanDigest(plan *hip.Plan) string {
	if plan == nil {
		return "<nil>\n"
	}
	var b strings.Builder
	ids := make(map[uintptr]int)
	next := 1
	for i, op := range plan.Ops() {
		fmt.Fprintf(&b, "op %d code=%d flags=%#x route=%d slots=", i, op.Code, op.Flags, op.Route)
		for slot, id := range op.Slots {
			if slot > 0 {
				b.WriteByte(',')
			}
			if id == 0 {
				b.WriteByte('0')
				continue
			}
			ord, ok := ids[id]
			if !ok {
				ord = next
				ids[id] = ord
				next++
			}
			fmt.Fprintf(&b, "b%d", ord)
		}
		b.WriteString(" offs=")
		for slot, off := range op.Offsets {
			if slot > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "%d", off)
		}
		b.WriteString(" n=")
		for slot, value := range op.N {
			if slot > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "%d", value)
		}
		b.WriteString(" u=")
		for slot, value := range op.U {
			if slot > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "%d", value)
		}
		b.WriteString(" f=")
		for slot, value := range op.F {
			if slot > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "%08x", math.Float32bits(value))
		}
		b.WriteByte('\n')
	}
	for i, r := range plan.ParallelRanges() {
		fmt.Fprintf(&b, "parallel %d begin=%d end=%d join=%d\n", i, r.Begin, r.End, r.Join)
	}
	return b.String()
}

// PlanDigestHash returns the SHA-256 hex digest of PlanDigest.
func PlanDigestHash(plan *hip.Plan) string {
	sum := sha256.Sum256([]byte(PlanDigest(plan)))
	return hex.EncodeToString(sum[:])
}
