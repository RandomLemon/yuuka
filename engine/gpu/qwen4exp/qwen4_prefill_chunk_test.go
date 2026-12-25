//go:build hip && linux

package qwen4exp

import (
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"slices"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4PrefillResizeAdmission pins the incremental UMA budget of
// SetPrefillChunk: growth is charged against available memory after the
// reserve, shrinking is always allowed when the new total fits the device, and
// the reserve is capped at 2 GiB.
func TestQwen4PrefillResizeAdmission(t *testing.T) {
	const gib = uint64(1) << 30
	cases := []struct {
		name        string
		old, next   Qwen4MemoryUsage
		available   uint64
		deviceTotal uint64
		wantErr     string
	}{
		{
			name: "grow within incremental budget",
			old:  Qwen4MemoryUsage{PrefillBytes: 50, TotalDeviceBytes: 150},
			next: Qwen4MemoryUsage{PrefillBytes: 150, TotalDeviceBytes: 250},
			// Reserve is available/10 = 20; the 100-byte growth leaves room.
			available: 200, deviceTotal: 1000,
		},
		{
			name:      "grow exactly at reserve boundary",
			old:       Qwen4MemoryUsage{PrefillBytes: 50, TotalDeviceBytes: 150},
			next:      Qwen4MemoryUsage{PrefillBytes: 230, TotalDeviceBytes: 330},
			available: 200, deviceTotal: 1000,
		},
		{
			name:      "grow above incremental budget",
			old:       Qwen4MemoryUsage{PrefillBytes: 50, TotalDeviceBytes: 150},
			next:      Qwen4MemoryUsage{PrefillBytes: 231, TotalDeviceBytes: 331},
			available: 200, deviceTotal: 1000,
			wantErr: "UMA prefill resize denied",
		},
		{
			name:      "shrink ignores the availability reserve",
			old:       Qwen4MemoryUsage{PrefillBytes: 500, TotalDeviceBytes: 600},
			next:      Qwen4MemoryUsage{PrefillBytes: 100, TotalDeviceBytes: 200},
			available: 0, deviceTotal: 300,
		},
		{
			name:      "growth rejected at device capacity",
			old:       Qwen4MemoryUsage{PrefillBytes: 50, TotalDeviceBytes: 150},
			next:      Qwen4MemoryUsage{PrefillBytes: 61, TotalDeviceBytes: 201},
			available: 1000, deviceTotal: 200,
			wantErr: "UMA prefill resize denied",
		},
		{
			name:      "shrink rejected above device capacity",
			old:       Qwen4MemoryUsage{PrefillBytes: 500, TotalDeviceBytes: 600},
			next:      Qwen4MemoryUsage{PrefillBytes: 100, TotalDeviceBytes: 250},
			available: 1000, deviceTotal: 200,
			wantErr: "UMA prefill resize denied",
		},
		{
			name:      "reserve capped at two gibibytes",
			old:       Qwen4MemoryUsage{PrefillBytes: 0, TotalDeviceBytes: 0},
			next:      Qwen4MemoryUsage{PrefillBytes: 100 * gib, TotalDeviceBytes: 100 * gib},
			available: 100 * gib, deviceTotal: 200 * gib,
			wantErr: "reserve=2147483648",
		},
		{
			name:      "growth under the capped reserve",
			old:       Qwen4MemoryUsage{PrefillBytes: 0, TotalDeviceBytes: 0},
			next:      Qwen4MemoryUsage{PrefillBytes: 90 * gib, TotalDeviceBytes: 90 * gib},
			available: 100 * gib, deviceTotal: 200 * gib,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := checkQwen4PrefillResize(tc.old, tc.next, tc.available, tc.deviceTotal)
			if tc.wantErr == "" {
				qwen4OK(t, err)
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("resize error %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

// TestQwen4PrefillLargeChunkAdmissionAndPlanCache exercises the P5.5
// measurement ceiling and the scratch/plan-cache contract: a 16384-row chunk
// is admitted with its full accounted workspace, oversized requests clamp to
// the qwen4exp ceiling, repeated chunked prefills reuse the cached slot plans
// and tail plan, resizing invalidates and rebuilds them, and a denied growth
// leaves the active workspace and plans intact.
func TestQwen4PrefillLargeChunkAdmissionAndPlanCache(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)
	model.Config.ContextLength = 20000
	const capacity = qwen4MaxPrefillChunk

	r, err := NewQwen4RuntimeWithOptions(model, capacity,
		core.Options{PrefillChunk: 1 << 20, KVType: tensor.F16, KVTypeSet: true},
		Qwen4ExpOptions{PrefillFastNumerics: true, Tuning: Qwen4TuningOptions{Prefill: PrefillTuning{RowLimit: 1 << 20}}})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()

	if got := r.PrefillChunk(); got != qwen4MaxPrefillChunk {
		t.Fatalf("large prefill chunk clamp = %d, want %d", got, qwen4MaxPrefillChunk)
	}
	usage := r.MemoryUsage()
	var wantPrefill = r.model.prefillLogitBytes(qwen4MaxPrefillChunk)
	for _, spec := range r.model.prefillSpecs(qwen4MaxPrefillChunk) {
		wantPrefill += spec.Bytes
	}
	if usage.PrefillBytes != wantPrefill {
		t.Fatalf("large prefill admission = %d bytes, want %d", usage.PrefillBytes, wantPrefill)
	}
	if usage.TotalDeviceBytes < usage.PrefillBytes {
		t.Fatalf("total device budget %d is below prefill %d", usage.TotalDeviceBytes, usage.PrefillBytes)
	}
	allocs := r.model.Allocations()
	if err := r.SetPrefillChunk(1 << 20); err != nil || r.PrefillChunk() != qwen4MaxPrefillChunk {
		t.Fatalf("repeated oversized resize: rows=%d err=%v", r.PrefillChunk(), err)
	}
	if r.model.Allocations() != allocs {
		t.Fatalf("same-size resize changed allocation count %d -> %d", allocs, r.model.Allocations())
	}

	// Grow past the generic model cap, then settle on a chunk size that makes
	// the tiny prompt alternate both staging slots and finish with a tail.
	const aboveGeneric = core.MaxPrefillChunk + 37
	qwen4OK(t, r.SetPrefillChunk(aboveGeneric))
	if got := r.PrefillChunk(); got != aboveGeneric {
		t.Fatalf("qwen4exp measurement chunk = %d, want %d", got, aboveGeneric)
	}
	qwen4OK(t, r.SetPrefillChunk(1024))
	if got := r.PrefillChunk(); got != 1024 {
		t.Fatalf("chunk after resize = %d, want 1024", got)
	}
	if r.model.Allocations() != allocs {
		t.Fatalf("multi-row resize changed allocation count %d -> %d", allocs, r.model.Allocations())
	}

	prompt := qwen4Tokens(2304)
	qwen4OK(t, r.session.Reset())
	first, err := r.Forward(prompt)
	qwen4OK(t, err)
	firstLogits := slices.Clone(first)
	k0Chunk := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: 1024}
	k0Tail := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: 256}
	k1Chunk := prefillPlanKey{Mode: prefillLastLogit, Slot: 1, Rows: 1024}
	if r.session.prefillPlans[k0Chunk] == nil || r.session.prefillPlans[k0Tail] == nil ||
		r.session.prefillPlans[k1Chunk] == nil || len(r.session.prefillPlans) != 3 || len(r.session.diagPlans) != 0 {
		t.Fatalf("unexpected cached chunk plans: keys=%v diag=%d", planKeys(r.session.prefillPlans), len(r.session.diagPlans))
	}
	slot0Chunk, tail := r.session.prefillPlans[k0Chunk], r.session.prefillPlans[k0Tail]
	slot1Chunk := r.session.prefillPlans[k1Chunk]

	qwen4OK(t, r.session.Reset())
	again, err := r.Forward(prompt)
	qwen4OK(t, err)
	qwen4Bitwise(t, again, firstLogits)
	if r.session.prefillPlans[k0Chunk] != slot0Chunk || r.session.prefillPlans[k0Tail] != tail ||
		r.session.prefillPlans[k1Chunk] != slot1Chunk || len(r.session.prefillPlans) != 3 {
		t.Fatal("repeated chunked prefill rebuilt a cached plan or grew the cache")
	}

	// Resizing invalidates all cached plans at the next submission; the 2048-row
	// chunk and the 256-row tail rebuild under the new row counts.
	gen := r.model.prefillGen
	qwen4OK(t, r.SetPrefillChunk(2048))
	if r.model.prefillGen == gen {
		t.Fatal("resize did not advance the model prefill generation")
	}
	qwen4OK(t, r.session.Reset())
	resized, err := r.Forward(prompt)
	qwen4OK(t, err)
	qwen4Bitwise(t, resized, firstLogits)
	k0NewChunk := prefillPlanKey{Mode: prefillLastLogit, Slot: 0, Rows: 2048}
	k1NewTail := prefillPlanKey{Mode: prefillLastLogit, Slot: 1, Rows: 256}
	if r.session.prefillPlans[k0NewChunk] == nil || r.session.prefillPlans[k1NewTail] == nil ||
		r.session.prefillPlans[k0Chunk] != nil || len(r.session.prefillPlans) != 2 {
		t.Fatalf("resized plans keys = %v, want exactly 2048-slot0 and 256-slot1", planKeys(r.session.prefillPlans))
	}
	if r.session.prefillPlans[k0NewChunk] == slot0Chunk {
		t.Fatal("resize retained a stale cached plan")
	}

	// A denied growth leaves the active workspace, logits buffer, and cached
	// plans unchanged.
	usage = r.MemoryUsage()
	work := r.model.specLogits
	oldPlan := r.session.prefillPlans[k0NewChunk]
	r.model.usage.TotalDeviceBytes = r.model.device.Info().TotalMemory
	resizeErr := r.SetPrefillChunk(8192)
	r.model.usage = usage
	if resizeErr == nil || !strings.Contains(resizeErr.Error(), "UMA prefill resize denied") {
		t.Fatalf("denied resize error = %v", resizeErr)
	}
	if r.PrefillChunk() != 2048 || r.model.specLogits != work ||
		r.session.prefillPlans[k0NewChunk] != oldPlan || r.MemoryUsage() != usage {
		t.Fatal("denied resize changed the active workspace or cached plans")
	}

	// Shrinking to one row releases the multi-row scratch and invalidates the
	// cached plans; the next prefill rebuilds only the plans it needs.
	qwen4OK(t, r.SetPrefillChunk(1))
	if r.MemoryUsage().PrefillBytes != 0 {
		t.Fatal("single-row resize did not release the multi-row workspace")
	}
	qwen4OK(t, r.session.Reset())
	_, err = r.Forward(prompt[:2])
	qwen4OK(t, err)
	if r.session.prefillPlans != nil || r.session.diagPlans != nil {
		t.Fatal("single-row submission did not drop the cached multi-row plans")
	}
	if err := r.SetPrefillChunk(0); err == nil {
		t.Fatal("accepted a zero-sized prefill chunk")
	}
}

func planKeys(plans map[prefillPlanKey]*hip.Plan) []prefillPlanKey {
	keys := make([]prefillPlanKey, 0, len(plans))
	for k := range plans {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, func(a, b prefillPlanKey) int {
		if a.Mode != b.Mode {
			return int(a.Mode) - int(b.Mode)
		}
		if a.Slot != b.Slot {
			return a.Slot - b.Slot
		}
		return a.Rows - b.Rows
	})
	return keys
}
