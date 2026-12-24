//go:build hip && linux

package hip

import (
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestFusedArgsSlotAndOffsetSnapshots assigns every BufferSlot a distinct
// Buffer and a distinct non-zero byte offset, then checks that Plan.Ops()
// reports each operand in its exact native slot without permutation.
func TestFusedArgsSlotAndOffsetSnapshots(t *testing.T) {
	dev := openTestDevice(t)

	makeSlots := func(n int) ([]BufferSlot, []*Buffer, []uint64) {
		slots := make([]BufferSlot, n)
		bufs := make([]*Buffer, n)
		offs := make([]uint64, n)
		for i := 0; i < n; i++ {
			b, err := dev.Alloc(1 << 20)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = b.Close() })
			off := uint64(i+1) * 2048 // 2 KiB apart, all 16-byte aligned
			bufs[i] = b
			offs[i] = off
			slots[i] = BufferSlot{Buf: b, Off: off}
		}
		return slots, bufs, offs
	}

	t.Run("HCWriteNormQuant", func(t *testing.T) {
		s, bufs, offs := makeSlots(9)
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		a := HCWriteNormQuantArgs{
			Residual: s[0], SubOut: s[1], Inject: s[2],
			NormWeight: s[3], InjectW: s[4], InjectOut: s[5],
			Scales: s[6], QS: s[7], DS: s[8],
			Hidden: 128, Streams: 4, Rows: 4, Eps: 1e-5, InjectDType: tensor.Q4_K,
			Layout: Q8TiledLayout, Stage: HCReReadRow,
		}
		if err := p.AddHCWriteNormQuantQ8(a); err != nil {
			t.Fatal(err)
		}
		ops := p.Ops()
		if len(ops) != 1 {
			t.Fatalf("ops = %d, want 1", len(ops))
		}
		op := ops[0]
		if op.N != [6]int64{128, 4, 4, 0, 0, 0} ||
			op.U[0] != uint32(tensor.Q4_K) || op.U[1] != uint32(HCReReadRow) ||
			op.Flags&QuantFlagQ8TiledOut == 0 {
			t.Fatalf("unexpected N/U/flags: %+v", op)
		}
		for i := range bufs {
			if op.Slots[i] != bufs[i].ID() || op.Offsets[i] != offs[i] {
				t.Fatalf("slot %d mismatch: slot id %x want %x, off %d want %d",
					i, op.Slots[i], bufs[i].ID(), op.Offsets[i], offs[i])
			}
		}
		// Invalid layout and restage enums fail explicitly.
		a.Layout = Q8ActivationLayout(99)
		if err := p.AddHCWriteNormQuantQ8(a); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("bad layout error = %v, want ErrInvalidArgument", err)
		}
	})

	t.Run("HCUpReadMix", func(t *testing.T) {
		s, bufs, offs := makeSlots(6)
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		for _, tc := range []struct {
			in       HCUpReadMixInput
			wantFlag uint32
			wantU1   uint32
		}{
			{HCUpMixInputFP32, 0, uint32(HCMixInputReady)},
			{HCUpMixInputF16, HCFlagInputF16, uint32(HCMixInputReady)},
			{HCUpMixInputFP32ScaledSilu, 0, uint32(HCMixInputScaledSilu)},
		} {
			err := p.AddHCUpReadMixQ8(HCUpReadMixArgs{
				Out: s[0], X: s[1], Weight: s[2], Residual: s[3], Scales: s[4], NormWeight: s[5],
				Rank: 64, Hidden: 128, Streams: 4, Rows: 4, DType: tensor.Q8_0,
				Variant: HCMixDefault, Input: tc.in, Scale: 0.25,
			})
			if err != nil {
				t.Fatal(err)
			}
			ops := p.Ops()
			op := ops[len(ops)-1]
			if op.Flags&HCFlagInputF16 != tc.wantFlag || op.U[1] != tc.wantU1 {
				t.Fatalf("input %d: flags=%#x u1=%d", tc.in, op.Flags, op.U[1])
			}
			for i := range bufs {
				if op.Slots[i] != bufs[i].ID() || op.Offsets[i] != offs[i] {
					t.Fatalf("slot %d mismatch in HCUpReadMix", i)
				}
			}
		}
	})

	t.Run("MoEReduceHCCombine", func(t *testing.T) {
		s, bufs, offs := makeSlots(13)
		p, err := dev.NewPlan()
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		for _, tc := range []struct {
			ef  MoEExpertRowFormat
			lay Q8ActivationLayout
			st  HCRestageMode
		}{
			{MoEExpertRowF32, Q8RowMajorLayout, HCStageRowLDS},
			{MoEExpertRowF16, Q8RowMajorLayout, HCReReadRow},
			{MoEExpertRowF16, Q8TiledLayout, HCStageRowLDS},
		} {
			err := p.AddMoEReduceHCCombineQ8(MoEReduceHCCombineArgs{
				Residual: s[0], ExpertOut: s[1], Weights: s[2], SharedOut: s[3],
				SharedGate: s[4], SharedNorm: s[5], Inject: s[6], NormWeight: s[7],
				InjectW: s[8], InjectOut: s[9], Scales: s[10], QS: s[11], DS: s[12],
				Hidden: 128, Streams: 4, Rows: 4, Used: 2, Eps: 1e-6,
				SharedGateDType: tensor.BF16, InjectDType: tensor.Q8_0,
				ExpertFormat: tc.ef, Layout: tc.lay, Stage: tc.st,
			})
			if err != nil {
				t.Fatal(err)
			}
			ops := p.Ops()
			op := ops[len(ops)-1]
			var wantFlags uint32
			if tc.ef == MoEExpertRowF16 {
				wantFlags |= MoEF16FlagOutF16
			}
			if tc.lay == Q8TiledLayout {
				wantFlags |= uint32(QuantFlagQ8TiledOut)
			}
			if op.Flags != wantFlags {
				t.Fatalf("MoE reduce flags = %#x, want %#x", op.Flags, wantFlags)
			}
			if op.U[0] != uint32(tensor.BF16) || op.U[1] != uint32(tc.st) || op.U[2] != uint32(tensor.Q8_0) {
				t.Fatalf("MoE reduce U = %v", op.U)
			}
			for i := range bufs {
				if op.Slots[i] != bufs[i].ID() || op.Offsets[i] != offs[i] {
					t.Fatalf("MoE reduce slot %d mismatch: got off %d want %d", i, op.Offsets[i], offs[i])
				}
			}
		}
	})
}
