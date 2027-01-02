//go:build hip && linux

package hip

import (
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/engine/gpu/route"
	"github.com/yuuka-ai/yuuka/tensor"
)

func hostDot(a, b []float32) float32 {
	var sum float64
	for i, value := range a {
		sum += float64(value) * float64(b[i])
	}
	return float32(sum)
}

func testFloats(t *testing.T, dev *Device, values []float32) *Buffer {
	t.Helper()
	buf := testBuffer(t, dev, len(values)*4)
	mustHIP(t, dev.UploadFloats(buf, values))
	return buf
}

func testInts(t *testing.T, dev *Device, values []int32) *Buffer {
	t.Helper()
	buf := testBuffer(t, dev, len(values)*4)
	mustHIP(t, dev.UploadInt32(buf, values))
	return buf
}

func TestMoEFormats(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	for _, tc := range []struct {
		gate, down tensor.DType
	}{{tensor.IQ3XXS, tensor.IQ4NL}, {tensor.IQ4XS, tensor.Q2_0}} {
		t.Run(tc.gate.String()+"_"+tc.down.String(), func(t *testing.T) {
			const hidden, ffn, used = 2560, 640, 10
			norm := make([]float32, hidden)
			for k := range norm {
				norm[k] = float32((k*31+k/13)%255-127) / 4096
			}
			normBuf := testFloats(t, dev, norm)
			ids := make([]int32, used)
			for slot := range ids {
				ids[slot] = int32(used - 1 - slot)
			}
			idsBuf := testInts(t, dev, ids)
			matrix := func(dtype tensor.DType, k, n, salt int) (*Buffer, []float32) {
				packed, decoded := packedTestRows(t, dtype, k, n, salt)
				buf := testBuffer(t, dev, len(packed))
				mustHIP(t, dev.Upload(buf, packed))
				return buf, decoded
			}
			gateBuf, gate := matrix(tc.gate, hidden, used*ffn, 0)
			upBuf, up := matrix(tc.gate, hidden, used*ffn, 91)
			downBuf, down := matrix(tc.down, ffn, used*hidden, 17)
			wantAct := make([]float32, used*ffn)
			for slot, expert := range ids {
				for i := range ffn {
					base := (int(expert)*ffn + i) * hidden
					g := hostDot(norm, gate[base:][:hidden])
					u := hostDot(norm, up[base:][:hidden])
					wantAct[slot*ffn+i] = g * u / (1 + float32(math.Exp(-float64(g))))
				}
			}
			actBuf := testBuffer(t, dev, used*ffn*4)
			outBuf := testBuffer(t, dev, used*hidden*4)
			p, err := dev.NewPlan()
			mustHIP(t, err)
			defer p.Close()
			mustHIP(t, p.AddMoEGateUpSelected(normBuf, idsBuf, gateBuf, upBuf, actBuf,
				hidden, ffn, 1, used, used, tc.gate))
			mustHIP(t, p.AddMoEDownSelected(actBuf, idsBuf, downBuf, outBuf,
				ffn, hidden, 1, used, used, tc.down))
			mustHIP(t, p.Execute(stream, 0, 0, true, nil))
			mustHIP(t, stream.Synchronize())
			checkHIPFloats(t, dev, actBuf, wantAct, 1e-5)
			downRef := func(acts []float32) []float32 {
				out := make([]float32, used*hidden)
				for slot, expert := range ids {
					x := acts[slot*ffn:][:ffn]
					for i := range hidden {
						base := (int(expert)*hidden + i) * ffn
						out[slot*hidden+i] = hostDot(x, down[base:][:ffn])
					}
				}
				return out
			}
			checkHIPFloats(t, dev, outBuf, downRef(wantAct), 1e-5)

			// One assignment per expert with reversed slots distinguishes expert
			// addressing from activation and output addressing at every tile size.
			ones := make([]int32, used)
			assignmentRows := make([]int32, used*used)
			assignmentSlots := make([]int32, used*used)
			for expert := range used {
				ones[expert] = 1
				assignmentSlots[expert*used] = ids[expert]
			}
			counts := testInts(t, dev, ones)
			rowIDs := testInts(t, dev, assignmentRows)
			slotIDs := testInts(t, dev, assignmentSlots)
			normQ := testBuffer(t, dev, hidden)
			normDS := testBuffer(t, dev, hidden/32*8)
			actQ := testBuffer(t, dev, used*ffn)
			actDS := testBuffer(t, dev, used*(ffn/32)*8)
			gateOut := testBuffer(t, dev, used*ffn*4)
			upOut := testBuffer(t, dev, used*ffn*4)
			qNorm := hostQ8(norm)
			qAct := hostQ8(wantAct)
			// The down test uses a fixed activation so gate/up differences
			// cannot alter its Q8_1 digits.
			mustHIP(t, dev.UploadFloats(actBuf, wantAct))
			wantGate := make([]float32, used*ffn)
			wantUp := make([]float32, used*ffn)
			for slot, expert := range ids {
				for i := range ffn {
					base := (int(expert)*ffn + i) * hidden
					wantGate[slot*ffn+i] = hostDot(qNorm, gate[base:][:hidden])
					wantUp[slot*ffn+i] = hostDot(qNorm, up[base:][:hidden])
				}
			}
			wantDown := downRef(qAct)
			for _, tile := range []int64{16, 32, 64, 128} {
				t.Logf("MMQ assignment tile %d", tile)
				poisonHIP(t, dev, gateOut, used*ffn)
				poisonHIP(t, dev, upOut, used*ffn)
				poisonHIP(t, dev, outBuf, used*hidden)
				p, err := dev.NewPlan()
				mustHIP(t, err)
				t.Cleanup(func() { mustHIP(t, p.Close()) })
				mustHIP(t, p.AddQuantizeQ8_1At(normBuf, 0, normQ, normDS, hidden, 1))
				mustHIP(t, p.AddQuantizeQ8_1At(actBuf, 0, actQ, actDS, ffn, used))
				directAll := route.SelectMoEMMQDirectAll(tc.gate, tile, 1, hidden, ffn)
				mustHIP(t, p.AddMoEGateUpMMQ(normQ, normDS, gateBuf, upBuf, counts, rowIDs, slotIDs,
					gateOut, upOut, hidden, ffn, 1, used, used, tile, tc.gate, directAll))
				mustHIP(t, p.AddMoEDownMMQ(actQ, actDS, downBuf, counts, rowIDs, slotIDs,
					outBuf, ffn, hidden, 1, used, used, tile, tc.down))
				mustHIP(t, p.Execute(stream, 0, 0, true, nil))
				mustHIP(t, stream.Synchronize())
				checkHIPFloats(t, dev, gateOut, wantGate, 1e-5)
				checkHIPFloats(t, dev, upOut, wantUp, 1e-5)
				checkHIPFloats(t, dev, outBuf, wantDown, 1e-5)
			}
		})
	}
}

func hostQ8(values []float32) []float32 {
	result := make([]float32, len(values))
	for i := 0; i < len(values); i += 32 {
		block := values[i : i+32]
		var peak float32
		for _, value := range block {
			peak = max(peak, value, -value)
		}
		if peak != 0 {
			scale := peak / 127
			inverse := 127 / peak
			for j, value := range block {
				result[i+j] = scale * float32(math.RoundToEven(float64(value*inverse)))
			}
		}
	}
	return result
}

func TestGroupedMoEUnalignedK(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const hidden, ffn, rows = 9, 11, 2
	const experts, used = 1, 1
	makeValues := func(size, salt int) []float32 {
		values := make([]float32, size)
		for i := range values {
			values[i] = float32((i*7+salt)%17-8) / 16
		}
		return values
	}
	norm, act := makeValues(rows*hidden, 0), makeValues(rows*ffn, 1)
	gate, up, down := makeValues(ffn*hidden, 2), makeValues(ffn*hidden, 3), makeValues(hidden*ffn, 4)
	weights := testBuffer(t, dev, rows*4)
	weightsBinned := testBuffer(t, dev, rows*4)
	ids := testBuffer(t, dev, rows*4)
	counts := testBuffer(t, dev, experts*4)
	offsets := testBuffer(t, dev, experts*4)
	assignRows := testBuffer(t, dev, rows*4)
	assignSlots := testBuffer(t, dev, rows*4)
	gateOut := testBuffer(t, dev, rows*ffn*4)
	upOut := testBuffer(t, dev, rows*ffn*4)
	downOut := testBuffer(t, dev, rows*hidden*4)
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer p.Close()
	mustHIP(t, p.AddMoERouteCompact(testFloats(t, dev, []float32{1, 2}), ids, weights,
		counts, assignRows, assignSlots, weightsBinned, offsets, rows, experts, used))
	mustHIP(t, p.AddMoEGateUpGroupedCompact(testFloats(t, dev, norm), testFloats(t, dev, gate),
		testFloats(t, dev, up), counts, assignRows, assignSlots, gateOut, upOut, offsets,
		hidden, ffn, rows, experts, used, tensor.F32))
	mustHIP(t, p.AddMoEDownGroupedCompact(testFloats(t, dev, act), testFloats(t, dev, down),
		counts, assignRows, assignSlots, downOut, offsets, ffn, hidden, rows, experts, used, tensor.F32))
	mustHIP(t, p.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	for _, tc := range []struct {
		in, w []float32
		out   *Buffer
		k, n  int
	}{
		{norm, gate, gateOut, hidden, ffn},
		{norm, up, upOut, hidden, ffn},
		{act, down, downOut, ffn, hidden},
	} {
		ref := make([]float32, rows*tc.n)
		for r := range rows {
			for n := range tc.n {
				ref[r*tc.n+n] = hostDot(tc.in[r*tc.k:][:tc.k], tc.w[n*tc.k:][:tc.k])
			}
		}
		checkHIPFloats(t, dev, tc.out, ref, 1e-6)
	}
}
