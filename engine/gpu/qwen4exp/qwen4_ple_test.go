//go:build hip && linux

package qwen4exp

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"strings"
	"testing"

	modelqwen4exp "github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

func newQwen4PLEGatherFixture(history int) *Qwen4Session {
	const headsPerNGram, headRows, rowBytes = 4, 29, 90
	heads := history * headsPerNGram
	config := modelqwen4exp.PLEConfig{
		NGramSize: int64(history + 1), HeadsPerNGram: headsPerNGram,
		HeadCount: int64(heads), EOSTokenID: 41,
		HeadOffsets: make([]uint64, heads), HeadVocabSizes: make([]uint64, heads),
		LayerMultipliers: make([]uint64, history+1),
	}
	random := rand.New(rand.NewSource(int64(history)))
	for i := range config.LayerMultipliers {
		config.LayerMultipliers[i] = random.Uint64() | 1
	}
	for i := range heads {
		config.HeadOffsets[i], config.HeadVocabSizes[i] = uint64(i)*headRows, headRows
	}
	rows := heads * headRows
	data := make([]byte, rows*rowBytes)
	random.Read(data)
	prev := make([]int32, history)
	for i := range prev {
		prev[i] = -1
	}
	return &Qwen4Session{
		model: &Qwen4Model{
			config: &modelqwen4exp.Config{PLE: config}, pleRowBytes: rowBytes,
			pleTable: tensor.Matrix{Rows: int64(rows), Data: data},
		},
		plePrev: prev, pleRowIDs: make([]uint64, heads),
	}
}

func TestQwen4PLEGatherMatchesSingleRows(t *testing.T) {
	for _, history := range []int{1, 2, 26} {
		t.Run(fmt.Sprint(history), func(t *testing.T) {
			session := newQwen4PLEGatherFixture(history)
			t.Cleanup(session.model.closePLEPool)
			rowSize := len(session.pleRowIDs) * int(session.model.pleRowBytes)
			random := rand.New(rand.NewSource(int64(history * 11)))
			var scratch *int32
			for _, n := range []int{2, 127, 128, 129, 512, 209, 1, 128} {
				tokens := make([]int32, n)
				for i := range tokens {
					tokens[i] = random.Int31n(5003)
				}
				for segment := 1; n >= 128 && segment < 8; segment++ {
					tokens[segment*n/8-1] = 41
					if segment%2 == 0 {
						tokens[segment*n/8] = 41
					}
				}
				tokens[n-1] = 41
				initial := slices.Clone(session.plePrev)
				wantPrev := slices.Clone(initial)
				want := make([]byte, n*rowSize)
				for i, token := range tokens {
					if err := session.packPLE(want[i*rowSize:(i+1)*rowSize], token, wantPrev); err != nil {
						t.Fatal(err)
					}
					copy(wantPrev, wantPrev[1:])
					wantPrev[len(wantPrev)-1] = token
				}

				got := make([]byte, len(want))
				prev, err := session.gatherPLEBatch(got, tokens, rowSize, nil)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got, want) || !slices.Equal(prev, wantPrev) {
					t.Fatalf("%d rows have different packed bytes or final history", n)
				}
				if !slices.Equal(session.plePrev, initial) {
					t.Fatalf("%d rows wrote to the committed history", n)
				}
				if n >= 128 {
					if scratch == nil {
						scratch = &prev[0]
					} else if scratch != &prev[0] {
						t.Fatal("parallel gather replaced its reusable history")
					}
				} else if scratch == nil && session.pleGatherScratch != nil {
					t.Fatal("a short gather initialized parallel scratch")
				}
				copy(session.plePrev, prev)
			}
		})
	}
}

func TestQwen4PLEGatherWaitsAfterError(t *testing.T) {
	const stride = 6
	model := &Qwen4Model{
		config: &modelqwen4exp.Config{PLE: modelqwen4exp.PLEConfig{
			NGramSize: 2, HeadCount: 1, HeadsPerNGram: 1, EOSTokenID: 0,
			LayerMultipliers: []uint64{1, 1}, HeadOffsets: []uint64{0}, HeadVocabSizes: []uint64{4096},
		}},
		pleTable:    tensor.Matrix{Rows: 300, Data: bytes.Repeat([]byte{91}, 300*stride)},
		pleRowBytes: stride,
	}
	t.Cleanup(model.closePLEPool)
	session := &Qwen4Session{model: model, plePrev: []int32{-1}, pleRowIDs: []uint64{0}}
	tokens := make([]int32, 128)
	tokens[0] = 999
	staging := make([]byte, len(tokens)*stride)
	prev, err := session.gatherPLEBatch(staging, tokens, stride, nil)
	if err == nil || err.Error() != "gpu: PLE head 0 row 999 is out of range" || prev != nil {
		t.Fatalf("previous=%v error=%v, want first segment's error", prev, err)
	}
	if want := bytes.Repeat([]byte{91}, (128-16)*stride); !bytes.Equal(staging[16*stride:], want) {
		t.Fatal("another segment failed to finish writing before the error was returned")
	}
	if !slices.Equal(session.plePrev, []int32{-1}) {
		t.Fatal("failed gather changed committed history")
	}
	tokens[0] = 0
	if _, err := session.gatherPLEBatch(staging, tokens, stride, nil); err != nil {
		t.Fatalf("retry returned a previous worker's error: %v", err)
	}
}

func TestQwen4PLEGatherRecoversWorkerPanic(t *testing.T) {
	session := newQwen4PLEGatherFixture(2)
	t.Cleanup(session.model.closePLEPool)
	rowSize := len(session.pleRowIDs) * int(session.model.pleRowBytes)
	tokens := make([]int32, 128)
	staging := make([]byte, len(tokens)*rowSize)
	config := session.model.config
	session.model.config = nil // packPLERows panics on the nil PLE config
	if _, err := session.gatherPLEBatch(staging, tokens, rowSize, nil); err == nil ||
		!strings.Contains(err.Error(), "PLE gather panic") {
		t.Fatalf("panic error = %v, want recovered PLE gather panic", err)
	}
	session.model.config = config
	if _, err := session.gatherPLEBatch(staging, tokens, rowSize, nil); err != nil {
		t.Fatalf("pool did not survive worker panic: %v", err)
	}
}

func TestQwen4PLEReadAdviceIsLazy(t *testing.T) {
	session := newQwen4PLEGatherFixture(2)
	t.Cleanup(session.model.closePLEPool)
	// An unmapped tensor makes accidental early advice observable.
	session.model.pleReadAdvice = func() error { return errors.New("unmapped test advice") }
	rowSize := len(session.pleRowIDs) * int(session.model.pleRowBytes)
	if err := session.packPLE(make([]byte, rowSize), 1, session.plePrev); err != nil {
		t.Fatal(err)
	}
	dst := make([]byte, 128*rowSize)
	tokens := make([]int32, 128)
	if _, err := session.gatherPLEBatch(dst[:127*rowSize], tokens[:127], rowSize, nil); err != nil {
		t.Fatalf("short gather applied random-read advice: %v", err)
	}
	if _, err := session.gatherPLEBatch(dst, tokens, rowSize, nil); err == nil {
		t.Fatal("large gather did not propagate the advice error")
	}
	if session.model.pleReadAdvice == nil {
		t.Fatal("failed advice was marked complete")
	}
}
