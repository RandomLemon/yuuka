//go:build hip && linux

package core

import (
	"errors"
	"reflect"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// TestRunDecodeLockedContract pins the shared decode order: optional prepare,
// policy-gated capture, at most one replay, direct execution only for an
// unsubmitted token, and position/step commit only after completion.
func TestRunDecodeLockedContract(t *testing.T) {
	t.Run("replay commits without direct execution", func(t *testing.T) {
		base := &SessionBase{Pos: 4, Steps: 2}
		var order []string
		active := false
		times, err := RunDecodeLocked(base, DecodeRequest{Token: 9, Tail: true, Decode: true}, DecodeHooks{
			Prepare: func(req DecodeRequest) error {
				if req.Pos != 4 || req.Token != 9 {
					t.Fatalf("Prepare request = %+v, want pos 4 token 9", req)
				}
				order = append(order, "prepare")
				return nil
			},
			CanCapture: func(DecodeRequest) bool { return true },
			Capture: func(DecodeRequest) {
				order = append(order, "capture")
				active = true
			},
			CanReplay: func(DecodeRequest) bool { return active },
			Replay: func(DecodeRequest) (bool, error) {
				order = append(order, "replay")
				return true, nil
			},
			Execute: func(DecodeRequest) ([]hip.OpTime, error) {
				order = append(order, "execute")
				return nil, nil
			},
			Commit: func(req DecodeRequest, replayed bool) error {
				if !replayed || req.Pos != 4 {
					t.Fatalf("Commit replayed=%v pos=%d, want true/4", replayed, req.Pos)
				}
				order = append(order, "commit")
				return nil
			},
		})
		if err != nil || times != nil {
			t.Fatalf("RunDecodeLocked = %v, %v", times, err)
		}
		if got, want := order, []string{"prepare", "capture", "replay", "commit"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("call order = %v, want %v", got, want)
		}
		if base.Pos != 5 || base.Steps != 3 {
			t.Fatalf("position/steps = %d/%d, want 5/3", base.Pos, base.Steps)
		}
	})

	t.Run("launch fallback executes direct once", func(t *testing.T) {
		base := &SessionBase{Pos: 7, Steps: 1}
		executes := 0
		var committed bool
		_, err := RunDecodeLocked(base, DecodeRequest{Token: 3, Tail: true, Decode: true}, DecodeHooks{
			CanCapture: func(DecodeRequest) bool { return false },
			CanReplay:  func(DecodeRequest) bool { return true },
			Replay:     func(DecodeRequest) (bool, error) { return false, nil },
			Execute: func(req DecodeRequest) ([]hip.OpTime, error) {
				executes++
				if req.Pos != 7 {
					t.Fatalf("direct Execute pos = %d, want 7", req.Pos)
				}
				return []hip.OpTime{{Code: 42}}, nil
			},
			Commit: func(_ DecodeRequest, replayed bool) error {
				committed = !replayed
				return nil
			},
		})
		if err != nil || executes != 1 || !committed {
			t.Fatalf("fallback: err=%v executes=%d committed=%v", err, executes, committed)
		}
		if base.Pos != 8 || base.Steps != 2 {
			t.Fatalf("position/steps = %d/%d, want 8/2", base.Pos, base.Steps)
		}
	})

	t.Run("execution failure does not commit", func(t *testing.T) {
		base := &SessionBase{Pos: 2, Steps: 1}
		sentinel := errors.New("execute failed")
		committed := false
		_, err := RunDecodeLocked(base, DecodeRequest{Token: 1, Tail: true, Decode: true}, DecodeHooks{
			CanCapture: func(DecodeRequest) bool { return false },
			CanReplay:  func(DecodeRequest) bool { return false },
			Execute: func(DecodeRequest) ([]hip.OpTime, error) {
				return nil, sentinel
			},
			Commit: func(DecodeRequest, bool) error {
				committed = true
				return nil
			},
		})
		if !errors.Is(err, sentinel) {
			t.Fatalf("RunDecodeLocked error = %v, want sentinel", err)
		}
		if base.Pos != 2 || base.Steps != 1 || committed {
			t.Fatalf("failed step committed: pos=%d steps=%d committed=%v", base.Pos, base.Steps, committed)
		}
	})

	t.Run("replay error skips direct execution", func(t *testing.T) {
		base := &SessionBase{Pos: 2, Steps: 1}
		sentinel := errors.New("replay cleanup failed")
		executes := 0
		_, err := RunDecodeLocked(base, DecodeRequest{Token: 1, Tail: true, Decode: true}, DecodeHooks{
			CanCapture: func(DecodeRequest) bool { return false },
			CanReplay:  func(DecodeRequest) bool { return true },
			Replay:     func(DecodeRequest) (bool, error) { return false, sentinel },
			Execute: func(DecodeRequest) ([]hip.OpTime, error) {
				executes++
				return nil, nil
			},
		})
		if !errors.Is(err, sentinel) || executes != 0 {
			t.Fatalf("replay error: err=%v executes=%d", err, executes)
		}
		if base.Pos != 2 || base.Steps != 1 {
			t.Fatalf("failed replay changed position/steps = %d/%d", base.Pos, base.Steps)
		}
	})

	t.Run("profile step advances position only", func(t *testing.T) {
		base := &SessionBase{Pos: 6, Steps: 4}
		_, err := RunDecodeLocked(base, DecodeRequest{Token: 2, Tail: true, Profile: true}, DecodeHooks{
			Execute: func(req DecodeRequest) ([]hip.OpTime, error) {
				if !req.Tail || !req.Profile || req.Decode {
					t.Fatalf("profile request = %+v", req)
				}
				return []hip.OpTime{{Code: 1}}, nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if base.Pos != 7 || base.Steps != 4 {
			t.Fatalf("position/steps = %d/%d, want 7/4", base.Pos, base.Steps)
		}
	})
}

// TestRunPrefillContract pins the shared chunked prefill driver: slot
// alternation, lock release around pre-upload work, tail selection, position
// commit after wait, and final logits only for final calls.
func TestRunPrefillContract(t *testing.T) {
	type state struct{ slot int }
	base := &SessionBase{Pos: 10}
	locked := false
	lockEvents := 0
	var order []string
	var slots []int
	var chunks [][]int32
	var tails []bool
	committed := 0
	finishCalls := 0
	hooks := PrefillHooks[state]{
		Lock: func() {
			if locked {
				t.Fatal("double lock")
			}
			locked = true
			lockEvents++
		},
		Unlock: func() {
			if !locked {
				t.Fatal("unlock while unlocked")
			}
			locked = false
			lockEvents++
		},
		HoldLock: false,
		Base:     base,
		Validate: func() error {
			if locked {
				t.Fatal("Validate ran under lock")
			}
			order = append(order, "validate")
			return nil
		},
		Open: func() error {
			if !locked {
				t.Fatal("Open ran unlocked")
			}
			order = append(order, "open")
			return nil
		},
		Check: func() error {
			if !locked {
				t.Fatal("Check ran unlocked")
			}
			return nil
		},
		ChunkRows: func() int {
			if !locked {
				t.Fatal("ChunkRows ran unlocked")
			}
			return 2
		},
		Tail: func(rows, pos int) bool {
			if rows != 2 || pos < 10 {
				t.Fatalf("Tail args = rows %d pos %d", rows, pos)
			}
			return true
		},
		Prepare: func(chunk PrefillChunk[state]) (state, func() error, error) {
			if !locked {
				t.Fatal("Prepare ran unlocked")
			}
			order = append(order, "prepare")
			outside := func() error {
				if locked {
					t.Fatal("pre-upload hook ran under lock")
				}
				order = append(order, "outside")
				return nil
			}
			return state{slot: chunk.Slot}, outside, nil
		},
		Recheck: func(chunk PrefillChunk[state], outsideErr error) error {
			if !locked {
				t.Fatal("Recheck ran unlocked")
			}
			if outsideErr != nil {
				return outsideErr
			}
			order = append(order, "recheck")
			return nil
		},
		Submit: func(chunk PrefillChunk[state]) error {
			if !locked {
				t.Fatal("Submit ran unlocked")
			}
			if chunk.State.slot != chunk.Slot {
				t.Fatalf("state slot %d != chunk slot %d", chunk.State.slot, chunk.Slot)
			}
			slots = append(slots, chunk.Slot)
			chunks = append(chunks, append([]int32(nil), chunk.Tokens...))
			tails = append(tails, chunk.Tail)
			order = append(order, "submit")
			return nil
		},
		Wait: func(chunk PrefillChunk[state]) error {
			if !locked {
				t.Fatal("Wait ran unlocked")
			}
			order = append(order, "wait")
			return nil
		},
		Commit: func(chunk PrefillChunk[state]) error {
			if !locked {
				t.Fatal("Commit ran unlocked")
			}
			committed++
			order = append(order, "commit")
			return nil
		},
		Finish: func() ([]float32, error) {
			if !locked {
				t.Fatal("Finish ran unlocked")
			}
			finishCalls++
			order = append(order, "finish")
			return []float32{3, 4}, nil
		},
	}
	logits, err := RunPrefill([]int32{1, 2, 3, 4}, true, hooks)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(logits, []float32{3, 4}) {
		t.Fatalf("logits = %v", logits)
	}
	if locked {
		t.Fatal("driver returned with the model lock held")
	}
	if base.Pos != 14 {
		t.Fatalf("position = %d, want 14", base.Pos)
	}
	if committed != 2 || finishCalls != 1 {
		t.Fatalf("commit/finish calls = %d/%d, want 2/1", committed, finishCalls)
	}
	if !reflect.DeepEqual(slots, []int{0, 1}) {
		t.Fatalf("slots = %v, want [0 1]", slots)
	}
	if !reflect.DeepEqual(chunks, [][]int32{{1, 2}, {3, 4}}) {
		t.Fatalf("chunks = %v", chunks)
	}
	if !reflect.DeepEqual(tails, []bool{false, true}) {
		t.Fatalf("tails = %v, want [false true]", tails)
	}
	wantOrder := []string{
		"validate", "open",
		"prepare", "outside", "recheck", "submit", "wait", "commit",
		"prepare", "outside", "recheck", "submit", "wait", "commit",
		"finish",
	}
	if !reflect.DeepEqual(order, wantOrder) {
		t.Fatalf("order = %v, want %v", order, wantOrder)
	}
	if lockEvents%2 != 0 {
		t.Fatalf("unbalanced lock/unlock events: %d", lockEvents)
	}
}

// TestRunPrefillHooksAndErrors pins single-token handling, non-final return,
// pre-upload failure propagation, and hold-lock mode.
func TestRunPrefillHooksAndErrors(t *testing.T) {
	t.Run("single token hook and non-final", func(t *testing.T) {
		base := &SessionBase{Pos: 0}
		locked := false
		handledTokens := []int32{}
		hooks := PrefillHooks[struct{}]{
			Lock:      func() { locked = true },
			Unlock:    func() { locked = false },
			HoldLock:  true,
			Base:      base,
			ChunkRows: func() int { return 1 },
			SingleToken: func(token int32, last bool) (bool, error) {
				if !locked {
					t.Fatal("SingleToken ran unlocked")
				}
				handledTokens = append(handledTokens, token)
				base.Pos++
				return true, nil
			},
			Submit: func(PrefillChunk[struct{}]) error {
				t.Fatal("Submit called for handled single token")
				return nil
			},
			Wait: func(PrefillChunk[struct{}]) error { return nil },
		}
		logits, err := RunPrefill([]int32{5, 6}, false, hooks)
		if err != nil || logits != nil {
			t.Fatalf("RunPrefill = %v, %v", logits, err)
		}
		if !reflect.DeepEqual(handledTokens, []int32{5, 6}) || base.Pos != 2 || locked {
			t.Fatalf("tokens=%v pos=%d locked=%v", handledTokens, base.Pos, locked)
		}
	})

	t.Run("outside failure aborts before submit", func(t *testing.T) {
		base := &SessionBase{Pos: 3}
		locked := false
		sentinel := errors.New("outside failed")
		submits := 0
		hooks := PrefillHooks[struct{}]{
			Lock:      func() { locked = true },
			Unlock:    func() { locked = false },
			HoldLock:  false,
			Base:      base,
			ChunkRows: func() int { return 2 },
			Prepare: func(PrefillChunk[struct{}]) (struct{}, func() error, error) {
				return struct{}{}, func() error {
					if locked {
						t.Fatal("outside ran under lock")
					}
					return sentinel
				}, nil
			},
			Recheck: func(_ PrefillChunk[struct{}], err error) error { return err },
			Submit: func(PrefillChunk[struct{}]) error {
				submits++
				return nil
			},
			Wait: func(PrefillChunk[struct{}]) error { return nil },
		}
		_, err := RunPrefill([]int32{1, 2}, true, hooks)
		if !errors.Is(err, sentinel) {
			t.Fatalf("RunPrefill error = %v, want sentinel", err)
		}
		if submits != 0 || base.Pos != 3 || locked {
			t.Fatalf("submits=%d pos=%d locked=%v", submits, base.Pos, locked)
		}
	})

	t.Run("hold lock spans chunks", func(t *testing.T) {
		base := &SessionBase{Pos: 0}
		locked := false
		locks, unlocks := 0, 0
		hooks := PrefillHooks[struct{}]{
			Lock: func() {
				if locked {
					t.Fatal("double lock")
				}
				locked = true
				locks++
			},
			Unlock: func() {
				if !locked {
					t.Fatal("unlock while unlocked")
				}
				locked = false
				unlocks++
			},
			HoldLock:  true,
			Base:      base,
			ChunkRows: func() int { return 1 },
			Submit: func(PrefillChunk[struct{}]) error {
				if !locked {
					t.Fatal("Submit ran unlocked")
				}
				return nil
			},
			Wait: func(PrefillChunk[struct{}]) error {
				if !locked {
					t.Fatal("Wait ran unlocked")
				}
				return nil
			},
		}
		if _, err := RunPrefill([]int32{1, 2, 3}, false, hooks); err != nil {
			t.Fatal(err)
		}
		if locks != 1 || unlocks != 1 || locked || base.Pos != 3 {
			t.Fatalf("locks=%d unlocks=%d locked=%v pos=%d", locks, unlocks, locked, base.Pos)
		}
	})
}
