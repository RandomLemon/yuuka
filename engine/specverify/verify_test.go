package specverify

import (
	"errors"
	"slices"
	"testing"
)

func TestAcceptTable(t *testing.T) {
	cases := []struct {
		name       string
		drafts     []int32
		want       []int32
		accepted   int
		correction int32
	}{
		{name: "empty draft", drafts: nil, want: nil, accepted: 0, correction: -1},
		{name: "single accepted", drafts: []int32{7}, want: []int32{7}, accepted: 1, correction: -1},
		{name: "single rejected", drafts: []int32{7}, want: []int32{9}, accepted: 0, correction: 9},
		{name: "all accepted", drafts: []int32{1, 2, 3}, want: []int32{1, 2, 3}, accepted: 3, correction: -1},
		{name: "rejected at 0", drafts: []int32{9, 2, 3}, want: []int32{1, 2, 3}, accepted: 0, correction: 1},
		{name: "rejected at k", drafts: []int32{1, 2, 9, 4}, want: []int32{1, 2, 3, 4}, accepted: 2, correction: 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			accepted, correction := Accept(tc.drafts, func(i int) int32 {
				if i < len(tc.want) {
					return tc.want[i]
				}
				return -1
			})
			if accepted != tc.accepted || correction != tc.correction {
				t.Fatalf("Accept = (%d, %d), want (%d, %d)", accepted, correction, tc.accepted, tc.correction)
			}
		})
	}
}

func TestVerifyDriverPaths(t *testing.T) {
	cases := []struct {
		name         string
		drafts       []int32
		candidates   []int32
		anchor       int32
		wantEmitted  []int32
		wantAccepted int
		wantCorrect  int32
		wantNext     int32
		wantRollback bool
		wantReplay   []int32
	}{
		{
			name:         "all accepted",
			drafts:       []int32{1, 2, 3},
			candidates:   []int32{2, 3, 4},
			anchor:       1,
			wantEmitted:  []int32{1, 2, 3},
			wantAccepted: 3,
			wantCorrect:  -1,
			wantNext:     4,
		},
		{
			name:         "rejected at 0",
			drafts:       []int32{9, 2},
			candidates:   []int32{2, 3},
			anchor:       1,
			wantEmitted:  []int32{1},
			wantAccepted: 0,
			wantCorrect:  1,
			wantRollback: true,
			wantReplay:   []int32{1},
			wantNext:     5,
		},
		{
			name:         "rejected at k",
			drafts:       []int32{1, 2, 9},
			candidates:   []int32{2, 3, 4},
			anchor:       1,
			wantEmitted:  []int32{1, 2, 3},
			wantAccepted: 2,
			wantCorrect:  3,
			wantRollback: true,
			wantReplay:   []int32{1, 2, 3},
			wantNext:     5,
		},
		{
			name:         "single accepted",
			drafts:       []int32{1},
			candidates:   []int32{2},
			anchor:       1,
			wantEmitted:  []int32{1},
			wantAccepted: 1,
			wantCorrect:  -1,
			wantNext:     2,
		},
		{
			name:         "single rejected",
			drafts:       []int32{9},
			candidates:   []int32{2},
			anchor:       1,
			wantEmitted:  []int32{1},
			wantAccepted: 0,
			wantCorrect:  1,
			wantRollback: true,
			wantReplay:   []int32{1},
			wantNext:     5,
		},
		{
			name:         "empty draft",
			drafts:       nil,
			candidates:   nil,
			anchor:       7,
			wantEmitted:  nil,
			wantAccepted: 0,
			wantCorrect:  -1,
			wantNext:     7,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rolledBack := false
			var replayed []int32
			var replayNext int32
			// Recompute the expected all-accepted values from the input unless
			// the table supplies explicit rejection expectations.
			if tc.wantRollback {
				replayNext = tc.wantNext
			}
			result, err := Verify(tc.drafts, tc.candidates, tc.anchor,
				func() error { rolledBack = true; return nil },
				func(tokens []int32) (int32, error) {
					replayed = append([]int32(nil), tokens...)
					return replayNext, nil
				})
			if err != nil {
				t.Fatal(err)
			}
			if rolledBack != tc.wantRollback {
				t.Fatalf("rollback called = %v, want %v", rolledBack, tc.wantRollback)
			}
			if !slices.Equal(replayed, tc.wantReplay) {
				t.Fatalf("replayed = %v, want %v", replayed, tc.wantReplay)
			}
			if !slices.Equal(result.Emitted, tc.wantEmitted) ||
				result.Accepted != tc.wantAccepted || result.Correction != tc.wantCorrect ||
				result.Next != tc.wantNext {
				t.Fatalf("result = %+v, want emitted=%v accepted=%d correction=%d next=%d",
					result, tc.wantEmitted, tc.wantAccepted, tc.wantCorrect, tc.wantNext)
			}
		})
	}
}

func TestVerifyErrorsPropagate(t *testing.T) {
	drafts := []int32{9}
	candidates := []int32{1, 2}
	rollbackErr := errors.New("rollback failed")
	if _, err := Verify(drafts, candidates, 1,
		func() error { return rollbackErr },
		func([]int32) (int32, error) { t.Fatal("replay ran after rollback error"); return 0, nil }); !errors.Is(err, rollbackErr) {
		t.Fatalf("rollback error = %v, want wrapping %v", err, rollbackErr)
	}
	replayErr := errors.New("replay failed")
	if _, err := Verify(drafts, candidates, 1,
		func() error { return nil },
		func([]int32) (int32, error) { return 0, replayErr }); !errors.Is(err, replayErr) {
		t.Fatalf("replay error = %v, want wrapping %v", err, replayErr)
	}
	if _, err := Verify([]int32{1, 2}, []int32{1}, 1, nil, nil); err == nil {
		t.Fatal("short candidate slice was accepted")
	}
}
