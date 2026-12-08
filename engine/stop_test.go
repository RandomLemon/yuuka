package engine

import "testing"

func TestStopSet(t *testing.T) {
	stops := StopSet([]int32{7, 9, 7}, 3, false)
	for _, id := range []int32{7, 9, 3} {
		if _, ok := stops[id]; !ok {
			t.Fatalf("token %d missing from %v", id, stops)
		}
	}
	if len(stops) != 3 {
		t.Fatalf("stop set %v has %d entries, want 3", stops, len(stops))
	}
}

func TestStopSetIgnoresEOS(t *testing.T) {
	stops := StopSet([]int32{7}, 3, true)
	if _, ok := stops[3]; ok {
		t.Fatalf("EOS included with ignoreEOS: %v", stops)
	}
	if _, ok := stops[7]; !ok {
		t.Fatalf("explicit stop missing: %v", stops)
	}
}

func TestStopSetNoEOS(t *testing.T) {
	stops := StopSet(nil, -1, false)
	if len(stops) != 0 {
		t.Fatalf("stop set %v, want empty", stops)
	}
}
