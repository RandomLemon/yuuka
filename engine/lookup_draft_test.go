package engine

import (
	"reflect"
	"testing"
)

func TestLookupDraft(t *testing.T) {
	history := []int32{1, 2, 3, 4, 1, 2, 3}
	draft := lookupDraft(history, 4, 2)
	if want := []int32{4, 1, 2, 3}; !reflect.DeepEqual(draft, want) {
		t.Fatalf("draft %v, want %v", draft, want)
	}
	if got := lookupDraft([]int32{1, 2, 3}, 4, 2); got != nil {
		t.Fatalf("draft without an earlier match = %v", got)
	}
	if got := lookupDraft([]int32{5, 5, 5, 5}, 3, 2); !reflect.DeepEqual(got, []int32{5}) {
		t.Fatalf("overlapping draft = %v", got)
	}
}
