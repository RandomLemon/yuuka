//go:build hip && linux

package route

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestSelectMoEPrefillPathExplicitTile(t *testing.T) {
	// tileJ=0 preserves the measured backend table for legacy callers.
	defPath, defTile := SelectMoEPrefillPath(tensor.Q4_K, 128, 4, 64, 256, 128, false)
	if defPath != MoEPrefillMMQ || defTile != 16 {
		t.Fatalf("default table at 128 rows = (%v,%d), want (MMQ,16)", defPath, defTile)
	}
	// Explicit planner tile is honored directly without post-return override.
	p, tile := SelectMoEPrefillPathTile(tensor.Q4_K, 128, 4, 64, 256, 128, false, 64)
	if p != MoEPrefillMMQ || tile != 64 {
		t.Fatalf("explicit tile=64 returned (%v,%d)", p, tile)
	}
	p, tile = SelectMoEPrefillPathTile(tensor.Q4_K, 128, 4, 64, 256, 128, false, 0)
	if p != defPath || tile != defTile {
		t.Fatalf("explicit tile=0 did not fall back to measured table: (%v,%d)", p, tile)
	}
	fp, ftile, err := SelectMoEPrefillPathForcedTile(MoEPrefillRouteMMQ, tensor.Q4_K, 128, 4, 64, 256, 128, 64)
	if err != nil || fp != MoEPrefillMMQ || ftile != 64 {
		t.Fatalf("ForcedTile MMQ = (%v,%d,%v)", fp, ftile, err)
	}
	qp, qtile, err := SelectMoEPrefillPathForcedTile(MoEPrefillRouteQ8, tensor.IQ2XXS, 128, 4, 64, 256, 256, 64)
	if err != nil || qp != MoEPrefillQ8 || qtile != 0 {
		t.Fatalf("ForcedTile Q8 should ignore tileJ: (%v,%d,%v)", qp, qtile, err)
	}
}
