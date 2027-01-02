package tensorname

import "testing"

func TestLayerNames(t *testing.T) {
	if got := LayerPrefix(3); got != "blk.3." {
		t.Fatalf("LayerPrefix(3) = %q", got)
	}
	if got := Layer(3, AttnQ); got != "blk.3.attn_q.weight" {
		t.Fatalf("Layer(3, AttnQ) = %q", got)
	}
	if OutputHCPrefix+DownWeight != "output_hc_down.weight" {
		t.Fatalf("output HC prefix mismatch")
	}
	if Layer(3, HCAttnPrefix)+NormWeight != "blk.3.hc_attn_norm.weight" {
		t.Fatalf("layer HC name mismatch")
	}
}
