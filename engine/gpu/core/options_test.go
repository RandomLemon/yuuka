//go:build hip && linux

package core

import "testing"

func TestSessionGraphModeTriStatePure(t *testing.T) {
	cases := []struct {
		modelGraph bool
		opts       SessionOptions
		want       bool
		wantErr    bool
	}{
		{true, SessionOptions{}, true, false},
		{false, SessionOptions{}, false, false},
		{true, SessionOptions{GraphMode: GraphModeForceOff}, false, false},
		{false, SessionOptions{GraphMode: GraphModeForceOn}, true, false},
		{false, SessionOptions{GraphMode: GraphModeInherit, EnableGraph: true}, true, false},
		{true, SessionOptions{GraphMode: GraphMode(99)}, false, true},
	}
	for i, tc := range cases {
		got, err := ResolveSessionGraphMode(tc.modelGraph, tc.opts)
		if (err != nil) != tc.wantErr || got != tc.want {
			t.Fatalf("case %d: got (%v, %v), want (%v, wantErr=%v)", i, got, err, tc.want, tc.wantErr)
		}
	}
}
