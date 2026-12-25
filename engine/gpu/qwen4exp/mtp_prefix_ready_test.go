//go:build hip && linux

package qwen4exp

import (
	"encoding/binary"
	"math"
	"testing"
)

func referenceMTPPrefixSnapshotReady(state []byte) bool {
	parsed, ok := decodeQwen4MTPPrefixSnapshot(state)
	if !ok {
		return false
	}
	return len(parsed.yq4s) >= 4 && string(parsed.yq4s[:4]) == "YQ4S" &&
		parsed.mtpPos >= 0 && parsed.lastToken >= 0
}

func TestMTPPrefixSnapshotReadyCheapHeaderCheck(t *testing.T) {
	yq4s := make([]byte, 64)
	copy(yq4s, "YQ4S")
	pending := make([]float32, 16)
	target := make([]float32, 16)
	data, err := encodeQwen4MTPPrefixSnapshot(yq4s, 12, 42, pending, target)
	if err != nil {
		t.Fatal(err)
	}
	if !MTPPrefixSnapshotReady(data) || !referenceMTPPrefixSnapshotReady(data) {
		t.Fatal("valid snapshot not reported ready")
	}
	if got := testing.AllocsPerRun(1000, func() {
		_ = MTPPrefixSnapshotReady(data)
	}); got != 0 {
		t.Fatalf("MTPPrefixSnapshotReady allocated %.2f times per call, want 0 (header-only check)", got)
	}

	// Every truncation must agree with the reference full decoder check.
	for n := 0; n < len(data); n++ {
		if got, want := MTPPrefixSnapshotReady(data[:n]), referenceMTPPrefixSnapshotReady(data[:n]); got != want {
			t.Fatalf("truncation at %d: cheap=%v reference=%v", n, got, want)
		}
	}
	// Header field corruptions must agree.
	mutate := func(fn func([]byte)) []byte {
		cp := append([]byte(nil), data...)
		fn(cp)
		return cp
	}
	cases := [][]byte{
		mutate(func(b []byte) { b[0] = 'X' }),                                            // magic
		mutate(func(b []byte) { binary.LittleEndian.PutUint32(b[4:], 2) }),               // version
		mutate(func(b []byte) { binary.LittleEndian.PutUint64(b[8:], 0) }),               // zero yq4sLen
		mutate(func(b []byte) { binary.LittleEndian.PutUint64(b[8:], math.MaxUint64) }),  // huge yq4sLen
		mutate(func(b []byte) { b[32] = 'X' }),                                           // embedded YQ4S magic broken
		mutate(func(b []byte) { binary.LittleEndian.PutUint64(b[16:], math.MaxUint64) }), // mtpPos overflow
		mutate(func(b []byte) { binary.LittleEndian.PutUint32(b[24:], math.MaxUint32) }), // lastToken negative int32
	}
	for i, c := range cases {
		if got, want := MTPPrefixSnapshotReady(c), referenceMTPPrefixSnapshotReady(c); got != want {
			t.Fatalf("corruption case %d: cheap=%v reference=%v", i, got, want)
		}
		if MTPPrefixSnapshotReady(c) {
			t.Fatalf("corruption case %d reported MTP-ready", i)
		}
	}
}
