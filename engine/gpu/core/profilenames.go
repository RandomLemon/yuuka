//go:build hip && linux

package core

import "strings"

// ProfileLeafName removes a bracket suffix and the per-layer "blk.N." prefix
// from a profile name, so every layer's copy of one projection aggregates into
// one row. The bracket suffix is removed first, so a name that carries both
// keeps its layer prefix. Both architectures' profiling code reads it from here
// instead of keeping a copy.
func ProfileLeafName(name string) string {
	if bracket := strings.IndexByte(name, '['); bracket >= 0 {
		return name[:bracket]
	}
	if !strings.HasPrefix(name, "blk.") {
		return name
	}
	if dot := strings.Index(name[len("blk."):], "."); dot >= 0 {
		return name[len("blk.")+dot+1:]
	}
	return name
}
