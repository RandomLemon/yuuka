//go:build hip && linux

package route

// PackedHCDownCapability is one packed BF16 hyper-connection down cell the
// native kernels implement. It is the single Go-side capability declaration
// shared by the qwen4exp planner: a model whose hidden width, stream count, or
// low rank is outside the table fails planning explicitly instead of emitting a
// plan the native validator rejects.
type PackedHCDownCapability struct {
	// Hidden is the per-stream hidden width.
	Hidden int64
	// Streams is the number of residual streams.
	Streams int64
	// LowRank is the packed down output width.
	LowRank int64
	// PackedInputRows is the row count whose norm producer fuses the packed
	// BF16 activation layout into the down projection.
	PackedInputRows int64
}

var packedHCDownCapabilities = []PackedHCDownCapability{
	{Hidden: 2560, Streams: 4, LowRank: 320, PackedInputRows: 512},
}

// PackedHCDownCapabilities returns a copy of the supported packed HC cells.
func PackedHCDownCapabilities() []PackedHCDownCapability {
	return append([]PackedHCDownCapability(nil), packedHCDownCapabilities...)
}

// PackedHCDownSupported reports whether hidden, streams, and lowRank identify a
// supported packed HC down cell and returns that cell's capability record.
func PackedHCDownSupported(hidden, streams, lowRank int64) (PackedHCDownCapability, bool) {
	for _, cap := range packedHCDownCapabilities {
		if cap.Hidden == hidden && cap.Streams == streams && cap.LowRank == lowRank {
			return cap, true
		}
	}
	return PackedHCDownCapability{}, false
}

// PackedHCDownShapeSupported reports whether a packed down GEMM with width
// nIn = hidden*streams and output nOut is a supported capability cell.
func PackedHCDownShapeSupported(nIn, nOut int64) bool {
	for _, cap := range packedHCDownCapabilities {
		if cap.Hidden*cap.Streams == nIn && cap.LowRank == nOut {
			return true
		}
	}
	return false
}
