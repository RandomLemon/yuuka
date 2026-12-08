// Package stream reassembles text from token pieces that may split a UTF-8
// sequence across pieces.
package stream

import (
	"strings"
	"unicode/utf8"
)

// Decoder emits only complete UTF-8 sequences. Byte-level BPE can split a
// multi-byte rune across tokens, so Feed returns the text that became valid.
// The decoder also accumulates every emitted byte for callers that need the
// whole text rather than deltas. It is not safe for concurrent use.
type Decoder struct {
	pending []byte
	text    strings.Builder
}

// Feed appends one token piece and returns the complete UTF-8 sequences that
// became available. An incomplete trailing sequence is retained for the next
// call. Invalid complete bytes are replaced with U+FFFD rather than leaked.
func (d *Decoder) Feed(piece string) string {
	d.pending = append(d.pending, piece...)
	var out strings.Builder
	for len(d.pending) > 0 {
		r, width := utf8.DecodeRune(d.pending)
		if r == utf8.RuneError && width == 1 {
			if !utf8.FullRune(d.pending) {
				break
			}
			// Invalid complete byte: replace it rather than leaking bad UTF-8.
			d.pending = d.pending[1:]
			out.WriteRune(utf8.RuneError)
			continue
		}
		out.Write(d.pending[:width])
		d.pending = d.pending[width:]
	}
	delta := out.String()
	d.text.WriteString(delta)
	return delta
}

// Flush returns the remaining bytes as valid UTF-8, replacing an incomplete
// trailing sequence, and clears the pending buffer.
func (d *Decoder) Flush() string {
	if len(d.pending) == 0 {
		return ""
	}
	delta := strings.ToValidUTF8(string(d.pending), "\uFFFD")
	d.pending = nil
	d.text.WriteString(delta)
	return delta
}

// Text returns the complete text emitted by the decoder so far.
func (d *Decoder) Text() string { return d.text.String() }
