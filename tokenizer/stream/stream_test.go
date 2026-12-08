package stream

import "testing"

func TestDecoderSplitsUTF8PerByte(t *testing.T) {
	text := "你好🙂"
	var d Decoder
	var got string
	for _, b := range []byte(text) {
		got += d.Feed(string([]byte{b}))
	}
	got += d.Flush()
	if got != text {
		t.Fatalf("streamed %q, want %q", got, text)
	}
	if d.Text() != text {
		t.Fatalf("accumulated %q, want %q", d.Text(), text)
	}
}

func TestDecoderKeepsSplitRuneTogether(t *testing.T) {
	var d Decoder
	if got := d.Feed("\xe4\xb8"); got != "" {
		t.Fatalf("partial rune emitted %q", got)
	}
	if got := d.Feed("\xad"); got != "\u4e2d" {
		t.Fatalf("rune = %q", got)
	}
	if got := d.Text(); got != "\u4e2d" {
		t.Fatalf("text = %q", got)
	}
}

func TestDecoderReplacesInvalidByte(t *testing.T) {
	var d Decoder
	got := d.Feed("a\xffb")
	if got != "a\uFFFDb" {
		t.Fatalf("invalid byte feed = %q", got)
	}
	if d.Text() != got {
		t.Fatalf("text %q, want %q", d.Text(), got)
	}
}

func TestDecoderFlushIncompleteSequence(t *testing.T) {
	var d Decoder
	if got := d.Feed("ok\xe4\xb8"); got != "ok" {
		t.Fatalf("complete prefix = %q", got)
	}
	if got := d.Flush(); got != "\uFFFD" {
		t.Fatalf("flush = %q", got)
	}
	if got := d.Text(); got != "ok\uFFFD" {
		t.Fatalf("text = %q", got)
	}
	if got := d.Flush(); got != "" {
		t.Fatalf("second flush = %q", got)
	}
}
