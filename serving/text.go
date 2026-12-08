package serving

import "strings"

// stopFilter buffers enough trailing text to detect any stop string without
// leaking buffered characters into the response.
type stopFilter struct {
	stops   []string
	maxLen  int
	buf     strings.Builder
	stopped bool
}

func newStopFilter(stops []string) *stopFilter {
	filter := &stopFilter{stops: stops}
	for _, stop := range stops {
		if len(stop) > filter.maxLen {
			filter.maxLen = len(stop)
		}
	}
	return filter
}

func (f *stopFilter) Feed(delta string) (string, bool) {
	if f.stopped {
		return "", true
	}
	if len(f.stops) == 0 {
		return delta, false
	}
	f.buf.WriteString(delta)
	text := f.buf.String()
	for _, stop := range f.stops {
		if index := strings.Index(text, stop); index >= 0 {
			prefix := text[:index]
			f.buf.Reset()
			f.stopped = true
			return prefix, true
		}
	}
	keep := f.maxLen - 1
	if keep < 0 {
		keep = 0
	}
	if len(text) <= keep {
		f.buf.Reset()
		f.buf.WriteString(text)
		return "", false
	}
	out := text[:len(text)-keep]
	f.buf.Reset()
	f.buf.WriteString(text[len(text)-keep:])
	return out, false
}

func (f *stopFilter) Flush() string {
	if f.stopped {
		return ""
	}
	text := f.buf.String()
	f.buf.Reset()
	return text
}

func (f *stopFilter) Stopped() bool { return f.stopped }
