package qwen35

import "testing"

func TestKVFormatDefaultsAndParsing(t *testing.T) {
	if DefaultKVFormat != KVF16 {
		t.Fatalf("DefaultKVFormat = %s, want F16", DefaultKVFormat)
	}
	for name, want := range map[string]KVFormat{"": KVF16, "f32": KVF32, "f16": KVF16, "q8_0": KVQ8_0} {
		got, err := ParseKVFormat(name)
		if err != nil || got != want {
			t.Fatalf("ParseKVFormat(%q) = %v, %v, want %v", name, got, err, want)
		}
	}
	if _, err := ParseKVFormat("not-a-kv-format"); err == nil {
		t.Fatal("ParseKVFormat accepted invalid format name")
	}
}

func TestKVFormatPadsPartialQ8Block(t *testing.T) {
	rowBytes, err := KVQ8_0.RowBytes(40)
	if err != nil {
		t.Fatal(err)
	}
	if want := 2 * 34; rowBytes != want {
		t.Fatalf("Q8_0 row bytes %d, want %d", rowBytes, want)
	}
}
