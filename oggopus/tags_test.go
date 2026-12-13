package oggopus

import (
	"bytes"
	"reflect"
	"testing"
)

// TestDecoderTags pins the OpusTags accessors: the vendor and the comments come
// back verbatim, in stream order, split at the first '=', with names in the case
// the stream stored them; Tags returns a fresh slice; a seek leaves the tags
// alone; and Reset replaces them, or clears them when it fails.
func TestDecoderTags(t *testing.T) {
	pcm := genInterleavedPCM(48000, 1)
	tagged := encodeOgg(t, Config{SampleRate: 48000, Channels: 1, Vendor: "test-vendor", Comments: []string{
		"encoder=Lavc62.11.100 libopus", "title=Day", "artist=Night", "ARTIST=Second", "artist=Third",
		"noequals", "empty=", "k=v=w", "bin=\xff\xfe",
	}}, pcm)
	plainCfg := Config{SampleRate: 48000, Channels: 1}
	plain := encodeOgg(t, plainCfg, pcm)
	want := []Tag{
		{"encoder", "Lavc62.11.100 libopus"}, {"title", "Day"}, {"artist", "Night"}, {"ARTIST", "Second"},
		{"artist", "Third"}, {"noequals", ""}, {"empty", ""}, {"k", "v=w"}, {"bin", "\xff\xfe"},
	}
	check := func(t *testing.T, d *Decoder) {
		t.Helper()
		if got := d.Vendor(); got != "test-vendor" {
			t.Fatalf("Vendor = %q, want %q", got, "test-vendor")
		}
		if got := d.Tags(); !reflect.DeepEqual(got, want) {
			t.Fatalf("Tags =\n%q\nwant\n%q", got, want)
		}
	}

	d, err := NewDecoder(bytes.NewReader(tagged))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	check(t, d)

	got := d.Tags()
	got[0] = Tag{"changed", "changed"}
	check(t, d)

	if _, err := d.SeekToSample(24000); err != nil {
		t.Fatalf("SeekToSample: %v", err)
	}
	check(t, d)

	if err := d.Reset(bytes.NewReader(plain)); err != nil {
		t.Fatalf("Reset to the untagged stream: %v", err)
	}
	if got, want := d.Vendor(), plainCfg.vendorString(); got != want {
		t.Fatalf("Vendor after Reset = %q, want %q", got, want)
	}
	if got := d.Tags(); got != nil {
		t.Fatalf("Tags after Reset to a vendor-only stream = %q, want nil", got)
	}

	if err := d.Reset(bytes.NewReader(tagged)); err != nil {
		t.Fatalf("Reset to the tagged stream: %v", err)
	}
	check(t, d)
	// Reset(nil) fails before a container reader is built, so only clearing the
	// Decoder's reference up front keeps the previous stream's tags from showing.
	if err := d.Reset(nil); err == nil {
		t.Fatal("Reset(nil) = nil error, want an error")
	}
	if got := d.Vendor(); got != "" {
		t.Fatalf("Vendor after a failed Reset = %q, want empty", got)
	}
	if got := d.Tags(); got != nil {
		t.Fatalf("Tags after a failed Reset = %q, want nil", got)
	}
}
