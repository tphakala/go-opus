package celt

import "testing"

// TestBits2PulsesMatchesGeneric compares the table form of bits2pulses with the search it
// is built from, for every band and LM the pulse cache has a row for and budgets well past
// both ends of the table, and the split limits with the cache entries they come from.
func TestBits2PulsesMatchesGeneric(t *testing.T) {
	m := &mode48000_960
	for i, off := range m.cache.index {
		if off < 0 {
			continue
		}
		band, LM := i%m.nbEBands, i/m.nbEBands-1
		for bits := -300; bits <= 600; bits++ {
			if got, want := bits2pulses(m, band, LM, bits), bits2pulsesGeneric(m, band, LM, bits); got != want {
				t.Fatalf("band %d LM %d bits %d: %d pulses, want %d", band, LM, bits, got, want)
			}
		}
		cache := m.cache.bits[off:]
		if got, want := m.cache.rows[i].split, int(cache[cache[0]])+12; got != want {
			t.Errorf("band %d LM %d: split limit %d, want %d", band, LM, got, want)
		}
	}
}
