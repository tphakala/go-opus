package opustest

import "testing"

// ProbeShort calls call with a slice of length short and then of length n,
// each over a backing array with spare capacity filled with sentinel. The
// short call must panic and the exact one must not, and neither may write
// past the length it was given. It pins a reslice bounded by len rather than
// cap: a two-index reslice checks only capacity, so without the bound a short
// slice is written into its spare elements, or read from them, instead of
// panicking.
func ProbeShort[T comparable](t *testing.T, name string, n, short int, sentinel T, call func(s []T, n int)) {
	t.Helper()
	backing := make([]T, n+4)
	for _, l := range []int{short, n} {
		wantPanic := l < n
		for i := range backing {
			backing[i] = sentinel
		}
		panicked := Panics(func() { call(backing[:l], n) })
		if panicked != wantPanic {
			t.Errorf("%s len=%d cap=%d: panic=%v, want %v", name, l, cap(backing), panicked, wantPanic)
		}
		for i := l; i < len(backing); i++ {
			if backing[i] != sentinel {
				t.Errorf("%s len=%d: spare backing[%d] written (%v)", name, l, i, backing[i])
				break
			}
		}
	}
}

// Panics reports whether f panics.
func Panics(f func()) (p bool) {
	defer func() { p = recover() != nil }()
	f()
	return false
}
