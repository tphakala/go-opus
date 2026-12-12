package celt

import (
	"math/rand"
	"testing"
)

// The largest operands opPvqSearch can hand the argmax (see pvqArgmaxGo). yy+y[j] is
// at most 128^2, and y[j] is twice the number of pulses already at j.
const (
	pvqXMax  = 23170
	pvqYMax  = 2 * 127
	pvqYYMax = 128*128 - pvqYMax
)

// pvqArgmaxCase is one set of operands inside the domain pvqArgmaxGo documents.
type pvqArgmaxCase struct {
	X, y   []int32
	xy     int32
	yy     int16
	rshift int
}

func newPvqArgmaxCase(n, rshift int) *pvqArgmaxCase {
	return &pvqArgmaxCase{X: make([]int32, n), y: make([]int32, n), yy: 1, rshift: rshift}
}

// xyMax is the largest xy at the case's shift: X summed over the pulses placed so far.
func (c *pvqArgmaxCase) xyMax() int32 { return pvqXMax<<c.rshift - pvqXMax }

func checkPvqArgmax(t *testing.T, name string, c *pvqArgmaxCase) int {
	t.Helper()
	want := pvqArgmaxRef(c.X, c.y, c.xy, c.yy, c.rshift)
	if got := pvqArgmaxGo(c.X, c.y, c.xy, c.yy, c.rshift); got != want {
		t.Fatalf("%s: n=%d rshift=%d: pvqArgmaxGo = %d, want %d\n%+v", name, len(c.X), c.rshift, got, want, *c)
	}
	if got := pvqArgmaxAsm(c.X, c.y, c.xy, c.yy, c.rshift); got != want {
		t.Fatalf("%s: n=%d rshift=%d: pvqArgmaxAsm = %d, want %d\n%+v", name, len(c.X), c.rshift, got, want, *c)
	}
	return want
}

func TestPvqArgmaxMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x30))
	for n := 1; n <= 200; n++ {
		for rshift := 1; rshift <= 8; rshift++ {
			// One winner, and an exact duplicate of it later on: the first must win.
			for _, at := range []int{0, 1, n / 2, n - 2, n - 1} {
				if at < 0 || at >= n {
					continue
				}
				c := newPvqArgmaxCase(n, rshift)
				c.xy = 8000 << rshift
				for j := range c.y {
					c.y[j] = 2
				}
				c.X[at], c.y[at] = pvqXMax, 0
				for _, dup := range []int{at + 1, at + 2, n - 1} {
					if dup > at && dup < n {
						c.X[dup], c.y[dup] = c.X[at], c.y[at]
					}
				}
				if got := checkPvqArgmax(t, "winner", c); got != at {
					t.Fatalf("n=%d rshift=%d: winner at %d, reference says %d", n, rshift, at, got)
				}
			}
			for _, p := range pvqArgmaxPatterns {
				c := newPvqArgmaxCase(n, rshift)
				p.fill(r, c)
				checkPvqArgmax(t, p.name, c)
			}
		}
	}
}

var pvqArgmaxPatterns = []struct {
	name string
	fill func(r *rand.Rand, c *pvqArgmaxCase)
}{
	{"all zero", func(_ *rand.Rand, c *pvqArgmaxCase) {}},
	{"rising", func(_ *rand.Rand, c *pvqArgmaxCase) { // an update at every element
		for j := range c.X {
			c.X[j] = min(int32(j+1)*1024, pvqXMax)
		}
	}},
	{"upper end", func(r *rand.Rand, c *pvqArgmaxCase) {
		c.xy, c.yy = c.xyMax(), pvqYYMax
		for j := range c.X {
			c.X[j], c.y[j] = pvqXMax-int32(r.Intn(2)), pvqYMax-2*int32(r.Intn(2))
		}
	}},
	{"equal ratios", func(r *rand.Rand, c *pvqArgmaxCase) {
		// (4096^2>>15)/4 == (8192^2>>15)/16 == (16384^2>>15)/64, with xy at 0 so that
		// they stay equal after the shift
		c.yy = 4
		for j := range c.X {
			k := r.Intn(3)
			c.X[j], c.y[j] = int32(4096<<k), []int32{0, 12, 60}[k]
		}
	}},
	{"random", func(r *rand.Rand, c *pvqArgmaxCase) {
		c.xy = r.Int31n(c.xyMax() + 1)
		c.yy = int16(1 + r.Intn(pvqYYMax))
		for j := range c.X {
			c.X[j], c.y[j] = r.Int31n(pvqXMax+1), 2*r.Int31n(pvqYMax/2+1)
		}
	}},
	{"random, few values", func(r *rand.Rand, c *pvqArgmaxCase) { // many ties
		c.xy = 8000 << c.rshift
		c.yy = int16(1 + r.Intn(8))
		for j := range c.X {
			c.X[j], c.y[j] = 5000*r.Int31n(4), 2*r.Int31n(3)
		}
	}},
}

// TestPvqArgmaxGoRejectsBadLengths pins that pvqArgmaxGo panics on a y shorter than X, even
// with the capacity to widen it, and on an empty X.
func TestPvqArgmaxGoRejectsBadLengths(t *testing.T) {
	X, y := make([]int32, 4), make([]int32, 4)
	for _, l := range []struct{ X, y int }{{4, 3}, {1, 0}, {0, 0}, {0, 4}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("len(X)=%d len(y)=%d: no panic", l.X, l.y)
				}
			}()
			pvqArgmaxGo(X[:l.X], y[:l.y], 0, 1, 1)
		}()
	}
}

// FuzzPvqArgmax compares the searches over the operand ranges pvqArgmaxGo documents.
// Outside them the int32 form and the C expression differ, so raw int32 operands would
// report false failures.
func FuzzPvqArgmax(f *testing.F) {
	f.Add([]byte{0, 0, 0}, uint32(0), uint16(0), uint8(0))
	f.Add([]byte{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}, uint32(77), uint16(3), uint8(2))
	f.Fuzz(func(t *testing.T, b []byte, xy uint32, yy uint16, rs uint8) {
		n := len(b) / 3
		if n == 0 {
			return
		}
		c := newPvqArgmaxCase(n, 1+int(rs%8))
		c.xy = int32(xy % uint32(c.xyMax()+1))
		c.yy = int16(1 + yy%pvqYYMax)
		for j := range c.X {
			c.X[j] = int32(uint16(b[3*j])|uint16(b[3*j+1])<<8) % (pvqXMax + 1)
			c.y[j] = 2 * int32(b[3*j+2]%(pvqYMax/2+1))
		}
		checkPvqArgmax(t, "fuzz", c)
	})
}
