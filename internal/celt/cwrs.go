// Transliteration of the DECODE side of celt/cwrs.c (libopus v1.6.1, commit
// 3da9f7a6) for the frozen non-SMALL_FOOTPRINT, non-CUSTOM_MODES, non-ENABLE_QEXT
// build: the CELT PVQ (pulse vector) codeword decoder. cwrsi turns a codebook
// index into a vector of signed pulses, and DecodePulses reads that index from
// the range decoder. The combinatorial U(N,K) table lives in cwrs_tables.go; icwrsGo has a
// copy of it laid out by N.
//
// The table macros CELT_PVQ_U / CELT_PVQ_V are functions here (celtPVQU /
// celtPVQV); pvqURow mirrors the C "row = CELT_PVQ_U_ROW[n]" pointer so the
// column indexing in cwrsi reads the same as the source. Exported with C-style
// names on the relaxed internal/celt lint list; helpers stay unexported.
//
// The phase-4 encoder ranking (icwrs / EncodePulses) is transliterated below.
// The CUSTOM_MODES-only get_required_bits / log2_frac are deliberately NOT
// ported: they are gated by #if defined(CUSTOM_MODES) in cwrs.c, are not compiled
// into the frozen (non-CUSTOM_MODES) build, and the frozen encoder never calls
// them at runtime (static modes use the precomputed pulse cache cache_bits50 in
// static_modes_fixed.h).

package celt

import (
	"github.com/tphakala/go-opus/internal/fixedmath"
	"github.com/tphakala/go-opus/internal/rangecoding"
)

// celtPVQU returns U(N,K), the number of PVQ combinations wherein N-1 objects are
// taken at most K-1 at a time. U is symmetric (U(n,k)==U(k,n)), so the row is
// indexed by min(n,k) and the column by max(n,k), matching the C macro
// CELT_PVQ_U(_n,_k) = CELT_PVQ_U_ROW[IMIN(_n,_k)][IMAX(_n,_k)] (cwrs.c:200).
func celtPVQU(n, k int) uint32 {
	lo, hi := n, k
	if k < n {
		lo, hi = k, n
	}
	return celtPVQUData[celtPVQURowOffset[lo]+hi]
}

// celtPVQV returns V(N,K) = U(N,K)+U(N,K+1), the number of PVQ codewords for a
// band of size N with K pulses. (cwrs.c:203)
func celtPVQV(n, k int) uint32 {
	return celtPVQU(n, k) + celtPVQU(n, k+1)
}

// PVQV exposes V(N,K) for the differential test (codeword-count cross-check and
// range for a raw index). Only valid for table-representable (N,K).
func PVQV(n, k int) uint32 { return celtPVQV(n, k) }

// pvqURow returns row _n of U() as a slice, mirroring the C pointer
// row = CELT_PVQ_U_ROW[_n]; row[j] is then U(_n,j) for j >= _n. (cwrs.c:479)
func pvqURow(n int) []uint32 {
	return celtPVQUData[celtPVQURowOffset[n]:]
}

// cwrsi returns the _i'th combination of _k pulses over _n dimensions with
// associated signs, writing the pulse vector into y and returning yy = sum of
// squares of the pulses (the Ryy energy). Direct transliteration of the
// non-SMALL_FOOTPRINT cwrsi (cwrs.c:467). Requires _k>0 and _n>1.
func cwrsi(n, k int, i uint32, y []int32) int32 {
	var p uint32
	var s int
	var k0 int
	var val int16
	var yy int32
	j := 0
	for n > 2 {
		var q uint32
		// Lots of pulses case:
		if k >= n {
			row := pvqURow(n)
			// Are the pulses in this dimension negative?
			p = row[k+1]
			s = -b2i(i >= p)
			i -= p & uint32(s)
			// Count how many pulses were placed in this dimension.
			k0 = k
			q = row[n]
			if q > i {
				// celt_sig_assert(p>q)
				k = n
				for {
					k--
					p = celtPVQUData[celtPVQURowOffset[k]+n]
					if p <= i {
						break
					}
				}
			} else {
				for p = row[k]; p > i; p = row[k] {
					k--
				}
			}
			i -= p
			val = int16((k0 - k + s) ^ s)
			y[j] = int32(val)
			j++
			yy = fixedmath.MAC16_16(yy, val, val)
		} else {
			// Lots of dimensions case:
			// Are there any pulses in this dimension at all?
			p = celtPVQUData[celtPVQURowOffset[k]+n]
			q = celtPVQUData[celtPVQURowOffset[k+1]+n]
			if p <= i && i < q {
				i -= p
				y[j] = 0
				j++
			} else {
				// Are the pulses in this dimension negative?
				s = -b2i(i >= q)
				i -= q & uint32(s)
				// Count how many pulses were placed in this dimension.
				k0 = k
				for {
					k--
					p = celtPVQUData[celtPVQURowOffset[k]+n]
					if p <= i {
						break
					}
				}
				i -= p
				val = int16((k0 - k + s) ^ s)
				y[j] = int32(val)
				j++
				yy = fixedmath.MAC16_16(yy, val, val)
			}
		}
		n--
	}
	// _n==2
	p = uint32(2*k + 1)
	s = -b2i(i >= p)
	i -= p & uint32(s)
	k0 = k
	k = int((i + 1) >> 1)
	if k != 0 {
		i -= uint32(2*k - 1)
	}
	val = int16((k0 - k + s) ^ s)
	y[j] = int32(val)
	j++
	yy = fixedmath.MAC16_16(yy, val, val)
	// _n==1
	s = -int(i)
	val = int16((k + s) ^ s)
	y[j] = int32(val)
	yy = fixedmath.MAC16_16(yy, val, val)
	return yy
}

// DecodePulses reads a PVQ codeword index from the range decoder over the V(N,K)
// alphabet and decodes it into the pulse vector y (length N), returning yy = the
// sum of squares of the pulses. (cwrs.c:543). Requires K>0 and N>1.
func DecodePulses(y []int32, n, k int, dec *rangecoding.Decoder) int32 {
	return cwrsi(n, k, dec.DecUint(celtPVQV(n, k)), y)
}

// b2i is the Go form of the C idiom -(cond): it returns 1 when cond is true and 0
// otherwise, so callers can negate it to get the 0/-1 sign mask.
func b2i(cond bool) int {
	if cond {
		return 1
	}
	return 0
}

// iabs is the C abs() over a pulse count: |x| widened to int, matching the
// int-typed abs(_y[j]) accumulations in icwrs.
func iabs(x int32) int {
	if x < 0 {
		return int(-x)
	}
	return int(x)
}

// icwrs returns the codebook index of the pulse vector y (length n, sum of
// absolute values k) with its associated sign bits, the encode inverse of cwrsi.
// It is the non-SMALL_FOOTPRINT icwrs (cwrs.c:444), transliterated in icwrsGeneric. Static in
// C; exposed here as Icwrs for the differential test. Requires n>=2 and that
// the table holds U(n,k) and U(n,k+1), as for every band the pulse cache allows. Nothing
// checks that here: otherwise both forms can read a wrong entry, and past the end of the
// table the Go path panics where icwrsARMv6 does not.
func icwrs(n int, y []int32) uint32 {
	if hasEncoderKernels && n >= 2 {
		observeEncoderKernelDispatch(kernelIcwrs)
		return icwrsARMv6(&y[:n:len(y)][0], n, &celtPVQURowOffset[0], &celtPVQUData[0])
	}
	return icwrsGo(n, y)
}

// celtPVQUByN holds U(N,K) again, laid out by N: U(n,k) is
// celtPVQUByN[celtPVQUByNOffset[n]+k], for n from 2 to 176 and every k that celtPVQU can
// look up. In a row by min(n,k), U(n,k) and U(n,k+1) can be in different rows; here they
// are neighbours. Both variables are written only during init and read-only thereafter.
var (
	celtPVQUByN       []uint32
	celtPVQUByNOffset [177]int32
)

func init() {
	// The last column of row r of celtPVQUData lies just ahead of column r+1 of row r+1.
	lastCol := func(r int) int {
		if r == len(celtPVQURowOffset)-1 {
			return len(celtPVQUData) - 1 - celtPVQURowOffset[r]
		}
		return celtPVQURowOffset[r+1] + r - celtPVQURowOffset[r]
	}
	for n := 2; n < len(celtPVQUByNOffset); n++ {
		celtPVQUByNOffset[n] = int32(len(celtPVQUByN))
		for k := 0; min(n, k) < len(celtPVQURowOffset) && max(n, k) <= lastCol(min(n, k)); k++ {
			celtPVQUByN = append(celtPVQUByN, celtPVQU(n, k))
		}
	}
}

// icwrsGo is icwrsGeneric on celtPVQUByN, with the sign of each value as a mask instead of
// a branch.
func icwrsGo(n int, y []int32) uint32 {
	y = y[:n:len(y)]
	v := y[n-1]
	i := uint32(v) >> 31
	k := iabs(v)
	for j := n - 2; j >= 0; j-- {
		row := celtPVQUByN[celtPVQUByNOffset[n-j]:]
		i += row[k]
		v := y[j]
		s := v >> 31 // -1 for a negative value, otherwise 0
		k += int((v ^ s) - s)
		i += row[k+1] & uint32(s)
	}
	return i
}

// icwrsGeneric is the transliterated loop of icwrs (cwrs.c:444), the reference of icwrsGo
// and icwrsARMv6.
func icwrsGeneric(n int, y []int32) uint32 {
	// celt_assert(_n>=2)
	j := n - 1
	i := uint32(b2i(y[j] < 0))
	k := iabs(y[j])
	for {
		j--
		i += celtPVQU(n-j, k)
		k += iabs(y[j])
		if y[j] < 0 {
			i += celtPVQU(n-j, k+1)
		}
		if j <= 0 {
			break
		}
	}
	return i
}

// Icwrs exposes icwrs for the differential test.
func Icwrs(n int, y []int32) uint32 { return icwrs(n, y) }

// EncodePulses writes the PVQ codeword for the pulse vector y (length N, k
// pulses) to the range encoder over the V(N,K) alphabet. (cwrs.c:462). Requires
// k>0.
func EncodePulses(y []int32, n, k int, enc *rangecoding.Encoder) {
	// celt_assert(_k>0)
	enc.EncUint(icwrs(n, y), celtPVQV(n, k))
}
