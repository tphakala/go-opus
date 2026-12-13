package celt

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// asmSuffixes are the only names an assembly file in this package may carry. The
// checks below select their files by suffix, so a file named otherwise (say
// fft_avx2.s behind a build tag) would escape all of them.
var asmSuffixes = []string{"_amd64.s", "_arm64.s", "_arm.s"}

// asmSources returns the contents of this package's assembly files that end in
// suffix, keyed by file name, and fails when there is none. Only this directory is
// read: the module also holds libopus's GNU-syntax ARM sources under
// internal/reftest.
func asmSources(t *testing.T, suffix string) map[string]string {
	t.Helper()
	files, err := filepath.Glob("*" + suffix)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatalf("no *%s file found in the package", suffix)
	}
	out := make(map[string]string, len(files))
	for _, f := range files {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		out[f] = string(src)
	}
	return out
}

// TestAsmFileNames keeps every assembly file within reach of the suffix-selected
// checks below.
func TestAsmFileNames(t *testing.T) {
	files, err := filepath.Glob("*.s")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if !slices.ContainsFunc(asmSuffixes, func(s string) bool { return strings.HasSuffix(f, s) }) {
			t.Errorf("%s: assembly file name must end in one of %v", f, asmSuffixes)
		}
	}
}

// TestAsmWordEncodings decodes every WORD $0x... directive in the ARM64 and
// 32-bit ARM assembly and checks it against the instruction its comment names. A
// WORD without a comment, or one the disassembler cannot decode, fails. Not
// parallel: asmcheck's decoders write package state without synchronization.
func TestAsmWordEncodings(t *testing.T) {
	for suffix, decode := range map[string]func(uint32) (string, error){
		"_arm64.s": asmcheck.Decode,
		"_arm.s":   asmcheck.DecodeARM,
	} {
		for file, src := range asmSources(t, suffix) {
			for _, d := range asmcheck.ScanSource(src) {
				if d.Source == asmcheck.NoComment {
					t.Errorf("%s:%d  0x%08X  has no comment naming its instruction", file, d.Line, d.Hex)
					continue
				}
				decoded, err := decode(d.Hex)
				if err != nil {
					t.Errorf("%s:%d  0x%08X  claims=%q  undecodable: %v", file, d.Line, d.Hex, d.Comment, err)
					continue
				}
				if res := asmcheck.VerifyDecoded(decoded, d.Comment); res.Status != asmcheck.Match {
					t.Errorf("%s:%d  0x%08X  claims=%q  decodes=%q", file, d.Line, d.Hex, res.Claimed, res.Decoded)
				}
			}
		}
	}
}

// TestAmd64KernelISALevel rejects an AVX2 or AVX-512 instruction in an amd64
// kernel not named for it, and a V-prefixed instruction or YMM/ZMM operand in one
// whose name does not contain AVX (an ...SSE2 kernel, say). asmcheck has no class
// for SSE3 to SSE4.2, BMI or POPCNT, so those pass in an ...SSE2 kernel. The test
// checks only these instruction classes, so no other extension (LZCNT, AES-NI,
// PCLMULQDQ and the rest) is caught either; asmcheck counts a hand-encoded BYTE,
// WORD, LONG or QUAD directive as AVX2.
// asmcheck does not expand macros, so a kernel's ISA-defining instructions must
// stay outside them.
func TestAmd64KernelISALevel(t *testing.T) {
	for file, src := range asmSources(t, "_amd64.s") {
		kernels := asmcheck.ScanX86Source(src)
		if len(kernels) == 0 {
			t.Errorf("%s: no TEXT symbol found", file)
		}
		for _, k := range kernels {
			if want := asmcheck.DeclaredX86Level(k.Name); k.Level > want {
				t.Errorf("%s:%d  %s needs %v, its name declares %v: %v", file, k.Line, k.Name, k.Level, want, k.Uses)
			}
			if !strings.Contains(k.Name, "AVX") && k.NeedsAVX() {
				t.Errorf("%s:%d  %s is not named for AVX but line %d needs it: %s", file, k.Line, k.Name, k.AVX.Line, k.AVX.Text)
			}
		}
	}
}
