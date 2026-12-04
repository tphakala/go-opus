package opustest

import "runtime"

// MallocsUntilZero runs prepare and then the measured function it returns, up to
// three times, and returns the exact number of heap allocations the measured
// function made in each attempt. It stops at the first attempt that allocates
// nothing. A decoder allocation is deterministic on a fresh decoder and repeats in
// every attempt, while the runtime occasionally attributes a stray malloc to the
// window, so one clean attempt is the pass condition. The two GCs empty any
// sync.Pool, so a retry cannot pass on what an earlier attempt allocated.
func MallocsUntilZero(prepare func() (measured func())) []uint64 {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	var counts []uint64
	var ms runtime.MemStats
	for range 3 {
		runtime.GC()
		runtime.GC()
		measured := prepare()
		runtime.ReadMemStats(&ms)
		before := ms.Mallocs
		measured()
		runtime.ReadMemStats(&ms)
		counts = append(counts, ms.Mallocs-before)
		if ms.Mallocs == before {
			break
		}
	}
	return counts
}
