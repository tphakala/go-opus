//go:build race

package oggopus

// raceEnabled reports whether the test binary was built with -race. Under the race
// detector sync.Pool.Put drops one item in four at random, so a test that counts
// on a pooled value coming back must skip.
const raceEnabled = true
