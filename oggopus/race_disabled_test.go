//go:build !race

package oggopus

// raceEnabled reports whether the test binary was built with -race; see
// race_enabled_test.go.
const raceEnabled = false
