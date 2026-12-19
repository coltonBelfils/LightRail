// Package version reports which build of LightRail is running.
package version

import "runtime/debug"

// String returns the module version that the Go toolchain stamps into the
// binary: a tag, or a pseudo-version that names the commit. It is "(devel)"
// when the build has no version control information, as in tests.
func String() string {
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" {
		return info.Main.Version
	}
	return "(devel)"
}
