// Command lr is the LightRail command-line client.
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/coltonBelfils/lightrail/internal/version"
)

const usage = "usage: lr --version | lr model <list|status|onboard|tune|activate> (lr model for details)"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 1 && args[0] == "--version" {
		fmt.Fprintln(stdout, "lr", version.String())
		return 0
	}
	if len(args) > 0 && args[0] == "model" {
		return runModel(args[1:], stdout, stderr, defaultAddr())
	}
	fmt.Fprintln(stderr, usage)
	return 2
}
