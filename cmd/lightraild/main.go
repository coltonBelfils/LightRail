// Command lightraild is the LightRail daemon that runs on lenovo-llm.
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/coltonBelfils/lightrail/internal/version"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 1 && args[0] == "--version" {
		fmt.Fprintln(stdout, "lightraild", version.String())
		return 0
	}
	fmt.Fprintln(stderr, "usage: lightraild --version")
	return 2
}
