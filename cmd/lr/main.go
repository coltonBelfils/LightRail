// Command lr is the LightRail command-line client.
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
		fmt.Fprintln(stdout, "lr", version.String())
		return 0
	}
	fmt.Fprintln(stderr, "usage: lr --version")
	return 2
}
