package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestVersion(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"--version"}, &out, &errOut); code != 0 {
		t.Fatalf("exit code %d, stderr %q", code, errOut.String())
	}
	if got := out.String(); !strings.HasPrefix(got, "lightraild ") || len(strings.Fields(got)) != 2 {
		t.Fatalf("got %q, want \"lightraild <version>\"", got)
	}
}

func TestUnknownArgumentsAreRefused(t *testing.T) {
	for _, args := range [][]string{nil, {"--nope"}, {"extra"}, {"--version", "extra"}} {
		var out, errOut bytes.Buffer
		if code := run(args, &out, &errOut); code != 2 {
			t.Errorf("run(%q) exit code %d, want 2", args, code)
		}
		if out.Len() != 0 || !strings.Contains(errOut.String(), "usage: lightraild") {
			t.Errorf("run(%q) stdout %q, stderr %q; want usage on stderr only", args, out.String(), errOut.String())
		}
	}
}
