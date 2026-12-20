package sandbox

import (
	"os"
	"strings"
	"testing"
)

func TestParseProcCgroup(t *testing.T) {
	got, err := parseProcCgroup("0::/lightrail.slice/lightraild.service/daemon\n")
	if err != nil || got != "/sys/fs/cgroup/lightrail.slice/lightraild.service/daemon" {
		t.Errorf("got %q, %v", got, err)
	}
	for _, bad := range []string{"", "12:memory:/x\n0::/y", "0::relative", "1:name=systemd:/x"} {
		if _, err := parseProcCgroup(bad); err == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
}

func TestParseKeyed(t *testing.T) {
	m, err := parseKeyed(strings.NewReader("low 0\nhigh 0\nmax 12\noom 1\noom_kill 1\noom_group_kill 1\n"))
	if err != nil || m["max"] != 12 || m["oom_group_kill"] != 1 || len(m) != 6 {
		t.Errorf("got %v, %v", m, err)
	}
	if _, err := parseKeyed(strings.NewReader("oom x\n")); err == nil {
		t.Error("a non-number was accepted")
	}
}

func TestSandboxNamesAndLimitsAreChecked(t *testing.T) {
	tr := &Tree{Sandbox: t.TempDir()}
	for _, id := range []string{"", "../daemon", "a/b", ".", strings.Repeat("x", 65), "sp ace"} {
		if _, err := tr.NewSandbox(id, DefaultLimits); err == nil {
			t.Errorf("ID %q was accepted", id)
		}
	}
	if _, err := tr.NewSandbox("ok", Limits{MemMiB: 0, PidsMax: 256}); err == nil {
		t.Error("a zero memory limit was accepted")
	}
	// Nothing was created for the refused ones.
	if entries, _ := os.ReadDir(tr.Sandbox); len(entries) != 0 {
		t.Errorf("left %v", entries)
	}
}
