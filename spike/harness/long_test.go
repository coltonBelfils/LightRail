package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestContextTurnsSplitsAtLineEnds(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.go")
	// Three 10-byte lines and one 25-byte line.
	lines := []string{"aaaaaaaaa\n", "bbbbbbbbb\n", "ccccccccc\n", strings.Repeat("d", 24) + "\n"}
	if err := os.WriteFile(path, []byte(strings.Join(lines, "")), 0o600); err != nil {
		t.Fatal(err)
	}
	turns, err := contextTurns([]string{path}, 20)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{lines[0] + lines[1], lines[2], lines[3]}
	if len(turns) != len(want) {
		t.Fatalf("got %d turns, want %d: %q", len(turns), len(want), turns)
	}
	for i, w := range want {
		if !strings.Contains(turns[i], "```\n"+w+"```") {
			t.Errorf("turn %d = %q, want part %q", i, turns[i], w)
		}
		if !strings.Contains(turns[i], "a.go, part ") || !strings.Contains(turns[i], " of 3:") {
			t.Errorf("turn %d lacks its header: %q", i, turns[i])
		}
	}
}

func TestReadHostFindsCoretempByName(t *testing.T) {
	root := t.TempDir()
	write := func(rel, data string) {
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("proc/meminfo", "MemTotal:       16121856 kB\nMemAvailable:    1245132 kB\n")
	write("sys/class/hwmon/hwmon0/name", "acpitz\n")
	write("sys/class/hwmon/hwmon0/temp1_input", "28000\n")
	write("sys/class/hwmon/hwmon3/name", "coretemp\n")
	write("sys/class/hwmon/hwmon3/temp1_input", "71500\n")
	h, err := readHost(root)
	if err != nil {
		t.Fatal(err)
	}
	if h.MemAvailableMiB != 1215 || h.PkgTempC != 71 {
		t.Fatalf("got %+v, want 1215 MiB and 71 C", h)
	}
}

func TestFreeModeSendsNoGrammar(t *testing.T) {
	s := &Session{profile: profiles["qwen3-coder"], Free: true}
	body, err := s.requestBody(context.Background(), 0, 512)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"grammar", "grammar_lazy", "grammar_triggers", "preserved_tokens"} {
		if _, ok := body[k]; ok {
			t.Errorf("free mode sent %s", k)
		}
	}
	s.Free = false
	if body, _ = s.requestBody(context.Background(), 0, 512); body["grammar"] == nil {
		t.Error("grammar mode sent no grammar")
	}
}
