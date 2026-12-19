package main

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Long-context mode (-context): instead of the ten short userTurns, each turn
// sends the next part of some repository files and asks for a free-text
// review, so the conversation grows toward the context size. It measures how
// generation and prompt speed fall as the context fills.

const reviewSystemText = `You are a coding agent reviewing a Go repository. The user sends one ` +
	`part of a file per message. Explain what that part does and point out any bugs or risks.`

// contextTurns splits the files into parts of at most chunkBytes, cut at line
// ends, and wraps each part in a review request. A single line longer than
// chunkBytes becomes a part of its own.
func contextTurns(paths []string, chunkBytes int) ([]string, error) {
	if chunkBytes < 1 {
		return nil, fmt.Errorf("chunk size %d", chunkBytes)
	}
	var turns []string
	for _, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		var parts []string
		var cur strings.Builder
		for _, line := range strings.SplitAfter(string(data), "\n") {
			if cur.Len() > 0 && cur.Len()+len(line) > chunkBytes {
				parts = append(parts, cur.String())
				cur.Reset()
			}
			cur.WriteString(line)
		}
		if strings.TrimSpace(cur.String()) != "" {
			parts = append(parts, cur.String())
		}
		for i, part := range parts {
			turns = append(turns, fmt.Sprintf("File %s, part %d of %d:\n\n```\n%s```\n\nReview this part.",
				filepath.Base(path), i+1, len(parts), part))
		}
	}
	return turns, nil
}

// expandPaths resolves glob patterns, keeping their order.
func expandPaths(patterns []string) ([]string, error) {
	var out []string
	for _, p := range patterns {
		m, err := filepath.Glob(p)
		if err != nil {
			return nil, err
		}
		if len(m) == 0 {
			return nil, fmt.Errorf("no file matches %s", p)
		}
		out = append(out, m...)
	}
	return out, nil
}

// HostStats is what the host looked like right after a turn.
type HostStats struct {
	MemAvailableMiB int `json:"mem_available_mib"`
	PkgTempC        int `json:"pkg_temp_c"` // 0 when no coretemp sensor
}

// readHost reads MemAvailable and the CPU package temperature. Sensors are
// found by hwmon name, never thermal_zone (§9.4).
func readHost(root string) (HostStats, error) {
	var h HostStats
	f, err := os.Open(filepath.Join(root, "proc/meminfo"))
	if err != nil {
		return h, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if v, ok := strings.CutPrefix(sc.Text(), "MemAvailable:"); ok {
			kb, err := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(v), " kB"))
			if err != nil {
				return h, fmt.Errorf("MemAvailable: %w", err)
			}
			h.MemAvailableMiB = kb / 1024
		}
	}
	if err := sc.Err(); err != nil {
		return h, err
	}
	names, _ := filepath.Glob(filepath.Join(root, "sys/class/hwmon/*/name"))
	for _, n := range names {
		if b, err := os.ReadFile(n); err == nil && strings.TrimSpace(string(b)) == "coretemp" {
			if b, err := os.ReadFile(filepath.Join(filepath.Dir(n), "temp1_input")); err == nil {
				if mc, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
					h.PkgTempC = mc / 1000
				}
			}
			break
		}
	}
	return h, nil
}
