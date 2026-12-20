package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSummarizeKeepsPhaseOrderAndExtremes(t *testing.T) {
	got := summarize([]MemSample{
		{T: 0, Phase: "full", MemAvailable: 1500, Llama: 13000, LlamaMajflt: 10, SwapUsed: 40},
		{T: 1, Phase: "full", MemAvailable: 1400, Llama: 13100, LlamaMajflt: 12, SwapUsed: 41},
		{T: 2, Phase: "helper", MemAvailable: 700, Sandbox: 764, LlamaMajflt: 12, PSIFull10: 0.5, SwapUsed: 41},
		{T: 4, Phase: "helper", MemAvailable: 650, Sandbox: 766, LlamaMajflt: 19, SwapUsed: 45},
	})
	if len(got) != 2 || got[0].Phase != "full" || got[1].Phase != "helper" {
		t.Fatalf("phases %+v", got)
	}
	f, h := got[0], got[1]
	if f.MinMemAvailable != 1400 || f.MaxLlama != 13100 || f.MajfltGrowth != 2 || f.HostSwapGrowth != 1 || f.Seconds != 1 {
		t.Errorf("full %+v", f)
	}
	if h.MinMemAvailable != 650 || h.MaxSandbox != 766 || h.MajfltGrowth != 7 || h.MaxPSIFull10 != 0.5 || h.HostSwapGrowth != 4 || h.Seconds != 2 {
		t.Errorf("helper %+v", h)
	}
}

func TestKeyedReadsCgroupFiles(t *testing.T) {
	p := filepath.Join(t.TempDir(), "memory.stat")
	if err := os.WriteFile(p, []byte("anon 1048576\nfile 2097152\npgmajfault 7\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	m := keyed(p)
	if m["anon"] != 1<<20 || m["file"] != 2<<20 || m["pgmajfault"] != 7 {
		t.Errorf("%v", m)
	}
}
