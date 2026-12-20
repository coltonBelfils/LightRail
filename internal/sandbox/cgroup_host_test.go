//go:build host

package sandbox

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// The test binary is also the processes it starts: with LIGHTRAIL_HELPER set
// it touches N MiB ("touch:N"), prints its cgroup ("cgroup"), or sleeps.
func TestMain(m *testing.M) {
	switch h := os.Getenv("LIGHTRAIL_HELPER"); {
	case h == "":
		os.Exit(m.Run())
	case h == "cgroup":
		b, _ := os.ReadFile("/proc/self/cgroup")
		os.Stdout.Write(b)
		os.Exit(0)
	case h == "sleep":
		time.Sleep(10 * time.Minute)
		os.Exit(0)
	case strings.HasPrefix(h, "touch:"):
		n, _ := strconv.Atoi(strings.TrimPrefix(h, "touch:"))
		mem, err := syscall.Mmap(-1, 0, n<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if err != nil {
			os.Exit(3)
		}
		for off := 0; off < len(mem); off += 4096 {
			mem[off] = 1
		}
		time.Sleep(10 * time.Minute)
		os.Exit(0)
	}
	os.Exit(2)
}

func helper(kind string) *exec.Cmd {
	cmd := exec.Command(os.Args[0])
	cmd.Env = []string{"LIGHTRAIL_HELPER=" + kind}
	return cmd
}

// TestCgroupTree runs the tests below inside a unit laid out like
// lightraild.service (§12.2): systemd-run --user with Delegate and
// DelegateSubgroup=daemon. The user manager delegates cpu, memory and pids.
func TestCgroupTree(t *testing.T) {
	if os.Getenv("LIGHTRAIL_DELEGATED") == "" {
		if os.Getenv("XDG_RUNTIME_DIR") == "" {
			os.Setenv("XDG_RUNTIME_DIR", fmt.Sprintf("/run/user/%d", os.Getuid()))
		}
		out, err := exec.Command("systemd-run", "--user", "--wait", "--pipe", "--quiet", "--collect",
			"-p", "Delegate=cpu memory pids", "-p", "DelegateSubgroup=daemon",
			"-E", "LIGHTRAIL_DELEGATED=1",
			os.Args[0], "-test.run", "^TestCgroupTree$", "-test.v").CombinedOutput()
		t.Logf("in the delegated unit:\n%s", out)
		if err != nil {
			t.Fatalf("delegated run failed: %v", err)
		}
		if !strings.Contains(string(out), "--- PASS: TestCgroupTree/") {
			t.Fatal("no subtest ran in the delegated unit")
		}
		return
	}

	tree, err := Setup()
	if err != nil {
		t.Fatal(err)
	}
	t.Run("layout", func(t *testing.T) { testLayout(t, tree) })
	t.Run("spawn into cgroup", func(t *testing.T) { testSpawn(t, tree) })
	t.Run("OOM kills the whole tree only", func(t *testing.T) { testOOM(t, tree) })
	t.Run("cgroup.kill", func(t *testing.T) { testKill(t, tree) })
	t.Run("startup removes leftovers", func(t *testing.T) { testLeftovers(t, tree) })
}

func read(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

func testLayout(t *testing.T, tree *Tree) {
	if got := read(t, filepath.Join(tree.Unit, "cgroup.subtree_control")); got != "cpu memory pids" {
		t.Errorf("unit subtree_control %q", got)
	}
	if got := read(t, filepath.Join(tree.Sandbox, "cgroup.subtree_control")); got != "cpu memory pids" {
		t.Errorf("sandbox/ subtree_control %q", got)
	}
	if got := read(t, filepath.Join(tree.Llama.Path, "memory.swap.max")); got != "0" {
		t.Errorf("llama/ memory.swap.max %q", got)
	}
	if err := tree.SetLlamaLow(13845 << 20); err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(tree.Llama.Path, "memory.low")); got != strconv.Itoa(13845<<20) {
		t.Errorf("llama/ memory.low %q", got)
	}
	c, err := tree.NewSandbox("layout", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Remove()
	for file, want := range map[string]string{"memory.max": strconv.Itoa(768 << 20), "memory.swap.max": "0", "memory.oom.group": "1", "pids.max": "256"} {
		if got := read(t, filepath.Join(c.Path, file)); got != want {
			t.Errorf("%s = %q, want %q", file, got, want)
		}
	}
}

func testSpawn(t *testing.T, tree *Tree) {
	c, err := tree.NewSandbox("spawn", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Remove()
	cmd := helper("cgroup")
	var out strings.Builder
	cmd.Stdout = &out
	if err := c.Start(cmd); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatal(err)
	}
	if want := "0::" + strings.TrimPrefix(c.Path, CgroupRoot); strings.TrimSpace(out.String()) != want {
		t.Errorf("the child was in %q, want %q", out.String(), want)
	}
}

func testOOM(t *testing.T, tree *Tree) {
	sibling, err := tree.NewSandbox("sibling", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	defer sibling.Remove()
	calm := helper("sleep")
	if err := sibling.Start(calm); err != nil {
		t.Fatal(err)
	}

	c, err := tree.NewSandbox("oom", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Remove()
	// A parent that holds 400 MiB and forks a child that touches 500: together
	// they pass 768 MiB, and memory.oom.group kills both.
	parent := exec.Command("/bin/sh", "-c", `LIGHTRAIL_HELPER=touch:500 "$0" & exec env LIGHTRAIL_HELPER=touch:400 "$0"`, os.Args[0])
	parent.Env = []string{"PATH=/usr/bin:/bin"}
	if err := c.Start(parent); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- parent.Wait() }()
	select {
	case err := <-done:
		if ws, ok := parent.ProcessState.Sys().(syscall.WaitStatus); !ok || !ws.Signaled() || ws.Signal() != syscall.SIGKILL {
			t.Errorf("the parent ended with %v, not SIGKILL", err)
		}
	case <-time.After(time.Minute):
		t.Fatal("nothing was killed within a minute")
	}
	if err := c.waitEmpty(5 * time.Second); err != nil {
		t.Errorf("the forked child survived: %v", err)
	}
	if oom, err := c.OOMKilled(); err != nil || !oom {
		ev, _ := c.MemoryEvents()
		t.Errorf("not reported as OOM: %v %v", ev, err)
	}
	if ev, _ := c.MemoryEvents(); ev["oom_group_kill"] < 1 {
		t.Errorf("memory.events %v: no group kill", ev)
	}
	if peak, _ := c.PeakMiB(); peak > 768 {
		t.Errorf("memory.peak %.0f MiB above the limit", peak)
	}
	// The sibling was not touched.
	if calm.ProcessState != nil {
		t.Error("the sibling exited")
	}
	if oom, _ := sibling.OOMKilled(); oom {
		t.Error("the sibling was OOM-killed")
	}
	if err := calm.Process.Signal(syscall.Signal(0)); err != nil {
		t.Errorf("the sibling is gone: %v", err)
	}
	sibling.Kill()
	calm.Wait()
}

func testKill(t *testing.T, tree *Tree) {
	c, err := tree.NewSandbox("kill", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("/bin/sh", "-c", `sleep 600 & sleep 600 & (sleep 600 &) ; wait`)
	if err := c.Start(cmd); err != nil {
		t.Fatal(err)
	}
	go cmd.Wait()
	time.Sleep(200 * time.Millisecond)
	if n := len(strings.Fields(read(t, filepath.Join(c.Path, "cgroup.procs")))); n < 4 {
		t.Fatalf("%d processes started, want at least 4", n)
	}
	if err := c.Remove(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(c.Path); !os.IsNotExist(err) {
		t.Errorf("the cgroup is still there: %v", err)
	}
}

func testLeftovers(t *testing.T, tree *Tree) {
	c, err := tree.NewSandbox("left-over", DefaultLimits)
	if err != nil {
		t.Fatal(err)
	}
	cmd := helper("sleep")
	if err := c.Start(cmd); err != nil {
		t.Fatal(err)
	}
	go cmd.Wait()
	// A restarted daemon sets the tree up again.
	again, err := Setup()
	if err != nil {
		t.Fatal(err)
	}
	entries, _ := os.ReadDir(again.Sandbox)
	for _, e := range entries {
		if e.IsDir() { // the rest are the cgroup's own interface files
			t.Errorf("leftover sandbox cgroup %s", e.Name())
		}
	}
	if err := cmd.Process.Signal(syscall.Signal(0)); err == nil {
		t.Error("the leftover command is still running")
	}
}
