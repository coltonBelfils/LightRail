// Package sandbox runs commands in isolated, limited cgroups (§9).
package sandbox

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// CgroupRoot is where cgroup v2 is mounted.
const CgroupRoot = "/sys/fs/cgroup"

// Tree is §9.3's layout under the delegated lightraild.service cgroup:
//
//	lightraild.service/
//	├── daemon/                lightraild itself (DelegateSubgroup=daemon)
//	├── llama/                 llama-server: memory.low, no swap
//	└── sandbox/<command_id>/  one sandboxed command each
type Tree struct {
	Unit    string // the delegated cgroup
	Daemon  string
	Llama   *Cgroup
	Sandbox string
}

// Controllers are what the unit delegates (§12.2) and the tree enables.
var Controllers = []string{"cpu", "memory", "pids"}

// OwnCgroup returns this process's cgroup v2 directory.
func OwnCgroup() (string, error) {
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		return "", err
	}
	return parseProcCgroup(string(b))
}

func parseProcCgroup(s string) (string, error) {
	rel, ok := strings.CutPrefix(strings.TrimSpace(s), "0::")
	if !ok || strings.Contains(rel, "\n") || !strings.HasPrefix(rel, "/") {
		return "", fmt.Errorf("/proc/self/cgroup is not a single cgroup v2 entry: %q", s)
	}
	return filepath.Join(CgroupRoot, rel), nil
}

// Setup builds the tree beside daemon/, which systemd has already put this
// process in, and removes sandbox cgroups left over from a crash.
func Setup() (*Tree, error) {
	self, err := OwnCgroup()
	if err != nil {
		return nil, err
	}
	if filepath.Base(self) != "daemon" {
		return nil, fmt.Errorf("running in %s, not in a daemon/ subgroup: start lightraild from lightraild.service (Delegate=cpu memory pids, DelegateSubgroup=daemon, §12.2)", self)
	}
	return setupAt(filepath.Dir(self))
}

func setupAt(unit string) (*Tree, error) {
	t := &Tree{Unit: unit, Daemon: filepath.Join(unit, "daemon"), Llama: &Cgroup{Path: filepath.Join(unit, "llama")}, Sandbox: filepath.Join(unit, "sandbox")}
	if err := enable(unit); err != nil {
		return nil, err
	}
	for _, d := range []string{t.Llama.Path, t.Sandbox} {
		if err := os.Mkdir(d, 0o755); err != nil && !errors.Is(err, os.ErrExist) {
			return nil, err
		}
	}
	if err := writeFile(filepath.Join(t.Llama.Path, "memory.swap.max"), "0"); err != nil {
		return nil, err
	}
	if err := enable(t.Sandbox); err != nil {
		return nil, err
	}
	if err := t.removeLeftovers(); err != nil {
		return nil, err
	}
	return t, nil
}

// enable turns on Controllers for the children of dir.
func enable(dir string) error {
	have, err := os.ReadFile(filepath.Join(dir, "cgroup.subtree_control"))
	if err != nil {
		return err
	}
	var add []string
	for _, c := range Controllers {
		if !strings.Contains(" "+strings.TrimSpace(string(have))+" ", " "+c+" ") {
			add = append(add, "+"+c)
		}
	}
	if len(add) == 0 {
		return nil
	}
	return writeFile(filepath.Join(dir, "cgroup.subtree_control"), strings.Join(add, " "))
}

// removeLeftovers kills and removes every sandbox/<id>/ (§9.3): a command
// running when the daemon died must not survive it.
func (t *Tree) removeLeftovers() error {
	entries, err := os.ReadDir(t.Sandbox)
	if err != nil {
		return err
	}
	var errs []error
	for _, e := range entries {
		if e.IsDir() {
			errs = append(errs, (&Cgroup{Path: filepath.Join(t.Sandbox, e.Name())}).Remove())
		}
	}
	return errors.Join(errs...)
}

// SetLlamaLow sets llama/'s memory.low, to the weights plus KV (§9.3).
func (t *Tree) SetLlamaLow(bytes uint64) error {
	return writeFile(filepath.Join(t.Llama.Path, "memory.low"), strconv.FormatUint(bytes, 10))
}

// Limits are a sandbox cgroup's settings (§9.3).
type Limits struct {
	MemMiB  int // memory.max; the profile's sandbox_mem_mib, 768 by default
	PidsMax int // pids.max; 256 by default
}

// DefaultLimits are §9.3's.
var DefaultLimits = Limits{MemMiB: 768, PidsMax: 256}

var commandID = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// NewSandbox makes sandbox/<id>/ with memory.max, no swap, memory.oom.group 1
// (an OOM kills the whole tree) and pids.max.
func (t *Tree) NewSandbox(id string, l Limits) (*Cgroup, error) {
	if !commandID.MatchString(id) {
		return nil, fmt.Errorf("command ID %q is not 1-64 letters, digits, '-' or '_'", id)
	}
	if l.MemMiB < 1 || l.PidsMax < 1 {
		return nil, fmt.Errorf("sandbox limits must be positive: %+v", l)
	}
	c := &Cgroup{Path: filepath.Join(t.Sandbox, id)}
	if err := os.Mkdir(c.Path, 0o755); err != nil {
		return nil, err
	}
	for _, f := range []struct{ name, value string }{
		{"memory.max", strconv.Itoa(l.MemMiB << 20)},
		{"memory.swap.max", "0"},
		{"memory.oom.group", "1"},
		{"pids.max", strconv.Itoa(l.PidsMax)},
	} {
		if err := writeFile(filepath.Join(c.Path, f.name), f.value); err != nil {
			_ = os.Remove(c.Path)
			return nil, err
		}
	}
	return c, nil
}

// Cgroup is one leaf cgroup that processes are started in.
type Cgroup struct {
	Path string
}

// Start starts cmd inside the cgroup with CLONE_INTO_CGROUP, so the child is
// in it from its first instruction and never runs in daemon/.
func (c *Cgroup) Start(cmd *exec.Cmd) error {
	fd, err := syscall.Open(c.Path, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return err
	}
	defer syscall.Close(fd)
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.UseCgroupFD = true
	cmd.SysProcAttr.CgroupFD = fd
	return cmd.Start()
}

// Kill kills every process in the cgroup with cgroup.kill and waits until it
// is empty.
func (c *Cgroup) Kill() error {
	if err := writeFile(filepath.Join(c.Path, "cgroup.kill"), "1"); err != nil {
		return err
	}
	return c.waitEmpty(10 * time.Second)
}

func (c *Cgroup) waitEmpty(timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		ev, err := readKeyed(filepath.Join(c.Path, "cgroup.events"))
		if err != nil {
			return err
		}
		if ev["populated"] == 0 {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("%s still has processes %s after cgroup.kill", c.Path, timeout)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// Remove kills what is left and removes the cgroup. A cgroup that is already
// gone is not an error.
func (c *Cgroup) Remove() error {
	if _, err := os.Stat(c.Path); errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err := c.Kill(); err != nil {
		return err
	}
	// The kernel may need a moment after the last exit before rmdir succeeds.
	var err error
	for range 100 {
		if err = os.Remove(c.Path); err == nil || errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if !errors.Is(err, syscall.EBUSY) {
			return err
		}
		time.Sleep(10 * time.Millisecond)
	}
	return err
}

// MemoryEvents reads memory.events.
func (c *Cgroup) MemoryEvents() (map[string]int64, error) {
	return readKeyed(filepath.Join(c.Path, "memory.events"))
}

// OOMKilled reports whether the kernel killed anything in the cgroup for
// exceeding memory.max: the distinction §9.4 reports as the command's own
// limit, not the host running low.
func (c *Cgroup) OOMKilled() (bool, error) {
	ev, err := c.MemoryEvents()
	if err != nil {
		return false, err
	}
	return ev["oom_kill"] > 0 || ev["oom_group_kill"] > 0, nil
}

// PeakMiB is memory.peak in MiB.
func (c *Cgroup) PeakMiB() (float64, error) {
	b, err := os.ReadFile(filepath.Join(c.Path, "memory.peak"))
	if err != nil {
		return 0, err
	}
	n, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
	return float64(n) / (1 << 20), err
}

// readKeyed reads a flat-keyed cgroup file such as memory.events.
func readKeyed(path string) (map[string]int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return parseKeyed(f)
}

func parseKeyed(r io.Reader) (map[string]int64, error) {
	m := map[string]int64{}
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		k, v, ok := strings.Cut(strings.TrimSpace(sc.Text()), " ")
		if !ok {
			continue
		}
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("%q: %w", sc.Text(), err)
		}
		m[k] = n
	}
	return m, sc.Err()
}

func writeFile(path, v string) error {
	if err := os.WriteFile(path, []byte(v), 0); err != nil {
		return fmt.Errorf("write %q to %s: %w", v, path, err)
	}
	return nil
}
