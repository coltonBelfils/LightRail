package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	llamaServer = "/usr/local/bin/llama-server"
	modelsDir   = "/var/lib/lightrail/models"
	kvSlotsDir  = "/var/lib/lightrail/kv_slots"
)

// CacheSettings are a model profile's KV cache flags (§4.1 item 1).
type CacheSettings struct {
	FlashAttn    string // on or off
	TypeK, TypeV string // --cache-type-k, --cache-type-v
	UBatch       int    // -ub; 0 leaves llama-server's default
}

// ServerOptions are the per-run llama-server settings; the rest are §4.1's.
type ServerOptions struct {
	Port, Ctx, Threads, ThreadsBatch int
	Cache                            CacheSettings // empty fields: §4.1's q8_0 and on
	Checkpoints                      string        // --ctx-checkpoints; empty: §4.1's 2
	Extra                            []string      // e.g. --swa-full; never a flag set above
	Spec                             []string      // speculative flags; empty: §4.1's --spec-type none
	CgroupDir                        string        // start llama-server in this cgroup (CLONE_INTO_CGROUP, §9.3)
}

// override returns c with the fields set in o replacing its own.
func (c CacheSettings) override(o CacheSettings) CacheSettings {
	if o.FlashAttn != "" {
		c.FlashAttn = o.FlashAttn
	}
	if o.TypeK != "" {
		c.TypeK = o.TypeK
	}
	if o.TypeV != "" {
		c.TypeV = o.TypeV
	}
	if o.UBatch > 0 {
		c.UBatch = o.UBatch
	}
	return c
}

// withDefaults fills the fields a profile left empty.
func (c CacheSettings) withDefaults() CacheSettings {
	if c.FlashAttn == "" {
		c.FlashAttn = "on"
	}
	if c.TypeK == "" {
		c.TypeK = "q8_0"
	}
	if c.TypeV == "" {
		c.TypeV = "q8_0"
	}
	return c
}

// Server is a llama-server process started with the §4.1 flags.
type Server struct {
	URL    string
	args   []string
	cgroup string
	log    *os.File
	cmd    *exec.Cmd
	done   chan error
}

func NewServer(modelPath, logPath string, o ServerOptions) (*Server, error) {
	log, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	c := o.Cache.withDefaults()
	checkpoints := o.Checkpoints
	if checkpoints == "" {
		checkpoints = "2"
	}
	args := []string{
		"--host", "127.0.0.1", "--port", strconv.Itoa(o.Port),
		"-m", modelPath, "-c", strconv.Itoa(o.Ctx),
		"-t", strconv.Itoa(o.Threads), "-tb", strconv.Itoa(o.ThreadsBatch),
		"--parallel", "1",
		"--load-mode", "none",
		"--cache-type-k", c.TypeK, "--cache-type-v", c.TypeV, "--flash-attn", c.FlashAttn,
		"--cache-ram", "0",
		"--ctx-checkpoints", checkpoints,
		"--slot-save-path", kvSlotsDir,
	}
	if len(o.Spec) > 0 {
		args = append(args, o.Spec...)
	} else {
		args = append(args, "--spec-type", "none")
	}
	if c.UBatch > 0 {
		args = append(args, "-ub", strconv.Itoa(c.UBatch))
	}
	return &Server{
		URL:    fmt.Sprintf("http://127.0.0.1:%d", o.Port),
		args:   append(args, o.Extra...),
		log:    log,
		cgroup: o.CgroupDir,
	}, nil
}

// Start launches the server and waits until /health reports ok.
func (s *Server) Start(ctx context.Context, c *Client, timeout time.Duration) (time.Duration, error) {
	fmt.Fprintln(s.log, llamaServer, strings.Join(s.args, " "))
	s.cmd = exec.Command(llamaServer, s.args...)
	s.cmd.Stdout, s.cmd.Stderr = s.log, s.log
	if s.cgroup != "" {
		fd, err := syscall.Open(s.cgroup, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_CLOEXEC, 0)
		if err != nil {
			return 0, err
		}
		defer syscall.Close(fd)
		s.cmd.SysProcAttr = &syscall.SysProcAttr{UseCgroupFD: true, CgroupFD: fd}
	}
	if err := s.cmd.Start(); err != nil {
		return 0, err
	}
	s.done = make(chan error, 1)
	go func() { s.done <- s.cmd.Wait() }()

	start := time.Now()
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for time.Since(start) < timeout {
		select {
		case err := <-s.done:
			s.done <- err // for Stop
			return 0, fmt.Errorf("llama-server exited (%v); see %s", err, s.log.Name())
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-tick.C:
		}
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		err := c.Health(hctx)
		cancel()
		if err == nil {
			return time.Since(start), nil
		}
	}
	return 0, fmt.Errorf("llama-server not healthy after %s", timeout)
}

// PID is the llama-server process ID, or 0 before Start.
func (s *Server) PID() int {
	if s.cmd == nil || s.cmd.Process == nil {
		return 0
	}
	return s.cmd.Process.Pid
}

// Stop ends the server: SIGTERM, then SIGKILL after 30 s.
func (s *Server) Stop() {
	defer s.log.Close()
	if s.cmd == nil || s.cmd.Process == nil {
		return
	}
	_ = s.cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-s.done:
	case <-time.After(30 * time.Second):
		_ = s.cmd.Process.Kill()
		<-s.done
	}
}
