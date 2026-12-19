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

// ServerOptions are the per-run llama-server settings; the rest are §4.1's.
type ServerOptions struct {
	Port, Ctx, Threads, ThreadsBatch int
	Extra                            []string // e.g. --swa-full
}

// Server is a llama-server process started with the §4.1 flags.
type Server struct {
	URL  string
	args []string
	log  *os.File
	cmd  *exec.Cmd
	done chan error
}

func NewServer(modelPath, logPath string, o ServerOptions) (*Server, error) {
	log, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	args := []string{
		"--host", "127.0.0.1", "--port", strconv.Itoa(o.Port),
		"-m", modelPath, "-c", strconv.Itoa(o.Ctx),
		"-t", strconv.Itoa(o.Threads), "-tb", strconv.Itoa(o.ThreadsBatch),
		"--parallel", "1",
		"--load-mode", "none",
		"--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
		"--cache-ram", "0",
		"--ctx-checkpoints", "2",
		"--slot-save-path", kvSlotsDir,
		"--spec-type", "none",
	}
	return &Server{
		URL:  fmt.Sprintf("http://127.0.0.1:%d", o.Port),
		args: append(args, o.Extra...),
		log:  log,
	}, nil
}

// Start launches the server and waits until /health reports ok.
func (s *Server) Start(ctx context.Context, c *Client, timeout time.Duration) (time.Duration, error) {
	fmt.Fprintln(s.log, llamaServer, strings.Join(s.args, " "))
	s.cmd = exec.Command(llamaServer, s.args...)
	s.cmd.Stdout, s.cmd.Stderr = s.log, s.log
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
