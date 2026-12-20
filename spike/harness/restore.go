package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

// Restore mode (-restore): Question 2 (§13 item 0.2). Does restoring a saved
// slot avoid re-reading the prompt? Only the next /completion's prompt_n
// counts: a restore can report success and still be dropped, for example on
// a sliding-window model.
//
//  1. Zone 1: the system message carries a task frame (the first -context
//     part). Prefill it, save the slot, chat on past it, restore, and append a
//     compaction-like block (§5.1 compaction, §5.2 focus frames).
//  2. Pause for chat (§8.3): grow the run to -preempt-ctx tokens, save, let an
//     unrelated chat take the slot, restore, and go on.
//  3. Restart (§8.4): restart llama-server, drop the file from the page
//     cache, restore and go on.

// SlotStep is one line of the .slots.jsonl log.
type SlotStep struct {
	Step    string  `json:"step"`
	Action  string  `json:"action"`
	File    string  `json:"file"`
	Tokens  int     `json:"tokens"` // n_saved or n_restored
	Bytes   int64   `json:"bytes"`  // n_written or n_read
	FileMiB float64 `json:"file_mib"`
	MS      float64 `json:"ms"`      // the server's save_ms or restore_ms
	WallMS  float64 `json:"wall_ms"` // the whole HTTP call
	Cold    bool    `json:"cold,omitempty"`
}

type restoreRun struct {
	client      *Client
	profile     Profile
	tag         string // file name prefix, unique per run
	think       int
	action      int
	preemptCtx  int
	restart     func() error
	writeTurn   func(Turn) error
	slotLog     io.Writer
	chunkLog    io.Writer
	n           int // requests sent
	restoredLen int // n_restored of the latest restore, for the next turn
}

func (r *restoreRun) generate(ctx context.Context, s *Session, step string) error {
	r.n++
	t, err := s.Generate(ctx, r.n, r.think, r.action)
	if err != nil {
		return fmt.Errorf("%s: %w", step, err)
	}
	t.Step, t.Restored = step, r.restoredLen
	r.restoredLen = 0
	if s.NPredict == 0 {
		if err := s.CloseAssistant(ctx); err != nil {
			return err
		}
	}
	return r.writeTurn(t)
}

func (r *restoreRun) slot(ctx context.Context, step, action, file string, cold bool) error {
	path := filepath.Join(kvSlotsDir, file)
	if cold {
		if err := dropFromPageCache(path); err != nil {
			return err
		}
		if out, err := exec.Command("fincore", path).CombinedOutput(); err == nil {
			fmt.Printf("%s", out)
		}
	}
	start := time.Now()
	res, err := r.client.Slot(ctx, action, file)
	if err != nil {
		return fmt.Errorf("%s: %w", step, err)
	}
	st := SlotStep{Step: step, Action: action, File: file, Cold: cold,
		WallMS: float64(time.Since(start).Microseconds()) / 1000}
	if action == "save" {
		st.Tokens, st.Bytes, st.MS = res.NSaved, res.NWritten, res.Timings.SaveMS
	} else {
		st.Tokens, st.Bytes, st.MS = res.NRestored, res.NRead, res.Timings.RestoreMS
		r.restoredLen = res.NRestored
	}
	if fi, err := os.Stat(path); err == nil {
		st.FileMiB = float64(fi.Size()) / (1 << 20)
	}
	line, err := MarshalLine(st)
	if err != nil {
		return err
	}
	if _, err := r.slotLog.Write(line); err != nil {
		return err
	}
	fmt.Printf("%-22s %-7s %5d tokens %7.1f MiB server %7.1f ms wall %7.1f ms cold %v\n",
		step, action, st.Tokens, st.FileMiB, st.MS, st.WallMS, cold)
	return nil
}

func (r *restoreRun) run(ctx context.Context, parts []string) error {
	if len(parts) < 3 {
		return fmt.Errorf("-restore needs at least 3 -context parts, got %d", len(parts))
	}
	s, err := NewSession(ctx, r.client, r.profile, r.chunkLog)
	if err != nil {
		return err
	}
	s.System = systemText + "\n\n# Task frame\n\n" + parts[0]
	if err := s.OpenConversation(ctx); err != nil {
		return err
	}
	zone1 := s.Len()

	// 1. Zone 1.
	s.Free, s.NPredict = true, 1
	err = r.generate(ctx, s, "prefill-zone1")
	s.Free, s.NPredict = false, 0
	if err != nil {
		return err
	}
	if err := s.Reset(zone1); err != nil {
		return err
	}
	zfile := r.tag + "-zone1.bin"
	if err := r.slot(ctx, "save-zone1", "save", zfile, false); err != nil {
		return err
	}
	for i, m := range []string{userTurns[0], parts[1], userTurns[3]} {
		if err := s.AddUser(ctx, m); err != nil {
			return err
		}
		if err := r.generate(ctx, s, fmt.Sprintf("log-%d", i+1)); err != nil {
			return err
		}
	}
	if err := r.slot(ctx, "restore-zone1", "restore", zfile, false); err != nil {
		return err
	}
	if err := s.Reset(zone1); err != nil {
		return err
	}
	if err := s.AddUser(ctx, compactionBlock); err != nil {
		return err
	}
	if err := r.generate(ctx, s, "after-zone1-restore"); err != nil {
		return err
	}

	// 2. Pause for chat.
	for i := 2; i < len(parts) && s.Len() < r.preemptCtx; i++ {
		if err := s.AddUser(ctx, parts[i]); err != nil {
			return err
		}
		if err := r.generate(ctx, s, fmt.Sprintf("grow-%d", i)); err != nil {
			return err
		}
	}
	runLen := s.Len()
	rfile := r.tag + "-run.bin"
	if err := r.slot(ctx, "save-run", "save", rfile, false); err != nil {
		return err
	}
	chat, err := NewSession(ctx, r.client, r.profile, r.chunkLog)
	if err != nil {
		return err
	}
	if err := chat.OpenConversation(ctx); err != nil {
		return err
	}
	if err := chat.AddUser(ctx, "In one sentence, what is a goroutine?"); err != nil {
		return err
	}
	if err := r.generate(ctx, chat, "chat"); err != nil {
		return err
	}
	if err := r.slot(ctx, "restore-run", "restore", rfile, false); err != nil {
		return err
	}
	if err := s.AddUser(ctx, userTurns[4]); err != nil {
		return err
	}
	if err := r.generate(ctx, s, "after-run-restore"); err != nil {
		return err
	}

	// 3. Restart, then a restore read from disk.
	if err := r.restart(); err != nil {
		return err
	}
	if err := r.slot(ctx, "restore-after-restart", "restore", rfile, true); err != nil {
		return err
	}
	if err := s.Reset(runLen); err != nil {
		return err
	}
	if err := s.AddUser(ctx, userTurns[6]); err != nil {
		return err
	}
	return r.generate(ctx, s, "after-restart-restore")
}

// compactionBlock stands in for §5.1's compaction block: registers,
// tombstones and the last turns, appended right after Zone 1.
const compactionBlock = `[Compacted history]
plan: 1. reverse a string in Python  2. write a Go signature for summing ints  3. review the task frame
interfaces: func Sum(nums []int) int
invariants: answers stay under 60 words
graveyard: (none)
Turn 1 (tombstone): answered with s[::-1].
Turn 2 (tombstone): reviewed the next part of the file.
Turn 3 (tombstone): gave the Go signature.
Continue: in one sentence, what is the riskiest part of the task frame?`

// dropFromPageCache flushes path and asks the kernel to drop its cached
// pages, so the next read comes from disk.
func dropFromPageCache(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := f.Sync(); err != nil {
		return err
	}
	const posixFadvDontneed = 4
	if _, _, e := syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, posixFadvDontneed, 0, 0); e != 0 {
		return fmt.Errorf("fadvise %s: %w", path, e)
	}
	return nil
}
