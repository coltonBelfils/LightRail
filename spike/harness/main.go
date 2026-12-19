// Command harness is the Layer 0 spike harness (spec §4.1, §4.4, §13).
// Throwaway code: Layer 1's internal/llama replaces it, and its stream
// handling (collector) is the part meant to carry over.
//
// It drives the pinned llama-server through an append-only token-ID
// conversation: every request's prompt is the previous request's prompt plus
// new token IDs at the end. Delimiters are tokenized with parse_special true;
// message text, which stands for untrusted repository content, with false.
//
// Run it on lenovo-llm as user lightrail. make test-host leaves a copy of the
// tree in ~/lightrail-build there:
//
//	cd ~/lightrail-build && go run ./spike/harness -model qwen3-coder -out ~/spike/logs
//	cd ~/lightrail-build && go run ./spike/harness -model gpt-oss -out ~/spike/logs
//
// It starts llama-server with the §4.1 flags (or uses -url), runs -turns
// turns and writes, under -out:
//
//	<model>-<stamp>.turns.jsonl   one line per turn
//	<model>-<stamp>.chunks.jsonl  every raw stream chunk, with its turn
//	<model>-<stamp>.server.log    llama-server output
package main

import (
	"context"
	"flag"
	"fmt"
	"maps"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "harness:", err)
		os.Exit(1)
	}
}

func run() error {
	names := slices.Sorted(maps.Keys(profiles))
	model := flag.String("model", "", "model profile: "+strings.Join(names, ", "))
	out := flag.String("out", "", "directory for the logs")
	url := flag.String("url", "", "use a running llama-server instead of starting one")
	turns := flag.Int("turns", len(userTurns), "number of turns (at most 10)")
	o := ServerOptions{}
	flag.IntVar(&o.Port, "port", 8081, "llama-server port")
	flag.IntVar(&o.Ctx, "ctx", 16384, "context size")
	flag.IntVar(&o.Threads, "threads", 4, "generation threads (-t)")
	flag.IntVar(&o.ThreadsBatch, "threads-batch", 8, "prefill threads (-tb)")
	think := flag.Int("think", 250, "MaxThinkTokens (ACT phase: 250)")
	action := flag.Int("action", 512, "MaxActionTokens")
	flag.Func("server-arg", "extra llama-server flag, repeatable (e.g. -server-arg=--swa-full)", func(v string) error {
		o.Extra = append(o.Extra, v)
		return nil
	})
	flag.Parse()

	p, ok := profiles[*model]
	if !ok || *out == "" || *turns < 1 || *turns > len(userTurns) {
		flag.Usage()
		return fmt.Errorf("need -model (%s), -out and 1 <= -turns <= %d", strings.Join(names, ", "), len(userTurns))
	}
	if err := os.MkdirAll(*out, 0o750); err != nil {
		return err
	}
	stem := filepath.Join(*out, *model+"-"+time.Now().Format("20060102T150405"))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	client := &Client{URL: *url, HTTP: &http.Client{Timeout: 30 * time.Minute}}
	if *url == "" {
		srv, err := NewServer(filepath.Join(modelsDir, p.File), stem+".server.log", o)
		if err != nil {
			return err
		}
		defer srv.Stop()
		client.URL = srv.URL
		fmt.Printf("loading %s ...\n", p.File)
		took, err := srv.Start(ctx, client, 10*time.Minute)
		if err != nil {
			return err
		}
		fmt.Printf("healthy after %.0f s\n", took.Seconds())
	}

	turnLog, err := os.Create(stem + ".turns.jsonl")
	if err != nil {
		return err
	}
	defer turnLog.Close()
	chunkLog, err := os.Create(stem + ".chunks.jsonl")
	if err != nil {
		return err
	}
	defer chunkLog.Close()

	s, err := NewSession(ctx, client, p, chunkLog)
	if err != nil {
		return err
	}
	if err := s.OpenConversation(ctx); err != nil {
		return err
	}
	for i, msg := range userTurns[:*turns] {
		if err := s.AddUser(ctx, msg); err != nil {
			return err
		}
		t, err := s.Generate(ctx, i+1, *think, *action)
		if err != nil {
			return fmt.Errorf("turn %d: %w", i+1, err)
		}
		if err := s.CloseAssistant(ctx); err != nil {
			return err
		}
		line, err := MarshalLine(t)
		if err != nil {
			return err
		}
		if _, err := turnLog.Write(line); err != nil {
			return err
		}
		tail := t.Text
		if r := []rune(tail); len(r) > 80 {
			tail = string(r[len(r)-80:])
		}
		fmt.Printf("turn %2d: new %5d prompt_n %5d cache_n %5d gen %4d stop %s reuse_ok %v %.1f tok/s | %q\n",
			t.Turn, t.NewTokens, t.PromptN, t.CacheN, t.NTokens, t.StopType, t.ReuseOK, t.PredictedPerSecond, tail)
	}
	fmt.Printf("wrote %s.turns.jsonl\n", stem)
	return nil
}
