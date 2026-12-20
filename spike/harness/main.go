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
//
// Long-context mode: -context takes files (globs allowed, repeatable) and
// sends them in parts of -chunk-bytes, one per turn, asking for a free-text
// review without the action grammar, until the next turn would not fit in
// -ctx. Each turn logs MemAvailable and the CPU package temperature:
//
//	go run ./spike/harness -model qwen3-coder -out ~/spike/logs -context 'internal/*/*.go'
//
// Rewind check (§13 item 0.1, §4.4): -rewind-at N adds, before turn N, a
// free-text turn cut off at -rewind-predict tokens, then resends its pre-turn
// prompt plus the truncation notice. That request's prompt_n shows whether
// the server rewound its cache or re-read the prompt; -ctx-checkpoints 0 is
// the control for sliding-window models:
//
//	go run ./spike/harness -model gpt-oss -out ~/spike/logs/q1 -rewind-at 6
//
// Restore check (§13 item 0.2): -restore saves slot 0 after a Zone 1-sized
// prompt, chats on, restores and appends; then pauses a ~6k-token run for an
// unrelated chat; then restarts llama-server and restores from disk. Each
// restore is judged by the next request's prompt_n (see restore.go):
//
//	go run ./spike/harness -model gpt-oss -out ~/spike/logs/q2 -restore -chunk-bytes 8000 -context 'internal/*/*.go'
//
// Token check (§13 item 0.3, Question 3a): -scan tokenizes every special
// token's text, and some adversarial texts, as untrusted text, with
// parse_special false and with SafeTokenizer, and exits. -safe uses
// SafeTokenizer for a conversation's untrusted text; -turn-set unicode makes
// the model write emoji and CJK, whose IDs the stream drops and the
// collector repairs:
//
//	go run ./spike/harness -model gpt-oss -out ~/spike/logs/q3 -scan
//	go run ./spike/harness -model gpt-oss -out ~/spike/logs/q3 -safe -turn-set unicode
//
// Think-cap check (§13 item 0.3, Question 3b): -thinkcap runs one-request
// probes with a canary grammar that proves whether the grammar was active:
// a forced budget, a skipped analysis or thinking block, an unarmed start
// tag (and its guard), a prefilled start tag, zero-think turns, and the
// trigger rate with and without a <|constrain|> ban (gpt-oss):
//
//	go run ./spike/harness -model gpt-oss -out ~/spike/logs/q3b -thinkcap
//	go run ./spike/harness -model glm -out ~/spike/logs/q3b -thinkcap
//
// Memory check (§13 item 0.4, Question 4): -memprobe fills the context,
// runs a 768 MiB helper in a sandbox cgroup and saves the slot, sampling
// MemAvailable, the cgroups and PSI. It must run in a delegated unit like
// §12.2's lightraild.service; spike/q4-run.sh starts one:
//
//	spike/q4-run.sh lr-q4-qwen -memprobe -model qwen3-coder -context LIGHTRAIL_SPEC.md -chunk-bytes 12000
//
// Speed check (§13 item 0.5, Question 5): -speed restarts llama-server for
// each -modes entry (--spec-type), keeps it generating for -warmup (first
// mode) or -rewarm, then times three edit actions under an edit grammar
// and the ACT reasoning budget, logging CPU clock and temperature:
//
//	go run ./spike/harness -model qwen3-coder -out ~/spike/logs/q5 -speed -action 1024
//
// A profile's cache settings replace §4.1's (qwen3-coder: flash attention
// off, f16 V cache, -ub 128), and -fa, -ctk, -ctv and -ub override the
// profile. Each flag is passed once: llama-server deprecates repeats. For
// example, LTRL-245's other run: -fa on -ctv q4_0 -ub 256.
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
	turns := flag.Int("turns", 0, "number of turns (default: all)")
	modelFile := flag.String("model-file", "", "GGUF path instead of the profile's file in "+modelsDir)
	var contextFiles []string
	flag.Func("context", "long-context mode: files to review, globs allowed, repeatable", func(v string) error {
		contextFiles = append(contextFiles, v)
		return nil
	})
	chunkBytes := flag.Int("chunk-bytes", 5000, "long-context mode: bytes of file per turn (about 1,400 tokens)")
	o := ServerOptions{}
	flag.IntVar(&o.Port, "port", 8081, "llama-server port")
	flag.IntVar(&o.Ctx, "ctx", 16384, "context size")
	flag.IntVar(&o.Threads, "threads", 8, "generation threads (-t); 8 measured faster than 4 (§4.1)")
	flag.IntVar(&o.ThreadsBatch, "threads-batch", 8, "prefill threads (-tb)")
	think := flag.Int("think", 250, "MaxThinkTokens (ACT phase: 250)")
	action := flag.Int("action", 512, "MaxActionTokens")
	flag.StringVar(&o.Cache.FlashAttn, "fa", "", "override the profile's --flash-attn (on, off)")
	flag.StringVar(&o.Cache.TypeK, "ctk", "", "override the profile's --cache-type-k")
	flag.StringVar(&o.Cache.TypeV, "ctv", "", "override the profile's --cache-type-v")
	flag.IntVar(&o.Cache.UBatch, "ub", 0, "override the profile's -ub")
	flag.StringVar(&o.Checkpoints, "ctx-checkpoints", "2", "llama-server --ctx-checkpoints (§4.1: 2)")
	rewindAt := flag.Int("rewind-at", 0, "before this turn, add a free-text turn cut off at -rewind-predict, then rewind it (§4.4)")
	rewindPredict := flag.Int("rewind-predict", 800, "n_predict of the turn -rewind-at cuts off")
	restore := flag.Bool("restore", false, "Question 2: save and restore slot files (needs -context with 3 or more parts)")
	preemptCtx := flag.Int("preempt-ctx", 6000, "-restore: grow the run to this many tokens before the pause-for-chat save")
	scan := flag.Bool("scan", false, "Question 3a: tokenize every special token's text as untrusted text, then exit")
	safe := flag.Bool("safe", false, "tokenize untrusted text with SafeTokenizer (Question 3a)")
	turnSet := flag.String("turn-set", "default", "user turns: default, or unicode (emoji, CJK, quoted delimiters)")
	thinkcap := flag.Bool("thinkcap", false, "Question 3b: run the think-cap probes (gpt-oss, glm), then exit")
	probe := flag.String("probe", "", "-thinkcap: run only the probes whose name starts with this")
	memprobe := flag.Bool("memprobe", false, "Question 4: peak memory at full context with a 768 MiB sandbox command (run in a delegated unit; see memprobe.go)")
	sandboxMiB := flag.Int("sandbox-mib", 768, "-memprobe: the helper's cgroup memory.max, which it fills")
	hold := flag.Duration("hold", time.Minute, "-memprobe: how long the first helper holds its memory")
	speed := flag.Bool("speed", false, "Question 5: heat-soaked speeds per --spec-type (see speed.go)")
	modes := flag.String("modes", "none,ngram-cache,ngram-simple,ngram-mod,ngram-mod-short", "-speed: speculative modes, in order")
	warmup := flag.Duration("warmup", 5*time.Minute, "-speed: continuous generation before the first mode")
	rewarm := flag.Duration("rewarm", time.Minute, "-speed: continuous generation after each restart")
	rescore := flag.String("rescore", "", "-speed: re-check the edits in this .speed.jsonl, then exit")
	touchMiB := flag.Int("touch-mib", 0, "internal: run as -memprobe's helper")
	flag.Func("server-arg", "extra llama-server flag, repeatable (e.g. -server-arg=--swa-full)", func(v string) error {
		o.Extra = append(o.Extra, v)
		return nil
	})
	flag.Parse()
	if *touchMiB > 0 {
		return touchMain(*touchMiB)
	}

	p, ok := profiles[*model]
	msgs := userTurns
	switch *turnSet {
	case "default":
	case "unicode":
		msgs = unicodeTurns
	default:
		return fmt.Errorf("-turn-set %q: want default or unicode", *turnSet)
	}
	if len(contextFiles) > 0 {
		paths, err := expandPaths(contextFiles)
		if err != nil {
			return err
		}
		if msgs, err = contextTurns(paths, *chunkBytes); err != nil {
			return err
		}
	}
	if *turns == 0 {
		*turns = len(msgs)
	}
	if !ok || *out == "" || *turns < 1 || *turns > len(msgs) {
		flag.Usage()
		return fmt.Errorf("need -model (%s), -out and 1 <= -turns <= %d", strings.Join(names, ", "), len(msgs))
	}
	o.Cache = p.Cache.override(o.Cache)
	if *modelFile != "" {
		p.File = *modelFile
	} else {
		p.File = filepath.Join(modelsDir, p.File)
	}
	if err := os.MkdirAll(*out, 0o750); err != nil {
		return err
	}
	stem := filepath.Join(*out, *model+"-"+time.Now().Format("20060102T150405"))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	client := &Client{URL: *url, HTTP: &http.Client{Timeout: 30 * time.Minute}}
	var srv *Server
	starts := 0
	start := func() error {
		name := stem + ".server.log"
		if starts++; starts > 1 {
			name = fmt.Sprintf("%s.server%d.log", stem, starts)
		}
		var err error
		if srv, err = NewServer(p.File, name, o); err != nil {
			return err
		}
		client.URL = srv.URL
		fmt.Printf("loading %s ...\n", p.File)
		took, err := srv.Start(ctx, client, 10*time.Minute)
		if err != nil {
			return err
		}
		fmt.Printf("healthy after %.0f s\n", took.Seconds())
		return nil
	}
	if *rescore != "" {
		return rescoreSpeed(p, *rescore)
	}
	if *speed {
		if *url != "" {
			return fmt.Errorf("-speed restarts llama-server per mode, so it cannot use -url")
		}
		ms, err := specModesFrom(*modes)
		if err != nil {
			return err
		}
		speedLog, err := os.Create(stem + ".speed.jsonl")
		if err != nil {
			return err
		}
		defer speedLog.Close()
		chunkLog, err := os.Create(stem + ".chunks.jsonl")
		if err != nil {
			return err
		}
		defer chunkLog.Close()
		r := &speedRun{client: client, profile: p, opts: o, stem: stem, modes: ms,
			warmup: *warmup, rewarm: *rewarm, think: *think, action: *action, log: speedLog, chunkLg: chunkLog}
		if err := r.run(ctx); err != nil {
			return err
		}
		fmt.Printf("wrote %s.speed.jsonl and .heat.jsonl\n", stem)
		return nil
	}
	if *memprobe {
		if *url != "" || len(contextFiles) == 0 {
			return fmt.Errorf("-memprobe starts its own llama-server and needs -context")
		}
		tree, err := setupCgroups()
		if err != nil {
			return err
		}
		o.CgroupDir = tree.llama
		if srv, err = NewServer(p.File, stem+".server.log", o); err != nil {
			return err
		}
		defer srv.Stop()
		client.URL = srv.URL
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
		r := &memRun{client: client, profile: p, tree: tree, srv: srv, ctxSize: o.Ctx, parts: msgs,
			tag: filepath.Base(stem), stem: stem, chunkLog: chunkLog, sandbox: *sandboxMiB, hold: *hold,
			turnLog: func(t Turn) error {
				line, err := MarshalLine(t)
				if err != nil {
					return err
				}
				_, err = turnLog.Write(line)
				fmt.Printf("turn %2d: ctx %5d new %5d prompt_n %5d gen %3d %.1f/%.1f tok/s\n",
					t.Turn, t.PromptLen, t.NewTokens, t.PromptN, t.NTokens, t.PromptPerSecond, t.PredictedPerSecond)
				return err
			}}
		return r.run(ctx)
	}
	if *url == "" {
		defer func() { srv.Stop() }()
		if err := start(); err != nil {
			return err
		}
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

	var vocab *Vocab
	if *scan || *safe {
		if vocab, err = ReadVocab(p.File); err != nil {
			return err
		}
	}
	if *thinkcap {
		capLog, err := os.Create(stem + ".thinkcap.jsonl")
		if err != nil {
			return err
		}
		defer capLog.Close()
		r := &thinkcapRun{client: client, profile: p, action: *action, log: capLog, chunkLog: chunkLog, only: *probe}
		if err := r.run(ctx); err != nil {
			return err
		}
		fmt.Printf("wrote %s.thinkcap.jsonl\n", stem)
		return nil
	}
	if *scan {
		scanLog, err := os.Create(stem + ".scan.jsonl")
		if err != nil {
			return err
		}
		defer scanLog.Close()
		if err := runScan(ctx, client, vocab, scanLog); err != nil {
			return err
		}
		fmt.Printf("wrote %s.scan.jsonl\n", stem)
		return nil
	}
	s, err := NewSession(ctx, client, p, chunkLog)
	if err != nil {
		return err
	}
	if *safe {
		s.Safe = NewSafeTokenizer(client, vocab.Specials())
	}
	long := len(contextFiles) > 0
	if long {
		s.System, s.Free = reviewSystemText, true
	}
	if err := s.OpenConversation(ctx); err != nil {
		return err
	}
	write := func(t Turn) error {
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
		host := ""
		if t.Host != nil {
			host = fmt.Sprintf(" avail %d MiB %d C", t.Host.MemAvailableMiB, t.Host.PkgTempC)
		}
		mark := ""
		if t.Rewind {
			mark = " REWIND"
		}
		if t.Step != "" {
			mark = " " + t.Step
		}
		fmt.Printf("turn %2d%s: ctx %5d new %5d prompt_n %5d cache_n %5d gen %4d stop %s reuse_ok %v %.1f/%.1f tok/s%s | %q\n",
			t.Turn, mark, t.PromptLen, t.NewTokens, t.PromptN, t.CacheN, t.NTokens, t.StopType, t.ReuseOK,
			t.PromptPerSecond, t.PredictedPerSecond, host, tail)
		return nil
	}
	if *restore {
		if *url != "" {
			return fmt.Errorf("-restore restarts llama-server, so it cannot use -url")
		}
		slotLog, err := os.Create(stem + ".slots.jsonl")
		if err != nil {
			return err
		}
		defer slotLog.Close()
		r := &restoreRun{
			client: client, profile: p, tag: filepath.Base(stem),
			think: *think, action: *action, preemptCtx: *preemptCtx,
			restart: func() error {
				srv.Stop()
				return start()
			},
			writeTurn: write, slotLog: slotLog, chunkLog: chunkLog,
		}
		if err := r.run(ctx, msgs); err != nil {
			return err
		}
		fmt.Printf("wrote %s.turns.jsonl and .slots.jsonl\n", stem)
		return nil
	}
	n := 0 // requests sent
	for i, msg := range msgs[:*turns] {
		if i+1 == *rewindAt {
			// §4.4's truncation rule: a free-text turn cut off at
			// -rewind-predict, then the pre-turn prompt plus the notice.
			if err := s.AddUser(ctx, longRequest); err != nil {
				return err
			}
			pre := s.Len()
			free := s.Free
			s.Free, s.NPredict = true, *rewindPredict
			n++
			t, err := s.Generate(ctx, n, *think, *action)
			s.Free, s.NPredict = free, 0
			if err != nil {
				return fmt.Errorf("turn %d: %w", n, err)
			}
			if err := write(t); err != nil {
				return err
			}
			if !t.Truncated {
				fmt.Printf("turn %d stopped (%s) before n_predict %d: no rewind to test\n", n, t.StopType, *rewindPredict)
			}
			if err := s.Rewind(ctx, pre); err != nil {
				return err
			}
			n++
			if t, err = s.Generate(ctx, n, *think, *action); err != nil {
				return fmt.Errorf("turn %d: %w", n, err)
			}
			t.Rewind = true
			if err := s.CloseAssistant(ctx); err != nil {
				return err
			}
			if err := write(t); err != nil {
				return err
			}
		}
		if err := s.AddUser(ctx, msg); err != nil {
			return err
		}
		if long && s.Len()+*think+*action > o.Ctx {
			fmt.Printf("stopping before turn %d: %d prompt tokens + %d to generate would pass -ctx %d\n",
				n+1, s.Len(), *think+*action, o.Ctx)
			break
		}
		n++
		t, err := s.Generate(ctx, n, *think, *action)
		if err != nil {
			return fmt.Errorf("turn %d: %w", n, err)
		}
		if long {
			h, err := readHost("/")
			if err != nil {
				return err
			}
			t.Host = &h
		}
		if err := s.CloseAssistant(ctx); err != nil {
			return err
		}
		if err := write(t); err != nil {
			return err
		}
	}
	fmt.Printf("wrote %s.turns.jsonl\n", stem)
	return nil
}
