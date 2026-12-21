package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/coltonBelfils/lightrail/internal/api"
)

const modelUsage = `usage:
  lr model list
  lr model status
  lr model onboard <file.gguf> [--id ID] [--min-ctx N] [--allow-small-ctx] [--wait]
  lr model tune <id> [--wait]
  lr model activate <id> [--secondary]

onboard stores two profiles, ID-speed and ID-accuracy (ID defaults to the
file name without .gguf); activate and tune take a profile's id.
These talk to lightraild on loopback only, so run them on lenovo-llm.`

// client talks to lightraild's admin routes (§11.5).
type client struct {
	base   string
	http   *http.Client
	stdout io.Writer
	poll   time.Duration
}

// apiError is a refusal from lightraild.
type apiError struct {
	status int
	msg    string
}

func (e *apiError) Error() string { return e.msg }

func (c *client) do(method, path string, body, out any) error {
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return err
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, c.base+path, rd)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return fmt.Errorf("lightraild at %s: %w (is it running? these commands work only on the box)", c.base, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode >= 300 {
		var e api.ErrorResponse
		if json.Unmarshal(data, &e) == nil && e.Error != nil {
			return &apiError{resp.StatusCode, e.Error.Message}
		}
		return &apiError{resp.StatusCode, fmt.Sprintf("lightraild: %s", resp.Status)}
	}
	if out != nil {
		return json.Unmarshal(data, out)
	}
	return nil
}

func runModel(args []string, stdout, stderr io.Writer, base string) int {
	return runModelWith(args, stdout, stderr, base, 10*time.Second)
}

func runModelWith(args []string, stdout, stderr io.Writer, base string, poll time.Duration) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, modelUsage)
		return 2
	}
	c := &client{base: strings.TrimRight(base, "/"), http: &http.Client{Timeout: 30 * time.Second}, stdout: stdout, poll: poll}
	fs := flag.NewFlagSet("lr model "+args[0], flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	id := fs.String("id", "", "")
	minCtx := fs.Int("min-ctx", 0, "")
	allowSmall := fs.Bool("allow-small-ctx", false, "")
	wait := fs.Bool("wait", false, "")
	secondary := fs.Bool("secondary", false, "")
	// Flags may follow the positional argument.
	var pos []string
	rest := args[1:]
	for {
		if err := fs.Parse(rest); err != nil {
			fmt.Fprintln(stderr, err)
			fmt.Fprintln(stderr, modelUsage)
			return 2
		}
		if fs.NArg() == 0 {
			break
		}
		pos = append(pos, fs.Arg(0))
		rest = fs.Args()[1:]
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	allowed := map[string][]string{
		"list": nil, "status": nil, "onboard": {"id", "min-ctx", "allow-small-ctx", "wait"},
		"tune": {"wait"}, "activate": {"secondary"},
	}
	flags, ok := allowed[args[0]]
	wantPos := map[string]int{"list": 0, "status": 0, "onboard": 1, "tune": 1, "activate": 1}[args[0]]
	for name := range set {
		ok = ok && contains(flags, name)
	}
	if !ok || len(pos) != wantPos {
		fmt.Fprintln(stderr, modelUsage)
		return 2
	}

	var err error
	switch args[0] {
	case "list":
		err = c.list()
	case "status":
		err = c.status()
	case "onboard":
		path := pos[0]
		if path, err = filepath.Abs(path); err == nil {
			var j api.Job
			err = c.do("POST", "/v1/admin/models/onboard",
				api.OnboardRequest{GGUFPath: path, ID: *id, MinCtx: *minCtx, AllowSmallCtx: *allowSmall}, &j)
			if err == nil {
				err = c.started(j, *wait)
			}
		}
	case "tune":
		var j api.Job
		if err = c.do("POST", "/v1/admin/models/"+url.PathEscape(pos[0])+"/tune", nil, &j); err == nil {
			err = c.started(j, *wait)
		}
	case "activate":
		role := api.RolePrimary
		if *secondary {
			role = api.RoleSecondary
		}
		var r api.ActivateResponse
		if err = c.do("POST", "/v1/admin/models/"+url.PathEscape(pos[0])+"/activate", api.ActivateRequest{Role: role}, &r); err == nil {
			fmt.Fprintf(stdout, "%s is now the %s; %s\n", r.ID, r.Role, appliesText(r.Applies))
		}
	}
	if err != nil {
		fmt.Fprintln(stderr, "lr model "+args[0]+": "+err.Error())
		return 1
	}
	return 0
}

func contains(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func appliesText(a string) string {
	switch a {
	case api.AppliesNow:
		return "it is loaded now, or loading."
	case api.AppliesAfterRun:
		return "it is loaded when the current run ends."
	case api.AppliesAfterJob:
		return "it is loaded when the current onboarding or tuning job ends."
	case api.AppliesNextEscalation:
		return "the next escalated run is retried on it."
	}
	return a
}

func (c *client) list() error {
	var m api.AdminModels
	if err := c.do("GET", "/v1/admin/models", nil, &m); err != nil {
		return err
	}
	tw := tabwriter.NewWriter(c.stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tTUNING\tCTX\tROLE\tNOTES")
	for _, p := range m.Models {
		var notes []string
		if p.EvalOnly {
			notes = append(notes, "eval only")
		}
		if p.ID == m.Loaded {
			notes = append(notes, "loaded")
		}
		fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t%s\n", p.ID, p.Tuning, p.CtxSize, p.Role, strings.Join(notes, ", "))
	}
	tw.Flush()
	if len(m.Models) == 0 {
		fmt.Fprintln(c.stdout, "No models are onboarded yet: lr model onboard <file.gguf>.")
	}
	switch {
	case m.Held && m.Job != nil:
		fmt.Fprintf(c.stdout, "No model is loaded while job %d (%s %s) runs.\n", m.Job.ID, m.Job.Kind, m.Job.Model)
	case m.ReloadPending:
		fmt.Fprintln(c.stdout, "The new primary is loaded when the current run ends.")
	}
	return nil
}

func (c *client) status() error {
	var j api.Job
	err := c.do("GET", "/v1/admin/models/job", nil, &j)
	var ae *apiError
	if errors.As(err, &ae) && ae.status == http.StatusNotFound {
		fmt.Fprintln(c.stdout, ae.msg)
		return nil
	}
	if err != nil {
		return err
	}
	c.printJob(j, 0)
	return nil
}

func (c *client) printJob(j api.Job, from int) {
	if from == 0 {
		fmt.Fprintf(c.stdout, "job %d: %s %s (%s), %s, started %s\n", j.ID, j.Kind, j.Model, j.GGUFPath, j.State, j.StartedAt.Local().Format(time.DateTime))
	}
	for _, l := range j.Log[min(from, len(j.Log)):] {
		fmt.Fprintln(c.stdout, "  "+l)
	}
	if !j.Active() {
		at := ""
		if j.FinishedAt != nil {
			at = " at " + j.FinishedAt.Local().Format(time.DateTime)
		}
		if j.Error != "" {
			fmt.Fprintf(c.stdout, "job %d failed%s: %s\n", j.ID, at, j.Error)
		} else {
			fmt.Fprintf(c.stdout, "job %d %s%s\n", j.ID, j.State, at)
		}
	}
}

// started reports a new job and, with --wait, follows its log to the end.
func (c *client) started(j api.Job, wait bool) error {
	fmt.Fprintf(c.stdout, "job %d: %s %s started (%s). It stops llama-server while it runs; lr model status shows progress.\n",
		j.ID, j.Kind, j.Model, j.State)
	if !wait {
		return nil
	}
	seen := 0
	for {
		time.Sleep(c.poll)
		var cur api.Job
		if err := c.do("GET", "/v1/admin/models/job", nil, &cur); err != nil {
			return err
		}
		if cur.ID != j.ID {
			return fmt.Errorf("job %d is gone; job %d is current", j.ID, cur.ID)
		}
		// The log keeps its last lines only; seen counts every line.
		for i, l := range cur.Log {
			if cur.LogDropped+i >= seen {
				fmt.Fprintln(c.stdout, "  "+l)
			}
		}
		seen = cur.LogDropped + len(cur.Log)
		if !cur.Active() {
			if cur.State == api.JobFailed {
				return fmt.Errorf("job %d failed: %s", cur.ID, cur.Error)
			}
			fmt.Fprintf(c.stdout, "job %d done\n", cur.ID)
			return nil
		}
	}
}

func defaultAddr() string {
	if a := os.Getenv("LIGHTRAIL_ADDR"); a != "" {
		return a
	}
	return "http://127.0.0.1:8420"
}
