package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"testing"
)

// Question 3b's captured streams (spike/q3_thinkcap.md). Each holds one
// probe's request: a first line with the profile and what the probe
// observed, then the raw chunks and the collector's tokenize calls.
//
//   - gpt-oss-forced-budget: the budget ran out after 24 tokens, the forced
//     sequence carried the model into the final channel, the grammar ran.
//   - gpt-oss-constrain-missed: §4.4's profile; the model wrote
//     "final <|constrain|>json<|message|>", so neither the end tag nor the
//     trigger matched and the answer was not under the grammar.
//   - gpt-oss-constrain-caught: the same header under gpt-oss-constrain.
//   - gpt-oss-skip-analysis-caught / -unarmed: the analysis channel was
//     banned; one answer carried <|constrain|> (caught), one did not.
//   - glm-unarmed-guarded: GLM never writes <think>; the guard abandoned the
//     request after 16 tokens.
func TestThinkcapFixtures(t *testing.T) {
	for _, name := range []string{
		"gpt-oss-forced-budget", "gpt-oss-constrain-missed", "gpt-oss-constrain-caught",
		"gpt-oss-skip-analysis-caught", "gpt-oss-skip-analysis-unarmed", "glm-unarmed-guarded",
	} {
		t.Run(name, func(t *testing.T) {
			f, err := os.Open("testdata/" + name + ".chunks.jsonl")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			var head struct {
				Profile string `json:"profile"`
				Expect  struct {
					Canary         bool   `json:"canary"`
					Action         bool   `json:"action"`
					Forced         bool   `json:"forced"`
					TriggerSeen    bool   `json:"trigger_seen"`
					StartGenerated bool   `json:"start_generated"`
					Aborted        bool   `json:"aborted"`
					GuardStrict    bool   `json:"guard_strict"`
					StopType       string `json:"stop_type"`
					Tokens         []int  `json:"tokens"`
				} `json:"expect"`
			}
			var chunks []Chunk
			tokenized := map[string][]int{}
			sc := bufio.NewScanner(f)
			sc.Buffer(make([]byte, 64<<10), 4<<20)
			for first := true; sc.Scan(); first = false {
				if first {
					if err := json.Unmarshal(sc.Bytes(), &head); err != nil {
						t.Fatal(err)
					}
					continue
				}
				var line struct {
					Chunk    json.RawMessage `json:"chunk"`
					Tokenize *struct {
						Text string `json:"text"`
						IDs  []int  `json:"ids"`
					} `json:"tokenize"`
				}
				if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
					t.Fatal(err)
				}
				if line.Tokenize != nil {
					tokenized[line.Tokenize.Text] = line.Tokenize.IDs
					continue
				}
				var ch Chunk
				if err := json.Unmarshal(line.Chunk, &ch); err != nil {
					t.Fatal(err)
				}
				chunks = append(chunks, ch)
			}
			if err := sc.Err(); err != nil {
				t.Fatal(err)
			}
			p, ok := profiles[head.Profile]
			if !ok {
				t.Fatalf("no profile %q", head.Profile)
			}
			c := &collector{tokenize: func(text string) ([]int, error) {
				if ids, ok := tokenized[text]; ok {
					return ids, nil
				}
				return nil, fmt.Errorf("no recorded tokenize for %q", text)
			}}
			guardFired, decided := false, false
			for _, ch := range chunks {
				if err := c.add(ch); err != nil {
					t.Fatal(err)
				}
				if !decided && len(c.tokens) >= 16 {
					decided, guardFired = true, unarmed(p, c.text.String())
				}
			}
			if guardFired != head.Expect.GuardStrict {
				t.Errorf("guard fired %v, probe saw %v", guardFired, head.Expect.GuardStrict)
			}
			text := c.text.String()
			if got := canaryRE.MatchString(text); got != head.Expect.Canary {
				t.Errorf("canary %v, want %v", got, head.Expect.Canary)
			}
			if got := actionRE.MatchString(text); got != head.Expect.Action {
				t.Errorf("action %v, want %v", got, head.Expect.Action)
			}
			if got := containsAny(text, p.triggers()); got != head.Expect.TriggerSeen {
				t.Errorf("trigger seen %v, want %v", got, head.Expect.TriggerSeen)
			}
			if head.Expect.Aborted {
				if c.final != nil || len(c.tokens) != 16 {
					t.Errorf("abandoned stream: final %v, %d tokens", c.final != nil, len(c.tokens))
				}
				return
			}
			got, _, err := c.finish(eogFor(p))
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, head.Expect.Tokens) {
				t.Errorf("tokens differ from the probe's")
			}
			if c.final.StopType != head.Expect.StopType {
				t.Errorf("stop %q, want %q", c.final.StopType, head.Expect.StopType)
			}
		})
	}
}

// eogFor returns the EOG IDs NewSession would find, for the replayed models.
func eogFor(p Profile) map[int]bool {
	switch p.Family {
	case "harmony":
		return map[int]bool{200002: true, 200012: true} // <|return|>, <|call|>
	case "glm":
		return map[int]bool{154827: true, 154829: true, 154820: true} // <|user|>, <|observation|>, <|endoftext|>
	}
	return map[int]bool{151645: true} // <|im_end|>
}
