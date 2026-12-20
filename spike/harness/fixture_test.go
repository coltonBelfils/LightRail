package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"testing"
)

// The fixtures are one turn each from Question 3a's live runs
// (spike/q3_tokens.md): the stream dropped IDs inside emoji, flags and
// mathematical letters, and the collector repaired every gap. The next turn
// of each run evaluated exactly its new tokens, which shows that the
// repaired array is the one the server holds.
//
// Lines: {"eog": [...]}, then {"expect": [...], "gaps": [...]}, then the
// turn's chunks and the collector's tokenize calls in the order they
// happened.
func TestCollectorReplaysCapturedGaps(t *testing.T) {
	for _, name := range []string{"qwen3-coder-emoji", "gpt-oss-unicode"} {
		t.Run(name, func(t *testing.T) {
			f, err := os.Open("testdata/" + name + ".chunks.jsonl")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			var (
				eog       = map[int]bool{}
				want      []int
				wantGaps  []Gap
				chunks    []Chunk
				tokenized = map[string][]int{}
			)
			sc := bufio.NewScanner(f)
			sc.Buffer(make([]byte, 64<<10), 4<<20)
			for sc.Scan() {
				var line struct {
					EOG      []int           `json:"eog"`
					Expect   []int           `json:"expect"`
					Gaps     []Gap           `json:"gaps"`
					Chunk    json.RawMessage `json:"chunk"`
					Tokenize *struct {
						Text string `json:"text"`
						IDs  []int  `json:"ids"`
					} `json:"tokenize"`
				}
				if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
					t.Fatal(err)
				}
				switch {
				case line.EOG != nil:
					for _, id := range line.EOG {
						eog[id] = true
					}
				case line.Expect != nil:
					want, wantGaps = line.Expect, line.Gaps
				case line.Chunk != nil:
					var ch Chunk
					if err := json.Unmarshal(line.Chunk, &ch); err != nil {
						t.Fatal(err)
					}
					chunks = append(chunks, ch)
				case line.Tokenize != nil:
					tokenized[line.Tokenize.Text] = line.Tokenize.IDs
				}
			}
			if err := sc.Err(); err != nil {
				t.Fatal(err)
			}
			if len(wantGaps) == 0 {
				t.Fatal("fixture has no gaps")
			}
			c := &collector{tokenize: func(text string) ([]int, error) {
				ids, ok := tokenized[text]
				if !ok {
					return nil, fmt.Errorf("no recorded tokenize for %q", text)
				}
				return ids, nil
			}}
			for _, ch := range chunks {
				if err := c.add(ch); err != nil {
					t.Fatal(err)
				}
			}
			got, stripped, err := c.finish(eog)
			if err != nil {
				t.Fatal(err)
			}
			if !stripped {
				t.Error("trailing EOG not stripped")
			}
			if !slices.Equal(got, want) {
				t.Errorf("tokens\n got %v\nwant %v", got, want)
			}
			if !slices.Equal(c.gaps, wantGaps) {
				t.Errorf("gaps %v, want %v", c.gaps, wantGaps)
			}
			for _, id := range got {
				if id == 0 {
					t.Error("a progress chunk's [0] reached the tokens")
				}
			}
		})
	}
}
