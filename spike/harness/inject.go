package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

// SafeTokenizer tokenizes untrusted text so that it can never yield a special
// token (Question 3a). parse_special false is not enough: llama.cpp matches
// user-defined tokens in plain text, and at load it re-marks some of
// gpt-oss's control tokens (<|start|>, <|channel|>, <|message|>,
// <|constrain|>, <|end|>) as user-defined (LTRL-64).
//
// It cuts the text inside every occurrence of a special token's text, after
// the first character, and tokenizes the pieces separately; no piece can
// then contain a whole special token. The result is checked anyway: an ID
// from the special set is an error, never silently sent.
type SafeTokenizer struct {
	client   *Client
	special  map[int]string
	patterns []string // special token texts of two or more characters
}

func NewSafeTokenizer(c *Client, special map[int]string) *SafeTokenizer {
	seen := map[string]bool{}
	t := &SafeTokenizer{client: c, special: special}
	for _, text := range special {
		if utf8.RuneCountInString(text) >= 2 && !seen[text] {
			seen[text] = true
			t.patterns = append(t.patterns, text)
		}
	}
	slices.Sort(t.patterns)
	return t
}

// Tokenize returns text's IDs, tokenized with parse_special false piece by
// piece, or an error if a special ID still appears.
func (t *SafeTokenizer) Tokenize(ctx context.Context, text string) ([]int, error) {
	var ids []int
	for _, piece := range splitSpecials(text, t.patterns) {
		p, err := t.client.Tokenize(ctx, piece, false)
		if err != nil {
			return nil, err
		}
		ids = append(ids, p...)
	}
	if id, ok := firstSpecial(ids, t.special); ok {
		return nil, fmt.Errorf("untrusted text still yields special token %d %q", id, t.special[id])
	}
	return ids, nil
}

// firstSpecial returns the first ID in ids that is in special.
func firstSpecial(ids []int, special map[int]string) (int, bool) {
	for _, id := range ids {
		if _, ok := special[id]; ok {
			return id, true
		}
	}
	return 0, false
}

// splitSpecials cuts text after the first character of every occurrence of
// every pattern, overlapping ones included. Every occurrence then spans a
// cut, so no piece contains a whole pattern. Text without patterns comes
// back as one piece.
func splitSpecials(text string, patterns []string) []string {
	var cuts []int
	for _, p := range patterns {
		_, first := utf8.DecodeRuneInString(p)
		for i := 0; i < len(text); {
			j := strings.Index(text[i:], p)
			if j < 0 {
				break
			}
			cuts = append(cuts, i+j+first)
			i += j + 1
		}
	}
	if len(cuts) == 0 {
		return []string{text}
	}
	slices.Sort(cuts)
	cuts = slices.Compact(cuts)
	pieces := make([]string, 0, len(cuts)+1)
	prev := 0
	for _, c := range cuts {
		pieces = append(pieces, text[prev:c])
		prev = c
	}
	return append(pieces, text[prev:])
}
