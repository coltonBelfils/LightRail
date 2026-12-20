package llama

import (
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// A recognizer for the GBNF subset grammar.go writes, so tests can check
// which texts a grammar accepts: rules one per line, literals, character
// classes, rule references, groups, alternation and the postfixes ?, *, +,
// {m} and {m,n}.

type gNode struct {
	kind     byte // 'l' literal, 'c' class, 'r' rule, 's' sequence, 'a' alternation, 'p' repetition
	lit      []rune
	ranges   [][2]rune
	negate   bool
	name     string
	kids     []*gNode
	min, max int // max -1 = unbounded
}

type gGrammar map[string]*gNode

func parseGBNF(src string) (gGrammar, error) {
	g := gGrammar{}
	for n, line := range strings.Split(strings.TrimSpace(src), "\n") {
		name, body, ok := strings.Cut(line, " ::= ")
		if !ok {
			return nil, fmt.Errorf("line %d: no ::=: %q", n+1, line)
		}
		if _, dup := g[name]; dup {
			return nil, fmt.Errorf("rule %q defined twice", name)
		}
		p := &gParser{s: []rune(body)}
		node, err := p.alt()
		if err == nil && p.i < len(p.s) {
			err = fmt.Errorf("trailing %q", string(p.s[p.i:]))
		}
		if err != nil {
			return nil, fmt.Errorf("rule %q: %w", name, err)
		}
		g[name] = node
	}
	if g["root"] == nil {
		return nil, fmt.Errorf("no root rule")
	}
	var check func(*gNode) error
	check = func(n *gNode) error {
		if n.kind == 'r' && g[n.name] == nil {
			return fmt.Errorf("undefined rule %q", n.name)
		}
		for _, k := range n.kids {
			if err := check(k); err != nil {
				return err
			}
		}
		return nil
	}
	for _, n := range g {
		if err := check(n); err != nil {
			return nil, err
		}
	}
	return g, nil
}

type gParser struct {
	s []rune
	i int
}

func (p *gParser) space() {
	for p.i < len(p.s) && p.s[p.i] == ' ' {
		p.i++
	}
}

func (p *gParser) alt() (*gNode, error) {
	var alts []*gNode
	for {
		seq, err := p.seq()
		if err != nil {
			return nil, err
		}
		alts = append(alts, seq)
		p.space()
		if p.i < len(p.s) && p.s[p.i] == '|' {
			p.i++
			continue
		}
		break
	}
	if len(alts) == 1 {
		return alts[0], nil
	}
	return &gNode{kind: 'a', kids: alts}, nil
}

func (p *gParser) seq() (*gNode, error) {
	seq := &gNode{kind: 's'}
	for {
		p.space()
		if p.i >= len(p.s) || p.s[p.i] == '|' || p.s[p.i] == ')' {
			return seq, nil
		}
		atom, err := p.atom()
		if err != nil {
			return nil, err
		}
		atom, err = p.postfix(atom)
		if err != nil {
			return nil, err
		}
		seq.kids = append(seq.kids, atom)
	}
}

func (p *gParser) postfix(a *gNode) (*gNode, error) {
	if p.i >= len(p.s) {
		return a, nil
	}
	switch p.s[p.i] {
	case '?':
		p.i++
		return &gNode{kind: 'p', kids: []*gNode{a}, min: 0, max: 1}, nil
	case '*':
		p.i++
		return &gNode{kind: 'p', kids: []*gNode{a}, min: 0, max: -1}, nil
	case '+':
		p.i++
		return &gNode{kind: 'p', kids: []*gNode{a}, min: 1, max: -1}, nil
	case '{':
		end := p.i
		for end < len(p.s) && p.s[end] != '}' {
			end++
		}
		if end == len(p.s) {
			return nil, fmt.Errorf("unclosed {")
		}
		body := string(p.s[p.i+1 : end])
		p.i = end + 1
		lo, hi, two := strings.Cut(body, ",")
		min, err := strconv.Atoi(lo)
		if err != nil {
			return nil, err
		}
		max := min
		if two {
			if max, err = strconv.Atoi(hi); err != nil {
				return nil, err
			}
		}
		return &gNode{kind: 'p', kids: []*gNode{a}, min: min, max: max}, nil
	}
	return a, nil
}

func (p *gParser) escape() (rune, error) {
	p.i++ // the backslash
	if p.i >= len(p.s) {
		return 0, fmt.Errorf("trailing backslash")
	}
	c := p.s[p.i]
	p.i++
	switch c {
	case 'n':
		return '\n', nil
	case 't':
		return '\t', nil
	case 'r':
		return '\r', nil
	case 'x':
		if p.i+2 > len(p.s) {
			return 0, fmt.Errorf("short \\x")
		}
		v, err := strconv.ParseUint(string(p.s[p.i:p.i+2]), 16, 8)
		p.i += 2
		return rune(v), err
	case '"', '\\', '[', ']', '-', '^':
		return c, nil
	}
	return 0, fmt.Errorf("unknown escape \\%c", c)
}

func (p *gParser) atom() (*gNode, error) {
	switch c := p.s[p.i]; {
	case c == '"':
		p.i++
		var lit []rune
		for {
			if p.i >= len(p.s) {
				return nil, fmt.Errorf("unclosed literal")
			}
			switch p.s[p.i] {
			case '"':
				p.i++
				return &gNode{kind: 'l', lit: lit}, nil
			case '\\':
				r, err := p.escape()
				if err != nil {
					return nil, err
				}
				lit = append(lit, r)
			default:
				lit = append(lit, p.s[p.i])
				p.i++
			}
		}
	case c == '[':
		p.i++
		n := &gNode{kind: 'c'}
		if p.i < len(p.s) && p.s[p.i] == '^' {
			n.negate = true
			p.i++
		}
		for {
			if p.i >= len(p.s) {
				return nil, fmt.Errorf("unclosed class")
			}
			if p.s[p.i] == ']' {
				p.i++
				return n, nil
			}
			lo, err := p.classChar()
			if err != nil {
				return nil, err
			}
			hi := lo
			if p.i+1 < len(p.s) && p.s[p.i] == '-' && p.s[p.i+1] != ']' {
				p.i++
				if hi, err = p.classChar(); err != nil {
					return nil, err
				}
			}
			n.ranges = append(n.ranges, [2]rune{lo, hi})
		}
	case c == '(':
		p.i++
		n, err := p.alt()
		if err != nil {
			return nil, err
		}
		if p.i >= len(p.s) || p.s[p.i] != ')' {
			return nil, fmt.Errorf("unclosed (")
		}
		p.i++
		return n, nil
	case c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z':
		start := p.i
		for p.i < len(p.s) && (p.s[p.i] == '-' || p.s[p.i] >= 'a' && p.s[p.i] <= 'z' || p.s[p.i] >= 'A' && p.s[p.i] <= 'Z' || p.s[p.i] >= '0' && p.s[p.i] <= '9') {
			p.i++
		}
		return &gNode{kind: 'r', name: string(p.s[start:p.i])}, nil
	}
	return nil, fmt.Errorf("unexpected %q at %d", p.s[p.i], p.i)
}

func (p *gParser) classChar() (rune, error) {
	if p.s[p.i] == '\\' {
		return p.escape()
	}
	r := p.s[p.i]
	p.i++
	return r, nil
}

// accepts reports whether the grammar's root matches all of text.
func (g gGrammar) accepts(text string) bool {
	in := []rune(text)
	if !utf8.ValidString(text) {
		return false
	}
	steps := 0
	return g.match(g["root"], in, 0, func(i int) bool { return i == len(in) }, &steps)
}

func (g gGrammar) match(n *gNode, in []rune, i int, k func(int) bool, steps *int) bool {
	if *steps++; *steps > 5_000_000 {
		panic("gbnf: too many steps")
	}
	switch n.kind {
	case 'l':
		if i+len(n.lit) > len(in) {
			return false
		}
		for j, r := range n.lit {
			if in[i+j] != r {
				return false
			}
		}
		return k(i + len(n.lit))
	case 'c':
		if i >= len(in) {
			return false
		}
		in1 := false
		for _, rg := range n.ranges {
			if in[i] >= rg[0] && in[i] <= rg[1] {
				in1 = true
				break
			}
		}
		if in1 == n.negate {
			return false
		}
		return k(i + 1)
	case 'r':
		return g.match(g[n.name], in, i, k, steps)
	case 's':
		var at func(j, i int) bool
		at = func(j, i int) bool {
			if j == len(n.kids) {
				return k(i)
			}
			return g.match(n.kids[j], in, i, func(i2 int) bool { return at(j+1, i2) }, steps)
		}
		return at(0, i)
	case 'a':
		for _, a := range n.kids {
			if g.match(a, in, i, k, steps) {
				return true
			}
		}
		return false
	case 'p':
		var rep func(count, i int) bool
		rep = func(count, i int) bool {
			// Greedy: try one more first, then stop if allowed.
			if n.max < 0 || count < n.max {
				if g.match(n.kids[0], in, i, func(i2 int) bool { return i2 > i && rep(count+1, i2) }, steps) {
					return true
				}
			}
			return count >= n.min && k(i)
		}
		return rep(0, i)
	}
	panic("gbnf: bad node")
}
