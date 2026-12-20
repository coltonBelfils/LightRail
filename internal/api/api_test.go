package api

import (
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func spec(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile("../../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// between returns the text after the first start and before the next end.
func between(t *testing.T, s, start, end string) string {
	t.Helper()
	_, s, ok := strings.Cut(s, start)
	if !ok {
		t.Fatalf("%q not found", start)
	}
	s, _, ok = strings.Cut(s, end)
	if !ok {
		t.Fatalf("%q not found after %q", end, start)
	}
	return s
}

func sameJSON(t *testing.T, got []byte, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("JSON changed:\n got %s\nwant %s", got, want)
	}
}

func wantCode(t *testing.T, err error, code Code) {
	t.Helper()
	var e *Error
	if !errors.As(err, &e) {
		t.Errorf("got error %v, want code %s", err, code)
	} else if e.Code != code {
		t.Errorf("got code %s (%s), want %s", e.Code, e.Message, code)
	}
}

func TestSpecExamplesRoundTrip(t *testing.T) {
	s := spec(t)
	body := between(t, between(t, s, "#### `POST /v1/runs`", "* **Response"), "```json\n", "```")
	p, err := DecodeTaskPacket(strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	sameJSON(t, out, body)

	msg := between(t, between(t, s, "### 8.3", "### 8.4"), "```json\n", "```")
	m, err := DecodeSteeringMessage(strings.NewReader(msg))
	if err != nil {
		t.Fatal(err)
	}
	if out, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	sameJSON(t, out, msg)
}

const minimal = `"spec":{"title":"t","description":"d","allow_baseline_failures":false}`

func TestWorkspaceVariantsRoundTrip(t *testing.T) {
	for _, ws := range []string{
		`{"type":"git_ref","repo_url":"http://h/r.git","commit_sha":"abc","subpath":"svc"}`,
		`{"type":"cas_manifest","files":[{"path":"a.go","blake3":"00","size":3,"mode":"0644"},{"path":"run.sh","blake3":"01","size":0,"mode":"0755"}]}`,
		`{"type":"archive","manifest_hash":"ff"}`,
		`{"type":"local_path","path":"/srv/x"}`,
		`{"type":"inline","files":{"snippet.go":"package x"}}`,
		`{"type":"inline","prompt":"write a cache"}`,
	} {
		body := `{"workspace":` + ws + `,` + minimal + `}`
		p, err := DecodeTaskPacket(strings.NewReader(body))
		if err != nil {
			t.Errorf("%s: %v", ws, err)
			continue
		}
		out, err := json.Marshal(p)
		if err != nil {
			t.Errorf("%s: %v", ws, err)
			continue
		}
		sameJSON(t, out, body)
	}
}

func TestDecodeTaskPacketRejects(t *testing.T) {
	ws := `"workspace":{"type":"inline","prompt":"x"}`
	withSpec := func(field string) string {
		return `{` + ws + `,"spec":{"title":"t","description":"d",` + field + `}}`
	}
	for name, tc := range map[string]struct {
		body string
		code Code
	}{
		"not JSON":                 {`{`, InvalidRequest},
		"empty":                    {``, InvalidRequest},
		"trailing data":            {`{` + ws + `,` + minimal + `} {}`, InvalidRequest},
		"unknown top field":        {`{` + ws + `,` + minimal + `,"callback_url":"http://x"}`, InvalidRequest},
		"unknown spec field":       {withSpec(`"nope":1`), InvalidRequest},
		"unknown budget field":     {`{` + ws + `,` + minimal + `,"budget":{"nope":1}}`, InvalidRequest},
		"unknown workspace field":  {`{"workspace":{"type":"archive","manifest_hash":"f","path":"/"},` + minimal + `}`, InvalidRequest},
		"field of another variant": {`{"workspace":{"type":"git_ref","repo_url":"u","commit_sha":"c","files":{}},` + minimal + `}`, InvalidRequest},
		"unknown workspace type":   {`{"workspace":{"type":"ftp"},` + minimal + `}`, InvalidRequest},
		"missing workspace":        {`{` + minimal + `}`, InvalidRequest},
		"null workspace":           {`{"workspace":null,` + minimal + `}`, InvalidRequest},
		"file mode as a number":    {`{"workspace":{"type":"cas_manifest","files":[{"path":"a","blake3":"0","size":1,"mode":420}]},` + minimal + `}`, InvalidRequest},
		"file mode not allowed":    {`{"workspace":{"type":"cas_manifest","files":[{"path":"a","blake3":"0","size":1,"mode":"4755"}]},` + minimal + `}`, InvalidRequest},
		"criteria as one string":   {withSpec(`"acceptance_criteria":"it works"`), InvalidCriteria},
		"criteria not strings":     {withSpec(`"acceptance_criteria":[1]`), InvalidCriteria},
		"13 criteria":              {withSpec(`"acceptance_criteria":["1","2","3","4","5","6","7","8","9","10","11","12","13"]`), InvalidCriteria},
		"zero budget":              {`{` + ws + `,` + minimal + `,"budget":{"max_turns":0}}`, InvalidBudget},
		"negative budget":          {`{` + ws + `,` + minimal + `,"budget":{"max_wall_seconds":-1}}`, InvalidBudget},
		"budget of the wrong type": {`{` + ws + `,` + minimal + `,"budget":{"max_turns":"40"}}`, InvalidRequest},
		"unknown phase_caps field": {caps(`"max_review_turns":1`), InvalidRequest},
		"unknown phase name":       {caps(`"max_think_tokens":{"orient":10}`), InvalidRequest},
		"zero turn cap":            {caps(`"max_plan_turns":0`), InvalidBudget},
		"negative turn cap":        {caps(`"max_failed_hypotheses":-1`), InvalidBudget},
		"zero action tokens":       {caps(`"max_action_tokens":{"act":0}`), InvalidBudget},
		"negative think tokens":    {caps(`"max_think_tokens":{"plan":-1}`), InvalidBudget},
		"phase tokens as a number": {caps(`"max_think_tokens":250`), InvalidRequest},
		"verify_cmd empty argv":    {withSpec(`"verify_cmds":[[]]`), InvalidRequest},
		"verify_cmd blank string":  {withSpec(`"verify_cmds":["  "]`), InvalidRequest},
		"verify_cmd of wrong type": {withSpec(`"verify_cmds":[{"cmd":"go test"}]`), InvalidRequest},
		"verify_cmd null":          {withSpec(`"verify_cmds":[null]`), InvalidRequest},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := DecodeTaskPacket(strings.NewReader(tc.body))
			wantCode(t, err, tc.code)
		})
	}
}

// caps returns a minimal task whose budget.phase_caps holds fields.
func caps(fields string) string {
	return `{"workspace":{"type":"inline","prompt":"x"},` + minimal + `,"budget":{"phase_caps":{` + fields + `}}}`
}

// The phase_caps example in §11.1 decodes and round-trips.
func TestSpecPhaseCapsExampleRoundTrips(t *testing.T) {
	example := between(t, between(t, spec(t), "* **Phase caps (optional)**", "* **Idempotent"), "```json\n", "```")
	body := `{"workspace":{"type":"inline","prompt":"x"},` + minimal + `,"budget":{` + example + `}}`
	p, err := DecodeTaskPacket(strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	c := p.Budget.PhaseCaps
	if c == nil || c.MaxPlanTurns != 8 || c.MaxActTurns != 10 || c.MaxFrameTurns != 10 || c.MaxFailedHypotheses != 3 ||
		*c.MaxThinkTokens.Plan != 1000 || *c.MaxActionTokens.Act != 2048 || *c.MaxActionTokens.Review != 768 {
		t.Fatalf("got %+v", c)
	}
	out, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	sameJSON(t, out, body)
}

func TestPhaseCapsAreOptionalOneByOne(t *testing.T) {
	for _, tc := range []struct {
		fields string
		check  func(*PhaseCaps) bool
	}{
		{``, func(c *PhaseCaps) bool { return *c == PhaseCaps{} }},
		{`"max_act_turns":4`, func(c *PhaseCaps) bool { return c.MaxActTurns == 4 && c.MaxPlanTurns == 0 }},
		// A zero think cap is a zero-think phase, not "not set".
		{`"max_think_tokens":{"act":0}`, func(c *PhaseCaps) bool {
			return c.MaxThinkTokens.Act != nil && *c.MaxThinkTokens.Act == 0 && c.MaxThinkTokens.Plan == nil
		}},
		{`"max_think_tokens":null,"max_action_tokens":{"plan":null}`, func(c *PhaseCaps) bool { return *c == PhaseCaps{} }},
	} {
		body := caps(tc.fields)
		p, err := DecodeTaskPacket(strings.NewReader(body))
		if err != nil {
			t.Errorf("%s: %v", tc.fields, err)
			continue
		}
		if p.Budget.PhaseCaps == nil || !tc.check(p.Budget.PhaseCaps) {
			t.Errorf("%s: got %+v", tc.fields, p.Budget.PhaseCaps)
			continue
		}
		out, err := json.Marshal(p)
		if err != nil {
			t.Fatal(err)
		}
		var back TaskPacket
		if err := json.Unmarshal(out, &back); err != nil {
			t.Fatalf("%s: re-decoding %s: %v", tc.fields, out, err)
		}
		if !reflect.DeepEqual(back.Budget.PhaseCaps, p.Budget.PhaseCaps) {
			t.Errorf("%s: round trip gave %+v, want %+v", tc.fields, back.Budget.PhaseCaps, p.Budget.PhaseCaps)
		}
	}
}

func TestOptionalFieldsMayBeNullOrMissing(t *testing.T) {
	p, err := DecodeTaskPacket(strings.NewReader(
		`{"workspace":{"type":"inline","prompt":"x"},"spec":{"title":"t","description":"d","acceptance_criteria":null},"budget":null}`))
	if err != nil {
		t.Fatal(err)
	}
	if p.Spec.AcceptanceCriteria != nil || p.Budget != (Budget{}) {
		t.Errorf("got %+v", p)
	}
}

func TestVerifyCmdForms(t *testing.T) {
	in := `[["go","test","./..."],"make test | tee log"]`
	var cmds []VerifyCmd
	if err := json.Unmarshal([]byte(in), &cmds); err != nil {
		t.Fatal(err)
	}
	want := []VerifyCmd{{Argv: []string{"go", "test", "./..."}}, {Shell: "make test | tee log"}}
	if !reflect.DeepEqual(cmds, want) {
		t.Errorf("got %+v", cmds)
	}
	out, err := json.Marshal(cmds)
	if err != nil {
		t.Fatal(err)
	}
	sameJSON(t, out, in)
}

// The spec calls its code lists complete, so they and the constants must match.
func TestCodesMatchSpec(t *testing.T) {
	s := between(t, spec(t), "#### Final Statuses and Reason Codes", "### 11.2")
	code := regexp.MustCompile("`([a-z_]+)`")
	firstCells := regexp.MustCompile("(?m)^\\| `([a-z_]+)` \\|")

	var rejected []Code
	for _, m := range firstCells.FindAllStringSubmatch(between(t, s, "| Code | Meaning |", "**Final statuses**"), -1) {
		rejected = append(rejected, Code(m[1]))
	}
	compare(t, "rejections", RejectionCodes, rejected)

	rows := between(t, s+"\x00", "| Status | Meaning | Codes |", "\x00")
	for status, have := range map[Status][]Code{StatusFailed: FailureCodes, StatusEscalated: EscalationCodes} {
		row := between(t, rows, "| `"+string(status)+"` |", "\n")
		cells := strings.Split(row, "|")
		var want []Code
		for _, m := range code.FindAllStringSubmatch(cells[1], -1) {
			want = append(want, Code(m[1]))
		}
		compare(t, string(status), have, want)
	}

	// The two codes that the table marks 409.
	for _, c := range RejectionCodes {
		row := between(t, s, "| `"+string(c)+"` |", "\n")
		want := 400
		if strings.Contains(row, "409") {
			want = 409
		}
		if got := c.HTTPStatus(); got != want {
			t.Errorf("%s: HTTP %d, want %d", c, got, want)
		}
	}
}

func TestEventTypesMatchSpec(t *testing.T) {
	line := between(t, between(t, spec(t), "resumable with `Last-Event-ID`: ", "\n"), "", ". `done` is sent")
	var want []EventType
	for _, m := range regexp.MustCompile("`([a-z_]+)`").FindAllStringSubmatch(line, -1) {
		want = append(want, EventType(m[1]))
	}
	compare(t, "event types", EventTypes, want)
}

func compare[T ~string](t *testing.T, what string, have, want []T) {
	t.Helper()
	have, want = slices.Sorted(slices.Values(have)), slices.Sorted(slices.Values(want))
	if len(want) == 0 || !slices.Equal(have, want) {
		t.Errorf("%s:\n code %v\n spec %v", what, have, want)
	}
}

// Every field of the receipt that callers read is named in §11.1.
func TestReceiptFieldsAreInSpec(t *testing.T) {
	s := between(t, spec(t), "### 11.1", "### 11.2")
	for _, typ := range []reflect.Type{reflect.TypeFor[RunReceipt](), reflect.TypeFor[Telemetry](), reflect.TypeFor[SubmitResponse]()} {
		for i := range typ.NumField() {
			name, _, _ := strings.Cut(typ.Field(i).Tag.Get("json"), ",")
			if name == "" || !regexp.MustCompile("[`\"]"+name+"[`\"]").MatchString(s) {
				t.Errorf("%s.%s: field %q is not in §11.1", typ.Name(), typ.Field(i).Name, name)
			}
		}
	}
}
