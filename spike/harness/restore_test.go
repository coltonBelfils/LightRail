package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSlotSendsTheActionAndParsesTheReply(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Filename string `json:"filename"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		if r.URL.Path != "/slots/0" || in.Filename != "z.bin" {
			t.Errorf("got %s?%s %q", r.URL.Path, r.URL.RawQuery, in.Filename)
		}
		switch r.URL.Query().Get("action") {
		case "save":
			w.Write([]byte(`{"id_slot":0,"filename":"z.bin","n_saved":2600,"n_written":123456,"timings":{"save_ms":45.5}}`))
		case "restore":
			w.Write([]byte(`{"id_slot":0,"filename":"z.bin","n_restored":2600,"n_read":123456,"timings":{"restore_ms":30.25}}`))
		}
	}))
	defer srv.Close()
	c := &Client{URL: srv.URL, HTTP: srv.Client()}
	s, err := c.Slot(context.Background(), "save", "z.bin")
	if err != nil || s.NSaved != 2600 || s.NWritten != 123456 || s.Timings.SaveMS != 45.5 {
		t.Errorf("save: %+v, %v", s, err)
	}
	r, err := c.Slot(context.Background(), "restore", "z.bin")
	if err != nil || r.NRestored != 2600 || r.NRead != 123456 || r.Timings.RestoreMS != 30.25 {
		t.Errorf("restore: %+v, %v", r, err)
	}
}

// After Reset, the next turn's new_tokens counts everything after the
// restored prefix.
func TestResetMarksThePrefixAsSent(t *testing.T) {
	s := &Session{tokens: []int{1, 2, 3, 4, 5}, sentLen: 4}
	if err := s.Reset(3); err != nil {
		t.Fatal(err)
	}
	if s.Len() != 3 || s.sentLen != 3 {
		t.Errorf("len %d sent %d, want 3 and 3", s.Len(), s.sentLen)
	}
	if err := s.Reset(4); err == nil {
		t.Error("reset past the end did not fail")
	}
}
