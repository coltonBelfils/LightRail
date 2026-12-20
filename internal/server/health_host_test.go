//go:build host

package server

import (
	"context"
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/coltonBelfils/lightrail/internal/store"
)

var _ HealthStore = (*store.Store)(nil)

// On lenovo-llm every sensor is present, so no field is null except the
// model (none is loaded by this test) and the noise the driver does not
// report.
func TestHostHealth(t *testing.T) {
	ctx := context.Background()
	st, err := store.Open(ctx, filepath.Join(t.TempDir(), "state.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	r := (&Health{Store: st}).Read(ctx)
	b, _ := json.MarshalIndent(r, "", "  ")
	t.Logf("%s", b)
	if len(r.Errors) != 0 {
		t.Errorf("errors: %v", r.Errors)
	}
	if r.Memory.AvailableMiB == nil || *r.Memory.AvailableMiB < 1000 || r.Memory.PSISome10 == nil {
		t.Errorf("memory %+v", r.Memory)
	}
	if r.Temps.CPUPackageC == nil || r.Temps.NVMeCompositeC == nil {
		t.Errorf("temps %+v", r.Temps)
	}
	if r.WiFi.Iface == nil || *r.WiFi.Iface != "wlp107s0" || r.WiFi.SignalDBm == nil || *r.WiFi.SignalDBm >= 0 {
		t.Errorf("wifi %+v", r.WiFi)
	}
	if r.KV.Files == nil || *r.KV.Files != 0 || r.Queue.Depth == nil || *r.Queue.Depth != 0 {
		t.Errorf("store fields %+v %+v", r.KV, r.Queue)
	}
}
