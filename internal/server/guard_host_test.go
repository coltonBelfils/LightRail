//go:build host

package server

import (
	"context"
	"strings"
	"testing"
)

// On lenovo-llm: tailscale0 has its addresses and tailscaled names the node.
func TestHostTailnet(t *testing.T) {
	addrs, err := SystemAddrs("tailscale0")
	if err != nil {
		t.Fatal(err)
	}
	got := usable(addrs)
	var v4 bool
	for _, a := range got {
		if a.Is4() && strings.HasPrefix(a.String(), "100.") {
			v4 = true
		}
	}
	if !v4 {
		t.Errorf("tailscale0 usable addresses %v lack a 100.x address", got)
	}
	t.Logf("tailscale0: %v", got)

	name, err := TailscaleStatusName(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(name, ".ts.net") || strings.HasSuffix(name, ".") {
		t.Errorf("MagicDNS name %q", name)
	}
	t.Logf("MagicDNS name: %s", name)
}
