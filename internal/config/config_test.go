package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const example = "../../configs/lightrail.example.toml"

func load(t *testing.T, text string) (*Config, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "lightrail.toml")
	if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	return Load(path)
}

func TestExampleEqualsDefaultsAndSpec(t *testing.T) {
	c, err := Load(example)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(c, Default()) {
		t.Errorf("example and defaults differ:\n%+v\n%+v", c, Default())
	}
	file, err := os.ReadFile(example)
	if err != nil {
		t.Fatal(err)
	}
	spec, err := os.ReadFile("../../LIGHTRAIL_SPEC.md")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(spec), "```toml\n"+string(file)+"```") {
		t.Error("configs/lightrail.example.toml is not the same as the block in §12.4")
	}
}

// The example must show every key, so that Default cannot gain a hidden one.
func TestExampleHasEveryKey(t *testing.T) {
	file, err := os.ReadFile(example)
	if err != nil {
		t.Fatal(err)
	}
	typ := reflect.TypeFor[Config]()
	for i := range typ.NumField() {
		section := typ.Field(i)
		_, body, ok := strings.Cut(string(file), "["+section.Tag.Get("toml")+"]\n")
		if !ok {
			t.Errorf("section for %s is missing", section.Name)
			continue
		}
		body, _, _ = strings.Cut(body, "\n[")
		for j := range section.Type.NumField() {
			key := section.Type.Field(j).Tag.Get("toml")
			if key == "" || !strings.Contains("\n"+body, "\n"+key+" ") {
				t.Errorf("%s.%s: key %q is missing", section.Name, section.Type.Field(j).Name, key)
			}
		}
	}
}

func TestMissingKeysKeepDefaults(t *testing.T) {
	c, err := load(t, "[server]\nport = 9000\nallowed_hosts = [\"box:9000\"]\n")
	if err != nil {
		t.Fatal(err)
	}
	want := Default()
	want.Server.Port = 9000
	want.Server.AllowedHosts = []string{"box:9000"}
	if !reflect.DeepEqual(c, want) {
		t.Errorf("got %+v", c)
	}
}

func TestRefusals(t *testing.T) {
	for _, tc := range []struct{ text, want string }{
		{"[server]\nbind_loopback = \"0.0.0.0\"", "server.bind_loopback"},
		{"[server]\nbind_loopback = \"::\"", "server.bind_loopback"},
		{"[server]\nbind_loopback = \"\"", "server.bind_loopback"},
		{"[server]\nbind_loopback = \"192.168.1.5\"", "server.bind_loopback"},
		{"[server]\nbind_tailscale_iface = \"\"", "server.bind_tailscale_iface"},
		{"[server]\nport = 0", "server.port"},
		{"[server]\nport = 70000", "server.port"},
		{"[server]\nport = 8081", "server.port"},
		{"[server]\nallowed_source_hosts = [\"100.64.0.0/99\"]", "server.allowed_source_hosts"},
		{"[server]\nallowed_source_hosts = [\"http://git\"]", "server.allowed_source_hosts"},
		{"[server]\nallowed_source_hosts = [\"\"]", "server.allowed_source_hosts"},
		{"[server]\nallowed_local_roots = [\"work\"]", "server.allowed_local_roots"},
		{"[auth]\nmode = \"bearer\"", "auth.mode"},
		{"[auth]\nmode = \"basic\"", "auth.mode"},
		{"[llama]\nload_mode = \"mmap\"", "llama.load_mode"},
		{"[llama]\nhost = \"0.0.0.0\"", "llama.host"},
		{"[llama]\npinned_commit = \"e1472722\"", "llama.pinned_commit"},
		{"[llama]\nbin = \"llama-server\"", "llama.bin"},
		{"[llama]\nmin_ctx = 0", "llama.min_ctx"},
		{"[sandbox]\nverify_timeout_s = 2000", "sandbox.verify_timeout_s"},
		{"[sandbox]\npids_max = -1", "sandbox.pids_max"},
		{"[watchdog]\ncpu_resume_c = 86", "watchdog.cpu_resume_c"},
		{"[retention]\nworkspaces_days = 0", "retention.workspaces_days"},
		{"[queue]\nchat_max_wait = 60", "queue.chat_max_wait"},
		{"[quue]\nidle_evals = true", "quue"},
		{"[server]\nport = \"8420\"", "port"},
		{"[server\n", "toml: line "},
	} {
		_, err := load(t, tc.text)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: got error %v, want one naming %s", tc.text, err, tc.want)
		}
	}
	if _, err := Load(filepath.Join(t.TempDir(), "missing.toml")); err == nil {
		t.Error("a missing file was accepted")
	}
}

func TestEveryProblemIsReportedAtOnce(t *testing.T) {
	_, err := load(t, "[auth]\nmode = \"bearer\"\n[llama]\nload_mode = \"mmap\"\n")
	if err == nil || !strings.Contains(err.Error(), "auth.mode") || !strings.Contains(err.Error(), "llama.load_mode") {
		t.Errorf("got %v", err)
	}
}

// escalation_retry defaults to true and can be turned off (§8.6, §12.4).
func TestEscalationRetry(t *testing.T) {
	for text, want := range map[string]bool{
		"":                                    true,
		"[llama]\nescalation_retry = false\n": false,
		"[llama]\nescalation_retry = true\n":  true,
	} {
		c, err := load(t, text)
		if err != nil {
			t.Fatal(err)
		}
		if c.Llama.EscalationRetry != want {
			t.Errorf("%q: escalation_retry = %v, want %v", text, c.Llama.EscalationRetry, want)
		}
	}
}
