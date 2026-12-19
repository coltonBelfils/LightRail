#!/usr/bin/env bash
# Provisions lenovo-llm for LightRail (spec §12.3). Run as root on the host:
#
#   sudo scripts/provision-host.sh
#
# Safe to run again: each step checks first and changes nothing that is
# already in place. Later provisioning steps (pinned tools, the lightrail
# user, llama-server) are added here as their own sections.
set -euo pipefail

log() { printf '%s\n' "provision-host: $*"; }
die() { printf '%s\n' "provision-host: $*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run as root (sudo $0)"
. /etc/os-release
[ "${ID:-}" = debian ] || die "expected Debian, found ${ID:-unknown}"

# --- Debian packages -------------------------------------------------------
# bubblewrap 0.11+ for --overlay; gcc and libc6-dev for go test -race and CGO;
# cmake, g++ and make to build the pinned llama-server.
PACKAGES=(
    bubblewrap slirp4netns ripgrep
    python3-venv python3-pytest
    gcc libc6-dev
    cmake g++ make
)

missing=()
for pkg in "${PACKAGES[@]}"; do
    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q '^install ok installed$'; then
        missing+=("$pkg")
    fi
done

if [ "${#missing[@]}" -eq 0 ]; then
    log "Debian packages already installed"
else
    log "installing: ${missing[*]}"
    apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends "${missing[@]}"
fi

bwrap_version=$(dpkg-query -W -f='${Version}' bubblewrap)
dpkg --compare-versions "$bwrap_version" ge 0.11 \
    || die "bubblewrap $bwrap_version is older than 0.11, which --overlay needs"

for cmd in bwrap slirp4netns rg gcc g++ cmake make; do
    command -v "$cmd" >/dev/null || die "$cmd not found after install"
done
python3 -c 'import venv, ensurepip' 2>/dev/null || die "python3 venv support is missing"
python3 -m pytest --version >/dev/null 2>&1 || die "pytest not found after install"

# --- Pinned tools (§12.3) --------------------------------------------------
# Release builds for x86-64 glibc, each with the SHA-256 that go.dev or the
# GitHub release lists for it. A download whose checksum differs is refused.
# To move a pin, change the version and the checksum together.
GO_VERSION=1.27.5
GO_SHA256=174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91
RUFF_VERSION=0.17.8
RUFF_SHA256=eb8f0373b712c82e328f85665d1db98ca3442c7e3a7bf6ba64bc9cbaaf94d5d5
UV_VERSION=0.14.0
UV_SHA256=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9
AST_GREP_VERSION=0.51.4
AST_GREP_SHA256=d45e3e09868fe7feda84a8d3ea507529c651b5a251e4a39b628a4030180b02e1

[ "$(uname -m)" = x86_64 ] || die "pinned tools are for x86_64, found $(uname -m)"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# fetch URL SHA256 FILE: download URL to $tmp/FILE and check its checksum.
fetch() {
    curl -fsSL --retry 3 -o "$tmp/$3" "$1"
    printf '%s  %s\n' "$2" "$tmp/$3" | sha256sum --check --quiet --strict \
        || die "checksum mismatch for $1; refusing to install it"
}

# Go is unpacked whole into /usr/local/go; /usr/local/bin gets links to it.
if [ "$(/usr/local/go/bin/go env GOVERSION 2>/dev/null)" = "go$GO_VERSION" ]; then
    log "go $GO_VERSION already installed"
else
    log "installing go $GO_VERSION"
    fetch "https://go.dev/dl/go$GO_VERSION.linux-amd64.tar.gz" "$GO_SHA256" go.tar.gz
    rm -rf /usr/local/go
    tar -C /usr/local -xzf "$tmp/go.tar.gz"
fi
ln -sfn /usr/local/go/bin/go /usr/local/bin/go
ln -sfn /usr/local/go/bin/gofmt /usr/local/bin/gofmt

if [ "$(/usr/local/bin/ruff --version 2>/dev/null)" = "ruff $RUFF_VERSION" ]; then
    log "ruff $RUFF_VERSION already installed"
else
    log "installing ruff $RUFF_VERSION"
    fetch "https://github.com/astral-sh/ruff/releases/download/$RUFF_VERSION/ruff-x86_64-unknown-linux-gnu.tar.gz" \
        "$RUFF_SHA256" ruff.tar.gz
    tar -C "$tmp" -xzf "$tmp/ruff.tar.gz"
    install -o root -g root -m 0755 "$tmp/ruff-x86_64-unknown-linux-gnu/ruff" /usr/local/bin/ruff
fi

if [ "$(/usr/local/bin/uv --version 2>/dev/null | cut -d' ' -f1-2)" = "uv $UV_VERSION" ]; then
    log "uv $UV_VERSION already installed"
else
    log "installing uv $UV_VERSION"
    fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
        "$UV_SHA256" uv.tar.gz
    tar -C "$tmp" -xzf "$tmp/uv.tar.gz"
    install -o root -g root -m 0755 "$tmp/uv-x86_64-unknown-linux-gnu/uv" /usr/local/bin/uv
    install -o root -g root -m 0755 "$tmp/uv-x86_64-unknown-linux-gnu/uvx" /usr/local/bin/uvx
fi

# The release zip also holds an "sg" copy. It is not installed: Debian's
# /usr/bin/sg is a login utility, so LightRail always calls ast-grep.
if [ "$(/usr/local/bin/ast-grep --version 2>/dev/null)" = "ast-grep $AST_GREP_VERSION" ]; then
    log "ast-grep $AST_GREP_VERSION already installed"
else
    log "installing ast-grep $AST_GREP_VERSION"
    fetch "https://github.com/ast-grep/ast-grep/releases/download/$AST_GREP_VERSION/app-x86_64-unknown-linux-gnu.zip" \
        "$AST_GREP_SHA256" ast-grep.zip
    mkdir "$tmp/ast-grep"
    python3 -m zipfile -e "$tmp/ast-grep.zip" "$tmp/ast-grep"
    install -o root -g root -m 0755 "$tmp/ast-grep/ast-grep" /usr/local/bin/ast-grep
fi
[ ! -e /usr/local/bin/sg ] || die "/usr/local/bin/sg exists and would shadow Debian's /usr/bin/sg"

# --- Memory pressure (PSI)-------------------------------------------------
# The watchdog reads /proc/pressure/memory (§9.4). Enabling PSI means adding
# psi=1 to the kernel command line and rebooting, so this only reports.
if [ -e /proc/pressure/memory ]; then
    log "PSI memory pressure is available"
else
    die "/proc/pressure/memory is missing: add psi=1 to /etc/kernel/cmdline and reboot (ask the user first)"
fi

# --- lightrail user and directories (§12.1) --------------------------------
# lightraild and its sandboxes run as lightrail, which has no sudo. An existing
# account is kept as it is: on lenovo-llm it is also the SSH login used to
# test host features from music-pi.
if id lightrail >/dev/null 2>&1; then
    log "user lightrail exists"
else
    log "creating system user lightrail"
    useradd --system --user-group --home-dir /var/lib/lightrail --no-create-home \
        --shell /usr/sbin/nologin lightrail
fi
for group in sudo adm disk docker lxd; do
    if id -nG lightrail | tr ' ' '\n' | grep -qx "$group"; then
        die "lightrail is in the privileged group $group"
    fi
done

# Owned by lightrail. Ownership is set per directory, and for models/ on its
# files too, so model files staged by admin are kept, not moved.
for dir in \
    /var/lib/lightrail \
    /var/lib/lightrail/models \
    /var/lib/lightrail/kv_slots \
    /var/lib/lightrail/bank \
    /var/lib/lightrail/bank/packages \
    /var/lib/lightrail/mirrors \
    /var/lib/lightrail/cas \
    /var/lib/lightrail/runs \
    /var/cache/lightrail
do
    install -d -o lightrail -g lightrail -m 0750 "$dir"
done
find /var/lib/lightrail/models -maxdepth 1 -type f ! -user lightrail \
    -exec chown lightrail:lightrail {} + -exec chmod 0640 {} +

# Configuration is read by lightrail but changed only by root.
install -d -o root -g lightrail -m 0750 /etc/lightrail

# --- Ollama off (§12.3) ----------------------------------------------------
# lightraild runs its own llama-server, and only one model fits in RAM. Ollama
# stays installed (its models are copied into /var/lib/lightrail/models), but
# it must not start at boot. For an Ollama benchmark, stop lightraild first.
if systemctl cat ollama.service >/dev/null 2>&1; then
    if systemctl is-enabled --quiet ollama.service || systemctl is-active --quiet ollama.service; then
        log "disabling and stopping ollama"
        systemctl disable --now ollama.service
    else
        log "ollama already disabled and stopped"
    fi
else
    log "ollama is not installed"
fi

log "done"
