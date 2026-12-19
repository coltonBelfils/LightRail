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

# --- Memory pressure (PSI) -------------------------------------------------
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
