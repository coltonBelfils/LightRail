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
# cmake and g++ to build the pinned llama-server.
PACKAGES=(
    bubblewrap slirp4netns ripgrep
    python3-venv python3-pytest
    gcc libc6-dev
    cmake g++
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

for cmd in bwrap slirp4netns rg gcc g++ cmake; do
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

log "done"
