#!/usr/bin/env bash
# Builds llama-server from the pinned llama.cpp commit and installs it as
# /usr/local/bin/llama-server (spec §4.1, §12.3). Run on lenovo-llm:
#
#   scripts/build-llama.sh            # build as an ordinary user
#   sudo scripts/build-llama.sh --install-only
#
# or in one step as root: sudo scripts/build-llama.sh --install
#
# The flags in §4.1 were checked against this commit. Moving the pin means
# re-running the Layer 0 spike (§13) and updating [llama] pinned_commit.
set -euo pipefail

LLAMA_COMMIT=e14727229fb6b5abacc03f2e4d77e02a3f30b861
LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
SRC_DIR=${LLAMA_SRC_DIR:-$HOME/src/llama.cpp}
BUILD_DIR=$SRC_DIR/build-lightrail
DEST=/usr/local/bin/llama-server

log() { printf '%s\n' "build-llama: $*"; }
die() { printf '%s\n' "build-llama: $*" >&2; exit 1; }

build=1 install=0
case "${1:-}" in
    "") ;;
    --install) install=1 ;;
    --install-only) build=0 install=1 ;;
    *) die "usage: $0 [--install | --install-only]" ;;
esac

if [ "$build" -eq 1 ]; then
    # The host CPU (i7-8550U) has AVX2, FMA and F16C but not AVX-512. Name the
    # instruction sets instead of using -march=native, so the binary does not
    # depend on which machine compiled it.
    grep -qw avx2 /proc/cpuinfo || die "this CPU has no AVX2"

    if [ ! -d "$SRC_DIR/.git" ]; then
        log "cloning $LLAMA_REPO into $SRC_DIR"
        mkdir -p "$(dirname "$SRC_DIR")"
        git clone --filter=blob:none --no-checkout "$LLAMA_REPO" "$SRC_DIR"
    fi
    if ! git -C "$SRC_DIR" cat-file -e "$LLAMA_COMMIT^{commit}" 2>/dev/null; then
        git -C "$SRC_DIR" fetch --filter=blob:none origin "$LLAMA_COMMIT"
    fi
    git -C "$SRC_DIR" -c advice.detachedHead=false checkout --force "$LLAMA_COMMIT"
    [ "$(git -C "$SRC_DIR" rev-parse HEAD)" = "$LLAMA_COMMIT" ] \
        || die "checkout is not at $LLAMA_COMMIT"

    # Static libraries, so the installed binary needs no libllama/libggml
    # beside it. CPU backend only.
    cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
        -DGGML_AVX512=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=ON
    cmake --build "$BUILD_DIR" --target llama-server -j "$(nproc)"

    version=$("$BUILD_DIR/bin/llama-server" --version 2>&1)
    log "built: $(printf '%s' "$version" | tr '\n' ' ')"
    printf '%s' "$version" | grep -q "${LLAMA_COMMIT:0:7}" \
        || die "--version does not name commit ${LLAMA_COMMIT:0:7}"
fi

if [ "$install" -eq 1 ]; then
    [ "$(id -u)" -eq 0 ] || die "--install needs root"
    # With --install-only under sudo, the build is in the invoking user's home.
    if [ "$build" -eq 0 ] && [ -z "${LLAMA_SRC_DIR:-}" ] && [ -n "${SUDO_USER:-}" ]; then
        BUILD_DIR=$(getent passwd "$SUDO_USER" | cut -d: -f6)/src/llama.cpp/build-lightrail
    fi
    [ -x "$BUILD_DIR/bin/llama-server" ] || die "no build at $BUILD_DIR; build first"
    install -o root -g root -m 0755 "$BUILD_DIR/bin/llama-server" "$DEST"
    log "installed $DEST ($(sha256sum "$DEST" | cut -c1-16)...)"
fi
