#!/usr/bin/env bash
# Builds and tests the working tree on lenovo-llm (spec §12.3). music-pi is
# ARM with bubblewrap 0.8, so the model, cgroup and sandbox tests, which carry
# the build tag "host", run only there. Usually run through make:
#
#   make test-host                          # every package
#   make test-host PKG=./internal/config/...
#
# The tree is sent as git sees it: tracked files plus untracked ones that are
# not ignored, uncommitted changes included. Each run replaces the remote copy,
# so files deleted here are gone there too. The exit code is go test's.
#
# LIGHTRAIL_TEST_HOST  ssh destination (default lenovo-llm, user lightrail)
# LIGHTRAIL_TEST_DIR   directory on the host (default lightrail-build in $HOME)
# PKG                  packages to test (default ./...)
# GOTESTFLAGS          extra go test flags, e.g. -run TestX -v
set -euo pipefail

HOST=${LIGHTRAIL_TEST_HOST:-lenovo-llm}
DIR=${LIGHTRAIL_TEST_DIR:-lightrail-build}
PKG=${PKG:-./...}
GOTESTFLAGS=${GOTESTFLAGS:-}

cd "$(git rev-parse --show-toplevel)"

# Files git knows about, minus tracked files deleted in the working tree.
git ls-files -z --cached --others --exclude-standard \
    | while IFS= read -r -d '' f; do [ -e "$f" ] && printf '%s\0' "$f"; done \
    | tar --create --null --files-from=- --file=- \
    | ssh "$HOST" "rm -rf '$DIR.new' && mkdir -p '$DIR.new' && tar -x -C '$DIR.new' \
        && rm -rf '$DIR' && mv '$DIR.new' '$DIR'"

# Same tags as make test, plus "host"; -race works there (4K pages).
# shellcheck disable=SC2029 # PKG and GOTESTFLAGS are expanded here on purpose.
ssh "$HOST" "cd '$DIR' && go vet -tags 'sqlite_fts5 host' $PKG \
    && go test -tags 'sqlite_fts5 host' -race $GOTESTFLAGS $PKG"
