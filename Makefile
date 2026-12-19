# PKG narrows test and vet to some packages: make test PKG=./internal/store/...
PKG ?= ./...

# The race detector cannot run on kernels with 16K pages (Raspberry Pi 5), so
# tests run without it there and with it everywhere else, lenovo-llm included.
ifeq ($(shell getconf PAGESIZE),16384)
RACE ?=
else
RACE ?= -race
endif

# go-sqlite3 leaves FTS5 out unless this tag asks for it.
TAGS := -tags sqlite_fts5

.PHONY: build test vet test-host clean

build:
	go build $(TAGS) -o bin/ ./cmd/lightraild ./cmd/lr

test:
	go test $(TAGS) $(RACE) $(PKG)

vet:
	go vet $(TAGS) $(PKG)

# Copies the working tree to lenovo-llm, then vets and tests it there with the
# "host" tag, which adds the tests that need the model, cgroups or the sandbox.
test-host:
	PKG='$(PKG)' scripts/host-test.sh

clean:
	rm -rf bin
