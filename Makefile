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

# Runs the tests tagged "host" on lenovo-llm: the ones that need the model,
# cgroups or the sandbox.
test-host:
	@echo "test-host: not set up yet (LTRL-54)" >&2; exit 1

clean:
	rm -rf bin
