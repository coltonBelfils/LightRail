# PKG narrows test and vet to some packages: make test PKG=./internal/store/...
PKG ?= ./...

# The race detector cannot run on kernels with 16K pages (Raspberry Pi 5), so
# tests run without it there and with it everywhere else, lenovo-llm included.
ifeq ($(shell getconf PAGESIZE),16384)
RACE ?=
else
RACE ?= -race
endif

.PHONY: build test vet test-host clean

build:
	go build -o bin/ ./cmd/lightraild ./cmd/lr

test:
	go test $(RACE) $(PKG)

vet:
	go vet $(PKG)

# Runs the tests tagged "host" on lenovo-llm: the ones that need the model,
# cgroups or the sandbox.
test-host:
	@echo "test-host: not set up yet (LTRL-54)" >&2; exit 1

clean:
	rm -rf bin
