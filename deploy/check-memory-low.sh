#!/bin/sh
# Checks that lightrail.slice's MemoryLow reaches llama/ under real memory
# pressure (LTRL-84, §9.3). Run as root from the repository root, after
# deploy/check-units.sh passes:
#
#   sudo deploy/check-memory-low.sh [report-dir]
#
# Like check-units.sh it starts the units from /run/systemd/system with a stub
# daemon, so nothing survives a reboot, and removes everything when it ends.
#
# A stand-in for llama-server in llama/ holds HOLD_ANON_MIB of anonymous
# memory and HOLD_FILE_MIB of clean page cache. llama/ cannot swap
# (MemorySwapMax=0), so the page cache is the part reclaim could take. A
# filler in system.slice then asks for more memory than is available, so the
# kernel must reclaim something. This runs three times:
#
#   protected  llama/ memory.low covers the stand-in; the slice has 14000M
#   leaf-off   llama/ memory.low 0. Reported only: with memory_recursiveprot
#              the unit's MemoryLow=14000M still reaches llama/ unclaimed,
#              so this shows whether llama/ depends on its own value
#   slice-off  control: llama/ memory.low set, lightrail.slice memory.low 0
#              (§9.3's reason for the slice)
#
# It passes when the protected run reclaims almost nothing from llama/ while
# the control reclaims much of its page cache, so the test can tell the two
# apart. Exit 0 pass, 1 fail, 2 inconclusive (no real pressure, or the
# control was not reclaimed either).
# Takes about 10 minutes and swaps the filler out while it runs.
set -eu

HOLD_ANON_MIB=${HOLD_ANON_MIB:-8192}
HOLD_FILE_MIB=${HOLD_FILE_MIB:-2048}
OVERSHOOT_MIB=${OVERSHOOT_MIB:-1536} # the filler asks for MemAvailable + this
FILLER_HOLD_S=15

if [ "$(id -u)" -ne 0 ]; then
	echo "run as root" >&2
	exit 1
fi
if [ -e /etc/systemd/system/lightraild.service ] || systemctl is-active -q lightraild.service; then
	echo "lightraild.service is installed or running; this check would replace it" >&2
	exit 1
fi
if systemctl is-active -q ollama.service; then
	echo "ollama.service is running, and lightraild.service conflicts with it" >&2
	exit 1
fi
if pgrep -x llama-server >/dev/null; then
	echo "llama-server is running; stop it first (it needs the memory this check uses)" >&2
	exit 1
fi
meminfo() { awk -v k="$1:" '$1 == k { print int($2 / 1024) }' /proc/meminfo; }
if [ "$(meminfo MemAvailable)" -lt $((HOLD_ANON_MIB + HOLD_FILE_MIB + 2048)) ]; then
	echo "only $(meminfo MemAvailable) MiB available; need $((HOLD_ANON_MIB + HOLD_FILE_MIB + 2048))" >&2
	exit 1
fi
if [ "$(meminfo SwapFree)" -lt 8192 ]; then
	echo "only $(meminfo SwapFree) MiB of swap free; the filler needs about 4 GiB" >&2
	exit 1
fi

report=${1:-/var/tmp/ltrl84-report}
mkdir -p "$report"
samples=$report/samples.tsv
summary=$report/summary.txt
: >"$summary"
printf 'phase\tt_s\tmem_available_mib\tswap_free_mib\tllama_anon_mib\tllama_file_mib\tllama_pgsteal\tllama_low_events\n' >"$samples"
say() { echo "$*" | tee -a "$summary"; }

run=/run/systemd/system
work=/run/ltrl84
cachefile=/var/tmp/ltrl84-cache.bin
unit=/sys/fs/cgroup/lightrail.slice/lightraild.service
llama=$unit/llama
slice_low=/sys/fs/cgroup/lightrail.slice/memory.low

stop_llama() {
	if [ -d "$llama" ]; then
		echo 1 >"$llama/cgroup.kill" 2>/dev/null || true
		i=0
		while grep -q '^populated 1' "$llama/cgroup.events" 2>/dev/null && [ $i -lt 100 ]; do
			sleep 0.1
			i=$((i + 1))
		done
		rmdir "$llama" 2>/dev/null || true
	fi
	rm -f "$cachefile"
}
cleanup() {
	systemctl stop ltrl84-filler.service 2>/dev/null || true
	stop_llama
	systemctl stop lightraild.service 2>/dev/null || true
	rm -rf "$run/lightraild.service" "$run/lightraild.service.d" "$run/lightrail.slice" "$work"
	systemctl daemon-reload
}
trap cleanup EXIT
trap 'exit 130' INT TERM

mkdir -p "$work"
# The stand-in: anonymous memory touched page by page, then a file written
# and synced from inside llama/, so its clean page cache is charged there.
cat >"$work/holder.py" <<'EOF'
import mmap, os, sys, time
anon, filemib, path, ready = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
m = mmap.mmap(-1, anon << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for off in range(0, anon << 20, 4096):
    m[off] = 1
try:
    os.unlink(path)
except FileNotFoundError:
    pass
fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
chunk = b"\x5a" * (1 << 20)
for _ in range(filemib):
    os.write(fd, chunk)
os.fsync(fd)
os.close(fd)
open(ready, "w").close()
while True:
    time.sleep(3600)
EOF
# The filler: anonymous memory in system.slice, touched once, then held.
cat >"$work/filler.py" <<'EOF'
import mmap, sys, time
mib, hold = int(sys.argv[1]), int(sys.argv[2])
m = mmap.mmap(-1, mib << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for off in range(0, mib << 20, 4096):
    m[off] = 1
time.sleep(hold)
EOF

cp deploy/lightrail.slice deploy/lightraild.service "$run/"
mkdir -p "$run/lightraild.service.d"
cat >"$run/lightraild.service.d/stub.conf" <<'EOF'
[Service]
ExecStart=
ExecStart=/usr/bin/systemd-notify --ready --exec \; /bin/sleep infinity
WatchdogSec=0
EOF
systemctl daemon-reload
systemctl start lightraild.service
# What lightraild does at start (§9.3), as the lightrail user.
runuser -u lightrail -- sh -c "echo '+cpu +memory +pids' >$unit/cgroup.subtree_control"

stat_of() { awk -v k="$2" '$1 == k { print $2 }' "$1"; }
sample() {
	printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$(meminfo MemAvailable)" "$(meminfo SwapFree)" \
		$(($(stat_of "$llama/memory.stat" anon) >> 20)) $(($(stat_of "$llama/memory.stat" file) >> 20)) \
		"$(stat_of "$llama/memory.stat" pgsteal)" "$(stat_of "$llama/memory.events" low)" >>"$samples"
}

# phase <name> <llama memory.low bytes> <slice memory.low bytes>
# Sets PH_RECLAIMED_MIB, PH_FILE_BEFORE, PH_FILE_MIN, PH_LOW_EVENTS, PH_SWAP_MIB.
phase() {
	name=$1
	sync
	echo 3 >/proc/sys/vm/drop_caches
	echo "$3" >"$slice_low"
	runuser -u lightrail -- mkdir "$llama"
	runuser -u lightrail -- sh -c "echo 0 >$llama/memory.swap.max; echo $2 >$llama/memory.low"
	rm -f "$work/ready"
	sh -c "echo \$\$ >$llama/cgroup.procs && exec python3 $work/holder.py $HOLD_ANON_MIB $HOLD_FILE_MIB $cachefile $work/ready" &
	i=0
	while [ ! -e "$work/ready" ]; do
		sleep 1
		i=$((i + 1))
		if [ $i -ge 300 ]; then
			say "$name: the stand-in did not get ready in 5 minutes"
			exit 1
		fi
	done
	sleep 2
	sample "$name" 0
	steal0=$(stat_of "$llama/memory.stat" pgsteal)
	low0=$(stat_of "$llama/memory.events" low)
	file0=$(($(stat_of "$llama/memory.stat" file) >> 20))
	swap0=$(meminfo SwapFree)
	fill=$(($(meminfo MemAvailable) + OVERSHOOT_MIB))
	systemd-run -q --unit=ltrl84-filler --slice=system.slice --collect -p OOMScoreAdjust=500 -p RuntimeMaxSec=600 \
		/usr/bin/python3 "$work/filler.py" "$fill" "$FILLER_HOLD_S"
	t=0
	filemin=$file0
	swapmin=$swap0
	while systemctl is-active -q ltrl84-filler.service; do
		sleep 2
		t=$((t + 2))
		sample "$name" "$t"
		f=$(($(stat_of "$llama/memory.stat" file) >> 20))
		[ "$f" -lt "$filemin" ] && filemin=$f
		s=$(meminfo SwapFree)
		[ "$s" -lt "$swapmin" ] && swapmin=$s
	done
	PH_RECLAIMED_MIB=$((($(stat_of "$llama/memory.stat" pgsteal) - steal0) * 4096 >> 20))
	PH_LOW_EVENTS=$(($(stat_of "$llama/memory.events" low) - low0))
	PH_FILE_BEFORE=$file0
	PH_FILE_MIN=$filemin
	PH_SWAP_MIB=$((swap0 - swapmin))
	say "$name: llama/ memory.low $(($2 >> 20)) MiB, slice memory.low $(($3 >> 20)) MiB; filler $fill MiB for ${t} s, ${PH_SWAP_MIB} MiB swapped; llama/ page cache $file0 -> min $filemin MiB, reclaimed $PH_RECLAIMED_MIB MiB, low events $PH_LOW_EVENTS"
	stop_llama
}

low=$(((HOLD_ANON_MIB + HOLD_FILE_MIB + 512) << 20))
slice=$((14000 << 20))
say "LTRL-84 memory.low check, $(date -Is), kernel $(uname -r), $(systemctl --version | head -1)"
say "stand-in: $HOLD_ANON_MIB MiB anonymous + $HOLD_FILE_MIB MiB page cache in llama/; filler asks for MemAvailable + $OVERSHOOT_MIB MiB"
say "lightrail.slice memory.low $(cat "$slice_low"), lightraild.service memory.low $(cat "$unit/memory.low"), memory.swap.max $(cat "$unit/memory.swap.max")"

phase protected "$low" "$slice"
p_recl=$PH_RECLAIMED_MIB p_low=$PH_LOW_EVENTS p_min=$PH_FILE_MIN p_before=$PH_FILE_BEFORE p_swap=$PH_SWAP_MIB
phase leaf-off 0 "$slice"
l_recl=$PH_RECLAIMED_MIB l_low=$PH_LOW_EVENTS
phase slice-off "$low" 0
s_recl=$PH_RECLAIMED_MIB s_low=$PH_LOW_EVENTS
echo "$slice" >"$slice_low"

fail=0
inconclusive=0
# Protected: at most 2% of the page cache reclaimed, no low events, and the
# filler really had to swap.
if [ "$p_swap" -lt 512 ]; then
	say "INCONCLUSIVE  protected: only $p_swap MiB swapped, so there was little pressure"
	inconclusive=1
fi
if [ "$p_recl" -le $((HOLD_FILE_MIB / 50)) ] && [ "$p_low" -eq 0 ] && [ "$p_min" -ge $((p_before * 98 / 100)) ]; then
	say "ok    protected: llama/ kept its page cache ($p_recl MiB reclaimed, $p_low low events)"
else
	say "FAIL  protected: $p_recl MiB reclaimed from llama/, $p_low low events, page cache $p_before -> $p_min MiB"
	fail=1
fi
# A low event is a reclaim from a cgroup inside its effective protection: the
# protection reached llama/, and the kernel overrode it because it found too
# little to reclaim elsewhere (memory.low is best effort).
if [ "$p_low" -gt 0 ] && [ "$s_low" -eq 0 ]; then
	say "info  the slice's protection reached llama/ ($p_low low events, none with the slice at 0), but the kernel reclaimed it anyway"
fi
# The control: at least a quarter of the page cache reclaimed, or the test
# cannot tell protection from no pressure.
if [ "$s_recl" -ge $((HOLD_FILE_MIB / 4)) ]; then
	say "ok    slice-off control: $s_recl MiB reclaimed from llama/ without the slice's protection"
else
	say "INCONCLUSIVE  slice-off control: only $s_recl MiB reclaimed without the slice's protection"
	inconclusive=1
fi
if [ "$l_low" -gt 0 ] || [ "$l_recl" -le $((HOLD_FILE_MIB / 50)) ]; then
	say "info  leaf-off: with llama/ memory.low 0 the unit's MemoryLow still reached llama/ through memory_recursiveprot ($l_low low events, $l_recl MiB reclaimed)"
else
	say "info  leaf-off: no protection reached llama/ with its own memory.low 0 ($l_recl MiB reclaimed, no low events)"
fi

if [ $fail -ne 0 ]; then
	exit 1
fi
if [ $inconclusive -ne 0 ]; then
	exit 2
fi
say "PASS"
