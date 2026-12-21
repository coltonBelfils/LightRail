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
# kernel must reclaim something.
#
# memory.low is best effort: the kernel reclaims protected memory when it
# finds too little elsewhere. So each condition below runs twice, protected
# (llama/ memory.low covers the stand-in, the slice has 14000M) and as a
# control with lightrail.slice memory.low 0:
#
#   swappiness  unprotected page cache in system.slice
#   10          none           the host's own setting (99-lenovo-llm.conf)
#   10          OTHER_CACHE_MIB
#   60          none           the kernel default, set for the run only
#   60          OTHER_CACHE_MIB
#
# A low event is a reclaim from a cgroup inside its effective protection, so
# low events in the protected run and none in the control show the slice's
# protection reaches llama/ (LTRL-84's criterion since the LTRL-268
# decision). Whether the kernel also kept llama/'s page cache is reported,
# not failed: on lenovo-llm it did not, in any condition (§9.3).
# Exit 0 when the protection reached llama/ in every condition, 1 when it did
# not in one, 2 when one is inconclusive (no low events and nothing
# reclaimed, so no pressure reached llama/).
# Takes about 15 minutes, swaps the filler out while it runs, and restores
# vm.swappiness when it ends.
set -eu

HOLD_ANON_MIB=${HOLD_ANON_MIB:-8192}
HOLD_FILE_MIB=${HOLD_FILE_MIB:-2048}
OTHER_CACHE_MIB=${OTHER_CACHE_MIB:-3072}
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
need=$((HOLD_ANON_MIB + HOLD_FILE_MIB + OTHER_CACHE_MIB + 512))
if [ "$(meminfo MemAvailable)" -lt $need ]; then
	echo "only $(meminfo MemAvailable) MiB available; need $need" >&2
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
otherfile=/var/tmp/ltrl84-other.bin
swappiness0=$(cat /proc/sys/vm/swappiness)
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
	rm -f "$cachefile" "$otherfile"
}
cleanup() {
	systemctl stop ltrl84-filler.service ltrl84-other.service 2>/dev/null || true
	echo "$swappiness0" >/proc/sys/vm/swappiness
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
# Unprotected page cache: a file written and synced from system.slice.
cat >"$work/other.py" <<'EOF'
import os, sys
path, mib = sys.argv[1], int(sys.argv[2])
fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
chunk = b"\x3c" * (1 << 20)
for _ in range(mib):
    os.write(fd, chunk)
os.fsync(fd)
os.close(fd)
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

# phase <name> <slice memory.low bytes> <swappiness> <unprotected cache MiB>
# Sets PH_RECLAIMED_MIB, PH_FILE_BEFORE, PH_FILE_MIN, PH_LOW_EVENTS, PH_SWAP_MIB.
phase() {
	name=$1
	echo "$3" >/proc/sys/vm/swappiness
	sync
	echo 3 >/proc/sys/vm/drop_caches
	echo "$2" >"$slice_low"
	runuser -u lightrail -- mkdir "$llama"
	runuser -u lightrail -- sh -c "echo 0 >$llama/memory.swap.max; echo $low >$llama/memory.low"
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
	# The baseline is taken before the unprotected cache is written, so any
	# reclaim that writing it causes counts too.
	steal0=$(stat_of "$llama/memory.stat" pgsteal)
	low0=$(stat_of "$llama/memory.events" low)
	file0=$(($(stat_of "$llama/memory.stat" file) >> 20))
	if [ "$4" -gt 0 ]; then
		systemd-run -q --wait --unit=ltrl84-other --slice=system.slice --collect \
			/usr/bin/python3 "$work/other.py" "$otherfile" "$4"
		sample "$name" 0
	fi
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
	say "$name: swappiness $3, unprotected cache $4 MiB, slice memory.low $(($2 >> 20)) MiB; filler $fill MiB for ${t} s, ${PH_SWAP_MIB} MiB swapped; llama/ page cache $file0 -> min $filemin MiB, reclaimed $PH_RECLAIMED_MIB MiB, low events $PH_LOW_EVENTS"
	stop_llama
}

low=$(((HOLD_ANON_MIB + HOLD_FILE_MIB + 512) << 20))
slice=$((14000 << 20))
say "LTRL-84 memory.low check, $(date -Is), kernel $(uname -r), $(systemctl --version | head -1), lru_gen $(cat /sys/kernel/mm/lru_gen/enabled 2>/dev/null || echo none), host swappiness $swappiness0"
say "stand-in: $HOLD_ANON_MIB MiB anonymous + $HOLD_FILE_MIB MiB page cache in llama/ (memory.low $((low >> 20)) MiB); filler asks for MemAvailable + $OVERSHOOT_MIB MiB"
say "lightrail.slice memory.low $(cat "$slice_low"), lightraild.service memory.low $(cat "$unit/memory.low"), memory.swap.max $(cat "$unit/memory.swap.max")"

fail=0
inconclusive=0
held=""
for cond in "10 0" "10 $OTHER_CACHE_MIB" "60 0" "60 $OTHER_CACHE_MIB"; do
	set -- $cond
	sw=$1 other=$2
	label="swappiness $sw, unprotected cache $other MiB"
	phase "protected-sw$sw-cache$other" "$slice" "$sw" "$other"
	p_recl=$PH_RECLAIMED_MIB p_low=$PH_LOW_EVENTS p_min=$PH_FILE_MIN p_before=$PH_FILE_BEFORE p_swap=$PH_SWAP_MIB
	phase "control-sw$sw-cache$other" 0 "$sw" "$other"
	c_recl=$PH_RECLAIMED_MIB c_low=$PH_LOW_EVENTS
	echo "$slice" >"$slice_low"
	# Reached: low events with the slice and none without it, or the
	# protected run kept its cache while the control lost it.
	if [ "$p_recl" -le $((HOLD_FILE_MIB / 50)) ] && [ "$p_low" -eq 0 ] && [ "$p_min" -ge $((p_before * 98 / 100)) ]; then
		if [ "$c_recl" -lt $((HOLD_FILE_MIB / 4)) ] || [ "$p_swap" -lt 512 ]; then
			say "INCONCLUSIVE  $label: nothing reclaimed from llama/ with or without the slice (control $c_recl MiB, $p_swap MiB swapped)"
			inconclusive=1
		else
			say "HELD  $label: llama/ kept its page cache ($p_recl MiB reclaimed); the control lost $c_recl MiB"
			held="$held [$label]"
		fi
	elif [ "$p_low" -gt 0 ] && [ "$c_low" -eq 0 ]; then
		say "REACHED  $label: the protection reached llama/ ($p_low low events, none in the control); best effort, the kernel still reclaimed $p_recl MiB of its page cache"
	else
		say "FAIL  $label: no protection reached llama/: $p_recl MiB reclaimed, $p_low low events (control: $c_recl MiB, $c_low low events)"
		fail=1
	fi
done
echo "$swappiness0" >/proc/sys/vm/swappiness
say "page cache kept under:${held:- none}"

if [ $fail -ne 0 ]; then
	exit 1
fi
if [ $inconclusive -ne 0 ]; then
	exit 2
fi
say "PASS"
