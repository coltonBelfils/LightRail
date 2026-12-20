#!/bin/sh
# Checks deploy/lightrail.slice and deploy/lightraild.service on lenovo-llm
# without installing them (LTRL-82). Run as root from the repository root:
#
#   sudo deploy/check-units.sh
#
# It verifies both units, then starts them from /run/systemd/system (gone on
# reboot) with a drop-in that replaces the daemon with a stub. The stub sends
# READY=1 from the main process and sleeps. It checks the slice, the daemon/
# subgroup and the delegated controllers, then stops and removes everything.
set -eu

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

run=/run/systemd/system
cleanup() {
	systemctl stop lightraild.service 2>/dev/null || true
	rm -rf "$run/lightraild.service" "$run/lightraild.service.d" "$run/lightrail.slice"
	systemctl daemon-reload
}
trap cleanup EXIT

fail=0
check() {
	if [ "$1" = ok ]; then
		echo "ok    $2"
	else
		echo "FAIL  $2" >&2
		fail=1
	fi
}

# The daemon is not installed yet, so verify reports only that its binary is
# missing; anything else fails.
out=$(systemd-analyze verify deploy/lightrail.slice deploy/lightraild.service 2>&1 || true)
other=$(printf '%s\n' "$out" | grep -v '^$' | grep -v '/usr/local/bin/lightraild' || true)
[ -z "$other" ] && check ok "systemd-analyze verify" || { printf '%s\n' "$other" >&2; check fail "systemd-analyze verify"; }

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

cg=/sys/fs/cgroup/lightrail.slice/lightraild.service
pid=$(systemctl show -P MainPID lightraild.service)
[ "$(systemctl is-active lightraild.service)" = active ] && check ok "the unit is active (READY=1 accepted)" || check fail "the unit is active"
[ "$(systemctl show -P Slice lightraild.service)" = lightrail.slice ] && check ok "Slice=lightrail.slice" || check fail "Slice=lightrail.slice"
[ "$(cat /proc/"$pid"/cgroup)" = "0::/lightrail.slice/lightraild.service/daemon" ] && check ok "main process in daemon/" || check fail "main process in daemon/: $(cat /proc/"$pid"/cgroup)"
# Delegation makes the controllers available to the unit; lightraild turns
# them on for its children itself (§9.3), which it can because the daemon
# sits in daemon/, not in the unit's own cgroup.
for c in cpu memory pids; do
	grep -qw "$c" "$cg/cgroup.controllers" && check ok "$c delegated" || check fail "$c delegated: $(cat "$cg/cgroup.controllers")"
done
if runuser -u lightrail -- sh -c "echo '+cpu +memory +pids' >$cg/cgroup.subtree_control" &&
	[ "$(cat "$cg/cgroup.subtree_control")" = "cpu memory pids" ]; then
	check ok "lightrail can enable cpu, memory and pids for its children"
else
	check fail "lightrail cannot enable the controllers: $(cat "$cg/cgroup.subtree_control")"
fi
[ "$(stat -c %U "$cg/cgroup.procs")" = lightrail ] && check ok "lightrail owns the delegated tree" || check fail "owner of $cg"
[ "$(ps -o user= -p "$pid")" = lightrail ] && check ok "runs as lightrail" || check fail "runs as $(ps -o user= -p "$pid")"
[ "$(cat "$cg/memory.swap.max")" = 0 ] && check ok "MemorySwapMax=0" || check fail "memory.swap.max $(cat "$cg/memory.swap.max")"
[ "$(cat "$cg/memory.max")" = max ] && [ "$(cat "$cg/memory.high")" = max ] && check ok "no MemoryMax or MemoryHigh" || check fail "memory.max/high set"
[ "$(cat /sys/fs/cgroup/lightrail.slice/memory.low)" = $((14000 * 1024 * 1024)) ] && check ok "slice MemoryLow=14000M" || check fail "slice memory.low $(cat /sys/fs/cgroup/lightrail.slice/memory.low)"
[ "$(cat /proc/"$pid"/oom_score_adj)" = -200 ] && check ok "OOMScoreAdjust=-200" || check fail "oom_score_adj $(cat /proc/"$pid"/oom_score_adj)"

exit $fail
