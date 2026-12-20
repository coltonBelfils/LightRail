#!/bin/sh
# Question 4 (LTRL-69): run the harness -memprobe as a unit laid out like
# spec §12.2 lightraild.service. Usage: q4-run.sh UNIT ARGS...
# Needs lightrail.slice (MemoryLow=14000M, §12.2; a copy in
# /run/systemd/system will do) and the harness built as
# ~lightrail/spike/bin/harness. See spike/q4_memory.md.
unit=$1; shift
exec sudo systemd-run --wait --unit="$unit" --slice=lightrail.slice --collect \
  -p User=lightrail -p Group=lightrail \
  -p "Delegate=cpu memory pids" -p DelegateSubgroup=daemon \
  -p OOMPolicy=continue -p KillMode=control-group \
  -p MemorySwapMax=0 -p MemoryLow=14000M -p OOMScoreAdjust=-200 \
  -p LimitNOFILE=65536 \
  -p WorkingDirectory=/home/lightrail/lightrail-build \
  -p StandardOutput=file:/home/lightrail/spike/logs/q4/$unit.txt \
  -p StandardError=file:/home/lightrail/spike/logs/q4/$unit.txt \
  /home/lightrail/spike/bin/harness -out /home/lightrail/spike/logs/q4 "$@"
