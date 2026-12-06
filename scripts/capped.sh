#!/usr/bin/env bash
# Run a job under a hard memory limit and one-at-a-time lock.
#
#   scripts/capped.sh <command> [args...]          # defaults: 8 GB of RAM, 4 CPU cores
#   MEM_MAX=16G CPU_MAX=800% scripts/capped.sh <command> ...
#   LOCK_WAIT=7200 scripts/capped.sh <command> ...  # queue behind the running GPU job
#
# Written for a desktop that trains while it is also in use. A job that grows past MEM_MAX is
# killed alone (exit code 137) instead of the kernel picking a desktop program; it is the first
# thing the kernel would pick anyway (choom), it cannot take more than CPU_MAX of processor time
# and runs at low priority, a second GPU job cannot start while one is running (lock on
# logs/gpu.lock; set NO_LOCK=1 for CPU-only work), and the job is stopped if the machine as a whole
# has less than MIN_AVAIL_KB (default 2.5 GB) of memory available. Available means the kernel's
# MemAvailable plus any ZFS cache that can be dropped at once (scripts/mem_available_kb.sh), since
# the kernel's figure leaves that cache out. As a backstop the job is also stopped when the
# kernel's own figure falls under MIN_KERNEL_KB (default 1.2 GB).
#
# Needs a Linux desktop with systemd user sessions (systemd-run --user), flock and choom.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOCK=(flock -n logs/gpu.lock)                                   # fail at once if the GPU is taken
[ -n "${LOCK_WAIT:-}" ] && LOCK=(flock -w "$LOCK_WAIT" logs/gpu.lock)   # or wait up to LOCK_WAIT seconds
[ -n "${NO_LOCK:-}" ] && LOCK=()
UNIT="${UNIT_NAME:-urdu-asr-$$-$(date +%s)}"   # UNIT_NAME lets a caller stop the job by name
# Guard: the limit above bounds this job, not the machine. If the whole machine runs short of memory
# (other programs growing), the job is stopped rather than left to compete with the desktop.
GUARD='while kill -0 $$ 2>/dev/null && sleep 10; do k=$(awk "/MemAvailable/{print \$2}" /proc/meminfo); a=$("$MEM_SCRIPT" 2>/dev/null); [ -n "$a" ] || a=$k; if [ "$a" -lt "$MIN_AVAIL_KB" ] || [ "$k" -lt "$MIN_KERNEL_KB" ]; then echo "capped.sh: machine has only $((a/1024)) MB available ($((k/1024)) MB without droppable disk cache), stopping this job" >&2; systemctl --user kill --signal=KILL "$UNIT.scope"; fi; done'
export UNIT MIN_AVAIL_KB="${MIN_AVAIL_KB:-2500000}" MIN_KERNEL_KB="${MIN_KERNEL_KB:-1200000}" MEM_SCRIPT="$PWD/scripts/mem_available_kb.sh"
exec systemd-run --user --scope --quiet --unit="$UNIT" -p MemoryMax="${MEM_MAX:-8G}" -p MemorySwapMax=0 \
     -p CPUQuota="${CPU_MAX:-400%}" -p CPUWeight=20 -p IOWeight=20 \
     choom -n 1000 -- nice -n 15 bash -c "( $GUARD ) & exec \"\$@\"" capped "${LOCK[@]}" "$@"
