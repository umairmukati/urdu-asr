#!/usr/bin/env bash
# Memory the machine can still hand out, in kB: the kernel's MemAvailable plus the part of the ZFS
# cache (ARC) that can be dropped at once.
#
# MemAvailable leaves the ARC out. On a ZFS machine the ARC may grow to nearly all of the RAM
# (c_max) while training reads audio, and it only gives memory back once about 2 GB are left, so
# MemAvailable alone reads "almost full" on a machine whose memory is mostly droppable cache.
# Counted here: the evictable data and metadata, and never more than the ARC holds above its
# minimum size.
ARC=/proc/spl/kstat/zfs/arcstats
[ -r "$ARC" ] || ARC=/dev/null
exec awk 'NR == FNR { if ($1 == "MemAvailable:") a = $2; next }
          $1 == "size" { s = $3 } $1 == "c_min" { m = $3 }
          $1 ~ /^m[rf]u_evictable_(data|metadata)$/ { e += $3 }
          END { r = s - m; if (e < r) r = e; if (r < 0) r = 0; printf "%d\n", a + r / 1024 }' /proc/meminfo "$ARC"
