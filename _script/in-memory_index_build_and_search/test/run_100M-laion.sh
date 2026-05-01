#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# NVMe SSDs are on NUMA node 1 on this machine.
SSD_NUMA=1

bash "$SCRIPT_DIR/ssd_profile.sh" -d 100M-laion -bt 64 -pt 16 -numa "$SSD_NUMA"
bash "$SCRIPT_DIR/profile.sh"     -d 100M-laion -l 300989 -t 64
bash "$SCRIPT_DIR/build.sh"       -d 100M-laion -l 300989 -lt 16 -bt 64
# bash "$SCRIPT_DIR/search.sh"      -d 100M-laion -l 300989 -lt 16 -t 32
