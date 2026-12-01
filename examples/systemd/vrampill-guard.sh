#!/bin/bash
# Locate the target GPU by BOARD SERIAL and quarantine its defective VRAM cells.
#
# Resolving by serial rather than CUDA index is deliberate: the index changes
# whenever cards are moved between slots. The serial does not.
#
# If the target card is not installed at all (e.g. it is away for RMA), this
# writes the marker and keeps running, so dependent services are NOT blocked.
# The quarantine is only needed when the defective card is actually present.
# It stays running rather than exiting because the gate is bound to this
# service: if it exited, the gate and every workload bound to it would stop.
#
# Set REQUIRE_CARD=1 on a machine where the card is never meant to be absent.
# A serial that does not match (a typo, or a card that reports a blank serial)
# is otherwise indistinguishable from "card removed" and would let workloads
# start with no quarantine. With REQUIRE_CARD=1 it fails closed instead.
#
# Required:
#   BAD_SERIAL   board serial of the defective card
#                (find it with: nvidia-smi --query-gpu=index,serial --format=csv)
set -u

# (Not ": ${BAD_SERIAL:?...}": an apostrophe in that message made bash read the
# rest of the file as one unterminated string, so the script never ran.)
if [ -z "${BAD_SERIAL:-}" ]; then
  echo "FATAL: set BAD_SERIAL to the defective card's board serial"
  exit 1
fi
READY="${READY:-/run/user/$(id -u)/vrampill.ready}"
PILL="${PILL:-$HOME/gpu-vram-quarantine/vrampill}"
CHUNK_MIB="${CHUNK_MIB:-8}"
FIND_SECONDS="${FIND_SECONDS:-1800}"
QUIET_SECONDS="${QUIET_SECONDS:-180}"
REQUIRE_CARD="${REQUIRE_CARD:-0}"

# nvidia-smi numbers cards in PCI bus order; CUDA's default order is "fastest
# first". Make CUDA use PCI order too, so the index found below is the same
# card when it is handed to vrampill as --device.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

rm -f "$READY"

if [ ! -x "$PILL" ]; then
  echo "FATAL: $PILL missing or not executable"
  exit 5
fi

# On cold boot systemd can beat the driver to readiness.
for _ in $(seq 1 30); do
  nvidia-smi -L >/dev/null 2>&1 && break
  sleep 2
done

MAP=$(nvidia-smi --query-gpu=index,serial --format=csv,noheader 2>/dev/null)
if [ -z "$MAP" ]; then
  echo "FATAL: nvidia-smi returned no GPUs"
  exit 6
fi
echo "GPUs present:"
echo "$MAP" | sed 's/^/  /'

IDX=$(echo "$MAP" | awk -F', *' -v s="$BAD_SERIAL" '$2==s {print $1; exit}')

if [ -z "$IDX" ]; then
  if [ "$REQUIRE_CARD" = "1" ]; then
    echo "FATAL: no card with serial $BAD_SERIAL, and REQUIRE_CARD=1."
    echo "Refusing to treat this as 'card removed'. Check the serial above."
    exit 7
  fi
  echo "Card with serial $BAD_SERIAL is NOT installed. No quarantine required."
  { echo "status=card-absent"; echo "serial=$BAD_SERIAL"; } > "$READY"
  # Stay alive so the gate, which is bound to this service, stays up.
  exec sleep infinity
fi

echo "Target card found at GPU index $IDX. Starting quarantine."
exec "$PILL" --device "$IDX" --chunk-mib "$CHUNK_MIB" \
     --find-seconds "$FIND_SECONDS" --quiet-seconds "$QUIET_SECONDS" \
     --ready-file "$READY"
