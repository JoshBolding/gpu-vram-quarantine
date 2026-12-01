# Running the quarantine at boot (systemd user units)

Copy `vrampill.service` and `vrampill-ready.service` into
`~/.config/systemd/user/`, set `BAD_SERIAL` in `vrampill.service` to your card's
board serial, then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now vrampill.service vrampill-ready.service
```

Make every service that allocates VRAM depend on the **gate**, via a drop-in:

```bash
mkdir -p ~/.config/systemd/user/my-gpu-workload.service.d
cp 10-vrampill.conf ~/.config/systemd/user/my-gpu-workload.service.d/
systemctl --user daemon-reload
```

## Why the two-unit split

`vrampill.service` runs for the life of the machine holding the bad memory, so it
never "finishes" and cannot itself signal readiness. `vrampill-ready.service` is a
oneshot that blocks until the marker file appears and then stays active, which is
what your workloads can actually order against.

## Fail-closed behaviour

If the quarantine cannot be established, `vrampill` exits 4, the gate fails, and
dependent services do not start. That is intentional. A search that failed to
provoke the fault looks exactly like a healthy card, and starting a VRAM workload
on that assumption is how you get silent corruption.

Verified (with the earlier `Requires=` units): with the find budget forced to 5
seconds so the search could not succeed, the dependent services stayed inactive
with "A dependency job failed".

The gate also has to fail closed **after** it has passed. Both links in the chain
(workload → gate → `vrampill.service`) use `BindsTo=` rather than `Requires=`.
`Requires=` only reacts to an explicit `systemctl stop`: if `vrampill` crashed,
was OOM-killed or hit a CUDA error, the gate stayed active and workloads kept
running while the freed bad chunk went back into the pool for their next
allocation. With `BindsTo=`, the gate and every workload bound to it stop.
`vrampill.service` restarts itself, but the workloads do not come back on their
own. Start them again once `vrampill-ready.service` is active, after checking why
the holder died.

`ExecStopPost` removes the marker however `vrampill` ends, so a stale
`status=active` can never satisfy the gate on the next start.

The gate waits up to 2100 s (`TIMEOUT`), longer than vrampill's own default
budget of `--find-seconds 1800` + `--quiet-seconds 180`. If you raise those,
raise `TIMEOUT` in the gate's environment, and `TimeoutStartSec` with it.

## A card that is not there, and a serial that does not match

If no installed card has `BAD_SERIAL`, the guard writes `status=card-absent` and
**keeps running** (it has to: the gate is bound to it). Your services start
normally. This is meant for a card that is away for RMA.

The guard cannot tell that apart from a serial that is simply wrong: a typo, or
a card whose board serial reads blank. Either would let workloads start with
nothing quarantined. On a machine where the bad card should always be present,
set `REQUIRE_CARD=1` in `vrampill.service` and those cases fail closed (exit 7).

The guard also sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so the index it reads from
`nvidia-smi` names the same card when passed to `vrampill --device`. `vrampill`
prints the PCI bus ID and UUID of the card it opened; check them against
`nvidia-smi -L` the first time.

## Turn it off if the card is repaired

A **repaired** card will make `vrampill` search, find nothing, exit 4, and block
your services — indistinguishable from a broken quarantine. Disable the units:

```bash
systemctl --user disable --now vrampill.service vrampill-ready.service
rm ~/.config/systemd/user/*.service.d/10-vrampill.conf
systemctl --user daemon-reload
```

A **different** replacement card needs no action: the guard sees an unknown serial,
reports the card absent, and gets out of the way (unless `REQUIRE_CARD=1`).
