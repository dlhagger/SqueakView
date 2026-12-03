# SqueakView scripts

Run these from the application checkout. The normal operator entry point is
`bash squeakview.sh`; these scripts support installation, checks, analysis,
and qualification.

```text
scripts/
  setup_jetson.sh          # Initial OS/device setup
  build_native.sh          # Rebuild native components
  preflight.sh             # Readiness checks
  test.py                  # Python and camera-free native software checks
  qualify_run.py           # Check a completed run
  qualification/           # Campaign, overhead, and failure-injection tools
  legacy/                  # Older controller alignment command
```

Start the operator with `bash squeakview.sh`. The unused
`scripts/launch_operator.sh` forwarding alias has been removed.

`setup_jetson.sh` is also the explicit system-maintenance entry point. Every run
disables automatic APT updates and unattended upgrade reboots, masks the two
APT timers, then runs `apt-get update`, `apt-get full-upgrade -y`, and
`apt-get autoremove -y` before installing dependencies. Finish recordings and
close SqueakView before running it. Reboot afterward and validate the updated
camera, controller, and inference stack before production recording. Schedule
regular maintenance to keep security updates current. The lighter application
update commands below do not upgrade OS packages.

Setup also disables the desktop Software Updater's automatic prompts for the
selected desktop user using `~/.config/autostart/update-notifier.desktop`.
This separate notifier can otherwise open a prompt from cached package lists
even when automatic APT updates are disabled. The override takes effect on
the next login and survives package upgrades. Manual APT maintenance through
setup remains available.

Setup also ensures at least **8 GiB of nominal total shared swap**. Existing
swap files, partitions, and zram remain enabled and count toward the target.
Only the shortfall is allocated, as a root-owned mode-0600 file under
`/var/lib/squeakview/swap/`, activated with `swapon`, and added to `/etc/fstab`.
For an existing 2 GiB swap area, setup adds a 6 GiB file. Reruns reuse the files;
raising the target adds another file without resizing or disabling active swap.
This uses ext4 or XFS and requires 2 GiB of disk space to remain free after
allocation. Swap-file headers slightly reduce usable capacity below nominal size.
These files provide system-wide headroom and are not reserved for SqueakView.

Override the total target when provisioning a machine:

```bash
SQUEAKVIEW_SWAP_GIB=12 bash scripts/setup_jetson.sh
```

To provision just swap without running the full OS update/build sequence:

```bash
sudo python3 scripts/setup_swap.py --target-gib 8
```

Setup installs the bundled official `99-platformio-udev.rules` and reloads udev
for PlatformIO flashing and RP2040 bootloader access. Unplug and reconnect the
controller afterward to apply the rules; setup prints this reminder. The rules
are bundled under `scripts/udev/` so setup does not need a live rules download.

`setup_jetson.sh` also installs the controller USB recovery helper as a fixed,
root-owned executable, a no-argument sudo rule for the selected desktop user,
and a boot-created `dialout` lock file. When Start is pressed for a fresh run,
SqueakView holds the acquisition lock and recovers a missing Feather controller
on the dedicated Jetson USB-C port. Recovery is bounded to three attempts and
refuses an occupied port or a controller connection owned by SqueakView.
An already-present serial device is left in place. A stable by-id selection
never falls back to another board; an unambiguous ttyACM port can follow a
changed enumeration number.

Before a fresh production-v2 run, the app sends STOP to the verified Feather
controller and requires a fresh, durably recorded idle handshake before capture.
Shutdown waits for STOP acknowledgement and confirms idle with another fresh
challenge; failure is reported in the run result. Idle checks use the existing
firmware protocol and do not set the RTC. Opening or reattaching the GUI does
not reset USB or stop an experiment owned by the supervisor. Recovery does not
run mid-experiment. Restart the application after installing these changes so
its serial connection participates in the shared USB lock.

| Script | Purpose | When to use it |
| --- | --- | --- |
| `setup_jetson.sh` | Install OS packages, configure serial access, disable sleep, enable the R39.2.x firmware workaround, sync the UV environment, and build native components as the desktop user. | Initial machine setup; it requests a reboot afterward. |
| `build_pose_parser.sh` | Build the parser-only YOLO26 candidate and compare it against an explicit `SQUEAKVIEW_POSE_BASELINE` library. | Explicit equivalence testing; does not modify existing model packages. |
| `build_native.sh` | Build and check the FLIR source and DeepStream 9.2 parser-only library. | After native source changes or SDK updates. It does not install OS packages. |
| `test.py` | Check dependencies, run nonempty unittest discovery, and build/run native EOS and pose-parser CTests. | Software changes or dependency upgrades; run with `.venv/bin/python scripts/test.py`. `--python-only` explicitly omits native checks. |
| `preflight.sh` | Check system, model, controller access, and recording prerequisites. | The operator runs it before acquisition; it can also be run manually with the selected project/model environment. |
| `qualify_run.py` | Evaluate a completed run against qualification limits. | Verify a run after acquisition. |
| `qualification/qualify_matrix.py` | Create a qualification checklist, assign completed runs, and evaluate coverage. | Hardware/software qualification campaigns. |
| `qualification/compare_debug_overhead.py` | Compare matched debug-off and debug-on runs. | Measure instrumentation overhead. |
| `qualification/archive_qualification_campaign.py` | Create or verify an inventory of campaign evidence without copying run data. | Preserve and verify qualification evidence. |
| `qualification/inject_supervisor_failure.py` | Inspect and deliberately inject supervisor/process failures. | Explicit failure-recovery qualification, using its documented arguments. |
| `legacy/align_run_outputs.py` | Validate legacy per-trigger camera/controller timing and detections. | Older `CAMERA_HIGH` controller runs. This is not the production-v2 sparse-anchor alignment tool. |

Shared alignment implementation now lives in
`squeakview/apps/inference/legacy_alignment.py`, alongside the application's
other validators. The CLI and application import the same implementation.

The qualification commands have moved from `scripts/<name>.py` to
`scripts/qualification/<name>.py`; the alignment command has moved to
`scripts/legacy/align_run_outputs.py`. Their command-line arguments are retained.
Update external shortcuts or automation that used the previous paths.

## Run files

New runs have `frames.csv`, `raw.mp4`, `sensors.csv`, `detections.csv`, and
`weigh_in.csv`. Configuration, validation, logs, and capture recovery ledgers
are under `_metadata/`. Bottle swaps and their recovery state are in
`weigh_in.csv`. Status and validation share `_metadata/run_manifest.json`.
Stop leaves recovery ledgers plain. Explicit `post_run --compact-metadata`
maintenance compresses and verifies them under `_metadata/recovery/`; readers
support both formats. Run maintenance with the app closed. Existing recordings
retain their historical layout.

Qualification tools resolve both layouts. Their default per-run summaries go
under `_metadata/` for new runs. Explicit analysis output directories remain
available when supported by a command.

Qualification of fast-finalized runs performs a full decode, hashes recording
evidence and reconciles preview. These results live in the derived summary's
`recording_audit`; scientific tables and capture status are unchanged. Run it
after acquisition and allow time for the full video scan. Each re-evaluation
repeats this audit. Normal Stop still uses the bounded count validator.

The legacy alignment CLI reads `sensors.csv` and `detections.csv` in the new
layout, or `serial.csv` and `objects.csv` in historical recordings. Its default
`alignment_summary.json` goes under `_metadata/` in new runs. `--detections`
selects a different detection table; `--objects` remains an alias. Canonical
data files are not rewritten by this validator.

Production protocol v2 uses `CAMERA_EPOCH`, `CAMERA_CHECKPOINT`, and
`CAMERA_STOP` anchors rather than one `CAMERA_HIGH` record per frame. The normal
Stop validates final counts and live integrity evidence without rewriting primary
tables. Controller mappings are derived on read from native clocks and anchors. `data_viz.v2_alignment.load_v2_run` reconstructs the
v2 analysis timeline for finalized runs; the teaching notebook uses it.

Python command-line scripts provide `--help`. The shell setup/build scripts
perform their work directly; they do not implement `--help`.

## Private TensorRT 10 tools

`python3 scripts/install_tensorrt10.py` installs the pinned ARM64 NVIDIA
TensorRT 10.16.2.10 Python bindings and `trtexec` into `.venv/vendor` without
changing the system TensorRT packages. It verifies fixed SHA256 hashes,
checks the three matching TensorRT 10 OS runtime packages, tests the extracted
bindings/tool before publication, and enables the bindings with a venv-local
`.pth` file. It is safe to rerun and is called after UV sync by
`setup_jetson.sh`. Run full setup on a new machine; use this standalone command
to repair an existing environment. Restart SqueakView afterward.

The shared pins are in `squeakview/common/tensorrt_runtime.py`; the installer
and OS setup read them directly. Validation requires the private `trtexec`
and never falls back to the system TensorRT 11 CLI.

Checksum or loader failures before publication leave the existing bundle and
binding path intact. If activation fails, the previous `.pth` contents are
restored. Rerunning reuses a valid published bundle without downloading it
again. For an existing incomplete or mismatched bundle, follow the error's
instruction to move only that bundle directory aside, then rerun the installer;
the rest of `.venv` can stay in place.

## Measure live inference frame skips

After updating the native plugin with `bash scripts/build_native.sh`, new runs
include handoff measurements. On a finalized run:

```bash
uv run --locked python -m squeakview.tools.inference_coverage "/path/to/run"
```

The command reads existing artifacts and prints JSON; it does not replay video
or modify scientific data. Coverage uses `_metadata/inference/frames.csv`, not
`detections.csv`, so frames with no objects count. Startup and shutdown are
reported outside each camera's first/last mux-frame window. A worker restart or
stall inside that window is still included.

For adjacent surviving frames, differences in source, publication and reader
sequence numbers separate failed exports, unread mailbox replacements, and
losses after the reader but before the mux. The last category includes the
inference queue, VIC conversion and mux; it does not prove a queue overflow.
Sequence counters travel only on the optional live copy. The canonical recording
CSV remains unchanged. The v2 handoff uses four preallocated, independently
locked slots and retains frames in sequence order. When all slots contain unread
frames, the oldest unlocked slot is replaced; this remains visible in
`mailbox_replacements`. No slot lock is ever waited on by recording.
An old transport is rejected before pipeline start; rebuild native components
and restart SqueakView after updating.

Existing capture-health snapshots gain cumulative `live_export` counters:
`offered`, `published`, `lock_busy`, `invalid`, and `errors`. They are sampled on
the existing health cadence, with final totals on close; they add no per-frame
disk writes. `live_status.json` additionally counts mux input frames and nvinfer
output frames separately from the existing preview/output progress counter.
The inference output counter includes frames with no detections. It is not a
count of GPU invocations if a model is configured to skip inference intervals.

Read-to-mux timing includes queueing and conversion, not GPU inference duration.
The downstream 32-frame inference queue and recording flow control are unchanged.
Old runs remain analyzable for gap counts but cannot retrospectively identify the
handoff that lost a frame. At 1440x1080 Mono8, the v2 handoff allocates about 6.2 MiB
per camera, before downstream queues. Allocation happens before acquisition.

Optional-worker shutdown first allows three seconds for process exit. A worker
that has reported clean completion gets up to seven additional seconds for SDK
and CUDA interpreter-exit cleanup. A nonzero exit or exhausted grace still marks
live services degraded; capture integrity is evaluated separately.
