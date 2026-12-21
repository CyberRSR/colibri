# Kimi K3.1 Pro r29 on the Ryzen 9 7950X3D

This test release keeps the r28.1 launcher defaults. It targets a Windows host with
16 cores, 32 logical processors, two L3 groups, 192 GiB of RAM, one RTX 4090 and
four complete SSD copies. The tests use D/8, DSpark cost70 with up to seven drafts,
four readers per drive, adaptive prefetch, 174 GB for the process and initial
mirror weights `1.2;1.2;1.1;0.5`. The engine still checks every draft. File
layout and the final order of addition within each token stay unchanged.

## Run the comparisons

Extract the ZIP into its own folder and stop the server. Use Python 3.10+ and
run one command at a time in the extracted folder. The runner uses the existing
dense cache read-only and disables mirror filling and usage-history writes.
The CLI has no saved chat to reload. The recommended launcher keeps session
recovery enabled.

| Command | Work | Output folder |
|---|---|---|
| `RUN-R29-TESTS.cmd` | 10 CPU profiles × 3 full coding tasks, then 3 FP32 checks for the finalist | `bench-r29\*-speed` |
| `RESUME-R29.cmd` | Continue the latest main speed series | Same session |
| `RUN-R29-MEMORY.cmd` | 11 profiles × 3 tasks, then 3 FP32 checks for the finalist | `bench-r29-memory\*-speed` |
| `RESUME-R29-MEMORY.cmd` | Continue the latest memory series | Same session |
| `RUN-R29-SMOKE.cmd` | Check three 32-token Python replies and 193 FP32 rows each | `bench-r29\*-quality` |
| `RUN-R29-RAM.cmd --repeat 3` | Read 512 MiB with and without large pages and test slot retirement | `bench-r29\*-ram` |

Append `--dry-run` to a launch command to check the plan. Append `--verify-only`
to a resume command to reparse the saved logs and outputs. To resume an older
session, use `RUN-R29-TESTS.cmd --resume "full-path-to-session"`. The scripts
verify executable, library and prompt hashes and the saved schedule.
A completed job is reused. An interrupted one restarts with a fresh log.

At the previous full coding rate of about 1.46 tok/s, allow roughly 9 hours
for the main series and 10 hours for the memory series, including verification.
Actual times will vary. To confirm a small lead, repeat just the finalists, for
example `RUN-R29-TESTS.cmd --profiles stock split16 fused128 --repeat 2`.
Even passes reverse the order. The short `--screen` option uses 320 MiniSQL
tokens and cannot select a winner.

### Reading the results

* `progress.log` records each start, completion and error. The latest status,
  timing table and recommendation are in `summary.log`. Keep both files.
* `cpu.csv` has a row per phase, with the CPU masks, actual sampled team,
  worker activity by L3 group, reader binding count, wave time, estimated
  throughput of the weight kernels, allocated large pages, physical memory
  available, current working set, KV capacity and slots lent to the context.
  `results.csv` and `depths.csv` retain the per-run and DSpark measurements.
* The runner ranks complete profiles by total generated tokens divided by
  total decode seconds. It also shows startup and prefill costs. It compares
  each full text digest with the [r25 reference](../kimi-k31-coding-r25/results.csv).
  Only the fastest eligible profile receives the extra FP32 checks on all three
  tasks. If it fails, the next candidate is tested. Verification times stay
  outside the ranking.
* `recommendation.txt` contains a command and `recommendation.ps1` defines
  `$KimiSettings` for the launcher. Each series selects its own winner. The
  runner writes these files only after all three checks pass and at least two
  profiles qualify. It never edits your launcher. A failed digest or a large
  page fallback disqualifies that profile for the session, including on resume.
  A run that finishes with exclusions returns code 2.
* Run the scripts separately. Each starts a new process per job. Stop the
  previous instance of Kimi before resuming.

## What changes in each profile

| Main profile | Prefill / decode | CPU placement | Wave schedule | Block rows |
|---|---|---|---|---|
| stock | 28 / 28 | Windows | two regions | auto |
| cores16 | 16 / 16 | physical cores, readers free | two regions | auto |
| split16 | 16 / 16 | separate readers | two regions | auto |
| split24 | 24 / 24 | separate readers | two regions | auto |
| pin28 | 28 / 28 | pinned workers, readers free | two regions | auto |
| split28 | 28 / 28 | separate readers | two regions | auto |
| pre16 | 16 / 28 | separate readers | two regions | auto |
| fused16 | 16 / 16 | separate readers | one region, one barrier | auto |
| pipe16 | 16 / 16 | separate readers | per-expert down | auto |
| fused128 | 16 / 16 | separate readers | one region, one barrier | 128 |

The memory series repeats `stock`, `split16` and `fused128`. Compare
`rows32`, `rows64`, `rows128`, `rows256` to `split16`. Compare `lp16`,
`lp32`, `lp64`, `lpAll` to `fused128`. Each large-page profile changes
only the allocation limit. The resulting RAM plan may fit fewer slots per
layer because each mapping must be rounded up. Optional `smt32` pins all
logical processors and lets Windows place the readers.

| PowerShell option | Environment | Values |
|---|---|---|
| Threads | OMP_NUM_THREADS | Decode workers, normally 28 |
| PrefillThreads | K3_PREFILL_THREADS | 0 follows Threads, 1–32 selects prefill workers |
| CpuPin | K3_CPU_PIN | 1 alternates L3 domains and fills physical cores before siblings |
| IoSeparate | K3_IO_SEPARATE | 1 restricts readers to the remaining logical processors, requires CpuPin |
| WaveRows | K3_WAVE_ROWS | 0 keeps 64–256 adaptive rows, or set 32, 64, 128, 256 |
| WaveMode | K3_WAVE_MODE | 0 uses two regions, 1 one region, 2 per-expert readiness |
| CpuStats | K3_CPU_STATS | 1 enables phase timing and one sample every 64 waves |
| LargePagesGB | K3_LARGE_PAGES_GB | 0 off, 1–1023 GiB cap, 1024 all eligible cache slots within budget |

When prefill and decode differ, two persistent teams share the caller. Only
the active team joins a region. The [Windows topology API](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex)
supplies core and L3 masks. The reader mask excludes the larger compute team.
SMT siblings still share physical execution resources. Neither BIOS settings
nor process-wide affinity are changed.

The new scheduling modes apply to small quantized K3.1 CPU waves. In mode 2
the last gate/up block of each expert publishes its index. Other workers can
start that expert's down projection immediately. A release/acquire handoff
protects the quantized input. The output ranges are disjoint. Large prefill
waves keep the existing quantization and GPU feeder.

[Windows large pages](https://learn.microsoft.com/en-us/windows/win32/memory/large-page-support)
require the process token to have the lock-memory privilege. r29 attempts
to enable it only for an explicit request. No account policy changes are made.
CUDA staging gets priority. The engine requests one mapping per eligible
slot on first use, allowing prompt or KV growth to release individual slots.
It reserves space for rounding, stops requesting large pages after an allocation
failure or when physical headroom falls below 4 GiB, and uses the ordinary
allocator for the rest. The working set excludes large pages. Read `lp_gib`
alongside `ws_gib`. The allocation time sums calls from all readers and can
overlap. The benchmark checks the actual allocation count.

## Short checks on the release build

The [32-token checks](smoke.csv) used the same 161-token Python prompt with
greedy decoding and FP32 logging. The installed r28.1 executable produced
the same output and all 193 logit rows as every r29 profile. Each r29 run
used 10 verification steps, accepted 22 of 26 drafts and processed 36,489
CPU experts. A single short check cannot establish a full coding speedup.

| r29 profile | Prefill s | Decode s | tok/s | CPU experts ms/token | Wait ms/token |
|---|---:|---:|---:|---:|---:|
| stock | 37.8 | 25.736 | 1.2434 | 517 | 43 |
| fused128 | 37.3 | 24.384 | 1.3123 | 505 | 44 |
| pipe64lp | 38.9 | 29.797 | 1.0739 | 577 | 52 |

`pipe64lp` exercises several features together, with 16 prefill workers,
28 decode workers, 64 rows, mode 2 and a 16 GiB limit. It allocated 910
mappings (15.996 GiB) and started 29,510 sampled down blocks early.
Use the separate comparisons to attribute gains or regressions.

In [CPU diagnostics](cpu.csv), sampled idle is the share of team wall time
outside timed tasks. It includes scheduling and synchronization. L3 shares
weight each block by rows, input width and batch size, with two projections
for gate/up. Weight GB/s divides expert payload by CPU wave time. It includes
cache hits. Hardware DRAM traffic and TLB misses were unavailable. Page
faults are recorded independently.

### Sequential RAM read test

The [RAM results](ram.csv) report three processes per configuration with
the order reversed on the second pass. Each process warms up, then records
the median of nine checksummed reads. The table gives the median of those
three values in decimal GB/s. The benchmark also exercises the real slot
lending path with a simulated eight-slot KV expansion. It checks that a
busy slot survives, the other eight mappings are freed and capacity returns.

| Pinned workers | Ordinary pages | Large pages |
|---:|---:|---:|
| 16 | 73.44 | 73.19 |
| 24 | 74.91 | 69.05 |
| 28 | 72.13 | 70.24 |
| 32 | 58.61 | 66.97 |

The 75 GB/s assumption remains in the prefetch controller. These readings
describe a sequential scan. Inference also computes, reads four SSDs and
transfers data to the GPU.
