# Kimi K3.1 Pro r29 on the Ryzen 9 7950X3D

The r29 experiment and r29.1 release target a Windows host with
16 cores, 32 logical processors, two L3 groups, 192 GiB of RAM, one RTX 4090 and
four complete SSD copies. The tests use D/8, DSpark cost70 with up to seven drafts,
four readers per drive, adaptive prefetch, 174 GB for the process and initial
mirror weights `1.2;1.2;1.1;0.5`. The engine still checks every draft. File
layout and the final order of addition within each token stay unchanged.

## Full coding results, 21 December 2026

**r29.1 selects `lp16` on the tested host.** It ships the r29 executable and
CUDA DLLs used for both series. The [launcher guide](../../kimi_k31_4090.md)
lists the defaults and overrides. The benchmark still uses `stock` as its
first profile to preserve the original comparison.

| Series | Profile | Decode s | tok/s | Gain over stock | Startup + prefill + decode s |
|---|---|---:|---:|---:|---:|
| CPU | stock | 2,685.796 | 1.4551 | — | 2,829.28 |
| CPU | cores16 | 2,622.648 | 1.4901 | +2.41% | 2,769.40 |
| CPU | **split16** | 2,620.376 | **1.4914** | **+2.50%** | 2,768.66 |
| CPU | pipe16 | 2,623.955 | 1.4894 | +2.36% | 2,774.49 |
| CPU | fused128 | 2,647.439 | 1.4761 | +1.45% | 2,796.57 |
| Memory | stock | 2,690.855 | 1.4523 | — | 2,831.40 |
| Memory | split16 | 2,583.563 | 1.5126 | +4.15% | 2,728.02 |
| Memory | fused128 | 2,584.700 | 1.5120 | +4.11% | 2,726.67 |
| Memory | **lp16** | 2,570.213 | **1.5205** | **+4.69%** | 2,718.00 |
| Memory | lp32 | 2,592.465 | 1.5074 | +3.80% | 2,736.31 |

Each row covers 3,908 tokens from three separate processes with greedy
decoding, thinking off and no saved conversation. The control used the r28.1
CPU settings on the same r29 executable. CPU sampling was on for every job.
[All 18 totals](r29-totals.csv) use the ratio of summed tokens to summed
decode time. Compare within each series. Each task ran once per profile
per series. A repeat may reorder close results.

| Memory series | Tokens | stock tok/s | split16 tok/s | fused128 tok/s | lp16 tok/s | lp16 vs stock |
|---|---:|---:|---:|---:|---:|---:|
| Python | 836 | 1.4474 | 1.5198 | 1.5243 | **1.5349** | +6.04% |
| TypeScript | 1,024 | 1.4110 | 1.4462 | 1.4528 | **1.4707** | +4.23% |
| MiniSQL | 2,048 | 1.4760 | **1.5452** | 1.5382 | 1.5407 | +4.38% |

* With ordinary pages, `split16` beat `stock` on each task in both series.
  In the CPU series, pinning 16 workers with unconstrained readers was
  already within 2.3 seconds of `split16`. Pinning 24 or 28 workers slowed
  down the complete profiles.
* The closest comparison for large pages is `fused128` to `lp16` in the
  memory series. The same schedule gained 0.56% (14.49 seconds), with 11
  fewer target steps. Relative to `split16`, `lp16` gained 0.52%. The
  incremental benefit of large pages alone remains uncertain.
* Against `stock`, `lp16` saved 120.642 seconds of decode. The sum of startup,
  prefill and decode fell by 113.40 seconds, or 4.00%. Startup took 7.94
  seconds longer over three processes. The [phase data](r29-cpu.csv) show
  910 mappings of 18 MiB each (15.996 GiB), 16 bound readers, no allocation
  errors and at least 18 GiB of physical RAM free at the end of each of the
  three timed `lp16` runs.
* Weighted by output tokens, CPU routed experts fell from 474.5 to 460.4
  ms/token, attention from 85.6 to 75.6 and shared experts from 40.5 to
  36.8. Waiting for reads rose from 36.4 to 38.6 ms/token. SSD traffic
  stayed close to 12.64 GB/token. The expert kernels still take about 70%
  of decode time. Measured weight payload per CPU wave second rose from
  40.06 to 41.06 GB/s. This includes cache reuse.

### Output checks and exclusions

The [per-run table](r29-results.csv) includes 54 ranked speed runs, six
separate FP32 verification runs and three excluded Python runs. The runner
skipped the two remaining tasks for each excluded profile. This accounts
for 27 of 30 planned speed jobs ranked in the first series and 27 of 33 in
the second. Both finished with exclusions.

All 54 ranked texts matched the [r25 references](../kimi-k31-coding-r25/results.csv).
Both finalists matched the text and FP32 hashes for all three tasks in
separate runs (996 Python, 1,178 TypeScript and 2,257 MiniSQL logit rows
per finalist). The runner hashes each FP32 dump before discarding it.
The release check re-read the output bytes and logs and compared the stored
hashes. These checks cover the tested prompts and decoding settings.

* `split28` produced 858 tokens on Python instead of 836. Its generated
  unit tests differed. The cause remains open. The launcher avoids this
  combination when given `-Threads 28`.
* `lp64` and `lpAll` matched the Python text but Windows returned error
  1450 after 57.059 and 58.395 GiB of large pages, respectively. The engine
  continued with ordinary allocations. Neither partial pool qualified.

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
example `RUN-R29-TESTS.cmd --profiles stock split16 fused128 lp16 --repeat 2`.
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
| Threads | OMP_NUM_THREADS | Decode workers, 16 in r29.1 |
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
require the process token to have the lock-memory privilege. The engine enables
it for the process when the requested limit is positive. No account policy
changes are made.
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
