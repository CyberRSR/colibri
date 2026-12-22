# Kimi K3.1 Pro r30 storage tests for C++ and Python

[r30.1 for Windows](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r30.1)
selects `hybrid32` in the four-mirror launcher. It uses the same engine and
CUDA binaries as the [r30-cpp test package](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r30-cpp).
The [r29.1 suite](../kimi-k31-coding-r29/README.md) used different tasks.
Use `stock` in this session for the r29.1 storage policy on the same engine.

## Full series on 22–23 December 2026

The Ryzen 9 7950X3D host had 192 GiB DDR5, one RTX 4090 and four mirrored
NVMe drives. All 17 profiles completed one C++ run and one Python run.
The [ranking](r30-coding.csv) uses C++ speed first. The [job records](r30-results.csv)
include both separate verification runs. The [drive records](r30-drives.csv)
cover prefill and decode for the 34 timed jobs.

| Profile | C++ tok/s | Python tok/s | Combined tok/s | Decode s | Read wait s |
|---|---:|---:|---:|---:|---:|
| stock | 1.405464 | 1.494060 | 1.434783 | 1,690.848 | 92.646 |
| hybrid12 | 1.490187 | 1.535038 | 1.505344 | 1,611.592 | 32.093 |
| hybrid24 | 1.507848 | **1.537813** | **1.518041** | 1,598.112 | 43.132 |
| **hybrid32** | **1.507945** | 1.533635 | 1.516700 | 1,599.525 | 57.819 |

On C++ `hybrid32` cut decode from 1,131.299 to 1,054.415 seconds (+7.29%
throughput). Python took 545.110 seconds versus 559.549 (+2.65%). The two
responses saved 91.323 seconds of decode (+5.71% throughput). `hybrid24`
finished C++ only 0.068 seconds later and both tasks 1.413 seconds sooner.
One pass cannot establish a repeatable advantage between these two profiles.
Only `hybrid32` received the additional full FP32 checks. All 34 timed
responses matched the text references and the two checks matched both
text and logits over 1,831 C++ and 996 Python rows.

Compared with `stock`, `hybrid32` chose 200,825 whole reads during decode.
ReadFile calls fell from 7,065,473 to 6,489,013 and exposed read wait fell
37.6%. Bytes read rose slightly from 30.97 to 31.09 TB. The remaining
speed difference also reflects CPU time and timing-dependent DSpark
decisions. Target steps fell from 620 to 598. CPU expert waves still took
1,143.8 seconds, about 71.5% of decode. A lower read wait alone did not
predict the fastest profile.

The new defaults keep the E/F/C/D starting shares of 30%, 30%, 27.5% and
12.5%, four readers per drive, 16 compute threads, 16 GiB large pages, D/8,
adaptive prefetch and the DSpark cost policy at 0.70 with up to seven drafts.
Use `-IoHybrid 24` to try the other finalist or `-IoHybrid 0 -IoBalance 0`
to run `stock` with disk statistics. The engine digest for all runs was
`f2704879b8e9bda9661699651b2819cf3bc38417d903185533ed44549bce71d9`.

## Running on the Windows 4090 host

Extract the ZIP into its own folder. Close the running Kimi server first.
Use one command at a time in that directory. The runner needs Python 3.10+,
the existing 188 matching shards on each selected mirror, the E dense
cache and DSpark. It disables filling, usage updates and cache rewrites.
It verifies the engine, both CUDA DLLs and the expected 16-core topology.

| Command | Work | Output location |
|---|---|---|
| `RUN-R30-TESTS.cmd` | 17 profiles × 2 tasks, then 2 FP32 jobs per finalist | `bench-r30-cpp` |
| `RESUME-R30.cmd` | Continue the latest full speed session | Same folder |
| `RUN-R30-SMOKE.cmd` | 32 C++ and 32 Python tokens per profile with FP32 on stock and hybrid32 in r30.1 | `bench-r30-cpp` |
| `RUN-R30-ROUTES.cmd` | 32 tokens per language, fixed DSpark policy, matching routes and FP32 on three strategies | `bench-r30-cpp` |
| `RUN-R30-DISKS.cmd` | Standalone unbuffered E/F reads of the same offsets, depth 1–4 | `bench-r30-disks` |

Each model run creates files in a timestamped session. Check `progress.log`
for progress and errors, `summary.log` for current comparisons,
`coding.csv` for C++, Python and combined rates, gains versus the first
profile across matched passes and exclusions, and `results.csv` for
per-job results. `drives.csv` contains device and phase
statistics. `cpu.csv` and `depths.csv` give CPU and DSpark details.
Use `--dry-run` for a preflight or append `--verify-only` to a resume command
to check saved outputs and statistics without starting the model.
To resume another session, pass its path to `RUN-R30-TESTS.cmd --resume`.
Only full speed sessions end in `-speed`. Short checks and single-language
runs use `-diagnostic` or `-quality`, so they never take over the resume command.
On a repeat, `--repeat 2` reverses the second pass. Use the original
[r30 package](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r30)
to finish any earlier three-task session.

## What determines the recommendation

The runner starts with [C++20](cpp.txt), a limit order book with price-time
priority, partial fills, cancellation and replacement, then uses the existing
[Python page-range task](../kimi-k31-coding-r25/py.txt). The 17 profiles
include each of the original shared controls (`stock`, `fast`, `whole`) once.
The C++ limit is 2,048 tokens. The r29.1 reference reaches the end of the
message at 1,590 tokens with a 242-token prompt. Python stops at 836 tokens
with a limit of 1,536. This gives 2,426 generated tokens per full profile.
The test measures speed and output reproducibility. It never compiles or
executes generated code. The reference C++ response has an empty main
function and omits the requested tests, so matching it does not establish
correctness of the generated program.

C++ tokens divided by C++ decode seconds determine the ranking. Python
speed resolves exact ties. The combined rate is total tokens divided by
total decode seconds. Startup, prefill and FP32 diagnostics are excluded.
Use `--tasks cpp` for a C++-only diagnostic or `--screen --profiles stock`
for a 320-token C++ check. Only complete, matched speed runs on both
languages with at least two eligible profiles can produce a recommendation.

Every full output must match its reference. The [C++ reference](cpp-reference.json)
uses the r29.1 Windows engine with lp16, DSpark cost mode, temperature zero,
thinking off and the standard E/F/C/D mirrors. The 32- and 320-token checks
use the corresponding prefixes. Python keeps the [r25 reference](../kimi-k31-coding-r25/results.csv)
and the 32-token r28.1 smoke reference. The finalist must match text and
all 1,831 C++ and 996 Python FP32 rows in separate runs. Mismatches
and unavailable settings exclude profiles even on resume.
The next eligible finalist is checked if there are enough profiles left.
Only verified speed sessions produce `recommendation.txt` and
`recommendation.ps1`. There is one winner across the combined series. Nothing automatically
edits the production installation. From PowerShell in the extracted folder,
dot-source the chosen recommendation and pass its settings to the launcher.

```powershell
. 'C:\path\to\session\recommendation.ps1'
& .\tools\start_kimi_k31_pro_4090.ps1 @KimiSettings -NoFill
```

The 242-token prompt can initialize the read-ahead pool before decode.
If the engine skips the usual `K3_RA_CACHE` banner, validation requires a
nonempty prefill pool and positive spare-cache hits during decode. The
reference recorded 1,139 slots and 45,317 hits.

## What varies

| Profile | Change from stock |
|---|---|
| stock | r29.1 with the same diagnostics enabled as the other profiles |
| split | `-MirrorRows -1` splits both prefill and decode |
| whole | `-MirrorRows 0 -IoBalance 1` reads each expert from one copy and estimates whole-read rates for adaptive prefetch |
| fast | `-IoBalance 1` estimates whole and piece speeds separately, reacts to a slowdown after 32 completions |
| hybrid12, hybrid24, hybrid32 | fast plus `-IoHybrid 12`, `24` or `32` required misses remaining |
| equalEF | `-IoBalance 2` ties the first two measured split rates and uses equal initial shares |
| swapEF | equalEF with F as model folder and E as first copy. Dense cache and draft remain on E. Requires matching metadata and shard timestamps |
| swapRanges | equalEF with `-IoSwapRanges 1`. Only the first two byte ranges exchange offsets. Requires at least three copies to keep the EOF tail in place |
| favorF | fast with E/F initial weights changed from 1.2/1.2 to 0.9/1.5 |
| readers | `-IoReaders '5;5;4;2'` in E/F/C/D order |
| depth | `-IoDepth '4;4;3;2'` with four workers per drive |
| three | Only E/F/C with four workers each, original relative shares and the same explicit top-8 prefetch |
| alignD | `-IoAlign64 4` rounds the fourth piece's absolute file start to a 64 KiB boundary |
| cap16, whole16 | `-ReadMiB 16` on stock and whole respectively |

The per-volume lists accept 1–8 entries of 1–8 readers each, in detected
volume order. Depth limits the number of active jobs on each volume and
cannot exceed its reader count. It includes a reservation while allocating
the destination. Each reader has one outstanding Windows request at a time.
The priority queues still prefer required jobs. Aligned cuts are frozen
at submission, including the short buffered tail. The alignment experiment
does not change file layout, the length of the final partial stripe or
the physical placement of a file.

The normal controller blends 75% measured speed with 25% initial share.
Fast mode weights a new slower sample by 65% and a faster one by 25%.
Hybrid applies to required misses in steps eligible for splitting. It
compares the predicted first available whole copy against the time to
finish the slowest piece and drain the remaining batch. Both estimates
include queued bytes and permitted parallelism. Small batches, speculative
reads and cold estimators keep the configured split. Large prompt steps
still read whole experts by default. `-IoHybrid` needs `-IoAdapt 1`.

## Reading the diagnostics

The r30.1 four-mirror launcher enables `-IoStats 1` by default. Each per-drive
histogram reports P50, P95 and P99 in milliseconds. Values are bucket
upper bounds with 32 subdivisions per power of two. Empty samples report
zero. Whole and split jobs are counted separately.

* `service` measures reader time and `arrival` includes queue delay.
  `reader_gbs` divides bytes by summed reader time. The engine's
  `reads (the decode)` line and `drive_busy_gbs` divide by wall time with reads in flight.
* `last` counts how often a device delivered the final fragment.
  `last_ms` measures elapsed time since submission for these completions.
  `gap_ms` measures the gap from the preceding fragment. A late fragment
  can still arrive while the CPU is busy.
* `wait_s` is exposed read wait on the model's critical path.
  `peak` is the maximum active count. `backlog` includes queued and active
  jobs. `cuts` and `aligned` count submitted pieces, including later cancellations.
  Phase counts use completion time, so a few prefill reads can finish in decode.
  Phase totals repeat on each drive row.
* `[K31-FILE]` tracks checkpoint and expert ReadFile calls during startup,
  prefill and decode. `capped` counts times the remaining range exceeded
  16 MiB and the limit shortened a call. One large tensor can trigger this
  several times. Dense cache pieces already use 2 MiB.
* `route` is a 64-bit diagnostic signature of block sizes, layers, row counts
  and ordered expert IDs, including speculative rows. Cost-based DSpark
  can vary block size with timing. The dedicated routes test fixes the
  probability threshold at 0.70, disables the cost policy, and requires
  equal signatures across split, whole and hybrid in both phases. Every
  strategy still passes through the target model's own token verification.

## Original r30 short checks on 22 December 2026

The [quality log extract](smoke.csv) contains 32 generated Python tokens per
run with a 161-token prompt. Each output and each dump of 193 FP32 rows
matched the r28.1 reference. The first 12 runs used the initial r30 build.
The last two used the release executable with the additional range-swap
diagnostic. Both executable digests are recorded. Some checks overlapped
compilation or fixture tests. These are functional checks with FP32 writes,
unsuitable for selecting the fastest production settings.

The fixed DSpark series produced the same ordered routing signatures in
all three runs. The different storage strategies still affect cache timing.

| Fixed policy | Prefill s | Decode s | Exposed read wait ms/token |
|---|---:|---:|---:|
| Split | 41.7 | 26.72 | 35.86 |
| Whole | 36.9 | 29.03 | 51.86 |
| Hybrid 12 | 38.3 | 27.33 | 31.48 |

The hybrid reduced exposed wait relative to split but took longer overall
to decode this short sample. The full coding comparison above determined
the release defaults. The D alignment test aligned all 23,968 submitted fourth pieces.
In the whole16 run the cap shortened 278 startup calls, 45,258 prefill
calls and 24,162 decode calls.

### Which device finishes last?

The [role comparison](roles.csv) kept E/F split volumes within 1% of one
another. Each measured rate uses wall time with at least one read in
flight. The dense cache and DSpark stayed on E throughout.

| Profile | Primary folder | First range | E GB/s | F GB/s | Last piece from primary |
|---|---|---|---:|---:|---:|
| equalEF | E | E | 6.3 | 8.8 | 80.0% |
| swapEF | F | F | 8.4 | 6.2 | 76.5% |
| swapRanges | E | F | 6.0 | 8.5 | 81.1% |

The slower rate followed the primary folder in these runs, including
whole reads during prefill. Changing just the first range left the same
drive behind. This points to an effect associated with the primary
folder or reader group. The mechanism remains open.

The [standalone test](disks.csv) read the same offsets in an existing
shard on E and F. Two passes reversed drive and queue-depth order.
With simultaneous 4 MiB reads and four workers per drive, E averaged
13.68 GB/s and F 13.49 GB/s. At 16 MiB and depth four, E averaged
14.24 GB/s and F 13.90 GB/s. Each job read 1 GiB per drive after a
warmup read per worker. The standalone sample covers one file with no
model inference. SSD temperature and throttling were unavailable.
