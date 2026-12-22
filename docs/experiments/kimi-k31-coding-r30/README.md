# Kimi K3.1 Pro r30 storage tests

Keep the [r29.1 results](../kimi-k31-coding-r29/README.md) as the current
long-run reference. This preview keeps its launcher defaults, including
the four E/F/C/D shares, 16 compute threads, 16 GiB large pages, D/8,
adaptive prefetch and the DSpark cost policy at 0.70 with at most seven drafts.
The experiments change which copy supplies a given range of expert bytes.
They preserve the model, router, selected experts, precision, parallel math
and final summation order. The long tests will determine which profile to use.

## Running on the Windows 4090 host

Extract the ZIP into its own folder. Close the running Kimi server first.
Use one command at a time in that directory. The runner needs Python 3.10+,
the existing 188 matching shards on each selected mirror, the E dense
cache and DSpark. It disables filling, usage updates and cache rewrites.
It verifies the engine, both CUDA DLLs and the expected 16-core topology.

| Command | Work | Output location |
|---|---|---|
| `RUN-R30-TESTS.cmd` | 7 profiles × 3 full coding tasks, then 3 FP32 jobs for the finalist | `bench-r30` |
| `RUN-R30-EXTRA.cmd` | 13 profiles × 3 full tasks, then 3 FP32 jobs for the finalist | `bench-r30-extra` |
| `RESUME-R30.cmd` | Continue the latest primary speed session | Same folder |
| `RESUME-R30-EXTRA.cmd` | Continue the latest extra speed session | Same folder |
| `RUN-R30-SMOKE.cmd` | 32 Python tokens and 193 FP32 rows each on stock and hybrid24 | `bench-r30` |
| `RUN-R30-ROUTES.cmd` | 32 tokens, fixed DSpark policy, matching routes and FP32 on three strategies | `bench-r30` |
| `RUN-R30-DISKS.cmd` | Standalone unbuffered E/F reads of the same offsets, depth 1–4 | `bench-r30-disks` |

Each model run creates files in a timestamped session. Check `progress.log`
for progress and errors, `summary.log` for current comparisons and
`results.csv` for per-job results. `drives.csv` contains device and phase
statistics. `cpu.csv` and `depths.csv` give CPU and DSpark details.
Use `--dry-run` for a preflight or append `--verify-only` to a resume command
to check saved outputs and statistics without starting the model.
To resume another session, pass its path to `RUN-R30-TESTS.cmd --resume`.
On a repeat, `--repeat 2` reverses the second pass.

The ranking uses total generated tokens divided by total decode seconds
on Python, TypeScript and MiniSQL. Startup and prefill are shown separately.
The script checks every full output against [r25](../kimi-k31-coding-r25/results.csv).
It requires at least two eligible profiles with the same full task set.
Each finalist must match text and all 4,431 FP32 rows in three separate
runs. Mismatches and unavailable settings exclude profiles even on resume.
The next eligible finalist is checked if there are enough profiles left.
Only verified speed sessions produce `recommendation.txt` and
`recommendation.ps1`. Each series has its own winner. Nothing automatically
edits the production installation. From PowerShell in the extracted folder,
dot-source the chosen recommendation and pass its settings to the launcher.

```powershell
. 'C:\path\to\session\recommendation.ps1'
& .\tools\start_kimi_k31_pro_4090.ps1 @KimiSettings -NoFill
```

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

Use `-IoStats 1` for these counters in the launcher. Each per-drive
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

## Short checks on 22 December 2026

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
to decode this short sample. Use the full coding comparison before changing
defaults. The D alignment test aligned all 23,968 submitted fourth pieces.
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
