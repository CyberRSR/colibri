# Kimi K3.1 Pro r31 · Expert cache tests

This Windows prerelease keeps the r30.1 launcher defaults. Use a separate
directory on the 7950X3D, 192 GiB, RTX 4090 and four-mirror machine.
The runner checks all 188 shard sizes on E, F, C and D, uses the existing
dense cache read-only and disables mirror filling, usage history and pins.
It does not edit the installed launcher, model or mirror directories.

## One run

Stop any running model server first. From the extracted directory run

```bat
RUN-R31-TESTS.cmd
```

This runs both the main and additional tests. Keep the console open.
Budget about nine hours at r30.1 speeds, with at least 7 GB free for
temporary FP32 data, logs and traces. Failed checks can leave larger dumps.
Each job starts a fresh process. To continue after an interruption run
`RESUME-R31.cmd`. To verify saved jobs without starting a model run
`RESUME-R31.cmd --verify-only`. For a specific session pass
`RUN-R31-TESTS.cmd --resume "path-to-session"`. The runner checks the
schedule, prompt bytes, profile settings, executable and DLL hashes, raw
outputs, engine logs and saved trace hashes.

Optional diagnostics use the same command. They never enter the ranking.

```bat
RUN-R31-TESTS.cmd --dry-run
RUN-R31-TESTS.cmd --smoke --check-logits --profiles waitHeat wait0 fixed90off
RUN-R31-TESTS.cmd --screen --profiles stock reuse wait heat waitHeat
```

## Matrix and selection

The matrix runs all 13 profiles on C++20 first, then Python. It retains
the [C++ order book prompt and reference](../kimi-k31-coding-r30/cpp-reference.json)
and Python Page Ranges from r25. Full generations reached EOS at 1,590
and 836 tokens in the references. The 2,048 and 1,536 token limits are
ceilings. Matching a reference proves reproducibility on that input.
The benchmark does not compile or grade the generated code.

| Profile | Read-ahead GB | Reuse idle slots | Balance | Policy |
|---|---:|---:|---|---|
| stock | 20 | yes | fixed | r30.1 |
| noSpare | 20 | no | fixed | r30.1 |
| pool16 | 16 | yes | fixed | r30.1 |
| pool8 | 8 | yes | fixed | r30.1 |
| pool0 | 0 | no | fixed | r30.1 |
| reuse | 20 | yes | reuse | r30.1 |
| wait | 20 | yes | wait | r30.1 |
| heat | 20 | yes | fixed | frequency |
| waitHeat | 20 | yes | wait | frequency |
| wait16 | 16 | yes | wait | r30.1 |
| wait0 | 0 | no | wait | r30.1 |
| fixed90 | 20 | yes | fixed | r30.1 |
| fixed90off | 20 | no | fixed | r30.1 |

The last two controls use fixed DSpark probability 0.90 and a maximum
of seven proposals. Their routing signatures must agree. All other profiles
use the r30.1 cost controller with a 0.70 floor and seven proposals.
The SSD policy is hybrid32 with initial weights 1.2, 1.2, 1.1 and 0.5.
The CPU uses 16 physical cores, separate reader threads, 128-row fused
waves and 16 GiB of large pages. RAM_GB stays at 174.

1. Check every response against its reference. Rank complete eligible
   profiles by total C++ tokens divided by total C++ decode seconds.
   Python breaks exact ties. The first-pass table is provisional.
2. Compare the fastest eligible challenger with stock in three paired
   passes per language, including the first pass. Reverse order on the
   second pass. Default runs add eight timed jobs. With `--repeat N`
   the matrix itself repeats N times and confirmation adds any passes
   still needed to reach three.
3. Check a C++ prompt with 250 order fixtures, 3,537 input tokens on this
   checkpoint and up to 64 output tokens. Force KV growth with
   `K3_KV_GEN=1` and `K3_KV_MIN=4096`. Require temporary activation loans,
   their return, a larger KV allocation, a new KV loan and identical text
   and FP32 hashes versus stock. This diagnostic includes logit capture.
4. Select the challenger only if it wins a majority of C++ pairs, improves
   aggregate C++ decode and reduces combined prefill plus decode time.
   A throughput drop above 5% on the single longer check also keeps stock.
   The 5% threshold is a practical regression guard. A single sample cannot establish statistical significance.
5. Check every output byte and FP32 row for the selected profile on both
   original full tasks. Exclude a failed challenger and try the next
   eligible one. If the stock control fails, no recommendation is issued.
   Quality runs are separate from the speed matrix. The normal total is
   38 processes, including two longer checks and two full FP32 jobs.

## Prerelease validation on the full checkpoint

[Validation data and hashes](validation.csv) cover 32 tokens on each
language for `waitHeat`, `wait0` and `fixed90off`. All six outputs and
FP32 dumps matched the published short references. The four dynamic runs
transferred 76 to 84 slots each.

The longer C++ probe matched between `stock` and `waitHeat` for the
entire answer and all 3,601 FP32 rows. Both lent 242 slots for prompt
activations, returned them, grew KV capacity from 3,538 to 7,076 and lent
12 slots to KV. The prompt streamed through the pinned read-ahead pool,
so allocation of all 910 large pages was deferred until decode.
The `waitHeat` run transferred 152 slots and held 74 to 83 live slots
per layer at the end. With FP32 capture, prefill plus decode took
170.485 seconds on stock and 172.043 on waitHeat. These single diagnostic
runs cannot establish a speed gain. The full matrix remains pending.

## RAM policy

`-CacheBalance 0` keeps each layer's initial budget. Mode 1 tracks
repeat requests around the capacity of each sparse layer. Mode 2 weights
that estimate by measured uncovered read wait per miss, bounded using the
75 GB/s streaming assumption. The first comparison follows four blocks.
Subsequent comparisons follow every eight blocks. A layer can gain or
lose up to two slots per comparison, bounded by 75% (rounded down) and
150% of the starting quota before KV loans. The donor retains at least
twice top-k open slots. The controller transfers buffer ownership between
steps, skips loading, busy, pending and pinned entries, and reserves room
for outstanding loans. No expert weights are copied between layers.

`-CachePolicy 1` protects frequently reused experts for up to three
additional blocks. `-CacheStats 1` emits per-layer and global counters.
`-ReadAheadCache 0` stops using idle prompt slots during decode.
Only changing `-ReadAheadGB` changes the RAM reserved for that pool.
The test flags are exported to a separate PowerShell file after validation.

## Files in bench-r31

| File | Purpose |
|---|---|
| `progress.log`, `summary.log` | Progress, exclusions, matrix and final selection |
| `recommendation.txt`, `recommendation.ps1` | Verified settings and paired gains |
| `coding.csv`, `results.csv` | Initial ranking and all measured matrix jobs |
| `pairs.csv`, `context.csv` | Paired confirmation and long-prompt checks |
| `layers.csv` | Per-layer slots, KV loans, misses, spare hits and wait |
| `cpu.csv`, `drives.csv`, `depths.csv` | Memory, SSD and DSpark diagnostics |
| `*.routes`, `*.replay.csv` | FP32-run unions and offline policy comparisons |

The trace records decode block positions, widths, sparse layers, expert IDs
in shard order and a bit mask of rows per expert. The analyzer checks these
against draft acceptance, top-k counts, the per-layer measurements and the
union histogram. Even rejected draft rows can cause reads. Each unique
expert is looked up once per layer per block.

Replay starts cold with a fixed quota for each layer. It compares LRU,
CLOCK, 2Q and a frequency/recency rule, then adds the slots that fit in
one decimal GB to each layer separately. The wait estimate scales observed
block waits by the fractional change in simulated misses. It omits
prefetch, spares, initial prompt contents and changes in I/O overlap.
These estimates guide investigation only. Use paired engine runs for timing.
