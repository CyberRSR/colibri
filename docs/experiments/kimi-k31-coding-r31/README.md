# Kimi K3.1 Pro r31.1 · Expert cache results

The Windows launcher now selects **wait0** on four adaptive hybrid32
mirrors. The r31.1 executable and CUDA DLLs match the r31 test build.
Run `START-KIMI-K31-PRO.cmd` for the coding profile or add
`-ReadAheadGB 20` to restore the previous cache defaults.

## Paired results

On 23 December 2026 the full test completed all 38 jobs in 8 h 43 min
on a Ryzen 9 7950X3D with 192 GiB DDR5, an RTX 4090 and four NVMe
mirrors. [All 13 profiles](r31-coding.csv) completed both tasks. The
first C++ pass put `wait0` just 1.296 seconds ahead of `wait16`.
Only the winner and `stock` ran the extra pairs, so the results cannot
establish a repeatable advantage over every other profile.

| Three passes per task | Stock tok/s | wait0 tok/s | Change | Decode seconds saved |
|---|---:|---:|---:|---:|
| C++20, 4,770 tokens | 1.4746 | 1.5038 | +1.98% | 62.809 |
| Python, 2,508 tokens | 1.5520 | 1.5797 | +1.79% | 28.400 |
| **Combined, 7,278 tokens** | **1.5004** | **1.5291** | **+1.92%** | **91.209** |

The [paired totals](r31-paired.csv) use the same r31 executable and
diagnostics for both settings. The first pair comes from the matrix.
The three C++ decode gains were 3.22%, 1.29% and 1.42%. The Python
gains were 2.72%, 0.84% and 1.82%. Rates divide total generated tokens
by total decode time. Startup and verification runs are excluded.
The earlier r30.1 single C++ result of 1.5079 tok/s came from a different
session. The control for this comparison is 1.4746 tok/s.

| Six coding jobs per profile | Stock | wait0 |
|---|---:|---:|
| Prompt processing | 242.6 s | 252.0 s |
| Decode | 4,850.754 s | 4,759.545 s |
| Prompt processing and decode | 5,093.354 s | 5,011.545 s |
| Wall time including process overhead | 5,186.986 s | 5,109.697 s |
| Decode SSD reads | 93.003 TB | 91.202 TB |
| Exposed SSD wait during decode | 177.271 s | 132.539 s |
| CPU routed expert waves | 3,460.033 s | 3,434.909 s |
| Target verification steps | 1,810 | 1,787 |

Including prompt processing, throughput rose 1.63% and elapsed time fell
by 81.809 seconds. The 174 GB RAM plan moved the 20 GB read-ahead budget
to the expert cache, increasing the initial quota from 79 to 91 per layer.
Stock also had 1,139 spare slots in the prompt pool. The main change was
how the engine could use that memory. After each full C++ run, the
92 sparse layers held between 68 and 136 slots each. Over six jobs the
controller transferred 8,495 slots. SSD wait fell 25.23% and read volume
fell 1.94%. CPU expert waves still took 72.2% of decode time. The drive
counters measure storage traffic. The 75 GB/s RAM rate is an input to
the controller. The test did not measure DRAM bandwidth.

[Individual timings, settings and hashes](r31-results.csv) cover 26 matrix
jobs, eight repeats, two longer C++ jobs and two full FP32 checks. All
34 timed responses matched their reference bytes. Both full verification
jobs matched the text and FP32 hashes for 1,831 C++ rows and 996 Python
rows. The saved route traces passed validation.

On the separate 3,537-token C++ input with 64 generated tokens and FP32
capture, prefill rose from 118.0 to 125.5 seconds and decode fell from
46.895 to 36.270 seconds. Together they took 164.895 and 161.770 seconds
(+1.93% throughput). The first token arrived later, at 135.2 versus
127.9 seconds including startup. This single comparison covers KV growth
and DSA. Both jobs processed 35,736 indexed rows on the GPU, borrowed and
returned 242 activation slots, then lent 12 slots to KV. Output bytes and
the hash over all 3,601 FP32 rows matched.

## Reproduce the comparison

Use a separate directory on the 7950X3D, 192 GiB, RTX 4090 and four-mirror machine.
The runner checks all 188 shard sizes on E, F, C and D, uses the existing
dense cache read-only and disables mirror filling, usage history and pins.
It does not edit the installed launcher, model or mirror directories.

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
runs preceded the full comparison above.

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
