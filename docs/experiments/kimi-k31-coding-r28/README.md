# Kimi K3.1 Pro r28 DSpark tests

## r28.1 selection

The Windows launcher selects **cost70 with disk recovery**. The engine
and CUDA libraries match the r28 test build byte for byte. All runs used
a Ryzen 9 7950X3D, 192 GiB DDR5 and a GeForce RTX 4090 on Windows.

### Continuous generation

The [coding results](r28-results.csv) separate the 18 speed runs from the
three quality checks. Each profile generated 3,908 tokens across Python,
TypeScript and MiniSQL in separate processes with greedy decoding.
No session was loaded. The table excludes startup, prefill and FP32 checks.

| Policy | Seconds | tok/s | vs fixed | Steps | Kept / proposed | CPU routed ms/tok | Read wait ms/tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 2,674.638 | 1.4611 | baseline | 931 | 2,976 / 3,253 | 466.5 | 39.2 |
| adapt | 2,690.791 | 1.4524 | −0.60% | 991 | 2,916 / 3,167 | 470.7 | 37.4 |
| cost90 | 2,668.970 | 1.4642 | +0.21% | 1,027 | 2,880 / 3,071 | 468.7 | 32.4 |
| **cost70** | **2,667.690** | **1.4649** | **+0.26%** | 930 | 2,977 / 3,256 | 472.6 | 34.6 |
| lookup | 2,677.507 | 1.4596 | −0.11% | 929 | 2,978 / 3,266 | 472.9 | 35.1 |
| head | 2,722.468 | 1.4355 | −1.76% | 1,048 | 2,859 / 3,117 | 481.2 | 30.7 |

The 6.948-second lead over fixed came from TypeScript (12.750 seconds
saved). Python took 4.122 seconds longer and MiniSQL took 1.680 seconds
longer. The margin over cost90 was 1.280 seconds. Each task ran once per
profile. The small differences may fall within normal run-to-run variation.
Elapsed times including startup and prefill totaled 2,829.243 seconds for
fixed and 2,820.232 seconds for cost70.

The [depth counters](r28-depths.csv) show that cost70 changed the mix
of blocks. Seven-draft steps fell from 243 to 119, and steps with no
drafts fell from 177 to 102. Only one more draft was accepted overall.
The number of layer/expert pairs processed rose from 4,166,055 to
4,211,984. Per token, the CPU spent about 6.1 ms more computing routed
experts and 4.6 ms less waiting on reads. These averages weight the
rounded per-task counters by output tokens. SSD traffic rose from 12.536
to 12.616 GB per token. These counters do not measure DDR5 bandwidth.

With cost70, the target forwards alone took 2,646.611 seconds, including
the routed expert computations. Draft proposals took 16.621 seconds
and rollback took 0.688 seconds. Lookup selected 12 history continuations
in 387 searches. In the head profile, the token probability had a lower
Brier score than the confidence head on the same judged positions
(0.0366 vs 0.0405).

All 18 texts matched r25. Separate checks of cost70 matched all three
output and FP32 hashes, covering 996 Python, 1,178 TypeScript and 2,257
MiniSQL rows. These checks cover the tested prompts and decoding settings.

### Saved conversations

The [session comparison](r28-sessions.csv) includes five profiles and
five requests per profile. All 25 replies matched their reference text
and tool hashes. Each tool request had the expected name and arguments.
The restore profile used the **fixed 0.90** policy. The session minimum
was reduced to eight tokens for this 123-token prompt. Both recovery
cases reloaded 123 rows and reduced target steps from 95 to 39.

| 96-token request | Fixed | Fixed with recovery | Time saved |
|---|---:|---:|---:|
| Switch back | 98.945 s | 69.422 s | 29.523 s |
| Restart | 113.753 s | 84.986 s | 28.767 s |

The [paired restart check](r28-restarts.csv) tested **cost70** with the
normal 1,024-token session minimum. Each process loaded its own copy of
the same saved chat and repeated a 1,177-token prompt for 24 output tokens.
Time covers the request through the final reply including engine startup.
The initial session creation, file copies and process shutdown are excluded.

| Pair | Order | Recovery off | Recovery on |
|---|---|---:|---:|
| 1 | off, on | 42.724 s | 30.403 s |
| 2 | on, off | 40.584 s | 30.787 s |
| 3 | off, on | 40.809 s | 30.159 s |
| **Mean** | | **41.372 s** | **30.450 s** |

Recovery saved **26.4%** of elapsed time on this example. All six replies
matched the initial text. Recovery rebuilt 256 rows in 114.76 to 115.62 ms
and reduced target steps from 23 to 4. The number of cold steps fell from
22 to zero. A separate switch and restart check of the same prompt also
reproduced the reply. No FP32 dumps were taken in the session tests.

## Reproduce the tests

Extract the Windows ZIP into its own folder. Close other Kimi processes.
The benchmark uses a full model on each of four NVMe drives, an existing
read-only dense cache and the adjacent DSpark checkpoint. It disables
shard copying and usage updates. No launcher or production session is edited.

| Command | Purpose |
|---|---|
| `RUN-R28-TESTS.cmd --dry-run` | Check files, CUDA exports, four 188-shard mirrors and the schedule |
| `RUN-R28-TESTS.cmd` | Run 18 coding comparisons and three FP32 checks per finalist |
| `RESUME-R28.cmd` | Continue the most recent speed series after an interruption |
| `RESUME-R28.cmd --verify-only` | Recheck saved logs, outputs and recorded finalist digests without inference |
| `RUN-R28-SMOKE.cmd` | Compare 32 Python tokens and FP32 logits for fixed, lookup and head |
| `RUN-R28-SESSIONS.cmd` | Optional reasoning, synthetic tool and conversation recovery diagnostics |
| `RUN-R28-SESSIONS.cmd --restart-pairs` | Three cost70 recovery pairs in alternating order with the normal session minimum. See `bench-r28\*-pairs\pairs.csv` |

Use the main test first. Each profile generates the same Python, TypeScript
and MiniSQL tasks as r27.4. One pass takes roughly six hours at the earlier
machine's speed, including verification. The actual duration depends on
the profiles. For a second pass in reverse order start a new series with
`RUN-R28-TESTS.cmd --repeat 2`. Select an older folder explicitly with
`RUN-R28-TESTS.cmd --resume "bench-r28\<timestamp>-speed"`.

## What changes

All six profiles run the same r28 EXE and DLLs, MXFP4 D, dense INT4 up to
8 rows, 28 CPU workers, 4 readers per drive, E/F/C/D weights
`1.2;1.2;1.1;0.5`, adaptive prefetch 8/8/64 and at most 7 drafts.

| Profile | DSpark threshold | Policy |
|---|---:|---|
| fixed | 0.90 | r27.4 fixed threshold and depth cap |
| adapt | 0.90 | Earlier acceptance-based backoff |
| cost90 | 0.90 | Measured cost, token probability |
| cost70 | 0.70 | Same policy with a lower candidate floor |
| lookup | 0.70 | cost70 plus exact history continuations |
| head | 0.70 | Measured cost using the checkpoint's confidence head |

DSpark produces the block in one pass. Each allowed prefix of length
0 through 7 competes on expected tokens per second. The numerator is one
plus the sum of cumulative products of conditional acceptance probabilities.
The denominator includes the elapsed proposal, estimated target verification,
extra target heads on accepted rows and rollback weighted by rejection
probability. The timing model smooths observations for rare depths with a
fitted per-row slope. It occasionally probes one more available draft or
refreshes the one-row cost. Calibration starts fresh per reply. Positions
beyond the first rejection or the end of the reply supply no labels.

The head uses the normalized hidden row and the preceding token's Markov
embedding. The lookup policy searches only the last 8,192 committed tokens
plus the current token, matching suffixes 5 to 12 tokens long. A match can
extend a short proposal if the chosen prefix agrees and the estimated rate
is higher. Image requests skip lookup. Every token goes through the original
target model and sampler. Expert counts, SSD traffic, queue occupancy and
context are diagnostic measurements. Their cost enters through the observed
forward times.

## Results

Each run gets a new directory under `bench-r28`. Share `summary.log`,
`results.csv` and `depths.csv` from the directory ending in `-speed`.

* `progress.log` records starts, progress, errors and continuations.
* `summary.log` compares matched decode times, acceptance by position,
  history selections and the two Brier scores on the same judged head
  candidates. Lower scores mean better probability estimates on that subset.
* `results.csv` includes the validated per-run timings, active settings,
  step counts, drive reads and output hashes. Raw engine logs and outputs
  stay beside the CSV.
* `depths.csv` lists totals per job and depth. Experts count unique
  layer/expert pairs per forward, summed across steps. Reads are completed
  reader bytes in decimal GB. Queue is the mean number of outstanding
  speculative experts sampled at prefetch decisions. Context is the mean
  token position. Divide elapsed totals by steps for per-step times.
* `recommendation.txt` and `recommendation.ps1` give the fastest verified
  settings when at least two eligible profiles finish. The PowerShell file
  only defines a settings table. Nothing applies it automatically.

The ranking uses total generated tokens divided by total decode seconds.
Startup, prefill and FP32 diagnostics are excluded. A quality failure
excludes that profile for the session, even on a later successful retry.
Successful speed outputs must match the r25 digests. The leader repeats all
three tasks with FP32 dumps and must match all 4,431 reference rows.
The runner discards verified dumps and keeps the hashes in `verify-*.json`.
It tries the next eligible profile on a mismatch. Exit code 2 reports
exclusions. Smoke, single-task and incomplete runs cannot select a winner.

The [short release checks](smoke.csv) used 161 prompt tokens and 32 generated
tokens. All three profiles matched the r27.4 text and FP32 hashes for 193
positions. The lookup policy searched four times and selected no history
continuation in this sample. Its lower step count came from the DSpark
policy. A synthetic test with an exact match exercises history selection.
Zero Brier fields with `scored=0` mean no samples.

## Session recovery

`RUN-R28-SESSIONS.cmd --profiles fixed` runs the fixed profile and a
paired restore trial. With no arguments the extra comparisons are cost70,
head and lookup. This diagnostic uses local pipes, a temporary session
directory, and an eight-token session minimum so small conversations save.
It generates a synthetic tool request, checks its arguments and supplies a
synthetic result. No tool runs. A session switch and a fresh engine process
repeat the same reasoning request. `sessions.csv` records output hashes,
wall times, decode rates, prefix reuse, rows recovered and cold steps.
The first request of a process includes startup in wall time. This test
does not feed the coding recommendation.

The r28.1 default `-DraftRestore 1` keeps up to 256 FP32 input rows at the prompt
and conversation ends in a disposable `.k3d` file beside the session.
At K3.1 widths this costs up to 73.4 MB on disk per session and about
74.4 MB of host buffers for the live conversation. The target session format
is unchanged. Restore checks model fingerprint, layer selection, position,
token prefix hash and row checksum. A miss leaves DSpark to warm up as usual.
Keep these files private just like the session itself.

In a short 123-token prompt check on the RTX 4090, returning to the
conversation without saved rows took seven target steps for an eight-token
reply. With recovery enabled, the engine loaded 123 rows in 60.50 ms
after a switch and 57.35 ms after a restart. Both took three target steps
and reproduced the initial reply. These checks cover one short example.
Pass `-DraftRestore 0` to disable recovery. A chat saved without draft
rows warms up as usual until the next eligible save.
