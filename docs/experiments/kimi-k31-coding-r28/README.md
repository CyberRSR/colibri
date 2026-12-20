# Kimi K3.1 Pro r28 DSpark tests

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

The optional `-DraftRestore 1` keeps up to 256 FP32 input rows at the prompt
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
The full coding and session speed comparisons are pending.
