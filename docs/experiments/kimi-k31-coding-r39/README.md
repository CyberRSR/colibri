# Kimi K3.1 Pro r39 on Windows

## Results on 1 January 2027

The largest improvement came from assigning prompt experts to CUDA
by their number of input rows. The [3,537-token C++ test](long.csv)
averaged 108.40 s for prefill versus 127.15 s for r38 (−14.75%).
First token including startup took 123.16 versus 142.26 s (−13.43%).
The complete process with 64 generated tokens took 158.07 versus 177.24 s.
Both pairs improved. GPU expert uploads fell from about 48,112 to 25,793
per prompt while CUDA processed about 4.25 million routed rows versus
3.30 million. The CPU still computes every remaining row. The weighted
sum keeps its original order.

### Complete answers

[All 16 runs](speed.csv) used fresh processes and greedy decoding.
Each pair used opposite orders on successive rounds. Rates divide
total output tokens by total decode time. The baseline uses the r38
release executable and its 180 GB profile. The r39 column includes
both the software changes and the larger 186 GB process budget.

| Metric | r38 | r39 |
|---|---:|---:|
| C++20, 4 × 1,590 tokens | 1.75648 tok/s | 1.80175 tok/s |
| Python, 4 × 836 tokens | 1.86605 tok/s | 1.88222 tok/s |
| Combined, 9,704 tokens | 1.79276 tok/s | 1.82869 tok/s |
| Decode time | 5,412.893 s | 5,306.539 s |
| Prefill plus decode | 5,792.193 s | 5,679.639 s |
| Process wall time | 5,951.481 s | 5,835.928 s |
| SSD reads per output token | 9.613 GB | 9.102 GB |
| Exposed SSD waits per token | 2.735 ms | 4.056 ms |
| CPU routed expert time per token | 420.18 ms | 415.04 ms |
| Mean first token, C++ | 65.83 s | 62.63 s |
| Mean first token, Python | 59.64 s | 60.26 s |

Combined throughput rose **2.004%**. The four gains were 1.77%, 2.29%,
2.39% and 1.58%. C++ gained 2.58% overall (2.03–2.89% across pairs).
Python gained 0.87% overall (−0.31% to +1.74%). Short Python prefill
also increased from 44.35 to 45.20 seconds. The effect on generation
is modest, especially for Python. The result is close to the 2% selection
threshold. These measurements cover two complete coding tasks on one PC.
The [separate long input](long.csv) is excluded from that aggregate.

### What changed

* The RTX 4090 feeder claims the largest ready prompt job. On the
  [isolated prefill test](prefill.csv) this reduced the long input from
  126.15 to 103.65 s. Additionally prioritizing small CPU jobs gave
  105.60 s. Short inputs saw much smaller changes. The release uses
  `PromptOrder 1`. Its full configuration was retimed independently.
* `AdmitSlots 32` reserves up to 545 MB within the process budget.
  The scheduler compares expected reuse, weighted by indexed bytes,
  with the coldest eligible resident. A low-scoring miss can use an
  unindexed slot until the wave completes. The slots are shared across
  layers. No read is issued into an active, borrowed or CUDA-pinned slot.
  `PromptHeat 1` seeds bounded counters from evaluated prompt rows.
  Unused bonuses expire as the verification blocks advance.
* `IoPace 2` uses measured compute time per expert to weight cache
  transfers and to request more whole reads when enough work is ready.
  The benchmark disabled next-layer prediction. This removes a router
  pass and speculative reads. Required reads still overlap CPU work.
  With prediction enabled, the experimental controller defers speculative
  reads above 6 ms of ready work and releases them below 2 ms or on the
  last wave. The 75 GB/s assumption remains a cold-start estimate.
* The [other full profiles](variants.csv) include two series at 180 GB
  with the second prompt scheduler and the same cache and storage modes
  (+1.98% pooled), an alternative with the original I/O controller
  and the first scheduler (+1.79%), and the first scheduler alone
  (−0.10%). Compare within each series. The 186 GB result cannot
  establish the independent contribution of each change.

### Hardware and diagnostics

Ryzen 9 7950X3D, 192 GiB DDR5, 16 compute threads, two CCDs, 16 GiB
large pages, 48 CUDA chain layers, 63 overlapped shared layers and
384 MiB extra dense placement. BypassIO was accepted on E, F and C.
The initial split remains `1.1;1.1;1.0`, four readers on each drive.
D supplies the original checkpoint. The r38 compact bank, CUDA DLLs,
all 16 router selections and DSpark curve 5 are unchanged.
The release CLI had 102 slots per layer versus 99, with at least
10.51 GiB free RAM at the end of timed coding runs. The server may
reserve more memory for sessions. The host allocation guard from r38
remains active.

The [320-token screen](screen.csv) includes initial trials and traces.
On the r38 host four, three and two readers per drive took 186.27,
186.51 and 197.48 seconds of decode. A different C drive share of 0.8
took 185.16 s. Single short timings are noisy. The [wave capture](waves.csv)
groups jobs by the number of readers active at entry, the lower bound of
the power-of-two ready-count bin, and the share of one- and two-row experts.
In the control, 8–15 ready experts with at least 90% small jobs took
260 µs per expert with idle drives versus 403 µs with 9–12 readers.
CCD 0 handled 48.29% of sampled work overall. Wave duration p95 and
p99 were 15.01 and 19.69 ms. Completion bytes count finished requests
between snapshots. Individual transfers can span wave boundaries.

[Read-only memory tests](memory.csv) used a 512 MiB working set and
random 4 MiB unbuffered reads from the three compact banks. Median CPU
read bandwidth on ordinary pages was 73.44 GB/s in isolation and
56.23, 54.44 and 51.65 GB/s at two, three and four readers per disk.
The SSD totals differed across runs. These are synthetic rates,
not hardware DRAM traffic counters.

### Verification and reproduction

[FP32 captures](quality.csv) matched the corresponding r38 files
byte for byte across 1,831 C++ rows, 996 Python rows, 3,601 long-input
rows and 458 rows of a separate C++ queue problem. The long test grew KV
from 3,538 to 7,076 positions. The engine borrowed 13 slots for KV.
Timed runs excluded logit dumps. The text and accepted router IDs and
weights matched. DSpark may verify different block lengths as timings
and miss fractions change. No CUDA chain fallback occurred.
[Cold starts and task switches](switch.csv) used 48 output tokens,
both directions and the optional strict-prefix mode, with AUTOPIN off.
The cache index, cancellation, session, mirror, CUDA and 112 Python
tests passed.

Use the [launcher guide](../../kimi_k31_4090.md). On a prepared E/F/C
system, `RUN-R39-TESTS.cmd` compares the old settings on the new binary
with the new profile. Repeat the command to resume. Each phase writes
its own plan, progress, per-run logs, results CSV and summary. The
186 GB benchmark requires 176 GiB free at startup. For a comparison
against the actual previous executable, run these from the extracted ZIP
with the r38 installation in a sibling folder named r38.

```bat
set "profile=win32-seed-merge-plain-gpu1-ram186"
call RUN-R39-TESTS.cmd checks\speed --phase speed --profiles r38 %profile% --repeat 4 --baseline-exe ..\r38\kimi_k3.exe
call RUN-R39-TESTS.cmd checks\long --phase long --profiles %profile% r38 --repeat 2 --baseline-exe ..\r38\kimi_k3.exe
call RUN-R39-TESTS.cmd checks\quality --phase quality --profiles r38 %profile% --baseline-exe ..\r38\kimi_k3.exe
call RUN-R39-TESTS.cmd checks\holdout --phase holdout --profiles r38 %profile% --baseline-exe ..\r38\kimi_k3.exe
call RUN-R39-TESTS.cmd checks\waves --phase screen --profiles control-trace win32-trace merge-trace
python -B tools\k39_waves.py waves.csv checks\waves\screen-1-cpp-control-trace.json
python -B tools\k36_memory.py memory.csv --compact
python -B tools\k39_sessions.py checks\switch --exe kimi_k3.exe --baseline-exe ..\r38\kimi_k3.exe
```
