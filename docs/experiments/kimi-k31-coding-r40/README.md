# Kimi K3.1 Pro r40 | prompt processing

The largest repeatable gain was on code input. A complete run with
3,537 input and 64 output tokens took **2.86% less time** over four
consecutive pairs. Each pair improved by more than 2%. For long answers
on short prompts the complete run saved 0.46%. Generation throughput
over those answers changed by +0.017%.

## Measurements

Each cell gives the mean seconds for r39 → r40. Timing starts at CLI
launch for first token and wall time. Prefill counts the engine's prompt
phase alone. Wall time includes process startup and shutdown. Order
alternates within each series. All pairs used the released r39 EXE and
DLL as the control, with the same 186 GB process budget on both builds.

| Input and output tokens | Pairs | Prefill | First token | Complete run | Decode throughput change |
|---|---:|---:|---:|---:|---:|
| [C++ 3,537 → 64](long.csv) | 4 | 103.53 → 99.53 | 117.99 → 113.41 | 151.24 → 146.92 | −0.35% |
| [C++ 1,938 → 64](project.csv) | 4 | 83.88 → 82.25 | 97.86 → 96.45 | 130.87 → 129.57 | +0.006% |
| [C++ 242 → 320](screen.csv) | 4 | 49.20 → 44.30 | 63.74 → 58.98 | 245.09 → 242.75 | −1.26% |
| [C++ 242 → 1,590](speed.csv) | 4 | 47.63 → 44.05 | 61.95 → 59.23 | 943.12 → 939.04 | +0.11% |
| [Python 161 → 836](speed.csv) | 4 | 42.28 → 38.03 | 56.77 → 53.10 | 501.59 → 498.95 | −0.16% |

Across the eight complete coding answers per version, prefill throughput
rose **9.53%**. The first token arrived 3.20 s sooner on average. Decode
throughput was 1.84227 → 1.84258 tok/s, dividing 9,704 tokens by total
decode seconds. The 1% release threshold is met for prompt processing
and complete long-input requests. It is not met for sustained generation.
Times vary with clocks and concurrent RAM and disk traffic.

## What changed

The test system has a Ryzen 9 7950X3D, 192 GiB DDR5, a single RTX 4090,
16 compute threads, 16 GiB of large pages and three compact r38 banks.
BypassIO was active on E/F/C, split `1.1;1.1;1.0`, four readers each.
D holds the original checkpoint. The profile keeps 102 cache slots per
layer at startup, 32 temporary slots, cache policy 2, prompt heat 1,
IO pace 2, 48 attention layers and 63 resident shared expert layers.
No weight files or arithmetic precision changed. The compact disk read
buffers remain outside CUDA pinned allocations.

* `control-shared-cut640` uses the CPU for routed experts on prompt steps
  of at most 640 rows. Longer steps keep r39's order, sending the largest
  ready jobs to the GPU first. At 521 rows, CPU routing took 58.6 s
  versus 62.4 s for r39 in the exploratory run. At 1,015 rows the
  [final check](sizes.csv) took 78.1 s on CPU versus 73.3 s with GPU
  assistance. The cutoff is an interpolation between measurements.
* Resident shared gate, up, SiTU and down now run together on the GPU
  during prefill. The CPU gets just the output. This overlaps with work
  on routed experts. The independently timed operations overlap too.
  Their counters should not be added to predict wall time.
* At the transition to decode the new path releases the idle layer
  workspace if it is at least 128 MiB and free VRAM is below 1 GiB.
  At 1,015 rows this released 514,539,520 bytes. The KV reserve remains
  512 MiB. All 240 MLA calls completed on the GPU in the retest.

## Controls and exclusions

[100 exploratory runs](trials.csv) include two alternating unpack buffers
(`pipe`), direct compact kernels (`packed`), a separate host copy into
two pinned upload buffers (`stage`) and single-stream copies (`slot`).
The asynchronous modes retain host slots through completion and drain
queued work on cancellation. The piece test waits for complete,
nonoverlapping coverage and the normal first-read CRC before compute.
For C++ the early-copy test sent 4,047 pieces of 1,349 records early
and took 46.4 s versus 46.5 s with the same split and full-record wait.
The floor sweep also checked 2, 4, 8 and 12 routed rows, a tail estimate,
CPU-only routing, worker wakeups, queue ordering and wave sizes.
No experimental upload mode consistently beat the released choice.

With one or two ready experts on the GPU per eligible decode layer,
extra estimated PCIe payload was 293 or 583 MB/token. That includes
weights, row inputs, indices and outputs, excluding protocol overhead.
Two C++ pairs each showed aggregate throughput changes of −2.55% and
−2.71% and wall time increases of 1.54% and 1.94%. Hybrid decode stays off.

The [earlier long series](interrupted.csv) had a break between the first
pair's members. Mean wall time fell 1.14%. We repeated all four pairs
without a break for the headline. Four additional r39 attempts on this
long input had decode fallbacks. One other r39 attempt emitted identical
text with a different prompt route and accepted route. The cause of
that outlier is unresolved. None of those attempts entered the paired
timings. The [single-token test](first-token.csv) independently measured
latency to the first sampled token only. Two r39 runs recorded fallbacks
in the subsequent forward pass. No generation rate uses those runs.

## Exactness and reproduction

[All 6,886 FP32 rows](quality.csv) matched the corresponding r39 captures
byte for byte, including the 3,537-token prompt, complete answers and
an independent C++ task. Output hashes and accepted expert routes also
matched. The [three additional sizes](sizes.csv) compare CPU routing
and the selected policy with FP32 capture. These checks cover the tested
inputs. Speed runs exclude FP32 writes. The CUDA tests cover 2- and
4-bit scales, short and long batches, incomplete and reordered copies,
slot reuse, and resident shared experts with 33 and 1,025 rows.

Run from the extracted Windows r40 ZIP. Use a separate output directory
per series. A repeat resumes the recorded plan. Add `--verify-only` to
recheck completed rows. Change the r39 executable path to match the
extracted previous ZIP. `control` is the old policy on the new host.

```bat
set "base=C:\colibri\backup-before-r40\kimi_k3.exe"
set "args=--baseline-exe %base% --profiles r39 control-shared-cut640"
RUN-R40-TESTS.cmd bench-r40\coding --phase speed --repeat 4 %args%
RUN-R40-TESTS.cmd bench-r40\context64 --phase long --repeat 4 %args%
RUN-R40-TESTS.cmd bench-r40\project64 --phase project --repeat 4 %args%
RUN-R40-TESTS.cmd bench-r40\cpp320 --phase screen --repeat 4 %args%
RUN-R40-TESTS.cmd bench-r40\exact --phase quality %args%
RUN-R40-TESTS.cmd bench-r40\extra --phase holdout %args%
RUN-R40-TESTS.cmd bench-r40\sweep --phase prefill --profiles control pipe packed stage slot cpu
```

The script writes `progress.log`, `results.csv`, `summary.log`, a plan,
and individual logs in each directory. It checks placement, activity,
hashes and routes. The release includes the raw summary columns, hashes
and settings. Local FP32 dumps are large and remain on the test machine.
