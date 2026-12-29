# Kimi K3.1 Pro r37 on Windows

## Full coding results, 29 December 2026

On a Ryzen 9 7950X3D, 192 GiB DDR5 and RTX 4090, r37 produced the same
two full answers as r36.1. **Decode rose 3.44% with BypassIO enabled
on both builds.** The default profile read 1.946 TB less from SSD
during generation. The [six timed runs](long.csv) each started a new
process. Each profile generated 2,426 tokens in total. Rates use total
output tokens divided by total decode seconds.

| Task | r36.1 on | r37 on | Change with BypassIO on | r37 off |
|---|---:|---:|---:|---:|
| C++20, 1,590 tokens | 1.61130 | 1.66322 | +3.22% | 1.68992 |
| Python, 836 tokens | 1.71229 | 1.77891 | +3.89% | 1.77412 |
| Combined tok/s | 1.64473 | 1.70135 | +3.44% | 1.71802 |
| Decode seconds | 1,475.014 | 1,425.927 | −49.087 s | 1,412.094 |
| Prefill + decode seconds | 1,586.314 | 1,533.627 | −52.687 s | 1,517.694 |
| SSD reads during decode, TB | 26.7365 | 24.7903 | −7.28% | 24.7913 |
| CPU expert work, ms/token | 458.52 | 443.05 | −15.47 | 439.36 |
| Exposed SSD waits, ms/token | 4.220 | 4.626 | +0.406 | 4.938 |

The order was r36.1 on, r37 on, r37 off, C++ then Python in each
case. The two r37 profiles differ only in BypassIO. Off saved 15.103 s
on C++ and cost 1.270 s on Python. The combined rate with it off was
0.98% higher than with it on and 4.46% above the r36.1 control.
One pass per task cannot establish a repeatable advantage for this
switch. The regular CMD keeps BypassIO enabled. The alternative
`START-KIMI-K31-PRO-NO-BYPASS.cmd` selects the fastest combined setting.
The three enabled handles reported accepted=1 and flags=8 at open.
Both modes retain unbuffered reads.

### Five changes checked before release

1. **Dedicated AVX-512 S=1 and S=2 kernels.** Separate gate/up and
   down functions use VBMI and VNNI. The second row shares decoded
   weights. On the [final replay](pair-replay.csv), 48 mixed groups
   took 587.957 ms in mode 21 vs 590.247 in mode 5. All 2,304 timed
   buffers and 48 additional checks with reordered inputs matched.
   Mode 53 adds these functions to mode 37. In the actual generation
   benchmark they were slower with both VRAM settings, so they remain
   optional. They ran 252,759 single-row and 58,687 double-row experts
   per 320-token test, avoiding 1.492 GB of gathered input copies.
2. **Less intermediate data.** Mode 37 uses vector SiTU and processes
   pairs on the same tile before moving to the next tile for eligible
   larger experts. CPU prompt waves quantize each output group in
   place and write the down projection directly to the final buffer.
   Across the two long prompts this removed 12.873 GB of logical
   intermediate writes. These counts describe the code path. They
   do not measure memory-controller traffic.
3. **Expert cache.** Policy 2 uses decaying routed row counts. The
   180 GB process ceiling raised the starting quota from 91 to 95
   slots per layer. E/F/C begin at 1.1/1.1/0.8 and adapt to the drive
   measurements. D remains the original checkpoint. The long test
   measures the combined changes, including the larger cache.
4. **More GPU work.** The launcher requests up to 384 MiB from the
   2 GiB placement reserve when the full coding profile is available.
   The host needs at least 23 GiB total VRAM and 20 GiB free at the
   check. The packed allocation retains the WDDM safety margin and
   free-space checks. Resident shared layers rose from 58 to 63
   alongside 48 attention layers. The CPU dense-weight counter fell
   by 237.91 GB across the two decode runs. At the end of the longer
   context test 0.981 GiB was free. Use `-VramExtraMB 0` for more margin.
5. **Long BypassIO comparison and quality.** All timed outputs matched
   the reference text and the same prefill and decode route hashes.
   C++ used 420 verification steps and Python 165. [Separate FP32 runs](long-quality.csv)
   with BypassIO enabled matched 1,831 C++ rows, 996 Python rows and
   3,601 rows for the 3,537-token C++ input with 64 generated tokens.
   Speed totals exclude FP32 capture. The off runs checked output and
   routes only.

### Final build selection

The [five 320-token C++ runs](matrix.csv) used the same executable,
180 GB ceiling, mask 239, two prefetch candidates and cache policy 2.
The selected combination is **TileFast 37 and VramExtraMB 384**.
The other settings are CachePolicy 2, PrefetchTop 2, DraftCurve 1,
128 output rows per block, 16 compute workers and 16 GiB of large
pages. The E/F/C banks each use four readers with a queue depth of four.

| TileFast | Extra MiB | Shared layers | Prefill s | Decode tok/s |
|---|---:|---:|---:|---:|
| 5 | 0 | 58 | 57.6 | 1.67402 |
| 53 | 0 | 58 | 53.6 | 1.64509 |
| 53 | 384 | 63 | 54.6 | 1.67126 |
| **37** | **384** | **63** | **54.2** | **1.69479** |
| 37 | 0 | 58 | 54.5 | 1.66199 |

## Earlier development build

These preliminary runs used the r37 pilot binary before adding the
dedicated kernels, fused prompt writes and extra VRAM. The following
table describes that earlier selection only.

### C++20 order book, first 320 output tokens

The [ten pilot timings](screen.csv) used fresh processes and identical
242-token input. Each generated the same output bytes in 93 steps,
accepted 227 of 270 drafts and evaluated 353,715 expert calls. Both
route fingerprints matched across the runs. All used 48 attention
layers on CUDA without fallback. Available VRAM varied at startup.

| Profile | Fast | Cache | RAM GB | Prefetch top | E/F/C | Shared layers on GPU | Decode tok/s | SSD GB/token |
|---|---:|---:|---:|---:|---|---|---:|---:|
| r361, previous executable | 0 | 0 | 174 | 2 | 1.2/1.2/1.1 | 58, 58, 55 | 1.61643 | 9.885 |
| hot | 15 | 2 | 174 | 2 | 1.2/1.2/1.1 | 54 | 1.61888 | 9.384 |
| custom | 15 | 2 | 180 | 2 | 1.1/1.1/0.8 | 58, 58 | 1.62015 | 9.191 |
| pf3 | 15 | 2 | 180 | 3 | 1.1/1.1/0.8 | 58 | 1.61838 | 9.322 |
| balanced | 15 | 2 | 180 | 2 | 1.2/1.2/1.1 | 54 | 1.63180 | 9.193 |
| **reuse, pilot winner** | **5** | **2** | **180** | **2** | **1.1/1.1/0.8** | **54, 58** | **1.64231** | **9.195** |

Rates divide total tokens by summed decode time. The three controls
produced 960 tokens in 593.900 s. Mode 5 produced 640 in 389.694 s
(1.63268 and 1.65206 tok/s). The observed improvement was 1.60%.
Mean prefill plus decode fell from 256.53 to 254.20 s per answer
and mean process time from 280.06 to 278.11 s. CPU expert work fell
from 451.05 to 441.08 ms/token. Exposed SSD waits fell from 5.22 to
4.24 ms/token. The 6.98% reduction in SSD traffic measures bytes read
from storage. No hardware counters for DDR5 traffic were collected.

The runs were exploratory and the selected mode ran last. The r36.1
range was 1.59504–1.65720 tok/s. The small speed difference is inside
that spread. With 58 shared layers, the first two r36.1 runs combined
reached 1.62735 tok/s against 1.62015 for mode 15 (−0.44%) and 1.65206
for one run of mode 5. With 54 shared layers, increasing the ceiling
from 174 to 180 GB at fixed mode 15 and the original split increased
the initial cache from 91 to 95 slots per layer. Decode rose 0.80%.
Increasing prefetch to three candidates roughly doubled wasted reads
from 23 to 49 GB. None of these short results establishes a speedup
for full C++ or Python answers.

The `session` and `tag` columns together identify each run. To try the
profiles in the table pass `--profiles r361 hot:15:2 custom:15:2:ram180
pf3:15:2:3:ram180 balanced:15:2:balanced reuse:5:2:ram180` to the
short benchmark. The `ram180` suffix selects 180 GB with 1.1/1.1/0.8.
The `balanced` suffix selects 180 GB with 1.2/1.2/1.1.

## Pilot correctness and native tests

The [FP32 checks](quality.csv) used 32 generated tokens per task.
Both mode 5 and mode 15 matched the C++ and Python reference digests
for text and logits. Comparing the raw dumps between these modes also
gave identical bytes for all 274 C++ and 193 Python rows per profile.
The speed runs omitted FP32 capture. The checks cover these prompts
and lengths only.

The MinGW build compared all 4,294,967,296 binary32 inputs for vector
tanh against scalar tanhf with zero mismatches. The separate CUDA
tile16 prompt test matched all 5,526,528 outputs against native.
Tests also covered the slot index, memory budget, draft handling,
sessions, mirrored reads, KV lending and DSA.

## CPU work and memory

This release reuses the 82,432 tile16 records, the original checkpoint
and both CUDA DLLs. No repack, model download or new quantization is
needed. The target still evaluates all 16 selected experts for each
input row. The same DSpark policy verifies up to seven guesses.

The CPU switches paths through `-TileFast`. Add the values in the first
column to enable a combination. `-TileFast 0` selects the previous path.
Mode 37 combines 1, 4 and 32. Mode 53 also enables the dedicated kernels.

| Value | Effect |
|---:|---|
| 1 | Process eight SiTU activations together. Use double intermediates for tanh and fall back to the original scalar call at uncertain rounding boundaries. |
| 2 | For one or two input rows, read gate and up tiles in storage order. |
| 4 | For three to eight input rows, process every pair on a tile before advancing to the next tile. |
| 8 | Prefetch eight groups ahead on the first pair of each tile selected by 2 or 4. |
| 16 | Use fixed S=1/2 functions with direct input rows and shared VNNI corrections on eligible decode experts. This takes precedence over 2. |
| 32 | Quantize CPU prompt tiles immediately and store final projections directly. |

The row count belongs to a single expert. Mask 239 retains the original
dot products at five rows. All other widths use the per-group integer
correction. Each output retains the original eight FP32 accumulators,
group order and reduction tree.

`-CachePolicy 2` gives resident experts credit for actual row counts,
including work on speculative drafts. Credit saturates at 127 and halves
for every eight steps between uses. Only a slot eligible for eviction can
be replaced. Unused predictions receive no credit. The layer controller
still moves capacity between the 92 sparse layers. `-CachePolicy 0`
restores oldest-first replacement.

## Isolated kernel tests

The [replay medians](replay.csv) are from the development harness before
the cache change. Replay bypasses cache replacement and disk waits. It
loads real weights for saved C++ and Python expert groups and uses seeded
synthetic activations. Each timed result must match the complete native I
output buffer byte for byte.

| Rows per expert | Control ms | Mode 15 ms | Rate change |
|---|---:|---:|---:|
| 1 | 86.068 | 85.329 | +0.87% |
| 2 | 87.014 | 85.698 | +1.54% |
| 3 | 87.942 | 86.019 | +2.24% |
| 4 | 88.253 | 85.240 | +3.53% |
| 5 | 90.472 | 88.401 | +2.34% |
| 6 | 97.543 | 87.140 | +11.94% |
| 7 | 99.895 | 86.938 | +14.90% |
| 8 | 109.593 | 87.754 | +24.89% |

Each row sums medians of five repeats over six groups with the same
multiplicity assigned to every expert. The more representative test uses
48 other groups at their recorded multiplicities, eight rotations and two
variant orders. Mode 15 took 587.078 vs 599.107 ms in one order and
596.704 vs 592.043 ms in the other. The mixed result was sensitive to
order. Mode 5 took 589.425 and 590.403 ms, the lowest mean time
across the two orders. Single and double rows accounted for 89% of calls in the earlier
long runs. High multiplicity kernel gains cannot be extrapolated to
end-to-end generation. All 7,344 timed buffers matched.

## Reproduction

Use an unpacked Windows ZIP with the model server stopped. The default
`RUN-R37-TESTS.cmd` runs two reversed speed passes on complete C++ and
Python answers and a separate FP32 pass including long context. Rerun
the same command to resume. Find `progress.log`, `summary.log`,
`results.csv`, the configuration and per-run evidence in
`bench-r37\speed` and `bench-r37\quality`. The full test writes several
GB of FP32 dumps. The default compares two configurations within r37.
Use `--baseline-exe` with the previous ZIP to compare executables.

~~~powershell
.\RUN-R37-TESTS.cmd bench-r37\quick --phase screen --repeat 2 --baseline-exe ..\r361\kimi_k3.exe
.\RUN-R37-TESTS.cmd bench-r37\quick --phase screen --repeat 2 --baseline-exe ..\r361\kimi_k3.exe --verify-only
.\RUN-R37-TESTS.cmd bench-r37\smoke --phase smoke
.\RUN-R37-TESTS.cmd bench-r37\long --phase speed --profiles r361 r37:37:2:ram180:gpu off:37:2:ram180:gpu:off --baseline-exe ..\r361\kimi_k3.exe
.\RUN-R37-TESTS.cmd bench-r37\kernel --phase screen --profiles reuse:5:2:ram180 direct:53:2:ram180 extra:53:2:ram180:gpu fusedgpu:37:2:ram180:gpu fused:37:2:ram180
.\test_k31_decode.exe situ37
~~~

For the kernel replay, supply the two r35 full-bank trace files and
their `quality-0-cpp-bias8` and `quality-0-py-bias8` JSON records in
the trace directory. These files are local. The ZIP excludes weights,
route histories, user conversations and FP32 dumps.

~~~powershell
python -B tools\k37_replay.py ..\traces replay-pair --fast 0 5 21
python -B tools\k37_replay.py ..\traces sweep-pair --fast 0 5 21 --samples 3 --repeats 4 --sweep
python -B tools\k37_replay.py ..\traces mixed --fast 0 1 3 5 7 11 15
python -B tools\k37_replay.py ..\traces mixed2 --fast 15 11 7 5 3 1 0
python -B tools\k37_replay.py ..\traces sweep --fast 0 1 7 15 --samples 3 --repeats 5 --sweep
~~~
