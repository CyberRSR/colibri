# Kimi K3.1 Pro r35 on Windows, Zen 4 and RTX 4090

## Full-bank results on four SSDs

[All 22 runs and their hashes](r35-full-comparison.csv) cover 16,668 generated
tokens. For the main comparison each executable completed two fresh processes
per task, reversing the run order on the second pass. The 20 GiB budget placed
58 shared experts and 48 attention layers on the RTX 4090. Rates divide
total generated tokens by total decode time. Only the `normal` and `python`
rows enter this table. They exclude startup, prompt processing and FP32 capture.

| Task | Tokens per build | r34 decode s | r35 decode s | r34 tok/s | r35 bias8 tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|
| C++20 order book | 3,180 | 2,093.568 | 2,075.918 | 1.51894 | 1.53185 | +0.85% |
| Python page ranges | 1,672 | 1,063.745 | 1,059.715 | 1.57181 | 1.57778 | +0.38% |
| Combined | 4,852 | 3,157.313 | 3,135.633 | 1.53675 | 1.54737 | +0.69% |

r35 finished decode faster in both C++ pairs and one Python pair. Prefill
plus decode took 3,387.513 s on r34 and 3,365.933 s on r35 (+0.64% in
throughput). Total process times were 3,472.801 s and 3,452.256 s.
These small differences describe one machine and two coding prompts.

The two r35 C++ decodes used 840 verification steps in total, down from
860 on r34. CPU expert waves took 75.77% of r35 decode time. Exposed SSD
wait averaged 0.275 ms per token, 0.042% of decode time. Overlapping reads
can still use memory bandwidth. The wave timer includes both computation
and memory access, so it cannot identify DRAM saturation by itself.

### What changed after repacking

Three additional 320-token C++ pairs used a 17.3697 GiB dense budget,
48 shared experts and 48 attention layers on CUDA. Decode rose from
1.50403 tok/s on r34 to 1.50923 tok/s on r35 (+0.35%). In the earlier
partial comparison r35 bias8 reached 1.50650 tok/s. Switching from the
partial layout to the full layout reduced exposed read wait from 4.70
to 0.69 ms/token, while mean prefill increased from 45.57 to 61.03 s.
For all 960 tokens, prefill plus decode increased from 773.938 to
819.184 s. A short answer therefore took longer overall in this test.

The earlier partial r34 C++ measurement reached 1.57896 tok/s. The full
bank did not recover that peak. The earlier partial r35 rate was 1.52922
tok/s, within 0.2% of full r35. These historical comparisons span different
builds and sessions. See the [SSD free-space experiment](../kimi-k31-coding-r34/README.md#effect-of-free-space)
for the limits of attributing the change to storage.

### Output checks

Both builds produced identical output bytes on corresponding tests.
All four FP32 captures per build matched the reference hashes. They
covered 274 rows for a C++ smoke check, 1,831 for complete C++, 996
for complete Python and 3,601 for a long C++ prompt with 64 generated
tokens. The 6,702 rows per build include overlapping prefixes. The
long diagnostic took 217.978 s on r34 and 218.317 s on r35 for prefill
plus decode with capture enabled. These checks cover the sampled prompts.

## Full r35 bias8 layout

Follow the [full pack and verification steps](../kimi-k31-coding-r34/README.md)
for the 82,432-record bank. It replaces both optional partial files.
On a converted installation, `START-KIMI-K31-PRO.cmd` uses `TileKernel=1`
and `DraftCurve=1` with DSpark. The full bank already includes all eight
selected layers. Leave `TileExtra` and `TileRoot` empty. The diagnostic
`[K35-LAYERS] extra=0` refers to the separate 6,993-record bank. On the
complete pack check that `tiled` equals `calls` on these eight layers
and that `[K34-LAYOUT]` reports `native=0` across the model.

Run `python -B tools\k34_full.py cpp --mode bias8 --limit 2048` from
the extracted r35 ZIP. Use a separate run with `--check-logits` for
quality. For a direct release comparison use the r34 ZIP with `--mode r34`.
Both full builds use the same GPU tile unpacking code, CUDA arithmetic,
four-drive reader and placement priority. Complete attention chains come
first, followed by shared triples, then other projections. r34 uses its
original tiled dot products and adaptive DSpark cost. r35 reuses integer
corrections and uses the measured cost curve. The primary differences
on the full bank are the CPU kernel and draft policy.

Run `python -B tools\k34_full.py py --mode bias8` for Python. Use
`cpp --mode bias8 --limit 320 --dense-gb 17.3697` for the short test.
Add `--dry-run` to validate the configuration. Find the logs and JSON in
`bench-full`. The legacy `RUN-R35-TESTS.cmd` requires the partial layout.

## Earlier partial-layout results

In the [eight-profile study](r35-partial-coding.csv), bias8 won all
[six pairs](r35-partial-pairs.csv) on the same host executable. C++ rose
from 1.48044 to 1.52922 tok/s and Python from 1.56859 to 1.58498 tok/s.
The combined rate increased from 1.50967 to 1.54798. The last two C++
pairs alone gave +1.71%. See [all 28 outputs and hashes](r35-partial-results.csv).
Separate tests on different days cannot isolate version effects.

A [three-way 320-token comparison](r35-partial-crosscheck.csv) used the
original binaries, 48 shared layers and 48 CUDA attention layers. Profile
A was r34 tile16 at 1.49996 tok/s. B was r35 bias8 at 1.50650. C used
the r35 bias kernel and curve without the extra 6,993 records at 1.50941.
This small difference did not show a reliable benefit from the extension.

## Reproduce the earlier partial comparison

Use an isolated r35 package with four complete original 188-shard mirrors,
the r34 tile16 files and the r35 extension. Keep the original tensors for
prefill and for the remaining experts. The test never changes the installed launcher.

1. With Kimi stopped, use `COPY-R35.cmd` only if copies are missing.
   It verifies D and copies to E, F and C, preserving existing files.
   An index mismatch stops the copy. `--dry-run` hashes without writing.
2. Run `RUN-R35-TESTS.cmd`. Preflight restores both tile sets against
   the original E tensors and verifies SHA256 on all four drives before timing.
   Allow several minutes. Use `--dry-run` to check the plan without loading Kimi.
3. `RESUME-R35.cmd` continues the latest speed test. Append `--verify-only`
   to recheck saved logs, outputs, finalist dumps and PowerShell settings.
   A failed large-page allocation starts a separate ordinary-page session on a
   fresh run. The two memory policies never share a ranking.
4. See `bench-r35/*-speed/summary.log`, `progress.log`, `focus.csv`,
   `coding.csv`, `pairs.csv`, `context.csv` and `recommendation.txt`.
   The full finalist FP32 files take about 1.85 GB. Preserve them with the
   session. `recommendation.ps1` contains the exact launch parameters.

| Profile | Eight full layers | Tile kernel | DSpark cost |
| --- | --- | --- | --- |
| stock | no | r34 | adaptive r34 |
| layers8 | yes | r34 | adaptive r34 |
| auto8 | yes | bias for single rows | adaptive r34 |
| curve | no | r34 | measured curve |
| curve8 | yes | r34 | measured curve |
| bias8 | yes | bias for all rows | measured curve |
| single8 | yes | bias for single rows | measured curve |
| wide8 | yes | r34 | 8% lower estimated marginal cost |

The default comparison has 16 initial runs on C++ and Python. Confirm the
leading challenger against stock over three passes including the first,
then check a long C++ prompt and two complete finalist outputs with FP32.
This normally takes 28 runs. Failed candidates can add runs. Only recommend
a challenger if it wins most C++ passes, improves aggregate C++ decode and
combined prefill plus decode, and loses at most 5% throughput on the long
diagnostic. C++ has priority. The two coding prompts and the long C++ check
have independent reference hashes. An unanswered quality failure excludes
the profile. These partial flags remain opt-in for native mirrors.

## What changes

Layers 1, 2, 6, 13, 24, 25, 32 and 36 had the highest count of visits
outside the 4,096 r34 experts in the combined r34 C++ and Python traces.
175 of their 7,168 experts already reside in r34. The new
`r35-layers8/hot.bin` contains 6,993 more, exactly 122,708,017,152 bytes per
SSD plus a 167,880-byte index. No lower precision or pruning is used.
The file is separate on all four volumes. Caches warmed during prefill can
contain original tensors, so actual tiled coverage is logged. A prompt
retires tiled slots before GPU loading. Each read uses a single file bank
across all four pieces. The first assembled copy of each expert is checked
with CRC32C. Use `python -B tools\k35_tiles.py` only to build a missing
D extension from the tested original E and D r34 data. It requires a fresh
destination. The measured SHA256 values are

- Index `406fafce112d847923e9942539b45d2a45f6d6d7c9ccd6c7bc413f98494c45a5`
- Payload `714849a6ae9fc6197fdd94d82cf032429233b9dad4a6bad95ff41195ceb6f266`

The new AVX-512 path computes the signed correction once per four input
bytes, reusing it for the output block and both gate/up projections.
The accumulation order and final eight-lane reduction are unchanged.
`TileKernel` 0, 1 and 2 select the r34 path, all rows and single rows.
`TileExtra` is the index hash of the second bank. An empty value disables
the extension. `TileRoot` must still name the r34 index.

`DraftCurve` 1 freezes cost estimates by draft depth using the six paired
C++ and Python runs per profile in r34. The observed mean verification
times for 0 through 7 drafts were 0.955, 1.397, 1.865, 2.296, 2.815, 3.406,
3.772 and 4.163 seconds. Mode 2 discounts the cost above the first row by
8% as an experiment. Both use a fixed 18 ms proposal and 2 ms rollback
and additional head estimates. Confidence continues to learn from judged
tokens. The target verifies every token. Timing probes are disabled for
these two modes. A curve comparison requires matching prefill and decode
route fingerprints, draft counts and expert visits. Disk completion order,
cache state and GPU placement may still vary.

## Kernel replay

[Raw samples](replay.csv) cover 80 layer unions, 4,704 expert visits and
6,016 input rows. The driver takes five equally spaced steps from each
r34 verification trace and reconstructs the expert order and row counts.
Weights are real. Quantized activations are synthetic with a fixed seed.
The harness checks both record CRCs, rotates five variants through five
timed repeats and compares every output byte to native I. Weight loading,
unpacking, SSD waits, GPU work and model generation are outside the timer.

| Variant | C++ ms | Python ms | Combined ms | Throughput vs r34 |
| --- | ---: | ---: | ---: | ---: |
| 0 native I | 624.799 | 706.032 | 1330.831 | −0.55% |
| 1 r34 mix | 626.094 | 697.433 | 1323.527 | baseline |
| 2 fully tiled | 594.827 | 674.381 | 1269.208 | +4.28% |
| 3 all rows | 586.481 | 671.867 | 1258.348 | +5.18% |
| 4 single rows | 586.824 | 660.069 | 1246.893 | +6.15% |

Times sum the median for each union. Variant 4 won 77 of 80 comparisons
with variant 1. This measurement applies to the selected layers. For generation speed, see the paired measurements above. The same prompts informed the layer choice, so an unrelated
coding workload can have different coverage.

[Six short full-model checks](smoke.csv) used the four physical copies,
32 generated tokens per prompt and 1,482 FP32 rows in total. Output and
FP32 hashes matched the independent short references. All four C++ jobs
used route `02a1333ce9aecf8f`. Both Python jobs used `98dc3230d84f2c7c`.
The extension ran on 96.34–98.34% of selected-layer visits. These short
runs include logit capture and cold caches. Their timings do not select
defaults. All six filled the 910 large-page slots with zero GPU chain fallbacks.
The single8 session check restored all 242 prompt tokens after a conversation
switch and a process restart. The 20-token reply matched both times.

Reproduce with `python -B tools\k35_replay.py <r34-speed-folder> <new.csv> --samples 5`.
The original trace pair produced workload SHA256
`70b028fecb41c71328cf002e1db3ed47cabcfd1e6cd1d53438601b89b8f25571`.
