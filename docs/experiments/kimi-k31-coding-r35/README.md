# Kimi K3.1 Pro r35 on Windows, Zen 4 and RTX 4090

## Run the comparison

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
the profile. The launcher retains opt-in flags until validation.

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
with variant 1. This measurement applies to the selected layers. Full
generation speed and the decision on further repacking require the paired
benchmark. The same prompts informed the layer choice, so an unrelated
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
