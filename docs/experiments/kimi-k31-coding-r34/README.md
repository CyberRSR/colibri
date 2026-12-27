# Kimi K3.1 Pro r34 • Windows / 7950X3D / RTX 4090

## Full-bank results on four SSDs

[All 11 r34 runs](r34-full.csv) used the same Windows executable,
16 CPU workers, 16 SSD readers and DSpark with at most seven drafts.
Each run used a fresh process, greedy decoding and an empty usage history.
The reported rates divide output tokens by total decode seconds. The
timed runs exclude capture of logits. Each task had identical output bytes
on all its repeats. The separate full C++, Python, 32-token C++ and
long-context checks matched the reference FP32 digests.

| Task | Runs | Output tokens | Prefill s | Decode s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| C++20 order book | 2 | 3,180 | 119.9 | 2,093.568 | 1.51894 |
| Python page ranges | 2 | 1,672 | 110.3 | 1,063.745 | 1.57181 |
| Combined | 4 | 4,852 | 230.2 | 3,157.313 | 1.53675 |

Use the `normal` and `python` rows for the table. The usual 20 GiB dense
budget gave 58 shared layers and 48 attention layers on CUDA. The separate
`matched` series capped the dense budget at 17.3697 GiB so that 48 shared
layers fit, as in the earlier short comparison. Three C++ runs of 320
tokens reached 1.50403 tok/s. Mean prefill took 60.9 seconds. The
3,537-token C++ diagnostic with 64 generated tokens and FP32 capture
took 217.978 seconds for prefill plus decode.

## Full 82,432-expert layout

The full layout is an optional replacement for the **routed** copies on the
first three SSDs. It keeps all 188 original split safetensors on the fourth
drive. The engine reads the checkpoint metadata, dense weights and other
non-routed tensors there. The primary folder supplies the tokenizer, config,
dense cache and session directory. The r34 CPU kernel reads tile16 directly.
During prefill the CUDA copy stream restores the original packed nibbles
and scales on the GPU before the existing expert kernels run. No pruning
or additional quantization is used. Resident tiles can stay in RAM between
turns in this mode.

Use the tested Kimi K3.1 Pro split checkpoint with 92 MoE layers and
896 experts per layer. The Windows ZIP includes the converter and verifier.
The ZIP contains no model weights. On the test host the four roots are E, F,
C and D in this order. The initial weights are 1.2/1.2/1.1/0.5. The full
reader requires four different SSD volumes, one sequence, no spare pool
and the matching CUDA DLL. A full pack needs 1,446,456,066,048 bytes
for 82,432 records of 17,547,264 bytes plus a 1,978,416-byte index **on
each drive**. Only use the following commands with the corresponding
original checkpoint and a fresh destination on D.

1. Run `python -B tools\k34_full.py pack` in the extracted ZIP. It writes
   `r35-full-tile16` on the last drive. Every record must round-trip exactly.
   If a verified full bank is already present, skip this command.
2. Place the same `hot.bin` and `hot.idx` in `r35-full-tile16` at each
   of the other three roots. Preserve the checkpoint on D. The tool does
   not delete original files. Keep separate backups of mixed shards before
   any cleanup. These shards also hold attention and shared-expert tensors.
3. Run `python -B tools\k34_full.py verify`. This hashes all four payloads
   and compares every restored record to the original tensors. Allow time
   for several terabytes of reads. The test machine passed both checks.
4. Use `START-KIMI-K31-PRO.cmd` with the converted layout. The launcher
   detects the full bank when the primary native MoE shard is absent and
   disables filling missing mirror files. For intact native mirrors, pass
   `-TileFull 69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7`
   to select the full set explicitly. Never mix the full and partial flags.
5. Check `[K34-INDEX]` for `records=82432 staged=0` and `[K34-LAYOUT]`
   for `native=0`. Each newly loaded expert is checked by CRC32C on its
   first assembled read. Run `python -B tools\k34_full.py cpp --mode r34`
   for a new 320-token test, or add `--limit 2048` for the full answer.
   For Python, run `python -B tools\k34_full.py py --mode r34`.
   Add `--dense-gb 17.3697` to reproduce the short comparison cap.
   Use `--check-logits` for a separate FP32 check. Logs and JSON go to
   `bench-full` in the extracted directory.

The complete index SHA-256 is
`69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7`.
The complete data SHA-256 is
`f89870072ae3f88e5d9ea39a046aabbb9e001cad01d718e99fba9d97ce3dfdd0`.
The compiled reader rejects an unrecognized index. Do not run the legacy
copy or download utilities against a converted primary folder.

## Effect of free space

The same original r34 executable ran twice before and twice after removing
only the unused 6,993-record extension from the first three drives.
Every run used the same C++ prompt, 320 output tokens, 48 CUDA attention
layers, 48 shared experts and 910 large-page slots. These runs precede the
full migration. [Raw runs](r34-free-space.csv) and
[unbuffered read measurements](r34-disk-reads.csv) are included.

| Metric | Nearly full | More free space |
|---|---:|---:|
| Free GB on E and F | 39.4 / 45.1 | 162.1 / 167.8 |
| C++ decode, tok/s | 1.47927 | 1.51635 |
| Exposed read wait, ms/token | 6.30 | 4.01 |
| CPU routed work, ms/token | 491.64 | 484.81 |
| CPU weight bytes per wave second, GB/s | 39.46 | 40.14 |
| F read alone, median GB/s | 8.61 | 11.37 |
| F with all four reading, median GB/s | 10.17 | 10.74 |

The disk test uses the same unchanged shard 94, five rounds, four readers
per volume, 512 random 4 MiB reads and no OS file cache. F varied even
within a round series. E was stable near 12.5 GB/s. After conversion F
measured 8.85 GB/s alone and 11.48 GB/s with all four reading. The SSD
measurements alone cannot identify the cause of the earlier slowdown.

Freeing space coincided with +2.51% decode throughput. Explicit waits
accounted for 1.47 of 10.58 seconds saved across 640 tokens. CPU wave
time also changed and adaptive drafts chose different blocks. The tests
ran in time order and the first prompt incurred a large-page allocation
outlier. Do not interpret aggregate allocator time across workers as
elapsed time. The weight traffic estimate uses model bytes and CPU wave
time. No physical DRAM counters were collected.

## Earlier partial-layout study

The original four-profile [screening results](r34-partial-coding.csv),
[paired runs](r34-partial-pairs.csv) and [all 27 checks](r34-partial-results.csv)
are from the earlier partial layout. The 4,096-record tile16 profile with
kernel I reached 1.57896 C++ and 1.63530 Python tok/s, 1.59793 combined.
The native control reached 1.55022 and 1.63725, 1.57914 combined. The
alternative tile16K produced matching text but a different Python FP32
hash and was excluded. The original matrix and copy commands below
require four complete native mirrors.

## Sync the tested partial tile16 files

The selected profile uses kernel I. Both tile profiles use the same two
files and require all 188 original shards on **each** drive. The extra
4,096 experts cover only part of decode. Prefill uses the original tensors.

Stop Kimi and run `SYNC-R34-TILE16.cmd --dry-run` for a read-only SHA256
comparison or `SYNC-R34-TILE16.cmd` to synchronize. The source is
`D:\AI\Models\Kimi-K3.1-Pro\r34-tile16`. Its index must match the measured
root `906f9783af13f39a449c5d6ffe1c808599e59e47eb1f0497a2d79019f966211b`.
The script checks the source data digest and all target paths before
making changes. It deletes obsolete copies of `hot.bin` or `hot.idx`
individually before copying to E, F and C, then verifies each new file
before renaming it. Matching files are skipped. D stays read-only.
Rerun the same command after an interruption. Keep 4 GiB free after the copy.
For a different tile set, the original `COPY-R34.cmd` only fills missing files.

## Run the full comparison

Use an isolated r34 directory. Leave the existing model, draft, dense cache and installed launcher in place. Stop the model server before the benchmark. No weights are included in the ZIP.

1. With the prepared `D:\AI\Models\Kimi-K3.1-Pro\r34-tile16` folder, run `COPY-R34.cmd` once. It copies only `hot.bin` and `hot.idx` to the same subfolder under `E:\AI\Kimi-K3.1-Pro`, `F:\AI\Kimi-K3.1-Pro` and `C:\AI\Kimi-K3.1-Pro`. Allow 71,873,593,344 bytes plus the index and 4 GiB headroom on each target. Existing matching files are skipped. Conflicting files stop the copy. `--dry-run` checks sizes and space only.
2. Run `RUN-R34-TESTS.cmd`. Preflight checks each index and size, reconstructs all records against E: and hashes every data file before starting the timer. Allow several minutes for this. The default matrix has 8 primary jobs, 8 more paired jobs, 2 long C++ controls and 2 finalist FP32 runs. A failed candidate can add runs. Without the extra weights, use `RUN-R34-TESTS.cmd --profiles stock nativeK` for the native comparison alone.
3. `RESUME-R34.cmd` resumes the latest full speed run. Add `--verify-only` to recheck saved records and plan without loading the model. `--dry-run` checks the schedule and mirror metadata only. Diagnostic `--smoke --check-logits` jobs use 32 generated tokens per task.
4. Look under `bench-r34\*-speed`. Read `progress.log`, `summary.log`, `layout.csv`, `pairs.csv`, `context.csv` and `recommendation.txt`. A successful selection also writes `recommendation.ps1`. No settings are applied automatically. Use the r34 launcher with the recommendation, including `-NoFill`.

| Profile | Native kernel | On a selected decode miss |
| --- | --- | --- |
| stock | I | Original safetensors |
| nativeK | K | Original safetensors |
| tile16 | I | 16-output tile |
| tile16K | K | 16-output tile |

All four use the local r33 chain48 profile, DSA mirror 2, route 0, cap 512 MiB and initial E/F/C/D weights 1.2/1.2/1.1/0.5. Large pages are requested before CUDA staging on all four profiles. After an allocation failure a fresh run starts a **separate** session with ordinary pages across all profiles. An interrupted resume preserves its original policy. Use `RUN-R34-TESTS.cmd --ordinary-pages` for a new session explicitly. Original r33 used the reverse allocation order, so compare against the control in the same session.

C++ throughput ranks first. Python breaks ties. The fastest eligible challenger must win a majority of paired C++ runs, improve C++ aggregate decode and combined prompt plus decode time, and stay within the existing 5% long-input throughput guard. Both answers and full finalist FP32 digests must match. These tasks also provided the hot list. Gains on unrelated prompts may differ. The timed jobs use a clean history. Production history pins can keep more native entries in RAM.

## Why this layout

- [llama.cpp x86 MXFP4 repacking](https://github.com/ggml-org/llama.cpp/commit/d903f30e25f3024c37d1eedd4b46ed0f5b13ff88) groups eight outputs and their exponents. [ik_llama.cpp R8](https://github.com/ikawrakow/ik_llama.cpp/commit/5ae7ce99543c629b1c9a5ea9854693c6e361846c) reuses activation words across output lanes. r34 tests those principles with its own transposed integer dots. It retains all eight original accumulators and the exact reduction tree.
- [WEX4](https://github.com/JustVugg/colibri/issues/2860) motivates fixed aligned records and index verification. The [fork's test request](https://github.com/KairaCode/colibri/issues/1) describes different models and hardware. Here the six tensors are already contiguous. r34 uses its own partial K34T16V1 file and makes no WEX4 compatibility claim. WNR3 decompression would add work on the CPU or GPU before the native compute path. Revisit only if disk stalls dominate.
- [vLLM Zen](https://github.com/vllm-project/vllm/commit/7e8f6e57bac5df2e1e24c1e471c76a024753f53d), [vLLM CPU MoE](https://github.com/vllm-project/vllm/blob/main/csrc/cpu/sgl-kernels/moe.cpp) and [KTransformers AMX](https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/operators/amx/fp4-moe.hpp) have useful packing and dispatch examples. Their backend or arithmetic requirements do not provide this host's exact MXFP4 × int8 path. No external binaries or model conversions are required.

The 4,096 most visited experts from both r33 verification traces represent 25.14% of visits. The remaining experts and all prompt computations still use the original weights. A native cache hit stays native. Tiled entries are retired before the next prompt so a GPU feeder never interprets them as original tensors. `layout_pct` measures actual tiled visits, including cache hits. `layout_checked` includes speculative reads. Each record keeps exactly 17,547,264 bytes. Gate and up tiles alternate, followed by down tiles. Each tile has a packed code plane and a contiguous scale plane. The engine validates all four index hashes, record mappings and sizes and checks each assembled record on first read. Keep these files paired with the original checkpoint.

## Local measurements

[Wave timings](waves.csv) use 16 CPU threads and 256 real experts, 16 per wave. Each variant reads a separate 281 MB allocation. Native addresses rotate and run order changes. The test compares reconstructed bytes and complete wave outputs. The table gives median milliseconds per wave. Lower is faster.

| Layout or kernel | 1 row | 2 rows | Mixed | 1–8 rows |
| --- | ---: | ---: | ---: | ---: |
| I | 4.441 | 4.460 | 4.517 | 4.991 |
| J | 4.396 | 4.474 | 4.526 | 5.417 |
| K | 4.373 | 4.408 | 4.476 | 4.945 |
| 4 | 4.298 | 4.648 | 5.060 | 9.623 |
| 8 | 4.156 | 4.262 | 4.560 | 6.049 |
| 16 | 4.247 | 4.247 | 4.307 | 4.770 |

CSV widths 0, −1 and −2 denote I, J and K. Batch 3 mixes eleven singles, three doubles, one triple and one five-row expert. Batch 0 cycles 1–8. Variant J extends paired outputs to 3–8 inputs and is available for diagnostics. K moves the signed correction outside the output loop for one or two inputs. The 16-row layout costs 14.944 ms to pack a wave, roughly 72 mixed-wave uses to amortize in this test. Store it separately instead of transforming on every cache miss.

[Unbuffered D-drive reads](reads.csv) compare the same 256 expert IDs over four passes with four workers, alternating layout order. Median useful payload rates were 6.522 and 6.567 GB/s. A separate [short correctness test](smoke.csv) used the original four mirrors and a single staged D-drive tile file. Text and all 467 FP32 rows per profile matched. The test also recovered the same 20 tokens after switching conversations and restarting. Staged runs cannot enter the speed ranking. End-to-end gains need the full four-drive test.

## Reproduce the experiments

In the extracted folder, use original absolute paths and fresh output locations. The converter reads the original model and two complete r33 cache traces. It refuses to overwrite an existing output directory.

```powershell
$env:OMP_NUM_THREADS = '16'
$env:K3_CPU_PIN = '1'
python -B tools\k34_sample.py $model $sample .\test_k31_decode.exe $csv
python -B tools\k34_pack.py $model $newFolder .\test_k31_decode.exe $cppTrace $pyTrace
python -B tools\k34_reads.py $mirror $newCsv
```

The sample is a separate 4.49 GB diagnostic file. Only the two files in `r34-tile16` belong on the four mirrors. For a complete pack use the full-layout instructions above.
