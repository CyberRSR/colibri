# Kimi K3.1 Pro r36 on Windows and RTX 4090

## r36.1 launcher update

**r36.1 enables Windows BypassIO by default for full tile16 banks.**
In [two paired C++ runs](bypass.csv)
on E/F/C, generation rose **1.20%** with identical output and expert routes.
The fastest run reached **1.62007 tok/s**.

| 320 output tokens per run | Off | On |
|---|---:|---:|
| Pair 1, tok/s | 1.59433 | 1.60140 |
| Pair 2, tok/s | 1.58873 | 1.62007 |
| Combined, tok/s | 1.59153 | 1.61068 |
| Total prefill + decode, seconds | 517.430 | 512.947 |

Only BypassIO changed. These short tests used the r36 executable.
The longer r36 measurements below used BypassIO off.
Use `START-KIMI-K31-PRO.cmd -TileBypass 0` to restore that setting.

Order was off/on/on/off with PrefetchTop 2, mask 239, 48 attention
layers and 58 shared experts on CUDA. All three handles returned flags 8.
Total prefill plus decode fell 0.87%. The speed runs checked output bytes
and routes only. Long-answer and Python gains remain unmeasured.

~~~powershell
python -B tools\bench_kimi_k31_r36.py bypass-pairs --phase screen --repeat 2 --profiles normal:2:239:128:efc bypass:2:239:128:efc:bpio
~~~

## Release settings and the fourth drive

Use the existing full banks. The launcher defaults to `-TileDrives 3`,
`-PrefetchTop 2`, `-TileMask 239`, `-DraftCurve 1` and 128-row CPU
blocks. Read routed experts on E/F/C with initial weights 1.2/1.2/1.1.
The last model root on D still supplies all 188 original checkpoint
files for metadata and non-routed weights. Keep it connected. To
restore the four-bank profile pass `-TileDrives 4` to the same CMD.

[Disk comparison](ssd.csv) on the final r36 executable with 4 readers
per active drive, unchanged output bytes and matched routing.

| Task | Tokens per layout | E/F/C/D tok/s | E/F/C tok/s | Rate gain |
|---|---:|---:|---:|---:|
| C++ prefix, four pairs | 1,280 | 1.61945 | 1.63887 | +1.20% |
| C++ full, one pair | 1,590 | 1.64878 | 1.66615 | +1.05% |
| Python full, one pair | 836 | 1.70851 | 1.73493 | +1.55% |
| Both full answers | 2,426 | 1.66889 | 1.68923 | +1.22% |

Two short pairs used each order. Each layout won two pairs. The short
runs held 48 shared experts on CUDA at 17.3697 GiB. Both long pairs
used the normal 20 GiB cap and 58 shared experts, with three disks
first each time. This is a small observed improvement on one host.
Long decode plus prefill took 1,546.560 s on three drives and 1,567.364 s
on four. Wait for reads increased from 1.915 to 3.313 ms/token, but
CPU expert work fell from 455.62 to 451.26 ms/token. Total bytes per
token were essentially unchanged. The two comparisons here and below
come from different sessions. Their relative gains cannot be added.

One four-drive C++ run had the correct answer but 421 draft steps
instead of 420. The row with `included=0` preserves this result.
A repeat using the same settings matched the route. The cause of the
extra step is unknown. The [three-drive quality checks](ssd-quality.csv)
verified the final executable on C++, Python and the long C++ prompt.
All 6,428 FP32 rows matched the same references as the four-drive tests.

## Long coding runs on the same four drives

The [eight timed runs](speed.csv) used the published r35 host and the r36
tuning executable before the drive selector, with identical CUDA libraries.
Both read the same 82,432
losslessly packed experts. Each started twice per task with empty usage
history. The order reversed on the second pass. These measurements use a
Ryzen 9 7950X3D, 192 GiB DDR5 and a GeForce RTX 4090 under Windows 11.
All eight runs placed 48 attention layers and 58 shared experts on CUDA.
Each used all 910 large-page slots with no chain fallback.

| Task | Tokens per build | r35 decode s | r36 decode s | r35 tok/s | r36 tok/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| C++20 order book | 3,180 | 2,010.889 | 1,920.775 | 1.58139 | 1.65558 | +4.69% |
| Python page ranges | 1,672 | 1,009.961 | 983.550 | 1.65551 | 1.69996 | +2.69% |
| Combined | 4,852 | 3,020.850 | 2,904.325 | 1.60617 | 1.67061 | +4.01% |

The rates divide total output tokens by total decode seconds. r36 won
both C++ pairs and both Python pairs, with only 2.119 seconds between
the builds on the second Python pass. Prefill rose from 219.3 to 220.5 s
in total. Prefill plus decode fell from 3,240.150 to 3,124.825 s. Total
process time fell from 3,324.033 to 3,210.447 s. The r35 baseline here
ran faster than in the previous release study. Compare builds within
this session. The gain on a different application can vary.

### What changed

On the full Windows layout the launcher now predicts two expert candidates
per row, down from eight. The target still routes to all 16 selected
experts. An incorrect prediction only changes when the disk read starts.
DSpark uses the same fixed cost curve, 0.70 threshold and seven-draft
limit. The two versions took the same 1,170 steps across the four timed
answers and agreed on both prefill and decode routing fingerprints.

The CPU selects between the original r34 tile16 dot products and the r35
bias kernel independently for each expert's actual input row count. The
eight bits of `TileMask` run from one row at bit 0 to eight at bit 7.
Mask 239 selects bias for 1–4 and 6–8 rows and the original kernel for
5 rows. Both projections use the same choice. The block size stays at
128 output rows. No weights, quantization or sampling rules changed.

| Combined decode metric | r35 | r36 |
|---|---:|---:|
| SSD reads per output token | 12.925 GB | 11.023 GB |
| Total SSD reads | 62.71 TB | 53.49 TB |
| Unused predicted reads | 6,432.55 GB | 485.60 GB |
| CPU expert work per token | 479.78 ms | 455.83 ms |
| Uncovered read wait per token | 0.388 ms | 1.692 ms |
| Model weight bytes per CPU wave second | 39.91 GB/s | 42.01 GB/s |

The total decode read volume fell 14.71% and wasted prefetch bytes fell
92.45%. Even with higher direct wait, less time went into CPU expert work.
Concurrent disk traffic competes with CPU memory traffic. The model-byte
rate above is a derived metric. Hardware DRAM counters were unavailable.
The paired runs measure the combined effect of the new settings.

### Correctness

All timed answers agreed byte for byte with their task references.
[Separate FP32 runs](quality.csv) verified the C++ and Python answers
and a 3,537-token C++ input with 64 generated tokens. All 6,428 logit
rows across those checks matched the reference hashes. They also agreed
with the r35 outputs, routes, draft counts and steps. Recording logits
is excluded from the speed table. These checks cover the sampled tasks.

## Tuning evidence

- [Fixed input counts](calibrate.csv) use 12 groups sampled from the two
  r35 route traces. The same ordered expert list is tested with 1–8 rows.
  The replay rotates the timing order and sums per-group medians of five
  repeats. It uses actual weights and seeded synthetic activations. It
  checks the complete outputs against native I before accepting a result.
  The original kernel is selected where bias takes over 0.5% longer.
- [Held-out mixed groups](mixed.csv) use 48 different step/layer pairs
  and their recorded row counts. Mask 239 at 128 rows took 599.856 ms
  against 607.512 ms for bias on every row (+1.28% throughput). A mask
  of 1 took 600.773 ms. These timings exclude file loading, CUDA and
  draft generation. Replay used the pre-release test harness before the
  optional Windows I/O flag was added.
- [Prefetch selection](screen-final.csv) tests zero through four candidates
  on the 320-token C++ prefix. One and two candidates were within 0.025 s.
  [Two paired passes](matched.csv) compare both with r35 and optional
  BypassIO. All these runs used a 17.3697 GiB dense budget, 48 attention
  layers and 48 shared experts on CUDA. The chosen profile reached 1.63254
  tok/s vs 1.56784 on r35. One candidate with BypassIO reached 1.63538
  tok/s (+0.17% vs two candidates), but prefill plus decode took 509.446
  vs 508.426 s. The selection rule required a 1% improvement over the best
  ordinary profile and two paired wins to enable optional BypassIO. Only
  the two-candidate profile advanced to the long r36 runs.

## Did an AVX change slow down r35?

The [disassembly comparison](instructions.csv) covers the original
partial-layout binaries, both published full-bank hosts and the r36
release host. All were built for Zen 4. GNU objdump in Intel syntax
showed identical normalized instructions for `k31_block`, `k31_gate_up`
and `k34_block` across those builds. Normalization removes addresses
and RIP-relative constant offsets. The 1,330-instruction `k34_block`
contains 48 VPERMB and 144 ZMM VPDPBUSD instructions. These are static
counts across code paths. The separate `k35_block` reuses integer
corrections and still uses AVX-512. The old stock profile never selected it.

[Eight layout checks](avx-layout.csv) alternated the original r34 and
r35 test binaries in ABBA/BAAB order. Each read the same 96 native
experts in six waves using 16 pinned cores, the stock kernel and seeded
inputs. Each checked the tiled outputs byte for byte. Batch 3 is a mix
of 11 singles, three doubles and a three-row and five-row expert.
On that mix, the median of the four per-run tile16 medians was 4.415 ms
for r34 and 4.130 ms for r35. Timing varied within each build. This test
did not reproduce a slower r35 stock kernel. It cannot establish the exact
cause of the historical throughput change or exclude effects elsewhere.

## RAM, CCDs and storage

[Concurrent read samples](memory.csv) used the 512 MiB CPU read test, one
compute worker per physical core. Sixteen workers on the SMT siblings read
random 4 MiB blocks from the four expert files with Windows buffering off.
The process measured completed disk reads over each five-test interval,
including RAM allocation and process startup. Each CPU sample is the median
of nine timed scans. The table shows medians across four passes. This
synthetic workload estimates contention, with different read rates between
tests. It cannot establish the exact cause of a slowdown in a past session.

| RAM allocation | SSD target | Observed SSD GB/s | CPU read GB/s |
|---|---|---:|---:|
| Ordinary | Off | 0 | 73.18 |
| Ordinary | 18 GB/s | 17.63 | 55.33 |
| Ordinary | Unlimited | 26.76 | 52.77 |
| Large pages | Off | 0 | 73.21 |
| Large pages | 18 GB/s | 15.97 | 59.31 |
| Large pages | Unlimited | 18.64 | 58.29 |

Windows reported one NUMA node with two L3 groups. The compute and reader
masks were 0x55555555 and 0xaaaaaaaa respectively. The average first-CCD
share of sampled r36 work was 48.30%. Both sets of compute cores had a
median Windows busy reading of 100% in every long run. [Clock samples](clocks.csv)
group the eight compute threads on each CCD roughly every ten seconds,
excluding the first and last ten seconds of decode. Windows reported a
constant 4,201 MHz. Its performance counter varied, so these data do not
establish actual per-core boost clocks or thermal throttling.

### Data path

For the full tile16 bank, [the Windows reader](../../../c/k34_sidecar.h)
already requests [unbuffered I/O](https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering).
Each aligned piece goes directly into its final CPU expert-cache slot in RAM.
GPU prompt work uses host-to-device copies. CPU decode needs the routed
weights in host memory. Avoiding the Windows file cache still leaves RAM
traffic from incoming data and later CPU reads.

The optional [Windows BypassIO](https://learn.microsoft.com/en-us/windows-hardware/drivers/ifs/bypassio)
request applies only to the four open bank handles. In the logs,
`bypass_drives` records accepted requests in E/F/C/D order. `bypass_flags`
holds the Windows flags. `bypass_storage` indicates compatible storage with
no pause flags at open. The test machine returned `1111`, `8/8/8/1` and
`1110` respectively. The volume driver reported a dynamic volume on D.
BypassIO can reduce CPU overhead. It does not create an NVMe-to-VRAM path.
[NVIDIA GPUDirect Storage](https://developer.nvidia.com/gpudirect-storage/)
does not support Windows. The documented [DirectStorage data flow](https://github.com/microsoft/DirectStorage/blob/main/Docs/DeveloperGuidance.md#uncompressed-data-flow)
uses staging buffers for uncompressed data.

## Reproduction

Use an isolated r36 Windows ZIP with the [existing full banks](../kimi-k31-coding-r34/README.md).
Keep the 188 native split files on D. Stop the model server before running.
The benchmark resumes a matching folder after rechecking completed jobs.
Change the folder name when changing the plan. Add `--verify-only` to
check saved evidence. Use `--dry-run` to inspect settings without inference.
Logs, individual JSON records, `results.csv` and `summary.log` are local.

```powershell
python -B tools\bench_kimi_k31_r36.py screen --dense-gb 17.3697 --profiles off:0:239:128 m2:2:239:128 m4:4:239:128 m3:3:239:128 m1:1:239:128
python -B tools\bench_kimi_k31_r36.py matched --dense-gb 17.3697 --repeat 2 --baseline-exe ..\r35\kimi_k3.exe --profiles r35:8:bias:128 p2:2:239:128 p1:1:239:128 p1b:1:239:128:bpio
python -B tools\bench_kimi_k31_r36.py quality --phase quality --profiles r36:2:239:128
python -B tools\bench_kimi_k31_r36.py speed --phase speed --repeat 2 --baseline-exe ..\r35\kimi_k3.exe --profiles r35:8:bias:128 r36:2:239:128
python -B tools\bench_kimi_k31_r36.py disks --phase speed --profiles three:2:239:128:efc four:2:239:128
python -B tools\bench_kimi_k31_r36.py quality-three --phase quality --profiles three:2:239:128:efc
python -B tools\k36_memory.py memory.csv
```

The suffix `:efc` selects three banks. Omit it for four. The r36 ZIP
includes the drive selector, so repeating the earlier tuning commands
will use the newer host. Place the extracted r35 package at the example path or adjust
`--baseline-exe`. Omitting that flag compares settings within the same
executable. Use `python -B tools\k36_replay.py <trace-folder> <new-folder>`
with the two saved `quality-0-cpp-bias8` and `quality-0-py-bias8` r35 JSON
records and their matching `.routes` files. The archive excludes weights,
traces, FP32 dumps and generated programs.
