# Kimi K3.1 Pro r38 on Windows

## Full coding results, 30–31 December 2026

**The compact bank with cached VNNI corrections and draft curve 5 reached
1.80590 tokens/s, up 5.86% over r37.** Both complete tasks improved. The
time from prefill through the last token fell by 212.676 seconds over
four answers. Use [the setup guide](../../kimi_k31_4090.md#r38-compact-tile16)
to prepare the bank and run the test suite.

| Two runs per task | r37 | r38 curve 5 | r38 curve 5 + bias cache |
|---|---:|---:|---:|
| C++20 order book, 3,180 tokens, tok/s | 1.67640 | 1.77578 | **1.78362** |
| Python page ranges, 1,672 tokens, tok/s | 1.76503 | 1.83310 | **1.84986** |
| All 4,852 tokens, tok/s | 1.70592 | 1.79512 | **1.80590** |
| Decode, s | 2,844.220 | 2,702.881 | 2,686.744 |
| Prefill + decode, s | 3,089.120 | 2,893.181 | 2,876.444 |
| Mean first token from launch, s | 79.141 | 62.932 | 62.833 |
| CPU expert work, ms/token | 441.55 | 419.49 | 417.85 |
| Exposed SSD waits, ms/token | 5.314 | 1.579 | 1.834 |
| SSD reads during decode, GB/token | 10.220 | 9.608 | 9.611 |

[All twelve timed runs](long.csv) started fresh processes. Each answer
ran to EOS at temperature zero. The token rate is total output tokens
divided by total decode seconds. In the release profile C++ improved by
6.40% and Python by 4.81%. Individual release runs ranged from 1.77630 to
1.79099 on C++ and 1.83325 to 1.86678 on Python. The 0.60% combined lead
over the other r38 candidate is small. The faster candidate varied by run.

The control used the r37 engine and full r35 bank on the same three SSDs
before migration. We ran C++, Python, Python, C++ for each profile and
reversed the order of the two compact profiles on repeat. Disk space
precluded interleaving r37 and r38. The machine also restarted between
the two series. The first r37 C++ run had a particularly slow prefill
(77.7 s). Interpret the startup and prefill differences with care. Even the
faster r37 runs (1.71001 C++, 1.77652 Python) were slower than both
repeats of either compact profile. Two repeats on one PC give limited
evidence for other prompts and machines.

## What changed

* The new tile16 format stores the original MXFP4 nibbles and losslessly
  encodes the E8M0 scale of each group. Of 82,432 experts, 70,822 use
  2-bit offsets and 11,610 use 4-bit offsets. Entries are 4 KiB aligned.
  The CPU expands scale bytes in the inner loop. CUDA consumes the shorter
  transfer and restores the original representation for prefill.
* The payload fell from 1,446,456,066,048 to 1,385,637,765,120 bytes per
  copy. The starting RAM budget held 99 slots per layer instead of 95.
  The 16 GiB large-page pool fits 1,024 small slots. Wider records use
  ordinary host storage. Full timed runs read 46.633 TB from SSD during
  decode, down from 49.585 TB. Routed expert weight bytes counted at the
  CPU fell from 92.905 to 88.933 TB. These counters measure logical work.
  They do not measure traffic at the DDR5 memory controller.
* Draft curve 5 starts with a smoothed table, adjusts for context and
  recent misses, and bounds the correction from measured verification
  costs within each reply. The number of target steps fell from 1,170
  to 1,130. Unverified suffixes never enter the accepted sequence.
  [Depth probes](depths.csv) exercised zero to seven proposals on a
  separate C++ prompt. The benchmark also supports fixed curves, a
  bounded suffix search and an opt-in Windows power throttling override.
  Suffix search and the power override stay off.
* On the [320-token C++ screen](screen.csv) the compact format with the
  r37 draft policy reached 1.71979 tok/s (+0.84%). Curve 5 reached
  1.76176 (+3.30%) and the bias cache option reached 1.76775 (+3.65%).
  This screen includes the host allocation change as well as packing.
  The two r37 initial SSD splits measured 1.70543 and 1.70535 tok/s.
* [CPU replay](replay.csv) used real weights, fixed expert groups from
  coding traces and synthetic inputs. Across mixed groups, uniform 4-bit
  scales gained 3.16%, mixed 2/4-bit scales gained 5.41% and adding the
  bias cache gained 6.92% over the r37 kernel. The isolated eight-row
  case lost 5.77% with cached bias. Each of the 1,200 mixed and 2,000
  fixed-size comparisons checked the output against the native I kernel.
  This test isolates compute and excludes SSD and GPU time.

## Test configuration

Ryzen 9 7950X3D, 192 GiB DDR5, RTX 4090, Windows, 16 compute threads,
four readers per SSD, E/F/C split weights `1.1;1.1;1.0`, adaptive reads,
no read-ahead pool, 180 GB RAM cap, two prefetch candidates, mask 239,
fast flags 37 and cache policy 2. D supplied checkpoint metadata and
non-routed weights. Each of the three active drives accepted BypassIO
with flags 8. Each eligible run granted the additional 384 MiB of VRAM,
used 48 CUDA chain layers and overlapped 63 shared layers with CPU work
at each step. The loader still checks memory availability on every launch.

The release profile in `tools/start_kimi_k31_pro_4090.ps1` uses
`-ScaleBias 1 -ScaleFixedCache 0 -DraftCurve 5 -DraftP 0.70 -DraftLookup 0
-TileBypass 1 -NoEco 0` with the compact bank. `RUN-R38-TESTS.cmd` writes
resumable comparisons and a recommended argument list. In the CSVs
`legacy` is the r37 control, `compact` uses the old draft policy,
`compact-c5` adds curve 5 and `compact-bias-c5` is the release profile.

## Quality checks

All timed answers matched the reference bytes. During a separate
[quality pass](quality.csv) the old draft policy on compact weights
and the selected profile each matched all **6,428 FP32 rows** from the
[saved r37 reference](../kimi-k31-coding-r37/long-quality.csv) byte for
byte. That covers C++, Python and a 3,537-token C++ prompt plus 64
new tokens. The latter grew KV capacity from 3,538 to 7,076 positions
and borrowed 13 slots from the expert cache.

The unchanged draft policy matched the r37 speculative block routes.
Curve 5 can change rejected drafts and block sizes. The two r38 policies
matched on the route digest for accepted positions, including expert
IDs and weight bits. A [separate C++20 bounded queue task](holdout.csv)
matched the original r37 output and all 458 FP32 rows. These tests
cover specific greedy generations and cannot guarantee identical
sampling for arbitrary requests.

The native CPU and CUDA tests compared 258,048 outputs across 18
small-batch variants and 8,630,272 outputs for groups of 9 to 1,100
rows. All matched. The integration tests also cover session restoration,
cache loans and the Kimi CLI's prompt length guard.

## Stability

Windows reported a MEMORY_MANAGEMENT stop (0x1A, subtype 0x61948)
during an earlier Python run with 64 GiB of CUDA-pinned expert cache.
[Microsoft's bug check reference](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/bug-check-0x1a--memory-management)
describes an I/O space reference accounting error. The crash dump was
unavailable for analysis. The responsible component remains unknown.
The release disables CUDA pinning of compact expert cache slots in the
executable and requests zero pinned GiB in the launcher. All compact
model measurements above used the new host allocation policy. We
excluded the earlier pinned runs. This change limits exposure to a
suspected interaction and cannot establish the cause of the stop.

One long-context quality attempt with the control draft policy used a
CPU fallback for eight DSA selections. Its FP32 digest matched, but the
test rejected that attempt. On retry the GPU handled all 1,608 selections.
The release profile handled all 1,704 selections on the GPU. All accepted
quality and timed runs reported zero chain fallbacks. The
first refusal's cause was not established.

## Weight verification

The packer checked each source CRC and restored every original record
byte for byte. Both complete banks on D and each of the three compact
copies were read back for SHA-256 verification. The converter publishes
the index only after the compact payload passes verification.

| Asset | SHA-256 |
|---|---|
| Original r35 index | `69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7` |
| r38 index | `e968e1b889b18ad6ecd3d584cf8fd3d07be24d5f4e3f538a5fa619532d25d9b8` |
| r38 payload | `a382681be1c9917415449a0c50ad6a3a60eddbd42ae3018113483c6a657802f4` |
| r37 control EXE | `898091fa84853ed0da31d09b9dad6af3b5804bbbd1c4c98ec5e1988428443209` |
| r38 EXE | `5a7525dfd02bce41f950f607976b3fc853137c123d321635a1d9c5d1017a12a6` |
| r38 K3 CUDA DLL | `0737a2502cfc2c37daffe5acd69052d3af80bc441f484a55c5aca66db4e882c3` |
