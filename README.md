<p align="center">
  <img src="assets/colibri-logo.svg" width="560" alt="colibrì: tiny engine, immense model">
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><img src="https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb" alt="Website"></a>
  <a href="https://github.com/CyberRSR/colibri/releases"><img src="https://img.shields.io/github/v/release/CyberRSR/colibri?color=2ea043" alt="Latest release"></a>
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><b>Website</b></a> ·
  <a href="https://discord.gg/RXV83nSZdk"><b>Discord</b></a> ·
  English · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

## Kimi K3.1 Pro full, on one RTX 4090

**[Download r40 for Windows](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r40)**
· [r39 release](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r39)
· [r38 release](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r38)
· [r37 release](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r37)
· [r36.1 release](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r36.1)
· [Timed runs and hashes](docs/experiments/kimi-k31-coding-r40/README.md)
· [Setup and tuning](docs/kimi_k31_4090.md)

### Latest Kimi K3.1 speed results

**r40 returned the first token 4.58 seconds sooner** on a 3,537-token C++
input. In [four consecutive pairs](docs/experiments/kimi-k31-coding-r40/long.csv)
with 64 output tokens, the complete request took 146.92 s instead of
151.24 s on average, **2.86% less time**. All four pairs improved.

| Same 7950X3D, 192 GiB DDR5 and RTX 4090 | r39 | r40 | Change |
|---|---:|---:|---:|
| 3,537 tokens, prompt processing | 103.53 s | 99.53 s | −3.86% |
| 3,537 tokens, first token including startup | 117.99 s | 113.41 s | −3.88% |
| C++ and Python, mean prompt processing | 44.95 s | 41.04 s | −8.70% |
| C++ and Python, mean first token including startup | 59.36 s | 56.16 s | −5.39% |
| C++ and Python, mean complete request | 722.35 s | 719.00 s | −0.46% |
| Generation over 9,704 tokens per version | 1.84227 tok/s | 1.84258 tok/s | +0.017% |

The gain comes from processing the input. [Complete coding answers](docs/experiments/kimi-k31-coding-r40/speed.csv)
showed essentially unchanged generation speed. All [6,886 FP32 rows](docs/experiments/kimi-k31-coding-r40/quality.csv)
matched r39 byte for byte. The r38 compact banks, three SSD weights and
186 GB process budget stay in place. The [report](docs/experiments/kimi-k31-coding-r40/README.md)
includes the 320-token slowdown during generation and excluded control runs.

### r39 scheduling and expert cache

**r39 returned the first token 19.1 seconds sooner** on a 3,537-token
C++ input. In [two paired runs](docs/experiments/kimi-k31-coding-r39/long.csv)
mean prefill fell from 127.15 to 108.40 s. The GPU now takes ready experts
with the most input rows first. Existing r38 compact banks work unchanged.

| Complete answers, four runs each | Tokens per version | r38 tok/s | r39 tok/s | Change |
|---|---:|---:|---:|---:|
| C++20 order book | 6,360 | 1.75648 | 1.80175 | +2.58% |
| Python page ranges | 3,344 | 1.86605 | 1.88222 | +0.87% |
| **Combined** | **9,704** | **1.79276** | **1.82869** | **+2.00%** |

These are paired measurements on a 7950X3D, 192 GiB DDR5 and one RTX 4090.
The r39 profile used a 186 GB process budget versus 180 GB for r38.
SSD reads fell 5.32% during generation. All four C++ pairs and three of
four Python pairs improved. A short Python input took 0.62 s longer on
average to return its first token. [All 6,886 FP32 rows](docs/experiments/kimi-k31-coding-r39/quality.csv)
matched r38 byte for byte. See the [experiment report](docs/experiments/kimi-k31-coding-r39/README.md)
for settings, limits, controls and full timings.

### r38 compact bank results

**r38 reached 1.80590 tok/s across complete C++ and Python answers** on
a Ryzen 9 7950X3D, 192 GiB DDR5 and one RTX 4090. Compared with a fresh
r37 control, decode throughput rose **5.86%**. SSD reads during generation
fell from 10.220 to 9.611 GB per token. Prefill plus decode took 212.7
seconds less over four answers.

| Task | Tokens across two runs | r37 tok/s | r38 tok/s | Change |
|---|---:|---:|---:|---:|
| C++20 order book | 3,180 | 1.67640 | 1.78362 | +6.40% |
| Python page ranges | 1,672 | 1.76503 | 1.84986 | +4.81% |
| **Combined** | **4,852** | **1.70592** | **1.80590** | **+5.86%** |

Both versions used BypassIO on E/F/C and the same initial drive weights.
The [full report](docs/experiments/kimi-k31-coding-r38/README.md) includes
the individual runs, limitations and a Windows stop during
an earlier experiment. The release keeps compact cache slots outside CUDA
pinned memory. All 6,428 [FP32 rows](docs/experiments/kimi-k31-coding-r38/quality.csv)
matched r37 byte for byte. A separate C++ test matched all 458 rows.

The optional `r38-scale24` bank saves **60.82 GB per SSD** by packing the
scale bytes losslessly. Keep the 188 checkpoint files and original bank on D.
Follow the [conversion and launch guide](docs/kimi_k31_4090.md#r38-compact-tile16).
The launcher also supports existing r35 full banks. The numbers above
apply to the compact bank with `-ScaleBias 1 -DraftCurve 5`.

### Previous Kimi K3.1 results

**r37 reached 1.70135 tok/s on complete C++ and Python answers** on a
Ryzen 9 7950X3D, 192 GiB DDR5 and one RTX 4090. With Windows BypassIO
enabled on E/F/C, decode throughput rose **3.44%** over r36.1 and SSD
reads fell **7.28%**. Prefill plus decode took 52.69 seconds less across
the two answers.

| Task | Output tokens per profile | r36.1 BypassIO on | r37 default, on | r37 off |
|---|---:|---:|---:|---:|
| C++20 order book | 1,590 | 1.61130 | 1.66322 | 1.68992 |
| Python page ranges | 836 | 1.71229 | 1.77891 | 1.77412 |
| **Combined tok/s** | **2,426** | **1.64473** | **1.70135** | **1.71802** |

Each profile ran once per task. The fastest combined run had BypassIO
off (+0.98% over r37 on). Python was slightly faster with it on.
This small difference needs repeats. All six timed answers matched the
reference bytes and expert routes. The separate [FP32 checks](docs/experiments/kimi-k31-coding-r37/long-quality.csv)
matched all 6,428 rows across C++, Python and a longer C++ prompt.

In r37 use `START-KIMI-K31-PRO.cmd` for the default profile or
`START-KIMI-K31-PRO-NO-BYPASS.cmd` to try the fastest combined run.
Keep the full banks on E/F/C and the original checkpoint on D.
See the [r37 report and tests](docs/experiments/kimi-k31-coding-r37/README.md)
for the CPU kernels, cache policy and additional GPU memory.

**r36.1 enables Windows BypassIO by default for full tile16 banks.**
In [two paired C++ runs](docs/experiments/kimi-k31-coding-r36/bypass.csv)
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

**r36 defaults to three SSDs for routed experts.** The original checkpoint
stays on D. The [release build comparison](docs/experiments/kimi-k31-coding-r36/ssd.csv)
measured 1.66615 tok/s on C++ and 1.73493 tok/s on Python with E/F/C.
Across one full run of each task this was 1.22% faster than E/F/C/D.
Use `-TileDrives 4` to restore D for expert reads.

**On the same four SSDs, r36 read 14.71% fewer bytes during decode and
generated 4.01% more tokens per second than r35 bias8.** This earlier
comparison used the r36 tuning build before adding three-drive support.
Both builds ran twice per task with reversed order on pass two.
All runs used 48 attention layers and 58 shared experts on the RTX 4090.
The r35 baseline was measured again in this session.

| Coding task | Output tokens per build | r35 tok/s | r36 tok/s | Change |
|---|---:|---:|---:|---:|
| C++20 order book | 3,180 | 1.58139 | 1.65558 | +4.69% |
| Python page ranges | 1,672 | 1.65551 | 1.69996 | +2.69% |
| Combined decode | 4,852 | 1.60617 | 1.67061 | +4.01% |

Two predicted candidates per row reduced unused reads by 92.45%.
The target still evaluates all 16 routed experts. The launcher selects
the CPU kernel by row count. The same 82,432 packed experts work without
repacking. Prefill plus decode fell from 3,240.15 to 3,124.83 seconds.
Output bytes and [separate FP32 checks](docs/experiments/kimi-k31-coding-r36/ssd-quality.csv)
matched the references. See [measurements and test instructions](docs/experiments/kimi-k31-coding-r36/README.md).

### Earlier r35 vs r34 runs

See the [22 earlier runs](docs/experiments/kimi-k31-coding-r35/r35-full-comparison.csv).

**r35 bias8 reached 1.53185 tok/s on C++ and 1.57778 tok/s on Python.**
The two releases read the same 82,432 lossless tile16 experts across four
NVMe drives. Each completed two runs per task on a Ryzen 9 7950X3D,
192 GiB DDR5 and RTX 4090, with 48 attention layers and 58 shared experts
on CUDA. Run order reversed on the second pass.

| Coding task | Output tokens per build | r34 tok/s | r35 bias8 tok/s | Change |
|---|---:|---:|---:|---:|
| C++20 order book | 3,180 | 1.51894 | 1.53185 | +0.85% |
| Python page ranges | 1,672 | 1.57181 | 1.57778 | +0.38% |
| Combined decode | 4,852 | 1.53675 | 1.54737 | +0.69% |

r35 saved 21.68 seconds of decode across the four runs. Prefill plus decode
fell from 3,387.51 to 3,365.93 seconds. Corresponding output bytes matched
in every test. Separate FP32 checks matched the reference hashes on both
builds. See [measurements and reproduction steps](docs/experiments/kimi-k31-coding-r35/README.md).

The full layout needs 1.446 TB per drive. It reduced exposed SSD waits,
but prompt processing took longer than in the earlier short test. The
earlier partial r34 C++ run reached 1.57896 tok/s on a different build.
Read the [free-space measurements](docs/experiments/kimi-k31-coding-r34/README.md#effect-of-free-space)
and [conversion guide](docs/experiments/kimi-k31-coding-r34/README.md#full-82432-expert-layout)
before changing the layout.

### r33.1 CUDA chain results

**r33.1 improved C++ decode by 1.60% and combined decode by 0.98%.**
Python was 0.24% slower. On the tested Ryzen 9 7950X3D, 192 GiB DDR5,
RTX 4090 and four mirrored NVMe drives, `START-KIMI-K31-PRO.cmd`
now selects `chain48`. It keeps the first 48 attention layers on CUDA
during decode and batches DSA key selection. The four initial SSD weights
remain 1.2/1.2/1.1/0.5. Use `-ChainLayers 0 -NoFill` for the autoI control.

| Decode, three runs per task | r32.1 settings on r33 | chain48 | Throughput change |
|---|---:|---:|---:|
| C++20 order book, 4,770 tokens | 1.5285 | 1.5529 | **+1.60%** |
| Python page ranges, 2,508 tokens | 1.6215 | 1.6177 | −0.24% |
| **Total, 7,278 tokens** | **1.5593 tok/s** | **1.5746 tok/s** | **+0.98%** |

`chain48` led the [11-profile C++ comparison](docs/experiments/kimi-k31-coding-r33/r33-coding.csv)
and won [three C++ pairs and one Python pair](docs/experiments/kimi-k31-coding-r33/r33-pairs.csv).
The six jobs saved 45.3 seconds of decode and 51.9 seconds including cold
starts. Both settings used the same r33 executable. The combined rate is
total output tokens divided by total decode time.

[All 36 responses](docs/experiments/kimi-k31-coding-r33/r33-results.csv)
matched the reference text. The two full coding checks matched 2,827 FP32
logit rows. On a [3,537-token prompt with 64 generated tokens](docs/experiments/kimi-k31-coding-r33/r33-context.csv)
and FP32 capture, prefill plus decode fell from 169.796 to 168.575 seconds.
Decode alone rose from 35.896 to 37.175 seconds. This single comparison
does not establish performance on longer histories.

### r32.1 GPU placement results

**r32.1 improved C++ decode by 2.56% and Python by 2.73%.** Run
`START-KIMI-K31-PRO.cmd` on the tested Ryzen 9 7950X3D, 192 GiB DDR5,
RTX 4090 and four mirrored NVMe drives. The new `autoI` default runs all
92 shared experts on CUDA alongside CPU routed experts. It also packs
weights by measured benefit, uses compact draft state, batches router
reads and selects MXFP4 kernel I. The four-drive weights stay unchanged.

| Decode, three runs per task | r31.1 settings on r32 | autoI | Throughput change |
|---|---:|---:|---:|
| C++20 order book, 4,770 tokens | 1.4913 | 1.5295 | **+2.56%** |
| Python page ranges, 2,508 tokens | 1.5642 | 1.6068 | +2.73% |
| **Total, 7,278 tokens** | **1.5156 tok/s** | **1.5553 tok/s** | **+2.62%** |

`autoI` led the [16-profile comparison](docs/experiments/kimi-k31-coding-r32/r32-coding.csv)
and won [all six decode pairs](docs/experiments/kimi-k31-coding-r32/r32-paired.csv).
Rates divide tokens by total decode time on the same r32 executable.
The six runs saved 122.4 seconds of decode, 119.7 seconds including
prompt processing and 62.7 seconds including six cold launches.

**For long inputs with short replies**, try `START-KIMI-K31-PRO.cmd -NoAutoI`
to use the r31.1 settings. On one 3,537-token C++ input with 64 generated
tokens and FP32 capture, prefill plus decode rose from 164.613 to 172.650 s
(−4.66% throughput). Startup calibration also increased mean time to the
first token across the six cold coding jobs from 54.1 to 63.8 s.

[All 44 outputs](docs/experiments/kimi-k31-coding-r32/r32-results.csv)
matched the reference text. The two full coding checks matched 2,827
rows of FP32 logits. Both long-input checks matched all 3,601 rows each.
These checks assess reproducibility on the fixed inputs. They do not
grade the generated code. To repeat the suite, stop the server and run
`RUN-R32-TESTS.cmd` in a separate extracted folder.

### r31.1 expert cache results

**r31.1 improved C++ decode by 1.98% and Python by 1.79%.** Run
`START-KIMI-K31-PRO.cmd`. On the Ryzen 9 7950X3D with 192 GiB DDR5,
one RTX 4090 and four mirrored NVMe drives, the new `wait0` default
puts the 20 GB prompt read-ahead budget into the expert cache. Layers
gain or give up slots based on reuse and time spent waiting for reads.
The launcher keeps the 174 GB RAM limit, adaptive prefetch and `hybrid32`.

| Decode, three runs per task | r30.1 settings on r31 | wait0 | Throughput change |
|---|---:|---:|---:|
| C++20 order book, 4,770 tokens | 1.4746 | 1.5038 | **+1.98%** |
| Python page ranges, 2,508 tokens | 1.5520 | 1.5797 | +1.79% |
| **Total, 7,278 tokens** | **1.5004 tok/s** | **1.5291 tok/s** | **+1.92%** |

`wait0` led the [13-profile comparison](docs/experiments/kimi-k31-coding-r31/r31-coding.csv)
and won [all six pairs](docs/experiments/kimi-k31-coding-r31/r31-paired.csv).
The table divides tokens by total decode seconds on the same r31 executable.
Across the six runs, decode took 91.2 seconds less and prompt processing
took 9.4 seconds more. Together they saved **81.8 seconds** (+1.63% throughput).
The separate 3,537-token C++ prompt took 7.5 seconds longer to process,
but finished 3.1 seconds sooner including its 64-token reply and FP32 capture.
For prompt-heavy use, `-ReadAheadGB 20` restores the previous cache defaults.

All [34 timed outputs](docs/experiments/kimi-k31-coding-r31/r31-results.csv)
matched their references. Two full verification runs matched the FP32
hashes for 2,827 rows. Both long-prompt runs also agreed on the text and
3,601 FP32 rows. This checks reproducibility on these inputs. The suite
does not grade the generated code. Compare the paired results above
within this run, since the earlier r30 measurements used a single pass.

### r30.1 storage results

**r30.1 gained 7.29% on C++20 and saved 91.3 seconds across both tasks.**
On the tested Ryzen 9 7950X3D with 192 GiB
DDR5, one RTX 4090 and four mirrored NVMe drives, `hybrid32` keeps the
16-core CPU profile and adjusts SSD shares more quickly. When at least
32 required expert reads remain, the engine can read a whole expert from
one drive if that helps the batch finish sooner.

| Decode throughput | Stock settings on r30 | hybrid32 | Change |
|---|---:|---:|---:|
| C++20 order book, 1,590 tokens | 1.4055 | 1.5079 | **+7.29%** |
| Python page ranges, 836 tokens | 1.4941 | 1.5336 | +2.65% |
| **Total, 2,426 tokens** | **1.4348 tok/s** | **1.5167 tok/s** | **+5.71%** |

`RUN-R30-TESTS.cmd` compared [17 profiles](docs/experiments/kimi-k31-coding-r30/r30-coding.csv)
on the same engine, once per task. The baseline uses r29.1 settings with
the same diagnostics. Decode took 1,599.525 s versus 1,690.848 s, excluding
startup, prefill and verification. C++ speed determines the winner.
`hybrid24` trailed by just 0.068 s on C++ and finished 1.413 s sooner
across both tasks. That margin can vary on repeat.

All [34 timed outputs](docs/experiments/kimi-k31-coding-r30/r30-results.csv)
matched their references. Separate `hybrid32` runs also matched both
FP32 hashes covering 2,827 rows. This checks reproducibility on these
prompts. The benchmark does not compile or grade the generated code.

### r29.1 CPU and memory results

The [earlier suite](docs/experiments/kimi-k31-coding-r29/README.md)
used three tasks. Compare rates within each suite.

**r29.1 generated 3,908 coding tokens in 42 min 50 s, saving 2 min 1 s.**
Run `START-KIMI-K31-PRO.cmd`. On the Ryzen 9 7950X3D with 192 GiB DDR5,
one RTX 4090 and four NVMe mirrors, the launcher selects `lp16`. It pins
one worker to each physical core, leaves the other logical processors for
SSD readers and uses 128-row blocks with a 16 GiB large-page limit.

| Memory series | r28.1 settings on r29 | lp16 | Throughput change |
|---|---:|---:|---:|
| Python, 836 tokens | 1.4474 | 1.5349 | +6.04% |
| TypeScript, 1,024 tokens | 1.4110 | 1.4707 | +4.23% |
| MiniSQL, 2,048 tokens | 1.4760 | 1.5407 | +4.38% |
| **Total, 3,908 tokens** | **1.4523 tok/s** | **1.5205 tok/s** | **+4.69%** |

The [two series](docs/experiments/kimi-k31-coding-r29/r29-totals.csv) used the
same r29 executable. Rates divide tokens by total decode time, excluding
startup, prefill and FP32 checks. With ordinary pages, `split16` won the
CPU series (+2.50%) and gained 4.15% in the memory series. In the latter,
`lp16` led `split16` by 0.52% and the otherwise identical `fused128` by
0.56%. Each profile ran once per task per series. The small differences
between finalists may vary on repeat.

All 54 [ranked outputs](docs/experiments/kimi-k31-coding-r29/r29-results.csv)
matched the r25 references. Separate checks for `split16` and `lp16` matched
all three text hashes and the FP32 hashes over 4,431 rows each. The runner
excluded `split28` after a different Python reply and `lp64` and `lpAll` after
Windows rejected further large-page allocations. Use `-LargePagesGB 0` for
ordinary pages or `-Threads 28` for the previous CPU settings.

### r28.1 saved chats and DSpark

The launcher retains `cost70` and saves up to 256 context rows per session
boundary. The [r28.1 measurements](docs/experiments/kimi-k31-coding-r28/README.md)
below used the same hardware.

| Saved chat test | Recovery off | Recovery on | Less time |
|---|---:|---:|---:|
| Switch back, 96 tokens, fixed policy | 98.945 s | 69.422 s | 29.8% |
| Restart, 96 tokens, fixed policy | 113.753 s | 84.986 s | 25.3% |
| Restart, 24 tokens, cost70, mean of three pairs | 41.372 s | 30.450 s | **26.4%** |

These are elapsed request times including startup on restart. The
[first two tests](docs/experiments/kimi-k31-coding-r28/r28-sessions.csv)
lowered the session minimum to 8 tokens for a 123-token prompt. The
[three pairs](docs/experiments/kimi-k31-coding-r28/r28-restarts.csv)
used the normal 1,024-token minimum and a 1,177-token prompt. All replies
matched their references. Recovery helps when a matching saved prefix
would otherwise leave DSpark waiting for context.

| Coding task | r27.4 settings on r28 | cost70 | Throughput change |
|---|---:|---:|---:|
| Python, 836 tokens | 1.4857 | 1.4749 | −0.73% |
| TypeScript, 1,024 tokens | 1.3989 | 1.4236 | +1.77% |
| MiniSQL, 2,048 tokens | 1.4841 | 1.4823 | −0.12% |
| **Total, 3,908 tokens** | **1.4611 tok/s** | **1.4649 tok/s** | **+0.26%** |

Continuous generation was nearly tied. `cost70` saved 6.948 seconds over
44 minutes, with only one fewer target step. Each task ran once per profile,
so the ranking may change on a repeat. These [six coding profiles](docs/experiments/kimi-k31-coding-r28/r28-results.csv)
ran without session recovery. Rates exclude startup, prefill and FP32 checks.
All 18 texts matched r25. Separate checks of `cost70` matched the reference
hashes for all 4,431 FP32 logit rows.

### Earlier r27.3 kernel comparison

**r27.4 selected MXFP4 D and dense INT4 up to 8 rows.** It used 28 CPU workers, four readers
per NVMe, initial E/F/C/D weights of 1.2/1.2/1.1/0.5, adaptive prefetch
with 8 rows, 8 candidates and a queue limit of 64, and DSpark 0.90 / 7.
It used the same executable and CUDA libraries as the [r27.3 full-model
comparison](docs/experiments/kimi-k31-coding-r27/r27.3-results.csv).

| Coding task | Control A/4 | Previous default A/8 | New default D/8 |
|---|---:|---:|---:|
| Python, 836 tokens | 1.4433 | 1.4437 | **1.4853** |
| TypeScript, 1,024 tokens | 1.3630 | 1.3862 | **1.3993** |
| MiniSQL, 2,048 tokens | 1.4500 | 1.4640 | **1.4860** |
| **Total tokens / total decode seconds** | **1.4247** | **1.4385** | **1.4621** |
| Decode time, seconds | 2,742.971 | 2,716.685 | 2,672.798 |
| Waiting for reads, ms/token | 49.0 | 49.7 | 37.0 |
| SSD reads, GB/token | 12.415 | 12.418 | 12.564 |

D generated 3,908 tokens in **44 min 33 s**, saving 70.2 seconds against
the control (**+2.63%** throughput) and 43.9 seconds against A/8 (**+1.64%**).
All eight profiles used four readers on each drive on the same Ryzen 9
7950X3D, 192 GiB DDR5 and RTX 4090. Speeds in tok/s exclude startup,
prefill and quality checks. Each task ran once per profile. D finished
only 5.8 seconds ahead of B across the three tasks, so their order may
vary on repeat runs. All 24 outputs matched r25. Separate checks of D
also matched all 4,431 FP32 logit rows.

### Earlier r27.2 storage comparison

The [completed r27.2 benchmark](docs/experiments/kimi-k31-coding-r27/r27.2-results.csv)
compared 11 profiles on three coding tasks. Four readers per drive won at
**1.4324 tok/s**, saving **21.2 seconds** over three readers with the same
adaptive prefetch. Each task ran once per profile on the same r27.2 executable.
Rates exclude startup and prompt processing.

| Task | Base, 3 readers | Adaptive, 3 readers | Adaptive, 4 readers |
|---|---:|---:|---:|
| Python, 836 tokens | 1.3817 | 1.4451 | 1.4614 |
| TypeScript, 1,024 tokens | 1.3016 | 1.3599 | 1.3676 |
| MiniSQL, 2,048 tokens | 1.3543 | 1.4443 | 1.4550 |
| **Total tokens / total seconds** | **1.3457** | **1.4213** | **1.4324** |
| Decode time, seconds | 2,904.043 | 2,749.504 | 2,728.338 |
| Waiting for reads, ms/token | 108.8 | 61.7 | 49.4 |
| SSD reads, GB/token | 11.231 | 12.248 | 12.407 |

The **6.44%** gain over base includes adaptive prefetch and the fourth reader.
The fourth reader alone gained **0.78%** in this pass. Its benefit may vary
with storage load. All 33 speed runs matched the r25 output hashes. The
winner also matched all 4,431 FP32 logit rows in three separate checks.
An earlier, separate MiniSQL base run diverged at output token 899. Its
diagnostic rerun matched r25 in full. The underlying cause remains open.

### Earlier r26 coding comparison

The completed Windows run used 3,908 generated coding tokens, four full NVMe
mirrors, 28 OpenMP threads and three readers per drive. Every profile matched
the reference output hashes. The adaptive profile also matched all checked
FP32 logits.

| Task | Base tok/s | Adaptive tok/s | Gain |
|---|---:|---:|---:|
| Python page ranges, 836 tokens | 1.3736 | 1.4449 | +5.19% |
| TypeScript weighted LRU, 1,024 tokens | 1.3214 | 1.3700 | +3.68% |
| MiniSQL, 2,048 tokens | 1.3816 | 1.4523 | +5.12% |
| **Weighted total, 3,908 tokens** | **1.3636** | **1.4283** | **+4.74%** |

Adaptive prefetch reduced read wait from 91.2 to 49.9 ms/token. It increased
streamed data from 11.239 to 12.350 GB/token. A short `bench_gemv_stream`
measurement found a 65.83 GB/s parallel RAM read ceiling. The controller keeps
75 GB/s as an idealized planning assumption.

The run also passed exact GPU checks for all 4,294,967,296 tested `exp/tanh`
values, routed experts, shared decode, dense kernels, KDA, MLA and DSA.

### Earlier r25 coding comparison

[All 25 runs, prompts and reproduction steps](docs/experiments/kimi-k31-coding-r25/README.md)

The r25 Windows launcher generated **3,908 tokens of code in 49 min 19 s**, down from
52 min 14 s with r24. Throughput rose **5.9%** on the same Ryzen 9 7950X3D, 192 GiB
DDR5-5400, RTX 4090 24 GiB and four NVMe drives on Windows 11. Each drive held a
full copy of [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
(188 shards, about 1.56 TB per copy).

| Coding task | Output tokens | r24 tok/s | r25 tok/s | Speed gain | Time saved |
|---|---:|---:|---:|---:|---:|
| MiniSQL in Python | 2,048 | 1.2675 | 1.3345 | +5.3% | 81 s |
| TypeScript weighted LRU cache | 1,024 | 1.2227 | 1.2845 | +5.1% | 40 s |
| Python page ranges | 836 | 1.2283 | 1.3321 | +8.5% | 53 s |
| **Total tokens / total decode time** | **3,908** | **1.2470** | **1.3205** | **+5.9%** | **174 s** |

Each profile ran once per task in a fresh process with greedy decoding. Times exclude
startup and prompt processing. **Output and all 4,431 rows of logits matched byte for byte**
between profiles. The first two outputs reached their token limits. The third finished
and passed its ten unit tests. These runs test long answers to short prompts. Speed and
quality on other requests, including long agent histories, need separate measurement.

The r25 launcher lets [DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)
propose up to seven tokens at a confidence threshold of 0.90. Kimi still verifies every
proposal. Adaptive reads balance the drives, and idle prompt buffers hold more experts.
The target model took 931 steps instead of 1,379. The drives supplied 14.7% fewer bytes
per generated token. The engine binaries, quantization and API reasoning settings are unchanged.

**Memory trade-off.** Final resident memory rose from 140.3 to 157.1 GB. For 139.0 GB
and 1.3022 tok/s (+4.4% over r24), the r25 test used `-DraftP 0.95 -ReadAheadCache 0`.

### Run Kimi K3.1 Pro on Windows

Extract the ZIP into a new folder. Weights are separate. Put DSpark in
`<ModelDir>-DSpark` to enable speculative decoding. The full layout uses
`E:\AI\Kimi-K3.1-Pro` and tile banks on E, F, C and D. Keep the original
shards on D. For [setup and storage requirements](docs/kimi_k31_4090.md)
see the guide. Run `.\START-KIMI-K31-PRO.cmd` in the extracted folder.
Older partial and native comparisons used four native mirrors.

For the downloader's **two-drive split** layout, use these commands from the extracted folder.
The four-drive numbers above apply only to the tested layout.

```powershell
.\tools\download_kimi_k31_pro_4090.ps1
.\tools\download_kimi_k31_pro_4090.ps1 -Verify
.\START-KIMI-K31-PRO.cmd -ModelDir 'C:\AI\Kimi-K3.1-Pro' -ShardDir 'D:\AI\Models\Kimi-K3.1-Pro' -NoMirror -NoFill
```

Point Kimi Code or another API client at `http://127.0.0.1:18080/v1` with model
`kimi-k3.1-pro`. See the [engine guide](docs/kimi_k3.md#kimi-k31) and
[earlier two-drive tests of long prompts, session reuse and vision](docs/experiments/kimi-k31-4090-2026-11-10/README.md).

---

**Tiny engine, immense model.** colibri runs very large open models on the
machine you already have. A mixture-of-experts model of hundreds of billions of
parameters uses only a small part of itself for each token, so colibri keeps
that part in RAM and reads the rest, the experts, from the disk when the model
asks for them. Pure C, one file per model family, no GPU required.

Thirteen engines run today. Ten are for language models: **GLM-5.2/5.3** (which
also runs **Mistral-Large-4**), **GLM-5.3-Flash**, **Inkling**, **Kimi K3**,
**DeepSeek V4 Flash**, **DeepSeek V4.1 Flash**, **MiMo-V2.6 Flash** (and Pro),
**Qwen3.8-Flash-Next**, **Qwen3.6** (which also runs Qwen3-Coder, the dense
Qwen3.8-27B, **Flint**, **Muse Spark Open** and **LFM3-VL**) and **OLMoE**. One
draws pictures: **Qwen-Image-2.1**. Two answer decisions: **Laya** and
**GLiNER2.5-Decide**, with a third decision model, **Clef**, on the Qwen3.6
engine. The language models also run from the GGUF files already published,
read as they are ([GGUF](docs/gguf.md)), on the CPU, on any GPU through Vulkan
and on NVIDIA cards through CUDA. [Which one for my machine](#which-model-for-my-machine)

```
$ ./coli chat
  colibri v2.1.0 · GLM-5.2 · 744B MoE · int4 · streaming CPU
  ✓ ready in 32s · resident 9.9 GB
  › ciao!
  ◆ Ciao! Come posso aiutarti oggi?
```

## This fork: MiMo-V2.6-Pro on one RTX 4090

This fork runs **XiaomiMiMo/MiMo-V2.6-Pro** (1.02T parameters, 384 experts top-8,
MXFP4 experts, FP8/BF16 dense) on one desktop: a Ryzen 9 7950X3D with 192 GB of
DDR5, an RTX 4090 and two NVMe volumes. Nothing is quantized beyond the checkpoint:
**every greedy reply is the byte-for-byte reply of the colibri 2.0 engine** and the
70-layer CPU logits are unchanged (SHA-256 `cebbf3a8...`); every step below was
measured that way, and its raw data is in `docs/experiments/mimo-*-4090-*`. Long
prompts now run on the GPU, in f32 like the CPU: the same argmax at every position of a
658-token prompt (max KL 8.6e-7), the sums in another order.

**Download:** [the latest MiMo release](https://github.com/CyberRSR/colibri/releases)
(`colibri-mimo-pro-4090-*-windows-x86_64.zip`). Unzip it, then run
`START-MIMO.cmd` (or `tools\start_mimo_cuda_4090.ps1 -ModelDir <model> -ShardDir <more shards>`).
It serves an OpenAI- and Anthropic-compatible API on `http://127.0.0.1:18080/v1`
(model id `mimo-v2.6-pro-mopd`) with the checkpoint's **1,048,576-token context**
and replies of up to **65,536 tokens**. [How it runs](docs/mimo-cuda.md).

| | colibri 2.0 | now |
|---|---:|---:|
| benchmark request, tok/s (64 tokens, greedy, first token included) | 1.159 | **2.67** |
| decode, tok/s | 1.359 | **3.32** |
| eight different prompts, tok/s | 1.061 | **2.26** |
| first token of the benchmark prompt | 8.9 s | 5.0 s |
| a 2260-token prompt | 904 s | 203 s (r1, its prompts on the CPU) |
| first token of a 4310-token prompt | -- | 414 s (r1) -> 69 s (r2) -> **47 s** |
| first token of a 24,957-token prompt (an agent's) | -- | about an hour (r1, by its parts) -> 245 s (r2) -> **92 s** |
| a reply after that prompt, tok/s (128 tokens, greedy) | -- | 1.40 (r3) -> **2.32** |
| the next agent turn at 26,700 tokens, a client that drops the reasoning: first token | -- | 97-100 s (r4) -> **7-34 s** |

What changed, in order (benchmark tok/s after each step, each measured A/B in its
own series on this machine, which drifts by about 3% from day to day):

| Step | Commit | tok/s |
|---|---|---:|
| colibri 2.0 as installed (Vulkan dense chain) | -- | 1.005 |
| native FP8/BF16 dense matrices on the GPU (CUDA) | `b03af166` | 1.083 |
| experts streamed from both drives by per-drive readers, the next layer prefetched | `845474fc` | 1.709 |
| CPU prompt kernels, 512-row prompt blocks, CPU o_proj spread through the model | `10313e4f` | 1.814 |
| BF16 matrices packed without loss, 12 bits a weight, on the GPU and the CPU | `71f5a0c4` | 1.936 |
| one expert pool for all MoE layers | `0369c3b1` | 1.990 |
| speculative decoding with the checkpoint's MTP layer, verified as a second row | `ed62c9af` | 2.206 |
| dense CPU weights decoded once for every row of a short step | `ed77c521` | 2.310 |
| two MTP drafts a step, verified while the layers are sure | `16c234f5` | 2.414 |
| the drafts' softmax and silu over all workers | `15446df8` | 2.485 |
| sampled draws sort only top-p's nucleus (temperature > 0: +4.7%) | `77c682eb` | 2.469 |
| stale prefetches dropped unread, waiting layers keep their experts longer | `54418f93` | 2.565 |
| OpenMP regions on a spinning team (Windows) | `ca05d0e4` | 2.614 |
| expf without MinGW's control-word switch (no 3.5% layout lottery) | `36a4fdfe` | 2.612 |
| attention caches committed as a conversation grows: 1M context, 64k replies | `136b9f20` | 2.575 |
| a prompt's experts, attention, matrices and routers on the GPU, in one block as large as the card allows: a 4310-token prompt 413.9 -> 68.6 s, 24,957 tokens in 244.8 s | `2147c6b1` | 2.668 |
| a prompt's attention kept on the GPU from the qkv to o_proj (flash attention), one tiled kernel for its matrices, experts read straight into staging, the CPU's row work beside the device: 24,957 tokens 247.7 -> 92.1 s, 4310 69.3 -> 47.1 s | `4b8bd1c8` | 2.621 |
| a decode step's full attention by keys over every worker, eight exps a call, the same sums in the same order: 128 tokens after a 24,957-token prompt 90.7 -> 54.6 s, after 4310 tokens 48.5 -> 45.5 s | `8008234f` | 2.638 |
| a photo of every turn's prompt, resumed by the next turn when the client sends the reply back without its reasoning, the same bytes as the conversation computed whole: an agent turn at 26,700 tokens 97-100 s -> 7-34 s | `0accfa07` | 2.669 |
| a NUL byte in a prompt (a tool turn holding a binary file an agent read) goes to the model as the byte it is, with the reference tokenizer's ids, instead of the gateway's 400 (no speed change) | `97917a18` | -- |
| a second checkpoint from the same shards: `-Model heretic` (`START-MIMO-HERETIC.cmd`) runs MiMo-V2.6-Pro-MOPD-heretic from its one edited shard (the 70 o_proj) and the base's other 129 on the same two drives; its replies are other text, which the base's MTP layers draft less well: 2.491 tok/s at the base's time a step | `4e422106` | -- |

Where the time goes now: each token needs 8 of 384 experts in each of 69 layers,
about 11 GB of weights read from RAM or the disks, so decoding is bound by memory
and disk bandwidth rather than by the CPU or the GPU. A prompt calls nearly every
expert of every layer, so it runs on the GPU: its experts are read once per block and
computed there as they arrive, its attention stays on the device from the qkv to
o_proj, and the CPU's per-row work runs beside it
([Prompts on the GPU](docs/mimo-cuda.md#prompts-on-the-gpu)). A 25,000-token agent
prompt takes about a minute and a half the first time; later turns process only what is
new, also when the client sends the model's replies back without their reasoning, as
OpenAI-compatible agents do: each turn resumes from a photo of the turn before
([Turn photos](docs/mimo.md#turn-photos-agent-clients-that-drop-the-reasoning)).
Before, on the CPU, the same prompt took about an hour; a
4310-token prompt is now bound by reading its experts from the drives. A decode step reads
the whole conversation's attention caches from RAM (2.6 GB a step at 25,000 tokens), now
over every worker and once a step: a reply after a 25,000-token prompt comes at 2.3 tokens a
second, against 2.6 at a short context ([Decode at long contexts](docs/mimo-cuda.md#decode-at-long-contexts)).

**Earlier Kimi K3.1 Pro r3 measurements** ([r25 coding results above](#kimi-k31-pro-full-on-one-rtx-4090)).
The same machine ran moonshotai/Kimi-K3.1-Pro (2.8T parameters, 1.56 TB,
a DSA indexer on every MLA layer; release `kimi-k31-pro-4090-r3`, `START-KIMI-K31-PRO.cmd`,
model id `kimi-k3.1-pro`). The card computes a prompt in the CPU's arithmetic: the logits of
a 5,862-token prompt are the same bytes at every position as a run with no GPU path at all
(1,861 s there, 110 s here). The engine is ready 7.5 s after its start, a 16,511-token prompt
takes 190 s in one pass over the drives, a reply comes at 0.85-0.9 tokens a second (12 GB of
experts read per token: the drives' pace), the same request sent again starts answering in
0.3 s, a new conversation with the same system prompt (16,500 tokens of instructions) in
20 s instead of 220, and a conversation that another one interrupted, or that a restart of the
server left behind, comes back from its file in seconds (27-32 s to its next reply, not 220);
a long prompt whose client gave up resumes where it was when it is sent again. It reads
pictures -- a user's, a tool's screenshot (Kimi Code's Computer Use), several a conversation --
through the checkpoint's own vision tower, 0.8 s a 1568 x 830 screenshot on the card
([pictures](docs/kimi_k3.md#kimi-k31-pictures-k3_visionh-k3cu_vision)). [How it runs](docs/kimi_k3.md#kimi-k31) ·
[the measurements](docs/experiments/kimi-k31-4090-2026-11-10/README.md).

<details>
<summary>По-русски</summary>

Этот форк запускает **MiMo-V2.6-Pro** (1,02 трлн параметров) на одном ПК:
Ryzen 9 7950X3D, 192 ГБ DDR5, RTX 4090 и два NVMe. Без дополнительного квантования:
**каждый жадный ответ байт-в-байт совпадает с ответом движка colibri 2.0**, логиты
70 слоёв на CPU не изменились. Сырые замеры каждого шага лежат в
`docs/experiments/mimo-*-4090-*`.

**Скачать:** [релиз MiMo](https://github.com/CyberRSR/colibri/releases)
(`colibri-mimo-pro-4090-*-windows-x86_64.zip`), распаковать и запустить
`START-MIMO.cmd` (или `tools\start_mimo_cuda_4090.ps1 -ModelDir <модель> -ShardDir <доп. шарды>`).
API, совместимый с OpenAI и Anthropic: `http://127.0.0.1:18080/v1`, модель
`mimo-v2.6-pro-mopd`, контекст **1 048 576 токенов**, ответы до **65 536 токенов**.

Скорость: бенчмарк 1,159 → **2,67 ток/с**, декодирование 1,359 → **3,32**, восемь
разных промптов 1,061 → **2,26**, первый токен 8,9 → 5,0 с. Промпт агента в 25 000
токенов: около часа → 4 минуты (r2) → **полторы минуты** (4310 токенов: 414 → 69 →
**47 с**) — эксперты, внимание, матрицы и роутеры блока промпта считаются на GPU в f32
(на 658-токенном промпте argmax совпадает с CPU на всех позициях). Ответ после промпта
в 25 000 токенов: 1,40 → **2,32 ток/с** — внимание шага декодирования разложено по ключам
на все ядра, суммы те же и в том же порядке (те же байты). История изменений — в таблице
выше (каждый шаг замерен A/B).

Декодирование упирается в пропускную способность памяти и дисков (около 11 ГБ весов
экспертов на токен); следующие ходы агента переиспользуют префикс и обрабатывают
только новые токены — теперь и тогда, когда клиент присылает ответы модели обратно без
рассуждений (`reasoning_content`), как делают OpenAI-совместимые агенты: каждый ход
продолжает «снимок» конца предыдущего промпта. Ход агента при контексте 26 700 токенов:
97–100 с (r4) → **7–34 с**, ответы байт-в-байт те же, что при полном пересчёте.
Ответы инструментов с нулевыми байтами (например, содержимое бинарного файла) доходят
до модели как есть, а не дают ошибку 400 (r6). Модель MiMo-V2.6-Pro-MOPD-heretic
запускается `START-MIMO-HERETIC.cmd` (r7): своим у неё нужен только один шард
(изменённые 70 `o_proj`), остальные 129 читаются из папок базовой модели с двух дисков.

</details>

## This fork: Kimi K3 on the same machine

**moonshotai/Kimi-K3** (2.8T parameters, 104B active, 1.561 TB of MXFP4 experts and BF16
weights) on the same Ryzen 9 7950X3D, 192 GB, RTX 4090 and two NVMe drives. No runtime
holds K3 in this machine's memory, so every token reads its experts from disk: 25.8 GB a
token before any cache hit, at 16.9 GB/s with both drives reading at once
([the plan, the other K3 engines and what was taken from them](docs/kimi_k3-4090.md)).
Measured on the real model ([docs/experiments/kimi-k3-4090-2026-10-31](docs/experiments/kimi-k3-4090-2026-10-31/README.md)):
**0.80 tokens a second** (the first engine here 0.56), a 44 s start (161), a 35-token prompt
in 33 s (57), a **2,637-token prompt in 106 s** (1,401 s with the first CPU kernels, 549 s
with the faster ones, 137 s with its experts, MLA attention and routers on the GPU in the
CPU's arithmetic, to the bit; its dense kernels now 2-4x sooner, the same bytes; now its
drive's reads are the floor) and a **5,862-token one in 110 s** (254 s in steps of 4,096, 173 s
before the KDA layers went whole to the GPU, 147 s before the MoE's tail went over every
worker, 132 s before the MLA core's 128-by-128 tiles and its layers whole on the GPU, 119 s
before the card's matrices went over to the CPU's arithmetic, 112 s before its tile kernels
decoded each weight once a block; its drives' reads now near the floor too); 60.5% of the experts a token
asks for are found in RAM. Every step gave the logits of the one before it, byte for byte, and
now the GPU's logits are the CPU build's, byte for byte:

- `c\tools\download_kimi_k3_4090.ps1` fetches the checkpoint and cuts every MoE layer's
  shard between `C:` (61.4% of its experts) and `D:` (38.6%), in proportion to their
  read speeds, so a layer's reads go to both drives; SHA-256 checked, resumable,
  reversible (`-Join`).
- the engine reads with two readers per drive, each with its own unbuffered handles,
  and reads the next layer's predicted experts ahead (from that layer's own mix of the
  blocks, its 12 best experts); a step's experts are computed in waves as their reads
  arrive, the shared experts while none has; the routers stay BF16.
- the largest dense matrices (20 GiB) on the GPU, computed there in the CPU's arithmetic
  (`coli_cuda_k3.dll`), a decode row's as well as a prompt step's.
- a prompt step on the GPU (`coli_cuda_k3.dll`): its routed experts as their reads arrive
  (dp4a, the CPU's lanes and sums; exp and tanh to MinGW's bits, checked on all 2^32
  floats), its other dense matrices, the gated MLA's attention, the shared experts and the
  routers; a 20 GB pool reads the next layer's experts while this one computes, and a
  prompt goes in steps of 8,192 tokens (up to 16,384), each reading an expert once.
- `c\tools\start_kimi_k3_4090.ps1` serves the OpenAI/Anthropic API on port 18080 (model
  `kimi-k3`), with photos of every turn so agent clients that drop the reasoning resume
  instead of recomputing the conversation.

<details>
<summary>По-русски</summary>

**Kimi K3** (2,8 трлн параметров, 104 млрд активных, 1,561 ТБ) на том же ПК. Ни один
движок не помещает K3 в 192 ГБ ОЗУ + 24 ГБ VRAM, поэтому эксперты читаются с дисков:
25,8 ГБ на токен без попаданий в кэш, 16,9 ГБ/с с двух дисков сразу. Скрипт
`c\tools\download_kimi_k3_4090.ps1` скачивает модель и делит шард каждого MoE-слоя между
`C:` (61,4% экспертов) и `D:` (38,6%) по скорости чтения дисков — каждый слой читается с
обоих дисков одновременно (SHA-256 проверяется, докачка, `-Join` собирает исходные
шарды обратно). В движке: по два потока чтения на диск со своими дескрипторами,
упреждающее чтение экспертов следующего слоя, эксперты шага считаются волнами по мере
прихода данных, роутеры в BF16, крупнейшие плотные матрицы (20 ГиБ) на GPU в арифметике CPU, «снимки»
состояния на каждом ходе для агентов. Промпт считается на GPU (`coli_cuda_k3.dll`) в той же
арифметике, что и на CPU, до бита: эксперты по мере чтения (dp4a; exp и tanh дают биты MinGW,
проверено на всех 2^32 float), остальные плотные матрицы, слои KDA, внимание MLA, общие эксперты и
роутеры; пул 20 ГБ читает эксперты следующего слоя, пока считается текущий, промпт идёт
шагами по 8192 токена (до 16384), каждый читает эксперт один раз. Запуск: `c\tools\start_kimi_k3_4090.ps1`.
Замеры на настоящей модели: **0,80 токена/с** (первая версия — 0,56), запуск 44 с (было 161),
промпт из 35 токенов за 33 с (57); 60,5% экспертов находятся в ОЗУ, **промпт из 2637 токенов —
106 с** (было 1401, затем 549 на CPU и 137 на GPU; теперь его предел — чтение с диска),
**из 5862 токенов — 111 с** (было 254, затем 173 до переноса слоёв KDA на GPU целиком, 147 до
распараллеливания хвоста MoE, 132 до тайлов 128×128 в ядре внимания MLA и слоёв MLA на GPU
целиком и 119 до перевода матриц на карте на арифметику CPU); логиты на GPU теперь те же байт
в байт, что и на CPU. Подробно: [docs/kimi_k3-4090.md](docs/kimi_k3-4090.md).

</details>
<p align="center">
  <a href="https://www.buymeacoffee.com/justvugg"><img src="https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff" alt="Buy me a coffee" height="40"></a>
  <br>
  <sub>colibri is free and open source. If it has earned a place on your machine, a coffee helps pay for the next engine and the next speedup.</sub>
</p>

<a id="get-started"></a>
<a id="the-one-step-way"></a>

## Get started in one step

You need a computer with **8 GB of RAM** at the very least (16 GB or more is
better), **22 GB free on the disk** for the smallest model, and an internet
connection. A graphics card is optional.

**Windows**

1. On this page click **Code**, then **Download ZIP**, and unzip it.
2. Double-click **`START-HERE.bat`** in the unzipped folder. If Python is
   missing, it offers to install it for you.

**Linux** (Ubuntu and Debian; other distributions have the same packages under
their own names)

```bash
sudo apt install git python3 build-essential
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

**macOS** (with [Homebrew](https://brew.sh))

```bash
xcode-select --install
brew install libomp git python
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

You answer one question, which model, and Enter takes the recommendation. Then
the setup:

1. **looks at your machine**: RAM, free disk, CPU and GPUs;
2. **recommends a model that fits**: the part of the model that always stays in
   RAM, plus a minimum cache of experts, must fit in your RAM, and the download
   on your disk;
3. **gets the engine**: it builds it for your machine when a compiler is there,
   otherwise it downloads the prebuilt one, which runs on the CPU and, on Linux
   and Windows, on a Vulkan GPU too. It builds
   for your GPU when that pays: CUDA for an NVIDIA card on Linux when the CUDA toolkit is installed,
   otherwise Vulkan. On a discrete GPU it always does; on an integrated GPU,
   which shares the CPU's RAM, only for the models measured faster there
   (Qwen3.6, Qwen3-Coder and Qwen3.8-Flash-Next). If a package is missing it
   prints the exact command to install it and carries on with the CPU; run the
   setup again afterwards and it rebuilds for the GPU;
4. **downloads the model** with progress and resume: stop it whenever you like,
   run it again and it continues where it stopped;
5. **starts colibri and opens the dashboard** in your browser, and prints the
   addresses other apps can use:

```
Starting colibri
  Browser:             http://127.0.0.1:8000/
  OpenAI base URL:     http://127.0.0.1:8000/v1
  Anthropic base URL:  http://127.0.0.1:8000
  stop: press Ctrl+C here (or close this window)
```

**Next time**, run `START-HERE.bat` or `./start-here.sh` again: colibri starts
straight away, with no download and no build. `c/coli status` shows what is
installed and whether it runs, `c/coli stop` stops it (`c\coli.cmd status` and
`c\coli.cmd stop` on Windows).

Options go after `./start-here.sh` or `START-HERE.bat`:

| Option | What it does |
|---|---|
| `--list` | every model against this machine, and why one does not fit |
| `--model ID` | install that model (the ids are in [the tables below](#which-model-for-my-machine)) |
| `--yes` | no questions: take the recommendation |
| `--dir DIR` | put the models on another disk (default `~/colibri-models`) |
| `--backend vulkan`, `cuda` or `cpu` | choose the engine build yourself; `--no-gpu` is `--backend cpu` |
| `--model-dir DIR` | use a model you already downloaded |
| `--reconfigure` | choose another model |

What each step does, in detail: [docs/quickstart.md](docs/quickstart.md#the-one-step-way).

### If something goes wrong

| What you see | What to do |
|---|---|
| it stopped during the download | run the same command again: it resumes from the bytes already on disk |
| `to use the GPU through ..., first run: <command>` | run that command, then the setup again: it rebuilds for the GPU and does not download again |
| `the ... build failed`, for example `Unsupported gpu architecture` when the installed CUDA toolkit no longer supports the card | the setup checks the toolkit against the card first and picks Vulkan by itself, saying why; if a build still fails it offers the next one (Vulkan, then the CPU). `./start-here.sh --backend vulkan` forces Vulkan; `--no-gpu` stays on the CPU |
| `needs N GB free for the download` | `--dir` with a folder on a bigger disk |
| on WSL, the model folder is under `/mnt/c` | keep it on the Linux disk (the default, `~/colibri-models`): `/mnt/c` is many times slower |
| you updated the checkout (`git pull`) | run `./start-here.sh` again: it rebuilds the engine when the sources changed, then starts it |
| anything else | `c/coli logs -n 50` shows the log of a server started in the background (one started in the foreground prints to its own terminal) and `c/coli logs --install` the setup's; open an [issue](https://github.com/JustVugg/colibri/issues) with the last lines the setup printed |

### Let your AI assistant set it up

If you use an AI coding assistant, it can do all of this for you. Ask it:

> Set up colibri on this machine following docs/AI_SETUP.md from https://github.com/JustVugg/colibri

[docs/AI_SETUP.md](docs/AI_SETUP.md) gives the assistant every step as a
command with a machine-readable result, and tells it to ask you before it
downloads a model or installs a system package. Assistants that speak the Model
Context Protocol can use colibri's MCP server instead: `coli mcp` offers tools
to detect the hardware, recommend a model, install, start, stop and check it
([docs/MCP_SERVER.md](docs/MCP_SERVER.md)).

### Or by hand

To choose each step yourself (a prebuilt release or a source build, any model
from the tables below, then `coli chat`, `coli web` or `coli serve`), see
[Install by hand](#install-by-hand), or the
[Quick Start guide](docs/quickstart.md) for every platform step by step.

## What colibri is, and why

A mixture-of-experts model is huge on disk and small per token. GLM-5.2 has
744B parameters, uses about 40B for each token, and only about 11 GB of those
change from one token to the next: the routed experts.

<p align="center">
  <img src="docs/media/sparse.png" width="880" alt="only about 5.4% of parameters are active per token">
</p>

So the model does not have to fit in fast memory; it has to be **placed**. The
dense part (attention, shared experts, embeddings) stays in RAM. The routed
experts stay on the disk and are read when the router asks for them, through a
cache that learns which experts your work uses. A GPU, when there is one, holds
the hottest experts and the dense layers. Where a weight sits changes how fast
the answer comes, not which weights or which router decisions produce it.

Why: to run models of this size on hardware people already own, to watch them
work (the dashboard shows every expert as it fires), and to keep the engine
small enough that anyone can measure it and make it faster. colibri is also an
open research platform: an optimisation earns its place with a reproducible
end-to-end measurement, and the default policy never silently changes model
precision or router semantics. Less fast memory may cost speed; it must not
quietly redefine the model. [How it works](#how-it-works) has the details.

## Which model for my machine

The setup recommends the most capable model that runs from RAM on your
machine, and lists the larger ones that stream from the disk right below it.
`./start-here.sh --list` shows them all against your machine. The tables follow
the setup's own catalog ([`c/setup_catalog.py`](c/setup_catalog.py)); the
downloads are the sizes Hugging Face lists for each repository.

- **RAM** is two numbers: below the first the model does not start, from the
  second it runs as measured.
- **GPU** is what the setup can build for that engine ([GPUs](#gpus)).
  *Integrated too* means it also uses an integrated GPU, where these engines
  were measured faster; the others use a discrete GPU only.
- **Measured** is what was timed on the machine named, decode speed for the
  chat models. The letters are machines listed under the tables. A blank means
  nobody has measured it yet.

**Small models, which run from RAM**

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B**: chat with thinking and tools | `qwen36-35b` | 23 GB | 10 / 20 GB | CUDA, Vulkan (integrated too) | 6.0 tok/s on the CPU, 9.9 with Vulkan on the integrated GPU (A); 30.0 with CUDA (C) |
| Qwen3-Coder-30B-A3B: code and tool calls, no thinking | `qwen3-coder-30b` | 19 GB | 8 / 18 GB | CUDA, Vulkan (integrated too) | 8.5-9.6 tok/s with every expert in RAM, 5.1 with 32 per layer (A, CPU) |
| **Qwen-Image-2.1**: text to picture, non-commercial licence | `qwen-image-2.1` | 33 GB | 12 / 18 GB | Vulkan | one 768x512 picture in 2 min 40 s (8 Zen 4 cores, CPU) |

**Large models, whose experts stream from the disk** (the disk sets the speed:
a fast NVMe drive helps most)

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| DeepSeek V4 Flash REAP 150B: 132 of the 256 experts | `deepseek-v4-flash-reap` | 85 GB | 16 / 32 GB | CUDA, Vulkan | |
| **DeepSeek V4 Flash** (284B): tools | `deepseek-v4-flash` | 167 GB | 16 / 32 GB | CUDA, Vulkan | 0.93 tok/s with 32 GB (Ryzen 7 5800X), 1.24 with 63 GB (Ryzen 9 5950X), CPU only; 1.5-1.6 with CUDA (RTX 5080, 32 GB, two NVMe) |
| **MiMo-V2.6 Flash** (309B): vision and tools | `mimo-v2.6-flash` | 172 GB | 32 / 52 GB | Vulkan | 2.34-3.37 tok/s (A, CPU) |
| **Qwen3.8-Flash-Next** (125B + 51B n-gram): vision and tools | `qwen38-flash-next` | 186 GB | 24 / 32 GB | CUDA, Vulkan (integrated too) | 1.91-2.56 tok/s with 32-96 experts per layer; 3.99 with the optional int4 experts (A, CPU) |
| **GLM-5.2** (744B): the reference model, with the MTP head | `glm-5.2` | 429 GB | 16 / 24 GB | CUDA, Vulkan | 0.05-0.1 tok/s cold on a 25 GB laptop; 1.83 on a 128 GB Ryzen AI Max+ 395; 9.0-9.2 on 6x RTX 5090 |
| GLM-5.3 (744B): the same engine, no MTP head | `glm-5.3` | 419 GB | 16 / 24 GB | CUDA, Vulkan | |
| **Inkling** (975B): int4 experts, bf16 dense weights | `inkling` | 514 GB | 120 / 128 GB as downloaded; 25 GB after a [dense conversion](docs/inkling.md) | CUDA, Vulkan | 0.25 tok/s (Ryzen 9 7900, 187 GB, RTX A6000) |
| MiMo-V2.6 Pro (1.02T): vision and tools | `mimo-v2.6-pro` | 564 GB | 54 / 64 GB | Vulkan | 0.66-0.79 tok/s (A, CPU) |
| **Kimi K3** (2.8T): the largest | `kimi-k3` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | about 9.4 s per token, experts read at 6.3 GB/s |

<a id="other-supported-models"></a>

**By hand: a conversion or preparation step after the download**

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **OLMoE** (7B): small, to learn the tools on | 14 GB, 7 GB after conversion to int8 | 8 GB | Vulkan | 22-23 tok/s (A, CPU) |
| Qwen3.8-27B (dense): text and images | 56 GB, 51 GB after conversion | 20 GB in int4, 30 GB in int8 | Vulkan | 3.45 tok/s in int4, 2.1 in int8 (16-thread CPU server) |
| **GLM-5.3-Flash** (321B): vision and tools | 328 GB, converted shard by shard to 195 GB | 25 GB | CUDA, Vulkan | about 20 s per token warm, 44 s cold (6 cores, 25 GB, ordinary disk) |
| **DeepSeek V4.1 Flash** (552B): vision and tools, no conversion but a one-off preparation | 510 GB | about 18 GB plus the expert cache (24.8 GB peak with 8 per layer) | Vulkan | 0.21-0.24 tok/s (16-thread CPU server holding 68% of the experts) |

<a id="from-a-gguf"></a>

**From a GGUF: the published files, read as they are**

`./coli import` takes the first file of a GGUF (its other parts next to it) and writes a model
directory beside it; `--model` that directory, as any other ([gguf.md](docs/gguf.md)). Nothing is
converted or quantized again: the blocks run as the file holds them, from IQ1_S to Q8_0, F16, BF16
and MXFP4. The engines of every chat model above read GGUFs too
([the architectures](docs/gguf.md#supported-architectures)); these four models come as GGUFs:

| Model | GGUF | GPU | Measured |
|---|---|---|---|
| **Mistral-Large-4** (1T, 52B active): text, pictures, reasoning and tools | unsloth, UD-IQ1_S 233 GB | CUDA, Vulkan | 1.34-1.36 tok/s with CUDA, 1.16-1.17 with Vulkan (D) |
| **Muse Spark Open** (816B, 42B active): text and tools, under Meta's licence agreement | unsloth, UD-IQ1_S 176 GB to UD-Q4_K_XL 505 GB | CUDA, Vulkan | 1.55-1.58 tok/s with Vulkan, 1.34-1.40 with CUDA, 0.83-0.89 on the CPU (D) |
| **Flint** (40B, 2.5B active): text and tools, Apache 2.0 | unsloth, UD-IQ1_M 11.4 GB to BF16 79.6 GB | CUDA, Vulkan | UD-Q4_K_XL: 77.4 tok/s with CUDA, 77.7 with Vulkan, 15.8 on the CPU (D) |
| **LFM3-VL-2B**: text, pictures and tools, LFM Open License | LiquidAI, QAD-Q4_0 to BF16 (or the checkpoint, converted) | CUDA, Vulkan | Q4_K_M: 235.1 tok/s with CUDA, 214.1 with Vulkan, 34.5 on the CPU (D) |

The larger models of the tables above from their GGUFs, on the same machine: [Benchmarks](#large-models-on-the-same-machine).

**Decision models** (they answer [System One](#system-one-a-decision-with-a-probability) questions, they do not chat)

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **Laya** (Convai Innovations), English | 0.85 GB | 1.7 GB | CPU, CUDA | 219 ms for one question, 882 ms for three (B); twelve in 0.69 s with CUDA, 11.4-13.0 s on the CPU (D) |
| **GLiNER2.5-Decide** (fastino), English | 1.95 GB | 1.9 GB | CPU, CUDA | 294 ms for one question, 897 ms for three (B, under load); twelve in 0.16-0.21 s with CUDA, 2.0-2.6 s on the CPU (D) |
| **Clef** (Cloudflare): Qwen3.8-27B with a decision head, it also chats | 55 GB, 52 GB after conversion | 19 GB in int4 to 55 GB in f16 | CPU | 20.4 s per request in int8 (A) |

The machines:
**A** a Ryzen 7 PRO 8700GE desktop (8 cores, 61-64 GB DDR5, NVMe, integrated
Radeon 780M);
**B** an i7-1355U laptop;
**C** an RTX 3070 8 GB in a Threadripper 3945WX box, with the dense layers and
the DeltaNet layers on the card (per-row int4 container);
**D** an i5-13500 with 62 GB of RAM, an RTX PRO 4000 Blackwell SFF (24 GB) and two
NVMe drives in an md array: the machine of [the benchmark tables](#benchmarks).
Each number comes from its model's page in [docs/](docs/) or from
[the benchmark tables](docs/benchmarks.md), with the exact settings.

Each family has its page: [qwen36.md](docs/qwen36.md) (Qwen3.6, Qwen3-Coder,
Qwen3.8-27B, Flint, Muse Spark Open, LFM3-VL), [mistral-large4.md](docs/mistral-large4.md),
[gguf.md](docs/gguf.md), [qwen38.md](docs/qwen38.md), [deepseek-v4.md](docs/deepseek-v4.md),
[deepseek-v41.md](docs/deepseek-v41.md), [mimo.md](docs/mimo.md),
[glm53-flash.md](docs/glm53-flash.md), [inkling.md](docs/inkling.md),
[kimi_k3.md](docs/kimi_k3.md), [qwen-image.md](docs/qwen-image.md),
[laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md),
[clef.md](docs/clef.md), and GLM-5.2 in the [Quick Start](docs/quickstart.md#3-get-the-model).
Checkpoints with the same architecture as a supported one, such as
KAT-Coder v2.5 on the Qwen3.6 engine, run unchanged.

## GPUs

### No GPU needed

Every engine runs on the CPU with nothing else installed. A GPU is a faster
place to keep weights, not a requirement: for the large models the disk sets
the speed, for the small ones the RAM.

### Vulkan: any GPU

Every MoE engine can use any GPU with a Vulkan 1.2 driver (AMD, Intel, NVIDIA,
integrated or discrete) in two ways:

- **the expert tier**: a cache of routed experts in GPU memory, filled at
  startup from the experts your past conversations used and adapting while you
  chat. The GPU computes the experts it holds while the CPU computes the rest;
- **the dense chain**: a whole layer recorded as one GPU submission, with the
  model's running state kept on the GPU from one layer to the next.

Measured on the integrated Radeon 780M of machine A, the model files dropped
from the page cache before each run, 100 tokens decoded
([vulkan.md](docs/vulkan.md#the-chain-on-a-radeon-780m)):

| | CPU | Vulkan, expert tier | Vulkan, tier and dense chain |
|---|---|---|---|
| Qwen3.6-35B-A3B, decode | 6.0 tok/s | 8.0 tok/s | **9.9 tok/s** |
| Qwen3.6-35B-A3B, a 512-token prompt | 35.7 s | 12.2 s | **9.5 s** |
| Qwen3.8-Flash-Next (int4 experts), decode | 3.5 tok/s | **3.8 tok/s** | 3.2 tok/s |
| Qwen3.8-Flash-Next, a 512-token prompt | 43.6 s | 38.7 s | **30.1 s** |
| OLMoE, decode (warm) | **23.1 tok/s** | 12.8 tok/s | 17.3 tok/s |

An integrated GPU shares the CPU's RAM. What it saves is the work and the disk
reads of the experts it holds, so it pays on a model like Qwen3.6, and a small
model whose experts already sit in RAM, like OLMoE, can lose. That is why the
setup turns Vulkan on for an integrated GPU only for Qwen3.6, Qwen3-Coder and
Qwen3.8-Flash-Next, and why each engine decides for itself whether to run the
dense chain there (Qwen3.6 yes, Qwen3.8 no). `--backend vulkan` asks for Vulkan
anyway.

**Turning the GPU on or off.** `coli setup --backend vulkan` uses the GPU for any
model, and `coli setup --backend cpu` (or `--no-gpu`) keeps everything on the
CPU. An engine built with Vulkan uses the GPU only with `COLI_VULKAN=1` in the
environment of `coli chat`, `serve` or `web` (the setup sets it when it chose
Vulkan); without it, the engine runs on the CPU. With the GPU on, `COLI_VK_CHAIN=0`
keeps the expert tier and runs the dense layers on the CPU. On an integrated GPU,
try both: on a laptop with an Intel Iris Xe (Core i7-1355U), Qwen3.6 decoded
2.1 tok/s on the CPU, 1.7 to 1.9 with Vulkan, and 2.1 with the dense chain off.

On a discrete GPU the setup builds Vulkan for every engine (CUDA first, where
the engine has it and the toolkit is installed), with the dense layers on the
card. That is the case the design is for. On an RTX PRO 4000 (24 GB, machine D)
Qwen3.6-35B-A3B decodes at 92.9 tok/s and reads a prompt at 2,076, OLMoE at
299.4 and 6,867 ([the table](#three-backends-on-one-machine)). A model larger
than the card keeps the experts the card cannot hold in a host pool in RAM, and
in every step the CPU computes those while the card computes its own, in the
same frame: Qwen3.8-Flash-Next IQ2_XS (68 GB) decodes at 50.6 tok/s there
([vulkan.md](docs/vulkan.md#the-routed-experts-in-the-frame-vk_dmoeh)). A user measured Qwen3.6 at 17 to 19 tok/s on a
Tesla V100 16 GB ([#1852](https://github.com/JustVugg/colibri/issues/1852)).
Numbers from your card are welcome.

**Cards without Resizable BAR** now work. Such a card (every Turing card,
Ampere cards on their launch firmware, older AMD cards with the option off)
lets the CPU write only about 256 MB of its memory directly; colibri now copies
the weights in through a staging buffer, on its own. The path is tested by
forcing it and by emulating the small window on three devices, and it costs
nothing measurable on the 780M; it has not been measured on a card without
Resizable BAR ([vulkan.md](docs/vulkan.md#memory-placement-without-resizable-bar)).

CI checks every engine's Vulkan path against the CPU's tokens on a software
driver. The GPU adds numbers in a different order, and keeps some activations
in f32 where the CPU rounds them, so a long answer can drift from the CPU's by
a word ([vulkan.md](docs/vulkan.md#the-other-engines)).

### CUDA: NVIDIA cards

The setup builds CUDA on Linux when the CUDA toolkit is installed, for the
engines that have a CUDA path: GLM-5.2/5.3 and Mistral-Large-4, GLM-5.3-Flash,
Inkling, Kimi K3, DeepSeek V4 Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
Qwen3.8-Flash-Next, and Qwen3.6 with the models it runs; OLMoE and the decision
engines build with `make <engine> CUDA=1`. On
Windows the CUDA engine is a separate DLL ([windows.md](docs/windows.md)), and
every release ships it built: `colibri-<version>-windows-x86_64-cuda.zip` has
`coli_cuda.dll` (cards of compute capability 8.0 and newer) and the colibri,
qwen36 and kimi_k3 engines that load it, with DeepSeek V4's own CUDA DLLs. Unpack it
over the main archive and the setup picks CUDA.

- **Every layer on the card** for Qwen3.6, Qwen3.8 and OLMoE: the dense layers,
  the attention and the routed experts the card holds run as one chain, and the
  experts it does not hold run on the CPU. On an RTX PRO 4000,
  Qwen3.6-35B-A3B UD-Q4_K_M decodes at 104.8 tok/s and reads a prompt at 3,491,
  OLMoE at 354.6 and 10,418 ([the table](#three-backends-on-one-machine)).
- **A routed-expert tier on the card for every engine** (`cu_tier.h`), and the
  dense matrices on it for DeepSeek V4, V4.1, Kimi K3, GLM-5.3 and MiMo
  (`cu_dense.h`).
- **A GGUF's blocks on the card** (`cuda_bd.cuh`): every ggml block type of 32
  weights or more, each row as the file has it; a prompt goes through the
  tensor cores ([gguf.md](docs/gguf.md)).
- **The VRAM expert tier** keeps the hottest experts on the card, chosen from
  measured routing; misses compute on the CPU at the same time. Qwen3.6 on two
  8 GB cards (RTX 3070 and Quadro RTX 4000) decoded 11.3 tok/s with a warm
  history ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md)); GLM-5.2 on six
  RTX 5090 with every expert resident, 9.0-9.2 tok/s
  ([benchmarks.md](docs/benchmarks.md)); DeepSeek V4 Flash on an RTX 5080,
  1.5-1.6 tok/s and a 3,324-token prompt in 90 s
  ([deepseek-v4.md](docs/deepseek-v4.md)).
- **Qwen3.6's DeltaNet layers on the card** (`Q36_DN_GPU=1`,
  opt-in). Each of Qwen3.6's 30 DeltaNet layers used to copy its data between
  the card and the CPU four times per token; now a decode token runs the whole layer
  on the card, with its recurrent state kept in VRAM. On an RTX 3070 with the
  dense layers in VRAM: 25.4 to 30.0 tok/s
  ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md#the-deltanet-layer-on-the-card-q36_dn_gpu1)).
- **Older cards.** If the CUDA toolkit no longer compiles for your card (CUDA
  13 and a V100, in [#1852](https://github.com/JustVugg/colibri/issues/1852)),
  the setup sees it before building and uses the card through Vulkan, saying
  why; a CUDA 12.x toolkit brings the CUDA path back.
  DeepSeek V4's CUDA tier also builds for Pascal and Turing
  (`CUDA_ARCH=portable-pre-ampere NO_TC=1`).

All of it: [docs/cuda.md](docs/cuda.md).

### Apple Silicon

A Metal backend does the expert math on the unified-memory GPU for several
engines ([docs/metal.md](docs/metal.md)). The release's macOS archive has
`colibri`, `inkling` and `kimi_k3` built with it: `COLI_METAL=1` (`K3_METAL=1`
for Kimi K3) turns it on, and without it they run on the CPU. From source,
build with `METAL=1`; the one-step setup builds for the CPU.

<a id="system-one-mode-ask-a-closed-question"></a>

## System One: a decision with a probability

Most of what people ask a model for is a choice, not a paragraph: which queue,
which verdict, yes or no. `POST /v1/systemone` takes a state (text or JSON) and
typed questions, and answers each one with the probability of every allowed
option and a confidence. Nothing is generated, so no answer can fall outside
your list, and "the model is not sure" is a number you can put a threshold on.

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "340 lines, 8 files, no tests. CI is green but nothing covers that path.",
  "questions": {
    "review": {"type": "choice", "instructions": "What should the reviewer do?",
               "criteria": {"merge": null, "request changes": null, "close": null}},
    "risky":  {"type": "noul", "instructions": "Is this change risky?"}}}'
```

A `choice` comes back with the chosen label, a probability for every label and a
`confidence` from 0 (flat) to 1 (certain); a `noul` with the probability of yes;
a `score` with the expected level.

Who answers:

- **Any chat model colibri runs**, by scoring: it reads the probability of each
  option instead of writing an answer. Many questions about one document read
  the document once: on Qwen3.6, four questions about one document came back
  5.7x faster than generating the same answers on the same CPU box.
- **Three decision models**, natively, in one forward pass with the calibration
  their authors fitted: [Laya](docs/laya.md) (Convai Innovations),
  [GLiNER2.5-Decide](docs/gliner_decide.md) (fastino) and [Clef](docs/clef.md)
  (Cloudflare; it also chats). Their sizes and speeds are in
  [the decision models table](#which-model-for-my-machine).

**Switching from Jev.** The request and the reply are those of TypeSafe's Jev
API, so a Jev client switches to colibri by changing its base URL and nothing
else: `TYPESAFE_BASE_URL=http://127.0.0.1:8000` (the key it already sends is
accepted by a server started without `COLI_API_KEY`). The two official SDKs,
unmodified, are tested against `coli serve`.

The same mode is in the terminal (`/decide merge | request changes | close` in
`coli chat`) and on the dashboard's System One page. The request and reply in
full, the scoring rules and where it does not help:
[docs/systemone.md](docs/systemone.md).

## The dashboard

`coli web` opens it, and so does the one-step setup: the chat, the System One
page, the Brain and the Profiling page, in a light or a dark theme.

### The chat UI

`coli ui` opens the new chat next to a running `coli serve`: reasoning in its own block,
pictures for models with a vision tower, web search, the expert map, a live monitor, and
coding agents opened already pointed at colibri. Seven languages. See [ui/README.md](ui/README.md).

<p align="center">
  <img src="docs/media/ui/ui-chat.png" width="900" alt="the chat UI: a question, the reasoning folded, the answer, and its speed">
</p>
<p align="center"><em>LFM3-VL-2B on an i5-13500's CPU, 32 tok/s.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-monitor.png" width="900" alt="the monitor: the model's state, its speed, the tokens written, the prompt, the engine's CPU and RAM">
</p>
<p align="center"><em>The <strong>monitor</strong> while LFM3-VL-2B writes: 31.6 tok/s, the prompt read in 0.1 s, 2.1 GB of RAM.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-experts.png" width="900" alt="the chat with the expert map open: a cell per expert in each of OLMoE's 16 blocks">
</p>
<p align="center"><em>OLMoE with the <strong>expert map</strong> open beside the chat: a cell per expert in each block, white when chosen in this step,
amber when used in this answer.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-systemone.png" width="900" alt="the System One page: a pull request read once, a probability for every allowed answer, and how sure the model is">
</p>
<p align="center"><em><strong>System One</strong>: give the model a document and the only answers it may pick. Here Qwen3.6-35B on an RTX PRO 4000
reads a pull request that breaks a cache's size limit: <strong>request changes at 81%</strong>, entropy 0.56 (unsure), 98 tokens read, 0 generated.</em></p>

The **Profiling** page shows where each turn spends its time, phase by phase,
with the last 30 turns as a trend.

## Use it from other apps

`coli serve` (which the setup starts for you) is one server with several APIs:

- **OpenAI-compatible**: `/v1/chat/completions`, `/v1/completions` and
  `/v1/models`, with streaming, JSON replies, stop sequences and logprobs;
- **Anthropic-compatible**: `/v1/messages`, so Claude Code and the Anthropic
  SDKs work against it;
- **tool calling** on every chat engine except Inkling and OLMoE, each in its
  model's native format ([the per-engine table](docs/api.md#tool-calling-support));
- **images in** on GLM-5.3-Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
  Qwen3.8-Flash-Next, Qwen3.8-27B, LFM3-VL and Mistral-Large-4 (from a GGUF, with
  the `mmproj` file next to it): a path in a `coli chat` message, an
  attachment in `coli web` or `coli ui`, or an `image_url` part;
- **documents in** on every chat engine: `/file PATH` in `coli chat` (or
  `coli chat --file PATH`) sends a text file's or a PDF's text with the next
  message. Only a file named that way is read, never a path inside a message;
  it must be a regular file with a text suffix or `.pdf`, within 64 MiB and
  2 million characters. A PDF is parsed in a separate process with a time and
  memory limit, by `pdftotext` (poppler) or `pypdf`;
- **pictures out** with Qwen-Image-2.1 on `POST /v1/images/generations`,
  and drawn inside the terminal by `coli chat`
  ([qwen-image.md](docs/qwen-image.md));
- **decisions** on `POST /v1/systemone` ([above](#system-one-a-decision-with-a-probability));
- **several conversations at once** on every text engine: `coli serve
  --kv-slots N` keeps up to 16, each with its own cache, and decodes their next
  tokens together ([api.md](docs/api.md#isolated-kv-contexts)).

Coding CLIs and editors connect as to any OpenAI-compatible provider: base URL
`http://127.0.0.1:8000/v1`, the model id `coli status` prints, any non-empty key
([docs/api.md](docs/api.md#connect-a-coding-cli-or-editor)).

## How it works

<p align="center">
  <img src="docs/media/token-path.png" width="880" alt="route, union, place, overlap, learn">
</p>

Every layer of every token walks the same five steps: route, union, place,
overlap, learn. The design goal is that **placement only ever decides speed**:
the router's decisions and the weights' precision are the same whether an
expert answered from VRAM, from RAM or from disk.

<p align="center">
  <img src="docs/media/tiers.png" width="880" alt="VRAM, RAM and NVMe as three tiers of expert residency">
</p>

- **A JIT for weights.** A compiler JIT never compiles the whole program: it
  watches what runs and compiles the hot paths. colibri makes the same bet
  about weights. Measured routing heat decides which experts earn VRAM, RAM or
  disk: a per-layer LRU cache, plus a pinned hot set learned from your own
  conversations (`.coli_usage`, updated every turn). colibri gets faster the
  more you use it. It works because routing has measurable structure (the
  [expert atlas](https://github.com/JustVugg/colibri/issues/175)).
- **Never wait for the disk twice.** An expert's three matrices are read in one
  `pread`; a pool of loaders reads the missing experts while the resident ones
  compute; a batch of positions reads each expert once; a router-lookahead
  thread can prefetch the next layer (GLM-5.2's routing is 71.6% predictable
  one layer ahead). `DIRECT=1` (O_DIRECT) is often a large win on fast NVMe drives and
  neutral or worse on others: measure it on yours ([tuning.md](docs/tuning.md)).
- **More than one SSD.** `COLI_MODEL_MIRROR=/second/glm52_i4 ./coli chat --model /fast/glm52_i4`
  reads from a copy on a second drive. Two NVMe drives on independent
  controllers measured +37.5% decode; a partial mirror on a smaller drive works
  too ([multidisk.md](docs/multidisk.md)).
- **From a laptop to a rack.** On a 25 GB laptop every expert streams from
  disk, slowly and correctly; on a large host every expert is resident
  (`CUDA_EXPERT_GB=auto PIN_GB=all`) and the disk drops out of decoding.
  `COLI_NUMA=1` spreads the resident weights over the memory controllers of a
  multi-socket host, and a local cluster mode runs routed experts on other
  machines ([cluster.md](docs/cluster.md)).
- **A faithful model.** Every engine is checked in CI against its model's
  reference implementation on a tiny fixture. GLM-5.2's MLA attention keeps a
  compressed KV state (576 floats per token instead of 32,768, 57x smaller)
  that survives restarts, so a conversation reopens with no prompt to read
  again.
- **Speculation that earns its keep.** GLM-5.2's int8 MTP head drafts 2.2-2.8
  tokens per forward when it pays; Qwen3.8-Flash-Next's MTP head, on by default, adds
  16-20% with the same output, and prompt lookup 6-7% on code edits. Qwen3.6's
  head, on by default, takes its decode from 99.7-104.5 to 115.8-120.1 tok/s on
  CUDA and from 83.2-83.8 to 99.9-109.3 on Vulkan (an RTX PRO 4000). DeepSeek
  V4.1's DSpark head drafts as deep as its confidence says, and a gate skips the
  drafts that cannot pay. Where drafting costs more than it saves (DeepSeek V4)
  it stays off ([speculative.md](docs/speculative.md),
  [tuning.md](docs/tuning.md#speculation-and-reproducibility)).

The engine is one C file per model family (`c/colibri.c` for GLM-5.2) over
shared headers, with no BLAS and no Python at runtime: Python runs only the
setup, the launcher, the converters and the API gateway.

<a id="what-it-achieves"></a>

## Benchmarks

<p align="center">
  <img src="docs/media/ladder.png" width="880" alt="measured GLM-5.2 decode speed by hardware class">
</p>

The same engine and the same int4 container: the hardware only changes where
the experts live. GLM-5.2 decode, from [the full tables](docs/benchmarks.md):

- **6x RTX 5090, every expert resident:** 5.8-6.8 tok/s, 9.0-9.2 with selective
  NUMA interleave ([experiment log](docs/experiments/glm52-6x5090-2026-07-12.md));
- **128 GB, CPU only** (Ryzen AI Max+ 395): 1.83 tok/s warm
  ([#200](https://github.com/JustVugg/colibri/issues/200));
- **a single RTX 5070 Ti laptop-class box:** 1.07 tok/s
  ([#273](https://github.com/JustVugg/colibri/issues/273));
- **the 25 GB laptop where this started:** 0.05-0.1 tok/s cold, the honest
  floor.

### Three backends on one machine

An i5-13500 with 62 GB of RAM and an RTX PRO 4000 Blackwell SFF (24 GB, 70 W),
each model served by `coli serve`: a fresh 450-token prompt, then a 128-token
streamed answer, the request's HTTP included; the better of two runs, tok/s.

| GGUF | CUDA prompt | CUDA decode | Vulkan prompt | Vulkan decode | CPU prompt | CPU decode |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_M | 3,491 | 104.8 | 2,076 | 92.9 | 122.6 | 13.9 |
| LFM3-VL-2B Q4_K_M | 12,317 | 235.1 | 8,174 | 214.1 | 286.5 | 34.5 |
| OLMoE-1B-7B-0125-Instruct Q4_K_M | 10,418 | 354.6 | 6,867 | 299.4 | 279.9 | 47.4 |
| LFM3-VL-2B F16 | 11,524 | 103.4 | 7,767 | 99.3 | 49.7 | 6.4 |
| Qwen3.8-Flash-Next IQ2_XS (68 GB: the experts the card cannot hold stay in RAM) | 217.1 | 51.4 | 214.3 | 50.6 | 38.3 | 9.3 |

### Large models on the same machine

Machine D again, each model from its published GGUF through `coli serve`: what
neither the card nor the RAM holds comes from the two NVMe drives. Tokens per
second, from each model's page:

| GGUF | size | backend | prompt | decode |
|---|---:|---|---:|---:|
| Inkling-Small UD-IQ2_XXS | 77 GB | Vulkan | 15.1-33.1 | 10.92-11.53 ([vulkan.md](docs/vulkan.md)) |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | Vulkan | 8.2 | 7.8 ([gguf.md](docs/gguf.md)) |
| DeepSeek V4 Flash 0731 UD-IQ2_XXS | 85 GB | Vulkan | 19.7-20.4 | 6.18-6.25 ([vulkan.md](docs/vulkan.md)) |
| DeepSeek V4.1 Flash UD-IQ1_S | | Vulkan | 31.8 over 3,403 tokens | 5.01-5.29 ([deepseek-v41.md](docs/deepseek-v41.md)) |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | Vulkan | 9.3 | 2.92-3.40 ([vulkan.md](docs/vulkan.md)) |
| Muse Spark Open UD-IQ1_S | 176 GB | Vulkan | 5.0-5.3 | 1.55-1.58 ([qwen36.md](docs/qwen36.md#muse-spark-open)) |
| Mistral-Large-4 UD-IQ1_S | 233 GB | CUDA | 240 tokens in 66-82 s | 1.34-1.36 ([mistral-large4.md](docs/mistral-large4.md)) |
| GLM-5.2 UD-IQ1_S | 202 GB | Vulkan | | 0.633-0.658 ([gguf.md](docs/gguf.md)) |
| Kimi K3 UD-IQ1_S | 594 GB | Vulkan | 31 tokens in 46.5 s | 0.349 ([gguf.md](docs/gguf.md)) |

### Long contexts and agents

- **A 256k context at the speed of 64k.** Qwen3.8-Flash-Next IQ2_XS on the CUDA
  chain of machine D, at a context of 262,144 tokens: prompt 15.6 -> 149 tok/s,
  decode 9.6 -> 45.7 (the RAM plan at one prompt segment, K/V in float16 on the
  card; at 65,536 it reads 188 and decodes 48.4) ([qwen38.md](docs/qwen38.md)).
- **An agent's turns read only what is new.** A short request between two turns
  (an agent asking for the conversation's title) parks the conversation instead
  of taking its state, on every engine (`COLI_PARK`). Hermes Agent's second turn
  on Qwen3.8-Flash-Next, 14,810 tokens: 86 s -> 4.9 s
  ([qwen38.md](docs/qwen38.md#an-agents-turns)).
- **KV caches in float16**: GLM-5.3 at 131,072 tokens holds 11.9 GB instead of
  23.9 ([CHANGELOG](CHANGELOG.md)).

Quality is measured, not assumed: the int4 container's cost and the
quantization ablations are in
[benchmarks.md](docs/benchmarks.md#quality-benchmark). To add your machine,
follow [the benchmark protocol](docs/benchmarking.md) and open an issue with
the numbers.

## Install by hand

<a id="1-get-colibri"></a>

**1. The program.** Take the archive for your platform from
[Releases](https://github.com/JustVugg/colibri/releases) (Linux x86_64, macOS,
Windows; no compiler needed, only [Python 3](https://www.python.org/downloads/)
for the launcher and the API) and unpack it, then `python3 coli info`. The Linux
and Windows engines have Vulkan built in, with their `shaders/` beside them, and
the macOS ones Metal; for an NVIDIA card on Windows add the CUDA archive. Or build
from source with `gcc` (or clang) and OpenMP:

```bash
git clone https://github.com/JustVugg/colibri && cd colibri/c
./setup.sh                                # checks gcc/OpenMP, builds, self-tests
make qwen36 VK=1                          # one engine, here with Vulkan (CUDA=1 for CUDA)
```

<a id="2-get-the-model"></a>

**2. A model.** Any download in [the tables above](#which-model-for-my-machine):
the setup's ids map to Hugging Face repositories, and each model's page has the
download and conversion command. For GLM-5.2 use the group-scaled (gs64)
container with the int8 MTP head,
[`mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp`](https://huggingface.co/mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp)
(429 GB), or [`Justvugg/GLM-5.3-colibri-int4-g64`](https://huggingface.co/Justvugg/GLM-5.3-colibri-int4-g64)
for GLM-5.3 (419 GB, no MTP head). Not the older per-row int4 mirrors: they
measure about 9 points worse on quality and caused the looping answers of
[#455](https://github.com/JustVugg/colibri/issues/455). `./coli convert --model
/nvme/glm52_i4` builds the same container from the FP8 release, shard by shard,
without ever needing its 756 GB on disk at once. How to check the MTP head and
the rest: [quickstart.md](docs/quickstart.md#3-get-the-model). A GGUF you
already have needs no conversion: `./coli import` its first file
([above](#from-a-gguf)).

<a id="3-run-it"></a>

**3. Run it.** From `c/` in a source checkout, or from the unpacked release.
The launcher reads the model's `config.json` and picks the engine and its chat
template, so the commands are the same for every model:

```bash
./coli chat  --model /nvme/qwen36          # chat in the terminal
./coli web   --model /nvme/qwen36          # API + dashboard, opens a browser
./coli serve --model /nvme/qwen36          # API + dashboard, no browser
./coli plan  --model /nvme/qwen36          # where the model will live: VRAM, RAM, disk
./coli doctor --model /nvme/qwen36         # read-only check: is everything ready?
./coli tune  --model /nvme/qwen36          # measure and save this machine's fastest safe settings
./coli import /nvme/Flint-UD-Q4_K_XL.gguf  # a GGUF: writes Flint-UD-Q4_K_XL.colibri next to it
./coli ui                                  # the chat UI, next to a running coli serve
```

On Windows a release archive ships `coli.cmd` (`coli.cmd chat --model
D:\qwen36`); from a source checkout use `py -3 c\coli`. The `.exe` files are
the engines, not the launcher. Every option and variable:
[SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Research, and how to help

colibri wants frontier models to depend less on scarce hardware and to cost
less to run. That means changing how weights are stored and moved, deciding
what lives in VRAM, RAM or storage, overlapping CPU and GPU work, and testing
new ways to decode. Nothing is kept because it is conventional, and nothing is
adopted because a microbenchmark looks fast: the deciding result is end-to-end
inference on real machines, with quality measured alongside speed. The open
questions:

| hypothesis | evidence so far | experiment still needed |
|---|---|---|
| Routing history can place experts better than plain LRU | learned pins improve repeated workloads, but can overfit a prompt | held-out, cross-session A/Bs across coding, chat, multilingual, and long-context workloads |
| Multiple SSDs can turn independent bandwidth into decode speed | two independent NVMe drives measured +37.5% decode; a slower third drive was neutral after weighted striping ([measurements](docs/multidisk.md#what-has-been-measured)) | reproduce across drive speeds, controller layouts, and cache states |
| A hardware-aware planner can approach each machine's best configuration automatically | RAM/VRAM budgets and several backends are detected today, and the setup picks the build | compare the generated plan with a controlled parameter sweep across laptops, workstations, NUMA hosts, and multi-GPU systems |
| Lossless or quality-bounded representations can reduce weight movement enough to matter | format and quantization ablations exist, with correctness/quality gates | reproduce quality, bytes moved, latency, and cost per useful token together, not compression ratio alone |
| Routing-aware speculation can pay before near-full residency | MTP and grammar drafts work, but MTP has also measured a 32% loss around 85% expert hit | map the break-even surface across acceptance, expert hit rate, batch union, and draft depth |
| CPU/GPU overlap can hide transfer and synchronization rather than merely move the bottleneck | CUDA, Metal and Vulkan wins exist, but fast CPUs, integrated GPUs and low residency can erase them | per-stage profiles and one-variable A/Bs across PCIe, unified-memory, and full-resident machines, and more discrete cards for the Vulkan tier and chain than the one measured (an RTX PRO 4000) |

Want to help? Pick a row and publish the negative results too. Record the
hardware, commit, model, exact command, prompt, cache state, throughput, time
to first token, expert hit rate, bytes read and a quality check; change one
variable, repeat, and attach the raw logs. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [the benchmark protocol](docs/benchmarking.md),
then [open an issue](https://github.com/JustVugg/colibri/issues/new). A
well-controlled failure is worth more here than an unexplained fast number.

## Documentation

| topic | doc |
|---|---|
| The one-step setup and the manual install, every platform | [quickstart.md](docs/quickstart.md) |
| Setting up through an AI assistant, and the MCP server | [AI_SETUP.md](docs/AI_SETUP.md), [MCP_SERVER.md](docs/MCP_SERVER.md) |
| The API: OpenAI, Anthropic, tools, KV slots, dashboard | [api.md](docs/api.md) |
| System One and the decision models | [systemone.md](docs/systemone.md), [laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md), [clef.md](docs/clef.md) |
| GGUF files: the architectures, the two modes, what each engine does with the blocks | [gguf.md](docs/gguf.md) |
| The models on the Qwen3.6 engine (Flint, Muse Spark Open, LFM3-VL) and Mistral-Large-4 | [qwen36.md](docs/qwen36.md), [mistral-large4.md](docs/mistral-large4.md) |
| The chat UI (`coli ui`) | [ui/README.md](ui/README.md) |
| Vulkan: the expert tier, the dense chain, cards without Resizable BAR | [vulkan.md](docs/vulkan.md) |
| CUDA, and Qwen3.6's CUDA tier | [cuda.md](docs/cuda.md), [qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md) |
| Apple Silicon, Windows | [metal.md](docs/metal.md), [windows.md](docs/windows.md) |
| Tuning, the learning cache, prefetch | [tuning.md](docs/tuning.md) |
| Speculative decoding: the MTP heads, prompt lookup, the gate | [speculative.md](docs/speculative.md) |
| Several SSDs, several machines | [multidisk.md](docs/multidisk.md), [cluster.md](docs/cluster.md) |
| Benchmarks and how to measure | [benchmarks.md](docs/benchmarks.md), [benchmarking.md](docs/benchmarking.md) |
| Every option and environment variable | [SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Grammar-forced drafts, and the experimental embedding ABIs | [grammar-draft.md](docs/grammar-draft.md), [segment-runtime.md](docs/segment-runtime.md), [edge-runtime.md](docs/edge-runtime.md) |

## Repo layout

```
start-here.sh, START-HERE.bat   the one-step setup (Linux and macOS, Windows)
Makefile                        root build/check entry point
c/
├── colibri.c             GLM-5.2/5.3, Mistral-Large-4  (make glm)
├── glm53.c               GLM-5.3-Flash  (make glm53)
├── inkling.c             Inkling  (make inkling)
├── kimi_k3.c             Kimi K3  (make kimi_k3)
├── deepseek_v4.c         DeepSeek V4 Flash  (make deepseek-v4)
├── deepseek_v41.c        DeepSeek V4.1 Flash  (make deepseek_v41)
├── mimo.c                MiMo-V2.6 Flash and Pro  (make mimo)
├── qwen38.c              Qwen3.8-Flash-Next  (make qwen38)
├── qwen36.c              Qwen3.6, Qwen3-Coder, Qwen3.8-27B, Flint, Muse Spark,
│                         LFM3-VL, Clef  (make qwen36)
├── olmoe.c               OLMoE  (make olmoe)
├── qwenimage.c           Qwen-Image-2.1  (make qwenimage)
├── laya.c                Laya  (make laya)
├── gliner_decide.c       GLiNER2.5-Decide  (make gliner_decide)
│
├── st.h, quant.h, idot.h        safetensors reads, container decoders, integer kernels
├── expert_ffn.h, expert_store.h routed-expert kernel and streaming expert cache
├── tok.h, json.h, compat.h      tokenizer, JSON, Windows/macOS shims
├── route_trace.h, kv_prefix.h   routing telemetry (.coli_usage), KV prefix reuse
├── gguf.h, park.h               GGUF reader, a conversation parked between an agent's turns
├── decide_serve.h               the decision engines' side of System One
│
├── backend_cuda.*, cu_tier.h, cuda_chain.cu   optional CUDA tier and chains (CUDA=1)
├── backend_metal.*       optional Metal tier  (METAL=1)
├── backend_vulkan.*, vk_tier.c, vk_chain.c   optional Vulkan tier and dense chain (VK=1)
│
├── coli                  user-facing CLI
├── setup_*.py            the one-step setup: hardware, catalog, downloads, flow
├── mcp_server.py         the MCP server (coli mcp)
├── openai_server.py      OpenAI- and Anthropic-compatible HTTP gateway
├── resource_plan.py      RAM/VRAM planner behind coli plan and coli doctor
├── tools/                conversion, fixtures and benchmarks
└── tests/                dependency-free C and Python tests
ui/                       the chat UI (coli ui)
web/                      the dashboard (a pure API client)
desktop/                  Tauri desktop shell around the dashboard
docker/                   container images
docs/                     reference docs, experiments, media
site/                     the website
```

**One `.c` per model family, over shared single headers.** An engine owns its
architecture and nothing else; anything two engines both need lives in a header
they both include, so a fix reaches all of them at once. From the repository
root, `make`, `make check` and `make clean` delegate to the engine Makefile.

## Supporting the project

colibri started as a one-person project on a 12-core laptop with 25 GB of RAM;
today its numbers come from a community of real machines. If it is useful to
you:

- star the repository and share it;
- open issues with benchmark numbers from your hardware: datapoints move this
  project more than anything else;
- join the [Discord community](https://discord.gg/RXV83nSZdk) to discuss
  experiments, hardware results and research directions;
- reach out through GitHub issues to sponsor development or donate hardware.

## Why "colibrì"

The hummingbird weighs a few grams, hovers in place, and visits a thousand
flowers a day. This engine keeps a 744-billion-parameter giant alive on
hummingbird rations: 25 GB of RAM, twelve CPU cores, and a lot of disk patience.

## Acknowledgements

colibri is an engine; the minds it runs are a gift. Thank you to the teams who
release their weights in the open: **Z.ai** (GLM), **Moonshot AI** (Kimi),
**Alibaba Qwen**, **DeepSeek**, **Xiaomi** (MiMo), **Thinking Machines**
(Inkling), **Allen AI** (OLMoE), **Convai Innovations** (Laya), **fastino**
(GLiNER2.5-Decide) and **Cloudflare** (Clef); to the people who publish
converted containers; and to every contributor who benchmarked, bisected,
replicated an atlas run or sent a patch. Third-party code in this repository
and its licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The project's expert placement, compression, and routing experiments also build
on ideas and evidence from the following open research and systems work:

- [REAP](https://github.com/CerebrasResearch/reap) and
  [EASY-EP](https://github.com/RUCAIBox/EASYEP) for output-aware and
  domain-specific expert importance.
- [SERE](https://github.com/JL-Cheng/SERE) for similarity-based expert
  re-routing, and [ReMoE](https://github.com/BUAA-OSCAR/ReMoE) for
  cache-locality-aware router fine-tuning.
- [MC-SMoE](https://github.com/UNITES-Lab/MC-SMoE) for routing-guided expert
  merging and compression.
- [MoBE](https://github.com/inclusionAI/MoBE) and
  [D²-MoE](https://github.com/lliai/D2MoE) for shared expert bases and
  low-rank expert deltas.
- [HybriMoE](https://github.com/PKU-SEC-Lab/HybriMoE) for hybrid CPU/GPU expert
  scheduling, [ScMoE](https://arxiv.org/abs/2404.05019) for overlapping expert
  communication with computation, and
  [OD-MoE](https://arxiv.org/abs/2512.03927) for distributed on-demand expert
  loading.
- [vLLM](https://github.com/vllm-project/vllm),
  [llama.cpp](https://github.com/ggml-org/llama.cpp), and
  [kTransformers](https://github.com/kvcache-ai/ktransformers) for the open
  inference systems and expert-offload work that make comparisons reproducible.

The engine also stands on concrete engineering work, not only ideas. Each of
these is used or reimplemented in the tree today:

- [safetensors](https://github.com/huggingface/safetensors): the container
  every engine reads (`c/st.h`), including its fp8 and I64 dtypes.
- [tiktoken](https://github.com/openai/tiktoken): `c/tok.h` reimplements its
  `byte_pair_encode` exactly, merging the adjacent pair whose concatenation has
  the lowest vocab id, so a tiktoken-derived vocabulary needs no merges list.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): the GBNF grammar subset
  in `c/grammar.h` follows its syntax and its set-of-stacks PDA, and the Metal
  path borrows its `newBufferWithBytesNoCopy` residency trick.
- [vLLM](https://github.com/vllm-project/vllm): the reference for output
  semantics the engine matches position by position (e.g. where the final norm
  lands relative to the LM head).
- [transformers](https://github.com/huggingface/transformers): the oracle:
  CI reproduces a random-init model token for token against it.
- [DietGPU](https://github.com/facebookresearch/dietgpu): the GPU ANS codec
  behind the experimental compressed expert tier (`COLI_ANS`).
- [rocWMMA](https://github.com/ROCm/rocWMMA): the HIP backend maps CUDA's
  `nvcuda::wmma` fragment/mma_sync API onto it (`c/backend_gpu_compat.h`), which
  is what lets one .cu source compile for both vendors.

## License

Apache 2.0, Copyright 2026 Vincenzo Fornaro. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Each model keeps the licence its authors gave it (GLM-5.2 weights are released by Z.ai under MIT; Qwen-Image-2.1 is for non-commercial use only).
