# Kimi K3.1 Pro r25 coding benchmarks

The r25 Windows launcher changes four defaults for long code generation.
The [run plan](runs.json) records the settings changed from the r24 baseline,
in execution order. [Results for all 25 completed runs](results.csv) include
text, logit and executable SHA-256 digests.

## Long runs

Each task ran once per profile in a new process. The suite used the same
`kimi_k3.exe` and CUDA DLLs for all comparisons. Time is the CLI's
`TUNE decode` measurement in seconds, excluding program startup and prompt
processing. The rates in the last row use total tokens divided by total time.

| Task | Prompt | Generated | r24 (`base`) | Lower RAM (`long`) | r25 (`fast`) |
|---|---:|---:|---:|---:|---:|
| [MiniSQL in Python](../kimi-k31-4090-2026-11-10/long/make_requests.py) | 209 | 2,048 | 1,615.736 s | 1,551.376 s | 1,534.648 s |
| [TypeScript weighted LRU cache](ts.txt) | 154 | 1,024 | 837.515 s | 816.363 s | 797.202 s |
| [Python page ranges](py.txt) | 161 | 836 | 680.639 s | 633.394 s | 627.580 s |
| **Total** | **524** | **3,908** | **3,133.890 s** | **3,001.133 s** | **2,959.430 s** |
| **Throughput** | | | **1.2470 tok/s** | **1.3022 tok/s** | **1.3205 tok/s** |

| Parameter or measurement | r24 | Lower RAM | r25 |
|---|---:|---:|---:|
| `-DraftP` | 0.98 | 0.95 | 0.90 |
| `-DraftMax` | 3 | 7 | 7 |
| `-IoAdapt` | 0 | 1 | 1 |
| `-ReadAheadCache` | 0 | 0 | 1 |
| Throughput gain over r24 | — | +4.4% | +5.9% |
| Total prefill + decode | 3,251.390 s | 3,115.333 s | 3,069.530 s |
| Target verification steps | 1,379 | 987 | 931 |
| Accepted / proposed drafts | 2,528 / 2,589 | 2,920 / 3,095 | 2,976 / 3,253 |
| Drive reads per generated token | 13.16 GB | 11.24 GB | 11.23 GB |
| Final resident memory per run | 140.3 GB | 139.0 GB | 157.1 GB |

With a lower confidence threshold and a higher limit, DSpark proposed more
tokens. Kimi accepted a smaller fraction of them (91.5% vs 97.6%) but accepted
448 more in total. The target evaluated more tokens per step. Total decode
time fell by 174.46 s (5.6%) even though the logged wait for reads increased
on each task. Decode reads fell from about 51.45 TB to 43.89 TB across the
three tasks. These figures sum the four drive counters, each rounded to
0.1 GB. RAM bandwidth was not measured.

The lower-memory profile was within 1.4% of r25 throughput. The difference
between those profiles includes both the threshold and cache settings.
The experiment does not isolate a speed gain for each switch. Results can vary
with drive load, available memory and prompt content. Final RSS is a snapshot
at the end of decoding. All profiles used a 174 GB process budget.

## Selection and quality checks

Sixteen shorter trials used the first 320 output tokens of MiniSQL to compare
draft settings, cache reuse, adaptive I/O, shared experts on the GPU, prefetch
depth, CPU threads and fixed mirror shares. The fastest short trial (`s11-sql`)
reached 1.4214 tok/s. Its settings also won all three longer comparisons.
`-SharedDecode` and `-DraftAdapt` remain opt-in. The interrupted `s3-sql` run
was discarded and repeated as `s3b-sql`. Only completed trials appear in the CSV.

For each task the two candidates matched the r24 output and every saved
FP32 logit byte for byte. Across the three tasks that is 4,431 rows per
profile, each with 163,840 entries. The prompt contributes 524 rows. The
final end-of-sequence token in the Python run requires no next prediction.
The short trials matched the corresponding 529 rows and text prefix of the
long MiniSQL baseline. Output digests exclude the CLI timing footer.

MiniSQL and TypeScript reached the requested token limits and produced partial
files. The page-range module finished at 836 tokens out of 1,536 and passed
its ten generated unit tests. These checks cover three deterministic outputs.
They do not measure pass rates on new programming problems, stochastic sampling,
long input histories or multi-turn tool calls.

## Reproduce

The machine ran Windows 11 on a Ryzen 9 7950X3D, 192 GiB DDR5-5400 and an
RTX 4090 24 GiB. Four NVMe drives each held all 188 shards. We used 28 CPU
threads, 12 readers, initial mirror weights `1.2;1.2;1.0;0.6`, a 20 GB read-ahead
pool, a 20 GiB dense GPU budget and 2 GiB reserved. DSpark also used GPU memory.
The runner leaves the native K3.1 CPU kernels and automatic prefetch width
enabled. No pinning, usage history or shard copying was used.

Use the r25 Windows ZIP and Python 3.10 or later. Have the four complete
copies, DSpark and an existing matching dense cache ready. The example uses
a separate scratch cache and a new output directory. Allow about 50 GB of
free scratch space for the cache copy, logs and FP32 logits. The full suite
takes several hours and reads over 180 TB from the drives on this setup.

```powershell
# From the extracted r25 directory
$work = Join-Path $env:TEMP ('k31-bench-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $work | Out-Null
Copy-Item -LiteralPath 'E:\AI\Kimi-K3.1-Pro\k3_dense_cache.bin' -Destination "$work\dense.bin"
python .\docs\experiments\kimi-k31-coding-r25\bench.py `
    --exe .\kimi_k3.exe --model 'E:\AI\Kimi-K3.1-Pro' `
    --draft 'E:\AI\Kimi-K3.1-Pro-DSpark' `
    --mirrors 'F:\AI\Kimi-K3.1-Pro;C:\AI\Kimi-K3.1-Pro;D:\AI\Models\Kimi-K3.1-Pro' `
    --cache "$work\dense.bin" --output "$work\runs" --tasks sql ts py --screen
```

Omit `--screen` for the nine long runs or use `--tasks py` alone for three
page-range runs. The [runner](bench.py) uses the native CLI with `--chat`,
`COLI_TEMP=0` and `K3_THINK=0`, saves logits for prompt and decode and checks
the actual DSpark and I/O modes. It compares all candidates against the
matching baseline before writing `results.csv`. These benchmark-only settings
do not change the launcher's API defaults. See [launcher options](../../kimi_k31_4090.md#r25)
for the lower-memory profile and r24 settings.
