# Kimi K3.1 Pro r27 kernel comparison

## Completed r27.3 test and r27.4 defaults

The [24 speed runs and three quality runs](r27.3-results.csv) used the same
Windows executable shipped in r27.4, SHA-256
`64a4c4af01a51c03468cf7042e364c4a7b5017587d9999712673436bb2567055`.
Each profile generated 836 Python, 1,024 TypeScript and 2,048 MiniSQL
tokens on a Ryzen 9 7950X3D, 192 GiB DDR5 and one RTX 4090. Each NVMe
held a complete copy. The totals exclude startup, prefill and verification.

| Profile | Decode s | tok/s | Gain over control | Read wait ms/token | SSD GB/token |
|---|---:|---:|---:|---:|---:|
| control | 2,742.971 | 1.4247 | — | 49.0 | 12.415 |
| A | 2,716.685 | 1.4385 | +0.97% | 49.7 | 12.418 |
| B | 2,678.561 | 1.4590 | +2.40% | 34.4 | 12.564 |
| C | 2,680.348 | 1.4580 | +2.34% | 40.1 | 12.543 |
| **D** | **2,672.798** | **1.4621** | **+2.63%** | **37.0** | **12.564** |
| E | 2,723.160 | 1.4351 | +0.73% | 51.5 | 12.411 |
| F | 2,736.348 | 1.4282 | +0.24% | 51.1 | 12.390 |
| G | 2,727.116 | 1.4330 | +0.58% | 52.8 | 12.393 |

D led Python and MiniSQL. C led TypeScript. D finished 5.763 seconds
ahead of B overall in this single pass. Adaptive I/O changed read waits
and traffic between runs, so these results measure the whole decode path.
All 24 text hashes matched r25. D also matched the full FP32 hashes for
Python (996 rows), TypeScript (1,178) and MiniSQL (2,257). r27.4 selects
D with eight dense rows in the PowerShell launcher. Use `-MxKernel A` for
the r27.3 launcher profile.

## Reproduce the comparison

Extract into a new directory. Keep the existing installation and any older
benchmark directory intact. Use Windows, Zen 4, Python 3.10+, the four full
mirrors, DSpark and an existing matching dense cache. Close the model server
before a run. The runner disables shard copying and usage saves and opens the
dense cache read-only. It never writes launcher settings.

## Start from the extracted directory

For a focused comparison run `RUN-R27-A-G.cmd`. It runs six speed jobs and
three FP32 checks, about 2½ hours on this host. A was the r27.3 default.
G had the lowest median time on a single warm expert with both input sizes
in a local [CPU run](mx-zen4.txt). Its advantage was much smaller on 16
experts. The full model's 32-token Python smoke test matched between A and G,
including all 193 rows of logits. In the full run both trailed D.

~~~powershell
.\RUN-R27-TESTS.cmd --dry-run
.\RUN-R27-SMOKE.cmd --profiles control A D
.\RUN-R27-TESTS.cmd
.\RESUME-R27.cmd --verify-only
.\RESUME-R27.cmd
~~~

The default matrix is 24 fresh processes, one Python, TypeScript and MiniSQL
run for each of eight profiles. At 1.4 tokens/s, allow about 7–8 hours
including the final quality runs. Use a single pass for screening. To check
the finalists, substitute their letters and repeat in alternating order.

~~~powershell
.\RUN-R27-TESTS.cmd --profiles B C D --repeat 3
~~~

From the checkout use Python with the experiment entry point and your tested
host with both DLLs beside it. The same arguments work for the packaged runner.

~~~powershell
python .\docs\experiments\kimi-k31-coding-r27\run.py --exe .\c\kimi_k3.exe --dry-run
~~~

## What changes

All eight profiles use adaptive prefetch with eight rows, eight candidates
and a limit of 64, DSpark 0.90 / 7, 28 CPU workers, four readers per volume
and initial E/F/C/D weights of 1.2/1.2/1.1/0.5. The control reproduces the
r26.3 kernel choices **on this build**. A isolates the dense change. B–G
also change the one- and two-token expert paths. Larger expert batches and
unsupported shapes keep the original arithmetic. Set `-MxKernel` and
`-I4Rows` to select the tested configuration.

| Profile | Dense INT4 cap | MXFP4 implementation |
|---|---:|---|
| control | 4 | A, existing YMM |
| A | 8 | Existing YMM |
| B | 8 | Two outputs per loop |
| C | 8 | Four independent output accumulators per input |
| D | 8 | ZMM, two separate 32-weight groups |
| E | 8 | LUT biased by 12, exact integer compensation per four bytes |
| F | 8 | Gate and up share activation loads |
| G | 8 | Eight E8M0 scales decoded together |

The original r27.2 profiles remain available. On that host every profile
used A and eight dense rows. The name base means four prefetch rows with
adaptation off. The name r27 means the r26.3 prefetch settings. Both use the
same executable. Comparing them cannot measure a kernel improvement.

## Completed r27.2 settings test

The [33 speed jobs and three quality jobs](r27.2-results.csv) used one
Windows host executable with SHA-256
`9b9c8b080b2f9bc461f30c017a45a5f2cd3edece0cbef4c841428675fb03f125`.
Each speed profile generated 3,908 tokens across three tasks. All matched
the r25 output digests. The winning profile, readers4, generated 1.4324 tok/s.
It took 2,728.338 seconds compared with 2,749.504 for r27 with three readers.
The three quality jobs matched all 4,431 FP32 rows. Diagnostic times are
excluded. These data represent a single pass on a Ryzen 9 7950X3D, 192 GiB
DDR5 and RTX 4090, with a full copy on each of four volumes.

An earlier interrupted two-pass session is separate. Its first MiniSQL
base run differed from r25 at output token 899. A subsequent diagnostic
run matched all 2,257 logit rows and the full output. The original cause
is unknown. The runner retains failed attempts and excludes the affected
profile within that session.

## Resume and quality

Logs live under docs/experiments/kimi-k31-coding-r27/bench-r27 in timestamped
directories. RESUME-R27 selects the newest speed session there. For another
session run RUN-R27-TESTS.cmd --resume "path-to-session". Keep the original
executable, DLLs and plan.json. To resume an older r27.2 session, copy only
tools/bench_kimi_k31_r27.py, the r27 experiment entry point and output-blocks.json,
RUN-R27-TESTS.cmd and RESUME-R27.cmd into the corresponding original locations.
Do not replace the binaries. The runner checks the generated plan and re-parses
the original output and engine log of each saved job.

A different generation is a failed quality check. The runner keeps the
numbered .out, .log and .failed.json, excludes the entire affected profile
from selection, and continues the rest of a speed matrix. The 256-byte
reference block hashes localize output differences without changing the
published whole-output digest. EXIT 2 means the matrix finished with exclusions.
Setup or runtime failures and explicit quality mismatches stop with EXIT 1.
Interrupted sessions can resume. A successful retry preserves earlier failures.

Speed ranking uses total generated tokens divided by total decode seconds,
excluding startup, prefill and FP32 verification. At least two eligible
profiles must complete all three tasks. The fastest then runs SQL, Python
and TypeScript again with full FP32 dumps. The runner checks all 4,431 rows
against r25 and retains failed dumps. A failing finalist is excluded. Smoke,
short, partial and standalone quality runs never select settings.

Open summary.log and progress.log for status and results.csv for measured runs.
After verification, recommendation.txt gives a PowerShell command.
recommendation.ps1 defines a KimiSettings hashtable without applying it.
From an unpacked r27.3 or newer folder, dot-source the file and pass @KimiSettings
to the launcher when ready. Older recommendations generated by r27.2 smoke
or quality sessions should be ignored.

## CPU checks

~~~powershell
$env:OMP_NUM_THREADS = '28'
.\test_k31_decode.exe
.\test_k31_decode.exe dense
.\test_k31_decode.exe bench
~~~

The [dense timings](dense-zen4.txt) and [MXFP4 timings](mx-zen4.txt) used 28 threads.
The tests compare every output byte, including raw gate and up outputs,
E8M0 codes 0 through 255, output tails, strides and complete waves. Dense
uses 7168 × 6144 and 3584 × 7168. MXFP4 uses both 3584 × 3072 and its reverse,
aligned and offset by seven bytes, and one or sixteen expert sets. The
larger set exceeds L3. Each measurement is the median of nine repetitions
after warm-up. Rows 0 indicates a mixture of one through eight. Microbenchmarks
do not establish full-model throughput.
