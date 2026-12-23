# Kimi K3.1 Pro r32 · VRAM and CPU tests

This Windows prerelease keeps the r31.1 coding defaults. Use a separate
directory on the 7950X3D, 192 GiB, RTX 4090 and four-mirror machine.
The suite reads the existing dense cache and model files, disables mirror
filling and writes logs under `bench-r32`. Model weights are separate.

## Prerelease validation

[Seven full-checkpoint checks](validation.csv) matched the reference
text and FP32 hashes over 5,002 rows. The six short generations used
32 output tokens each with FP32 capture. C++ decode took 19.103 s on
stock, 18.710 s on sh32 and 17.561 s on autoI. Python took 24.043,
23.619 and 24.441 s respectively. Stock had the shortest wall time on
both tasks. These single diagnostic runs include cold startup, capture
and logging. The full speed comparison is pending.

On C++, autoI placed all 92 shared triples and issued 736 overlapped
calls. Sh32 issued 256. AutoI kept 17.33 GiB of resident weights and
2.39 GiB free after upload. The larger shared allocation displaced
attention weights. Logical dense weight reads on CPU grew from 112.3
to 118.9 GB for this reply, even though the shared part moved to CUDA.
The batched router avoided 368 second passes (4.73 GB of logical reads).
The CPU routed experts still accounted for 543.35 GB of weights.

The longer autoI check matched the published r31 text and all 3,601 FP32
rows. It used GPU DSA on 35,736 rows, returned 242 activation slots and
lent 12 slots to KV as capacity grew from 3,538 to 7,076. Two partial
rollbacks replayed seven accepted updates. Prefill plus decode took
173.32 seconds with FP32 capture. The earlier r31 wait0 check took
161.77 seconds in a separate session. The paired long-prompt guard
is important here.

## Run the full comparison

Stop the model server, close other GPU workloads and leave at least 7 GB
of disk space free for temporary FP32 data, logs and traces. Failed checks
can leave larger dumps. From the extracted directory run

```bat
RUN-R32-TESTS.cmd
```

Budget about 10 to 11 hours at r31.1 speeds. A normal run uses 44 processes.
The first 32 compare all profiles. The remaining 12 confirm the leading
challenger and verify the recommendation. Interrupted runs keep completed
jobs. Continue the latest speed session with `RESUME-R32.cmd`. To verify
it without starting a model, use `RESUME-R32.cmd --verify-only`. To resume
a specific run, pass `RUN-R32-TESTS.cmd --resume "path-to-session"`.

Optional checks use separate diagnostic folders and never rank a profile.

```bat
RUN-R32-TESTS.cmd --dry-run
RUN-R32-TESTS.cmd --smoke --check-logits --profiles autoI sh32 stock
RUN-R32-TESTS.cmd --screen --profiles stock cpuI pack sh32 autoI
```

## Profiles

Every profile uses the r31.1 `wait0` cache, `hybrid32`, four readers per
drive and E/F/C/D starting weights 1.2, 1.2, 1.1 and 0.5. The RAM limit
is 174 GB. The CPU runs 16 pinned workers with separate SSD readers,
128-row waves and up to 16 GiB of large pages. DSpark retains cost70
and seven proposals. All runs enable the same per-family diagnostics.

| Profile | Difference from the r31.1 control |
|---|---|
| stock | Original largest-first GPU placement, kernel D, full draft snapshots |
| compact | One scratch KDA state with exact prefix replay |
| router | One BF16 router weight pass for up to eight rows |
| mxH | Four outputs with bias correction for one and two inputs |
| mxI | D for one input, H for two |
| cpuI | compact, router and mxI together |
| pack | Pack dense weights into a single GPU allocation, no shared triples |
| sh16, sh32, sh48, sh64, sh92 | Pack the specified number of shared triples first, then the largest remaining projections |
| autoDense | Calibrate and pack dense projections without shared experts |
| auto | Calibrate and pack dense projections and up to 92 shared triples |
| autoI | auto plus cpuI |
| mix32 | sh32 plus cpuI |

## VRAM placement

DSpark loads first. The target LM head has priority over other projections.
A shared expert group is the gate, up and down projections of one sparse
layer. At most one asynchronous group is in flight. Its submit and finish
surround the CPU routed experts. Each group reaches the GPU in full or
remains on the host. A failed submit or finish uses the ordinary shared
path. The benchmark excludes an incomplete set of asynchronous calls.

`-VramAuto 1` measures one representative of each eligible family, shape
and format at 1, 4 and 8 rows. A warm-up precedes three timed trials.
The weighted mean of their medians uses weights 3, 4 and 3. This mixture
is a tuning choice for the previous coding workload. Each trial compares
all CPU and GPU output bytes. A mismatch stops the process. The score is
the difference in milliseconds divided by decimal GB of weights. The
GPU timing includes transfers and synchronization. Calibration gives
no advance credit for overlap. During decode, shared GPU time measures
submit and exposed finish time. Standalone ranking cannot model SSD
contention, cache hits or the cost of evicting other matrices exactly.

`-VramPack 1` uses aligned slices and the same INT4 signed nibbles and
INT8 rows as the existing CUDA library. The LM head keeps its own tensor.
The planner subtracts 768 MiB of Windows allocation slack plus 8 MiB
from its available budget and checks free VRAM again after upload.
If the configured reserve is breached it discards those slices and
tries a smaller pool once, retaining the host weights until success.
If needed it falls back to individual allocations. A requested pool
that fell back cannot win. CUDA scratch space used after placement
can consume some of the reserve. The unchanged largest-first control
only budgets logical weight bytes. Its reported free space can already
be below the nominal 2 GiB at the end of placement.

## CPU work and memory

`-KdaCompact 1` keeps the committed first row and one full scratch state.
It records the computed decay, normalized key and value update for
intermediate draft rows. With a full acceptance it swaps pointers. With
no acceptance it keeps the committed state. A partial acceptance applies
the accepted updates in order with the original rounded multiply and FMA.
For 69 KDA layers, 96 heads of width 128 and seven drafts, the extra
state allocation drops from 3,038,773,248 to 495,157,248 bytes, saving
2.54 GB. These figures exclude the live state, conv windows and DSpark
itself. Partial rollback takes additional computation.

`-RouterBatch 1` widens the BF16 router rows once per call. The old
four-row tile required two passes at widths 5 through 8. The new
AVX-512 path keeps 32 FP32 lanes and the original reduction order.
It covers both routing and prefetch prediction. The number of avoided
second reads times 896 × 7,168 × 2 bytes estimates logical weight reads
saved. Hardware cache reuse determines the actual DRAM traffic.

MXFP4 kernel H computes four output rows with two ZMM pairs. A +12
lookup offset is cancelled independently for every group of four bytes
before conversion to float. Kernel I keeps the r31.1 D path at width one
and uses H at width two. Both preserve the original eight FMA lanes and
scale order. Wider expert batches and tails use the existing exact kernel.

## Ranking and verification

The suite retains the [r31 paired procedure](../kimi-k31-coding-r31/README.md).
The C++20 order book and Python page ranges prompts reach EOS at 1,590
and 836 tokens on the reference checkpoint. Every speed job checks text
against the published reference. The highest eligible C++ decode rate
determines the challenger. Python breaks exact ties. Two more passes per
language compare it with stock, reversing order on the second pass.

The challenger must win a majority of C++ pairs, improve aggregate C++
decode and reduce total prefill plus decode time across both tasks.
A single 3,537-token C++ input with 64 generated tokens also checks
activation borrowing, KV growth and FP32 equality against stock and
the published r31 long-prompt reference.
The inherited guard permits at most 5% throughput loss on this check.
Otherwise stock is selected. Startup and FP32 capture are excluded
from speed ranking. The recommendation also shows wall time, total
startup and mean first-token latency for the paired runs.

The selected profile must then match text and full FP32 hashes on
both original tasks. A failing challenger is excluded. No settings
are applied automatically. These are reproducibility checks on fixed
inputs. They do not compile or grade the generated code.

## Output files

| File | Contents |
|---|---|
| `progress.log`, `summary.log` | Progress, exclusions, diagnostics and final decision |
| `recommendation.txt`, `recommendation.ps1` | Verified settings, paired gains and a PowerShell hashtable |
| `coding.csv`, `results.csv` | First-pass ranking and raw matrix records |
| `pairs.csv`, `context.csv` | Paired jobs and longer C++ verification |
| `vram.csv` | Weight capacity, free memory after upload and at decode end, asynchronous calls, partial rollbacks and CPU/GPU work |
| `projections.csv` | Per-family matrix count, resident count (`placed`), weight bytes, CPU/GPU calls and time |
| `calibration.csv` | Per-shape CPU and GPU measurements and milliseconds saved per decimal GB |
| `cpu.csv`, `layers.csv`, `drives.csv`, `depths.csv` | CPU waves, expert slots, SSD activity and DSpark diagnostics |
| `*.routes`, `*.replay.csv` | Verification route traces and offline cache simulations |

Dense GB counts one logical weight pass per projection invocation.
Routed weight GB is reported separately. Neither counter measures
physical DDR5 traffic. The 75 GB/s rate remains an input to the cache
and prefetch controllers. Auto placement is recalibrated each process,
so the actual allocation can differ between paired runs.
