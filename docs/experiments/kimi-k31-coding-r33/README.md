# Kimi K3.1 Pro r33 · CUDA decode and longer inputs

The [r33.1 Windows release](https://github.com/CyberRSR/colibri/releases/tag/kimi-k31-pro-4090-r33.1)
selects `chain48` for coding on the tested Ryzen 9 7950X3D, 192 GiB DDR5,
RTX 4090 and four mirrored NVMe drives. Its executable and CUDA DLLs match
the r33 benchmark. The control uses [r32.1 settings](../kimi-k31-coding-r32/README.md).

## Paired results

[Eleven profiles](r33-coding.csv) completed both coding prompts. The C++ winner
continued to [three paired passes](r33-pairs.csv) against the control.
The first pass counts toward each total. Rates use total tokens divided
by total decode seconds.

| Task | Tokens | Control seconds | chain48 seconds | Control tok/s | chain48 tok/s | Gain |
|---|---:|---:|---:|---:|---:|---:|
| C++ | 4,770 | 3,120.701 | 3,071.697 | 1.5285 | 1.5529 | +1.60% |
| Python | 2,508 | 1,546.695 | 1,550.390 | 1.6215 | 1.6177 | −0.24% |
| Combined | 7,278 | 4,667.396 | 4,622.087 | 1.5593 | 1.5746 | +0.98% |

C++ won 3/3 pairs and Python 1/3. Combined throughput including prefill
increased by 0.92%. Mean time to first token fell from 56.216 to 55.420 s.
Including startup, total wall time fell from 5,035.601 to 4,983.684 s.
Dynamic placement kept 54–58 shared triples on the GPU with chain48
across the six speed runs. The control kept 92.

[All 36 outputs](r33-results.csv) passed the text check. Both full coding
verifications passed the FP32 check (1,831 C++ rows and 996 Python rows).
Each of four long C++ runs matched 3,601 FP32 rows, including serial and
batched DSA controls. [Long input results](r33-context.csv) show a shorter
prefill (133.9 to 131.4 s) and slower decode (35.896 to 37.175 s) on a
single paired diagnostic with FP32 capture. No chain fallback was recorded.
These checks establish reproducibility on the tested prompts only.

## Run the comparison

Unpack the Windows ZIP into its own directory. Stop the model server,
close other GPU applications and leave at least 7 GB of disk space for
temporary FP32 data, logs and traces. Failed checks can leave larger dumps.
Keep the existing model, draft, dense cache and E/F/C/D mirrors in place.
The runner disables mirror filling, opens the dense cache read-only and
writes under `bench-r33`. Run from the extracted directory.

```bat
RUN-R33-TESTS.cmd
```

The usual schedule has 36 processes. Budget approximately 8 hours at
r32.1 speeds. A failed candidate can lead to additional comparisons.
To resume the latest speed session or verify it without starting the model
use one of the following commands.

```bat
RESUME-R33.cmd
RESUME-R33.cmd --verify-only
```

For a specific session pass `RUN-R33-TESTS.cmd --resume "path-to-session"`.
Optional diagnostics run separately.

```bat
RUN-R33-TESTS.cmd --dry-run
RUN-R33-TESTS.cmd --smoke --check-logits --profiles stock chain16 route48
RUN-R33-TESTS.cmd --screen --profiles stock chain8 chain16 route16
RUN-R33-TESTS.cmd --history 16 --profiles stock chain16
RUN-R33-TESTS.cmd --history 32 64 128 --profiles stock route16
```

The optional history test uses synthetic C++ order book fixtures through
the local server protocol. It starts a fresh process for each setting,
requests 64 generated tokens and records the actual prompt length, wall
time, prefill, decode rate, text and tool hashes, active layers and mirror
fallbacks in `history.csv`. The inputs target approximately 16, 32, 64
and 128 Ki tokens. Each pair can take a long time. These diagnostics
have their own `*-history` directories, no resume and no automatic
recommendation. They omit full FP32 capture to avoid very large dumps.
The standard comparison uses a shorter, independently verified reference.

## How settings are selected

All profiles retain autoI, the 174 GB RAM limit, 16 pinned CPU workers,
16 GiB of large pages, wait0, hybrid32, SSD weights 1.2/1.2/1.1/0.5,
DSpark cost control with up to seven proposals and the 75 GB/s planning
assumption. The shared cap remains 92. Fewer shared experts may fit as
the CUDA chain grows.

| Profile | Difference from autoI |
|---|---|
| stock | All new modes off |
| chain4, chain8, chain16, chain24, chain32, chain48 | Resident KDA and MLA decode for the first N layers, batched DSA for all 24 indexers |
| route8, route16, route32, route48 | Also compute the BF16 router and latent down projection together on sparse layers within the chain |
| serial, batch | Long-input diagnostics on stock with the key mirror and one or several query rows per kernel launch |

The initial 22 processes compare C++ and Python. C++ decode ranks first
and Python breaks ties. The fastest eligible challenger and stock run
eight more jobs for three paired passes per language including the
first, reversing order on the second pass. Every generation must match
its published text digest. Four long C++ jobs use 3,537 input tokens,
64 output tokens, growing KV and full FP32 capture. The two dedicated
DSA jobs isolate key selection past 2,048 positions. Neither original
coding task reaches that threshold.

The challenger needs a majority of C++ wins, better aggregate C++ decode
and less total prefill plus decode time across both tasks. The inherited
guard allows at most 5% throughput loss on the longer C++ comparison.
A failed independent batched DSA check forces stock. The selected
profile must then pass two additional full text and FP32 checks on
C++ and Python. A partial placement or fallback cannot win.
Only a complete verified comparison exports settings.

| File | Contents |
|---|---|
| `progress.log`, `summary.log` | Progress, exclusions, diagnostics and the final decision |
| `recommendation.txt`, `recommendation.ps1` | Paired results and the verified PowerShell parameters. Nothing is applied automatically |
| `coding.csv`, `results.csv`, `pairs.csv` | First-pass ranking, matrix records and paired jobs |
| `context.csv`, `dsa.csv` | Paired long comparison and the independent serial and batched checks |
| `chain.csv` | Matrix jobs with actual layer counts, calls, state commits, mirror traffic and fallbacks |
| `vram.csv`, `projections.csv`, `calibration.csv` | Resident dense matrices, shared overlap and shape calibration |
| `cpu.csv`, `drives.csv`, `layers.csv`, `depths.csv` | CPU work, SSD, expert cache and DSpark counts |

## Implementation and limits

The native K3.1 engine uses the existing exact K3 CUDA backend and the
r32 packed weight pool. The upstream [CUDA chain](https://github.com/JustVugg/colibri/commit/c22aa17f981e3769380cd90fdcd3782aa4f89634)
informed the design. This implementation keeps the fork's DSpark
verification, prefetch and CPU expert scheduler. It targets decode
blocks of 1 to 8 rows in a single active sequence. Prompt processing
retains the r32 paths. No TF32 or FP16 approximation is enabled.

KDA keeps the input projections, convolution, decay, recurrent state,
gating and output projection on the GPU. Each layer retains a committed
state, a tentative state, the original windows and eight rows of
projection and update data. Full acceptance swaps device pointers.
Shorter acceptance replays the accepted rows in order with the rounded
multiply and FMA. The host receives the committed state and windows
before snapshots, session writes or cancellation complete.

MLA keeps its projections, low-rank norms, attention core, sparse index
queries, selection masks and output projection on the card. The host
computes the index key projection and key LayerNorm. It owns the valid
KV and key rows. The mirrors copy a prefix once per reply, append new
rows and shorten their valid lengths on rejection. Capacity starts at
the required length rounded up to 1,024 rows and grows geometrically.
Growth copies valid rows on the device. Both mirrors are released when
the reply ends, including before switching sessions.

Routing optionally reuses one upload for router scores and latent down.
The residual mixture, outer RMSNorms, top-k routing decisions and final
sum still run on the host. Latent up follows the ordinary placement plan.
Shared experts retain their asynchronous r32 path. These are separate
GPU chains within a layer, with host work between them.

| PowerShell switch | Meaning |
|---|---|
| `-ChainLayers N` | 0 through 48. A positive value implies `-DsaMirror 2` and needs packed automatic placement |
| `-ChainRoute 1` | Enable the extra router and latent down path on that prefix |
| `-DsaMirror 1` or `-DsaMirror 2` | Serial or batched index selection for decode. Serial is an independent diagnostic with zero chain layers |
| `-ChainMB 512` | Default combined limit in MiB for dynamic MLA and index mirrors. Range 1 to 8192 |

The planner subtracts the auxiliary pool from the available weight
budget before prioritizing the first layers. On Windows the final
build allows 1 GiB of packing slack, synchronizes the upload and
targets 192 MiB above the requested free reserve before releasing the
CPU weights. It can retry twice with smaller pools on an allocation
refusal or late page charges. The control uses the same allocation guard.
Dynamic mirrors use a separate limit and check for at least 512 MiB of
remaining device memory on allocation. At 128 Ki positions, the 24 index key mirrors alone would
need 1.5 GiB. If a mirror does not fit, that operation uses the usual
host path. The default cap therefore limits coverage on long histories.
An unrecoverable device failure while committing or downloading live
recurrent state stops the process to avoid serving stale state.

`[K33-CHAIN]` records layer counts, calls, partial commits per KDA layer
and times. `[K33-KV]` reports mirror capacity before release and counts
rows uploaded or reused. A picked row counts once per MLA layer.
`pick_s` covers standalone mirrored picks. Integrated picks are included
in the MLA time. The dense projection times include their chained work.
Weight GB counts logical passes. It cannot establish physical RAM traffic.

## Validation on the RTX 4090

The [final Windows build](final-validation.csv) repeated the 32-token
C++ and Python checks on route16 after tightening the VRAM guard.
Both matched text and all 467 FP32 rows, used the packed pool, kept
92 shared experts on device and reported no chain fallback. Free VRAM
after weight upload was 2.32 and 2.27 GiB respectively. The C++ process
took 25.5 seconds to initialize, Python 15.0 seconds. A smaller pool
can require another weight upload. The CUDA DLL was unchanged.

[Seven full-checkpoint runs](validation.csv) on the first r33 candidate
before the final Windows allocation guard matched the published
text and all 5,002 FP32 logit rows. No requested operation fell back.
The six short checks below include FP32 capture and only 32 generated
tokens each. They cannot establish a sustained speed change.

| Diagnostic | C++ tok/s | Python tok/s | Shared experts resident |
|---|---:|---:|---:|
| stock | 1.654 | 1.475 | 92 |
| chain16 | 1.728 | 1.481 | 92 |
| route48 | 1.703 | 1.464 | 44 |

On the longer C++ check, route16 matched 3,601 FP32 rows, accepted 48
of 53 drafts in 16 steps and handled two partial rollbacks. GPU selection
covered 1,656 decode rows. The key mirrors uploaded 86,544 rows including
the prefix and reused 1,285,944. Combined mirror capacity reached 84 MiB.
Prefill took 137.8 s and decode 37.905 s. This single run has no paired
control. Its output equivalence does not grade the generated code.

On the full checkpoint, switching conversations and restarting restored
242 prefix rows and reproduced a 20-token reply. Cancelling during a
seven-draft block accepted two proposals. A retry matched the independent
12-token response. The small fixture also covered cancellation during
prefill and resumption. The native `test_k3_cuda_experts.exe --chain`
test covers all 36 accepted prefixes of widths 1 to 8, checks state
and convolution windows, and compares serial and batched DSA masks
against CPU through 131,072 positions, including ties and the top-k
boundary. The full model at 16K to 128K remains for optional testing.
