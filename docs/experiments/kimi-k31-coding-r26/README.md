# Kimi K3.1 Pro r26 prefetch experiments

The r26 helper is [`c/tools/bench_kimi_k31_r26.py`](../../../c/tools/bench_kimi_k31_r26.py).
It is intended for a Windows host with four complete Kimi K3.1 Pro mirrors,
the DSpark folder and an existing `k3_dense_cache.bin`.

The r26 controller assumes **75 GB/s RAM streaming bandwidth** for its
adaptive window. That value is a planning input. It is recorded in each
session's `plan.json`, not presented as a hardware measurement.

## Profiles

The default speed session runs five fresh-process profiles.

| Profile | Settings |
|---|---|
| `base` | `K3_PREFETCH_ROWS=4`, r25 queue and adaptive settings |
| `rows6` | `K3_PREFETCH_ROWS=6` |
| `rows8` | `K3_PREFETCH_ROWS=8` |
| `adaptive` | rows 8 plus `K3_PREFETCH_ADAPT=1` |
| `off` | `K3_PREFETCH=0` |

Every session writes `progress.log`, `summary.log`, `results.csv`, native logs
and a resumable `plan.json`. Speed runs omit FP32 logits. Quality runs use
`--check-logits` and compare the output and logits to the r25 reference.
The helper sets `K3_DENSE_CACHE_RO=1` to protect the existing dense cache.

```powershell
python .\tools\bench_kimi_k31_r26.py --smoke --profiles base adaptive --check-logits
python .\tools\bench_kimi_k31_r26.py --tasks py ts sql
python .\tools\bench_kimi_k31_r26.py --tasks py --sweep top --repeat 3
```

A full speed session can take several hours. Share the completed
`summary.log` and `results.csv`. A profile is a candidate only when its full
output hash matches the r25 task reference. The quality mode additionally
checks every saved FP32 logit row.
