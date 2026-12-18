# Kimi K3.1 Pro r27 benchmark matrix

This folder is isolated from the installed r26.3 launcher. The runner starts a
fresh `kimi_k3.exe` for every candidate, checks the complete output against the
r25 reference, and writes a recommendation for `start_kimi_k31_pro_4090.ps1`.

The r27 engine adds an exact dense INT4 path for 1..8 rows. The benchmark also
covers the settings that can move work around the 75 GB/s RAM bottleneck.

The engine change is deliberately quality-preserving. It keeps the existing
FMA order and group reduction, and the dense test compares every output byte.

```powershell
# Enter this directory first. All output stays below its bench-r27 folder.
Set-Location .\docs\experiments\kimi-k31-coding-r27

# short validation, no model weights are changed
python .\run.py --smoke --profiles base r27 --check-logits

# full candidate matrix, several hours on the four-drive Kimi installation
python .\run.py --tasks py ts sql --profiles base r27 rows6 top6 top12 limit32 limit96 readers2 readers4 threads24 threads30 --repeat 2

# one controlled sweep, useful after the first complete session
python .\run.py --tasks py --sweep top --repeat 3
```

Each session lives below `bench-r27` and contains `summary.log`,
`results.csv`, `plan.json`, native logs, and `recommendation.ps1`. The runner
only recommends a row whose output digest matches the r25 reference. Use the
recommendation after the full speed run is complete. A quality run with
`--check-logits` additionally compares every saved FP32 logit byte.

The `dense` argument to `c\tests\test_k31_decode_r27.exe` runs the exact CPU
kernel test at 7168x6144 and 3584x7168 for all row counts 1..8. It must report
`K3.1 decode: identical output bytes`.
