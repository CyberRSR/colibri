"""Kimi K3.1 Pro r29. Compare CPU placement, wave scheduling and large pages.

Default: three coding tasks per CPU profile and a separate full FP32 pass on
the fastest eligible profile. Use RUN-R29-MEMORY.cmd for the second matrix.
"""
import csv
from datetime import datetime
import math
import os
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
from bench_kimi_k31_r28 import policy, fields, check_build as check_draft

VERSION = "r29"
SMOKE = dict(prompt_tokens=161, tokens=32, eos=0,
             output_sha256="85d664f8e011d9d83fbe1d32792f6d15e6b7ff27c15f3725919eeaded7aa2c5f",
             logits_sha256="e110ecbc895745b5a1591fa2d21a8f6cd660408a26000a192c2193c090649d77")
PS_FLAGS = dict(PrefillThreads="K3_PREFILL_THREADS", CpuPin="K3_CPU_PIN", IoSeparate="K3_IO_SEPARATE",
                WaveRows="K3_WAVE_ROWS", WaveMode="K3_WAVE_MODE", CpuStats="K3_CPU_STATS",
                LargePagesGB="K3_LARGE_PAGES_GB", DraftRestore="K3_DRAFT_RESTORE")


def cpu(threads=28, *, pre=0, pin=1, split=1, rows=0, mode=0, pages=0):
    return dict(**policy("0.70", cost=1), OMP_NUM_THREADS=str(threads), K3_PREFILL_THREADS=str(pre),
                K3_CPU_PIN=str(pin), K3_IO_SEPARATE=str(split), K3_WAVE_ROWS=str(rows),
                K3_WAVE_MODE=str(mode), K3_LARGE_PAGES_GB=str(pages), K3_CPU_STATS="1",
                K3_DRAFT_RESTORE="1", K3_GPU_PIN_GB="64", K3_SHARED_DECODE="0")


PROFILES = {
    "stock": cpu(pin=0, split=0),
    "cores16": cpu(16, split=0),
    "split16": cpu(16),
    "split24": cpu(24),
    "pin28": cpu(split=0),
    "split28": cpu(),
    "pre16": cpu(pre=16),
    "fused16": cpu(16, mode=1),
    "pipe16": cpu(16, mode=2),
    "fused128": cpu(16, mode=1, rows=128),
}
DEFAULT_PROFILES = list(PROFILES)
PROFILES.update({f"rows{r}": cpu(16, rows=r) for r in (32, 64, 128, 256)})
PROFILES.update({f"lp{g}": cpu(16, mode=1, rows=128, pages=g) for g in (16, 32, 64)})
PROFILES.update(lpAll=cpu(16, mode=1, rows=128, pages=1024),
                pipe64lp=cpu(pre=16, mode=2, rows=64, pages=16),
                smt32=cpu(32, split=0))


def options(argv=None):
    args = bench.options(argv, suite=sys.modules[__name__])
    if args.sweep:
        raise ValueError("Use named r29 profiles so every setting can be verified")
    return args


def check_build(exe, dll):
    check_draft(exe, dll)
    if any(s not in exe for s in (b"[K31-TOPO]", b"[K31-WAVE]", b"[K31-MEM]", b"K3_LARGE_PAGES_GB")):
        raise ValueError("Use the r29 executable in the separate test folder")


def cpu_stats(log, cfg, result):
    def records(key, phases):
        data = [fields(line) for line in re.findall(rf"\[K31-{key}\] ([^\r\n]+)", log)]
        if [r.get("phase") for r in data] != phases:
            raise ValueError(f"Incomplete or duplicate {key} diagnostics")
        return data

    topo, = records("TOPO", [None])
    dec = int(cfg["OMP_NUM_THREADS"])
    pre = int(cfg["K3_PREFILL_THREADS"]) or dec
    pin, split = int(cfg["K3_CPU_PIN"]), int(cfg["K3_IO_SEPARATE"])
    mode, block = int(cfg["K3_WAVE_MODE"]), int(cfg["K3_WAVE_ROWS"])
    pages = int(cfg["K3_LARGE_PAGES_GB"])
    for key, value in dict(pre=pre, dec=dec, pin=pin, split=split, mode=mode, block=block,
                           bound=max(pre, dec)*pin).items():
        if int(topo[key]) != value:
            raise ValueError("Wrong CPU setting " + key)
    ca, cb, compute, readers = (int(topo[key], 16) for key in ("l3a", "l3b", "compute", "readers"))
    if (int(topo["cores"]) != 16 or int(topo["logical"]) != 32 or int(topo["l3"]) != 2 or ca & cb
            or (ca | cb).bit_count() != 32 or compute.bit_count() != max(pre, dec)*pin
            or readers & compute or (split and readers != (ca | cb) ^ compute) or (not split and readers)
            or (pin and (compute & ca).bit_count() != (compute & cb).bit_count())):
        raise ValueError("Expected two L3 groups on the 16-core host and the requested CPU masks")
    phases = ["prefill", "decode"]
    data = {"topo_" + k: v for k, v in topo.items()}
    reason = ""
    for phase, wave, memory in zip(phases, records("WAVE", phases), records("MEM", phases)):
        n = pre if phase == "prefill" else dec
        waves, tasks = int(wave["waves"]), int(wave["tasks"])
        if (min(waves, tasks) < 1 or int(wave["samples"]) != (waves+63)//64
                or int(wave["min_team"]) != n or int(wave["max_team"]) != n
                or int(wave["errors"]) or int(wave["io_bound"]) != split*bench.reader_team(cfg)[1]):
            raise ValueError(f"Incomplete team, reader binding or wave stats during {phase}")
        if phase == "decode":
            if (int(wave["fast"]) != waves or
                    int(wave["experts"]) != sum(result[k] for k in ("ready", "joined", "misses"))):
                raise ValueError("Decode did not use all requested small CPU waves")
            if mode == 2 and not int(wave["early"]):
                reason = "No early down task in sampled waves"
        a, b = int(wave["work0"]), int(wave["work1"])
        wall = float(wave["wall_s"])
        if min(a,b) <= 0 or int(wave["other"]) or not math.isfinite(wall) or wall <= 0:
            raise ValueError("Missing L3 work or CPU wave time")
        if int(memory["requested"]) != pages:
            raise ValueError("Wrong Large Pages setting")
        live, stride, peak, cap = (int(memory[k]) for k in ("live","stride","peak","limit"))
        if live > peak or peak > cap or cap*stride > pages*2**30:
            raise ValueError("Invalid Large Pages accounting")
        # A long r31 prompt can stream almost entirely through pinned
        # read-ahead slots. Require the full large-page pool by decode.
        deferred = (phase=="prefill" and "K3_CACHE_STATS" in cfg and not peak and
                    result.get("prompt",0)>2048 and "taken by their steps" in log)
        if pages and (int(memory["error"]) or (not live and not deferred) or not stride or not int(memory["page"])):
            reason = "Large Pages fallback or empty pool, error " + memory["error"]
        if pages and pages != 1024 and phase == "decode" and peak < cap:
            reason = reason or "Requested Large Pages pool did not fill"
        for k, v in {**wave, **memory}.items():
            if k != "phase":
                data[phase + "_" + k] = v
        data[phase + "_lp_gib"] = round(live*stride/2**30, 3)
        data[phase + "_weight_gbs"] = round(float(wave["weight_gb"])/wall, 3)
        data[phase + "_l3a_pct"] = round(100*a/(a+b), 2)
    return dict(**data, cpu_ineligible=reason)


def cpu_report(folder, rows):
    lines = ["", "CPU waves. Sampled idle includes synchronization and scheduling.",
             "Weight GB/s = model bytes / CPU wave time. Hardware DRAM and TLB counters unavailable.",
             "Task Profile           Init s Prefill s CPU ms/tok  GB/s Idle % L3A % Early down LP GiB KV rows"]
    table = []
    for r in rows:
        lines.append(f"{r['task']:<5}{r['profile']:<18}{r['startup_s']:6.1f}{r['prefill_s']:10.1f}"
                     f"{r['cpu_experts_ms']:11}{r['decode_weight_gbs']:7.2f}"
                     f"{float(r['decode_idle_pct']):7.2f}{r['decode_l3a_pct']:6.1f}"
                     f"{r['decode_early']:>11}{r['decode_lp_gib']:7.2f}{r['decode_kv_cap']:>8}")
        for phase in ("prefill", "decode"):
            entry = {k:r[k] for k in ("tag","task","profile","rep","startup_s","prefill_s","decode_s",
                                      "cpu_experts_ms","wait_ms","read_gb_tok","tok_s")}
            entry["phase"] = phase
            entry.update({k:v for k,v in r.items() if k.startswith("topo_")})
            entry.update({k[len(phase)+1:]:v for k,v in r.items() if k.startswith(phase+"_") and k != phase+"_s"})
            table.append(entry)
    with (folder/"cpu.tmp").open("w",encoding="utf-8",newline="") as out:
        # A phase can have extra counters, e.g. free VRAM at the end of decode.
        writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    (folder/"cpu.tmp").replace(folder/"cpu.csv")
    lines += ["", "Per profile. Compare equal task sets only.",
              "Profile            Jobs  Init s  Prefill s  Decode s   Total s  Tokens/s incl. prefill and startup"]
    for name in dict.fromkeys(r["profile"] for r in rows):
        sub = [r for r in rows if r["profile"] == name]
        init, pre, dec = (sum(r[key] for r in sub) for key in ("startup_s","prefill_s","decode_s"))
        total = init+pre+dec
        lines.append(f"{name:<19}{len(sub):4}{init:8.1f}{pre:11.1f}{dec:10.2f}{total:10.2f}"
                     f"{sum(r['tokens'] for r in sub)/total:11.4f}")
    return lines


def ram_only(argv):
    """Run the same 512 MiB read workload for all CPU and page settings."""
    args = options(argv)
    if args.resume or args.verify_only or args.smoke or args.screen or args.check_logits:
        raise ValueError("RAM-only runs accept --output, --exe, --repeat or --dry-run")
    exe = args.exe.with_name("test_k31_decode.exe")
    if b"[K31-STREAM]" not in exe.read_bytes():
        raise ValueError("Missing r29 memory test executable")
    output = args.output.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-ram")
    if args.dry_run:
        print("RAM reader ready", exe)
        return
    bench.check_idle(args.exe)
    output.mkdir(parents=True, exist_ok=False)
    print("RAM read medians", output / "ram.csv", flush=True)
    clean = {k:v for k,v in os.environ.items() if not k.startswith(("K3_", "OMP_", "COLI_"))}
    pairs = [(n,lp) for n in (16,24,28,32) for lp in (0,1)]
    with (output/"ram.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["rep","threads","requested_large_pages","large_slots","error","gb_s","usable"])
        for rep in range(1,args.repeat+1):
            for n,lp in (pairs if rep%2 else reversed(pairs)):
                env = {**clean, **cpu(n, split=0, pages=lp), "COLI_NO_OMP_TUNE":"1"}
                run = subprocess.run([str(exe),"stream"],cwd=exe.parent,env=env,capture_output=True,
                                     text=True,timeout=60)
                (output / f"{rep}-{n}-{lp}.log").write_text(run.stderr + run.stdout,encoding="utf-8")
                run.check_returncode()
                stat = fields(run.stdout.split("[K31-STREAM] ")[-1])
                ok = int(stat["threads"]) == n and int(stat["large"]) == 32*lp and stat["error"] == "0"
                writer.writerow([rep,n,lp,stat["large"],stat["error"],stat["gb_s"],int(ok)])
                out.flush()
                print(run.stdout.strip(), "OK" if ok else "FALLBACK", flush=True)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--ram-only"]:
            ram_only(sys.argv[2:])
        else:
            raise SystemExit(bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
