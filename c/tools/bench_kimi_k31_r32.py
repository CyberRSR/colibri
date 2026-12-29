"""Kimi K3.1 Pro r32. Compare VRAM placement, compact KDA rollback,
batched BF16 routing and exact MXFP4 kernels on C++20 and Python.
RUN-R32-TESTS.cmd runs the full matrix and paired validation.
"""
import csv
import json
import math
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
import bench_kimi_k31_r31 as cache
from bench_kimi_k31_r28 import fields

VERSION = "r32"
PS_FLAGS = dict(SharedLayers="K3_SHARED_LAYERS", VramPack="K3_VRAM_PACK",
                VramAuto="K3_VRAM_AUTO", VramStats="K3_VRAM_STATS",
                KdaCompact="K3_KDA_COMPACT", RouterBatch="K3_ROUTER_BATCH")
FAMILIES = ("dense", "kda", "mla", "latent", "shared", "dsa", "head")
configure = cache.configure
finish = cache.finish


def profile(layers=0, *, auto=0, pack=0, compact=0, router=0, mx="D"):
    return dict(cache.PROFILES["wait0"], K3_SHARED_DECODE=str(int(layers>0)),
                K3_SHARED_LAYERS=str(layers), K3_VRAM_PACK=str(pack), K3_VRAM_AUTO=str(auto),
                K3_VRAM_STATS="1", K3_KDA_COMPACT=str(compact), K3_ROUTER_BATCH=str(router),
                K3_MX_KERNEL=mx)


PROFILES = {
    "stock": profile(),
    "compact": profile(compact=1),
    "router": profile(router=1),
    "mxH": profile(mx="H"),
    "mxI": profile(mx="I"),
    "cpuI": profile(compact=1, router=1, mx="I"),
    "pack": profile(pack=1),
    **{f"sh{n}": profile(n, pack=1) for n in (16,32,48,64,92)},
    "autoDense": profile(auto=1, pack=1),
    "auto": profile(92, auto=1, pack=1),
    "autoI": profile(92, auto=1, pack=1, compact=1, router=1, mx="I"),
    "mix32": profile(32, pack=1, compact=1, router=1, mx="I"),
}
DEFAULT_PROFILES = list(PROFILES)


def options(argv=None):
    return cache.options(argv, suite=sys.modules[__name__])


def check_build(exe, dll):
    cache.check_build(exe, dll)
    if any(x not in exe for x in (b"K3_VRAM_PACK", b"K3_KDA_COMPACT", b"K3_ROUTER_BATCH",
                                  b"[K32-DENSE]", b"[K32-STATE]", b"[K32-PROBE]")):
        raise ValueError("Use the r32 executable in the separate test folder")
    if any(x not in dll for x in (b"k3cu_shared_submit", b"k3cu_shared_finish", b"k3cu_matmul_dev")):
        raise ValueError("Use the exact K3 CUDA DLL from the r32 package")


def check_context(row):
    """Guard against a change affecting both r32 control and challenger."""
    path = bench.SUITE.parent / "kimi-k31-coding-r31" / "r31-results.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        ref = next(x for x in csv.DictReader(stream) if x["tag"] == "context-stock")
    for k in ("prompt", "tokens", "eos", "output_sha256", "logits_sha256"):
        if str(row[k]) != ref[k]:
            raise bench.QualityError("Long C++ " + k + " differs from the r31 reference")


def placement_stats(log, cfg, result):
    def records(key):
        return [fields(line) for line in re.findall(rf"\[K32-{key}\] ([^\r\n]+)",log)]

    def one(key):
        data = records(key)
        if len(data)!=1:
            raise ValueError("Missing or repeated K32-" + key)
        return data[0]

    meta, state = one("VRAM"), one("STATE")
    end = int(one("FREE")["decode_end"])
    loc, work = records("PLACED"), records("DENSE")
    if any(tuple(r["family"] for r in table)!=FAMILIES for table in (loc, work)):
        raise ValueError("Incomplete VRAM placement or decode measurements")
    limit, auto, pack, compact, router = (int(cfg[k]) for k in (
        "K3_SHARED_LAYERS","K3_VRAM_AUTO","K3_VRAM_PACK","K3_KDA_COMPACT","K3_ROUTER_BATCH"))
    budget, reserve, used, free = (int(meta[k]) for k in ("budget","reserve","used","free"))
    extra = int(cfg.get("K3_VRAM_EXTRA_MB",0))
    granted = 0
    if extra:
        v = re.findall(r"\[K37-VRAM\] requested_mb=(\d+) granted_mb=(\d+) initial_free=(\d+)",log)
        if len(v)!=1 or int(v[0][0])!=extra or int(v[0][1]) not in (0,extra) or not 1<=extra<=384:
            raise ValueError("Invalid r37 VRAM grant")
        granted = int(v[0][1])
        if granted and int(v[0][2])<20*2**30:
            raise ValueError("VRAM grant without sufficient initial space")
        result["vram_granted_mb"]=granted
    elif "[K37-VRAM]" in log:
        raise ValueError("Unexpected r37 VRAM allocation")
    if (meta["head"]!="1" or meta["exact"]!="1" or not 0<used<=budget<=20*2**30
            or reserve!=2*2**30-granted*2**20 or min(free,end)<0 or sum(int(p["resident"]) for p in loc)!=used):
        raise ValueError("Invalid dense capacity, CUDA arithmetic or missing DSpark head")
    partial,replayed,calls,wide = (int(state[k]) for k in ("partial","replayed","calls","wide"))
    steps = result["steps"]
    # r33 can replace the actual router with the GPU projection while
    # leaving the next-layer prediction on CPU. Validate GPU calls separately.
    chain_routes = max(0,int(cfg.get("K3_CHAIN_LAYERS",0))-1) if cfg.get("K3_CHAIN_ROUTE")=="1" else 0
    if (int(state["compact"])!=compact or int(state["router"])!=router or
            not 0<=partial<=steps or not partial<=replayed<=min(6*partial,result["kept"]) or
            (partial and not compact) or not 0<=wide<=calls or
            (router and not (92-chain_routes)*steps<=calls<=184*steps) or (not router and calls)):
        raise ValueError("Inconsistent KDA replay or router counters")
    reason = ""
    probes = records("PROBE")
    plans = records("PLAN")
    planned = bool(limit or pack or auto)
    if len(plans)!=int(planned) or bool(probes)!=bool(auto):
        raise ValueError("Missing or unexpected VRAM controller data")
    triples = pool = 0
    if planned:
        plan=plans[0]
        triples,pool=int(plan["triples"]),int(plan["pool"])
        if (int(plan["auto"])!=auto or int(plan["limit"])!=limit or
                int(plan["samples"])!=len(probes) or not 0<=triples<=limit or
                pool<0 or pool>budget or int(plan["capacity_skips"])<0):
            raise ValueError("Invalid placement plan")
        if (int(plan["failures"]) or (limit and not auto and triples!=limit)
                or bool(pool)!=bool(pack) or int(plan["filled"])!=pool or free<reserve):
            reason="Incomplete placement, fallback or insufficient free VRAM after upload"
        if pool and pool+int(loc[-1]["resident"])<used:
            raise ValueError("Packed pool smaller than the selected weights")
        if auto:
            expected=set(FAMILIES)-{"head"}
            if not limit:
                expected.remove("shared")
            if {r["family"] for r in probes}!=expected:
                reason=reason or "Missing calibration families"
            for p in probes:
                cpu,gpu,score=map(float,(p["cpu_ms"],p["gpu_ms"],p["ms_per_gb"]))
                size=int(p["bytes"])
                if (size<=0 or not 0<cpu<math.inf or not 0<gpu<math.inf or not math.isfinite(score)
                        or abs((cpu-gpu)*1e9-score*size)>1100+size*1e-6):
                    raise ValueError("Invalid calibration or benefit per GB")
    shared = re.findall(r"\[K31-SHARED\] run: (\d+) overlapped layer calls", log)
    overlap = int(shared[0]) if shared else 0
    if len(shared)>1 or overlap!=steps*triples or "shared decode disabled" in log:
        reason=reason or "Incomplete asynchronous shared work"
    families = {}
    for p,d in zip(loc,work):
        key=p["family"]
        n,on,size,resident=(int(p[k]) for k in ("count","gpu","bytes","resident"))
        if not (0<=on<=n and 0<=resident<=size and bool(on)==bool(resident)):
            raise ValueError("Invalid resident matrix counts for "+key)
        if any(not 0<=float(d[k])<math.inf for k in ("cpu_s","gpu_s","cpu_gb","gpu_gb","cpu","gpu")):
            raise ValueError("Invalid measured time or weight bytes")
        a,b=int(d["cpu"]),int(d["gpu"])
        if key not in ("head","dsa") and (b!=on*steps or a!=(n-on)*steps):
            raise ValueError("Decode projections disagree with placement for "+key)
        if key=="head" and (a or b!=result["tokens"]-result["eos"]):
            raise ValueError("Unexpected number of DSpark head calls")
        if key=="shared" and planned and on!=3*triples:
            raise ValueError("Partial shared triple")
        families[key]=dict(p,placed=on,**{k:v for k,v in d.items() if k!="family"})
    def total(k):
        return round(sum(float(d[k]) for d in work),6)
    return dict(vram_used_gib=round(used/2**30,4),vram_free_gib=round(free/2**30,4),
                decode_end_free_gib=round(end/2**30,4),vram_pool_gib=round(pool/2**30,4),
                shared_layers=triples,overlap_calls=overlap,partial=partial,replayed=replayed,
                router_calls=calls,router_wide=wide,cpu_dense_gb=total("cpu_gb"),gpu_dense_gb=total("gpu_gb"),
                cpu_dense_s=total("cpu_s"),gpu_dense_s=total("gpu_s"),
                projections=json.dumps(families,separators=(",",":")),
                calibration=json.dumps(probes,separators=(",",":")),vram_ineligible=reason)


def placement_report(folder, rows):
    keys = ("tag","task","profile","rep","tokens","startup_s","prefill_s","first_token_s",
            "decode_s","wall_s","tok_s","vram_used_gib","vram_free_gib","decode_end_free_gib",
            "vram_pool_gib","shared_layers","overlap_calls","cpu_dense_s","gpu_dense_s",
            "cpu_dense_gb","gpu_dense_gb","decode_weight_gb","decode_wall_s","cache_base",
            "partial","replayed","router_calls","router_wide","steps","vram_ineligible")
    cache.export(folder,"vram",rows,keys)
    projections, probes = [], []
    lines = ["", "Decode matrix traffic estimates count one packed weight pass per matmul.",
             "They exclude activations, KV and routers. No hardware DRAM counters.",
             "Task Profile       VRAM GiB  Free GiB  Shared  Overlaps   CPU GB   GPU GB  Replay rows"]
    for row in rows:
        meta={k:row[k] for k in keys[:4]}
        projections.extend(dict(meta,**p) for p in json.loads(row["projections"]).values())
        probes.extend(dict(meta,**p) for p in json.loads(row["calibration"]))
        lines.append(f"{row['task']:<5}{row['profile']:<14}{row['vram_used_gib']:8.3f}"
                     f"{row['vram_free_gib']:10.3f}{row['shared_layers']:8}{row['overlap_calls']:10}"
                     f"{row['cpu_dense_gb']:9.1f}{row['gpu_dense_gb']:9.1f}{row['replayed']:13}")
    cache.export(folder,"projections",projections,list(projections[0]))
    cache.export(folder,"calibration",probes,["tag","task","profile","rep","family","in","out",
                 "fmt","count","bytes","cpu_ms","gpu_ms","ms_per_gb"])
    return lines


def paired_note(rows, name):
    """Include cold start separately from steady-state serving."""
    def totals(profile):
        group=[r for r in rows if r["profile"]==profile]
        def seconds(k):
            return sum(r[k] for r in group)
        return seconds("startup_s"), seconds("wall_s"), seconds("first_token_s")/len(group)
    init0,wall0,first0=totals("stock")
    init,wall,first=totals(name)
    return (f"Paired runs including process overhead, stock {wall0:.3f}s and {name} {wall:.3f}s. "
            f"Total startup {init0:.3f}s and {init:.3f}s. "
            f"Mean first token {first0:.3f}s and {first:.3f}s.\n")


if __name__=="__main__":
    try:
        raise SystemExit(bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
