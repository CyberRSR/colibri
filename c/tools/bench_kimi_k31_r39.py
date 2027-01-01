"""K3.1 Pro r39. Use a fresh folder per series or repeat to resume.
Profile names: r38, control, or combinations of pace/merge, win8/win32,
seed, read2/read3, stock, plain, gpu1/gpu2, ram186, trace. Use --baseline-exe for r38.
"""
import csv
import math
from pathlib import Path
import re
import sys

import bench_kimi_k31_r38 as old

DEFAULT = ["control","pace","merge","win8","win32","win32-seed"]
COLUMNS = old.COLUMNS + ["K3_IO_READERS","K3_IO_PACE","K3_ADMIT_SLOTS","K3_PROMPT_HEAT",
    "temporary","bytes","seeds","deferred","merged","misses","ready","joined",
    "wave_p95_ms","wave_p99_ms","completed_gb","trace_digest","K3_WAVE_MODE",
    "K3_PROMPT_ORDER","gpu_jobs","gpu_rows","gpu_copy_s"]

def options(parser):
    parser.add_argument("--baseline-exe",type=Path)

def before_launch(cfg):
    if cfg["RAM_GB"]=="186" and old.b.machine().get("free_ram_gib",0)<176:
        raise ValueError("186 GB test requires 176 GiB of free physical RAM before launch")

def engine(name,opt):
    if name=="r38":
        if not opt.baseline_exe: raise ValueError("Provide --baseline-exe for the release binary")
        return opt.baseline_exe
    return opt.exe

def settings(name,opt):
    compact,cfg=old.settings("compact-bias-c5")
    cfg["AUTOPIN"]="0"
    if name=="r38": return compact,cfg
    cfg.update(K3_IO_PACE="0",K3_ADMIT_SLOTS="0",K3_PROMPT_HEAT="0")
    for key in name.split("-"):
        if key=="control": continue
        if key in ("pace","merge"): cfg["K3_IO_PACE"]="1" if key=="pace" else "2"
        elif key in ("win8","win32","win64"): cfg["K3_ADMIT_SLOTS"]=key[3:]
        elif key in ("seed","carry"): cfg["K3_PROMPT_HEAT"]="1" if key=="seed" else "2"
        elif key in ("gpu1","gpu2"):
            cfg["K3_PROMPT_ORDER"]=key[-1]
            if b"[K39-PROMPT]" not in opt.exe.read_bytes(): raise ValueError("Missing GPU scheduling")
        elif key=="plain": cfg.update(K3_PREFETCH="0",K3_PREFETCH_ADAPT="0")
        elif key=="stock": cfg["K3_MIRROR_SPLITS"]="1.1;1.1;0.8"
        elif key=="ram186": cfg["RAM_GB"]="186"
        elif key in ("read2","read3"):
            n=key[-1]
            cfg.update(K3_IO_PER_DRIVE=n,K3_IO_READERS=";".join([n]*3),K3_IO_DEPTH=";".join([n]*3))
        elif key=="trace":
            if opt.phase=="speed": raise ValueError("Measure waves separately from speed")
            cfg["K39_WAVES"]="1"
        else: raise ValueError("Unknown r39 setting "+key)
    if b"[K39-CACHE]" not in opt.exe.read_bytes(): raise ValueError("Expected r39 host")
    return compact,cfg

def waves(path,row):
    digest=old.b.digest(path)
    if row.get("trace_digest",digest)!=digest: raise ValueError("Different wave capture")
    with path.open(encoding="ascii",newline="") as src:
        data=list(csv.DictReader(src))
    def total(k): return sum(int(r[k]) for r in data)
    if (len(data)!=int(row["decode_waves"]) or total("ready")!=int(row["decode_experts"]) or
        total("s1")!=row["expert_rows_1"] or total("s2")!=row["expert_rows_2"] or
        [total("ccd0"),total("ccd1")]!=[int(row["decode_work0"]),int(row["decode_work1"])] or
        abs(sum(float(r["wait_us"]) for r in data)/1e6-float(row["disk_decode_wait_s"]))>.001 or
        any(not 0<int(r["ready"])<=int(r["left"]) or int(r["readers"])<0 or
            not 0<=int(r["completed_bytes"])<=int(r["outstanding_bytes"]) for r in data)):
        raise ValueError("Wave capture disagrees with engine")
    times=sorted(float(r["compute_us"])*.001 for r in data)
    if not times or not (0<times[0]<=times[-1]<math.inf): raise ValueError("Invalid wave time")
    row.update(trace_digest=digest,completed_gb=round(total("completed_bytes")*1e-9,3),
               wave_p95_ms=times[math.ceil(.95*len(times))-1],wave_p99_ms=times[math.ceil(.99*len(times))-1])

def check(folder,row):
    path=folder/row["engine_log"]
    if row.get("RAM_GB")=="186" and (min(float(row[k]) for k in ("decode_free_gib","prefill_free_gib"))<6 or
                                      not 102<=row["cache_base"]<=104):
        raise ValueError("Unexpected 186 GB slot count or less than 6 GiB free")
    if row["task"]=="long39" and (
        (row["prompt"],row["tokens"],row["eos"])!=(3537,64,0) or
        row["output_sha256"]!="bc429177d75ad4529e4ecf4d72144a1dc2b39b64160a839adb28754200fd0fa6" or
        row["accepted_route"]!="180b381f784f4908" or row["disk_prefill_route"]!="a244fb324cea9ce2"):
        raise ValueError("Long input differs from verified r38 reference")
    log=path.read_text("utf8",errors="replace")
    gpu=re.findall(r"\[K3-CUDA\] experts: \d+ steps, (\d+) experts, (\d+) rows on the GPU; copying their bytes ([\d.]+)s",log)
    if not gpu and (row.get("K3_PROMPT_CPU")=="1" or
                    (0<row["prompt"]<=int(row.get("K3_PROMPT_CUTOFF",0)) and "[K40-CPU] 0 GiB" in log)):
        gpu=[("0","0","0")]
    if len(gpu)!=1: raise ValueError("Missing prefill counters")
    jobs,n,seconds=gpu[0]
    activity=re.findall(r"\[K39-PROMPT\] order=(\d+) jobs=(\d+) rows=(\d+)",log)
    wanted=row.get("K3_PROMPT_ORDER")
    if activity!=([(wanted,jobs,n)] if wanted else []): raise ValueError("Wrong prompt order or CUDA work")
    for k,v in dict(gpu_jobs=int(jobs),gpu_rows=int(n),gpu_copy_s=float(seconds)).items():
        if k in row and row[k]!=v: raise ValueError("Changed GPU work "+k)
        row[k]=v
    if row["profile"]=="r38": return
    matches=re.findall(r"\[K39-CACHE\] ([^\r\n]+)",log)
    if len(matches)!=1: raise ValueError("Expected one r39 cache report")
    fields={k:int(v) for k,v in (p.split("=") for p in matches[0].split())}
    for k,env in [("window","K3_ADMIT_SLOTS"),("prompt","K3_PROMPT_HEAT"),("pace","K3_IO_PACE")]:
        if fields[k]!=int(row[env]): raise ValueError("Mismatch "+env)
    n=fields["temporary"]
    if ((n and not fields["window"]) or (row["tokens"]>=320 and fields["window"] and not n) or
        n>row["misses"] or
        not n*old.pack.LENGTH[2]<=fields["bytes"]<=n*old.pack.LENGTH[4] or
        bool(fields["prompt"])!=bool(fields["seeds"]) or
        bool(fields["merged"])!=(fields["pace"]==2) or
        bool(fields["deferred"])!=(fields["pace"]>0 and row["K3_PREFETCH"]=="1")):
        raise ValueError("Missing or unexpected r39 activity "+str(fields))
    for k in ("temporary","bytes","seeds","deferred","merged"):
        v=fields[k]
        if k in row and row[k]!=v: raise ValueError("Changed cache statistic "+k)
        row[k]=v
    if row.get("K39_WAVES")=="1": waves(path.with_suffix(".waves"),row)

def compare(rows):
    """Evaluate balanced, paired runs against the actual previous release."""
    data={}
    for r in rows:
        key=(r["rep"],r["task"])
        if key in data.setdefault(r["profile"],{}): raise ValueError("Repeated run")
        data[r["profile"]][key]=r
    control="r38" if "r38" in data else "control"
    if control not in data: return
    base=data.pop(control)
    reps=sorted({rep for rep,_ in base})
    if len(reps)<2 or len(reps)%2 or set(base)!={(i,t) for i in reps for t in ("cpp","py")}: return
    for name,pairs in data.items():
        if base.keys()!=pairs.keys(): raise ValueError("Incomplete pairs")
        def speedup(keys):
            return sum(base[k]["decode_s"] for k in keys)/sum(pairs[k]["decode_s"] for k in keys)-1
        rate=speedup(list(base))
        wall=sum(r["wall_s"] for r in base.values())/sum(r["wall_s"] for r in pairs.values())-1
        repeat=[speedup([(rep,t) for t in ("cpp","py")]) for rep in reps]
        tasks=[speedup([(rep,t) for rep in reps]) for t in ("cpp","py")]
        ok=rate>=.02 and min(repeat)>0 and min(tasks)>=0 and wall>0
        yield name,rate,wall,repeat,tasks,ok

def summary(rows,phase):
    if phase not in ("screen","speed","prefill","long"): return old.summary(rows,"quality")
    lines=list(old.prev.report(rows))
    by={name:[r for r in rows if r["profile"]==name] for name in dict.fromkeys(r["profile"] for r in rows)}
    base=by.get("r38",by.get("control",next(iter(by.values()))))
    for name,group in by.items():
        gain=old.b.throughput(group)/old.b.throughput(base)-1
        lines.append(f"{name} vs {base[0]['profile']} {gain:+.2%}, wall {sum(r['wall_s'] for r in group):.3f}s")
        for key in ("prefill_s","first_token_s"):
            total=sum(r[key] for r in group)
            lines.append(f"{name} mean {key} {total/len(group):.3f}s, time change {total/sum(r[key] for r in base)-1:+.2%}")
    if phase=="speed":
        for name,gain,wall,reps,tasks,ok in compare(rows):
            lines.append(f"{name} vs {base[0]['profile']}, aggregate {gain:+.3%}, wall {wall:+.2%}, C++ {tasks[0]:+.2%}, "
                         f"Python {tasks[1]:+.2%}, paired rounds "+", ".join(f"{r:+.2%}" for r in reps))
            if ok:
                row=by[name][0]
                lines.append(f"Decode candidate for FP32 review: -RamGB {row['RAM_GB']} -AdmitSlots {row['K3_ADMIT_SLOTS']} "
                             f"-PromptHeat {row['K3_PROMPT_HEAT']} -IoPace {row['K3_IO_PACE']} "
                             f"-Prefetch {row['K3_PREFETCH']} -PrefetchAdapt {row['K3_PREFETCH_ADAPT']} "
                             f"-PromptOrder {row.get('K3_PROMPT_ORDER','0')} -TileSplits '{row['K3_MIRROR_SPLITS']}' "
                             f"-IoReaders '{row['K3_IO_READERS']}' -IoDepth '{row['K3_IO_DEPTH']}'")
            else: lines.append(f"{name} does not pass the decode gate.")
    lines.append("Require repeated full C++ and Python speed runs and independent FP32 verification.")
    return "\n".join(lines)

if __name__=="__main__":
    old.LIMITS.update(context={"context":64},prefill={"cpp":32,"py":32},long={"long39":64})
    try: old.main(sys.modules[__name__])
    except (ValueError,OSError,KeyError) as err: sys.exit(f"ERROR: {err}")
