"""Kimi K3.1 compact upload trials. Use r39 with --baseline-exe, control
for r39 settings on the new host, cpu for routed prompt experts on CPU,
or pipe/packed/stage/slot, optionally with -min2/4/8/12 and -tail.
Use -shared for the resident path, -cut640 for short prompts on CPU,
-mix1/2 for hybrid decode. Sizes, smoke, quality and holdout write
FP32. Use a separate directory for each phase. Repeat to resume."""
import re
import sys
import bench_kimi_k31_r39 as prev

old=prev.old
options=prev.options
before_launch=prev.before_launch
DEFAULT=["control","control-shared-cut640"]
MODES={"control":0,"pipe":1,"packed":2,"stage":3,"slot":4,"cpu":0}
BASE="win32-seed-merge-plain-gpu1-ram186"
COLUMNS=prev.COLUMNS+["K3_UPLOAD","K3_UPLOAD_ROWS","K3_UPLOAD_TAIL","K3_PROMPT_CPU",
                      "h2d_bytes","stage_s","submit_s","wait_s","skipped","tails","prefill_free_gib",
                      "decode_free_gib","prefill_wall_s","disk_prefill_wait_s","prefill_experts",
                      "K3_UPLOAD_PIECES","K3_UPLOAD_ORDER","K3_UPLOAD_WAKE","K3_GPU_CPU_WAVE","early","parts",
                      "K3_DECODE_JOBS","hybrid_jobs","hybrid_rows","hybrid_weights","hybrid_inputs","hybrid_outputs",
                      "hybrid_wait_s","hybrid_submit_s","K3_PROMPT_BIAS","corrected_rows",
                      "K3_PROMPT_SHARED","K3_PROMPT_CUTOFF","resident_jobs","resident_rows","cpu_layers"]
old.LIMITS.update(prefill={"cpp":32,"py":32},long={"long39":64},context={"context":64})
old.LIMITS["sizes"]={"mid40":32,"half40":32,"wide40":32}
old.LIMITS["project"]={"wide40":64}

def engine(name,opt):
    if name!="r39": return opt.exe
    if not opt.baseline_exe: raise ValueError("Specify --baseline-exe for r39")
    return opt.baseline_exe

def settings(name,opt):
    compact,cfg=prev.settings(BASE,opt)
    if name=="r39": return compact,cfg
    mode,*opts=name.split("-")
    if mode not in MODES or (mode=="cpu" and any(x not in ("bias1","bias2","shared") for x in opts)):
        raise ValueError("Unknown upload profile "+name)
    if b"[K40-PROMPT]" not in opt.exe.read_bytes() or b"k3cu_moe_submit40" not in opt.exe.with_name("coli_cuda_k3.dll").read_bytes():
        raise ValueError("Use the r40 EXE and Kimi CUDA DLL")
    cfg.update(K3_UPLOAD=str(MODES[mode]),K3_UPLOAD_ROWS="0",K3_UPLOAD_TAIL="0",K3_PROMPT_CPU=str(int(mode=="cpu")))
    for flag in opts:
        if flag in ("min2","min4","min8","min12"): cfg["K3_UPLOAD_ROWS"]=flag[3:]
        elif flag=="tail": cfg["K3_UPLOAD_TAIL"]="1"
        elif flag=="wake": cfg["K3_UPLOAD_WAKE"]="1"
        elif flag in ("split","pieces") and mode=="slot": cfg["K3_UPLOAD_PIECES"]="1" if flag=="split" else "2"
        elif re.fullmatch("order([1-9]|1[0-2])",flag): cfg["K3_UPLOAD_ORDER"]=flag[5:]
        elif re.fullmatch("wave(2|6|8|12|16)",flag): cfg["K3_GPU_CPU_WAVE"]=flag[4:]
        elif flag in ("mix1","mix2"): cfg["K3_DECODE_JOBS"]=flag[-1]
        elif flag in ("bias1","bias2"): cfg["K3_PROMPT_BIAS"]=flag[-1]
        elif flag=="shared": cfg["K3_PROMPT_SHARED"]="1"
        elif re.fullmatch("cut(256|384|512|640|768|1024|1536|2048)",flag): cfg["K3_PROMPT_CUTOFF"]=flag[3:]
        else: raise ValueError("Unknown scheduler flag "+flag)
    return compact,cfg

def check(folder,row):
    prev.check(folder,row)
    if row["profile"]=="r39": return
    log=(folder/row["engine_log"]).read_text("utf8",errors="replace")
    mode=int(row["K3_UPLOAD"])
    cpu=int(row["K3_PROMPT_CPU"])
    floor=int(row["K3_UPLOAD_ROWS"])
    tail=int(row["K3_UPLOAD_TAIL"])
    if f"[K40] upload={mode} min_rows={floor} tail={tail} cpu_only={cpu}" not in log:
        raise ValueError("Missing r40 configuration")
    def fields(tag):
        hits=re.findall(r"\[K40-"+tag+r"\] ([^\r\n]+)",log)
        if len(hits)!=1: raise ValueError("Expected one K40-"+tag)
        return dict(pair.split("=") for pair in hits[0].split())
    def save(k,v):
        if k in row and row[k]!=v: raise ValueError("Changed "+k)
        row[k]=v
    jobs=row["gpu_jobs"]
    stats=fields("PROMPT")
    cutoff=int(row.get("K3_PROMPT_CUTOFF",0))
    shared=int(row.get("K3_PROMPT_SHARED",0))
    cpu=cpu or row["prompt"]<=cutoff
    if cutoff or shared:
        policy=fields("POLICY")
        if policy!=dict(cutoff=str(cutoff),resident=str(shared),bias=row.get("K3_PROMPT_BIAS","0"),decode=row.get("K3_DECODE_JOBS","0")):
            raise ValueError("Unexpected shared expert policy")
        resident=fields("SHARED")
        save("cpu_layers",int(resident["cpu_layers"]))
        save("resident_jobs",int(resident["jobs"]))
        save("resident_rows",int(resident["rows"]))
        if (row["cpu_layers"]!=cpu*int(row["disk_prefill_groups"]) or int(resident["missed"]) or
            row["resident_jobs"]!=shared*int(row["shared_layers"]) or row["resident_rows"]!=row["resident_jobs"]*row["prompt"]):
            raise ValueError("Missing or unexpected shared prompt work")
    if "early" in stats or any(row.get(k) for k in ("K3_UPLOAD_PIECES","K3_UPLOAD_ORDER","K3_UPLOAD_WAKE","K3_GPU_CPU_WAVE","K3_DECODE_JOBS")):
        queue=fields("QUEUE")
        if queue!=dict(pieces=row.get("K3_UPLOAD_PIECES","0"),order=row.get("K3_UPLOAD_ORDER","0"),
                       wake=row.get("K3_UPLOAD_WAKE","0"),wave=row.get("K3_GPU_CPU_WAVE","4")):
            raise ValueError("Unexpected queue settings")
        for k in ("early","parts"): save(k,int(stats[k]))
        if not (0<=row["early"]<=jobs and bool(row["early"])==(queue["pieces"]=="2") and row["parts"]==3*row["early"]):
            raise ValueError("Incomplete or inactive early uploads")
    if row.get("K3_DECODE_JOBS"):
        h=fields("DECODE")
        if h["limit"]!=row["K3_DECODE_JOBS"] or h["failed"]!="0":
            raise ValueError("Decode fallback")
        for k in ("jobs","rows","weights","inputs","outputs","wait_s","submit_s"):
            save("hybrid_"+k,(float if k.endswith("_s") else int)(h[k]))
        m=row["hybrid_jobs"]
        if not (0<int(h["waves"])<=m<=int(h["waves"])*int(h["limit"]) and
                2*m<=row["hybrid_rows"]<=8*m and row["hybrid_outputs"]==row["hybrid_rows"]*3584*4 and
                m*old.pack.LENGTH[2]<=row["hybrid_weights"]<=m*old.pack.LENGTH[4] and row["hybrid_inputs"]>0):
            raise ValueError("Invalid hybrid decode counters")
    elif "[K40-DECODE]" in log: raise ValueError("Unexpected hybrid decode")
    if row.get("K3_PROMPT_BIAS"):
        bias=fields("BIAS")
        save("corrected_rows",int(bias["rows"]))
        if bias["mode"]!=row["K3_PROMPT_BIAS"] or not row["corrected_rows"]:
            raise ValueError("Missing CPU prompt corrections")
    elif "[K40-BIAS]" in log: raise ValueError("Unexpected prompt corrections")
    if int(stats["layers"])!=(0 if cpu else int(row["disk_prefill_groups"])) or bool(jobs)==bool(cpu):
        raise ValueError("Unexpected GPU assignment")
    for k in ("skipped","tails"): save(k,int(stats[k]))
    if (row["skipped"] and not floor) or (row["tails"] and not tail) or row["gpu_rows"]<floor*jobs:
        raise ValueError("Wrong threshold or tail policy")
    if mode and not cpu:
        cu=fields("CUDA")
        n=int(cu["bytes"])
        if (int(cu["submitted"])!=jobs or int(cu["direct"])!=(jobs if mode>=2 else 0)
            or int(cu["staged"])!=(n if mode==3 else 0)
            or not jobs*old.pack.LENGTH[2]<=n<=jobs*old.pack.LENGTH[4]):
            raise ValueError("Incorrect CUDA transfer counts")
        save("h2d_bytes",n)
        for key in ("stage_s","submit_s","wait_s"): save(key,float(cu[key]))
    elif "[K40-CUDA]" in log: raise ValueError("Unexpected CUDA upload")

def comparison(rows,phase):
    """Matched repeats, identical tasks and outputs, no FP32 timing."""
    tasks={"speed":{"cpp","py"},"long":{"long39"},"project":{"wide40"},"prefill":{"cpp","py"}}.get(phase)
    if not tasks: return
    by={}
    for r in rows:
        key=r["rep"],r["task"]
        group=by.setdefault(r["profile"],{})
        if key in group: raise ValueError("Duplicate run")
        group[key]=r
    control="r39" if "r39" in by else "control"
    if control not in by: return
    base=by.pop(control)
    reps=sorted({k[0] for k in base})
    if len(reps)<2 or len(reps)%2: return
    if set(base)!={(i,t) for i in reps for t in tasks}: raise ValueError("Unbalanced control")
    for name,pairs in by.items():
        if base.keys()!=pairs.keys(): raise ValueError("Incomplete pairs")
        for key in base:
            a,b=base[key],pairs[key]
            if (a["logits_sha256"] or b["logits_sha256"] or not a["accepted_route"] or
                any(a[k]!=b[k] for k in (*old.IDENTITY,"accepted_route"))):
                raise ValueError("Incompatible speed evidence")
        def speed(metric,keys):
            return sum(base[k][metric] for k in keys)/sum(pairs[k][metric] for k in keys)-1
        metric="prefill_s"
        gains={k:speed(k,base) for k in (metric,"first_token_s","decode_s","wall_s")}
        paired=[speed(metric,[k for k in base if k[0]==i]) for i in reps]
        per_task=[speed(metric,[k for k in base if k[1]==t]) for t in sorted(tasks)]
        ok=(gains[metric]>=.01 and min(paired)>0 and min(per_task)>0 and gains["first_token_s"]>0)
        if phase=="speed":
            ok=ok and gains["decode_s"]>=-.01 and gains["wall_s"]>0
        yield name,gains,paired,ok

def summary(rows,phase):
    if phase in ("quality","context","holdout","smoke","sizes"): return old.summary(rows,"quality")
    lines=list(old.prev.report(rows))
    groups={p:[r for r in rows if r["profile"]==p] for p in dict.fromkeys(r["profile"] for r in rows)}
    base=groups.get("r39",groups.get("control",next(iter(groups.values()))))
    for name,group in groups.items():
        for k in ("prefill_s","first_token_s","decode_s","wall_s"):
            total=sum(x[k] for x in group)
            lines.append(f"{name} mean {k} {total/len(group):.4f}, time vs {base[0]['profile']} {total/sum(x[k] for x in base)-1:+.3%}")
        lines.append(f"{name} decode vs {base[0]['profile']} {old.b.throughput(group)/old.b.throughput(base)-1:+.3%}")
    for name,gains,paired,ok in comparison(rows,phase):
        lines.append(f"{name} prefill throughput {gains['prefill_s']:+.3%}, paired "+
                     ", ".join(f"{v:+.2%}" for v in paired))
        if ok and name==DEFAULT[1]:
            lines.append("Prefill candidate for independent quality and timing checks. "
                         "-PromptCutoff 640 -PromptShared 1 -Upload 0 -DecodeJobs 0")
    lines.append("Compare complete coding answers in speed, first token in long and FP32 separately in quality.")
    return "\n".join(lines)

if __name__=="__main__":
    try: old.main(sys.modules[__name__])
    except (ValueError,OSError,KeyError) as err: sys.exit(f"ERROR: {err}")
