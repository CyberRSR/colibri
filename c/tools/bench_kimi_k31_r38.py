"""Kimi K3.1 Pro r38. Choose legacy profiles on r35 banks and compact
profiles on r38 banks. Use --reference for a completed run on other media.
Repeat the same command after interruption. Never converts or deletes weights.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import bench_kimi_k31_r37 as r37
import k38_pack as pack

prev=r37.prev
b=prev.b
PROMPTS={
    "cpp38":b"""Implement a thread-safe C++20 bounded queue with push, pop, close, and
std::stop_token cancellation. Define the linearization points. Use a single mutex,
two condition_variables and a preallocated circular buffer. Never lose a value on a
cancelled operation. Allow multiple producers and consumers. Support move-only
elements with noexcept move constructors. Make close idempotent and allow draining.
Return compilable code with tests for a blocked producer, cancelled consumer, and
close while waiting. Explain precisely when an item becomes visible and why no
notification can get lost.""",
    "probe38":b"""Implement a C++20 tokenizer for a stream of UTF-8 bytes arriving
in arbitrary chunks. Show a stateful API that handles split multibyte sequences,
reports malformed inputs with absolute offsets, and emits identifiers, comments,
integers, quoted strings, and punctuation. Write tests feeding the same input at
every possible split point. Use a table of cases and show the expected tokens,
offsets, and diagnostics. Do not use any third-party packages. Include CMake and
a short example of handling a nonblocking file descriptor. Explain how your
state machine resumes after a truncated string and how it treats line endings."""
}
LIMITS={"smoke":{"cpp":32,"py":32},"screen":{"cpp":320},"speed":{"cpp":2048,"py":1536},
        "quality":{"cpp":2048,"py":1536,"context":64},"holdout":{"cpp38":320},
        "probe":{"probe38":32}}
COLUMNS=r37.COLUMNS+["K3_TILE_FULL","K3_DRAFT_CURVE","K3_DRAFT_P","K3_SCALE_BIAS",
    "K3_SCALE_FIXED_CACHE","K3_DRAFT_PROBE_ROWS","first_token_s","accepted_route",
    "scale2_calls","scale4_calls","decode_peak","decode_stride","decode_released","decode_lent",
    "prefill_kv_cap","decode_kv_cap","K3_NO_ECO","K3_DRAFT_LOOKUP","K3_GPU_PIN_GB"]
FIELDS=("steps","proposed","kept","disk_decode_route","decode_experts")
IDENTITY=("output_sha256","logits_sha256","prompt","tokens","eos","disk_prefill_route")


def settings(name):
    parts=name.split("-")
    if parts[0] not in ("legacy","compact"):
        raise ValueError("Expected legacy or compact")
    compact=parts[0]=="compact"
    _,cfg=r37.settings("test:37:2:ram180:gpu")
    cfg.update(K3_MIRROR_SPLITS="1.1;1.1;1.0",K3_ACCEPTED_ROUTES="1",K3_DRAFT_CURVE="1")
    if compact:
        cfg.update(K3_SCALE_BIAS="0",K3_SCALE_FIXED_CACHE="0",K3_GPU_PIN_GB="0")
    for option in parts[1:]:
        if option=="stock": cfg["K3_MIRROR_SPLITS"]="1.1;1.1;0.8"
        elif compact and option=="fixed": cfg["K3_SCALE_FIXED_CACHE"]="1"
        elif compact and option=="bias": cfg["K3_SCALE_BIAS"]="1"
        elif re.fullmatch("c[1-5]",option): cfg["K3_DRAFT_CURVE"]=option[1]
        elif re.fullmatch("p[1-8]",option):
            cfg.update(K3_DRAFT_PROBE_ROWS=option[1],K3_DRAFT_P="0.00")
        elif option=="lookup": cfg["K3_DRAFT_LOOKUP"]="1"
        elif option=="suffix": cfg["K3_DRAFT_LOOKUP"]="2"
        elif option=="off": cfg["K3_TILE_BYPASS"]="0"
        elif option=="eco": cfg["K3_NO_ECO"]="1"
        elif re.fullmatch("min[5-9][0-9]",option): cfg["K3_DRAFT_P"]="0."+option[3:]
        else: raise ValueError("Unknown option "+option)
    return compact,cfg


def check_run(folder,row,earlier):
    r37.check_run(folder,row)
    log=(folder/row["engine_log"]).read_text(encoding="utf-8",errors="replace")
    compact=row["K3_TILE_FULL"]==pack.ROOT
    if row["K3_TILE_FULL"] not in (pack.PARENT,pack.ROOT):
        raise ValueError("Unknown index")
    if row["K3_TILE_BYPASS"]=="1" and row["bypass_storage"]!="111":
        raise ValueError("BypassIO inactive on one or more volumes")
    if (row["layout_native"] or row["layout_tiled"]!=int(row["decode_experts"]) or
        int(row["chain_layers"])!=48 or int(row["chain_fallback"]) or
        row["overlap_calls"]!=row["shared_layers"]*row["steps"] or
        row["vram_granted_mb"]!=384 or int(row["shared_layers"])!=63 or
        set(k for k in row if re.fullmatch("read_[A-Z]_gb",k))!={"read_E_gb","read_F_gb","read_C_gb"}):
        raise ValueError("Unexpected device or cache configuration in "+row["tag"])
    if (int(row["decode_peak"])!=(1024 if compact else 910) or
        int(row["decode_stride"])!=(16 if compact else 18)*2**20 or
        int(row["decode_live"])<int(row["decode_peak"])-int(row["decode_lent"])-8 or
        (row.get("K3_SCALE_FIXED_CACHE")=="1" and row["cache_base"]!=95)):
        raise ValueError("Unexpected large pages or RAM budget in "+row["tag"])
    if compact and row.get("K3_GPU_PIN_GB")=="0" and " 0 GiB of the cache's slots pinned" not in log:
        raise ValueError("Compact cache must use host allocations")
    stats=re.findall(r"\[K38-SCALE\] narrow=(\d+) wide=(\d+) bias=(\d+)",log)
    if compact:
        if len(stats)!=1 or stats[0][2]!=row["K3_SCALE_BIAS"]:
            raise ValueError("Missing or different scale kernel")
        narrow,wide,_=map(int,stats[0])
        if (min(narrow,wide)<=0 or narrow+wide!=row["layout_tiled"] or
            abs(float(row["decode_weight_gb"])*1e9-(narrow*pack.LENGTH[2]+wide*pack.LENGTH[4]))>501):
            raise ValueError("Incorrect compact byte count")
        row.update(scale2_calls=narrow,scale4_calls=wide)
    elif stats: raise ValueError("Unexpected scale kernel")
    routes=re.findall(r"\[K38-ACCEPT\] rows=(\d+) route=([0-9a-f]{16})",log)
    if row.get("K3_ACCEPTED_ROUTES")=="1":
        if len(routes)!=1 or int(routes[0][0])!=row["tokens"]-row["eos"]:
            raise ValueError("Missing accepted positions")
        row["accepted_route"]=routes[0][1]
    if row.get("K3_DRAFT_PROBE_ROWS"):
        k=int(row["K3_DRAFT_PROBE_ROWS"])-1
        if not int(row[f"depth_{k}_steps"]) or f"[K38-PROBE] rows={k+1}" not in log:
            raise ValueError("Depth was not probed")
    if row.get("K3_NO_ECO") and "[K38-ECO] disabled=1" not in log:
        raise ValueError("Power throttling override was not applied")
    for ref in earlier:
        if any(row[k]!=ref[k] for k in IDENTITY):
            raise b.QualityError("Different text, FP32 or prefill route vs "+ref["tag"])
        if row.get("accepted_route") and ref.get("accepted_route") and row["accepted_route"]!=ref["accepted_route"]:
            raise b.QualityError("Different accepted routes vs "+ref["tag"])
        same=all(row.get(k)==ref.get(k) for k in ("K3_DRAFT_CURVE","K3_DRAFT_P","K3_DRAFT_PROBE_ROWS","K3_DRAFT_LOOKUP"))
        if same and row["K3_DRAFT_CURVE"] in ("1","2","3") and any(row[k]!=ref[k] for k in FIELDS):
            raise b.QualityError("Different fixed-depth blocks vs "+ref["tag"])


def schedule(names,phase,repeats):
    for rep in range(1,repeats+1):
        tasks=list(LIMITS[phase].items())
        for task,n in (tasks if rep%2 else tasks[::-1]):
            for name in (names if (list(LIMITS[phase]).index(task)+rep)%2 else names[::-1]):
                yield (f"{phase}-{rep}-{task}-{name}",rep,task,n,name)


def read_row(folder,job,cfg,checks,earlier):
    comparable=[x for x in earlier if x.get("K3_DRAFT_CURVE") in ("1","2","3") and
        all(x.get(k)==cfg.get(k) for k in ("K3_DRAFT_CURVE","K3_DRAFT_LOOKUP","K3_DRAFT_PROBE_ROWS","K3_DRAFT_P"))]
    row=b.saved_result(folder,job,cfg,checks,comparable)
    if row is None: return None
    if checks:
        dump=(folder/row["engine_log"]).with_suffix(".f32")
        if dump.stat().st_size!=655360*(row["prompt"]+row["tokens"]-row["eos"]) or b.digest(dump)!=row["logits_sha256"]:
            raise ValueError("Missing or changed FP32 capture")
    check_run(folder,row,earlier)
    return row


def prior(folder,phase):
    rows=[]
    if not folder: return rows
    meta=json.loads((folder/"plan.json").read_text())
    if meta["phase"]!=phase or not meta["jobs"]: raise ValueError("Invalid reference phase")
    for job in meta["jobs"]:
        earlier=[r for r in rows if r["task"]==job[2]]
        cfg=meta["profiles"][job[-1]]
        if job[2]=="context": cfg=dict(cfg,K3_KV_GEN="1")
        row=read_row(folder,job,cfg,meta["checks"],earlier)
        if not row: raise ValueError("Incomplete reference")
        rows.append(row)
    return rows


def summary(rows,phase):
    if phase in ("quality","smoke","holdout","probe"):
        return f"Verified {sum(r['tokens']+r['prompt']-r['eos'] for r in rows)} FP32 rows. Excluded from speed."
    lines=list(prev.report(rows))
    by_name={name:[x for x in rows if x["profile"]==name] for name in dict.fromkeys(x["profile"] for x in rows)}
    for name,group in by_name.items():
        lines.append(f"{name} first token {sum(x['first_token_s'] for x in group)/len(group):.3f}s mean")
    if len(by_name)>1:
        control=next(iter(by_name.values()))
        for name,group in list(by_name.items())[1:]:
            for task in (*LIMITS[phase],None):
                rate=b.throughput(group,task)
                lines.append(f"{name} {task or 'total'} {rate/b.throughput(control,task)-1:+.2%}")
    winner=max(by_name,key=lambda p:b.throughput(by_name[p]))
    row=by_name[winner][0]
    lines.append(f"Fastest measured {winner}  -RamGB {row['RAM_GB']} -TileSplits '{row['K3_MIRROR_SPLITS']}' "
                 f"-DraftCurve {row['K3_DRAFT_CURVE']} -DraftP {row['K3_DRAFT_P']} -DraftLookup {row['K3_DRAFT_LOOKUP']} "
                 f"-TileBypass {row['K3_TILE_BYPASS']} -ScaleBias {row.get('K3_SCALE_BIAS','0')} "
                 f"-ScaleFixedCache {row.get('K3_SCALE_FIXED_CACHE','0')} -NoEco {row.get('K3_NO_ECO','0')}")
    lines.append("Require separate full quality verification before deployment.")
    return "\n".join(lines)


def main(suite=None):
    p=argparse.ArgumentParser(description=suite.__doc__ if suite else __doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--phase",choices=list(LIMITS),default="screen")
    p.add_argument("--profiles",nargs="+",default=suite.DEFAULT if suite else ["compact","compact-bias-c5"])
    p.add_argument("--exe",type=Path,default=b.ENGINE/"kimi_k3.exe")
    p.add_argument("--model",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    p.add_argument("--mirrors",default=b.MIRRORS)
    p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--reference",type=Path)
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    if suite: suite.options(p)
    opt=p.parse_args()
    folder=opt.folder.resolve()
    names=opt.profiles
    if not 1<=opt.repeat<=10 or len(names)!=len(set(names)):
        p.error("Use distinct profiles and 1..10 repeats")
    if any(re.search(r"(?:^|-)p[0-9]",name) for name in names):
        p.error("Use --phase probe to run controlled depth probes")
    if opt.phase=="probe": names=[f"{n}-p{k}" for n in names for k in range(1,9)]
    jobs=list(schedule(names,opt.phase,opt.repeat))
    checks=opt.phase not in ("speed","screen","prefill","long","project")
    refs=prior(opt.reference,opt.phase)
    if set(names)&{r["profile"] for r in refs}: raise ValueError("Use different reference names")
    plan=dict(jobs=[list(j) for j in jobs],phase=opt.phase,checks=checks,model=str(opt.model.resolve()),
              profiles={},hashes={},prompts={t:hashlib.sha256(b.prompt_bytes(t)).hexdigest() for t in LIMITS[opt.phase]},
              reference=[(r["tag"]+" "+r["output_sha256"]+" "+str(r["decode_s"])) for r in refs])
    runs={}
    for name in names:
        compact,opts=suite.settings(name,opt) if suite else settings(name)
        exe=suite.engine(name,opt) if suite else opt.exe
        args,cfg,hashes=prev.full.configuration(exe.resolve(),"bias8",checks,model=opt.model,
                                                mirrors=opt.mirrors,drives=3,compact=compact)
        if b"K3_ACCEPTED_ROUTES" not in args.exe.read_bytes():
            if name not in ("legacy","legacy-stock"): raise ValueError("Use the r38 build")
            del opts["K3_ACCEPTED_ROUTES"]
        cfg.update(opts)
        if opt.phase in ("quality","context"): cfg.update(K3_KV_MIN="4096")
        plan["profiles"][name]=cfg
        plan["hashes"][name]=hashes
        runs[name]=args,cfg
    if opt.dry_run:
        print("Verified",len(jobs),"jobs",flush=True)
        return
    if not opt.verify_only: folder.mkdir(parents=True,exist_ok=True)
    path=folder/"plan.json"
    if path.exists() or opt.verify_only:
        if json.loads(path.read_text())!=plan: raise ValueError("Plan mismatch. Use a fresh directory")
    else:
        with path.open("x") as f: json.dump(plan,f,indent=2)

    def log(msg):
        line=f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line,flush=True)
        if not opt.verify_only:
            with (folder/"progress.log").open("a",encoding="utf-8") as f: print(line,file=f)
    rows=[]
    for job in jobs:
        tag,rep,task,n,name=job
        args,cfg=runs[name]
        if task=="context": cfg=dict(cfg,K3_KV_GEN="1")
        earlier=[r for r in refs+rows if r["task"]==task]
        if any(b.digest(args.exe.with_name(k))!=v for k,v in plan["hashes"][name].items()):
            raise ValueError("Binaries changed during benchmark")
        row=read_row(folder,job,cfg,checks,earlier)
        if row is None:
            if opt.verify_only: raise ValueError("Pending "+tag)
            # WDDM may choose a smaller pool. Keep these startup logs,
            # never include those attempts in the timing or quality rows.
            args.require_shared=63
            for attempt in range(3):
                try:
                    if suite: suite.before_launch(cfg)
                    row,_=b.execute(args,folder,job,cfg,log)
                    break
                except (b.PlacementChanged,args.suite.PagesUnavailable) as err:
                    log(f"Excluded startup: {err}")
                    if attempt==2: raise
                    time.sleep(5)
            b.validate(row,task,n,[])
            check_run(folder,row,earlier)
            if suite: suite.check(folder,row)
            tmp=folder/(tag+".partial")
            tmp.write_text(json.dumps(row,indent=2),encoding="utf-8")
            tmp.replace(folder/(tag+".json"))
            row=read_row(folder,job,cfg,checks,earlier)
        if suite: suite.check(folder,row)
        rows.append(row)
        if not opt.verify_only: prev.export(folder,"results",refs+rows,suite.COLUMNS if suite else COLUMNS)
        log(f"OK {tag} {row['tok_s']} tok/s, {row['cache_base']} slots, {row['read_gb_tok']} GB/tok")
    report=suite.summary(rows,opt.phase) if suite else summary(refs+rows,opt.phase)
    if not opt.verify_only:
        (folder/"summary.log").write_text(report+"\n",encoding="utf-8")
        if opt.phase=="probe":
            from bench_kimi_k31_r28 import draft_report
            draft_report(folder,rows)
    log(report)
    log("COMPLETE")


if __name__=="__main__":
    try: main()
    except (ValueError,OSError,KeyError) as err: sys.exit(f"ERROR: {err}")
