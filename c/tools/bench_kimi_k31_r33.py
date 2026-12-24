"""Kimi K3.1 r33. Compare exact attention and routing chains with r32.1
autoI. A full coding run includes separate long C++ indexer controls.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
from bench_kimi_k31_r28 import fields
import bench_kimi_k31_r31 as cache
import bench_kimi_k31_r32 as vram

VERSION = "r33"
PS_FLAGS = dict(ChainLayers="K3_CHAIN_LAYERS", ChainRoute="K3_CHAIN_ROUTE",
                DsaMirror="K3_DSA_MIRROR", ChainMB="K3_CHAIN_MB")
configure = vram.configure
finish = cache.finish
paired_note = vram.paired_note


def profile(n=0, route=False, dsa=0):
    return dict(vram.PROFILES["autoI"], K3_CHAIN_LAYERS=str(n), K3_CHAIN_ROUTE=str(int(route)),
                K3_DSA_MIRROR=str(2 if n else dsa), K3_CHAIN_MB="512")


PROFILES = {"stock": profile(), **{f"chain{n}": profile(n) for n in (4,8,16,24,32,48)},
            **{f"route{n}": profile(n,True) for n in (8,16,32,48)}}
DEFAULT_PROFILES = list(PROFILES)
# Neither short coding prompt crosses 2048 positions. Never rank these
# independent mirrors on a workload where they would do nothing.
INDEXERS = {"serial": profile(dsa=1), "batch": profile(dsa=2)}
COUNTERS = ("requested","layers","route","dsa","nk","nm","nr","aux","kda","mla","routed","partial",
            "rows","fallback","limit","allocated","growth","picks","uploaded","reused","kv_up","kv_reuse")
TIMES = ("kda_s","mla_s","route_s","settle_s","sync_s","pick_s")
COLUMNS = tuple("chain_"+k for k in COUNTERS+TIMES)+("chain_ineligible",)


def options(argv=None):
    return cache.options(argv,suite=sys.modules[__name__])


def check_build(exe, dll):
    vram.check_build(exe,dll)
    if (any(s not in exe for s in (b"K3_CHAIN_LAYERS",b"K3_DSA_MIRROR",b"[K33-CHAIN]",b"[K33-KV]"))
            or any(b"k3cu_chain_"+s not in dll for s in (b"ready",b"kda",b"mla",b"route",b"pick"))):
        raise ValueError("Use both the r33 executable and r33 CUDA DLL from the separate test folder")


def chain_stats(log,cfg,result):
    raw = {}
    for part in ("CHAIN","KV"):
        lines = re.findall(rf"\[K33-{part}\] ([^\r\n]+)",log)
        if len(lines)!=1:
            raise ValueError("Missing or repeated K33-"+part)
        raw.update(fields(lines[0]))
    a={k:int(raw[k]) for k in COUNTERS}
    a.update({k:float(raw[k]) for k in TIMES})
    if any(v<0 or not math.isfinite(v) for v in a.values()):
        raise ValueError("Invalid chain counters")
    reason=""
    n,route,dsa,mb=(int(cfg[k]) for k in PS_FLAGS.values())
    if (a["requested"],a["layers"],a["route"],a["dsa"],a["limit"])!=(n,n,route,dsa,mb*2**20):
        reason="Requested chain or mirror did not fit or was not enabled"
    steps=result["steps"]
    rows=steps+result["proposed"]
    nm=n//4
    nk=n-nm
    nr=(n-1)*route if n else 0
    if (a["fallback"] or (a["nk"],a["nm"],a["nr"])!=(nk,nm,nr)
            or not 92*steps<=result["router_calls"]+a["routed"]<=184*steps
            or (a["kda"],a["mla"],a["routed"])!=(nk*steps,nm*steps,nr*steps)
            or a["rows"]!=nk*rows or a["partial"]>nk*steps
            or a["allocated"]>a["limit"] or bool(a["aux"])!=bool(n)
            or (n and (not a["kda_s"] or not a["sync_s"] or a["partial"]<nk*result["partial"]))
            or (nm and (not a["mla_s"] or a["kv_up"]<nm*result["prompt"] or not a["kv_reuse"]))
            or (nr and not a["route_s"])):
        reason=reason or "Incomplete decode chain, commits or KV reuse"
    long=result["prompt"]>=2048
    if long and dsa:
        if (a["picks"]!=24*rows or not a["reused"] or a["uploaded"]<24*result["prompt"] or
                a["growth"]<24+nm or not a["pick_s"]):
            reason=reason or "Missing long-context GPU selections or incremental keys"
    elif a["picks"] or a["uploaded"] or a["reused"]:
        reason=reason or "Unexpected GPU DSA selection"
    if bool(a["growth"])!=bool(a["allocated"]) or bool(a["growth"])!=bool(nm or (long and dsa)):
        reason=reason or "Missing or unexpected GPU mirror"
    return dict({"chain_"+k:v for k,v in a.items()},chain_ineligible=reason)


def chain_report(folder,rows):
    cache.export(folder,"chain",rows,("tag","rep","task","profile","steps","decode_s","tok_s",
                 "vram_used_gib","shared_layers")+COLUMNS)
    lines=["","Decode chains in chain.csv. KDA and MLA timings include the full operation.",
           "Task Profile       Layers   KDA calls   MLA calls   Router calls   Mirror MiB"]
    for r in rows:
        lines.append(f"{r['task']:<5}{r['profile']:<14}{r['chain_layers']:6}{r['chain_kda']:12}"
                     f"{r['chain_mla']:12}{r['chain_routed']:15}{r['chain_allocated']/2**20:13.1f}")
    return lines


def long_controls(quality,folder,plan,contexts,run,tell):
    """Check serial and batched picks in isolation with the same long reference.
    A failed optional diagnostic is reported separately from the paired jobs."""
    data=contexts[:]
    keys=("tag","profile","prompt","tokens","steps","prefill_s","decode_s","tok_s","wall_s",
          "output_sha256","logits_sha256")+COLUMNS
    excluded=[]
    for name in INDEXERS:
        job=("index-"+name,0,"context",64,name)
        cfg=dict(plan["profiles"]["stock"],K3_DSA_MIRROR=INDEXERS[name]["K3_DSA_MIRROR"],
                 K3_KV_MIN="4096",K3_KV_GEN="1")
        if bench.previous_failures(folder,[job]):
            tell("Excluded DSA diagnostic "+name+" after a failed check.")
            excluded.append(name)
            continue
        try:
            tell("Long C++ DSA diagnostic "+name)
            data.append(run(quality,job,cfg,contexts))
        except bench.QualityError as error:
            if quality.verify_only:
                raise
            tell(f"Excluded DSA diagnostic {name}. {error}")
            excluded.append(name)
        if not quality.verify_only:
            cache.export(folder,"dsa",data,keys)
    if not quality.verify_only:
        cache.export(folder,"dsa",data,keys)
    timings=", ".join(f"{r['profile']} {r['decode_s']:.3f}s" for r in data)
    note=f"Long C++ decode with FP32 capture, one diagnostic pass per profile. {timings}.\n"
    if excluded:
        note+="Failed DSA diagnostics "+", ".join(excluded)+".\n"
    return note,"batch" not in excluded


# Use the server tokenizer and the real K3CHAT1 framing. A single CLI
# prompt is limited to 65536 tokens and a full 128K logits dump is 80 GiB.
HISTORY = {16:1222,32:2392,64:4733,128:9415}


def history(argv):
    parser=argparse.ArgumentParser(description="Optional C++ history checks in Ki tokens")
    parser.add_argument("--history",type=int,choices=HISTORY,nargs="+",required=True)
    parser.add_argument("--profiles",choices=PROFILES,nargs="+",default=["stock","chain16"])
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--exe",default=str(bench.ENGINE/"kimi_k3.exe"))
    parser.add_argument("--output",default=str(bench.ENGINE/"bench-r33"))
    opt=parser.parse_args(argv)
    if len(set(opt.history))!=len(opt.history) or opt.profiles[0]!="stock" or len(opt.profiles)<2:
        parser.error("Use distinct lengths and --profiles stock <challenger> ...")
    args=options(["--exe",opt.exe,"--output",opt.output,"--profiles",*opt.profiles])
    profiles=bench.profiles(args)
    hashes=bench.preflight(args)
    folder=args.output/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-history")
    plan=dict(hashes=hashes,profiles=profiles,fixtures={n:HISTORY[n] for n in opt.history})
    print("C++ history diagnostic, 64 generated tokens, text and tool hashes, no recommendation.")
    print(json.dumps(plan["fixtures"]),opt.profiles)
    if opt.dry_run:
        return
    from bench_kimi_k31_r28_sessions import session
    bench.check_idle(args.exe)
    folder.mkdir(parents=True)
    (folder/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print(folder,flush=True)
    def tell(line):
        with (folder/"progress.log").open("a",encoding="utf-8") as stream:
            print(datetime.now().isoformat(timespec="seconds"),line,file=stream)
        print(line,flush=True)
    rows=[]
    for n in opt.history:
        text=cache.context_prompt(HISTORY[n])
        wire=f"K3CHAT1\nM user {len(text)}\n"+text.decode("utf-8")+"G 0\n"
        ref=None
        for name,cfg in profiles.items():
            tag=f"{n}k-{name}"
            tell("START "+tag)
            env=bench.environment(args,cfg,folder,None)
            env.update(SERVE="1",SNAP=str(args.model),KV_SLOTS="1",K3_VISION="0",
                       K3_DRAFT_RESTORE="0",K3_SESSIONS="0",K3_PREFIX_LOG="1")
            row=session(args,folder,env,tag,[(tag,wire,64)])[0]
            log=(folder/(tag+".log")).read_text(encoding="utf-8",errors="replace")
            state_line=re.search(r"\[K32-STATE\] ([^\r\n]+)",log)
            if not state_line:
                raise ValueError(f"{tag} missing decode statistics")
            state=fields(state_line[1])
            row.update(router_calls=int(state["calls"]),partial=int(state["partial"]))
            row.update(chain_stats(log,cfg,row))
            row.update(tag=tag,profile=name,target_k=n,prompt_sha256=hashlib.sha256(text).hexdigest())
            prompt=re.search(r"prompt of (\d+) tokens \(0 reused\) in ([\d.]+)s",log)
            if not prompt or int(prompt[1])!=row["prompt"] or abs(row["prompt"]-1024*n)>n*32:
                raise ValueError(f"{tag} unexpected prompt length, check the engine log")
            row["prefill_s"]=float(prompt[2])
            signature=tuple(row[k] for k in ("prompt","tokens","text_sha256","tool_sha256"))
            if ref is None:
                ref=signature
            row["matched"]=int(signature==ref)
            rows.append(row)
            cache.export(folder,"history",rows,list(rows[0]))
            tell(f"{tag} prompt {row['prompt']}, {row['tok_s']} tok/s, "
                 f"matches control {row['matched']}, fallback {row['chain_fallback']}. {row['chain_ineligible']}")
            if not row["matched"] or row["tokens"]!=64:
                raise ValueError(f"{tag} incomplete or different output, see history.csv")
    tell("COMPLETE. See history.csv for actual lengths, speed and mirror coverage.")


if __name__=="__main__":
    try:
        raise SystemExit(history(sys.argv[1:]) if "--history" in sys.argv else bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
