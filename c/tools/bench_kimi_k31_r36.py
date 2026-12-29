"""Resumable r36 full-bank measurements. Run from an isolated Windows package.

A profile is NAME:TOP:KERNEL:BLOCK[:efc][:bpio]. KERNEL is 'bias', 'tile' or a decimal
row mask (0..255). Use --baseline-exe for a separate, unchanged r35 host.
The profile called 'r35' always uses the original settings.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import k34_full as full
import bench_kimi_k31_r27 as b
from bench_kimi_k31_r31 import export

COLUMNS = """tag task profile rep prompt tokens eos K3_PREFETCH K3_PREFETCH_TOP K3_TILE_KERNEL K3_TILE_MASK
K3_WAVE_ROWS bypass_drives bypass_flags bypass_storage startup_s prefill_s decode_s tok_s wall_s steps kept proposed decode_experts
decode_weight_gb decode_wall_s decode_weight_gbs decode_idle_pct decode_l3a_pct
decode_live decode_lp_gib decode_end_free_gib prefill_alloc_ms read_gb_tok unused_gb
used unused issued disk_decode_wait_s disk_decode_route disk_prefill_route shared_layers
overlap_calls chain_layers chain_fallback layout_native layout_tiled output_sha256 logits_sha256""".split()
CONTROL = "r35:8:bias:128"


def settings(spec):
    layout = spec.removesuffix(":bpio")
    name,top,kernel,block = layout.removesuffix(":efc").split(":")
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,36}",name) or
            not top.isascii() or not top.isdigit() or not 0<=int(top)<=16 or
            block not in ("32","64","128","256")):
        raise ValueError(f"Invalid test profile {spec}")
    if name=="r35" and spec!=CONTROL:
        raise ValueError("Use "+CONTROL+" for r35")
    opts = dict(K3_PREFETCH_TOP=str(int(top)),K3_WAVE_ROWS=str(int(block)))
    if int(top)==0:
        opts.update(K3_PREFETCH="0",K3_PREFETCH_ADAPT="0",K3_PREFETCH_TOP="8")
    if spec.endswith(":bpio"):
        opts["K3_TILE_BYPASS"]="1"
    if layout.endswith(":efc"):
        full.three_drives(opts)
    if kernel in ("bias","tile"):
        opts["K3_TILE_KERNEL"] = "1" if kernel=="bias" else "0"
    elif kernel.isascii() and kernel.isdecimal() and 0<=int(kernel)<=255:
        opts.update(K3_TILE_KERNEL="3",K3_TILE_MASK=str(int(kernel)))
    else:
        raise ValueError("Use bias, tile or a decimal kernel mask 0..255")
    return name,opts


def jobs(names, phase, repeat):
    limits = {"screen":{"cpp":320},"smoke":{"cpp":32,"py":32},
              "speed":{"cpp":2048,"py":1536},
              "quality":{"cpp":2048,"py":1536,"context":64}}[phase]
    for rep in range(1,repeat+1):
        for i,(task,n) in enumerate(limits.items()):
            for name in (names if (rep+i)%2 else names[::-1]):
                tag = f"{phase}-{rep}-{task}-{name}"
                yield tag,rep,task,n,name


def verify(row, earlier):
    if (row["layout_native"] or row["layout_tiled"]!=int(row["decode_experts"]) or
            int(row["chain_layers"])!=48 or int(row["chain_fallback"]) or
            int(row["decode_live"])!=910 or int(row["shared_layers"])<=0 or
            row["overlap_calls"]!=row["shared_layers"]*row["steps"]):
        raise ValueError("Unexpected layout, page pool or CUDA placement in "+row["tag"])
    if row["K3_PREFETCH"]=="0" and (row["used"] or row["issued"] or row["unused"]):
        raise ValueError("Unexpected prefetch activity in "+row["tag"])
    for prev in earlier:
        if any(row[k]!=prev[k] for k in ("disk_prefill_route","disk_decode_route","steps",
                                         "proposed","kept","decode_experts","output_sha256","logits_sha256")):
            raise b.QualityError("Different output, draft blocks or routes in "+row["tag"])


def report(rows):
    for name in dict.fromkeys(r["profile"] for r in rows):
        for task in ("cpp","py","both"):
            group = [r for r in rows if r["profile"]==name and r["task"] in ("cpp","py")
                     and (task=="both" or r["task"]==task)]
            if not group or (task=="both" and len({r["task"] for r in group})!=2):
                continue
            def total(key):
                return sum(float(r[key]) for r in group)
            n = int(total("tokens"))
            yield (f"{name} {task}  runs {len(group)}  tokens {n}  "
                   f"decode {total('decode_s'):.3f}s  {n/total('decode_s'):.5f} tok/s  "
                   f"prefill+decode {total('prefill_s')+total('decode_s'):.3f}s  "
                   f"CPU {total('decode_wall_s')*1000/n:.2f} ms/tok  "
                   f"SSD wait {total('disk_decode_wait_s')*1000/n:.3f} ms/tok  "
                   f"reads {sum(r['read_gb_tok']*r['tokens'] for r in group)/n:.3f} GB/tok")


def main(suite=None):
    parser = argparse.ArgumentParser(description=suite.__doc__ if suite else __doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--phase",choices=["screen","smoke","speed","quality"],default="screen")
    parser.add_argument("--profiles",nargs="+",default=suite.DEFAULT if suite else [CONTROL,"r36:2:239:128:efc"])
    parser.add_argument("--exe",type=Path,default=b.ENGINE/"kimi_k3.exe")
    parser.add_argument("--baseline-exe",type=Path)
    parser.add_argument("--repeat",type=int,default=1)
    parser.add_argument("--dense-gb",type=float,choices=(17.3697,20.0),
                        help="17.3697 reproduces the matched 48 shared layer control")
    parser.add_argument("--model",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    parser.add_argument("--mirrors",default=b.MIRRORS)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    opt = parser.parse_args()
    folder = opt.folder.resolve()
    checks = opt.phase in ("quality","smoke")
    profile = suite.settings if suite else settings
    profiles = dict(profile(spec) for spec in opt.profiles)
    if len(set(name.casefold() for name in profiles))!=len(opt.profiles) or not 1<=opt.repeat<=10:
        parser.error("Use distinct names and 1..10 repeats")
    schedule = list(jobs(list(profiles),opt.phase,opt.repeat))
    runs = {}
    plan = dict(jobs=[list(job) for job in schedule],model=str(opt.model.resolve()),
                profiles={},hashes={},prompts={t:hashlib.sha256(b.prompt_bytes(t)).hexdigest()
                for _,_,t,_,_ in schedule})
    for name,opts in profiles.items():
        exe = opt.baseline_exe if name==("r361" if suite else "r35") and opt.baseline_exe else opt.exe
        args,cfg,hashes = full.configuration(exe.resolve(),"bias8",checks,cap=opt.dense_gb,
                                            model=opt.model,mirrors=opt.mirrors,
                                            drives=3 if "K36_EFC" in opts else 4)
        for flag in ("K3_TILE_MASK","K3_TILE_BYPASS"):
            if flag in opts and flag.encode() not in args.exe.read_bytes():
                raise ValueError("Use the r36 engine for "+flag)
        if suite and name!="r361" and b"K3_TILE_FAST" not in args.exe.read_bytes():
            raise ValueError("Use the r37 engine")
        if suite and "K3_VRAM_EXTRA_MB" in opts and (opt.dense_gb==17.3697 or
                b"K3_VRAM_EXTRA_MB" not in args.exe.read_bytes()):
            raise ValueError("Extra VRAM requires the r37 engine and 20 GiB dense limit")
        if suite and int(opts.get("K3_TILE_FAST","0"))>=16 and b"[K37-PAIR]" not in args.exe.read_bytes():
            raise ValueError("Use the r37 engine with the S=1/2 kernels")
        cfg.update(opts)
        plan["profiles"][name] = cfg
        plan["hashes"][name] = hashes
        runs[name] = args,cfg
    if len({(h["coli_cuda.dll"],h["coli_cuda_k3.dll"]) for h in plan["hashes"].values()})!=1:
        raise ValueError("Use identical CUDA libraries")
    if opt.dry_run:
        print("Verified",len(schedule),"jobs. Active banks per profile",
              {key:3 if "K36_EFC" in opts else 4 for key,opts in profiles.items()})
        return
    if not opt.verify_only:
        folder.mkdir(parents=True,exist_ok=True)
    manifest = folder/"plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))!=plan:
            raise ValueError("Settings, binaries or prompts changed. Use a new folder.")
    elif opt.verify_only:
        raise ValueError("Missing plan")
    else:
        with manifest.open("x",encoding="utf-8") as f:
            json.dump(plan,f,indent=2)

    def log(msg):
        line=f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line,flush=True)
        if not opt.verify_only:
            with (folder/"progress.log").open("a",encoding="utf-8") as f:
                print(line,file=f)

    rows = []
    for job in schedule:
        tag,rep,task,n,name = job
        args,cfg = runs[name]
        if task=="context":
            cfg = dict(cfg,K3_KV_MIN="4096",K3_KV_GEN="1")
        earlier = [r for r in rows if r["task"]==task]
        row = b.saved_result(folder,job,cfg,checks,earlier)
        if row is None:
            if opt.verify_only:
                raise ValueError("Pending "+tag)
            if any(b.digest(args.exe.with_name(k))!=v for k,v in plan["hashes"][name].items()):
                raise ValueError("Engine or CUDA library changed during the session")
            row,dump = b.execute(args,folder,job,cfg,log)
            b.validate(row,task,n,earlier)
            verify(row,earlier)
            tmp = folder/(tag+".partial")
            tmp.write_text(json.dumps(row,indent=2),encoding="utf-8")
            tmp.replace(folder/(tag+".json"))
            row = b.saved_result(folder,job,cfg,checks,earlier)
        verify(row,earlier)
        if opt.dense_gb==17.3697 and row["shared_layers"]!=48:
            raise ValueError("Expected 48 shared layers at the matched cap")
        if checks:
            dump = (folder/row["engine_log"]).with_suffix(".f32")
            if (dump.stat().st_size!=655360*(row["prompt"]+row["tokens"]-row["eos"]) or
                    b.digest(dump)!=row["logits_sha256"]):
                raise ValueError("FP32 verification failed for "+tag)
        if suite:
            suite.check_run(folder,row)
        rows.append(row)
        if not opt.verify_only:
            export(folder,"results",rows,suite.COLUMNS if suite else COLUMNS)
        log(f"OK {tag} {row['tok_s']} tok/s CPU {row['cpu_experts_ms']} ms/tok "
            f"reads {row['read_gb_tok']} GB/tok shared {row['shared_layers']} "
            +("text and FP32" if checks else "text"))
    summary = "\n".join(report(rows))
    if suite:
        summary += "\n" + suite.comparison(rows,checks)
    if not opt.verify_only:
        (folder/"summary.log").write_text(opt.phase+"\n"+summary+"\n",encoding="utf-8")
    log(summary)
    log("COMPLETE")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,KeyError) as error:
        sys.exit(f"ERROR: {error}")
