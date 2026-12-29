"""Kimi K3.1 r35. Compare r34 tile16, eight complete layers, exact tile
kernels and deterministic DSpark cost curves. Use --ordinary-pages to
compare without large pages. COPY-R35.cmd fills missing extension files."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
from bench_kimi_k31_r28 import fields
import bench_kimi_k31_r31 as cache
import bench_kimi_k31_r34 as prev
from k35_tiles import EXTRA, ROOT, TILE16_ROOT, SUBDIR, LAYERS, pack, verify_index

VERSION="r35"
PagesUnavailable=prev.PagesUnavailable
finish=cache.finish
FOCUS=("focus_calls","focus_tiled","focus_rows","focus_waves","focus_cpu_s",
       "focus_pct","focus_us_call","focus_ms_tok","step_ms","tokens_step","extension_records")
COLUMNS=prev.COLUMNS+FOCUS+("steps","proposed","kept","disk_decode_route","disk_decode_wait_s",
                             "K3_TILE_KERNEL","K3_DRAFT_CURVE","K3_TILE_EXTRA")


def profile(extra=False,kernel=0,curve=0):
    return dict(prev.profile(tile=True),K3_TILE_ROOT=TILE16_ROOT,K3_TILE_EXTRA=ROOT if extra else "",
                K3_TILE_KERNEL=str(kernel),K3_DRAFT_CURVE=str(curve))


PROFILES={"stock":profile(), "layers8":profile(True),
          "curve":profile(curve=1), "curve8":profile(True,curve=1),
          "bias8":profile(True,1,1), "single8":profile(True,2,1),
          "wide8":profile(True,0,2), "wide":profile(curve=2),
          "auto8":profile(True,2,0),
          "bias":profile(False,1,0), "single":profile(False,2,0)}
DEFAULT_PROFILES=["stock","layers8","auto8","curve","curve8","bias8","single8","wide8"]


def configure(args,chosen):
    cache.configure(args,chosen)
    if getattr(args,"ordinary",False):
        for cfg in chosen.values():
            cfg.update(K3_LARGE_PAGES_GB="0",K3_EARLY_PAGES="0")


def options(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    args=cache.options([s for s in argv if s!="--ordinary-pages"],suite=sys.modules[__name__])
    args.ordinary="--ordinary-pages" in argv
    if args.resume:
        plan=json.loads((args.resume/"plan.json").read_text(encoding="utf-8"))
        args.ordinary |= all(p["K3_LARGE_PAGES_GB"]=="0" for p in plan["profiles"].values())
    return args


def check_build(exe,dll):
    prev.check_build(exe,dll)
    if any(s not in exe for s in (b"K3_TILE_EXTRA",b"K3_TILE_KERNEL",b"[K35-LAYERS]",b"[K35-DRAFT]")):
        raise ValueError("Use the r35 host executable")


def check_tiles(args,chosen):
    models=[Path(p) for p in (args.model,*args.mirrors.split(";"))]
    extra=any(p["K3_TILE_EXTRA"] for p in chosen.values())
    verifier=args.exe.with_name("test_k31_decode.exe")
    if not verifier.is_file() or b"replay35" not in verifier.read_bytes():
        raise ValueError("Use the matching r35 test_k31_decode.exe")
    for model in models:
        try:
            if extra:
                verify_index(model,ROOT)
            else:
                pack.validate(model/pack.SUBDIR,TILE16_ROOT)
        except OSError as err:
            raise ValueError(f"Missing files at {model}. Check r34 and run COPY-R35.cmd") from err
    if args.verify_only or args.dry_run:
        return
    print("Preflight reads both layouts before timing. This may take several minutes.",flush=True)
    bench.check_idle(args.exe)
    groups=[(pack.SUBDIR,TILE16_ROOT)]+([(SUBDIR,ROOT)] if extra else [])
    for subdir,root in groups:
        print("Restoring and comparing",subdir,"against original tensors",flush=True)
        pack.verify_source(models[-1]/subdir,args.model,root,verifier)
        print("Reading SHA256 on all four drives",subdir,flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(pack.validate,m/subdir,root,True) for m in models]
            for m,job in zip(models,jobs):
                print(m,job.result(),"records verified",flush=True)


def layer_stats(log,cfg,result):
    def records(key):
        return [fields(x) for x in re.findall(rf"\[K35-{key}\] ([^\r\n]+)",log)]
    layers,idx,curve=records("LAYERS"),records("INDEX"),records("DRAFT")
    extra=bool(cfg["K3_TILE_EXTRA"])
    policy=cfg["K3_DRAFT_CURVE"]
    if (len(layers)!=1 or len(idx)!=int(extra) or
            curve!=([{"curve":policy}] if policy!="0" else [])):
        raise ValueError("Missing or repeated r35 diagnostics")
    if extra and (idx[0]["root"]!=cfg["K3_TILE_EXTRA"] or idx[0]["staged"]!="0" or
                  int(idx[0]["records"])!=EXTRA):
        raise ValueError("Staged or different r35 records")
    expected=82432 if cfg.get("K3_TILE_FULL") else 4096
    if len(re.findall(rf"\[K34-INDEX\] root=\w+ records={expected} staged=0\b",log))!=1:
        raise ValueError("Wrong baseline size or staged tiles")
    a=layers[0]
    fast=re.findall(r"\[K37-TILE\] fast=(\d+)\b",log)
    requested=cfg.get("K3_TILE_FAST","0")
    if fast!=([requested] if requested!="0" else []):
        raise ValueError("Missing or different r37 tile mode")
    masks=re.findall(r"\[K36-TILE\] mask=(\d+)\b",log)
    if cfg["K3_TILE_KERNEL"]=="3":
        if (len(masks)!=1 or masks[0]!=cfg.get("K3_TILE_MASK") or int(masks[0])>255):
            raise ValueError("Missing or different r36 tile mask")
    elif masks or "K3_TILE_MASK" in cfg:
        raise ValueError("Unexpected r36 tile mask")
    io=re.findall(r"\[K36-IO\] drive=(\d+) unbuffered=1 accepted=([01]) flags=(\d+) status=(\d+) error=(\d+)",log)
    if cfg.get("K3_TILE_BYPASS")=="1":
        if ([x[0] for x in io]!=list("012" if cfg.get("K36_EFC")=="1" else "0123") or
                any(int(ok)!=int(status==error=="0") for _,ok,_,status,error in io)):
            raise ValueError("Missing or invalid Windows BypassIO results")
        # A handle can be accepted with volume bypass paused (e.g. dynamic
        # volumes). Keep request status separate from storage support.
        result["bypass_drives"]="".join(x[1] for x in io)
        result["bypass_flags"]="/".join(x[2] for x in io)
        result["bypass_storage"]="".join(
            "1" if ok=="1" and (int(flags)&15)==8 else "0" for _,ok,flags,_,_ in io)
    elif io:
        raise ValueError("Unexpected Windows BypassIO")
    calls,tiled,rows,waves=(int(a[k]) for k in ("calls","tiled","rows","waves"))
    seconds=float(a["cpu_s"])
    if (int(a["extra"])!=extra or a["kernel"]!=cfg["K3_TILE_KERNEL"] or
            not 0<=tiled<=calls<=int(result["decode_experts"]) or not 0<waves<=calls or
            not math.isfinite(seconds) or seconds<=0 or
            rows!=len(LAYERS)*16*(result["steps"]+result["proposed"]) or
            not calls<=rows<=8*calls or (extra and not tiled) or (cfg.get("K3_TILE_FULL") and tiled!=calls)):
        raise ValueError("Invalid r35 layer totals or wrong kernel")
    return dict(focus_calls=calls,focus_tiled=tiled,focus_rows=rows,focus_waves=waves,
                focus_cpu_s=seconds,focus_pct=round(100*tiled/calls,4),
                focus_us_call=round(1e6*seconds/calls,4),focus_ms_tok=round(1000*seconds/result["tokens"],4),
                step_ms=round(result["decode_s"]*1000/result["steps"],4),
                tokens_step=round(result["tokens"]/result["steps"],5),extension_records=EXTRA if extra else 0)


def check_routes(row,earlier):
    for ref in earlier:
        if (ref["task"]==row["task"] and ref["K3_DRAFT_CURVE"]==row["K3_DRAFT_CURVE"]
                and any(ref[k]!=row[k] for k in ("disk_prefill_route","disk_decode_route",
                        "steps","kept","proposed","focus_calls","focus_rows"))):
            raise bench.QualityError(f"Different DSpark blocks or expert routes vs {ref['tag']}")


def layer_report(folder,rows):
    cache.export(folder,"focus",rows,("tag","rep","task","profile","decode_s","tok_s",
                 "decode_wall_s","layout_pct")+COLUMNS[len(prev.COLUMNS):])
    lines=["","Eight layers, CPU time excludes waits. Compare like curves and identical route hashes.",
           "Profile  % tiled   us/visit   ms/token  tokens/step  ms/step  route"]
    for r in rows:
        lines.append(f"{r['tag']}  {r['focus_pct']:.2f}  {r['focus_us_call']:.2f}  "
                     f"{r['focus_ms_tok']:.2f}  {r['tokens_step']:.3f}  {r['step_ms']:.2f}  "
                     f"{r['disk_decode_route']}")
    refs={(r["task"],r["rep"]):r for r in rows if r["profile"]=="curve"}
    for r in rows:
        ref=refs.get((r["task"],r["rep"]))
        if ref and r["K3_DRAFT_CURVE"]=="1" and r is not ref:
            check_routes(r,[ref])
            lines.append(f"{r['tag']} vs curve, same routes. Eight-layer CPU throughput "
                         f"{ref['focus_cpu_s']/r['focus_cpu_s']-1:+.2%}, "
                         f"decode {ref['decode_s']/r['decode_s']-1:+.2%}")
    return lines


def paired_note(rows,name):
    text=prev.paired_note(rows,name)
    for profile in ("stock",name):
        cpp=[r for r in rows if r["profile"]==profile and r["task"]=="cpp"]
        def total(k):
            return sum(r[k] for r in cpp)
        text+=(f"{profile} C++  {total('tokens')/total('steps'):.3f} tokens/step  "
               f"{1000*total('decode_s')/total('steps'):.2f} ms/step  "
               f"{100*total('focus_tiled')/total('focus_calls'):.2f}% on selected layers  "
               f"{1e6*total('focus_cpu_s')/total('focus_calls'):.2f} us/visit\n")
    return text


def main(argv=None):
    args=options(argv)
    try:
        return bench.main(args)
    except PagesUnavailable as err:
        if args.ordinary or args.resume:
            raise ValueError(f"{err}. Start a new session with --ordinary-pages") from err
        print(f"{err}. Starting a separate comparison on ordinary pages.",flush=True)
        args.ordinary=True
        return bench.main(args)


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
        raise SystemExit(f"ERROR: {err}")
