"""Kimi K3.1 Pro r34. Compare original and tiled MXFP4 with r33 chain48.
Use --profiles stock nativeK without the optional four tile copies.
Use --ordinary-pages for a separate comparison without Large Pages."""
import json
from pathlib import Path
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
from bench_kimi_k31_r28 import fields
import bench_kimi_k31_r31 as cache
import bench_kimi_k31_r33 as chain
import k34_pack as pack

VERSION="r34"
finish=cache.finish
paired_note=chain.paired_note
KEYS=("native","tiled","one","two","many","checked")
LAYOUT=tuple("layout_"+k for k in KEYS)+("layout_pct",)
COLUMNS=chain.COLUMNS+LAYOUT


class PagesUnavailable(ValueError):
    pass


def profile(mx="I",tile=False):
    return dict(chain.profile(48),K3_MX_KERNEL=mx,K3_TILE_STATS="1",
                K3_EARLY_PAGES="1",K3_TILE_ROOT="pending" if tile else "")


PROFILES={"stock":profile(),"nativeK":profile("K"),
          "tile16":profile(tile=True),"tile16K":profile("K",True),
          "nativeJ":profile("J")}
DEFAULT_PROFILES=["stock","nativeK","tile16","tile16K"]


def configure(args,chosen):
    cache.configure(args,chosen)
    for cfg in chosen.values():
        if getattr(args,"ordinary",False):
            cfg.update(K3_LARGE_PAGES_GB="0",K3_EARLY_PAGES="0")
        if cfg["K3_TILE_ROOT"]:
            cfg["K3_TILE_ROOT"]=args.tile_root


def options(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    ordinary="--ordinary-pages" in argv
    args=cache.options([x for x in argv if x!="--ordinary-pages"],suite=sys.modules[__name__])
    if args.resume:
        saved=json.loads((args.resume/"plan.json").read_text(encoding="utf-8"))
        ordinary=ordinary or all(c["K3_LARGE_PAGES_GB"]=="0" for c in saved["profiles"].values())
    args.ordinary=ordinary
    args.tile_root=""
    if any(PROFILES[n]["K3_TILE_ROOT"] for n in args.profiles):
        source=Path(args.mirrors.split(";")[-1])/pack.SUBDIR/pack.INDEX
        args.tile_root=pack.digest(source).hex()
    return args


def check_build(exe,dll):
    chain.check_build(exe,dll)
    if any(s not in exe for s in (b"K3_TILE_ROOT",b"[K34-LAYOUT]",b"K3_EARLY_PAGES")):
        raise ValueError("Use the r34 Windows executable")


def check_tiles(args,chosen):
    if not any(cfg["K3_TILE_ROOT"] for cfg in chosen.values()):
        return
    if not (args.verify_only or args.dry_run):
        bench.check_idle(args.exe)
    verifier=args.exe.with_name("test_k31_decode.exe")
    if not verifier.is_file() or b"verify16" not in verifier.read_bytes():
        raise ValueError("Use test_k31_decode.exe from the same r34 package")
    paths=[Path(p)/pack.SUBDIR for p in (args.model,*args.mirrors.split(";"))]
    for folder in paths:
        try:
            pack.validate(folder,args.tile_root)
        except OSError as exc:
            raise ValueError(f"Copy r34-tile16 to {folder.parent} first, or use --profiles stock nativeK") from exc
    if not (args.verify_only or args.dry_run):
        print("Comparing all unpacked records with the original checkpoint.",flush=True)
        pack.verify_source(paths[-1],args.model,args.tile_root,verifier)
        for folder in paths:
            print("Verifying SHA256 before timing",folder,flush=True)
            pack.validate(folder,args.tile_root,full=True)


def layout_stats(log,cfg,result):
    records=re.findall(r"\[K34-LAYOUT\] ([^\r\n]+)",log)
    index=re.findall(r"\[K34-INDEX\] ([^\r\n]+)",log)
    root=cfg.get("K3_TILE_FULL") or cfg["K3_TILE_ROOT"]
    if (len(records)!=1 or len(index)!=int(bool(root)) or
            log.count("[K34-PAGES]")!=int(cfg["K3_EARLY_PAGES"])):
        raise ValueError("Missing or repeated r34 layout, page or index diagnostics")
    data=fields(records[0])
    counts={k:int(data[k]) for k in KEYS}
    total=counts["native"]+counts["tiled"]
    if (min(counts.values())<0 or not total or total!=int(result["decode_experts"]) or
            counts["one"]!=result["expert_rows_1"] or counts["two"]!=result["expert_rows_2"] or
            counts["many"]!=sum(result[f"expert_rows_{n}"] for n in range(3,9)) or
            total!=counts["one"]+counts["two"]+counts["many"]):
        raise ValueError("Inconsistent r34 expert coverage")
    if root:
        head=fields(index[0])
        if cfg.get("K3_TILE_FULL") and (head["records"]!="82432" or counts["native"]):
            raise ValueError("Incomplete full bank or native expert reads")
        if (head["root"]!=root or head["staged"]!="0" or not counts["tiled"] or
                not 0<counts["checked"]<=int(head["records"])+result.get("extension_records",0)):
            raise ValueError("Missing, staged or different tile records")
    elif counts["tiled"] or counts["checked"]:
        raise ValueError("Unexpected tiles in native control")
    return dict({"layout_"+k:v for k,v in counts.items()},layout_pct=round(100*counts["tiled"]/total,4))


def layout_report(folder,rows):
    cache.export(folder,"layout",rows,("tag","rep","task","profile","decode_s","tok_s","wait_ms",
                 "decode_weight_gbs","K3_MX_KERNEL","K3_EARLY_PAGES","K3_LARGE_PAGES_GB")+LAYOUT)
    return ["","Tile coverage (visits, including RAM hits). See layout.csv.",
            *[f"{r['tag']}  {r['layout_pct']:.2f}%  {r['layout_checked']} unique records checked" for r in rows]]


def main(argv=None):
    args=options(argv)
    try:
        return bench.main(args)
    except PagesUnavailable as err:
        if args.ordinary or args.resume:
            raise ValueError(f"{err}. Start a new session with --ordinary-pages") from err
        print(f"{err}. Starting a separate session on ordinary pages for every profile.",flush=True)
        args.ordinary=True
        return bench.main(args)


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
