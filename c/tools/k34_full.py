"""Build, verify and benchmark the 82,432-record Kimi K3.1 Pro bank.

This helper never deletes a checkpoint. Preserve the 188 native shards on
the last volume for the dense weights, metadata and source comparison.
"""
import argparse
from datetime import datetime
import json
import sys
from pathlib import Path
import k34_pack as pack
import bench_kimi_k31_r27 as b
import bench_kimi_k31_r34 as r34

FOLDER = "r35-full-tile16"
COUNT = 82432
ROOT = "69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7"
HAS_BIAS = (Path(__file__).parent/"bench_kimi_k31_r35.py").is_file()


def check_dirs(paths, full=False):
    if len(paths)!=4 or len(set(p.drive.upper() for p in paths))!=4:
        raise ValueError("Four distinct drives required")
    if len(list(paths[-1].glob("*.safetensors")))!=188:
        raise ValueError("Missing original shards on the last drive")
    for p in paths:
        if pack.validate(p/FOLDER,ROOT,full)!=COUNT:
            raise ValueError("Incomplete expert index")


def configuration(engine, mode, quality=False, cap=None, model=None, mirrors=None):
    name="stock"
    if mode=="r34":
        suite=r34
    elif mode=="bias8" and HAS_BIAS:
        import bench_kimi_k31_r35 as suite
    else:
        raise ValueError("Unknown version")
    opts=["--exe",str(engine),"--profiles",name,"--tasks","cpp"]
    if model: opts+=["--model",str(model)]
    if mirrors: opts+=["--mirrors",mirrors]
    if quality: opts+=["--check-logits"]
    args=suite.options(opts)
    args.full_tiles=True
    cfg=b.profiles(args)[name]
    cfg.update(K3_TILE_ROOT="",K3_TILE_FULL=ROOT)
    if mode=="bias8":
        cfg.update(K3_TILE_EXTRA="",K3_TILE_KERNEL="1",K3_DRAFT_CURVE="1")
    if cap is not None:
        cfg["K3_CUDA_DENSE_GB"]=str(cap)
    hashes=b.preflight(args)
    if (b"K3_TILE_FULL" not in args.exe.read_bytes() or
            b"k3cu_moe_tile16" not in args.exe.with_name("coli_cuda_k3.dll").read_bytes()):
        raise ValueError("Use the full-bank executable and its CUDA DLL")
    return args,cfg,hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pack","verify","cpp","py"))
    parser.add_argument("--model",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    parser.add_argument("--mirrors",default=b.MIRRORS)
    parser.add_argument("--exe",type=Path,default=b.ENGINE/"kimi_k3.exe")
    parser.add_argument("--mode",choices=("r34","bias8") if HAS_BIAS else ("r34",),
                        default="bias8" if HAS_BIAS else "r34")
    parser.add_argument("--limit",type=int,choices=(32,320,1536,2048))
    parser.add_argument("--dense-gb",type=float,choices=(17.3697,20.0),help="17.3697 for the matched 48-layer test")
    parser.add_argument("--dry-run",action="store_true",help="Validate files and settings only")
    parser.add_argument("--check-logits",action="store_true")
    args=parser.parse_args()
    paths=[args.model.resolve()]+[Path(p).resolve() for p in args.mirrors.split(";")]
    if len(paths)!=4: raise ValueError("Expected three mirror paths")
    if args.dry_run and args.action in ("pack","verify"):
        parser.error("--dry-run applies to cpp and py only")
    folder=paths[-1]/FOLDER
    verifier=args.exe.with_name("test_k31_decode.exe")
    if args.action=="pack":
        if not verifier.is_file():
            raise ValueError(f"Missing verifier {verifier}")
        pack.build(paths[-1],folder,verifier,[],COUNT)
        pack.validate(folder,ROOT)
        pack.verify_source(folder,paths[-1],ROOT,verifier)
        print("Verified against original tensors. Copy hot.bin and hot.idx to the other three drives.")
    elif args.action=="verify":
        check_dirs(paths,True)
        pack.verify_source(folder,paths[-1],ROOT,verifier)
        print("All four payloads verified and all experts restored against the checkpoint.")
    else:
        task=args.action
        limit=args.limit or (320 if task=="cpp" else 1536)
        if limit not in ((32,320,2048) if task=="cpp" else (32,1536)):
            parser.error("Use 32/320/2048 on C++ or 32/1536 on Python")
        a,c,h=configuration(args.exe,args.mode,args.check_logits,cap=args.dense_gb,
                            model=args.model,mirrors=args.mirrors)
        if args.dry_run:
            print(f"Verified files for {args.mode} {task} limit {limit}, 4 mirrors, {COUNT} experts per mirror")
            return
        out=b.ENGINE/"bench-full"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out.mkdir(parents=True)
        print(out,flush=True)
        def log(msg):
            print(msg,flush=True)
            with (out/"progress.log").open("a",encoding="utf-8") as f:print(msg,file=f)
        job=("full-"+args.mode,1,task,limit,args.mode)
        (out/"plan.json").write_text(json.dumps(dict(profile=c,hashes=h,job=job),indent=2),encoding="utf-8")
        row,_=b.execute(a,out,job,c,log)
        b.validate(row,task,limit,[])
        (out/(job[0]+".json")).write_text(json.dumps(row,indent=2),encoding="utf-8")
        log(f"Verified {row['tokens']} output tokens, {row['tok_s']} tok/s, tiled {row['layout_pct']}%")
        if args.check_logits: log("FP32 SHA256 "+row["logits_sha256"])


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError) as err:
        sys.exit(f"ERROR: {err}")
