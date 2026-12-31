"""Time exact tile16 paths using the same weighted K31U1 groups as r36."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import k36_replay as old


def run(args):
    phase = "calibrate" if args.sweep else "mixed"
    payload, meta = old.work(args.bench, args.bank, phase, args.samples)
    modes = [(0,-3,128)] + [(f,args.mask,args.block) for f in args.fast]
    command="replay37"
    if getattr(args,"compact",False):
        command="replay38"
        modes=[(0,-3,128)]+[(5,args.mask,args.block)]*4
    head = [f"{len(modes)} {args.repeats} {int(args.sweep)}"]
    head.extend(f"{f} {m} {br}" for f,m,br in modes)
    payload = ("\n".join(head)+"\n").encode("ascii") + payload
    print(len(meta), "groups, stdin SHA256", hashlib.sha256(payload).hexdigest(), flush=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("K3_","OMP_","COLI_"))}
    env.update(OMP_NUM_THREADS="16",K3_CPU_PIN="1",K3_IO_SEPARATE="1",
               K3_CPU_STATS="0",COLI_NO_OMP_TUNE="1")
    old.full.b.check_idle(Path("kimi_k3.exe"))
    args.output.mkdir(parents=True,exist_ok=False)
    raw = args.output/"times.raw"
    with raw.open("xb") as f:
        subprocess.run([args.exe,command,args.bank/old.pack.DATA],
                       env=env,input=payload,stdout=f,check=True)
    with raw.open(newline="") as f:
        rows = list(csv.DictReader(f))
    batches = range(1,9) if args.sweep else [0]
    labels=["native","r37","uniform4","mixed","mixed_bias"] if command=="replay38" else modes
    metrics = old.summarize(rows,labels,len(meta),args.repeats,batches)
    with (args.output/"times.csv").open("x",encoding="utf-8",newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["task","step","layer","fast","mask","block",*rows[0]])
        for r in rows:
            writer.writerow([*meta[int(r["wave"])],*modes[int(r["variant"])],*r.values()])
    lines = []
    for batch in batches:
        control = metrics[batch,"r37" if command=="replay38" else (0,args.mask,args.block)]
        for mode in labels:
            ms = metrics[batch,mode]
            lines.append(f"batch={batch} fast/mask/block={mode}  {ms:.3f} ms  vs control {control/ms-1:+.2%}")
    lines.append(f"PASS {len(rows)} timed comparisons against native I")
    (args.output/"summary.log").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(*lines,sep="\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench",type=Path,help="r35 full-bank trace directory")
    p.add_argument("output",type=Path)
    p.add_argument("--exe",type=Path,default=old.full.b.ENGINE/"test_k31_decode.exe")
    p.add_argument("--bank",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro")/old.full.FOLDER)
    p.add_argument("--compact",action="store_true",help="r38: native I, r37, uniform 4-bit, mixed 2/4, mixed with cached bias")
    p.add_argument("--samples",type=int,default=24,help="Groups per coding task")
    p.add_argument("--sweep",action="store_true",help="Replace counts with 1..8 on separate groups")
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--block",type=int,choices=(32,64,128,256),default=128)
    p.add_argument("--mask",type=int,default=239)
    p.add_argument("--fast",nargs="+",type=int,default=[0,1,3,5,7,11,15,21])
    a = p.parse_args()
    if (not 0<=a.mask<=255 or not 1<=a.repeats<=50 or not 1<len(a.fast)<=15 or
            len(set(a.fast))!=len(a.fast) or 0 not in a.fast or any(i<0 or i>31 for i in a.fast)):
        p.error("Use a mask in 0..255, 1..50 repeats and distinct modes in 0..31 including 0")
    run(a)
