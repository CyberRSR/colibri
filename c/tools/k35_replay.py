"""Replay selected expert unions from two saved full verification traces."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

from k35_tiles import LAYERS, ROOT, SOURCE, SUBDIR, verify_index, pack

MODES = ("nativeI", "r34", "layers8", "bias", "singles")


def prepare(bench, model, samples):
    verify_index(model, ROOT)
    table = {}
    for bank, subdir in enumerate((pack.SUBDIR, SUBDIR)):
        data = (model/subdir/pack.INDEX).read_bytes()
        for i, (l,e,orig,crc,offset) in enumerate(pack.ENTRY.iter_unpack(data[16:-32])):
            table[l,e] = bank,i,offset%4096,crc,orig
    work,meta = [],[]
    for task in ("cpp","py"):
        row = json.loads((bench/f"verify-{task}-tile16.json").read_text(encoding="utf-8"))
        path = (bench/row["engine_log"]).with_suffix(".routes")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["trace_sha256"]:
            raise ValueError(f"Trace changed at {path}")
        steps = row["steps"]
        if not 1<=samples<=steps:
            raise ValueError("Invalid sample count")
        selected = {((2*j+1)*steps)//(2*samples) for j in range(samples)}
        step = -1
        with path.open(encoding="ascii") as f:
            for line in f:
                if line.startswith("B "):
                    step+=1
                if step not in selected or not line.startswith("L "):
                    continue
                fields=line.split()
                l=int(fields[1])
                if l not in LAYERS:
                    continue
                pairs=fields[5:]
                meta.append((task,step,l))
                work.append(str(len(pairs)))
                for pair in pairs:
                    eid,bits=pair.split(":")
                    bank,i,pad,crc,orig=table[l,int(eid)]
                    work.append(f"{bank} {i} {int(bits,16).bit_count()} {pad} {crc:x} {orig:x}")
        if step+1!=steps or line.strip()!=f"END {steps}":
            raise ValueError("Broken trace")
    if len(set(meta))!=len(meta) or len(meta)!=2*len(LAYERS)*samples:
        raise ValueError("Missing or repeated layers")
    return ("\n".join(work)+"\n").encode("ascii"),meta


def report(rows, meta):
    if (len(rows)!=25*len(meta) or
        {(int(r["wave"]),int(r["variant"]),int(r["repeat"])) for r in rows}!=
        {(i,v,k) for i in range(len(meta)) for v in range(5) for k in range(5)}):
        raise ValueError("Incomplete wave matrix")
    for lang in ("cpp","py","both"):
        for v,name in enumerate(MODES):
            times={}
            for r in rows:
                i=int(r["wave"])
                if int(r["variant"])==v and lang in ("both",meta[i][0]):
                    times.setdefault(i,[]).append(float(r["ms"]))
            ms=sum(map(statistics.median,times.values()))
            if not v:
                native=ms
            if v==1:
                base=ms
            print(lang,name,"sum of per-wave medians ms",round(ms,3),
                  "vs native",f"{native/ms-1:+.2%}",
                  f"vs r34 {base/ms-1:+.2%}" if v else "",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--samples",type=int,default=4)
    parser.add_argument("--exe",type=Path,default=Path(__file__).resolve().parents[1]/"test_k31_decode.exe")
    args=parser.parse_args()
    model=SOURCE.parent
    work,meta=prepare(args.bench,model,args.samples)
    print("Fixed unions",len(meta),"SHA256",hashlib.sha256(work).hexdigest(),flush=True)
    env=dict(os.environ,OMP_NUM_THREADS="16",K3_CPU_PIN="1",K3_CPU_STATS="0",COLI_NO_OMP_TUNE="1")
    out=subprocess.run([args.exe,"replay35",SOURCE/pack.DATA,model/SUBDIR/pack.DATA],
                       input=work,stdout=subprocess.PIPE,env=env,check=True)
    rows=list(csv.DictReader(out.stdout.decode("ascii").splitlines()))
    report(rows,meta)
    with args.output.open("x",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["task","step","layer",*rows[0]])
        for r in rows:
            writer.writerow([*meta[int(r["wave"])],*r.values()])


if __name__=="__main__":
    main()
