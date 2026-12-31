"""Replay complete Kimi K3.1 expert unions and select a per-row tile16 mask."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
import statistics
import subprocess
from collections import defaultdict

import k34_full as full
import k34_pack as pack

# Codes consumed by replay36. The native reference is always first.
BASE = [(-3,128), (-2,128), (-1,128)]
NAMES = {-3:"nativeI", -2:"tile16", -1:"bias8"}


def trace(folder, task):
    record=folder/f"quality-0-{task}-bias8.json"
    if not record.is_file():
        record=folder/f"verify-{task}-bias8.json"
    row=json.loads(record.read_text(encoding="utf-8"))
    path = (folder/row["engine_log"]).with_suffix(".routes")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=row["trace_sha256"]:
        raise ValueError(f"Trace changed at {path}")
    lines = data.decode("ascii").splitlines()
    if (not lines[0].startswith("K31U1 896 16 17555456 ") or
            lines[-1]!=f"END {row['steps']}"):
        raise ValueError("Invalid trace header or footer")
    groups = []
    step = -1
    for line in lines[1:-1]:
        fields = line.split()
        if fields[0]=="B":
            step += 1
            width = int(fields[2])
            if not 1<=width<=8:
                raise ValueError("Invalid batch size")
            continue
        if fields[0]!="L" or int(fields[1])!=1+len(groups)%92 or step!=len(groups)//92:
            raise ValueError("Missing or repeated layer")
        groups.append((step,int(fields[1]),width,fields[5:]))
    if len(groups)!=92*row["steps"]:
        raise ValueError("Truncated trace")
    return groups


def work(folder, model, phase, samples):
    if pack.validate(model,full.ROOT)!=full.COUNT:
        raise ValueError("Incomplete bank")
    data = (model/pack.INDEX).read_bytes()
    table = {(l,e):(i,off%4096,crc,orig)
             for i,(l,e,orig,crc,off) in enumerate(pack.ENTRY.iter_unpack(data[16:-32]))}
    lines,meta = [],[]
    for task in ("cpp","py"):
        groups = trace(folder,task)
        # Disjoint groups for calibration and validation. Calibration repeats
        # the same weight order for each of the eight synthetic multiplicities.
        pool = groups[0::2] if phase=="calibrate" else groups[1::2]
        if not 1<=samples<=len(pool):
            raise ValueError("Invalid sample count")
        # Jitter the offset within each interval. Equal spacing alone
        # would repeatedly pick the same layers on a 92-layer trace.
        rng = random.Random(3600+int(task=="py"))
        for j in range(samples):
            step,l,width,pairs = pool[rng.randrange(j*len(pool)//samples,(j+1)*len(pool)//samples)]
            if not 1<=len(pairs)<=128:
                raise ValueError("Invalid routed group")
            records = []
            for entry in pairs:
                eid,bits = entry.split(":")
                bits = int(bits,16)
                if not 0<bits<1<<width:
                    raise ValueError("Invalid row mask")
                i,pad,crc,orig = table[l,int(eid)]
                records.append(f"0 {i} {bits.bit_count()} {pad} {crc:x} {orig:x}")
            if sum(int(s.split()[2]) for s in records)!=16*width:
                raise ValueError("Wrong number of routed pairs")
            lines.append(str(len(records)))
            lines.extend(records)
            meta.append((task,step,l))
    return ("\n".join(lines)+"\n").encode("ascii"),meta


def summarize(rows, variants, groups, repeats, batches):
    times = defaultdict(list)
    for r in rows:
        key = (int(r["wave"]),int(r["batch"]),int(r["variant"]))
        ms = float(r["ms"])
        if not math.isfinite(ms) or ms<=0 or int(r["repeat"])!=len(times[key]):
            raise ValueError("Invalid or repeated timing")
        times[key].append(ms)
    if (len(times)!=groups*len(variants)*len(batches) or
            any(len(ts)!=repeats for ts in times.values())):
        raise ValueError("Incomplete replay")
    result = {}
    for batch in batches:
        for i,v in enumerate(variants):
            result[batch,v] = sum(statistics.median(times[g,batch,i]) for g in range(groups))
    return result


def choose(metrics):
    # Stay on r35 if the difference is below 0.5%.
    return sum(1<<(n-1) for n in range(1,9)
               if metrics[n,(-1,128)] <= 1.005*metrics[n,(-2,128)])


def run(args,phase,variants,samples):
    payload,meta = work(args.bench,args.bank,phase,samples)
    batches = range(1,9) if phase=="calibrate" else [0]
    header = [f"{len(variants)} {args.repeats} {int(phase=='calibrate')}"]
    payload = ("\n".join(header+[f"{m} {br}" for m,br in variants])+"\n").encode("ascii")+payload
    print(phase,len(meta),"groups",hashlib.sha256(payload).hexdigest(),flush=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("K3_","OMP_","COLI_"))}
    env.update(OMP_NUM_THREADS="16",K3_CPU_PIN="1",K3_IO_SEPARATE="1",
               K3_CPU_STATS="0",COLI_NO_OMP_TUNE="1")
    dest = args.output/(phase+".csv")
    raw = args.output/(phase+".raw")
    with raw.open("xb") as f:
        subprocess.run([args.exe,"replay36",args.bank/pack.DATA],input=payload,stdout=f,env=env,check=True)
    with raw.open(newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = summarize(rows,variants,len(meta),args.repeats,batches)
    with dest.open("x",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task","step","layer","kernel","block",*rows[0]])
        for r in rows:
            m,br = variants[int(r["variant"])]
            writer.writerow([*meta[int(r["wave"])],NAMES.get(m,f"mask{m}"),br,*r.values()])
    for batch in batches:
        for v in variants:
            ms = metrics[batch,v]
            print(phase,batch,v,round(ms,3),f"vs bias8 {metrics[batch,(-1,128)]/ms-1:+.2%}",flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro")/full.FOLDER)
    parser.add_argument("--exe",type=Path,default=full.b.ENGINE/"test_k31_decode.exe")
    parser.add_argument("--samples",type=int,default=6)
    parser.add_argument("--validation",type=int,default=24)
    parser.add_argument("--repeats",type=int,default=5)
    args = parser.parse_args()
    if not 1<=args.repeats<=50:
        parser.error("Use 1..50 repeats")
    full.b.check_idle(args.exe.with_name("kimi_k3.exe"))
    args.output.mkdir(parents=True,exist_ok=False)
    mask = choose(run(args,"calibrate",BASE,args.samples))
    print("Selected mask",mask,flush=True)
    variants = BASE + [(mask,128),(mask,64),(mask,256),(1,128)]
    variants = list(dict.fromkeys(variants))
    run(args,"mixed",variants,args.validation)
    print("PASS",flush=True)


if __name__=="__main__":
    main()
