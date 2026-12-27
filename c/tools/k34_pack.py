"""Build a separate, reversible K3.1 tile file. Never modify a checkpoint."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess

from k34_sample import records,SIZE

SUBDIR="r34-tile16"
DATA="hot.bin"
INDEX="hot.idx"
HEADER=struct.Struct("<8sII")
ENTRY=struct.Struct("<IIIIQ")
MAGIC=b"K34T16V1"


def hot(paths,n):
    counts=Counter()
    for path in paths:
        with path.open() as f:
            if not f.readline().startswith("K31U1 896 16 17555456 "):
                raise ValueError(f"Wrong trace {path}")
            end=False
            for line in f:
                if line.startswith("L "):
                    row=line.split()
                    for pair in row[5:]:
                        counts[int(row[1]),int(pair.split(":")[0])]+=1
                elif line.startswith("END "):
                    end=True
            if not end:
                raise ValueError("Incomplete trace")
    if len(counts)<n or not 1<=n<=82432:
        raise ValueError("Invalid sample count")
    chosen=counts.most_common(n)
    print(f"{n} records, {sum(c for _,c in chosen)/sum(counts.values()):.2%} of trace visits",flush=True)
    return [k for k,_ in chosen]


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(8<<20):
            h.update(chunk)
    return h.digest()


def build(model,folder,exe,traces,n):
    selected=hot(traces,n) if traces else [(l,e) for l in range(1,93) for e in range(896)]
    if not traces and n!=82432:
        raise ValueError("A trace is required for partial packs")
    build_selected(model,folder,exe,selected)


def build_selected(model,folder,exe,selected):
    n=len(selected)
    if not 1<=n<=82432 or len(set(selected))!=n:
        raise ValueError("Invalid or duplicate expert selection")
    source=records(model)
    keys=sorted(selected,key=source.get)
    folder.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(folder).free<n*SIZE+4*2**30:
        raise ValueError("Insufficient space for additional weights")
    tmp=folder/(DATA+".partial")
    commands="".join(f"{source[k][1]} {source[k][0]}\n" for k in keys)
    with tmp.open("xb") as out,(folder/"roundtrip.log").open("xb") as log:
        subprocess.run([exe,"pack16"],input=commands.encode("ascii"),stdout=out,stderr=log,
                       env=dict(os.environ,OMP_NUM_THREADS="16"),check=True)
        os.fsync(out.fileno())
    entries=bytearray(HEADER.pack(MAGIC,n,SIZE))
    lines=[line.split() for line in (folder/"roundtrip.log").read_text().splitlines() if line[:1].isdigit()]
    if tmp.stat().st_size!=SIZE*n or len(lines)!=n:
        raise ValueError("Incomplete converter output")
    for i,((li,e),(seq,orig,tile)) in enumerate(zip(keys,lines),1):
        if int(seq)!=i:
            raise ValueError("Out-of-order record")
        entries.extend(ENTRY.pack(li,e,int(orig,16),int(tile,16),source[li,e][1]))
    print("Round trips passed. Reading back for SHA256.",flush=True)
    entries.extend(digest(tmp))
    tmp.rename(folder/DATA)
    with (folder/INDEX).open("xb") as f:
        f.write(entries)
    print("Index SHA256",hashlib.sha256(entries).hexdigest(),flush=True)
    print("Data SHA256",entries[-32:].hex(),flush=True)


def validate(folder,root,full=False):
    data=(folder/INDEX).read_bytes()
    if hashlib.sha256(data).hexdigest()!=root:
        raise ValueError(f"Wrong tile index in {folder}")
    if len(data)<48:
        raise ValueError(f"Truncated tile index in {folder}")
    magic,n,size=HEADER.unpack_from(data)
    if (magic!=MAGIC or size!=SIZE or not 1<=n<=82432 or len(data)!=48+n*ENTRY.size
            or (folder/DATA).stat().st_size!=n*SIZE):
        raise ValueError(f"Incomplete tile file in {folder}")
    if full and digest(folder/DATA)!=data[-32:]:
        raise ValueError(f"Tile file SHA256 differs in {folder}")
    return n


def verify_source(folder,model,root,exe):
    """Unpack the actual file and compare every byte with the selected model."""
    n=validate(folder,root)
    data=(folder/INDEX).read_bytes()
    if hashlib.sha256(data).hexdigest()!=root:
        raise ValueError("Index changed during validation")
    source=records(model)
    seen=set()
    commands=[]
    for i in range(n):
        li,e,_,_,offset=ENTRY.unpack_from(data,16+i*ENTRY.size)
        if (li,e) in seen or (li,e) not in source or offset!=source[li,e][1]:
            raise ValueError(f"Invalid record {i+1} for this checkpoint")
        seen.add((li,e))
        commands.append(f"{offset} {source[li,e][0]}\n")
    subprocess.run([exe,"verify16",folder/DATA],input="".join(commands).encode("ascii"),
                   env=dict(os.environ,OMP_NUM_THREADS="16"),check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("exe",type=Path)
    p.add_argument("traces",type=Path,nargs="+")
    p.add_argument("--count",type=int,default=4096)
    a=p.parse_args()
    build(a.model,a.output,a.exe,a.traces,a.count)
