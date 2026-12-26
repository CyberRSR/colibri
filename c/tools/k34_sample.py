"""Read native Kimi K3.1 expert records for the standalone layout test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess

SIZE = 17547264
KEY = re.compile(r"(?:language_model\.)?model.layers\.(\d+)\.block_sparse_moe.experts\.(\d+)\.w1\.weight_packed")


def records(model):
    index = {}
    for path in sorted(model.glob("*.safetensors")):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8),"little")
            if not 0 < length < 64*1024**2:
                raise ValueError(f"Bad header in {path}")
            header = json.loads(f.read(length))
        end = path.stat().st_size
        for key in header:
            m = KEY.fullmatch(key)
            if not m:
                continue
            li,e = map(int,m.groups())
            pos = start = header[key]["data_offsets"][0]
            for w in (1,2,3):
                rows,cols = (3584,3072) if w==2 else (3072,3584)
                for name,div in (("packed",2),("scale",32)):
                    item = header[key[:-16]+f"w{w}.weight_{name}"]
                    size = rows*cols//div
                    if (item["dtype"]!="U8" or item["shape"]!=[rows,cols//div]
                            or item["data_offsets"]!=[pos,pos+size]):
                        raise ValueError(f"Non-native layout at {key}")
                    pos += size
            if (li,e) in index or pos-start!=SIZE or start<0 or 8+length+pos>end:
                raise ValueError(key)
            index[li,e] = path,8+length+start
    if set(index)!={(l,e) for l in range(1,93) for e in range(896)}:
        raise ValueError("Expected 92 layers with 896 experts each")
    return index


def sample(model,output):
    if shutil.disk_usage(output.parent).free < SIZE*256+2**30:
        raise ValueError("Insufficient space for 256 experts")
    index = records(model)
    with output.open("xb") as dest:
        sha = hashlib.sha256()
        for i in range(256):
            path,pos = index[1+i*37%92,i*173%896]
            with path.open("rb") as f:
                f.seek(pos)
                data=f.read(SIZE)
                if len(data)!=SIZE:
                    raise ValueError(path)
            dest.write(data)
            sha.update(data)
    print("Sample SHA256",sha.hexdigest(),flush=True)


def report(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for batch in ("1","2","3","0","pack"):
        for width in ("0","-1","-2","4","8","16"):
            values=[float(r["ms"]) for r in rows if r["batch"]==batch and r["width"]==width]
            if values:
                print(batch,width,len(values),round(statistics.median(values),4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("sample",type=Path)
    p.add_argument("exe",type=Path)
    p.add_argument("csv",type=Path)
    a=p.parse_args()
    if not a.sample.exists():
        a.sample.parent.mkdir(exist_ok=True,parents=True)
        sample(a.model,a.sample)
    if a.sample.stat().st_size!=256*SIZE:
        raise ValueError("Incorrect sample size")
    with a.csv.open("x") as f:
        subprocess.run([a.exe,"layout",a.sample,"16"],stdout=f,check=True)
    report(a.csv)
