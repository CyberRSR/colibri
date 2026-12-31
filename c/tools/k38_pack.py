"""Lossless Kimi K3.1 tile16 scale packing. Never overwrite an existing bank."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import time

import k34_pack as old

FOLDER = "r38-scale24"
PARENT = "69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7"
ROOT = "e968e1b889b18ad6ecd3d584cf8fd3d07be24d5f4e3f538a5fa619532d25d9b8"
MAGIC = b"K38T16V1"
HEAD = struct.Struct("<8sII32s")
ENTRY = struct.Struct("<IIIIQQII")
LENGTH = {2:16773120, 4:17031168}
COUNT = 82432
TOTAL = 1385637765120


def validate(folder, root=ROOT, full=False, sample=False):
    data = (folder/"hot.idx").read_bytes()
    if hashlib.sha256(data).hexdigest()!=root or len(data)<HEAD.size+32:
        raise ValueError(f"Unrecognized Kimi K3.1 bank index in {folder}")
    magic,n,stride,parent = HEAD.unpack_from(data)
    if (magic!=MAGIC or parent.hex()!=PARENT or stride!=ENTRY.size or
        len(data)!=HEAD.size+n*stride+32 or not 1<=n<=COUNT or (not sample and n!=COUNT)):
        raise ValueError("Invalid scale bank header")
    seen=set()
    end=0
    for l,e,_,_,native,offset,length,bits in ENTRY.iter_unpack(data[HEAD.size:-32]):
        if not (1<=l<=92 and 0<=e<896 and (l,e) not in seen and native>=8 and
                offset==end and bits in LENGTH and length==LENGTH[bits] and length%4096==0):
            raise ValueError(f"Invalid record L{l} E{e}")
        seen.add((l,e))
        end+=length
    path=folder/"hot.bin"
    if end!=path.stat().st_size or (not sample and end!=TOTAL):
        raise ValueError("Wrong bank size")
    if full and old.digest(path)!=data[-32:]:
        raise ValueError(f"Payload SHA256 mismatch in {folder}")
    return n


def build(model, folder, verifier, pilot=False, uniform=False):
    src=model/"r35-full-tile16"
    if old.validate(src,PARENT)!=COUNT:
        raise ValueError("Use the complete r35 bank")
    data=(src/"hot.idx").read_bytes()
    if hashlib.sha256(data).hexdigest()!=PARENT:
        raise ValueError("Unexpected source index")
    entries=list(old.ENTRY.iter_unpack(data[16:-32]))
    if pilot:
        entries=[entry for entry in entries if entry[1]==(47*entry[0]+137)%896]
    if uniform and not pilot:
        raise ValueError("Uniform four-bit is a pilot only")
    n=len(entries)
    if n!=(92 if pilot else COUNT):
        raise ValueError("Incomplete source")
    folder.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(folder).free<n*LENGTH[4]+4*2**30:
        raise ValueError("Insufficient space for additional weights")
    tmp=folder/"hot.bin.partial"
    log=folder/"roundtrip.log"
    ordinals={(l,e):i for i,(l,e,*_) in enumerate(old.ENTRY.iter_unpack(data[16:-32]))}
    commands="".join(f"{ordinals[l,e]} {crc:08x}\n" for l,e,_,crc,_ in entries)
    print(time.ctime(), "Converting",n,"records",folder,flush=True)
    with log.open("xb") as out:
        subprocess.run([verifier,"pack38x4" if uniform else "pack38",src/"hot.bin",tmp],
                       input=commands.encode("ascii"),stdout=out,check=True)
    lines=log.read_text().splitlines()
    result=bytearray(HEAD.pack(MAGIC,n,ENTRY.size,bytes.fromhex(PARENT)))
    end=0
    modes=Counter()
    for (l,e,_,crc,native),line in zip(entries,lines,strict=True):
        ordinal,bits,packed=line.split()
        b=int(bits)
        if int(ordinal)!=ordinals[l,e] or b not in LENGTH or (uniform and b!=4):
            raise ValueError("Conversion log mismatch")
        result.extend(ENTRY.pack(l,e,crc,int(packed,16),native,end,LENGTH[b],b))
        modes[b]+=1
        end+=LENGTH[b]
    if end!=tmp.stat().st_size or (not pilot and (end!=TOTAL or modes[2]!=70822)):
        raise ValueError("Unexpected record sizes")
    print(time.ctime(),"Round trips passed",modes,end,"bytes. Reading back for SHA256",flush=True)
    result.extend(old.digest(tmp))
    root=hashlib.sha256(result).hexdigest()
    print(time.ctime(),"Index SHA256",root,"payload",result[-32:].hex(),flush=True)
    if not pilot and root!=ROOT:
        raise ValueError("Output differs from the verified release")
    tmp.rename(folder/"hot.bin")
    with (folder/"hot.idx").open("xb") as f:
        f.write(result)
    return validate(folder,root,sample=pilot)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("pilot","pack","verify"))
    p.add_argument("model",type=Path)
    p.add_argument("--exe",type=Path,default=Path(__file__).resolve().parents[1]/"test_k31_decode.exe")
    opt=p.parse_args()
    model=opt.model.resolve()
    if opt.action=="verify":
        print("Verified",validate(model/FOLDER,full=True),"experts")
    elif opt.action=="pilot":
        for uniform in (False,True):
            build(model,model/(FOLDER+("-pilot4" if uniform else "-pilot")),opt.exe,True,uniform)
    else:
        build(model,model/FOLDER,opt.exe)
