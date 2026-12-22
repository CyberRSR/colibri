"""Read the same ranges of two existing K3.1 mirror files on Windows.
No checkpoint changes, writes, synthetic files or administrative actions.
"""
import argparse
import concurrent.futures
import csv
import ctypes as ct
from ctypes import wintypes as w
from datetime import datetime
import math
import os
from pathlib import Path
import random
import statistics
import threading
import time

from bench_kimi_k31_r27 import ENGINE, check_idle


def api():
    dll = ct.WinDLL("kernel32",use_last_error=True)
    for name,result,params in (
        ("CreateFileW",w.HANDLE,[w.LPCWSTR,w.DWORD,w.DWORD,w.LPVOID,w.DWORD,w.DWORD,w.HANDLE]),
        ("VirtualAlloc",w.LPVOID,[w.LPVOID,ct.c_size_t,w.DWORD,w.DWORD]),
        ("VirtualFree",w.BOOL,[w.LPVOID,ct.c_size_t,w.DWORD]),
        ("SetFilePointerEx",w.BOOL,[w.HANDLE,ct.c_longlong,w.LPVOID,w.DWORD]),
        ("ReadFile",w.BOOL,[w.HANDLE,w.LPVOID,w.DWORD,ct.POINTER(w.DWORD),w.LPVOID]),
        ("CloseHandle",w.BOOL,[w.HANDLE]),
    ):
        f = getattr(dll,name)
        f.argtypes,f.restype = params,result
    return dll


def read(dll,path,size,offsets,barrier):
    # One synchronous, unbuffered read per worker, one independent file
    # position. VirtualAlloc is naturally aligned for 4 KiB sectors.
    handle = dll.CreateFileW(str(path),0x80000000,7,None,3,0x20000000,None)
    if handle == w.HANDLE(-1).value:
        barrier.abort()
        raise ct.WinError(ct.get_last_error())
    buf = None
    try:
        buf = dll.VirtualAlloc(None,size,0x3000,4)
        if not buf:
            raise ct.WinError(ct.get_last_error())
        got = w.DWORD()
        times = []
        sample = bytearray()
        for i,offset in enumerate([offsets[0],*offsets]):
            if i==1:
                barrier.wait(timeout=20)
                start = time.perf_counter()
            t = time.perf_counter()
            if not (dll.SetFilePointerEx(handle,offset,None,0) and
                    dll.ReadFile(handle,buf,size,ct.byref(got),None)):
                raise ct.WinError(ct.get_last_error())
            if got.value != size:
                raise ValueError(f"Short read on {path.drive}")
            if i:
                times.append(1000*(time.perf_counter()-t))
                sample.extend(ct.string_at(buf,16))
        return start,time.perf_counter(),times,sample
    except BaseException:
        barrier.abort()
        raise
    finally:
        if buf:
            dll.VirtualFree(buf,0,0x8000)
        dll.CloseHandle(handle)


def bench(dll,paths,qd,size,offsets):
    workers = qd*len(paths)
    barrier = threading.Barrier(workers)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = {p:[pool.submit(read,dll,p,size,offsets[k::qd],barrier) for k in range(qd)] for p in paths}
        rows = {p:[f.result() for f in fs] for p,fs in jobs.items()}
    for p in paths[1:]:
        if [x[3] for x in rows[p]] != [x[3] for x in rows[paths[0]]]:
            raise ValueError("Different mirror samples")
    for p,group in rows.items():
        seconds = max(x[1] for x in group)-min(x[0] for x in group)
        times = sorted(v for x in group for v in x[2])
        yield dict(mode="pair" if len(paths)>1 else "single", drive=p.drive, depth=qd,
                   size_mib=size>>20, reads=len(times), gb_s=round(len(times)*size/1e9/seconds,3),
                   p50_ms=round(statistics.median(times),3),
                   p95_ms=round(times[math.ceil(.95*len(times))-1],3),
                   p99_ms=round(times[math.ceil(.99*len(times))-1],3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    parser.add_argument("--mirror",type=Path,default=Path(r"F:\AI\Kimi-K3.1-Pro"))
    parser.add_argument("--repeat",type=int,default=2)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--output",type=Path,default=ENGINE/"bench-r30-disks")
    args = parser.parse_args()
    if os.name!="nt" or args.repeat<1 or args.model.drive.upper()==args.mirror.drive.upper():
        parser.error("Use two different Windows volumes and a positive repeat count")
    source = max(args.model.glob("*.safetensors"),key=lambda p:p.stat().st_size,default=None)
    if source is None or source.stat().st_size<2**31:
        parser.error("No large shard in model folder")
    paths = [source,args.mirror/source.name]
    if paths[1].stat().st_size != source.stat().st_size:
        parser.error("Missing matching shard")
    print("Read-only comparison",*paths)
    dll = api()
    if args.dry_run:
        return
    check_idle(ENGINE/"kimi_k3.exe")
    folder = args.output/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print(folder/"disks.csv",flush=True)
    writer = None
    with (folder/"disks.csv").open("x",encoding="utf-8",newline="") as out:
        for rep in range(1,args.repeat+1):
            order = paths if rep%2 else paths[::-1]
            for mib in (4,16):
                size = mib<<20
                rng = random.Random(3000+rep)
                offsets = [i*65536 for i in rng.sample(range((source.stat().st_size-size)//65536+1),1024//mib)]
                for qd in (range(1,5) if rep%2 else range(4,0,-1)):
                    for subset in ([order[0]],[order[1]],order):
                        for row in bench(dll,subset,qd,size,offsets):
                            if writer is None:
                                writer=csv.DictWriter(out,fieldnames=["rep",*row])
                                writer.writeheader()
                            writer.writerow(dict(rep=rep,**row))
                            out.flush()
                            print(rep,row,flush=True)


if __name__=="__main__":
    main()
