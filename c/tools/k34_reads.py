"""Read the same 256 expert IDs on one drive from each layout, without the OS file cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes as ct
from ctypes import wintypes as w
import random
import statistics
import threading
import time
from pathlib import Path

import bench_kimi_k31_r30_disks as disk
import k34_pack as pack
from k34_sample import records


def requests(model):
    folder=model/pack.SUBDIR
    root=pack.digest(folder/pack.INDEX).hex()
    n=pack.validate(folder,root)
    if n<256:
        raise ValueError("Need at least 256 tiled experts")
    entries=(folder/pack.INDEX).read_bytes()[16:-32]
    source=records(model)
    pairs=[]
    for i in random.Random(34).sample(range(n),256):
        li,e,_,_,offset=pack.ENTRY.unpack_from(entries,i*pack.ENTRY.size)
        file,pos=source[li,e]
        size=pack.SIZE+(4096 if pos%4096 else 0)
        if pos!=offset or pos//4096*4096+size>file.stat().st_size:
            raise ValueError("Source offset or alignment mismatch")
        pairs.append(((file,pos//4096*4096,size),(folder/pack.DATA,i*pack.SIZE,pack.SIZE)))
    return pairs


def worker(dll,work,barrier):
    handles={}
    buf=dll.VirtualAlloc(None,pack.SIZE+4096,0x3000,4)
    try:
        if not buf:
            raise ct.WinError(ct.get_last_error())
        for path,_,_ in work:
            if path in handles:
                continue
            h=dll.CreateFileW(str(path),0x80000000,7,None,3,0x20000000,None)
            if h==w.HANDLE(-1).value:
                raise ct.WinError(ct.get_last_error())
            handles[path]=h
        ct.memset(buf,0,pack.SIZE+4096)
        got=w.DWORD()
        latencies=[]
        barrier.wait(timeout=30)
        start=time.perf_counter()
        for path,pos,size in work:
            tick=time.perf_counter()
            handle=handles[path]
            if not (dll.SetFilePointerEx(handle,pos,None,0) and
                    dll.ReadFile(handle,buf,size,ct.byref(got),None)):
                raise ct.WinError(ct.get_last_error())
            if got.value!=size:
                raise ValueError("Short read")
            latencies.append((time.perf_counter()-tick)*1000)
        return start,time.perf_counter(),latencies
    except BaseException:
        barrier.abort()
        raise
    finally:
        if buf:
            dll.VirtualFree(buf,0,0x8000)
        for h in handles.values():
            dll.CloseHandle(h)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("csv",type=Path)
    args=parser.parse_args()
    disk.check_idle(disk.ENGINE/"kimi_k3.exe")
    pairs=requests(args.model)
    dll=disk.api()
    with args.csv.open("x",newline="") as out,ThreadPoolExecutor(4) as pool:
        report=csv.writer(out)
        report.writerow(["rep","layout","records","bytes","seconds","payload_gbs","p50_ms","p95_ms"])
        for rep in range(4):
            random.Random(rep).shuffle(pairs)
            for mode in (rep%2,1-rep%2):
                work=[p[mode] for p in pairs]
                barrier=threading.Barrier(4)
                jobs=[pool.submit(worker,dll,work[k::4],barrier) for k in range(4)]
                data=[j.result() for j in jobs]
                elapsed=max(x[1] for x in data)-min(x[0] for x in data)
                times=sorted(t for x in data for t in x[2])
                row=[rep+1,("native","tile16")[mode],len(work),sum(x[2] for x in work),
                     round(elapsed,6),round(len(work)*pack.SIZE/elapsed/1e9,4),
                     round(statistics.median(times),4),round(times[243],4)]
                report.writerow(row)
                out.flush()
                print(*row,flush=True)


if __name__=="__main__":
    main()
