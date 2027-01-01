"""Windows K3.1 RAM read benchmark with concurrent, read-only NVMe traffic."""
import argparse
import concurrent.futures
import csv
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time

import bench_kimi_k31_r27 as b
from bench_kimi_k31_r30_disks import api
import k34_full as full

SIZE = 4 << 20
WORKERS = 16
SIBLINGS = 0xaaaaaaaa  # Validated against the engine's Windows topology first.


def reader(dll, path, slot, cap, barrier, stop, counter):
    h = dll.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if h == wt.HANDLE(-1).value:
        barrier.abort()
        raise ct.WinError(ct.get_last_error())
    buf = None
    affinity = 0
    thread = dll.GetCurrentThread()
    try:
        affinity = dll.SetThreadAffinityMask(thread, SIBLINGS)
        buf = dll.VirtualAlloc(None, SIZE, 0x3000, 4)
        if not buf or not affinity:
            raise ct.WinError(ct.get_last_error())
        got = wt.DWORD()
        rng = random.Random(3600+slot)
        blocks = path.stat().st_size // SIZE
        barrier.wait(15)
        start = time.perf_counter()
        while not stop.is_set():
            offset = rng.randrange(blocks) * SIZE
            if not (dll.SetFilePointerEx(h, offset, None, 0) and
                    dll.ReadFile(h, buf, SIZE, ct.byref(got), None)):
                raise ct.WinError(ct.get_last_error())
            if got.value != SIZE:
                raise ValueError(f"Short read on {path.drive}")
            counter[slot] += SIZE
            if cap:
                due = start + counter[slot]*len(counter)/(cap*1e9)
                stop.wait(max(0, due-time.perf_counter()))
    except BaseException:
        barrier.abort()
        stop.set()
        raise
    finally:
        if affinity:
            dll.SetThreadAffinityMask(thread, affinity)
        if buf:
            dll.VirtualFree(buf, 0, 0x8000)
        dll.CloseHandle(h)


def stream(exe, large):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("K3_", "COLI_", "OMP_"))}
    env.update(OMP_NUM_THREADS="16", K3_CPU_PIN="1", K3_IO_SEPARATE="1",
               COLI_NO_OMP_TUNE="1", K3_LARGE_PAGES_GB=str(large))
    p = subprocess.run([exe, "stream"], env=env, capture_output=True, text=True, timeout=60)
    match = re.search(r"threads=16 mb=512 large=(\d+) error=0 gb_s=([\d.]+)", p.stdout)
    if (p.returncode or not match or int(match[1]) != 32*large or
            "compute=55555555 readers=aaaaaaaa bound=16" not in p.stderr):
        raise ValueError("Check Windows topology, engine or large pages\n"+p.stderr+p.stdout)
    return float(match[2])


def series(exe, paths, target, large, runs=5, per_disk=4):
    workers = len(paths)*per_disk
    counts = [0]*workers
    stop = threading.Event()
    barrier = threading.Barrier(workers+1)
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        try:
            if target:
                dll = api()
                dll.GetCurrentThread.restype = wt.HANDLE
                dll.SetThreadAffinityMask.argtypes = [wt.HANDLE, ct.c_size_t]
                dll.SetThreadAffinityMask.restype = ct.c_size_t
                jobs = [pool.submit(reader, dll, paths[i//per_disk], i, max(0,target),
                                    barrier, stop, counts) for i in range(workers)]
                barrier.wait(15)
                time.sleep(.25)
            before = counts.copy()
            start = time.perf_counter()
            ram = [stream(exe, large) for _ in range(runs)]
            elapsed = time.perf_counter() - start
            read = [(v-u)/1e9/elapsed for u,v in zip(before, counts)]
        finally:
            stop.set()
            for job in jobs:
                job.result()
    if target and min(read)<=0:
        raise ValueError("A reader made no progress")
    return [statistics.median(ram), round(sum(read),3),
            *(round(sum(read[i:i+per_disk]),3) for i in range(0,workers,per_disk)), round(elapsed,3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exe", type=Path, default=b.ENGINE/"test_k31_decode.exe")
    parser.add_argument("--model", type=Path, default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    parser.add_argument("--mirrors", default=b.MIRRORS)
    parser.add_argument("--compact", action="store_true", help="r39 E/F/C, vary concurrent readers")
    args = parser.parse_args()
    exe = args.exe.resolve()
    b.check_idle(exe.with_name("kimi_k3.exe"))
    dirs = [args.model.resolve()]+[Path(p).resolve() for p in args.mirrors.split(";")]
    if args.compact:
        import k38_pack
        if [d.drive for d in dirs[:3]]!=["E:","F:","C:"]:
            parser.error("Expected E/F/C compact banks")
        paths = [d/k38_pack.FOLDER for d in dirs[:3]]
        for path in paths:
            k38_pack.validate(path)
        stream(exe, 0)
        cases = [(n,lp) for n in (0,2,3,4) for lp in (0,1)]
        with args.output.open("x", encoding="utf-8", newline="") as fp:
            out=csv.writer(fp)
            out.writerow(["pass","readers","large","ram_gbs","ssd_gbs","E","F","C","seconds"])
            for rep in range(1,5):
                for n,lp in (cases if rep%2 else reversed(cases)):
                    row=[rep,n,lp,*series(exe,[d/"hot.bin" for d in paths],-1 if n else 0,lp,per_disk=n or 1)]
                    out.writerow(row)
                    fp.flush()
                    print(*row,flush=True)
        return
    full.check_dirs(dirs)
    paths = [d/full.FOLDER/"hot.bin" for d in dirs]
    stream(exe, 0)
    cases = [(cap,lp) for cap in (0,18,-1) for lp in (0,1)]
    with args.output.open("x", encoding="utf-8", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["pass","target_gbs","large","ram_gbs","ssd_gbs",
                      "model_gbs","mirror1_gbs","mirror2_gbs","mirror3_gbs","seconds"])
        for rep in range(1,5):
            for target,lp in (cases if rep%2 else reversed(cases)):
                row = [rep, "max" if target<0 else target, lp, *series(exe, paths, target, lp)]
                out.writerow(row)
                fp.flush()
                print(*row, flush=True)


if __name__ == "__main__":
    main()
