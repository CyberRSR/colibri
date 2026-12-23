"""Replay a native K31U1 decode trace. No prefetch, spare slots or GPU
staging. All hits of a block are determined before replacing any entries.
Misses and marginal savings are estimates, never used to rank live runs.
"""
from collections import Counter, OrderedDict, deque
import csv
import json
import math
import re


def read_trace(path, row):
    """Require one ordered union per sparse layer per verification step."""
    stats = json.loads(row["cache_layers"])
    layers = [int(x["li"]) for x in stats]
    blocks = {li: [] for li in layers}
    discarded = Counter()
    depths = Counter()
    histogram = Counter()
    picks = {int(p):(int(kept),int(n)) for p,kept,n in re.findall(
        r"\[K3-DRAFT\] at (\d+): (\d+) of (\d+) drafts stood",
        path.with_suffix(".log").read_text(encoding="utf-8", errors="replace"))}
    with path.open(encoding="ascii") as f:
        header = f.readline().split()
        if len(header)<6 or header[0] != "K31U1":
            raise ValueError("Invalid cache trace header")
        E, K, stride, base, *ids = map(int,header[1:])
        if (E,K,ids,base) != (896,16,layers,row["cache_base"]) or not 1_000_000 < stride < 100_000_000:
            raise ValueError("Cache trace model or sparse layers differ")
        pos = row["prompt"]
        for _ in range(row["steps"]):
            line = f.readline().split()
            if len(line)!=3 or line[0]!="B" or int(line[1])!=pos or not 1<=int(line[2])<=8:
                raise ValueError(f"Missing or misplaced verification block at {pos}")
            width = int(line[2])
            depths[width-1] += 1
            keep, offered = picks.pop(pos,(-1,-1)) if width>1 else (0,0)
            if offered != width-1 or not 0 <= keep <= offered:
                raise ValueError(f"Missing or invalid draft decision at {pos}")
            pos += keep+1
            for li in layers:
                line = f.readline().split()
                if len(line)<6 or line[0]!="L" or int(line[1])!=li:
                    raise ValueError(f"Missing or reordered layer {li}")
                live, misses = map(int,line[2:4])
                wait = float(line[4])
                seq, counts = [], [0]*width
                for item in line[5:]:
                    raw, bits = item.split(":")
                    e, mask = int(raw), int(bits,16)
                    if not (0<=e<E and 0<mask<1<<width):
                        raise ValueError("Invalid expert or position mask")
                    seq.append(e)
                    histogram[mask.bit_count()] += 1
                    if not mask & ((1<<(keep+1))-1):
                        discarded[li]+=1
                    while mask:
                        counts[(mask & -mask).bit_length()-1]+=1
                        mask &= mask-1
                if (not 0<live<=E or not 0<=misses<=len(seq) or not 0<=wait<math.inf or
                        len(seq)!=len(set(seq)) or seq!=sorted(seq,key=str) or counts!=[K]*width):
                    raise ValueError(f"Invalid expert union at layer {li}")
                blocks[li].append((seq,misses,wait))
        if (picks or f.readline().split()!=["END",str(row["steps"])] or f.read().strip()
                or pos!=row["prompt"]+row["tokens"]-row["eos"]
                or any(depths[k]!=int(row[f"depth_{k}_steps"]) for k in range(8))
                or any(histogram[k]!=row[f"expert_rows_{k}"] for k in range(1,9))):
            raise ValueError("Cache trace, draft depths or expert histogram disagree")
    for x in stats:
        part = blocks[int(x["li"])]
        if (sum(len(s) for s,_,_ in part)!=int(x["lookups"]) or
                sum(m for _,m,_ in part)!=int(x["miss"]) or
                abs(sum(t for _,_,t in part)-float(x["wait_s"]))>1e-5):
            raise ValueError("Cache trace layer totals disagree")
    return blocks, discarded, base, stride


def lru(blocks, cap):
    cache = OrderedDict()
    for seq,_,_ in blocks:
        yield sum(e not in cache for e in seq)
        for e in seq:
            cache[e] = None
            cache.move_to_end(e)
        while len(cache)>cap:
            cache.popitem(last=False)


def clock(blocks, cap):
    queue, ref = deque(), {}
    for seq,_,_ in blocks:
        missing = [e for e in seq if e not in ref]
        yield len(missing)
        for e in seq:
            if e in ref:
                ref[e] = True
        for e in missing:
            while len(ref)>=cap:
                old = queue.popleft()
                if ref[old]:
                    ref[old] = False
                    queue.append(old)
                else:
                    del ref[old]
            ref[e] = False
            queue.append(e)


def twoq(blocks, cap):
    recent, ghost, frequent = OrderedDict(), OrderedDict(), OrderedDict()
    for seq,_,_ in blocks:
        missing = [e for e in seq if e not in recent and e not in frequent]
        yield len(missing)
        for e in seq:
            if e in frequent:
                frequent.move_to_end(e)
        for e in missing:
            promote = e in ghost
            ghost.pop(e,None)
            if len(recent)+len(frequent)>=cap:
                if len(recent)>cap//4 or not frequent:
                    old,_ = recent.popitem(last=False)
                    ghost[old] = None
                    if len(ghost)>cap//2:
                        ghost.popitem(last=False)
                else:
                    frequent.popitem(last=False)
            (frequent if promote else recent)[e] = None


def heat(blocks, cap):
    history, cache = {}, {}
    for step,(seq,_,_) in enumerate(blocks,1):
        yield sum(e not in cache for e in seq)
        for e in seq:
            prev, bonus = history.get(e,(-10,0))
            history[e] = cache[e] = (step,min(3,bonus+1) if step-prev<=6 else 0)
        if len(cache)>cap:
            def priority(e):
                last, bonus = cache[e]
                return (last+(bonus if step-last<=6 else 0),last)
            for e in sorted(cache,key=priority)[:len(cache)-cap]:
                del cache[e]


def analyze(folder, row):
    path = folder / row["engine_log"]
    blocks, discarded, base, stride = read_trace(path.with_suffix(".routes"), row)
    extra = 1_000_000_000//stride
    data = []
    for li,part in blocks.items():
        for policy in (lru, clock, twoq, heat):
            before = list(policy(part,base))
            after = list(policy(part,base+extra))
            saved = sum(before)-sum(after)
            wait = sum(t*(a-b)/max(a,1) for a,b,(_,_,t) in zip(before,after,part))
            data.append(dict(task=row["task"], li=li, policy=policy.__name__, base=base, extra=extra,
                             unions=sum(len(s) for s,_,_ in part), discarded_only=discarded[li],
                             misses=sum(before), misses_plus_gb=sum(after), saved_reads=saved,
                             estimated_saved_gb=round(saved*(stride-8192)/1e9,4),
                             estimated_saved_wait_ms=round(wait*1000,3)))
    data.sort(key=lambda x:(x["policy"],-x["estimated_saved_wait_ms"],-x["saved_reads"]))
    with path.with_suffix(".replay.tmp").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    path.with_suffix(".replay.tmp").replace(path.with_suffix(".replay.csv"))
    return data
