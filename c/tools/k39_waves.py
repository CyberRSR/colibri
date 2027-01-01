"""Summarize diagnostic r39 runs by concurrency and work composition."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from bench_kimi_k31_r39 import waves


def describe(data):
    def total(k): return sum(r[k] for r in data)
    def quantile(k,q): return sorted(r[k] for r in data)[math.ceil(len(data)*q)-1]/1000
    ready=total("ready")
    us=total("compute_us")
    work=total("ccd0")+total("ccd1")
    return dict(waves=len(data),experts=ready,s12_pct=round(100*(total("s1")+total("s2"))/ready,2),
                compute_s=round(us/1e6,6),wait_s=round(total("wait_us")/1e6,6),
                p95_ms=round(quantile("compute_us",.95),4),p99_ms=round(quantile("compute_us",.99),4),
                wait_p99_ms=round(quantile("wait_us",.99),4),
                avg_queue_mb=round(total("outstanding_bytes")/len(data)/1e6,3),
                completed_gb=round(total("completed_bytes")/1e9,3),
                completion_gbs=round(total("completed_bytes")/us/1000,3),
                us_expert=round(us/ready,3),ccd0_pct=round(100*total("ccd0")/work,2) if work else "")


def groups(path):
    row=json.loads(path.read_text(encoding="utf-8"))
    capture=(path.parent/row["engine_log"]).with_suffix(".waves")
    waves(capture,row)
    by=defaultdict(list)
    with capture.open(encoding="ascii",newline="") as src:
        for line in csv.DictReader(src):
            r={k:float(v) for k,v in line.items()}
            busy=r["readers"]
            n=int(r["ready"])
            s12=100*(r["s1"]+r["s2"])/n
            bucket="0" if not busy else "1-4" if busy<=4 else "5-8" if busy<=8 else "9-12"
            by["all","all","all"].append(r)
            by[bucket,"all","all"].append(r)
            by[bucket,1<<(n.bit_length()-1),"90+" if s12>=90 else "75-90" if s12>=75 else "<75"].append(r)
    for (busy,size,share),group in by.items():
        yield dict(tag=row["tag"],active=busy,ready_min=size,s12=share,**describe(group))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("results",nargs="+",type=Path)
    args=p.parse_args()
    rows=[r for f in args.results for r in groups(f)]
    with args.output.open("x",encoding="utf-8",newline="") as dst:
        out=csv.DictWriter(dst,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
