"""Kimi K3.1 Pro r30 C++ and Python storage comparison.
RUN-R30-TESTS.cmd runs all 17 distinct profiles and checks both tasks on
the fastest eligible C++ profile. RESUME-R30.cmd continues a saved session.
"""
import csv
import json
import math
from pathlib import PureWindowsPath
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench
import bench_kimi_k31_r29 as cpu
from bench_kimi_k31_r28 import fields

VERSION = bench.CPP_VERSION
PS_FLAGS = dict(IoReaders="K3_IO_READERS", IoDepth="K3_IO_DEPTH", IoStats="K3_IO_STATS",
                IoBalance="K3_IO_BALANCE", IoHybrid="K3_IO_HYBRID", ReadMiB="K3_READ_MIB",
                IoAlign64="K3_IO_ALIGN64", MirrorRows="K3_MIRROR_ROWS",
                IoSwapRanges="K3_IO_SWAP_RANGES", ShardDir="K3_DIRS", MirrorSplits="K3_MIRROR_SPLITS")


def storage(*, readers="4;4;4;4", depth=None, rows=16, balance=0, hybrid=0, align=0, cap=0, swap=0, fixed=False):
    cfg = dict(cpu.PROFILES["lp16"], K3_IO_READERS=readers, K3_IO_DEPTH=depth or readers,
               K3_MIRROR_ROWS=str(rows), K3_IO_BALANCE=str(balance), K3_IO_HYBRID=str(hybrid),
               K3_IO_ALIGN64=str(align), K3_READ_MIB=str(cap), K3_IO_STATS="1", K3_IO_SWAP_RANGES=str(swap))
    if fixed:
        cfg["K3_DRAFT_COST"] = "0"
    return cfg


PROFILES = {
    "stock": storage(),
    "split": storage(rows=-1),
    "whole": storage(rows=0, balance=1),
    "fast": storage(balance=1),
    "hybrid12": storage(balance=1, hybrid=12),
    "hybrid24": storage(balance=1, hybrid=24),
    "hybrid32": storage(balance=1, hybrid=32),
    "equalEF": storage(balance=2),
    "swapEF": storage(balance=2),
    "swapRanges": storage(balance=2, swap=1),
    "favorF": storage(balance=1),
    "alignD": storage(align=4),
    "three": storage(readers="4;4;4"),
    "readers": storage(readers="5;5;4;2"),
    "depth": storage(depth="4;4;3;2"),
    "cap16": storage(cap=16),
    "whole16": storage(rows=0, balance=1, cap=16),
}
# The route-only probes use a different draft policy and never enter the ranking.
DEFAULT_PROFILES = list(PROFILES)
PROFILES.update({
    "routeSplit": storage(rows=-1, balance=1, fixed=True),
    "routeWhole": storage(rows=0, balance=1, fixed=True),
    "routeHybrid": storage(balance=1, hybrid=12, fixed=True),
})


def configure(args, chosen):
    for name,cfg in chosen.items():
        n = bench.reader_team(cfg)[0]
        cfg["K3_DIRS"] = ";".join(args.mirrors.split(";")[:n-1])
        cfg["K3_MIRROR_SPLITS"] = ";".join(args.splits.split(";")[:n])
        if name == "swapEF":
            cfg["model_dir"],rest = cfg["K3_DIRS"].split(";",1)
            cfg["K3_DIRS"] = str(args.model)+";"+rest
        if name == "favorF":
            parts = args.splits.split(";")
            pair = sum(map(float, parts[:2]))
            cfg["K3_MIRROR_SPLITS"] = ";".join([f"{pair*.375:.8g}",f"{pair*.625:.8g}",*parts[2:]])


def options(argv=None):
    args = bench.options(argv, suite=sys.modules[__name__])
    if args.sweep:
        raise ValueError("Use the named r30 profiles")
    fixed = [p.startswith("route") for p in args.profiles]
    if any(fixed) and not (all(fixed) and args.smoke and args.check_logits):
        raise ValueError("Route diagnostics require --smoke --check-logits and only route profiles")
    ways = max(bench.reader_team(PROFILES[p])[0] for p in args.profiles)
    paths = [str(args.model), *args.mirrors.split(";")]
    if len(paths) < ways or len(paths) > 4 or not all(paths):
        raise ValueError("Missing or unexpected mirror directories")
    if sys.platform == "win32" and [PureWindowsPath(p).drive.upper() for p in paths[:ways]] != list(
            ("E:", "F:", "C:", "D:")[:ways]):
        raise ValueError("Use E, F, C, D in that order for this host-specific benchmark")
    if {"equalEF","swapEF","swapRanges"}.intersection(args.profiles) and len(set(map(float, args.splits.split(";")[:2]))) != 1:
        raise ValueError("The equalEF comparison needs equal E and F weights")
    return args


def check_build(exe, dll):
    cpu.check_build(exe, dll)
    if any(x not in exe for x in (b"[K31-DRIVE]", b"[K31-FILE]", b"K3_IO_DEPTH", b"K3_IO_HYBRID", b"K3_IO_SWAP_RANGES")):
        raise ValueError("Use the r30 engine from the separate test folder")


def disk_flags(cfg,plan):
    values = {}
    for key, name in PS_FLAGS.items():
        val = cfg[name]
        if key in ("IoReaders","IoDepth","ShardDir","MirrorSplits"):
            val = "'" + val.replace("'", "''") + "'"
        values[key] = val
    for k,v in (("ModelDir",cfg.get("model_dir",plan.get("model"))),("Draft",plan.get("draft")),
                ("DenseCache",plan.get("cache"))):
        if v:
            values[k] = "'" + v.replace("'", "''") + "'"
    return values


def coding_report(folder, plan, rows, rejected):
    """Keep per-language scores distinct from the total and from FP32 runs."""
    data = []
    baseline = next(iter(plan["profiles"]))
    control = {(r["rep"],r["task"]):r for r in rows if r["profile"] == baseline}
    for name in plan["profiles"]:
        sub = [r for r in rows if r["profile"] == name]
        if not sub and name not in rejected:
            continue
        score = dict(profile=name, excluded=rejected.get(name, ""))
        for task in ("cpp", "py", "combined"):
            part = [r for r in sub if r["task"] == task or task == "combined"]
            n = sum(r["tokens"] for r in part)
            seconds = sum(r["decode_s"] for r in part)
            score[task+"_runs"] = len(part)
            score[task+"_tokens"] = n
            score[task+"_seconds"] = round(seconds, 3)
            score[task+"_tok_s"] = round(n/seconds, 6) if part else ""
            matched = [control.get((r["rep"], r["task"])) for r in part]
            score[task+"_gain_pct"] = (
                round(100*(sum(x["decode_s"] for x in matched)/seconds-1), 3)
                if part and all(matched) and baseline not in rejected and name not in rejected else "")
        data.append(score)
    ranked = bench.rank_profiles(plan, rows, rejected)
    places = {name: i for i, (_, name, _) in enumerate(ranked or [], 1)}
    for item in data:
        item["rank"] = places.get(item["profile"], "")
    unranked = len(data)+1
    data.sort(key=lambda x: x["rank"] or unranked)
    tmp = folder/"coding.tmp"
    with tmp.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(folder/"coding.csv")
    lines = ["", "Decode tok/s by language. C++ ranks first, Python breaks exact ties.",
             "Both tasks must pass. See recommendation.ps1 for the verified winner.",
             f"Gain compares matching passes with {baseline}.",
             "Rank  Profile                C++    C++ gain %     Python   Combined  Exclusion"]
    for item in data:
        lines.append(f"{item['rank']:>4}  {item['profile']:<16}"
                     f"{item['cpp_tok_s']:>11}{item['cpp_gain_pct']:>13}"
                     f"{item['py_tok_s']:>11}{item['combined_tok_s']:>11}  {item['excluded']}".rstrip())
    return lines


def disk_stats(log, cfg, result, drives):
    """Check actual policy, transfers, queue limits and phase diagnostics."""
    def records(key):
        return [fields(line) for line in re.findall(rf"\[K31-{key}\] ([^\r\n]+)", log)]

    def triple(s):
        a,b,c = map(float,s.split(","))
        if not (0 <= a <= b <= c and math.isfinite(c)):
            raise ValueError("Invalid disk percentiles")
        return a,b,c

    files, phases, data = records("FILE"), records("DISK"), records("DRIVE")
    names = ["prefill", "decode"]
    if ([x["phase"] for x in phases] != names or [x["phase"] for x in files] != ["startup", *names]
            or "a reader cannot open" in log or "equal shares" in log):
        raise ValueError("Incomplete disk diagnostics or mirror fallback")
    readers = list(map(int,cfg["K3_IO_READERS"].split(";")))
    depth = list(map(int,cfg["K3_IO_DEPTH"].split(";")))
    letters = ("FECD" if "model_dir" in cfg else "EFCD")[:len(readers)]
    if set(drives) != set(letters) or len(data) != 4*len(letters):
        raise ValueError("Unexpected active volumes")
    out = {}
    reason = ""
    for f in files:
        if (f["mib"] != cfg["K3_READ_MIB"] or int(f["calls"]) <= 0 or
                int(f["over16"] if int(f["mib"]) else f["capped"])):
            raise ValueError("Unexpected ReadFile size or missing samples")
        out.update({"file_"+f["phase"]+"_"+k:int(f[k]) for k in ("calls","capped","over16")})
    for phase in phases:
        label = phase["phase"]
        for key, param in dict(rows="K3_MIRROR_ROWS",hybrid="K3_IO_HYBRID",
                               balance="K3_IO_BALANCE",align64="K3_IO_ALIGN64",swap="K3_IO_SWAP_RANGES").items():
            if phase[key] != cfg[param]:
                raise ValueError("Wrong storage mode " + key)
        if int(phase["groups"]) <= 0 or not re.fullmatch("[0-9a-f]{16}",phase["route"]):
            raise ValueError("Missing route information")
        if not 0 <= int(phase["chosen"]) <= int(phase["eligible"]):
            raise ValueError("Invalid hybrid decisions")
        sub = [d for d in data if d["phase"] == label]
        expected = [(str(i),l+":",kind) for i,l in enumerate(letters) for kind in ("piece","whole")]
        if [(d["id"],d["drive"],d["kind"]) for d in sub] != expected:
            raise ValueError("Missing or reordered volume measurements")
        for d in sub:
            i = int(d["id"])
            if ((int(d["readers"]),int(d["depth"])) != (readers[i],depth[i])
                    or not 0 < int(d["peak"]) <= depth[i] or not 0 <= int(d["last"]) <= int(d["n"])):
                raise ValueError("Reader or depth mismatch for "+d["drive"])
            for metric in ("service_ms","arrival_ms","last_ms","gap_ms"):
                triple(d[metric])
            if int(phase["align64"]) == i+1 and d["kind"] == "piece" and label == "decode":
                if not int(d["cuts"]) or d["aligned"] != d["cuts"]:
                    reason = "64 KiB start alignment not achieved"
        if sum(int(d["last"]) for d in sub) != int(phase["split"]) or sum(
                int(d["n"]) for d in sub if d["kind"]=="whole") != int(phase["whole"]):
            raise ValueError("Missing final completions")
        for k in ("split_ms","whole_ms"):
            triple(phase[k])
        out.update({"disk_"+label+"_"+k:v for k,v in phase.items() if k != "phase"})
    pre,dec = phases
    rows = int(cfg["K3_MIRROR_ROWS"])
    if rows == 0:
        if int(pre["split"])+int(dec["split"]) or not int(dec["whole"]):
            raise ValueError("Whole reads inactive")
    elif not int(dec["split"]) or (rows < 0 and int(pre["whole"])+int(dec["whole"])):
        raise ValueError("Split reads inactive")
    elif rows > 0 and not int(pre["whole"]):
        raise ValueError("No large-step whole reads")
    # Fixed-depth calibration can issue fewer than 32 requests at every
    # layer. Only exempt probes with zero eligible hybrid decisions.
    probe_only = cfg.get("K3_DRAFT_PROBE_ROWS") and not int(dec["eligible"])
    if int(dec["hybrid"]) and not probe_only and not (int(dec["chosen"]) and int(dec["whole"])):
        reason = "No hybrid whole read completed during decode"
    if int(cfg["K3_READ_MIB"]) and not sum(int(x["capped"]) for x in files):
        reason = "No request reached the ReadFile cap"
    if cfg["K3_IO_BALANCE"] == "2":
        # Ignore prompt whole jobs that finished after the phase boundary.
        e,f = [float(d["gb"]) for d in data if d["kind"]=="piece" and d["phase"]=="decode"][:2]
        if abs(e-f) > .01*max(e,f):
            reason = "E/F split differs by over 1%"
    if abs(float(dec["wait_s"])*1000/result["tokens"]-result["wait_ms"]) > 1:
        raise ValueError("Read wait disagrees with decode clock")
    out.update(disk_ineligible=reason, volumes=json.dumps(data, separators=(",",":")))
    return out


def disk_report(folder, rows):
    lines = ["", "Storage by task. P50/P95/P99 in ms from submission through the last piece.",
             "Volume service, arrival, last-piece gap and throughput in drives.csv.",
             "Task  Profile          Wait ms/tok  Split ready ms          Whole ready ms         Chosen/eligible   Same routes"]
    data = []
    refs = {}
    for row in rows:
        meta = {k:row[k] for k in ("tag","task","profile","rep")}
        route = tuple(row["disk_"+ph+"_route"] for ph in ("prefill","decode"))
        same = refs.setdefault((row["rep"],row["task"]),route)==route
        dec = {k[12:]:v for k,v in row.items() if k.startswith("disk_decode_")}
        lines.append(f"{row['task']:<6}{row['profile']:<17}{float(dec['wait_s'])*1000/row['tokens']:11.2f}  "
                     f"{dec['split_ms']:<24}{dec['whole_ms']:<24}{dec['chosen']:>6}/{dec['eligible']:<10} {same}")
        busy = {}
        if "engine_log" in row:
            log = (folder/row["engine_log"]).read_text(encoding="utf-8",errors="replace")
            for phase,scope in (("prefill","prompt"),("decode","decode")):
                reads = re.search(rf"\[K3\] reads \(the {scope}\): ([^\r\n]+)",log)
                if reads:
                    busy[phase] = dict(re.findall(
                        r"([A-Z]:) [\d.]+ GB in \d+ reads, ([\d.]+) GB/s while reading",reads[1]))
        for d in json.loads(row["volumes"]):
            line = dict(meta,**d, same_routes=same,drive_busy_gbs=busy.get(d["phase"],{}).get(d["drive"],""))
            prefix = "disk_"+d["phase"]+"_"
            line.update({k[len(prefix):]:v for k,v in row.items() if k.startswith(prefix)})
            for k,v in tuple(line.items()):
                if k.endswith("_ms"):
                    for pct,num in zip((50,95,99),v.split(",")):
                        line[k[:-3]+"_p"+str(pct)+"_ms"]=num
                    del line[k]
            data.append(line)
    tmp = folder/"drives.tmp"
    with tmp.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(folder/"drives.csv")
    lines += ["", "ReadFile counts. Only the engine checkpoint and expert I/O paths are instrumented.",
              "Task  Profile           startup / prefill / decode    requests >16 MiB or capped calls"]
    for row in rows:
        key = "capped" if int(row["K3_READ_MIB"]) else "over16"
        counts = " / ".join(str(row["file_"+ph+"_"+key]) for ph in ("startup","prefill","decode"))
        lines.append(f"{row['task']:<6}{row['profile']:<18}{counts:<31}{key}")
    return lines


if __name__ == "__main__":
    try:
        raise SystemExit(bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
