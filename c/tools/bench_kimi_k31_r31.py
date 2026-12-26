"""Kimi K3.1 Pro r31. One C++20 and Python RAM comparison, including the
fixed DSpark controls, full finalist verification and cache replay.
RUN-R31-TESTS.cmd starts a session. RESUME-R31.cmd continues it.
"""
import copy
import csv
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import bench_kimi_k31_r27 as bench
import bench_kimi_k31_r30 as io
from bench_kimi_k31_r28 import fields

VERSION = "r31"


def cache(balance=0, policy=0, gb=20, reuse=True, fixed=False):
    cfg = dict(io.PROFILES["hybrid32"], K3_CACHE_BALANCE=str(balance),
               K3_CACHE_POLICY=str(policy), K3_CACHE_STATS="1", K3_READAHEAD_GB=str(gb),
               K3_RA_CACHE=str(int(reuse and gb > 0)))
    if fixed:
        cfg.update(K3_DRAFT_COST="0", K3_DRAFT_P="0.90")
    return cfg


PROFILES = {
    "stock": cache(),
    "noSpare": cache(reuse=False),
    "pool16": cache(gb=16),
    "pool8": cache(gb=8),
    "pool0": cache(gb=0),
    "reuse": cache(1),
    "wait": cache(2),
    "heat": cache(policy=1),
    "waitHeat": cache(2, 1),
    "wait16": cache(2, gb=16),
    "wait0": cache(2, gb=0),
    "fixed90": cache(fixed=True),
    "fixed90off": cache(fixed=True, reuse=False),
}
DEFAULT_PROFILES = list(PROFILES)
configure = io.configure


def options(argv=None, suite=None):
    args = bench.options(argv, suite=suite or sys.modules[__name__])
    if args.sweep:
        raise ValueError(f"Use named {args.version} profiles")
    if (not args.smoke and not args.screen and not args.check_logits and len(args.tasks)==2
            and len(args.profiles)>1 and args.profiles[0]!="stock"):
        raise ValueError(f"Start a ranked {args.version} comparison with --profiles stock ...")
    paths = [str(args.model), *args.mirrors.split(";")]
    if len(paths) != 4 or (sys.platform == "win32" and
            [PureWindowsPath(p).drive.upper() for p in paths] != ["E:", "F:", "C:", "D:"]):
        raise ValueError("Use four complete mirrors in E, F, C, D order")
    return args


def check_build(exe, dll):
    io.check_build(exe, dll)
    if any(x not in exe for x in (b"K3_CACHE_TRACE", b"K3_CACHE_POLICY", b"K3_CACHE_BALANCE", b"[K31-LAYER]")):
        raise ValueError("Use the r31 engine in the separate test folder")


def cache_stats(log, cfg, result):
    meta = re.findall(r"\[K31-CACHE\] ([^\r\n]+)", log)
    data = [fields(line) for line in re.findall(r"\[K31-LAYER\] ([^\r\n]+)", log)]
    if len(meta) != 1 or not data:
        raise ValueError("Missing or repeated cache measurements")
    meta = fields(meta[0])
    for key, name in dict(balance="K3_CACHE_BALANCE", policy="K3_CACHE_POLICY",
                          reuse="K3_RA_CACHE", ra_gb="K3_READAHEAD_GB").items():
        if float(meta[key]) != float(cfg[name]):
            raise ValueError("Cache configuration mismatch for " + key)
    pool, layers, base, total, steps, passes, moves = (
        int(meta[k]) for k in ("pool","layers","base","total","steps","passes","moves"))
    mode = int(meta["balance"])
    if (layers != 92 or [int(x["li"]) for x in data] != list(range(1,93)) or
            steps != result["steps"] or steps*layers != int(result["disk_decode_groups"]) or
            total != layers*base or passes != ((steps+3)//8 if mode else 0) or
            not 0 <= moves <= passes*layers or
            bool(pool) != (float(meta["ra_gb"]) > 0 and
                           (int(meta["reuse"]) or result["prompt"] >= 224))):
        raise ValueError("Cache step, pool or budget mismatch")
    live = []
    for layer in data:
        cap,gone,cut,n,miss,spare = (int(layer[k]) for k in ("cap","gone","cut","lookups","miss","spare"))
        if (min(gone,cut,miss,spare) < 0 or not 0 < cap-gone or miss+spare > n or
                not base*3//4 <= cap+cut <= base+base//2 or (not mode and cap+cut != base) or
                any(not 0 <= float(layer[k]) < math.inf for k in ("wait_s","value"))):
            raise ValueError("Invalid cache layer " + layer["li"])
        live.append(cap-gone)
    def summed(key):
        return sum(int(x[key]) for x in data)
    if (summed("cap")+summed("cut") != total or total-sum(live) != int(result["decode_lent"])
            or summed("lookups") != sum(result[k] for k in ("ready","joined","misses"))
            or summed("miss") != result["misses"] or summed("spare") != result["spare"]
            or abs(sum(float(x["wait_s"]) for x in data)-float(result["disk_decode_wait_s"])) > .001):
        raise ValueError("Layer totals disagree with native CPU, memory or storage counts")
    if mode and steps >= 32 and not moves:
        raise ValueError("No dynamic transfers during decode")
    return dict(cache_layers=json.dumps(data, separators=(",",":")), cache_min=min(live), cache_max=max(live),
                **{"cache_"+k:int(meta[k]) for k in ("pool","base","total","steps","passes","moves")})


def cache_report(folder, rows):
    lines = ["", "Expert cache by task. See layers.csv for each layer and coding.csv for speed.",
             "Task  Profile          Slots/layer  Pool  Moves    Spare     Misses   Wait s    Wall s"]
    tmp = folder/"layers.tmp"
    with tmp.open("w",encoding="utf-8",newline="") as out:
        writer = None
        for row in rows:
            span = f"{row['cache_min']}..{row['cache_max']}"
            lines.append(f"{row['task']:<6}{row['profile']:<16}{span:>11}{row['cache_pool']:6}"
                         f"{row['cache_moves']:7}{row['spare']:9}{row['misses']:11}"
                         f"{float(row['disk_decode_wait_s']):9.3f}{row['wall_s']:10.2f}")
            for layer in json.loads(row["cache_layers"]):
                item = {k:row[k] for k in ("tag","task","rep","profile","cache_base","cache_pool")}
                item.update(layer)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=item)
                    writer.writeheader()
                writer.writerow(item)
    tmp.replace(folder/"layers.csv")
    return lines


def context_prompt(count=250):
    orders = "\n".join(f"    {{ {i}, {100+i%13}, {1+i%19}, {'true' if i%3 else 'false'} }},"
                       for i in range(count))
    return ("Use these C++20 fixtures in the randomized order book regression below.\n"
            "struct Order { int id, price, quantity; bool buy; };\n"
            "constexpr Order input[] = {\n"+orders+"\n};\n"
            "Do not repeat the input array in your reply.\n").encode() + bench.prompt_bytes("cpp")


def validate_context(row, earlier):
    pre, dec = int(row["prefill_kv_cap"]), int(row["decode_kv_cap"])
    reason = row["cpu_ineligible"] or row["disk_ineligible"]
    if reason:
        raise bench.QualityError(reason)
    if (not 2048 < row["prompt"] < 4095 or pre != row["prompt"]+1 or dec <= 4096 or
            not row.get("cache_borrowed") or int(row["prefill_lent"]) or not int(row["decode_lent"])
            or not row["logits_sha256"]):
        raise bench.QualityError("Missing context, KV growth, slot return or FP32 evidence")
    if earlier and any(row[k]!=earlier[0][k] for k in ("prompt","tokens","eos","output_sha256","logits_sha256")):
        raise bench.QualityError("Long C++ prompt differs from stock (text or FP32)")


def export(folder, filename, data, keys):
    tmp = folder/(filename+".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(folder/(filename+".csv"))


def select(rows, name, contexts):
    stock = [r for r in rows if r["profile"]=="stock"]
    cand = [r for r in rows if r["profile"]==name]
    def time(part):
        return sum(x["prefill_s"]+x["decode_s"] for x in part)
    cpp = {r["rep"]:r["decode_s"] for r in stock if r["task"]=="cpp"}
    wins = sum(r["decode_s"]<cpp[r["rep"]] for r in cand if r["task"]=="cpp")
    gain = bench.throughput(cand,"cpp")/bench.throughput(stock,"cpp")-1
    total = time(stock)/time(cand)-1
    long = time(contexts[:1])/time(contexts[1:])-1
    # One long prompt is a regression guard. Only the paired runs rank decode.
    win = wins*2>len(cpp) and gain>0 and total>0 and long>=-0.05
    note = (f"Paired C++ wins for {name} {wins}/{len(cpp)}, throughput {gain:+.2%}. "
            f"Combined prefill + decode speed {total:+.2%}.\n"
            f"Long C++ check vs stock {long:+.2%} including FP32 capture. Text and logits matched.\n"
            "Require a majority of C++ wins, positive C++ and combined gains, "
            "and no more than 5% throughput loss on the long check.\n")
    return (name if win else "stock"), note


def finish(args, folder, plan, rows, rejected, tell):
    """Confirm the best non-stock challenger. Reconstruct the extra schedule
    from the verified first pass, including after an interrupted confirmation."""
    verify = args.verify_only
    quality = copy.copy(args)
    quality.check_logits = True
    keys = ("tag","profile","task","rep","tokens","prefill_s","first_token_s","decode_s",
            "tok_s","wall_s","read_gb_tok","wait_ms","cache_min","cache_max","cache_moves",
            "cache_borrowed","prefill_kv_cap","decode_kv_cap","prefill_lent","decode_lent",
            "output_sha256","logits_sha256")

    if plan["version"] in ("r32","r33","r34","r35"):
        keys+=("vram_used_gib","vram_free_gib","decode_end_free_gib","shared_layers",
               "overlap_calls","cpu_dense_gb","gpu_dense_gb","partial","replayed","router_wide")
    if plan["version"] in ("r33","r34","r35"):
        keys+=args.suite.COLUMNS

    def run(opts,job,cfg,earlier):
        if not verify:
            return bench.checked_run(opts,folder,job,cfg,earlier,tell)
        row = bench.saved_result(folder,job,cfg,opts.check_logits,earlier)
        if row is None:
            raise FileNotFoundError("Pending " + job[0])
        return row

    if "stock" in rejected:
        if verify and (folder/"recommendation.ps1").exists():
            raise ValueError("Saved recommendation has an excluded control")
        tell("Stock was excluded. No reliable paired comparison.")
        return None
    while ranked := bench.rank_profiles(plan,rows,rejected):
        name = next(item[1] for item in ranked if item[1]!="stock")
        profiles = {key:plan["profiles"][key] for key in ("stock",name)}
        initial = [r for r in rows if r["profile"] in profiles]
        pairs = initial.copy()
        count = plan["paired_passes"]
        more = []
        for rep in range(args.repeat+1,count+1):
            for task,limit in bench.CPP_TASKS.items():
                for key in (profiles if rep%2 else reversed(profiles)):
                    more.append((f"pair-{rep:02d}-{task}-{key}",rep,task,limit,key))
        long_jobs = [(f"context-{key}",0,"context",64,key) for key in profiles]
        bad = bench.previous_failures(folder,more+long_jobs)
        if bad:
            rejected.update(bad)
            if "stock" in bad:
                return None
            continue
        tell(f"Paired confirmation of stock and {name}, {count} passes including the matrix.")
        try:
            for job in more:
                key = job[-1]
                pairs.append(run(args,job,profiles[key],pairs))
                if not verify:
                    export(folder,"pairs",pairs,keys)
            if not verify:
                export(folder,"pairs",pairs,keys)
            contexts = []
            tell("Long C++ test with activation borrowing, KV growth and FP32 capture.")
            for job in long_jobs:
                key = job[-1]
                cfg = dict(profiles[key], K3_KV_MIN="4096", K3_KV_GEN="1")
                contexts.append(run(quality,job,cfg,contexts))
                if not verify:
                    export(folder,"context",contexts,keys)
            key, note = select(pairs,name,contexts)
            if plan["version"] in ("r32","r33","r34","r35"):
                note += args.suite.paired_note(pairs, name)
            if plan["version"]=="r33":
                diagnostic, batch_ok = args.suite.long_controls(quality,folder,plan,contexts,run,tell)
                note += diagnostic
                if not batch_ok:
                    key="stock"
                    note += "Keep stock because batched DSA failed independent verification.\n"
            tell(note.strip())
            checks = []
            tell(f"FP32 verification and route replay for {key}.")
            for job in bench.finalist_jobs(key,plan["version"]):
                earlier=checks
                if plan["version"]=="r35":
                    earlier=[*pairs,*checks]
                checks.append(run(quality,job,profiles[key],earlier))
            paired = dict(plan, profiles=profiles,
                          jobs=[[r[k] for k in ("tag","rep","task","limit","profile")] for r in pairs])
            if verify:
                with TemporaryDirectory() as tmp:
                    check = bench.write_recommendation(Path(tmp),paired,pairs,rejected,checks,selected=key,note=note)
                    if not check:
                        raise ValueError("Invalid paired ranking or incomplete finalist checks")
                    filename = "recommendation.ps1"
                    if (folder/filename).exists() and (folder/filename).read_bytes() != (Path(tmp)/filename).read_bytes():
                        raise ValueError("Saved recommendation differs from the verified results")
                tell(f"{key} verified all pairs, long C++ comparison and both full FP32 outputs.")
                return None
            return bench.write_recommendation(folder,paired,pairs,rejected,checks,selected=key,note=note)
        except bench.QualityError as err:
            if verify:
                raise
            rejected[key]=str(err)
            if key=="stock":
                return None
        except FileNotFoundError as err:
            if not verify or (folder/"recommendation.ps1").exists():
                raise
            tell(str(err))
            return None
    if verify and (folder/"recommendation.ps1").exists():
        raise ValueError("No complete matrix behind saved recommendation")
    return None


if __name__ == "__main__":
    try:
        raise SystemExit(bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
