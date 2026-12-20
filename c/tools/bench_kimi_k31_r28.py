"""Compare Kimi K3.1 DSpark policies against the r27.4 coding settings.

The default test runs six profiles on three tasks, then verifies all FP32
rows of the fastest eligible profile. Use --resume PATH to continue.
"""
import csv
import re
import subprocess
import sys

import bench_kimi_k31_r27 as bench


def policy(p="0.90", *, cost=0, head=0, lookup=0, adapt=0):
    return dict(K3_DRAFT_P=p, K3_DRAFT_COST=str(cost), K3_DRAFT_HEAD=str(head),
                K3_DRAFT_LOOKUP=str(lookup), K3_DRAFT_ADAPT=str(adapt), K3_DRAFT_STATS="1",
                K3_MX_KERNEL="D", K3_I4_ROWS="8", K3_IO_PER_DRIVE="4")


PROFILES = {
    "fixed": policy(),
    "adapt": policy(adapt=1),
    "cost90": policy(cost=1),
    "cost70": policy("0.70", cost=1),
    "lookup": policy("0.70", cost=1, lookup=1),
    "head": policy("0.70", cost=1, head=1),
}


def options(argv=None):
    return bench.options(argv, suite=sys.modules[__name__])


def check_build(exe, dll):
    if b"[K31-DEPTH]" not in exe or b"k3cu_draft_hidden" not in dll:
        raise ValueError("Use the r28 executable and CUDA DLL from the same package")


def fields(line):
    return dict(pair.split("=", 1) for pair in line.split())


def draft_stats(log, cfg, result):
    matches = re.findall(r"\[K31-COST\] ([^\r\n]+)", log)
    if len(matches) != 1 or "[K3-DRAFT] off:" in log:
        raise ValueError("Missing or interrupted DSpark policy")
    meta = fields(matches[0])
    for key in ("cost", "head", "lookup", "adapt"):
        if meta[key] != cfg["K3_DRAFT_" + key.upper()]:
            raise ValueError("DSpark policy mismatch for " + key)
    if meta["head"] == "1" and int(meta["scored"]) == 0:
        raise ValueError("No verified confidence-head scores")
    n = int(cfg["K3_DRAFT_MAX"])
    depth = [fields(line) for line in re.findall(r"\[K31-DEPTH\] ([^\r\n]+)", log)]
    if [int(d["k"]) for d in depth] != list(range(n+1)):
        raise ValueError("Missing or duplicate depth measurements")
    def total(key):
        return sum(int(d[key]) for d in depth)
    if (total("steps") != result["steps"] or total("kept") != result["kept"]
            or sum(int(d["steps"]) * int(d["k"]) for d in depth) != result["proposed"]
            or total("experts") != sum(result[k] for k in ("ready", "joined", "misses"))
            or result["steps"] + result["kept"] != result["tokens"] - result["eos"]):
        raise ValueError("Inconsistent draft depth totals")
    at = {}
    for source in ("dspark", "lookup"):
        m = re.search(rf"\[K31-JUDGED\] source={source} ([^\r\n]+)", log)
        pairs = [] if not m else re.findall(r"(\d+)/(\d+)", m[1])
        if len(pairs) != n:
            raise ValueError("Missing conditional acceptance measurements")
        for i, (hit, seen) in enumerate(pairs, 1):
            if int(hit)>int(seen) or (i>1 and int(seen)>int(pairs[i-2][0])):
                raise ValueError("Invalid conditional acceptance counts")
            at[f"{source}_{i}_hit"] = int(hit)
            at[f"{source}_{i}_seen"] = int(seen)
    if (sum(v for k, v in at.items() if k.endswith("_hit")) != result["kept"]
            or sum(v for k, v in at.items() if k.endswith("_seen")) != result["kept"]+total("rejected")):
        raise ValueError("Draft judgments disagree with accepted and rejected counts")
    return dict(**meta, **at, **{f"depth_{d['k']}_{k}": v for d in depth for k, v in d.items() if k != "k"})


def draft_report(folder, rows):
    """Keep long-form depth measurements in a separate spreadsheet-friendly file."""
    data = []
    for row in rows:
        for k in range(int(row["K3_DRAFT_MAX"])+1):
            prefix = f"depth_{k}_"
            entry = {key: row[key] for key in ("tag", "rep", "task", "profile")}
            entry["depth"] = k
            entry.update({key[len(prefix):]: val for key, val in row.items() if key.startswith(prefix)})
            data.append(entry)
    with (folder / "depths.tmp").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    (folder / "depths.tmp").replace(folder / "depths.csv")
    lines = ["", "DSpark diagnostics. Per-depth timing and I/O in depths.csv.",
             "Profile        Steps  Kept/Proposed  Tokens/step  Lookup wins/searches  Cold steps  P/Head Brier"]
    for name in dict.fromkeys(r["profile"] for r in rows):
        subset = [r for r in rows if r["profile"] == name]
        def total(key):
            return sum(int(r[key]) for r in subset)
        def brier(key):
            return sum(float(r[key])*int(r["scored"]) for r in subset) / total("scored")
        scores = f"{brier('p_brier'):.4f}/{brier('head_brier'):.4f}" if total("scored") else "-"
        lines.append(f"{name:<14} {total('steps'):5} {total('kept'):6}/{total('proposed'):<7} "
                     f"{1+total('kept')/total('steps'):10.3f} {total('selected'):12}/{total('searches'):<7} "
                     f"{total('cold'):10}  {scores}")
        for src in ("dspark", "lookup"):
            pairs = [(total(f"{src}_{i}_hit"), total(f"{src}_{i}_seen"))
                     for i in range(1, int(subset[0]["K3_DRAFT_MAX"])+1)]
            if pairs[0][1]:
                lines.append(f"  {src} accepted/judged by position   " + "  ".join(f"{h}/{n}" for h,n in pairs))
    return lines


if __name__ == "__main__":
    try:
        raise SystemExit(bench.main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
