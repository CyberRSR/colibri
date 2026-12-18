"""Run r27 Kimi K3.1 coding comparisons on a four-mirror Windows host.

Every run has its own engine process. Candidates are compared with the
r26.3 settings and r25 output/logit hashes. Speed runs omit FP32 dumps.
--check-logits checks every saved r25 FP32 hash too.
"""
import argparse
import csv
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE if (ENGINE / "docs").is_dir() else ENGINE.parent
SUITE = ROOT / "docs/experiments/kimi-k31-coding-r25"
R25 = runpy.run_path(str(SUITE / "bench.py"))
digest = R25["digest"]
TASKS = {"py": 1536, "ts": 1024, "sql": 2048}
BASE = dict(K3_PREFETCH="1", K3_PREFETCH_ROWS="8", K3_PREFETCH_TOP="8",
            K3_PREFETCH_LIMIT="64", K3_PREFETCH_ADAPT="1", K3_DRAFT_P="0.90",
            K3_DRAFT_MAX="7", K3_IO_ADAPT="1", K3_RA_CACHE="1",
            OMP_NUM_THREADS="28", K3_IO_PER_DRIVE="3")
# r26.3 is the reference. Candidate profiles change one pressure point at a time.
PROFILES = {
    "base": dict(K3_PREFETCH_ROWS="4", K3_PREFETCH_ADAPT="0"),
    "r27": {},
    "rows6": dict(K3_PREFETCH_ROWS="6"),
    "top6": dict(K3_PREFETCH_TOP="6"),
    "top12": dict(K3_PREFETCH_TOP="12"),
    "limit32": dict(K3_PREFETCH_LIMIT="32"),
    "limit96": dict(K3_PREFETCH_LIMIT="96"),
    "readers2": dict(K3_IO_PER_DRIVE="2"),
    "readers4": dict(K3_IO_PER_DRIVE="4"),
    "threads24": dict(OMP_NUM_THREADS="24"),
    "threads30": dict(OMP_NUM_THREADS="30"),
    "shared": dict(K3_SHARED_DECODE="1"),
}
DEFAULT_PROFILES = ["base", "r27", "rows6", "top6", "top12", "limit32", "limit96", "readers2", "readers4", "threads24", "threads30"]
SWEEPS = {
    "top": ("K3_PREFETCH_TOP", ["4", "6", "8", "12"]),
    "limit": ("K3_PREFETCH_LIMIT", ["32", "64", "96"]),
    "rows": ("K3_PREFETCH_ROWS", ["4", "6", "8"]),
    "threads": ("OMP_NUM_THREADS", ["20", "24", "28", "30", "32"]),
    "readers": ("K3_IO_PER_DRIVE", ["2", "3", "4"]),
    "draft-p": ("K3_DRAFT_P", ["0.88", "0.90", "0.92"]),
}
MIRRORS = r"F:\AI\Kimi-K3.1-Pro;C:\AI\Kimi-K3.1-Pro;D:\AI\Models\Kimi-K3.1-Pro"


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ENGINE / "kimi_k3.exe")
    p.add_argument("--model", type=Path, default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    p.add_argument("--draft", type=Path, help="Defaults to <model>-DSpark")
    p.add_argument("--cache", type=Path, help="Defaults to the model's existing k3_dense_cache.bin")
    p.add_argument("--mirrors", default=MIRRORS)
    p.add_argument("--splits", default="1.2;1.2;1.1;0.5", help="Initial weights in model and mirror order")
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=DEFAULT_PROFILES)
    p.add_argument("--sweep", choices=SWEEPS, help="Vary one setting of the first selected profile")
    p.add_argument("--repeat", type=int, default=1, help="Reverse profile order on even passes")
    p.add_argument("--check-logits", action="store_true", help="Write, hash and discard one FP32 dump at a time")
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    tasks.add_argument("--screen", action="store_true", help="320 MiniSQL tokens")
    tasks.add_argument("--smoke", action="store_true", help="32 Python tokens")
    p.add_argument("--resume", type=Path, help="Resume a session with exactly the same arguments")
    p.add_argument("--output", type=Path, default=ENGINE / "bench-r27", help="Parent for timestamped sessions")
    p.add_argument("--dry-run", action="store_true", help="Check files and print plan without starting the model")
    args = p.parse_args(argv)
    if args.repeat < 1 or len(set(args.profiles)) != len(args.profiles) or len(set(args.tasks)) != len(args.tasks):
        p.error("Repeat must be positive. Specify each task and profile once.")
    if not re.fullmatch(r"\d+(?:\.\d+)?(?:;\d+(?:\.\d+)?){3}", args.splits) or min(map(float, args.splits.split(";"))) <= 0:
        p.error("Supply four positive semicolon-separated mirror weights")
    args.exe = args.exe.resolve()
    args.model = args.model.resolve()
    args.draft = (args.draft or Path(str(args.model) + "-DSpark")).resolve()
    args.cache = (args.cache or args.model / "k3_dense_cache.bin").resolve()
    return args


def profiles(args):
    chosen = {name: {**BASE, **PROFILES[name]} for name in args.profiles}
    if not args.sweep:
        return chosen
    name = args.profiles[0]
    key, values = SWEEPS[args.sweep]
    first = chosen[name]
    return {name: first, **{f"{name}-{args.sweep}-{v}": {**first, key: v}
                           for v in values if v != first[key]}}


def jobs(args):
    tasks = {"py": 32} if args.smoke else {"sql": 320} if args.screen else {t: TASKS[t] for t in args.tasks}
    names = list(profiles(args))
    for rep in range(1, args.repeat + 1):
        for task, limit in tasks.items():
            for profile in (names if rep % 2 else reversed(names)):
                yield f"{rep:02d}-{task}-{profile}", rep, task, limit, profile


def reference(task, limit):
    if limit == 32:
        return None
    tag = "s0-sql" if limit == 320 else "fast-" + task
    with (SUITE / "results.csv").open(encoding="utf-8", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["tag"] == tag)


def environment(args, profile, folder, dump):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("K3_", "COLI_", "OMP_", "ROUTE_", "KIMI_"))
           and k not in ("SERVE", "SNAP", "KV_SLOTS", "LOGITS")}
    env.update(R25["DEFAULTS"])
    env.update(profile)
    env.update(K3_DRAFT=str(args.draft), K3_DIRS=args.mirrors, K3_MIRROR_SPLITS=args.splits,
               K3_DENSE_CACHE=str(args.cache), K3_DENSE_CACHE_RO="1", K3_PREFETCH_STATS="1",
               K3_WAIT_LAYERS="1", K3_DRAFT_LOG="0", K3_STAT_EVERY="64",
               COLI_USAGE=str(folder / "empty.usage"), K3_FILL="0", USAGE_SAVE="0")
    if args.check_logits:
        env["K3_LOGITS"] = str(dump)
    else:
        env.pop("K3_LOGITS_DECODE", None)
    return env


def preflight(args):
    binaries = [args.exe, *(args.exe.with_name(name) for name in ("coli_cuda.dll", "coli_cuda_k3.dll"))]
    for path in [*binaries, args.model / "config.json", args.model / "tokenizer.json",
                 args.draft / "config.json", args.draft / "model.safetensors", args.cache]:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty file {path}")
    exe_bytes = args.exe.read_bytes()
    if not all(token in exe_bytes for token in (b"K3_DENSE_CACHE_RO", b"[K31-PF]", b"K3_R27_DENSE_ROWS_8")):
        raise ValueError("Run this benchmark with the rebuilt r27 executable")
    dirs = [args.model] + [Path(d).resolve() for d in args.mirrors.split(";") if d]
    if len(set(dirs)) != 4 or len(dirs) != 4:
        raise ValueError("Provide four different model folders")
    shards = {p.name: p.stat().st_size for p in args.model.glob("*.safetensors")}
    if len(shards) != 188:
        raise ValueError(f"Expected 188 shards in {args.model}, got {len(shards)}")
    for mirror in dirs[1:]:
        if any(not (mirror / n).is_file() or (mirror / n).stat().st_size != sz for n, sz in shards.items()):
            raise ValueError(f"Missing or different size shard in {mirror}")
    return {p.name: digest(p) for p in binaries}


def machine():
    info = {}
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            info["free_ram_gib"] = round(status[2] / 2**30, 2)
    try:
        info["gpu_name_free_MiB_temp_C"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL).strip().replace("\n", " / ")
    except (OSError, subprocess.SubprocessError):
        info["gpu_name_free_MiB_temp_C"] = "unavailable"
    return info


def check_idle(exe):
    if os.name == "nt":
        listing = subprocess.check_output(["tasklist.exe", "/FI", f"IMAGENAME eq {exe.name}", "/FO", "CSV", "/NH"],
                                          timeout=15)
        if b'"' + exe.name.lower().encode("ascii") + b'",' in listing.lower():
            raise ValueError(f"{exe.name} is already running. Stop the model server before benchmarking.")


def parse(log, raw, cfg, task, limit, dump=None):
    """Reject incomplete runs, CPU fallbacks and unsupported settings."""
    def match(pattern):
        found = re.search(pattern, log)
        if not found:
            raise ValueError(f"Missing engine statistic {pattern[:48]}")
        return found

    data, sep, footer = raw.rpartition(b"TUNE decode: ")
    m = re.fullmatch(rb"(\d+) tokens in ([\d.]+)s\s*", footer)
    if not sep or not data.strip() or not m:
        raise ValueError("No complete output or timing footer")
    tokens, elapsed = int(m[1]), float(m[2])
    eos = "[K3] eos" in log
    if not 0 < tokens <= limit or (tokens < limit and not eos) or elapsed <= 0:
        raise ValueError("Incomplete generation")
    match(r"188 of 188 shard files.*cut into 4 piece\(s\)")
    match(r"\[K3\] dense cache: \d+ matrices, [\d.]+ GB read from")
    match(r"\[K3-CUDA\] dense \(run\): [1-9]\d* matmuls")
    expert_lines = re.findall(r"\[K3-CUDA\] experts: ([^\r\n]+)", log)
    if not expert_lines:
        raise ValueError("Missing engine statistic [K3-CUDA] experts")
    disabled = next((line for line in expert_lines if line.startswith("off (")), None)
    if disabled is not None:
        reason = disabled[5:].split(" --", 1)[0].strip()
        raise ValueError(f"K3 CUDA expert tier disabled: {reason}")
    runtime = next((line for line in expert_lines
                    if re.match(r"[1-9]\d* of the prompt's routed experts on the GPU", line)), None)
    if runtime is None:
        raise ValueError(f"Missing runtime K3 CUDA expert statistic, got: {expert_lines[0]}")
    match(r"K3_RA_CACHE: up to [1-9]\d*")
    match(rf"expert readers: {4*int(cfg['K3_IO_PER_DRIVE'])} on 4 device")
    match(rf"spinning team: {int(cfg['OMP_NUM_THREADS'])} threads")
    draft = match(r"\[K3-DRAFT\] on: .*probability is ([\d.]+) .*at most (\d+) a step")
    if float(draft[1]) != float(cfg["K3_DRAFT_P"]) or draft[2] != cfg["K3_DRAFT_MAX"]:
        raise ValueError("DSpark settings mismatch")
    prompt = int(match(rf"\[K3\] prompt: (\d+) tokens \| ngen {limit} \| temp 0\.00")[1])
    prefill = float(match(r"prefill done in ([\d.]+)s")[1])
    startup, tokenize, first = map(float, match(
        r"\[K31-TIME\] startup_s=([\d.]+) tokenize_s=([\d.]+) first_token_s=([\d.]+)").groups())
    steps, kept, drafts = map(int, match(
        rf"\[K3-DRAFT\] run: {tokens} tokens in (\d+) steps .*?; (\d+) of (\d+) drafts stood").groups())
    cpu, wait = map(int, match(r"a decode token: .*routed experts computed (\d+), waiting for reads (\d+)").groups())
    rss = float(match(r"\[K3\] time: .*RSS ([\d.]+) GB")[1])
    reads = match(r"\[K3\] reads \(the decode\): (.+)")[1]
    drives = {name: float(v) for name, v in re.findall(r"([A-Z]): ([\d.]+) GB in \d+ reads", reads)}
    if len(drives) != 4 or not all(drives.values()):
        raise ValueError("Expected read counters for four drives")
    adjusted = int(match(r"\[K31-IO\] cumulative: ([1-9]\d*) adjusted reads")[1])
    ready, spare, joined, misses, used, unused, wasted, cancelled = match(
        r"decode lookups: (\d+) ready \((\d+) spare\), (\d+) in flight, (\d+) misses\. Prefetch: "
        r"(\d+) used, (\d+) unused reads \(([\d.]+) GB\), (\d+) cancelled unread").groups()
    pf = dict(pair.split("=") for pair in match(r"\[K31-PF\] (.+)")[1].split())
    for name in ("enabled", "rows", "top", "limit", "adapt"):
        key = "K3_PREFETCH" if name == "enabled" else "K3_PREFETCH_" + name.upper()
        if pf[name] != cfg[key]:
            raise ValueError(f"Unexpected {key}")
    stats = {k: int(pf[k]) for k in ("batches", "wide", "adaptive", "capped", "retries", "refilled", "issued")}
    if bool(stats["adaptive"]) != (cfg["K3_PREFETCH_ADAPT"] == "1"):
        raise ValueError("Adaptive scheduling did not match the selected profile")
    if bool(stats["batches"]) != (cfg["K3_PREFETCH"] == "1"):
        raise ValueError("Prediction did not match the selected profile")
    rows = list(map(int, pf["experts_1to8"].split(",")))
    if len(rows) != 8 or sum(rows) != int(ready) + int(joined) + int(misses):
        raise ValueError("Incomplete expert histogram")
    logits_hash = ""
    if dump is not None:
        if dump.stat().st_size != (prompt + tokens - int(eos)) * 163840 * 4:
            raise ValueError("Wrong number of FP32 logit rows")
        logits_hash = digest(dump)
    return dict(tokens=tokens, prompt=prompt, eos=int(eos), startup_s=startup, tokenize_s=tokenize,
                prefill_s=prefill, first_token_s=first, decode_s=elapsed, tok_s=round(tokens / elapsed, 5),
                cpu_experts_ms=cpu, wait_ms=wait, read_gb_tok=round(sum(drives.values()) / tokens, 4),
                **{f"read_{k}_gb": v for k, v in sorted(drives.items())}, rss_gb=rss, steps=steps,
                kept=kept, proposed=drafts, used=int(used), unused=int(unused), unused_gb=float(wasted),
                cancelled=int(cancelled), ready=int(ready), spare=int(spare), joined=int(joined),
                misses=int(misses), adjusted=adjusted, **stats, mean_ms=float(pf["mean_ms"]),
                **{f"expert_rows_{i}": v for i, v in enumerate(rows, 1)},
                output_sha256=hashlib.sha256(data).hexdigest(), logits_sha256=logits_hash)

def validate(row, task, limit, earlier):
    """Compare full and 320-token runs to published hashes, smoke to its local first run."""
    ref = reference(task, limit)
    if ref:
        if (row["tokens"], row["prompt"], row["eos"]) != tuple(int(ref[k]) for k in ("tokens", "prompt_tokens", "eos")):
            raise ValueError(f"{task} sequence length differs from r25")
    else:
        ref = next((r for r in earlier if r["task"] == task), None)
    if ref:
        for key in ("output_sha256", "logits_sha256"):
            if row[key] and row[key] != ref[key]:
                raise ValueError(f"{task} {key} mismatch, got {row[key]}, expected {ref[key]}")


def save_report(folder, plan, rows, status):
    def write(path, data):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)

    mode = "QUALITY / FP32" if plan["check_logits"] else "SPEED / NO LOGIT DUMP"
    lines = [f"Kimi K3.1 Pro r27   {mode}   {status}   {len(rows)}/{len(plan['jobs'])}",
             f"Session {folder.name}   generated {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "RAM bandwidth assumption 75 GB/s   mirror weights " + plan["splits"],
             "Reference hashes: r25 results.csv (32-token smoke uses first local run).",
             "Local baseline: first profile on this r27 build. Decode times exclude startup/prefill.",
             *[f"{name}  {value}" for name, value in plan["hashes"].items()], ""]
    for name, cfg in plan["profiles"].items():
        lines.append(name + "   " + " ".join(f"{k}={v}" for k, v in cfg.items()))
    lines += ["", "Pass Task Profile            Tok    tok/s    sec   Wait ms   GB/tok    RSS GB   Used/Unused   Refilled  Hash"]
    for row in rows:
        lines.append(f"{row['rep']:>4} {row['task']:<4} {row['profile']:<17} {row['tokens']:>5} "
                     f"{row['tok_s']:8.4f} {row['decode_s']:7.1f} {row['wait_ms']:8} {row['read_gb_tok']:9.3f} "
                     f"{row['rss_gb']:9.1f} {row['used']:7}/{row['unused']:<7} {row['refilled']:7}  OK")
    lines += ["", "Matched runs only. Gain = total baseline seconds / total candidate seconds - 1.",
              "Profile              pairs     tokens    tok/s     gain      wait ms/tok    GB/tok"]
    first = next(iter(plan["profiles"]))
    refs = {(r["rep"], r["task"]): r for r in rows if r["profile"] == first}
    for name in plan["profiles"]:
        sub = [r for r in rows if r["profile"] == name and (r["rep"], r["task"]) in refs]
        if not sub:
            continue
        n = sum(r["tokens"] for r in sub)
        t = sum(r["decode_s"] for r in sub)
        base = sum(refs[r["rep"], r["task"]]["decode_s"] for r in sub)
        wait = sum(r["tokens"] * r["wait_ms"] for r in sub) / n
        read = sum(r["tokens"] * r["read_gb_tok"] for r in sub) / n
        lines.append(f"{name:<21}{len(sub):4} {n:10} {n/t:9.4f} {100*(base/t-1):+8.2f}% {wait:13.1f} {read:11.3f}")
    if plan["check_logits"]:
        lines += ["", "Timing includes the FP32 dump. Use speed runs to select settings."]
    if status != "COMPLETE":
        lines += ["", "Partial run. See progress.log for the current stage or exception."]
    write(folder / "summary.log", "\n".join(lines) + "\n")
    if rows:
        with (folder / "results.tmp").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (folder / "results.tmp").replace(folder / "results.csv")


def write_recommendation(folder, plan, rows):
    """Emit launcher assignments for the fastest complete hash-validated profile."""
    if not rows:
        return
    first = next(iter(plan["profiles"]))
    base_keys = {(r["rep"], r["task"]) for r in rows if r["profile"] == first}
    candidates = []
    for name in plan["profiles"]:
        sub = [r for r in rows if r["profile"] == name]
        if {(r["rep"], r["task"]) for r in sub} != base_keys:
            continue
        seconds = sum(r["decode_s"] for r in sub)
        tokens = sum(r["tokens"] for r in sub)
        candidates.append((tokens / seconds, name, sub))
    if not candidates:
        return
    rate, winner, sub = max(candidates, key=lambda x: x[0])
    cfg = plan["profiles"][winner]
    def get(key, default):
        return cfg.get(key, default)
    lines = [
        "# Generated by bench_kimi_k31_r27.py after complete hash-validated runs.",
        f"# Winner: {winner}; weighted decode speed {rate:.4f} tok/s.",
        "# Copy these values into c/tools/start_kimi_k31_pro_4090.ps1 after review.",
        f"$Threads = {get('OMP_NUM_THREADS', '28')}",
        f"$IoPerDrive = {get('K3_IO_PER_DRIVE', '3')}",
        f"$PrefetchRows = {get('K3_PREFETCH_ROWS', '8')}",
        f"$PrefetchLimit = {get('K3_PREFETCH_LIMIT', '64')}",
        f"$PrefetchAdapt = {get('K3_PREFETCH_ADAPT', '1')}",
        f"$PrefetchTop = {get('K3_PREFETCH_TOP', '8')}",
        f"$DraftP = {get('K3_DRAFT_P', '0.90')}",
        f"$DraftMax = {get('K3_DRAFT_MAX', '7')}",
        f"$MirrorSplits = '{plan['splits']}'",
        "",
        "# Direct engine environment values for the same profile",
    ]
    for key in ("K3_PREFETCH", "K3_PREFETCH_ROWS", "K3_PREFETCH_TOP", "K3_PREFETCH_LIMIT",
                "K3_PREFETCH_ADAPT", "K3_DRAFT_P", "K3_DRAFT_MAX", "K3_IO_PER_DRIVE",
                "K3_IO_ADAPT", "K3_RA_CACHE", "OMP_NUM_THREADS", "K3_SHARED_DECODE"):
        if key in cfg:
            lines.append(f"$env:{key} = '{cfg[key]}'")
    lines += ["", f"# Profiles tested: {', '.join(plan['profiles'])}"]
    (folder / "recommendation.ps1").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "recommendation.txt").write_text(
        f"winner={winner}\nweighted_tok_s={rate:.4f}\n"
        f"tokens={sum(r['tokens'] for r in sub)}\n"
        f"recommendation_ps1={folder / 'recommendation.ps1'}\n", encoding="utf-8")

def execute(args, folder, job, cfg, tell):
    tag, rep, task, limit, profile = job
    attempt = 1
    while (folder / f"{tag}-{attempt}.log").exists():
        attempt += 1
    prefix = f"{tag}-{attempt}"
    log = folder / (prefix + ".log")
    out = folder / (prefix + ".out")
    dump = folder / (prefix + ".f32")
    prompt = folder / (task + ".txt")
    raw = R25["prompt_text"](task).encode("utf-8")
    if not prompt.exists():
        prompt.write_bytes(raw)
    if prompt.read_bytes() != raw or dump.exists() or out.exists():
        raise ValueError(f"Unexpected data in {folder}")
    if args.check_logits and shutil.disk_usage(folder).free < (limit + 512) * 655360 + 500_000_000:
        raise ValueError("Insufficient free space for the next logit dump")
    check_idle(args.exe)
    info = machine()
    tell(f"START {tag} {info}   engine log {log.name}")
    env = environment(args, cfg, folder, dump)
    cmd = [str(args.exe), str(args.model), "--chat", "--prompt-file", str(prompt), "--ngen", str(limit)]
    start = time.monotonic()
    with log.open("xb") as err, out.open("xb") as output:
        with subprocess.Popen(cmd, cwd=args.exe.parent, env=env, stdin=subprocess.DEVNULL,
                              stdout=output, stderr=subprocess.PIPE) as proc:
            try:
                for line in proc.stderr:
                    err.write(line)
                    err.flush()
                    if b"[tok " in line or b"prefill done" in line or b"init done" in line:
                        tell(tag + " " + line.decode("utf-8", errors="replace").strip())
                rc = proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
    if rc:
        raise ValueError(f"{tag} engine exit {rc}. Check {log.name}")
    wall = round(time.monotonic() - start, 3)
    row = parse(log.read_text(encoding="utf-8", errors="replace"), out.read_bytes(), cfg,
                task, limit, dump if args.check_logits else None)
    return dict(tag=tag, rep=rep, task=task, profile=profile, limit=limit, **cfg, **row,
                wall_s=wall, **info, engine_log=log.name), dump


def main(args):
    chosen = profiles(args)
    schedule = list(jobs(args))
    parent = args.output.resolve()
    if args.resume:
        folder = args.resume.resolve()
        plan_path = folder / "plan.json"
        if not plan_path.is_file():
            raise ValueError("No plan.json in the selected session")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = parent / (stamp + ("-quality" if args.check_logits else "-speed"))
        plan_path = folder / "plan.json"
    print(f"r27: {len(schedule)} runs, {', '.join(chosen)}, weights {args.splits}", flush=True)
    hashes = preflight(args)
    plan = dict(profiles=chosen, jobs=[list(j) for j in schedule], hashes=hashes, splits=args.splits,
                model=str(args.model), mirrors=args.mirrors, draft=str(args.draft), cache=str(args.cache),
                check_logits=args.check_logits, ram_bandwidth_gbs_assumed=75,
                prompts={t: hashlib.sha256(R25["prompt_text"](t).encode()).hexdigest() for t in TASKS})
    if args.dry_run:
        for tag, _, _, limit, _ in schedule:
            print(f"{tag}  {limit} tokens")
        print("Preflight passed. No model started.")
        return
    if args.resume:
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Plan mismatch. Use the same options and binaries as the original session.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Summary: {folder / 'summary.log'}\nProgress: {folder / 'progress.log'}", flush=True)

    def tell(message):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        with (folder / "progress.log").open("a", encoding="utf-8") as f:
            print(line, file=f)
        print(line, flush=True)

    rows = []
    with (folder / "session.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            save_report(folder, plan, rows, "RUNNING")
            for i, job in enumerate(schedule, 1):
                tag, _, task, limit, profile = job
                done = folder / (tag + ".json")
                if done.exists():
                    row = json.loads(done.read_text(encoding="utf-8"))
                    if (row["tag"] != tag or row["profile"] != profile or
                            bool(row["logits_sha256"]) != args.check_logits):
                        raise ValueError(f"Inconsistent saved result {tag}")
                    validate(row, task, limit, rows)
                    tell(f"[{i}/{len(schedule)}] SKIP verified {tag}")
                else:
                    tell(f"[{i}/{len(schedule)}] {tag}")
                    row, dump = execute(args, folder, job, chosen[profile], tell)
                    try:
                        validate(row, task, limit, rows)
                    except ValueError:
                        dump.with_suffix(".failed.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                        raise
                    tmp = done.with_suffix(".partial")
                    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
                    tmp.replace(done)
                    if args.check_logits:
                        dump.unlink()
                    tell(f"OK {tag}  {row['tokens']} tokens  {row['tok_s']:.4f} tok/s  "
                         f"wait {row['wait_ms']} ms/tok  reads {row['read_gb_tok']:.3f} GB/tok  "
                         f"wide {row['wide']}  refilled {row['refilled']}  hashes OK")
                rows.append(row)
                save_report(folder, plan, rows, "RUNNING")
            save_report(folder, plan, rows, "COMPLETE")
            write_recommendation(folder, plan, rows)
            tell("COMPLETE. Share summary.log and results.csv from this session.")
        except (KeyboardInterrupt, Exception) as e:
            tell(f"STOPPED {type(e).__name__} {e}")
            save_report(folder, plan, rows, "STOPPED")
            raise


if __name__ == "__main__":
    try:
        main(options())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
