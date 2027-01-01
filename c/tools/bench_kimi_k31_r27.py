"""Run r27 Kimi K3.1 coding comparisons on a four-mirror Windows host.

Every run has its own engine process. Candidates are compared with the
r26.3 settings and r25 output/logit hashes. Speed runs omit FP32 dumps.
--check-logits checks every saved r25 FP32 hash too.
"""
import argparse
import copy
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
CPP_VERSION = "r30-cpp"
PAIRED_VERSIONS = ("r31", "r32", "r33", "r34", "r35")
CPP_VERSIONS = (CPP_VERSION, *PAIRED_VERSIONS)
CPP_SUITE = SUITE.parent / "kimi-k31-coding-r30"
CPP_TASKS = {"cpp": 2048, "py": TASKS["py"]}


def task_limits(version):
    return CPP_TASKS if version in CPP_VERSIONS else TASKS


def prompt_bytes(task):
    if task in ("mid40","half40","wide40"):
        from bench_kimi_k31_r31 import context_prompt
        return context_prompt({"mid40":18,"half40":56,"wide40":127}[task])
    if task in ("cpp38","probe38"):
        from bench_kimi_k31_r38 import PROMPTS
        return PROMPTS[task]
    if task in ("context","long39"):
        from bench_kimi_k31_r31 import context_prompt
        return context_prompt()
    if task == "cpp":
        return (CPP_SUITE / "cpp.txt").read_text(encoding="utf-8").rstrip("\r\n").encode("utf-8")
    return R25["prompt_text"](task).encode("utf-8")


def cpp_reference(limit):
    refs = json.loads((CPP_SUITE / "cpp-reference.json").read_text(encoding="utf-8"))
    if refs["prompt_sha256"] != hashlib.sha256(prompt_bytes("cpp")).hexdigest():
        raise ValueError("C++ prompt differs from the r29.1 reference")
    ref = refs["runs"][str(limit)]
    if (ref["tokens"] <= 0 or ref["tokens"] > limit or ref["eos"] not in (0,1) or
            (ref["tokens"] < limit and not ref["eos"]) or ref["prompt_tokens"] <= 0 or
            ref["logit_rows"] != ref["tokens"] + ref["prompt_tokens"] - ref["eos"] or
            ref["bytes"] <= 0 or len(ref["blocks"]) != (ref["bytes"]+255)//256 or
            any(not re.fullmatch("[0-9a-f]{64}", ref[key]) for key in ("output_sha256", "logits_sha256"))):
        raise ValueError("Incomplete C++ reference")
    return ref


BASE = dict(K3_PREFETCH="1", K3_PREFETCH_ROWS="8", K3_PREFETCH_TOP="8",
            K3_PREFETCH_LIMIT="64", K3_PREFETCH_ADAPT="1", K3_DRAFT_P="0.90",
            K3_DRAFT_MAX="7", K3_IO_ADAPT="1", K3_RA_CACHE="1",
            OMP_NUM_THREADS="28", K3_IO_PER_DRIVE="3")
# "base" is the historical r25 prefetch control. Keep its meaning for saved plans.
# "r27" uses r26.3's adaptive prefetch on the r27 host.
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
LEGACY_PROFILES = list(PROFILES)[:-1]
PROFILES["control"] = dict(K3_I4_ROWS="4", K3_MX_KERNEL="A", K3_IO_PER_DRIVE="4")
for kernel in "ABCDEFG":
    PROFILES[kernel] = dict(K3_I4_ROWS="8", K3_MX_KERNEL=kernel, K3_IO_PER_DRIVE="4")
DEFAULT_PROFILES = ["control", *"ABCDEFG"]
SWEEPS = {
    "top": ("K3_PREFETCH_TOP", ["4", "6", "8", "12"]),
    "limit": ("K3_PREFETCH_LIMIT", ["32", "64", "96"]),
    "rows": ("K3_PREFETCH_ROWS", ["4", "6", "8"]),
    "threads": ("OMP_NUM_THREADS", ["20", "24", "28", "30", "32"]),
    "readers": ("K3_IO_PER_DRIVE", ["2", "3", "4"]),
    "draft-p": ("K3_DRAFT_P", ["0.88", "0.90", "0.92"]),
}
MIRRORS = r"F:\AI\Kimi-K3.1-Pro;C:\AI\Kimi-K3.1-Pro;D:\AI\Models\Kimi-K3.1-Pro"


def options(argv=None, *, suite=None):
    p = argparse.ArgumentParser(description=suite.__doc__ if suite else __doc__)
    presets = suite.PROFILES if suite else PROFILES
    version = getattr(suite, "VERSION", "r28" if suite else "r27")
    limits = task_limits(version)
    p.add_argument("--exe", type=Path, default=ENGINE / "kimi_k3.exe")
    p.add_argument("--model", type=Path, default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    p.add_argument("--draft", type=Path, help="Defaults to <model>-DSpark")
    p.add_argument("--cache", type=Path, help="Defaults to the model's existing k3_dense_cache.bin")
    p.add_argument("--mirrors", default=MIRRORS)
    p.add_argument("--splits", default="1.2;1.2;1.1;0.5", help="Initial weights in model and mirror order")
    p.add_argument("--profiles", nargs="+", choices=presets,
                   default=getattr(suite, "DEFAULT_PROFILES", list(presets)) if suite else DEFAULT_PROFILES)
    p.add_argument("--sweep", choices=SWEEPS, help="Vary one setting of the first selected profile")
    p.add_argument("--repeat", type=int, default=1, help="Reverse profile order on even passes")
    p.add_argument("--check-logits", action="store_true", help="Write, hash and discard one FP32 dump at a time")
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument("--tasks", nargs="+", choices=limits, default=list(limits))
    tasks.add_argument("--screen", action="store_true",
                       help="320 C++ tokens" if version in CPP_VERSIONS else "320 MiniSQL tokens")
    tasks.add_argument("--smoke", action="store_true",
                       help="32 tokens per language" if version in CPP_VERSIONS else "32 Python tokens")
    p.add_argument("--resume", type=Path, help="Restore the original schedule from this session's plan.json")
    p.add_argument("--verify-only", action="store_true", help="Recheck saved runs without launching the model")
    p.add_argument("--output", type=Path, default=ENGINE / ("bench-" + version),
                   help="Parent for timestamped sessions")
    p.add_argument("--dry-run", action="store_true", help="Check files and print plan without starting the model")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(argv)
    args.suite = suite
    args.version = version
    flags = {s.split("=")[0] for s in argv if s.startswith("--")}
    if args.verify_only and not args.resume:
        p.error("--verify-only requires --resume")
    if args.resume:
        # Reconstruct only known CLI choices, never run a command from a saved plan.
        # main compares every generated setting, prompt and executable hash again.
        plan = json.loads((args.resume / "plan.json").read_text(encoding="utf-8"))
        if version in CPP_VERSIONS and plan.get("version") != version:
            p.error(f"Resume a {version} session. Older sessions require their original release.")
        schedule = plan["jobs"]
        if not schedule:
            p.error("Empty saved schedule")
        if "--repeat" not in flags:
            args.repeat = max(j[1] for j in schedule)
        if not flags.intersection(("--smoke", "--screen", "--tasks")):
            args.smoke = schedule[0][3] == 32
            args.screen = schedule[0][3] == 320
            args.tasks = list(dict.fromkeys(j[2] for j in schedule))
        if not args.check_logits:
            args.check_logits = plan["check_logits"]
        if "--profiles" not in flags:
            names = list(plan["profiles"])
            if not args.sweep and len(names)>1 and names[0] in presets:
                args.sweep = next((s for s in SWEEPS if names[1].startswith(names[0] + "-" + s + "-")), None)
            args.profiles = names[:1] if args.sweep else names
            if not all(name in presets for name in args.profiles):
                p.error("For a sweep include the original --sweep name")
        for key in ("model", "draft", "cache", "mirrors", "splits"):
            if "--" + key not in flags:
                setattr(args, key, Path(plan[key]) if key in ("model", "draft", "cache") else plan[key])
        if any(task not in limits for task in args.tasks):
            p.error("Unknown task in saved schedule")
    if args.repeat < 1 or len(set(args.profiles)) != len(args.profiles) or len(set(args.tasks)) != len(args.tasks):
        p.error("Repeat must be positive. Specify each task and profile once.")
    if not re.fullmatch(r"\d+(?:\.\d+)?(?:;\d+(?:\.\d+)?){3}", args.splits) or min(map(float, args.splits.split(";"))) <= 0:
        p.error("Supply four positive semicolon-separated mirror weights")
    args.exe = args.exe.resolve()
    args.model = args.model.resolve()
    args.draft = (args.draft or Path(str(args.model) + "-DSpark")).resolve()
    args.cache = (args.cache or args.model / "k3_dense_cache.bin").resolve()
    # Original r27..r27.2 hosts always ran A/8. Keep their saved plan
    # byte-for-byte compatible. Their hash is still checked on every resume.
    args.legacy = (args.exe.is_file() and b"K3_MX_KERNEL" not in args.exe.read_bytes())
    if args.legacy and not suite and not args.resume and "--profiles" not in flags:
        args.profiles = LEGACY_PROFILES
    return args


def profiles(args):
    extra = {} if args.legacy else dict(K3_I4_ROWS="8", K3_MX_KERNEL="A")
    presets = args.suite.PROFILES if args.suite else PROFILES
    chosen = {name: {**BASE, **extra, **presets[name]} for name in args.profiles}
    if getattr(args.suite, "VERSION", "") in CPP_VERSIONS:
        args.suite.configure(args, chosen)
    if not args.sweep:
        return chosen
    name = args.profiles[0]
    key, values = SWEEPS[args.sweep]
    first = chosen[name]
    return {name: first, **{f"{name}-{args.sweep}-{v}": {**first, key: v}
                           for v in values if v != first[key]}}


def jobs(args):
    limits = task_limits(args.version)
    screen = "cpp" if args.version in CPP_VERSIONS else "sql"
    if args.smoke:
        tasks = dict.fromkeys(limits, 32) if args.version in CPP_VERSIONS else {"py": 32}
    elif args.screen:
        tasks = {screen: 320}
    else:
        tasks = {t: limits[t] for t in args.tasks}
    names = list(profiles(args))
    for rep in range(1, args.repeat + 1):
        for task, limit in tasks.items():
            for profile in (names if rep % 2 else reversed(names)):
                yield f"{rep:02d}-{task}-{profile}", rep, task, limit, profile


def reference(task, limit):
    if task in ("cpp38","probe38","long39","wide40","half40","mid40"):
        return None
    if task == "cpp":
        return cpp_reference(limit)
    if limit == 32:
        return None
    tag = "s0-sql" if limit == 320 else "fast-" + task
    with (SUITE / "results.csv").open(encoding="utf-8", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["tag"] == tag)


def environment(args, profile, folder, dump):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("K3_", "COLI_", "OMP_", "ROUTE_", "KIMI_"))
           and k not in ("SERVE", "SNAP", "KV_SLOTS", "LOGITS", "K36_EFC")}
    env.update(R25["DEFAULTS"])
    env.update(profile)
    env.pop("model_dir",None)
    env.update(K3_DRAFT=str(args.draft), K3_DIRS=profile.get("K3_DIRS", args.mirrors),
               K3_MIRROR_SPLITS=profile.get("K3_MIRROR_SPLITS", args.splits),
               K3_DENSE_CACHE=str(args.cache), K3_DENSE_CACHE_RO="1", K3_PREFETCH_STATS="1",
               K3_WAIT_LAYERS="1", K3_DRAFT_LOG="0", K3_STAT_EVERY="64",
               COLI_USAGE=str(folder / "empty.usage"), K3_FILL="0", USAGE_SAVE="0")
    if args.check_logits:
        env["K3_LOGITS"] = str(dump)
        env["K3_DRAFT_LOG"] = "1"
        env["K3_CHAT_IDS"] = "1"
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
    if args.suite:
        args.suite.check_build(exe_bytes, binaries[-1].read_bytes())
    if not all(token in exe_bytes for token in (b"K3_DENSE_CACHE_RO", b"[K31-PF]", b"K3_R27_DENSE_ROWS_8")):
        raise ValueError("Run this benchmark with the rebuilt r27 executable")
    if any("K3_MX_KERNEL" in cfg for cfg in profiles(args).values()) and (
            b"K3_MX_KERNEL" not in exe_bytes or b"K3_I4_ROWS" not in exe_bytes):
        raise ValueError("The kernel matrix needs r27.3 or later. Resume r27.2 with its original host.")
    ways = max(reader_team(cfg)[0] for cfg in profiles(args).values())
    dirs = [args.model] + [Path(d).resolve() for d in args.mirrors.split(";") if d][:ways-1]
    if len(set(dirs)) != ways or (ways==4 and args.mirrors.count(";") != 2):
        raise ValueError(f"Provide {ways} different model folders")
    if getattr(args, "full_tiles", False):
        from k34_full import check_dirs
        check_dirs(dirs,drives=getattr(args,"tile_drives",4),compact=getattr(args,"compact",False))
        return {p.name: digest(p) for p in binaries}
    shards = {p.name: p.stat().st_size for p in args.model.glob("*.safetensors")}
    if len(shards) != 188:
        raise ValueError(f"Expected 188 shards in {args.model}, got {len(shards)}")
    for mirror in dirs[1:]:
        if any(not (mirror / n).is_file() or (mirror / n).stat().st_size != sz for n, sz in shards.items()):
            raise ValueError(f"Missing or different size shard in {mirror}")
    if "swapEF" in args.profiles:
        for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
            if digest(dirs[0]/name) != digest(dirs[1]/name):
                raise ValueError("Different E/F model metadata for swapEF: " + name)
        if any(int((dirs[0]/n).stat().st_mtime) != int((dirs[1]/n).stat().st_mtime) for n in shards):
            raise ValueError("swapEF needs matching shard timestamps for the E dense cache")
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


def check_spare_cache(log, spare_hits):
    # k31_spare_step only prints K3_RA_CACHE when it allocates the pool.
    # Large prompts initialize it in k3_ra_start. Require both the pool
    # and direct evidence of decode reuse when the banner is absent.
    if re.search(r"\[K3\] K3_RA_CACHE: up to [1-9]\d* idle read-ahead slots", log):
        return
    if int(spare_hits)>0 and re.search(r"\[K3\] read ahead: [1-9]\d* experts in a pool of [1-9]\d* slots", log):
        return
    raise ValueError("Missing K3_RA_CACHE initialization or active spare-cache hits")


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
    ways, readers = reader_team(cfg)
    if cfg.get("K3_TILE_FULL"):
        match(rf"\[K34-FULL\] 188 checkpoint headers on drive 4, 82432 experts cut into {ways} piece\(s\)")
    else:
        match(rf"188 of 188 shard files.*cut into {ways} piece\(s\)")
    match(r"\[K3\] dense cache: \d+ matrices, [\d.]+ GB read from")
    match(r"\[K3-CUDA\] dense \(run\): [1-9]\d* matmuls")
    if "K3_MX_KERNEL" in cfg:
        match(rf"\[K31-CPU\] mx={cfg['K3_MX_KERNEL']} i4_rows={cfg['K3_I4_ROWS']}\b")
    if cfg.get("K3_SHARED_DECODE") == "1" and "K3_VRAM_STATS" not in cfg:
        match(r"\[K31-SHARED\] run: [1-9]\d* overlapped layer calls")
    if "failed on the GPU" in log or "the device failed" in log:
        raise ValueError("CUDA fallback during generation")
    expert_lines = re.findall(r"\[K3-CUDA\] experts: ([^\r\n]+)", log)
    if not expert_lines:
        raise ValueError("Missing engine statistic [K3-CUDA] experts")
    disabled = next((line for line in expert_lines if line.startswith("off (")), None)
    if disabled is not None:
        reason = disabled[5:].split(" --", 1)[0].strip()
        raise ValueError(f"K3 CUDA expert tier disabled: {reason}")
    runtime = next((line for line in expert_lines
                    if re.match(r"[1-9]\d* of the prompt's routed experts on the GPU", line)), None)
    cpu_only=cfg.get("K3_PROMPT_CPU")=="1" and "[K40] upload=0 min_rows=0 tail=0 cpu_only=1" in log
    short=int(cfg.get("K3_PROMPT_CUTOFF",0))>0 and "[K40-CPU] 0 GiB" in log
    if runtime is None and not (cpu_only or short):
        raise ValueError(f"Missing runtime K3 CUDA expert statistic, got: {expert_lines[0]}")
    match(rf"expert readers: {readers} on {ways} device")
    if "K3_CPU_STATS" in cfg:
        match(r"spinning team: [1-9]\d* threads")
    else:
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
    if len(drives) != ways or not all(drives.values()):
        raise ValueError(f"Expected read counters for {ways} drives")
    adjusted = int(match(r"\[K31-IO\] cumulative: (\d+) adjusted reads")[1])
    if not adjusted and cfg.get("K3_MIRROR_ROWS") != "0":
        raise ValueError("Split controller did not warm up")
    ready, spare, joined, misses, used, unused, wasted, cancelled = match(
        r"decode lookups: (\d+) ready \((\d+) spare\), (\d+) in flight, (\d+) misses\. Prefetch: "
        r"(\d+) used, (\d+) unused reads \(([\d.]+) GB\), (\d+) cancelled unread").groups()
    if cfg.get("K3_RA_CACHE","1") == "1":
        check_spare_cache(log, spare)
    elif int(spare) or "K3_RA_CACHE: up to" in log:
        raise ValueError("Unexpected use of idle prompt slots")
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
    result = dict(tokens=tokens, prompt=prompt, eos=int(eos), startup_s=startup, tokenize_s=tokenize,
                prefill_s=prefill, first_token_s=first, decode_s=elapsed, tok_s=round(tokens / elapsed, 5),
                cpu_experts_ms=cpu, wait_ms=wait, read_gb_tok=round(sum(drives.values()) / tokens, 4),
                **{f"read_{k}_gb": v for k, v in sorted(drives.items())}, rss_gb=rss, steps=steps,
                kept=kept, proposed=drafts, used=int(used), unused=int(unused), unused_gb=float(wasted),
                cancelled=int(cancelled), ready=int(ready), spare=int(spare), joined=int(joined),
                misses=int(misses), adjusted=adjusted, **stats, mean_ms=float(pf["mean_ms"]),
                **{f"expert_rows_{i}": v for i, v in enumerate(rows, 1)},
                output_sha256=hashlib.sha256(data).hexdigest(), logits_sha256=logits_hash)
    if "K3_DRAFT_STATS" in cfg:
        from bench_kimi_k31_r28 import draft_stats
        result.update(draft_stats(log, cfg, result))
    if "K3_CPU_STATS" in cfg:
        from bench_kimi_k31_r29 import cpu_stats
        result.update(cpu_stats(log, cfg, result))
    if "K3_IO_STATS" in cfg:
        from bench_kimi_k31_r30 import disk_stats
        result.update(disk_stats(log, cfg, result, drives))
    if "K3_CACHE_STATS" in cfg:
        from bench_kimi_k31_r31 import cache_stats
        result.update(cache_stats(log, cfg, result))
        if task == "context":
            result["cache_borrowed"] = sum(map(int,re.findall(r"cache lends (\d+) slots until it ends",log)))
    if "K3_VRAM_STATS" in cfg:
        from bench_kimi_k31_r32 import placement_stats
        result.update(placement_stats(log, cfg, result))
    if "K3_CHAIN_LAYERS" in cfg:
        from bench_kimi_k31_r33 import chain_stats
        result.update(chain_stats(log, cfg, result))
    if "K3_TILE_EXTRA" in cfg:
        from bench_kimi_k31_r35 import layer_stats
        result.update(layer_stats(log,cfg,result))
    if "K3_TILE_STATS" in cfg:
        from bench_kimi_k31_r34 import layout_stats
        result.update(layout_stats(log,cfg,result))
    return result


def reader_team(cfg):
    if "K3_IO_READERS" in cfg:
        sizes = list(map(int, cfg["K3_IO_READERS"].split(";")))
        return len(sizes), sum(sizes)
    return 4, 4*int(cfg["K3_IO_PER_DRIVE"])


def validate(row, task, limit, earlier):
    """Compare against the task's published reference, including short C++ runs."""
    if row.get("chain_ineligible"):
        raise QualityError(row["chain_ineligible"])
    if row.get("vram_ineligible"):
        raise QualityError(row["vram_ineligible"])
    if task == "context":
        from bench_kimi_k31_r31 import validate_context
        if "K3_VRAM_STATS" in row:
            from bench_kimi_k31_r32 import check_context
            check_context(row)
        return validate_context(row, earlier)
    ref = reference(task, limit)
    if task == "py" and limit == 32 and "K3_CPU_STATS" in row:
        from bench_kimi_k31_r29 import SMOKE
        ref = SMOKE
    if ref:
        if (row["tokens"], row["prompt"], row["eos"]) != tuple(int(ref[k]) for k in ("tokens", "prompt_tokens", "eos")):
            raise QualityError(f"{task} sequence length differs from the reference")
    else:
        ref = next((r for r in earlier if r["task"] == task), None)
    if row.get("cpu_ineligible"):
        raise QualityError(row["cpu_ineligible"])
    if row.get("disk_ineligible"):
        raise QualityError(row["disk_ineligible"])
    if "K3_IO_STATS" in row and row.get("K3_DRAFT_COST") == "0":
        for prev in earlier:
            if (prev["task"] == task and prev.get("K3_DRAFT_COST") == "0" and
                    prev.get("K3_DRAFT_P") == row.get("K3_DRAFT_P") and
                    any(prev[k] != row[k] for k in ("disk_prefill_route","disk_decode_route"))):
                raise QualityError("Different expert routes in the fixed DSpark comparison")
    if row.get("K3_DRAFT_CURVE","0") != "0":
        from bench_kimi_k31_r35 import check_routes
        check_routes(row,earlier)
    if not row["output_sha256"]:
        raise ValueError(f"{task} has no output digest")
    if ref:
        for key in ("output_sha256", "logits_sha256"):
            if row[key] and row[key] != ref[key]:
                raise QualityError(f"{task} {key} mismatch, got {row[key]}, expected {ref[key]}")


class PlacementChanged(ValueError):
    """The driver selected a different VRAM layout before prefill."""


class QualityError(ValueError):
    """A complete generation failed the reference check."""


def saved_result(folder, job, cfg, check_logits, earlier):
    """Verify cached results against their original output, log and requested job."""
    tag, rep, task, limit, profile = job
    done = folder / (tag + ".json")
    if not done.exists():
        return None
    row = json.loads(done.read_text(encoding="utf-8"))
    expected = dict(tag=tag, rep=rep, task=task, limit=limit, profile=profile, **cfg)
    if (any(row.get(k) != v for k, v in expected.items()) or
            bool(row["logits_sha256"]) != check_logits or
            not re.fullmatch(re.escape(tag) + r"-[1-9]\d*\.log", row["engine_log"])):
        raise ValueError(f"Inconsistent saved result {tag}")
    log = folder / row["engine_log"]
    if (folder / (task + ".txt")).read_bytes() != prompt_bytes(task):
        raise ValueError(f"Different prompt for {tag}")
    parsed = parse(log.read_text(encoding="utf-8", errors="replace"),
                   log.with_suffix(".out").read_bytes(), cfg, task, limit)
    for key, value in parsed.items():
        # Early r36 runs saved the enable request status only. Reconstruct
        # the volume flags from that same checked engine log on resume.
        if key in ("bypass_storage","bypass_flags") and key not in row:
            row[key]=value
        if key != "logits_sha256" and row.get(key) != value:
            raise ValueError(f"Saved {key} disagrees with {log.name} or its output")
    if check_logits and task != "context" and "K3_CACHE_STATS" in cfg and digest(log.with_suffix(".routes")) != row.get("trace_sha256"):
        raise ValueError("Saved cache trace differs from " + tag)
    if check_logits and "K3_TILE_EXTRA" in cfg and tag.startswith("verify-"):
        if digest(log.with_suffix(".f32")) != row["logits_sha256"]:
            raise ValueError("Saved FP32 dump differs from " + tag)
    validate(row, task, limit, earlier)
    return row


def save_report(folder, plan, rows, status, rejected=None):
    def write(path, data):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)

    mode = "QUALITY / FP32" if plan["check_logits"] else "SPEED / NO LOGIT DUMP"
    version = plan.get("version", "r27")
    lines = [f"Kimi K3.1 Pro {version}   {mode}   {status}   {len(rows)}/{len(plan['jobs'])}",
             f"Session {folder.name}   generated {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "RAM bandwidth assumption 75 GB/s   base mirror weights " + plan["splits"],
             "C++ reference r29.1, Python reference r25, Python smoke r28.1." if version in CPP_VERSIONS else
             "Reference hashes: r25 results.csv " + ("(32-token smoke uses r28.1)." if version == "r29"
                                                       else "(32-token smoke uses first local run)."),
             "First profile is the local baseline. " + ("stock uses r34 tile16 with kernel I and adaptive draft cost." if version == "r35"
                                                        else "stock uses r33 chain48 with the same page policy as challengers." if version == "r34"
                                                        else "stock uses r32.1 autoI." if version == "r33"
                                                        else "stock uses r31.1 settings." if version == "r32"
                                                        else "stock uses r30.1 settings." if version == "r31"
                                                        else "stock uses r29.1 settings." if version == CPP_VERSION
                                                        else "stock uses r28.1 settings." if version == "r29"
                                                        else "fixed uses r27.4 settings." if version == "r28"
                                                        else "base uses r25 prefetch, r27 uses r26.3 prefetch."),
             "Decode times exclude startup and prefill.",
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
    if rejected:
        lines += ["", "Excluded after failed verification (including earlier attempts):"]
        lines += [f"{name}   {reason}" for name, reason in rejected.items()]
    if status not in ("COMPLETE", "FINISHED WITH EXCLUSIONS"):
        lines += ["", "Partial run. See progress.log for the current stage or exception."]
    if version in CPP_VERSIONS and (rows or rejected):
        from bench_kimi_k31_r30 import coding_report
        lines += coding_report(folder, plan, rows, rejected or {})
    if version in ("r28", "r29", *CPP_VERSIONS) and rows:
        from bench_kimi_k31_r28 import draft_report
        lines += draft_report(folder, rows)
    if version in ("r29", *CPP_VERSIONS) and rows:
        from bench_kimi_k31_r29 import cpu_report
        lines += cpu_report(folder, rows)
    if version in CPP_VERSIONS and rows:
        from bench_kimi_k31_r30 import disk_report
        lines += disk_report(folder, rows)
    if version in PAIRED_VERSIONS and rows:
        from bench_kimi_k31_r31 import cache_report
        lines += cache_report(folder, rows)
    if version in ("r32","r33","r34","r35") and rows:
        from bench_kimi_k31_r32 import placement_report
        lines += placement_report(folder, rows)
    if version in ("r33","r34","r35") and rows:
        from bench_kimi_k31_r33 import chain_report
        lines += chain_report(folder, rows)
    if version in ("r34","r35") and rows:
        from bench_kimi_k31_r34 import layout_report
        lines += layout_report(folder,rows)
    if version=="r35" and rows:
        from bench_kimi_k31_r35 import layer_report
        lines += layer_report(folder,rows)
    write(folder / "summary.log", "\n".join(lines) + "\n")
    if rows:
        with (folder / "results.tmp").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        (folder / "results.tmp").replace(folder / "results.csv")


def rank_profiles(plan, rows, rejected):
    """Rank complete matched speed runs only. Diagnostics never contribute time."""
    rejected = rejected or {}
    version = plan.get("version")
    limits = task_limits(version)
    if plan["check_logits"] or not rows:
        return None
    expected = {tuple(j) for j in plan["jobs"] if j[-1] not in rejected}
    eligible = [r for r in rows if r["profile"] not in rejected]
    actual = {(r["tag"], r["rep"], r["task"], r["limit"], r["profile"]) for r in eligible}
    if (expected != actual or len(actual) != len(eligible) or
            {t for _, _, t, _, _ in actual} != set(limits) or
            any(n != limits[t] for _, _, t, n, _ in actual)):
        return None
    base_keys = {(r["rep"], r["task"]) for r in eligible}
    candidates = []
    for name in plan["profiles"]:
        if name in rejected:
            continue
        sub = [r for r in eligible if r["profile"] == name]
        if {(r["rep"], r["task"]) for r in sub} != base_keys:
            return None
        for row in sub:
            validate(row, row["task"], row["limit"], [])
            if row["logits_sha256"] or any(row.get(k) != v for k, v in plan["profiles"][name].items()):
                return None
        score = throughput(sub, "cpp" if version in CPP_VERSIONS else None)
        candidates.append((score, name, sub))
    if len(candidates) < 2:
        return None
    if version in CPP_VERSIONS:
        return sorted(candidates, key=lambda x: (-x[0], -throughput(x[2], "py")))
    return sorted(candidates, key=lambda x: -x[0])


def throughput(rows, task=None):
    sub = [r for r in rows if task is None or r["task"] == task]
    return sum(r["tokens"] for r in sub) / sum(r["decode_s"] for r in sub) if sub else 0.0


def write_recommendation(folder, plan, rows, rejected, checks, *, selected=None, note=""):
    """Require a separate full FP32 pass on each task for the winner."""
    ranked = rank_profiles(plan, rows, rejected)
    if not ranked:
        return None
    choice = next((r for r in ranked if r[1] == selected), None) if selected else ranked[0]
    if not choice:
        return None
    rate, winner, sub = choice
    label = "Paired selection" if selected else "Fastest eligible"
    cfg = plan["profiles"][winner]
    version = plan.get("version", "r27.3")
    limits = task_limits(version)
    if len(checks) != len(limits) or {r["task"] for r in checks} != set(limits):
        return None
    for row in checks:
        if (row["profile"] != winner or row["limit"] != limits[row["task"]] or not row["logits_sha256"]
                or any(row.get(k) != v for k, v in cfg.items())):
            return None
        validate(row, row["task"], row["limit"], [])
    values = dict(Threads=cfg["OMP_NUM_THREADS"], IoPerDrive=cfg["K3_IO_PER_DRIVE"],
                  MirrorSplits="'" + plan["splits"] + "'", Prefetch=cfg["K3_PREFETCH"],
                  PrefetchRows=cfg["K3_PREFETCH_ROWS"], PrefetchTop=cfg["K3_PREFETCH_TOP"],
                  PrefetchLimit=cfg["K3_PREFETCH_LIMIT"], PrefetchAdapt=cfg["K3_PREFETCH_ADAPT"],
                  PrefetchStats="1", IoAdapt=cfg["K3_IO_ADAPT"], ReadAheadCache=cfg["K3_RA_CACHE"],
                  DraftP=cfg["K3_DRAFT_P"], DraftMax=cfg["K3_DRAFT_MAX"], DraftAdapt=cfg.get("K3_DRAFT_ADAPT", "0"),
                  SharedDecode=cfg.get("K3_SHARED_DECODE", "0"),
                  MxKernel=cfg.get("K3_MX_KERNEL", "A"), I4Rows=cfg.get("K3_I4_ROWS", "8"))
    if version in ("r28", "r29", *CPP_VERSIONS):
        values.update(DraftCost=cfg["K3_DRAFT_COST"], DraftHead=cfg["K3_DRAFT_HEAD"],
                      DraftLookup=cfg["K3_DRAFT_LOOKUP"], DraftStats="1")
    if version in ("r29", *CPP_VERSIONS):
        from bench_kimi_k31_r29 import PS_FLAGS
        values.update({k:cfg[v] for k,v in PS_FLAGS.items()})
    if version in CPP_VERSIONS:
        from bench_kimi_k31_r30 import disk_flags
        values.update(disk_flags(cfg,plan))
    if version in PAIRED_VERSIONS:
        values.update(ReadAheadGB=cfg["K3_READAHEAD_GB"], CacheBalance=cfg["K3_CACHE_BALANCE"],
                      CachePolicy=cfg["K3_CACHE_POLICY"], CacheStats=cfg["K3_CACHE_STATS"])
    if version in ("r32","r33","r34","r35"):
        from bench_kimi_k31_r32 import PS_FLAGS as VRAM_FLAGS
        values.update({k:cfg[v] for k,v in VRAM_FLAGS.items()})
    if version in ("r33","r34","r35"):
        from bench_kimi_k31_r33 import PS_FLAGS as CHAIN_FLAGS
        values.update({k:cfg[v] for k,v in CHAIN_FLAGS.items()})
    if version in ("r34","r35"):
        values.update(EarlyPages=cfg["K3_EARLY_PAGES"], TileStats=cfg["K3_TILE_STATS"],
                      TileRoot="'"+cfg.get("K3_TILE_ROOT","")+"'")
    if version == "r35":
        values.update(TileExtra="'"+cfg["K3_TILE_EXTRA"]+"'", TileKernel=cfg["K3_TILE_KERNEL"],
                      DraftCurve=cfg["K3_DRAFT_CURVE"])
    flags = " ".join(f"-{k} {v}" for k, v in values.items())
    metric = "C++ " if version in CPP_VERSIONS else ""
    lines = [
        f"# {label} {metric}profile {winner} at {rate:.4f} tok/s. Output and FP32 hashes matched.",
        f"# From an extracted {version} or newer package, dot-source this file, then run",
        r"# & .\tools\start_kimi_k31_pro_4090.ps1 @KimiSettings -NoFill",
        "$KimiSettings = @{",
        *[f"    {k} = " + (f"'{v}'" if k == "MxKernel" else v) for k, v in values.items()],
        "}",
    ]
    (folder / "recommendation.ps1").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if version in CPP_VERSIONS:
        control = next(iter(plan["profiles"]))
        base_rows = [r for r in rows if r["profile"] == control]
        gain = ""
        if control not in rejected:
            gain = f"C++ throughput vs {control} {100*(rate/throughput(base_rows,'cpp')-1):+.2f}%\n"
        scores = (f"{label} C++ profile {winner}   {rate:.4f} tok/s\n"
                  f"{gain}"
                  f"Python {throughput(sub, 'py'):.4f} tok/s   Combined {throughput(sub):.4f} tok/s"
                  f"   {sum(r['tokens'] for r in sub)} tokens\n"
                  "Separate FP32 and output verification passed for C++ and Python.\n")
    else:
        scores = (f"Fastest eligible profile {winner}   {rate:.4f} tok/s   {sum(r['tokens'] for r in sub)} tokens\n"
                  "Separate FP32 and output verification passed for Python, TypeScript and MiniSQL.\n")
    result = (scores + note +
              f"Excluded profiles {', '.join(rejected) or 'none'}\n"
              f"PowerShell from {version} or newer\n& .\\tools\\start_kimi_k31_pro_4090.ps1 {flags} -NoFill\n")
    (folder / "recommendation.txt").write_text(result, encoding="utf-8")
    return result

def mismatch_detail(task, limit, output):
    """Localize the mismatch without storing the original generated programs."""
    if task == "cpp":
        ref = cpp_reference(limit)
    else:
        path = SUITE.parent / "kimi-k31-coding-r27" / "output-blocks.json"
        if limit != TASKS[task] or not path.is_file():
            return ""
        ref = json.loads(path.read_text(encoding="utf-8"))[task]
        if ref["sha256"] != reference(task, limit)["output_sha256"]:
            return ""
    data = output.read_bytes().rpartition(b"TUNE decode: ")[0]
    for i, expected in enumerate(ref["blocks"]):
        begin = i * 256
        if hashlib.sha256(data[begin:begin + 256]).hexdigest() != expected:
            return f"First different output block at bytes {begin}..{begin+255} (zero based)"
    return f"Expected {ref['bytes']} bytes, observed {len(data)}"


def previous_failures(folder, schedule):
    rejected = {}
    for tag, _, task, limit, profile in schedule:
        for path in folder.glob(tag + "-*.failed.json"):
            if not re.fullmatch(re.escape(tag) + r"-\d+\.failed\.json", path.name):
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["tag"] != tag or row["profile"] != profile:
                raise ValueError(f"Inconsistent failure record {path.name}")
            rejected[profile] = path.name
    return rejected


def checked_run(args, folder, job, cfg, earlier, tell):
    tag, _, task, limit, profile = job
    row = saved_result(folder, job, cfg, args.check_logits, earlier)
    if row is not None:
        tell(f"SKIP verified {tag}")
        return row
    row, dump = execute(args, folder, job, cfg, tell)
    try:
        validate(row, task, limit, earlier)
    except QualityError as exc:
        failed = dump.with_suffix(".failed.json")
        failed.write_text(json.dumps(row, indent=2), encoding="utf-8")
        detail = mismatch_detail(task, limit, dump.with_suffix(".out")) if "output_sha256" in str(exc) and task != "context" else ""
        tell(f"REJECTED {tag} {exc}. {detail}. See {failed.name}")
        raise
    if "trace_sha256" in row:
        from k31_cache_replay import analyze
        analyze(folder, row)
    done = folder / (tag + ".json")
    tmp = done.with_suffix(".partial")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    tmp.replace(done)
    if args.check_logits and not (getattr(args,"version",None)=="r35" and tag.startswith("verify-")):
        dump.unlink()
    tell(f"OK {tag}  {row['tokens']} tokens  {row['tok_s']:.4f} tok/s  "
         f"wait {row['wait_ms']} ms/tok  reads {row['read_gb_tok']:.3f} GB/tok  "
         f"wide {row['wide']}  refilled {row['refilled']}  hashes OK")
    return row


def finalist_jobs(name, version=None):
    limits = task_limits(version)
    order = limits if version in CPP_VERSIONS else ("sql", "py", "ts")
    return [(f"verify-{task}-{name}", 0, task, limits[task], name) for task in order]


def verify_winner(args, folder, plan, rows, rejected, tell):
    quality = copy.copy(args)
    quality.check_logits = True
    while ranked := rank_profiles(plan, rows, rejected):
        name = ranked[0][1]
        checks = []
        tell(f"FP32 verification of {name}. Diagnostic times are excluded.")
        save_report(folder, plan, rows, "VERIFYING " + name, rejected)
        try:
            for job in finalist_jobs(name, plan.get("version")):
                checks.append(checked_run(quality, folder, job, plan["profiles"][name], checks, tell))
        except QualityError as exc:
            rejected[name] = str(exc)
            continue
        return write_recommendation(folder, plan, rows, rejected, checks)
    return None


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
    raw = prompt_bytes(task)
    if not prompt.exists():
        prompt.write_bytes(raw)
    if prompt.read_bytes() != raw or dump.exists() or out.exists():
        raise ValueError(f"Unexpected data in {folder}")
    prompt_bound = 8192 if task in ("context","wide40","half40","mid40") else 512
    if args.check_logits and shutil.disk_usage(folder).free < (limit + prompt_bound) * 655360 + 500_000_000:
        raise ValueError("Insufficient free space for the next logit dump")
    check_idle(args.exe)
    info = machine()
    tell(f"START {tag} {info}   engine log {log.name}")
    env = environment(args, cfg, folder, dump)
    if env.pop("K39_WAVES",None)=="1":
        env["K3_WAVE_TRACE"]=str(log.with_suffix(".waves"))
    if args.check_logits and "K3_CACHE_STATS" in cfg and task != "context":
        env["K3_CACHE_TRACE"] = str(log.with_suffix(".routes"))
    cmd = [str(args.exe), cfg.get("model_dir",str(args.model)), "--chat", "--prompt-file", str(prompt), "--ngen", str(limit)]
    start = time.monotonic()
    with log.open("xb") as err, out.open("xb") as output:
        with subprocess.Popen(cmd, cwd=args.exe.parent, env=env, stdin=subprocess.DEVNULL,
                              stdout=output, stderr=subprocess.PIPE) as proc:
            try:
                for line in proc.stderr:
                    err.write(line)
                    err.flush()
                    if getattr(args,"require_shared",None) and line.startswith(b"[K32-PLAN]"):
                        selected=re.search(rb"\btriples=(\d+)\b",line)
                        if selected and int(selected[1])!=args.require_shared:
                            raise PlacementChanged(f"{tag}: expected {args.require_shared} shared layers, got {int(selected[1])}")
                    if getattr(args,"version",None) in ("r34","r35") and b"[K31-PAGES] ordinary allocation fallback" in line:
                        raise args.suite.PagesUnavailable(line.decode().strip())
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
    if "K3_CACHE_TRACE" in env:
        row["trace_sha256"] = digest(log.with_suffix(".routes"))
    return dict(tag=tag, rep=rep, task=task, profile=profile, limit=limit, **cfg, **row,
                wall_s=wall, **info, engine_log=log.name), dump


def main(args):
    chosen = profiles(args)
    schedule = list(jobs(args))
    parent = args.output.resolve()
    version = args.version
    limits = task_limits(version)
    full_speed = (not args.check_logits and not args.smoke and not args.screen
                  and len(chosen)>1 and set(args.tasks)==set(limits))
    if args.resume:
        folder = args.resume.resolve()
        plan_path = folder / "plan.json"
        if not plan_path.is_file():
            raise ValueError("No plan.json in the selected session")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        suffix = "-quality" if args.check_logits else "-speed"
        if version in CPP_VERSIONS and not full_speed and not args.check_logits:
            suffix = "-diagnostic"
        folder = parent / (stamp + suffix)
        plan_path = folder / "plan.json"
    print(f"{version}: {len(schedule)} runs, {', '.join(chosen)}, weights {args.splits}", flush=True)
    hashes = preflight(args)
    if version in ("r34","r35"):
        args.suite.check_tiles(args,chosen)
        if any(c["K3_TILE_ROOT"] for c in chosen.values()):
            verifier=args.exe.with_name("test_k31_decode.exe")
            hashes[verifier.name]=digest(verifier)
    plan = dict(profiles=chosen, jobs=[list(j) for j in schedule], hashes=hashes, splits=args.splits,
                model=str(args.model), mirrors=args.mirrors, draft=str(args.draft), cache=str(args.cache),
                check_logits=args.check_logits, ram_bandwidth_gbs_assumed=75,
                prompts={t: hashlib.sha256(prompt_bytes(t)).hexdigest() for t in limits})
    if version in CPP_VERSIONS:
        from bench_kimi_k31_r29 import SMOKE
        plan["ranking"] = ["cpp", "py"]
        plan["references"] = {}
        for task, limit in dict.fromkeys((j[2], j[3]) for j in schedule):
            ref = SMOKE if task == "py" and limit == 32 else reference(task, limit)
            plan["references"][task] = {key: ref[key] for key in ("output_sha256","logits_sha256")}
    if args.suite:
        plan["version"] = version
    if version in PAIRED_VERSIONS and full_speed:
        plan["context_sha256"] = hashlib.sha256(prompt_bytes("context")).hexdigest()
        plan["paired_passes"] = max(3, args.repeat)
        if version=="r33":
            plan["dsa_controls"] = args.suite.INDEXERS
    if args.resume and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Plan mismatch. Use the same options and binaries as the original session.")
    if args.verify_only:
        rows, pending = [], []
        for job in schedule:
            row = saved_result(folder, job, chosen[job[-1]], args.check_logits, rows)
            if row is None:
                pending.append(job[0])
            else:
                rows.append(row)
        print(f"Verified {len(rows)}/{len(schedule)}. Next job {next(iter(pending), 'none')}. No model started.")
        rejected = previous_failures(folder, schedule + [j for name in chosen for j in finalist_jobs(name, version)])
        if rejected:
            print("Profiles excluded after earlier mismatches: " + ", ".join(rejected))
        ranked = rank_profiles(plan, rows, rejected)
        if version in PAIRED_VERSIONS and full_speed:
            return args.suite.finish(args, folder, plan, rows, rejected, print)
        if ranked:
            name = ranked[0][1]
            checks = []
            for job in finalist_jobs(name, version):
                row = saved_result(folder, job, chosen[name], True, checks)
                if row is not None:
                    checks.append(row)
            print(f"{name} verified {len(checks)}/{len(limits)} saved FP32 results.")
            if len(checks) != len(limits) and (folder / "recommendation.ps1").exists():
                raise ValueError("Unverified recommendation. Resume to complete the FP32 checks.")
        return
    if args.dry_run:
        for tag, _, _, limit, _ in schedule:
            print(f"{tag}  {limit} tokens")
        if full_speed:
            print(f"Plus {len(limits)} separate FP32 runs per finalist before recommending settings.")
            if version in PAIRED_VERSIONS:
                print("Confirm the leader against stock with at least three paired passes including the first.")
                print("Compare a long C++ prompt, KV growth and FP32 hashes before exporting settings.")
                if version=="r33":
                    print("Plus serial and batched GPU DSA on the long C++ input with FP32 checks.")
        print("Preflight passed. No model started.")
        return
    check_idle(args.exe)
    if not args.resume:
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
        verification = [job for name in chosen for job in finalist_jobs(name, version)]
        rejected = previous_failures(folder, schedule + verification)
        if args.suite:
            # Never present a stale recommendation while resuming or after a failure.
            for name in ("recommendation.txt", "recommendation.ps1"):
                (folder / name).unlink(missing_ok=True)
        if rejected:
            tell(f"Earlier quality failures {rejected}. Recheck pending jobs, exclude affected profiles from ranking.")
        try:
            if version in CPP_VERSIONS and full_speed:
                tell("C++ speed determines the ranking. Python breaks ties. Both tasks require exact output and FP32 checks.")
            save_report(folder, plan, rows, "RUNNING", rejected)
            for i, job in enumerate(schedule, 1):
                tag, _, task, limit, profile = job
                tell(f"[{i}/{len(schedule)}] {tag}")
                if version in ("r29", *CPP_VERSIONS) and profile in rejected and not (folder / (tag + ".json")).exists():
                    tell("SKIP excluded " + profile)
                    continue
                try:
                    row = checked_run(args, folder, job, chosen[profile], rows, tell)
                except QualityError as exc:
                    rejected[profile] = str(exc)
                    save_report(folder, plan, rows, "RUNNING", rejected)
                    if args.check_logits or args.smoke or args.screen:
                        raise
                    continue
                rows.append(row)
                save_report(folder, plan, rows, "RUNNING", rejected)
            if version in PAIRED_VERSIONS and full_speed:
                recommendation = args.suite.finish(args, folder, plan, rows, rejected, tell)
            else:
                recommendation = verify_winner(args, folder, plan, rows, rejected, tell)
            status = "FINISHED WITH EXCLUSIONS" if rejected else "COMPLETE"
            save_report(folder, plan, rows, status, rejected)
            if recommendation:
                tell(recommendation)
                with (folder / "summary.log").open("a", encoding="utf-8") as f:
                    f.write("\n" + recommendation)
            else:
                tell("No speed recommendation. Requires full matched speed runs of at least two eligible profiles.")
            outputs = ("summary.log, coding.csv, results.csv and drives.csv" if version in CPP_VERSIONS
                       else "summary.log and results.csv")
            if version in PAIRED_VERSIONS and full_speed:
                outputs = "summary.log, coding.csv, results.csv, layers.csv, pairs.csv and context.csv"
            if version in ("r32","r33","r34","r35"):
                outputs += ", vram.csv and projections.csv"
            if version == "r35":
                outputs += ", focus.csv"
            if version == "r33":
                outputs += ", chain.csv and dsa.csv" if full_speed else ", chain.csv"
            if version in ("r34","r35"):
                outputs += ", chain.csv and layout.csv"
            tell(status + ". Share " + outputs + " from this session.")
            return 2 if rejected else 0
        except (KeyboardInterrupt, Exception) as e:
            tell(f"STOPPED {type(e).__name__} {e}")
            save_report(folder, plan, rows, "STOPPED", rejected)
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(main(options()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"ERROR: {error}")
