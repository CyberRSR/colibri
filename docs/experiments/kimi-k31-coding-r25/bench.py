"""Reproduce the Windows K3.1 coding tests with a fresh process for each run.

Logs and generated text stay in the output directory. Model weights, a matching
dense cache and the DSpark checkpoint must already be present. Each benchmark
uses the native CLI so it can also compare every logit at every position.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
DEFAULTS = {
    "OMP_NUM_THREADS": "28", "RAM_GB": "174", "K3_EXPERT_GB": "1000",
    "COLI_NO_OMP_TUNE": "1", "COLI_TEMP": "0", "COLI_VULKAN": "0", "COLI_CUDA": "0",
    "COLI_GPU": "0", "K3_CUDA": "0", "K3_GPU_EXPERTS": "1", "K3_CUDA_DENSE": "1",
    "K3_CUDA_RELEASE_HOST": "1", "K3_CUDA_DENSE_GB": "20", "K3_CUDA_RESERVE_GB": "2",
    "K3_MAXT": "1048576", "K3_CHUNK": "16384", "K3_READAHEAD_GB": "20",
    "COLI_K3_CKPT": "5", "K3_DIRECT": "1", "K3_PIPE": "1", "K3_MIRROR": "1",
    "K3_MIRROR_SPLITS": "1.2;1.2;1.0;0.6", "K3_PREFETCH": "1",
    "K3_DRAFT_P": "0.98", "K3_DRAFT_MAX": "3", "K3_DRAFT_LOG": "1",
    "K3_THINK": "0", "K3_LOGITS_DECODE": "1", "K3_STAT_EVERY": "32",
    "AUTOPIN": "0", "USAGE_SAVE": "0", "K3_FILL": "0",
}


def prompt_text(key):
    if key == "sql":
        source = HERE.parent / "kimi-k31-4090-2026-11-10" / "long" / "make_requests.py"
        return runpy.run_path(str(source))["CODE"]
    return (HERE / f"{key}.txt").read_text(encoding="utf-8").rstrip("\r\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def output(path):
    return path.read_bytes().rsplit(b"TUNE decode: ", 1)[0]


def results(directory, tag):
    meta = json.loads((directory / f"{tag}.json").read_text())
    text = (directory / f"{tag}.log").read_text(encoding="utf-8", errors="replace")
    timing = re.search(rb"TUNE decode: (\d+) tokens in ([\d.]+)s\s*\Z",
                       (directory / f"{tag}.out").read_bytes())
    if not timing:
        raise ValueError(f"{tag}: missing final timing")
    tokens, elapsed = timing.groups()
    tokens, elapsed = int(tokens), float(elapsed)
    eos = "[K3] eos" in text
    if not 0 < tokens <= meta["n"] or (tokens < meta["n"] and not eos) or elapsed <= 0:
        raise ValueError(f"{tag}: incomplete decode")
    settings = {**DEFAULTS, **meta["mode"]}
    draft = re.search(r"\[K3-DRAFT\] on: .*probability is ([\d.]+) .*at most (\d+) a step", text)
    if (not draft or float(draft[1]) != float(settings["K3_DRAFT_P"])
            or draft[2] != settings["K3_DRAFT_MAX"]):
        raise ValueError(f"{tag}: DSpark settings mismatch")
    for key, marker in (("K3_RA_CACHE", "K3_RA_CACHE: up to"), ("K3_IO_ADAPT", "[K31-IO] cumulative:")):
        if (settings.get(key) == "1") != (marker in text):
            raise ValueError(f"{tag}: check {key}, mirror layout and available memory")
    if ("[K3-CUDA] dense (run)" not in text or "[K3-CUDA] experts:" not in text
            or "188 of 188 shard files" not in text or "cut into 4 piece(s)" not in text):
        raise ValueError(f"{tag}: expected CUDA and four complete mirrors")
    prompt = int(re.search(r"\[K3\] prompt: (\d+) tokens", text)[1])
    prefill = float(re.search(r"prefill done in ([\d.]+)s", text)[1])
    steps, kept, drafts = map(int, re.search(
        r"\[K3-DRAFT\] run: \d+ tokens in (\d+) steps .*?; (\d+) of (\d+) drafts stood", text).groups())
    wait, gb = re.search(r"a decode token: .*waiting for reads (\d+)\).*?; ([\d.]+) GB read", text).groups()
    logits = directory / f"{tag}.f32"
    expected = prompt + tokens - int(eos)
    if logits.stat().st_size != expected * 163840 * 4:
        raise ValueError(f"{tag}: unexpected logit dimensions")
    rss = re.search(r"\[K3\] time: .*RSS ([\d.]+) GB", text)[1]
    reads = re.search(r"\[K3\] reads \(the decode\): (.+)", text)[1]
    volumes = re.findall(r"([\d.]+) GB in \d+ reads", reads)
    if len(volumes) != 4:
        raise ValueError(f"{tag}: expected four drive counters")
    return dict(tag=tag, task=meta["prompt"], limit=meta["n"], prompt_tokens=prompt,
                tokens=tokens, eos=int(eos), prefill_s=prefill, decode_s=elapsed, tok_s=round(tokens / elapsed, 4),
                steps=steps, accepted=kept, proposed=drafts, read_gb_per_token=gb,
                drive_read_gb=round(sum(map(float, volumes)), 1), final_rss_gb=rss,
                wait_ms_per_token=wait, logit_rows=expected, logits_sha256=digest(logits),
                output_sha256=hashlib.sha256(output(directory / f"{tag}.out")).hexdigest(),
                exe_sha256=meta["sha256"], settings=json.dumps(meta["mode"], sort_keys=True))


def compare(directory, tag, ref, prefix=False):
    a, b = output(directory / f"{tag}.out"), output(directory / f"{ref}.out")
    if not a or (not b.startswith(a) if prefix else a != b):
        raise ValueError(f"{tag}: text differs from {ref}")
    with (directory / f"{tag}.f32").open("rb") as first, (directory / f"{ref}.f32").open("rb") as other:
        while chunk := first.read(4 << 20):
            if other.read(len(chunk)) != chunk:
                raise ValueError(f"{tag}: logits differ from {ref}")
        if not prefix and other.read(1):
            raise ValueError(f"{tag}: shorter logit file than {ref}")


def run(args, tag, task, limit, changes):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("K3_", "COLI_", "OMP_")) and k not in ("SERVE", "SNAP", "KV_SLOTS")}
    env.update(DEFAULTS)
    env.update(changes)
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    prompt = root / f"{task}.txt"
    raw = prompt_text(task).encode("utf-8")
    if not prompt.exists():
        prompt.write_bytes(raw)
    if prompt.read_bytes() != raw:
        raise ValueError(f"Different prompt in {prompt}")
    logits = root / f"{tag}.f32"
    if logits.exists() or (root / f"{tag}.json").exists():
        raise FileExistsError(f"Choose a fresh output directory for {tag}")
    env.update(COLI_USAGE=str(root / "empty.usage"), K3_LOGITS=str(logits), K3_DIRS=args.mirrors,
               K3_DENSE_CACHE=str(args.cache.resolve()), K3_DRAFT=str(args.draft.resolve()))
    exe = args.exe.resolve()
    meta = dict(prompt=task, n=limit, mode=changes, sha256=digest(exe))
    (root / f"{tag}.json").write_text(json.dumps(meta))
    print(tag, limit, changes, flush=True)
    with (root / f"{tag}.log").open("xb") as err, (root / f"{tag}.out").open("xb") as out:
        subprocess.run([str(exe), str(args.model.resolve()), "--chat", "--prompt-file", str(prompt),
                        "--ngen", str(limit)], cwd=exe.parent, env=env, stdout=out, stderr=err, check=True)
    row = results(root, tag)
    print(row, flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("exe", "model", "draft", "cache", "output"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--mirrors", required=True, help="Three other complete copies, separated by semicolons")
    p.add_argument("--tasks", nargs="+", choices=("sql", "ts", "py"), default=["sql"])
    p.add_argument("--screen", action="store_true", help="Include the shorter SQL tuning runs")
    args = p.parse_args()
    if not args.cache.is_file() or not all((args.draft / name).is_file()
                                           for name in ("config.json", "model.safetensors")):
        p.error("Supply an existing scratch copy of the dense cache and the DSpark folder")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty output directory")
    plan = json.loads((HERE / "runs.json").read_text())
    rows = []
    for entry in plan:
        if entry["task"] not in args.tasks or (entry.get("screen") and not args.screen):
            continue
        rows.append(run(args, entry["tag"], entry["task"], entry["limit"], entry["settings"]))
    for row in rows:
        ref = "base-" + row["task"]
        if row["tag"] != ref:
            base = next(r for r in rows if r["tag"] == ref)
            compare(args.output, row["tag"], ref, row["limit"] < base["limit"])
    with (args.output / "results.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
