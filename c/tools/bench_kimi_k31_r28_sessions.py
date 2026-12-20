"""Optional DSpark diagnostics for reasoning, tool arguments, session switches and restart.

Uses synthetic requests over the engine's local pipes. No tools are executed.
This series is separate from the coding benchmark and never selects a profile.
"""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import bench_kimi_k31_r28 as r28
from bench_kimi_k31_r27 import ENGINE, check_idle, environment, preflight, profiles

sys.path.insert(0, str(ENGINE))
from openai_server import parse_k3_tool_calls, render_chat_kimi


TOOLS = [dict(type="function", function=dict(name="read_source",
         description="Read a range of lines from a project file.",
         parameters=dict(type="object", required=["path", "start", "end"],
                         properties=dict(path=dict(type="string"), start=dict(type="integer"),
                                         end=dict(type="integer")))))]
QUESTION = [dict(role="user", content="Prove or disprove that a stable sort by last name followed by "
                 "a stable sort by department keeps employees ordered by last name in each department. "
                 "Give a minimal Python example.")]
TASK = [dict(role="user", content="Use read_source exactly once to inspect lines 11 to 47 of src/cache.py.")]


def ask(proc, name, wire, limit):
    payload = wire.encode("utf-8")
    start = time.monotonic()
    proc.stdin.write(f"SUBMIT {name} 0 {len(payload)} {limit} 0.0 1.0\n".encode()+payload+b"\n")
    proc.stdin.flush()
    data, tool = bytearray(), bytearray()
    while True:
        line = proc.stdout.readline()
        if not line or line.startswith(b"ERROR "):
            raise ValueError(f"{name} engine failure {line[:160]!r}")
        frame = line.split()
        if not frame:
            continue
        if frame[0] in (b"DATA", b"TOOL"):
            size = int(frame[2])
            body = proc.stdout.read(size)
            if len(body) != size or proc.stdout.read(1) != b"\n":
                raise ValueError("Incomplete response frame")
            (data if frame[0]==b"DATA" else tool).extend(body)
        if frame[0]==b"DONE":
            if frame[1].decode() != name or int(frame[3]) < 2:
                raise ValueError(f"Unexpected turn completion {line!r}")
            return dict(turn=name, tokens=int(frame[3]), tok_s=float(frame[4]), prompt=int(frame[7]),
                        wall_s=round(time.monotonic()-start, 3), tool_bytes=len(tool),
                        text_sha256=hashlib.sha256(data).hexdigest(),
                        tool_sha256=hashlib.sha256(tool).hexdigest()), tool


def session(args, folder, env, name, turns):
    check_idle(args.exe)
    log = folder / (name+".log")
    rows = []
    with log.open("xb") as err, subprocess.Popen([str(args.exe)], env=env, cwd=args.exe.parent,
             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            for label, wire, limit in turns:
                print(name, label, flush=True)
                row, tool = ask(proc, label, wire, limit)
                if label == "arguments":
                    _, calls = parse_k3_tool_calls(tool.decode(), TOOLS)
                    if len(calls)!=1 or calls[0]["function"]["name"]!="read_source":
                        raise ValueError("No complete read_source request in the tool channel")
                    if json.loads(calls[0]["function"]["arguments"]) != {"path":"src/cache.py", "start":11, "end":47}:
                        raise ValueError("Wrong tool arguments")
                rows.append(row)
            # HITS and EMAP follow DONE and can fill the pipe on the full model.
            proc.communicate(timeout=120)
            if proc.returncode:
                raise ValueError(f"Engine failed, see {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(encoding="utf-8", errors="replace")
    metrics = re.findall(r"\[K31-COST\] ([^\r\n]+)", text)
    if len(metrics)!=len(rows) or "[K3-DRAFT] off:" in text:
        raise ValueError(f"Incomplete turn metrics in {log}")
    counts = re.findall(r"\[K3-DRAFT\] turn: (\d+) tokens in (\d+) steps .*?; (\d+) of (\d+) drafts stood", text)
    if len(counts) != len(rows):
        raise ValueError(f"Missing draft step counts in {log}")
    for row, metric, count in zip(rows, metrics, counts):
        row.update(r28.fields(metric))
        for key in ("cost","head","lookup","adapt","restore"):
            if row[key]!=env.get("K3_DRAFT_"+key.upper(), "0"):
                raise ValueError(f"Wrong policy in {log}")
        tokens, steps, kept, proposed = map(int, count)
        if tokens != row["tokens"] or kept > proposed:
            raise ValueError(f"Invalid draft counts in {log}")
        row.update(steps=steps, kept=kept, proposed=proposed, K3_DRAFT_P=env["K3_DRAFT_P"])
    return rows


def restart_pairs(args, folder, hashes):
    """Isolate recovery cost at the normal 1,024-token session minimum."""
    cfg = profiles(args)["cost70"]
    wire = render_chat_kimi([dict(role="user", content="Sample Python source:\n" +
        "\n".join(f"FIELD_{i} = {i}" for i in range(160)) +
        "\nGenerate Python code for a class called FieldTable that maps the above field names "
        "to their integer values in order. Include all names and use a Python dict.")], enable_thinking=False)
    order = ((0, 1), (1, 0), (0, 1))
    print("cost70, one seed and three restart pairs. Report", folder / "pairs.csv", flush=True)
    if args.dry_run:
        return
    folder.mkdir(parents=True)
    plan = dict(profile=cfg, hashes=hashes, splits=args.splits, order=order, prompt=wire, limit=24)
    (folder/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    env = environment(args, cfg, folder, None)
    env.update(SERVE="1", SNAP=str(args.model), KV_SLOTS="1", K3_SESSIONS="16",
               K3_SESSION_GB="0", K3_VISION="0", K3_SESSION_DISK_GB="8", K3_DRAFT_RESTORE="1")
    with tempfile.TemporaryDirectory(dir=folder) as seed, (folder/"pairs.csv").open("x", encoding="utf-8", newline="") as out:
        env["K3_SESSION_DIR"] = seed
        ref = session(args, folder, env, "seed", [("initial", wire, 24)])[0]
        if ref["prompt"] < 1024 or ref["tokens"] != 24 or len(list(Path(seed).glob("*.k3d"))) != 1:
            raise ValueError("Missing complete seed session or saved draft rows")
        writer = None
        for pair, settings in enumerate(order, 1):
            for enabled in settings:
                name = f"pair{pair}-restore{enabled}"
                with tempfile.TemporaryDirectory(dir=folder) as work:
                    for file in Path(seed).iterdir():
                        shutil.copyfile(file, Path(work)/file.name)
                    run = dict(env, K3_SESSION_DIR=work, K3_DRAFT_RESTORE=str(enabled))
                    row = session(args, folder, run, name, [("restart", wire, 24)])[0]
                if any(ref[key] != row[key] for key in ("tokens","prompt","text_sha256","tool_sha256")):
                    raise ValueError(f"Reply mismatch in {name}")
                if (int(row["sync_pos"]) != ref["prompt"] or int(row["restored"]) != 256*enabled
                        or int(row["cold"]) != (0 if enabled else ref["tokens"]-2)):
                    raise ValueError(f"Unexpected prefix reuse or warmup in {name}")
                log = (folder/(name+".log")).read_text(encoding="utf-8", errors="replace")
                ms = re.search(r"\[K31-RESTORE\] .* in ([.\d]+) ms", log)
                if bool(ms) != bool(enabled):
                    raise ValueError(f"Missing or unexpected restore log in {name}")
                row.update(pair=pair, restore_ms=ms[1] if ms else "")
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
    print("Completed. Compare wall_s, steps and restored in", folder/"pairs.csv")


def main(argv):
    paired = "--restart-pairs" in argv
    if paired:
        if any(a=="--profiles" or a.startswith("--profiles=") for a in argv):
            raise ValueError("--restart-pairs uses cost70 only")
        argv = [a for a in argv if a != "--restart-pairs"] + ["--profiles", "cost70"]
    elif not any(a=="--profiles" or a.startswith("--profiles=") for a in argv):
        argv = [*argv, "--profiles", "fixed", "cost70", "head", "lookup"]
    args = r28.options(argv)
    if args.resume or args.sweep or args.smoke or args.screen or args.check_logits or args.repeat!=1:
        raise ValueError("Use --profiles, --dry-run or --output with this separate diagnostic")
    configs = profiles(args)
    if "fixed" in configs:
        configs["restore"] = {**configs["fixed"], "K3_DRAFT_RESTORE":"1"}
    hashes = preflight(args)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if paired:
        return restart_pairs(args, args.output.resolve() / (stamp+"-pairs"), hashes)
    folder = args.output.resolve() / (stamp+"-sessions")
    reasoning = render_chat_kimi(QUESTION, enable_thinking=True, reasoning_effort="high")
    arguments = render_chat_kimi(TASK, tools=TOOLS, tool_choice="required")
    history = TASK + [dict(role="assistant", content="", tool_calls=[dict(id="read1", type="function",
                      function=dict(name="read_source", arguments='{"path":"src/cache.py","start":11,"end":47}'))]),
                      dict(role="tool", name="read_source", tool_call_id="read1",
                           content="def contains(cache, key):\n    return key in cache"),
                      dict(role="user", content="What does contains return? Do not use any more tools.")]
    after = render_chat_kimi(history, tools=TOOLS)
    turns = [("reason",reasoning,96), ("arguments",arguments,128), ("tool_result",after,64),
             ("switch",reasoning,96)]
    print(f"{len(configs)} profiles, 5 turns each. Report {folder / 'sessions.csv'}", flush=True)
    if args.dry_run:
        return
    folder.mkdir(parents=True)
    (folder/"plan.json").write_text(json.dumps(dict(profiles=configs, hashes=hashes, splits=args.splits,
                                                   turns=turns), indent=2), encoding="utf-8")
    refs = {}
    with (folder/"sessions.csv").open("x", encoding="utf-8", newline="") as out:
        writer = None
        for profile, cfg in configs.items():
            env = environment(args, cfg, folder, None)
            with tempfile.TemporaryDirectory(dir=folder) as sessions:
                env.update(SERVE="1", SNAP=str(args.model), KV_SLOTS="1", K3_SESSIONS="4",
                           K3_SESSION_MIN="8", K3_SESSION_DIR=sessions, K3_SESSION_GB="0",
                           K3_VISION="0", K3_SESSION_DISK_GB="8")
                for suffix, batch in [("",turns), ("-restart",[("restart",reasoning,96)])]:
                    for row in session(args,folder,env,profile+suffix,batch):
                        if profile=="restore" and row["turn"] in ("switch","restart") and not int(row["restored"]):
                            raise ValueError(f"No draft rows restored on {row['turn']}, see {profile+suffix}.log")
                        key = "reason" if row["turn"] in ("restart","switch") else row["turn"]
                        result = row["tokens"], row["text_sha256"], row["tool_sha256"]
                        row.update(profile=profile, output_matches=int(refs.setdefault(key,result)==result))
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        out.flush()
                        if not row["output_matches"]:
                            raise ValueError(f"Reply mismatch {profile} {row['turn']}")
    print("Completed. Compare sync_pos, sync_kept and cold in", folder/"sessions.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
