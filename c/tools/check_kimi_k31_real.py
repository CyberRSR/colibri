#!/usr/bin/env python3
"""Real-checkpoint smoke test for the installed Kimi K3.1 release (manual run only).

Starts START-KIMI-K31-PRO.cmd on its own port, checks a plain answer and a tool
call whose arguments have trailing data, writes the server log and JSON metrics,
then stops only the process tree it started. No performance assertion is made.
"""

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def api(port, path, payload=None, timeout=30):
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} {url}: {body}") from error


def wait_for_server(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The launcher exited with code {process.returncode}; see the server log")
        try:
            status, body = api(port, "/v1/models", timeout=5)
            if status == 200:
                return body
        except (RuntimeError, urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    raise TimeoutError(f"The server did not answer on port {port} within {timeout} seconds")


def stop_process_tree(process):
    if process.poll() is not None:
        return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
        process.wait(timeout=20)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-dir", default=r"C:\colibri", help="Folder containing START-KIMI-K31-PRO.cmd")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--model", default="kimi-k3.1-pro")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for the model to start")
    parser.add_argument("--output", help="Directory for logs and summary.json (default: a temporary directory)")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This smoke test starts the Windows launcher and must run on Windows")

    install = Path(args.install_dir)
    required = ["START-KIMI-K31-PRO.cmd", "kimi_k3.exe", "coli_cuda_k3.dll", "openai_server.py"]
    missing = [name for name in required if not (install / name).is_file()]
    if missing:
        parser.error(f"Missing release files in {install}: {', '.join(missing)}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            parser.error(f"Port {args.port} is already in use")

    output = Path(args.output) if args.output else Path(tempfile.mkdtemp(prefix="kimi-k31-real-smoke-"))
    output.mkdir(parents=True, exist_ok=True)
    server_log = output / "server.log"
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "install_dir": str(install),
        "port": args.port,
        "model": args.model,
        "hashes": {name: sha256(install / name) for name in ["kimi_k3.exe", "coli_cuda_k3.dll", "openai_server.py"]},
        "requests": [],
        "server_log": str(server_log),
        "success": False,
    }
    process = None
    try:
        with server_log.open("w", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen(
                ["cmd.exe", "/c", "START-KIMI-K31-PRO.cmd", "-Port", str(args.port), "-Sessions", "0"],
                cwd=install,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            summary["launcher_pid"] = process.pid
            summary["models"] = wait_for_server(process, args.port, args.timeout)

            started = time.monotonic()
            status, answer = api(args.port, "/v1/chat/completions", {
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with exactly one word: Paris"}],
                "temperature": 0,
                "max_tokens": 256,
                "stream": False,
            }, timeout=180)
            text = answer["choices"][0]["message"].get("content") or ""
            if "paris" not in text.lower():
                raise RuntimeError(f"Unexpected plain answer: {text!r}")
            summary["requests"].append({"name": "plain_answer", "status": status, "seconds": time.monotonic() - started,
                                        "usage": answer.get("usage"), "text": text})

            started = time.monotonic()
            status, answer = api(args.port, "/v1/chat/completions", {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": "Weather in Rome?"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_weather",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Rome"} trailing'},
                    }]},
                    {"role": "tool", "tool_call_id": "call_weather", "content": "sunny"},
                    {"role": "user", "content": "Repeat the tool result exactly, one word."},
                ],
                "temperature": 0,
                "max_tokens": 256,
                "stream": False,
            }, timeout=180)
            text = answer["choices"][0]["message"].get("content") or ""
            if "sunny" not in text.lower():
                raise RuntimeError(f"The tool result was not rendered correctly: {text!r}")
            summary["requests"].append({"name": "argument_trailing_data", "status": status,
                                        "seconds": time.monotonic() - started,
                                        "usage": answer.get("usage"), "text": text})
            summary["success"] = True
    except Exception as error:
        summary["error"] = str(error)
    finally:
        if process is not None:
            stop_process_tree(process)
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Logs: {output}")
    return 0 if summary["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
