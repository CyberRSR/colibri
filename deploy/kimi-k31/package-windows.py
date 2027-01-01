"""Package a tested Kimi K3.1 host executable with the tracked Windows runtime.

Run from the checkout after committing. Supply the executable, the tested
K3 CUDA DLL and a fresh ZIP path. Build the DLL with c/build_k3_cuda.bat.
"""
import argparse
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
BASE = "deploy/kimi-k31/colibri-kimi-k31-pro-4090-r14-windows-x86_64/"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require_msvcrt_executable(path):
    """Keep the K3 CUDA host on the CRT whose exp/tanh bits the DLL checks."""
    data = path.read_bytes()
    if b"msvcrt.dll" not in data:
        raise SystemExit(f"{path.name} is not an MSVCRT MinGW build")
    if b"api-ms-win-crt-" in data or b"ucrtbase.dll" in data:
        raise SystemExit(f"{path.name} imports UCRT; rebuild with the pinned MSVCRT MinGW toolchain")


def package(exe, output, k3_cuda):
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit changes before packaging")
    if not output.name.startswith("colibri-kimi-k31-pro-4090-r") or output.suffix != ".zip":
        raise SystemExit("Use the versioned colibri-kimi-k31-pro-4090-rN-windows-x86_64.zip name")
    commit = git("rev-parse", "HEAD")
    files = {f[len(BASE):]: ROOT / f for f in git("ls-files", BASE).splitlines()}
    files["kimi_k3.exe"] = exe
    files["coli_cuda_k3.dll"] = k3_cuda
    for name in ("tools/start_kimi_k31_pro_4090.ps1", "tools/download_kimi_k31_pro_4090.ps1",
                 "tools/k3_download.py", "tools/bench_kimi_k31_r26.py",
                 "tools/bench_kimi_k31_r27.py", "tools/bench_kimi_k31_r28.py",
                 "tools/bench_kimi_k31_r28_sessions.py", "tools/bench_kimi_k31_r29.py",
                 "tools/bench_kimi_k31_r30.py", "tools/bench_kimi_k31_r30_disks.py",
                 "tools/bench_kimi_k31_r31.py", "tools/k31_cache_replay.py",
                 "tools/bench_kimi_k31_r32.py", "tools/bench_kimi_k31_r33.py", "tools/bench_kimi_k31_r34.py",
                 "tools/k34_pack.py", "tools/k34_sample.py", "tools/k34_copy.py", "tools/k34_sync.py",
                 "tools/k34_reads.py", "tools/k34_full.py", "tools/k35_tiles.py", "tools/k35_replay.py",
                 "tools/bench_kimi_k31_r35.py", "tools/bench_kimi_k31_r36.py",
                 "tools/k36_memory.py", "tools/k36_replay.py",
                 "tools/k37_replay.py", "tools/bench_kimi_k31_r37.py",
                 "tools/k38_pack.py", "tools/bench_kimi_k31_r38.py", "openai_server.py",
                 "tools/bench_kimi_k31_r39.py", "tools/k39_waves.py", "tools/k39_sessions.py",
                 "tools/bench_kimi_k31_r40.py"):
        files[name] = ROOT / "c" / name
    for name in ("docs/kimi_k3.md", "docs/kimi_k31_4090.md"):
        files[name] = ROOT / name
    for name in git("ls-files", "docs/experiments/kimi-k31-coding-r25",
                    "docs/experiments/kimi-k31-coding-r26",
                    "docs/experiments/kimi-k31-coding-r27",
                    "docs/experiments/kimi-k31-coding-r28",
                    "docs/experiments/kimi-k31-coding-r29",
                    "docs/experiments/kimi-k31-coding-r30",
                    "docs/experiments/kimi-k31-coding-r31",
                    "docs/experiments/kimi-k31-coding-r32",
                    "docs/experiments/kimi-k31-coding-r33",
                    "docs/experiments/kimi-k31-coding-r34", "docs/experiments/kimi-k31-coding-r35",
                    "docs/experiments/kimi-k31-coding-r36", "docs/experiments/kimi-k31-coding-r37",
                    "docs/experiments/kimi-k31-coding-r38", "docs/experiments/kimi-k31-coding-r39",
                    "docs/experiments/kimi-k31-coding-r40",
                    "docs/experiments/kimi-k31-4090-2026-11-10/long/make_requests.py").splitlines():
        files[name] = ROOT / name
    for name in ("build-windows.ps1", "build-windows.cmd", "RUN-R27-TESTS.cmd",
                 "RUN-R27-SMOKE.cmd", "RUN-R27-A-G.cmd", "RESUME-R27.cmd",
                 "RUN-R28-TESTS.cmd", "RUN-R28-SMOKE.cmd", "RUN-R28-SESSIONS.cmd", "RESUME-R28.cmd",
                 "RUN-R29-TESTS.cmd", "RUN-R29-SMOKE.cmd", "RUN-R29-MEMORY.cmd",
                 "RUN-R29-RAM.cmd", "RESUME-R29.cmd", "RESUME-R29-MEMORY.cmd",
                 "RUN-R30-TESTS.cmd", "RUN-R30-SMOKE.cmd", "RUN-R30-ROUTES.cmd",
                 "RUN-R30-DISKS.cmd", "RESUME-R30.cmd", "RUN-R31-TESTS.cmd", "RESUME-R31.cmd",
                 "RUN-R32-TESTS.cmd", "RESUME-R32.cmd", "RUN-R33-TESTS.cmd", "RESUME-R33.cmd",
                 "RUN-R34-TESTS.cmd", "RESUME-R34.cmd", "COPY-R34.cmd", "SYNC-R34-TILE16.cmd",
                 "RUN-R35-TESTS.cmd", "RESUME-R35.cmd", "COPY-R35.cmd", "RUN-R37-TESTS.cmd", "RUN-R38-TESTS.cmd", "START-KIMI-K31-PRO-NO-BYPASS.cmd"):
        files[name] = Path(__file__).with_name(name)
    files["RUN-R39-TESTS.cmd"] = Path(__file__).with_name("RUN-R39-TESTS.cmd")
    files["RUN-R40-TESTS.cmd"] = Path(__file__).with_name("RUN-R40-TESTS.cmd")
    test = exe.parent / "tests" / "test_k31_decode.exe"
    if not test.is_file() or any(key not in test.read_bytes() for key in (b"[K31-STREAM]",b"verify16",b"pack16",b"replay35",b"replay36",b"replay37",b"situ37",b"pack38",b"pack38x4")):
        raise SystemExit("Build tests/test_k31_decode.exe alongside the engine")
    files["test_k31_decode.exe"] = test
    data = {name: path.read_bytes() for name, path in files.items()}
    require_msvcrt_executable(exe)
    markers = (b"K3_MIRROR_SPLITS", b"dsa_config", b"K3_DRAFT_MAX", b"K3_MX_DECODE",
               b"K3_RA_CACHE", b"K3_PREFETCH_ADAPT", b"K3_DENSE_CACHE_RO",
               b"K3_CPU_DECODE", b"K3_SHARED_DECODE", b"K3_DRAFT_ADAPT", b"K3_IO_ADAPT",
               b"K3_R27_DENSE_ROWS_8", b"K3_MX_KERNEL", b"K3_I4_ROWS", b"[K31-CPU]",
               b"K3_DRAFT_COST", b"K3_DRAFT_HEAD", b"K3_DRAFT_LOOKUP", b"K3_DRAFT_RESTORE", b"[K31-DEPTH]",
               b"[K31-TOPO]", b"[K31-WAVE]", b"[K31-MEM]", b"K3_LARGE_PAGES_GB", b"K3_CPU_PIN",
               b"[K31-DISK]", b"[K31-DRIVE]", b"[K31-FILE]", b"K3_IO_HYBRID", b"K3_IO_DEPTH", b"K3_IO_SWAP_RANGES",
               b"K3_CACHE_BALANCE", b"K3_CACHE_POLICY", b"K3_CACHE_TRACE", b"[K31-LAYER]", b"[K31-CACHE]",
               b"K3_VRAM_PACK", b"K3_VRAM_AUTO", b"K3_SHARED_LAYERS", b"K3_KDA_COMPACT",
               b"K3_ROUTER_BATCH", b"[K32-PROBE]", b"[K32-DENSE]", b"[K32-STATE]",
               b"K3_CHAIN_LAYERS", b"K3_CHAIN_ROUTE", b"K3_CHAIN_MB", b"K3_DSA_MIRROR", b"[K33-CHAIN]", b"[K33-KV]",
               b"[K34-LAYOUT]", b"K3_TILE_FULL", b"K3_TILE_ROOT", b"K3_EARLY_PAGES", b"K3_TILE_EXTRA", b"K3_TILE_KERNEL", b"K3_DRAFT_CURVE",
               b"K3_TILE_MASK", b"K3_TILE_BYPASS", b"K3_TILE_FAST", b"[K37-TILE]", b"K3_VRAM_EXTRA_MB", b"[K37-PAIR]", b"[K36-IO]", b"[K36-TILE]", b"K36_EFC",
               b"[K38-BANK]", b"CUDA pinning disabled", b"K3_SCALE_BIAS", b"K3_SCALE_FIXED_CACHE", b"K3_ACCEPTED_ROUTES", b"K3_DRAFT_PROBE_ROWS")
    markers += (b"[K39-CACHE]", b"[K39-PROMPT]", b"K3_WAVE_TRACE")
    markers += (b"[K40-POLICY]", b"[K40-TURN]", b"K3_PROMPT_CUTOFF", b"K3_PROMPT_SHARED", b"K3_DECODE_JOBS")
    if any(key not in data["kimi_k3.exe"] for key in markers):
        raise SystemExit("The executable lacks current Kimi K3.1 features")
    if any(key not in data["coli_cuda_k3.dll"] for key in
           (b"k3cu_moe_tile16", b"k3cu_moe_scale24", b"k3cu_shared_available", b"k3cu_shared_submit", b"k3cu_shared_finish", b"k3cu_dsa_mask",
            b"k3cu_draft_begin", b"k3cu_draft_hidden", b"k3cu_chain_kda", b"k3cu_chain_ready",
            b"k3cu_chain_mla", b"k3cu_chain_pick", b"k3cu_chain_route", b"k3cu_moe_submit40",
            b"k3cu_moe_piece40", b"k3cu_shared_prompt40", b"k3cu_trim40")):
        raise SystemExit("The K3 CUDA DLL lacks current Kimi K3.1 features")
    launcher = data["tools/start_kimi_k31_pro_4090.ps1"]
    if any(key not in launcher for key in (b"K3_MIRROR_SPLITS", b"K3_PREFETCH_TOP", b"K3_RA_CACHE",
                                            b"K3_TILE_MASK", b"K3_TILE_BYPASS", b"K3_TILE_FAST", b"[K37-TILE]", b"K3_VRAM_EXTRA_MB", b"[K37-PAIR]", b"K36_EFC",
                                            b"K3_SHARED_DECODE", b"K3_DRAFT_ADAPT", b"K3_IO_ADAPT",
                                            b"K3_MX_KERNEL", b"K3_I4_ROWS", b"K3_DRAFT_COST",
                                            b"K3_DRAFT_HEAD", b"K3_DRAFT_LOOKUP", b"K3_DRAFT_RESTORE",
                                            b"K3_WAVE_MODE", b"K3_CPU_PIN", b"K3_LARGE_PAGES_GB",
                                            b"K3_IO_READERS", b"K3_IO_DEPTH", b"K3_IO_STATS",
                                            b"K3_CACHE_BALANCE", b"K3_CACHE_POLICY", b"K3_CACHE_STATS",
                                            b"K3_VRAM_PACK", b"K3_VRAM_AUTO", b"K3_VRAM_STATS",
                                            b"K3_SHARED_LAYERS", b"K3_ROUTER_BATCH", b"K3_KDA_COMPACT",
                                            b"K3_CHAIN_LAYERS", b"K3_CHAIN_ROUTE", b"K3_CHAIN_MB", b"K3_DSA_MIRROR",
                                            b"K3_IO_HYBRID", b"K3_READ_MIB", b"K3_IO_ALIGN64",
                                            b"K3_TILE_FULL", b"K3_TILE_ROOT", b"K3_EARLY_PAGES", b"K3_TILE_EXTRA", b"K3_TILE_KERNEL", b"K3_DRAFT_CURVE",
                                            b"K3_SCALE_FIXED_CACHE", b"K3_SCALE_BIAS", b"r38-scale24",
                                            b"K3_ADMIT_SLOTS", b"K3_PROMPT_HEAT", b"K3_IO_PACE", b"K3_PROMPT_ORDER",
                                            b"K3_PROMPT_CUTOFF", b"K3_PROMPT_SHARED", b"K3_DECODE_JOBS")):
        raise SystemExit("Wrong launcher")
    guide = data["docs/kimi_k31_4090.md"].replace(b"](kimi_k3.md)", b"](docs/kimi_k3.md)")
    guide = guide.replace(b"](../c/tools/bench_kimi_k31_r26.py)", b"](tools/bench_kimi_k31_r26.py)")
    data["README-KIMI-K31-PRO-4090.md"] = guide.replace(b"](experiments/", b"](docs/experiments/")
    info = [output.stem, f"commit: {commit}", "Windows x64, GCC msvcrt, CUDA_DLL=1 VK=0 ARCH=znver4",
            "K3 CUDA DLL built for sm_89, base CUDA DLL from the tracked RTX 4090 install",
            "Checks in docs/kimi_k31_4090.md", ""]
    for name in ("kimi_k3.exe", "coli_cuda_k3.dll", "coli_cuda.dll", "tools/start_kimi_k31_pro_4090.ps1",
                 "tools/bench_kimi_k31_r27.py", "tools/bench_kimi_k31_r28.py",
                 "tools/bench_kimi_k31_r28_sessions.py", "tools/bench_kimi_k31_r29.py",
                 "tools/bench_kimi_k31_r30.py", "tools/bench_kimi_k31_r30_disks.py", "test_k31_decode.exe",
                 "tools/bench_kimi_k31_r31.py", "tools/k31_cache_replay.py", "RUN-R31-TESTS.cmd", "RESUME-R31.cmd",
                 "tools/bench_kimi_k31_r32.py", "RUN-R32-TESTS.cmd", "RESUME-R32.cmd",
                 "tools/bench_kimi_k31_r33.py", "RUN-R33-TESTS.cmd", "RESUME-R33.cmd",
                 "tools/bench_kimi_k31_r34.py", "tools/k34_pack.py", "tools/k34_sample.py", "tools/k34_copy.py", "tools/k34_reads.py",
                 "tools/k34_sync.py", "tools/k34_full.py", "RUN-R34-TESTS.cmd", "RESUME-R34.cmd", "COPY-R34.cmd", "SYNC-R34-TILE16.cmd",
                 "RUN-R35-TESTS.cmd", "RESUME-R35.cmd", "COPY-R35.cmd", "RUN-R37-TESTS.cmd", "RUN-R38-TESTS.cmd", "START-KIMI-K31-PRO-NO-BYPASS.cmd", "tools/k35_tiles.py",
                 "tools/k35_replay.py", "tools/bench_kimi_k31_r35.py", "tools/bench_kimi_k31_r36.py",
                 "tools/k36_memory.py", "tools/k36_replay.py",
                 "tools/k37_replay.py", "tools/bench_kimi_k31_r37.py",
                 "tools/k38_pack.py", "tools/bench_kimi_k31_r38.py",
                 "tools/bench_kimi_k31_r39.py", "tools/k39_waves.py", "tools/k39_sessions.py", "RUN-R39-TESTS.cmd",
                 "tools/bench_kimi_k31_r40.py", "RUN-R40-TESTS.cmd",
                 "docs/experiments/kimi-k31-coding-r30/cpp.txt",
                 "docs/experiments/kimi-k31-coding-r30/cpp-reference.json"):
        info.append(f"{hashlib.sha256(data[name]).hexdigest()}  {name}")
    data["BUILD-INFO-K31.txt"] = ("\n".join(info) + "\n").encode()
    with ZipFile(output, "x", ZIP_DEFLATED) as z:
        for name, contents in sorted(data.items()):
            z.writestr(f"{output.stem}/{name}", contents)
    with ZipFile(output) as z:
        if z.testzip() or len(z.namelist()) != len(data):
            raise SystemExit("ZIP integrity failure")
        for name, contents in data.items():
            if z.read(f"{output.stem}/{name}") != contents:
                raise SystemExit(f"Wrong packaged bytes for {name}")
    print(*info, sep="\n")
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--k3-cuda", type=Path, help="Defaults to coli_cuda_k3.dll beside the tested executable")
    args = parser.parse_args()
    package(args.exe, args.output, args.k3_cuda or args.exe.with_name("coli_cuda_k3.dll"))
