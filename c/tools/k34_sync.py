"""Synchronize the two tested Kimi K3.1 r34 tile16 files from D to E/F/C."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile

import k34_pack as pack

# The index authenticates the data digest as well as the record offsets.
TILE16_ROOT = "906f9783af13f39a449c5d6ffe1c808599e59e47eb1f0497a2d79019f966211b"
SOURCE = Path(r"D:\AI\Models\Kimi-K3.1-Pro") / pack.SUBDIR
TARGETS = tuple(Path(d + r":\AI\Kimi-K3.1-Pro") for d in "EFC")
RESERVE = 4 * 2**30


def regular(path):
    """Reject redirects and aliases, including dangling Windows reparse points."""
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError(f"Unexpected path {path}")
    for part in (*reversed(path.parents), path):
        try:
            s = part.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Unexpected link or reparse point {part}")
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise ValueError(f"Expected a single regular file at {path}")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def check_idle():
    if os.name == "nt":
        tasks = subprocess.check_output(
            ["tasklist.exe", "/FI", "IMAGENAME eq kimi_k3.exe", "/FO", "CSV", "/NH"],
            timeout=15)
        if b'"kimi_k3.exe",' in tasks.lower():
            raise ValueError("Stop Kimi before updating its files")


def install(source, path, checksum):
    # A private temporary directory can leave its restrictive ACL on a moved
    # file. Create the staged file directly in the model's tile directory.
    stage = None
    try:
        with source.open("rb") as src, tempfile.NamedTemporaryFile(
                dir=path.parent, prefix="r34-", suffix=".partial", delete=False) as out:
            stage = Path(out.name)
            shutil.copyfileobj(src, out, length=8 << 20)
            out.flush()
            os.fsync(out.fileno())
        if pack.digest(stage) != checksum:
            raise ValueError(f"Copy verification failed for {path}")
        if os.name == "nt":
            stage.rename(path)  # Refuses to replace a file created concurrently.
            stage = None
        else:
            os.link(stage, path)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def shards(model):
    files = {f.name: f.stat().st_size for f in model.glob("*.safetensors") if f.is_file()}
    if len(files) != 188:
        raise ValueError(f"Expected 188 original K3.1 shards at {model}")
    return files


def copy(source, targets, dry=False, *, replace_root=None, extension=False):
    """Only a pinned index permits replacing obsolete tile files."""
    names = (pack.DATA, pack.INDEX)
    if replace_root:
        check_idle()
    targets = tuple(targets)
    if extension and (not replace_root or source.name != "r35-layers8"):
        raise ValueError("A pinned r35 source is required")
    original = {name: regular(source / name) for name in names}
    root = replace_root or pack.digest(source / pack.INDEX).hex()
    print("Checking source", source, root, flush=True)
    full = not dry or bool(replace_root)
    pack.validate(source, root)
    checks = {pack.DATA: (source / pack.INDEX).read_bytes()[-32:],
              pack.INDEX: bytes.fromhex(root)}
    if pack.digest(source / pack.INDEX) != checks[pack.INDEX]:
        raise ValueError("Source index changed")
    sizes = {name: original[name][2] for name in names}
    base = shards(source.parent) if replace_root else None
    folders = {source.resolve()}
    mirrors = []
    for model in targets:
        dest = model / (source.name if extension else pack.SUBDIR)
        if dest.resolve() in folders or dest.resolve() != dest:
            raise ValueError(f"Unexpected destination {dest}")
        folders.add(dest.resolve())
        mirror = shards(model)
        if base is not None and mirror != base:
            raise ValueError(f"Different original K3.1 shards at {model}")
        mirrors.append((dest, {name: regular(dest / name) for name in names}))
    # Hash independent SSDs in parallel. No writes until every check completes.
    hashes = {}
    if full:
        paths = [source / pack.DATA]
        paths.extend(dest / name for dest, files in mirrors for name, info in files.items()
                     if info is not None and info[2] == sizes[name])
        print("Reading SHA256 on all available drives...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            hashes = dict(zip(paths, pool.map(pack.digest, paths)))
        if hashes[source / pack.DATA] != checks[pack.DATA]:
            raise ValueError(f"Tile file SHA256 differs in {source}")
        print("Source SHA256 verified", checks[pack.DATA].hex(), flush=True)
    plan = []
    for dest, files in mirrors:
        changes = []
        free = shutil.disk_usage(dest.parent).free
        for name in names:
            path = dest / name
            before = files[name]
            if regular(path) != before:
                raise ValueError(f"File changed during verification: {path}")
            if before is not None:
                if before[2] == sizes[name] and (not full or hashes[path] == checks[name]):
                    print("Verified" if full else "Size OK", path, flush=True)
                    continue
                if not replace_root or extension:
                    raise ValueError(f"Different existing file, keeping {path}")
                free += before[2]
            free -= sizes[name]
            if free < RESERVE:
                raise ValueError(f"Insufficient space on {dest.parent}")
            print("Replace stale" if before else "Missing", path, flush=True)
            changes.append((path, before))
        plan.extend(changes)
    print(f"Files to copy: {len(plan)}", flush=True)
    if dry:
        return
    if plan and replace_root:
        check_idle()
    for path, before in plan:
        name = path.name
        path.parent.mkdir(exist_ok=True)
        if (regular(path) != before or
                any(regular(source / n) != original[n] for n in names)):
            raise ValueError(f"Files changed during verification, rerun for {path}")
        if before is not None:
            if not replace_root or name not in names or path.parent.name != pack.SUBDIR:
                raise ValueError(f"Unexpected replacement {path}")
            print("Removing obsolete tile file", path, flush=True)
            path.unlink()
        if shutil.disk_usage(path.parent).free < sizes[name] + RESERVE:
            raise ValueError(f"Insufficient space on {path.parent}")
        print("Copying", path, flush=True)
        install(source / name, path, checks[name])
        print("Verified", path, flush=True)
    if any(regular(source / n) != original[n] for n in names):
        raise ValueError("Source changed during verification")
    for dest, _ in mirrors:
        pack.validate(dest, root)


def main(sync=True):
    parser = argparse.ArgumentParser(description=__doc__ if sync else "Copy missing r34 tiles only")
    parser.add_argument("--dry-run", action="store_true", help="Report without changing files")
    args = parser.parse_args()
    try:
        copy(SOURCE, TARGETS, args.dry_run, replace_root=TILE16_ROOT if sync else None)
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        raise SystemExit(f"ERROR: {err}") from err
    print("Dry run complete. No changes." if args.dry_run else "All copies verified.")


if __name__ == "__main__":
    main()
