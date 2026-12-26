"""Copy only r34-tile16 to existing mirrors. Never replace existing weights."""
from pathlib import Path
import os
import shutil
import sys
import tempfile
import k34_pack as pack


def copy(source,targets,dry=False):
    root=pack.digest(source/pack.INDEX).hex()
    count=pack.validate(source,root,full=not dry)
    expected=(source/pack.INDEX).read_bytes()[-32:]
    for model in targets:
        if not model.is_dir() or len(list(model.glob("*.safetensors")))!=188:
            raise ValueError(f"Expected existing K3.1 mirror at {model}")
        dest=model/pack.SUBDIR
        if dest.is_symlink() or dest.resolve().parent!=model.resolve():
            raise ValueError(f"Unexpected destination {dest}")
        for name in (pack.DATA,pack.INDEX):
            path=dest/name
            if path.exists():
                if path.stat().st_size!=(source/name).stat().st_size:
                    raise ValueError(f"Different size, keeping {path}")
            elif name==pack.DATA and shutil.disk_usage(model).free<count*pack.SIZE+4*2**30:
                raise ValueError(f"Insufficient space on {model}")
        print("Destination",dest,flush=True)
        if dry:
            continue
        dest.mkdir(exist_ok=True)
        for name,checksum in ((pack.DATA,expected),(pack.INDEX,bytes.fromhex(root))):
            path=dest/name
            if path.exists():
                if pack.digest(path)!=checksum:
                    raise ValueError(f"Different existing file, keeping {path}")
                print("Verified existing",path,flush=True)
                continue
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                stage=Path(tmp)/name
                print("Copying",path,flush=True)
                shutil.copyfile(source/name,stage)
                if pack.digest(stage)!=checksum:
                    raise ValueError(f"Copy verification failed for {path}")
                # Windows rename refuses an existing destination.
                if os.name=="nt":
                    stage.rename(path)
                else:
                    os.link(stage,path)
                print("Verified",path,flush=True)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--dry-run"]):
        raise SystemExit("Use COPY-R34.cmd [--dry-run]")
    try:
        copy(Path(r"D:\AI\Models\Kimi-K3.1-Pro")/pack.SUBDIR,
             [Path(d+r":\AI\Kimi-K3.1-Pro") for d in "EFC"],bool(sys.argv[1:]))
    except (OSError,ValueError) as e:
        raise SystemExit(f"ERROR: {e}")
    print("Preflight passed." if sys.argv[1:] else "All copies verified.")
