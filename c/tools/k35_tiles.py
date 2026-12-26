"""Build the lossless r35 eight-layer extension alongside r34 on D:."""
import argparse
from pathlib import Path
import k34_pack as pack
from k34_sync import SOURCE, TARGETS, TILE16_ROOT, copy

LAYERS = (1, 2, 6, 13, 24, 25, 32, 36)
SUBDIR = "r35-layers8"
EXTRA = 6993
ROOT = "406fafce112d847923e9942539b45d2a45f6d6d7c9ccd6c7bc413f98494c45a5"


def keys(folder, root):
    n = pack.validate(folder, root)
    data = (folder / pack.INDEX).read_bytes()
    entries = {(l,e) for l,e,*_ in pack.ENTRY.iter_unpack(data[16:-32])}
    if len(entries) != n or any(not 1 <= l <= 92 or not 0 <= e < 896 for l,e in entries):
        raise ValueError(f"Bad expert list in {folder}")
    return entries


def selected(base):
    extra = [(l,e) for l in LAYERS for e in range(896) if (l,e) not in base]
    if len(extra) != EXTRA or len(base) != 4096:
        raise ValueError("Unexpected r34 baseline")
    return extra


def verify_index(model, root):
    extra = selected(keys(model / pack.SUBDIR, TILE16_ROOT))
    if set(extra) != keys(model / SUBDIR, root):
        raise ValueError("The r35 extension must complete exactly eight layers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--copy",action="store_true",help="Copy missing r35 files from D to E, F and C")
    p.add_argument("--dry-run",action="store_true",help="Check the copy without writing files")
    p.add_argument("--model", type=Path, default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    p.add_argument("--exe", type=Path, default=Path(__file__).resolve().parents[1]/"test_k31_decode.exe")
    args = p.parse_args()
    if args.copy or args.dry_run:
        verify_index(SOURCE.parent,ROOT)
        for model in TARGETS:
            pack.validate(model / pack.SUBDIR,TILE16_ROOT)
        copy(SOURCE.parent / SUBDIR,TARGETS,args.dry_run,replace_root=ROOT,extension=True)
        if not args.dry_run:
            for model in TARGETS:
                verify_index(model,ROOT)
        print("Dry run complete." if args.dry_run else "All r35 files verified.")
        raise SystemExit(0)
    extra = selected(keys(SOURCE, TILE16_ROOT))
    out = SOURCE.parent / SUBDIR
    print("New records",len(extra),"bytes",len(extra)*pack.SIZE,flush=True)
    pack.build_selected(args.model,out,args.exe,extra)
    root = pack.digest(out/pack.INDEX).hex()
    if root!=ROOT:
        raise ValueError("Rebuilt index differs from measured r35 weights")
    verify_index(SOURCE.parent,root)
    pack.verify_source(out,args.model,root,args.exe)
    print("All r35 records restored and compared.",flush=True)
