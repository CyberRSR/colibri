"""Kimi K3.1 full-bank r37. Use r361 or NAME:FAST:POLICY[:TOP[:MASK]][:ram180|:balanced][:gpu][:off].
Both sides use E/F/C, Windows BypassIO and 128-row blocks by default.
Append :gpu to request 384 MiB more for dense weights, :off to disable BypassIO.
ram180 uses 180 GB with 1.1/1.1/0.8. balanced uses 180 GB with 1.2/1.2/1.1.
Without either suffix the benchmark uses 174 GB and 1.2/1.2/1.1.
Use --baseline-exe to run r361 on the previous Windows executable.
Repeat the same command to resume, add --verify-only to audit a run.
"""
import re
import sys
import bench_kimi_k31_r36 as prev

DEFAULT = ["r361","r37:37:2:ram180:gpu"]
COLUMNS = prev.COLUMNS + ["K3_TILE_BYPASS","K3_TILE_FAST","K3_CACHE_POLICY","RAM_GB","K3_MIRROR_SPLITS",
          "cache_base","read_E_gb","read_F_gb","read_C_gb","K3_VRAM_EXTRA_MB","vram_granted_mb",
          "vram_used_gib","vram_free_gib","cpu_dense_gb","gpu_dense_gb","pair_s1","pair_s2",
          "input_copy_bytes_saved","fused_rows","scratch_copy_bytes_saved"]


def settings(spec):
    if spec=="r361":
        return prev.settings("r361:2:239:128:efc:bpio")
    bypass=not spec.endswith(":off")
    spec=spec.removesuffix(":off")
    gpu=spec.endswith(":gpu")
    spec=spec.removesuffix(":gpu")
    layout=spec.rsplit(":",1)[0] if spec.endswith((":ram180",":balanced")) else spec
    match=re.fullmatch(r"([a-zA-Z0-9_-]{1,36}):([0-9]|[1-5][0-9]|6[0-3]):([012])(?::([0-9]|1[0-6])(?::([0-9]{1,3}))?)?",layout)
    if not match or match[1].lower() in ("r35","r361"):
        raise ValueError("Expected r361 or NAME:FAST:POLICY[:TOP[:MASK]][:ram180|:balanced][:gpu][:off]")
    name,fast,policy,top,mask=match.groups()
    _,opts=prev.settings(f"{name}:{top or '2'}:{mask or '239'}:128:efc:bpio")
    opts.update(K3_TILE_FAST=fast,K3_CACHE_POLICY=policy)
    if gpu:
        opts["K3_VRAM_EXTRA_MB"]="384"
    if not bypass:
        opts["K3_TILE_BYPASS"]="0"
    if layout!=spec:
        opts["RAM_GB"]="180"
    if spec.endswith(":ram180"):
        opts["K3_MIRROR_SPLITS"]="1.1;1.1;0.8"
    return name,opts


def check_run(folder,row):
    log=(folder/row["engine_log"]).read_text(encoding="utf-8",errors="replace")
    ram=row.get("RAM_GB","174")
    if f"[RAM_GB={ram}.0]" not in log:
        raise ValueError("RAM ceiling differs from profile in "+row["tag"])
    row.setdefault("RAM_GB",ram)
    row.setdefault("K3_TILE_FAST","0")
    fast=int(row["K3_TILE_FAST"])
    pairs=re.findall(r"\[K37-PAIR\] s1=(\d+) s2=(\d+) input_copy_bytes_saved=(\d+)",log)
    if fast&16:
        mask=int(row["K3_TILE_MASK"])
        a,b=[row[f"expert_rows_{n}"] if mask&(1<<(n-1)) else 0 for n in (1,2)]
        if len(pairs)!=1 or tuple(map(int,pairs[0]))!=(a,b,(a+2*b)*4032):
            raise ValueError("S=1/2 kernel counts or input bytes differ in "+row["tag"])
        row.update(pair_s1=a,pair_s2=b,input_copy_bytes_saved=(a+2*b)*4032)
    elif pairs:
        raise ValueError("Unexpected direct kernel activity")
    fused=re.findall(r"\[K37-FUSE\] rows=(\d+) scratch_copy_bytes_saved=(\d+)",log)
    if fast&32:
        if len(fused)!=1 or int(fused[0][0])<=0 or int(fused[0][1])!=int(fused[0][0])*26624:
            raise ValueError("Missing or invalid fused prompt evidence in "+row["tag"])
        row.update(fused_rows=int(fused[0][0]),scratch_copy_bytes_saved=int(fused[0][1]))
    elif fused:
        raise ValueError("Unexpected fused prompt activity")


def comparison(rows,checks):
    lines=[]
    for name in dict.fromkeys(r["profile"] for r in rows):
        group=[r for r in rows if r["profile"]==name]
        r=group[0]
        lines.append(f"{name}  -RamGB {r['RAM_GB']} -TileFast {r['K3_TILE_FAST']} "
                     f"-CachePolicy {r['K3_CACHE_POLICY']} -TileMask {r['K3_TILE_MASK']} "
                     f"-MirrorSplits '{r['K3_MIRROR_SPLITS']}' -TileBypass {r.get('K3_TILE_BYPASS','1')} "
                     f"-VramExtraMB {r.get('K3_VRAM_EXTRA_MB','0')} "
                     + (f"-PrefetchTop {r['K3_PREFETCH_TOP']}" if r["K3_PREFETCH"]=="1" else "-Prefetch 0"))
    if any(r.get("K3_VRAM_EXTRA_MB") and int(r["K3_VRAM_EXTRA_MB"])!=r.get("vram_granted_mb") for r in rows):
        lines.append("Extra VRAM was declined. Check vram_granted_mb before comparing.")
    if any(r.get("K3_TILE_BYPASS","1")=="1" and r["bypass_storage"]!="111" for r in rows):
        lines.append("BypassIO unavailable or paused on a drive. Inspect the flags in results.csv.")
    if checks:
        lines.append("Text and FP32 checks passed. Capture runs are excluded from speed comparisons.")
        return "\n".join(lines)
    if len({r["shared_layers"] for r in rows})>1:
        lines.append("GPU shared placement differs. Compare shared_layers and vram_used_gib in results.csv.")
    def rate(group):
        return sum(r["tokens"] for r in group)/sum(r["decode_s"] for r in group)
    for task in dict.fromkeys(r["task"] for r in rows):
        part=[r for r in rows if r["task"]==task]
        control=[r for r in part if r["profile"]=="r361"]
        if not control:
            continue
        for name in dict.fromkeys(r["profile"] for r in part if r["profile"]!="r361"):
            group=[r for r in part if r["profile"]==name]
            lines.append(f"{task} {name} vs r361  {rate(group)/rate(control)-1:+.2%} decode tok/s")
    return "\n".join(lines)


if __name__=="__main__":
    try:
        prev.main(sys.modules[__name__])
    except (ValueError,OSError,KeyError) as error:
        sys.exit(f"ERROR: {error}")
