"""Cold coding prompts and both switch directions.
Drive one isolated Kimi process per profile. No persistent user history.
"""
import argparse
import json
from pathlib import Path
import re
import sys
from bench_kimi_k31_r28_sessions import session
import bench_kimi_k31_r39 as suite

old=suite.old


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--baseline-exe",type=Path,required=True)
    p.add_argument("--profile",default="win32-merge-carry-plain-gpu2")
    p.add_argument("--model",type=Path,default=Path(r"E:\AI\Kimi-K3.1-Pro"))
    cfg=p.parse_args()
    cfg.phase="sessions"
    folder=cfg.folder.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    reference={}
    report=[]
    for i,order in enumerate([("cpp","py"),("py","cpp")]):
        for name in (["r38",cfg.profile] if not i else [cfg.profile,"r38"]):
            root=suite.engine(name,cfg).resolve()
            args,profile,hashes=old.prev.full.configuration(root,"bias8",False,model=cfg.model,
                mirrors=old.b.MIRRORS,drives=3,compact=True)
            profile.update(suite.settings(name,cfg)[1])
            # No disk sessions in this pair. DSpark recovery requires
            # those files and must not be expected in the turn counters.
            profile["K3_DRAFT_RESTORE"]="0"
            env=old.b.environment(args,profile,folder,None)
            env.update(SERVE="1",SNAP=str(args.model),K3_PREFIX_LOG="1",KV_SLOTS="1",
                       K3_SESSIONS="0",K3_VISION="0",K3_MAXT="8192")
            tag=f"{i}-{name}"
            turns=[]
            for task in order:
                body=old.b.prompt_bytes(task)
                turns.append((task,f"K3CHAT1\nM user {len(body)}\n{body.decode()}G 0\n",48))
            log=folder/(tag+".log")
            (folder/(tag+".json")).write_text(json.dumps(dict(profile=profile,hashes=hashes),indent=2))
            rows=session(args,folder,env,tag,turns)
            text=log.read_text("utf8",errors="replace")
            # The server never forwards the final returned token at the limit.
            routes=re.findall(r"\[K38-ACCEPT\] rows=47 route=([a-f0-9]{16})",text)
            prompts=re.findall(r"prompt of (\d+) tokens \(0 reused\) in ([\d.]+)s",text)
            if (len(routes)!=2 or len(prompts)!=2 or "[K39-CARRY]" in text or
                text.count("fallback=0 kda_s=")!=2 or "the device failed" in text):
                raise ValueError(f"Unexpected reuse, fallback or missing evidence in {log}")
            if name!="r38" and text.count("[K39-CACHE]")!=2:
                raise ValueError(f"No cache evidence in {log}")
            for row,route,(n,sec) in zip(rows,routes,prompts):
                task=row["turn"]
                signature=(row["prompt"],row["text_sha256"],row["tool_sha256"],route)
                if (int(n)!=row["prompt"] or row["tokens"]!=48 or
                    reference.setdefault(task,signature)!=signature):
                    raise ValueError(f"Conversation output differs in {tag} {task}")
                row.update(profile=name,order=i,accepted_route=route,prefill_s=sec)
                report.append(row)
            old.prev.export(folder,"turns",report,list(report[0]))
    print("PASS both cold starts and both switch directions")


if __name__=="__main__":
    try: main()
    except (ValueError,OSError) as exc: sys.exit(str(exc))
