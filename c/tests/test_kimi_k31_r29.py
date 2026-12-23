"""K3.1 host tests. No weights or local configuration required."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_kimi_k31_r29 as r
import bench_kimi_k31_r27 as b


class Bench29(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = r.options([])
        self.plan = dict(profiles=b.profiles(self.args), jobs=list(b.jobs(self.args)),
                         splits=self.args.splits, check_logits=False, version="r29", hashes={})

    def test_schedule(self):
        self.assertEqual(len(self.plan["jobs"]), 30)
        self.assertEqual(self.args.output.name, "bench-r29")
        for cfg in self.plan["profiles"].values():
            self.assertEqual((cfg["K3_DRAFT_P"],cfg["K3_DRAFT_COST"],cfg["K3_DRAFT_MAX"]), ("0.70","1","7"))
            self.assertEqual((cfg["K3_MX_KERNEL"],cfg["K3_IO_PER_DRIVE"],cfg["K3_I4_ROWS"]), ("D","4","8"))
        self.assertEqual(self.plan["profiles"]["stock"]["K3_CPU_PIN"],"0")
        plan = dict(self.plan, **{k:str(getattr(self.args,k)) for k in ("model","draft","mirrors","cache")})
        (self.root/"plan.json").write_text(json.dumps(plan))
        resumed = r.options(["--resume",str(self.root)])
        self.assertEqual(list(b.jobs(resumed)), self.plan["jobs"])
        self.assertEqual(b.profiles(resumed), self.plan["profiles"])

    def test_teams_and_memory(self):
        cfg = r.PROFILES["pipe64lp"]
        log = ("[K31-TOPO] cores=16 logical=32 l3=2 l3a=ffff l3b=ffff0000 pre=16 dec=28 pin=1 "
               "split=1 compute=5fff5fff readers=a000a000 bound=28 block=64 mode=2\n")
        for phase,n in (("prefill",16),("decode",28)):
            log += (f"[K31-WAVE] phase={phase} min_team={n} max_team={n} waves=100 fast=100 experts=200 "
                    "weight_gb=3.0 wall_s=0.1 samples=2 tasks=400 early=20 idle_pct=5.0 work0=40 work1=60 "
                    "other=0 faults=34 io_bound=16 errors=0\n"
                    f"[K31-MEM] phase={phase} requested=16 page=2097152 stride=18874368 limit=910 live=910 "
                    "peak=910 released=0 error=0 alloc_ms=34.3 ws_gib=135 free_gib=25 kv_cap=1185 lent=0\n")
        base = dict(ready=100, joined=15, misses=85)
        data = r.cpu_stats(log, cfg, base)
        self.assertEqual(data["decode_l3a_pct"],40.)
        self.assertEqual(data["decode_weight_gbs"],30.)
        self.assertFalse(data["cpu_ineligible"])
        deferred = log.replace("live=910 peak=910","live=0 peak=0",1) + "75300 taken by their steps\n"
        r31 = dict(cfg,K3_CACHE_STATS="1")
        ctx = dict(base,prompt=3537)
        self.assertFalse(r.cpu_stats(deferred,r31,ctx)["cpu_ineligible"])
        for text,settings,sample in ((deferred,cfg,ctx),(deferred,r31,base),
                                     (deferred.replace("live=910","live=0"),r31,ctx),
                                     (deferred.replace("error=0","error=5",1),r31,ctx)):
            self.assertTrue(r.cpu_stats(text,settings,sample)["cpu_ineligible"])
        row = dict(tag="x",task="py",profile="pipe64lp",rep=1,tok_s=1.,decode_s=32.,wait_ms=2,read_gb_tok=10.,
                   cpu_experts_ms=500,startup_s=8,prefill_s=40,tokens=32,**data)
        r.cpu_report(self.root,[dict(row,decode_end_free_gib=1.5)])
        with (self.root/"cpu.csv").open(newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual([x["phase"] for x in table],["prefill","decode"])
        self.assertEqual(table[1]["weight_gbs"],"30.0")
        self.assertEqual([x["end_free_gib"] for x in table],["","1.5"])
        for key in ("min_team=16","bound=28","readers=a000a000","io_bound=16","experts=200","mode=2","block=64"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.cpu_stats(log.replace(key,key.split("=")[0]+"=1"),cfg,base)
        for key in ("early=20","error=0","live=910"):
            with self.subTest(key=key):
                bad = r.cpu_stats(log.replace(key,key.split("=")[0]+("=1" if key=="error=0" else "=0")),cfg,base)
                self.assertTrue(bad["cpu_ineligible"])

    def test_smoke_checks_the_first_profile(self):
        row = dict(r.SMOKE,prompt=161,K3_CPU_STATS="1")
        b.validate(row,"py",32,[])
        for key in ("output_sha256","logits_sha256"):
            with self.assertRaises(b.QualityError):
                b.validate(dict(row, **{key:"f"*64}),"py",32,[])

    def test_recommendation(self):
        rows = []
        for tag,rep,task,limit,profile in self.plan["jobs"]:
            ref = b.reference(task,limit)
            rows.append(dict(tag=tag,rep=rep,task=task,limit=limit,profile=profile,
                             decode_s=100 if profile=="fused128" else 115,
                             prompt=int(ref["prompt_tokens"]), tokens=int(ref["tokens"]),
                             eos=int(ref["eos"]), output_sha256=ref["output_sha256"],
                             logits_sha256="", **self.plan["profiles"][profile]))
        checks = [dict(x,logits_sha256=b.reference(x["task"],x["limit"])["logits_sha256"])
                  for x in rows if x["profile"]=="fused128"]
        for runs,quality in ((rows[:-1],checks),(rows,checks[:-1])):
            self.assertIsNone(b.write_recommendation(self.root,self.plan,runs,{},quality))
        self.assertIsNone(b.write_recommendation(self.root,self.plan,rows,{"fused128":"fallback"},checks))
        command = b.write_recommendation(self.root,self.plan,rows,{},checks)
        for flag in ("-Threads 16","-CpuPin 1","-IoSeparate 1","-WaveMode 1","-WaveRows 128",
                     "-DraftRestore 1","-DraftCost 1","-DraftP 0.70","-LargePagesGB 0"):
            self.assertIn(flag, command)
        self.assertIn("WaveRows = 128",(self.root/"recommendation.ps1").read_text())


if __name__ == "__main__":
    unittest.main()
