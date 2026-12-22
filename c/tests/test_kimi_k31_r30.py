"""Model-free coverage for the storage matrix, verification and PS1 export."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r30 as r
import bench_kimi_k31_r27 as b


class Bench30(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = r.options(["--profiles","stock","three","hybrid12"])
        self.cfg = b.profiles(self.args)
        self.plan = dict(profiles=self.cfg, jobs=list(b.jobs(self.args)), splits=self.args.splits,
                         check_logits=False, version="r30", hashes={})

    def test_schedule(self):
        self.assertEqual(len(list(b.jobs(r.options([])))),21)
        self.assertEqual(self.args.output.name,"bench-r30")
        for cfg in self.cfg.values():
            self.assertEqual([cfg[k] for k in ("K3_DRAFT_COST","K3_DRAFT_P","K3_PREFETCH_TOP",
                                                "K3_LARGE_PAGES_GB","OMP_NUM_THREADS")],["1","0.70","8","16","16"])
        env = b.environment(self.args,self.cfg["three"],self.root,None)
        self.assertEqual(b.reader_team(env),(3,12))
        self.assertEqual(env["K3_MIRROR_SPLITS"],"1.2;1.2;1.1")
        self.assertNotIn("D:",env["K3_DIRS"])
        self.assertEqual(env["K3_FILL"],"0")
        self.assertEqual(env["K3_DENSE_CACHE_RO"],"1")
        favor = b.profiles(r.options(["--profiles","favorF"]))["favorF"]
        self.assertEqual(favor["K3_MIRROR_SPLITS"],"0.9;1.5;1.1;0.5")
        swap = b.profiles(r.options(["--profiles","swapEF"]))["swapEF"]
        flags = r.disk_flags(swap,dict(draft="E:/ds",cache="E:/cache"))
        self.assertIn("F:",flags["ModelDir"])
        self.assertEqual(flags["Draft"],"'E:/ds'")
        self.assertIn("E:",flags["ShardDir"])
        self.assertNotIn("F:",flags["ShardDir"])
        plan = dict(self.plan, **{k:str(getattr(self.args,k)) for k in ("model","draft","mirrors","cache")})
        (self.root/"plan.json").write_text(json.dumps(plan))
        restored = r.options(["--resume",str(self.root)])
        self.assertEqual(list(b.jobs(restored)), self.plan["jobs"])
        self.assertEqual(b.profiles(restored),self.cfg)
        with self.assertRaises(ValueError):
            r.options(["--profiles","routeSplit","stock"])

    def test_fixed_routes(self):
        x = dict(r.cpu.SMOKE,prompt=161,K3_CPU_STATS="1",K3_IO_STATS="1",K3_DRAFT_COST="0",
                 task="py",disk_decode_route="abcd",disk_prefill_route="1234")
        b.validate(x,"py",32,[x])
        for bad in (dict(x,disk_decode_route="efgh"),dict(x,disk_ineligible="unaligned")):
            with self.assertRaises(b.QualityError):
                b.validate(bad,"py",32,[x])

    def test_stats(self):
        log = "[K31-FILE] phase=startup mib=0 calls=12 capped=0 over16=1\n"
        for phase in ("prefill","decode"):
            log += (f"[K31-FILE] phase={phase} mib=0 calls=20 capped=0 over16=3\n"
                    f"[K31-DISK] phase={phase} rows=16 hybrid=12 balance=1 align64=0 swap=0 eligible=16 chosen=4 "
                    "wait_s=0.320000 groups=92 route=1122334455667788 split=8 split_ms=3,7,9 whole=4 whole_ms=1,2,3\n")
            for i,drive in enumerate("EFCD"):
                for kind in ("piece","whole"):
                    piece = kind=="piece"
                    log += (f"[K31-DRIVE] phase={phase} id={i} drive={drive}: kind={kind} readers=4 depth=4 peak=3 "
                            f"backlog=4 n={8 if piece else 1} gb=0.1 reader_gbs=2 service_ms=1,2,3 arrival_ms=2,3,4 "
                            f"last={2 if piece else 0} last_ms=3,5,6 gap_ms=1,2,3 cuts=8 aligned=3\n")
        row = dict(tag="x",task="py",rep=1,profile="hybrid12",tokens=32,wait_ms=10)
        def parse(s):
            return r.disk_stats(s,self.cfg["hybrid12"],row,dict.fromkeys("EFCD",100.))
        stats = parse(log)
        self.assertFalse(stats["disk_ineligible"])
        r.disk_report(self.root,[dict(row,**stats,**self.cfg["hybrid12"])])
        with (self.root/"drives.csv").open(newline="") as src:
            records=list(csv.DictReader(src))
        self.assertEqual(len(records),16)
        self.assertEqual(records[0]["gap_p99_ms"],"3")
        for old,new in (("depth=4","depth=2"),("peak=3","peak=5"),("last=2","last=0"),
                        ("hybrid=12","hybrid=0"),("1,2,3","5,2,3"),("mib=0","mib=16"),
                        ("drive=D:","drive=E:"),("0.320000","3.2")):
            with self.subTest(key=old), self.assertRaises(ValueError):
                parse(log.replace(old,new))

    def test_recommendation(self):
        rows = []
        for tag,rep,task,limit,profile in self.plan["jobs"]:
            ref = b.reference(task,limit)
            rows.append(dict(tag=tag,rep=rep,task=task,limit=limit,profile=profile,
                             decode_s=100 if profile=="three" else 115,
                             prompt=int(ref["prompt_tokens"]), tokens=int(ref["tokens"]),
                             eos=int(ref["eos"]), output_sha256=ref["output_sha256"],
                             logits_sha256="", **self.cfg[profile]))
        checks = [dict(x,logits_sha256=b.reference(x["task"],x["limit"])["logits_sha256"])
                  for x in rows if x["profile"]=="three"]
        self.assertIsNone(b.write_recommendation(self.root,self.plan,rows,{},checks[:-1]))
        self.assertIsNone(b.write_recommendation(self.root,self.plan,rows,{"three":"refused"},checks))
        cmd = b.write_recommendation(self.root,self.plan,rows,{},checks)
        for flag in ("-Threads 16","-CpuPin 1","-IoSeparate 1","-MirrorRows 16","-IoStats 1",
                     "-DraftCost 1","-IoReaders '4;4;4'","-IoDepth '4;4;4'","-MirrorSplits '1.2;1.2;1.1'"):
            self.assertIn(flag,cmd)
        ps = (self.root/"recommendation.ps1").read_text()
        self.assertIn("ShardDir = 'F:",ps)
        self.assertNotIn("D:",ps)


if __name__ == "__main__":
    unittest.main()
