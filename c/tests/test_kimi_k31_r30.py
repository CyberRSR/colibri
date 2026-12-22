"""Model-free coverage for the storage matrix, verification and PS1 export."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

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
                         check_logits=False, version=r.VERSION, hashes={})

    def test_schedule(self):
        args = r.options([])
        jobs = list(b.jobs(args))
        self.assertEqual(len(jobs),34)
        self.assertEqual(len(set(tuple(sorted(c.items())) for c in b.profiles(args).values())),17)
        self.assertEqual([x[2] for x in jobs],["cpp"]*17+["py"]*17)
        self.assertEqual([x[3] for x in jobs],[2048]*17+[1536]*17)
        self.assertEqual([x[2] for x in b.finalist_jobs("stock",r.VERSION)],["cpp","py"])
        self.assertEqual(self.args.output.name,"bench-r30-cpp")
        self.assertEqual(next(b.jobs(r.options(["--screen"])))[2:4],("cpp",320))
        short = list(b.jobs(r.options(["--smoke","--profiles","stock"])))
        self.assertEqual([j[2:4] for j in short],[("cpp",32),("py",32)])
        self.assertEqual([j[4] for j in jobs[:17]], [j[4] for j in jobs[17:]])
        self.assertEqual({"stock","split","whole","fast","hybrid12","hybrid24","hybrid32",
                          "equalEF","swapEF","swapRanges","favorF","readers","depth","three",
                          "alignD","cap16","whole16"}, set(args.profiles))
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
        (self.root/"plan.json").write_text(json.dumps(dict(plan,version="r30")))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            r.options(["--resume",str(self.root)])
        for old in ("sql","ts"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                r.options(["--tasks",old])

    def test_fixed_routes(self):
        x = dict(r.cpu.SMOKE,prompt=161,K3_CPU_STATS="1",K3_IO_STATS="1",K3_DRAFT_COST="0",
                 task="py",disk_decode_route="abcd",disk_prefill_route="1234")
        b.validate(x,"py",32,[x])
        for bad in (dict(x,disk_decode_route="efgh"),dict(x,disk_ineligible="unaligned")):
            with self.assertRaises(b.QualityError):
                b.validate(bad,"py",32,[x])

    def test_read_ahead_initialized_during_prefill(self):
        b.check_spare_cache("[K3] K3_RA_CACHE: up to 1139 idle read-ahead slots for evictions",0)
        early = "[K3] read ahead: 61732 experts in a pool of 1139 slots, 38381 taken by their steps"
        b.check_spare_cache(early,45317)
        for log,hits in ((early,0),("",1),(early.replace("1139","0"),1)):
            with self.assertRaisesRegex(ValueError,"K3_RA_CACHE"):
                b.check_spare_cache(log,hits)

    def test_cpp_references(self):
        for limit in (32,320,2048):
            ref = b.reference("cpp",limit)
            self.assertEqual(ref["logit_rows"],1831 if limit==2048 else 242+limit)
            self.assertEqual(ref["eos"],int(limit==2048))
            check = dict(ref,prompt=ref["prompt_tokens"],K3_CPU_STATS="1")
            b.validate(check,"cpp",limit,[])
            with self.assertRaises(b.QualityError):
                b.validate(dict(check,output_sha256="e"*64),"cpp",limit,[])
            with self.assertRaises(b.QualityError):
                b.validate(dict(check,logits_sha256="a"*64),"cpp",limit,[])
            with self.assertRaises(b.QualityError):
                b.validate(dict(check,tokens=ref["tokens"]-1),"cpp",limit,[])
            data=self.root/"wrong.out"
            data.write_bytes(b"wrongTUNE decode: 32 tokens in 1.0s")
            self.assertIn("bytes 0..255",b.mismatch_detail("cpp",limit,data))
        with patch.object(b,"prompt_bytes",return_value=b"different prompt"):
            with self.assertRaisesRegex(ValueError,"prompt differs"):
                b.reference("cpp",2048)

    def test_diagnostics_do_not_steal_resume(self):
        for flags, kind in ((["--tasks","cpp"],"diagnostic"),(["--screen"],"diagnostic"),
                            (["--smoke","--check-logits"],"quality"),([],"speed")):
            args = r.options(["--output",str(self.root), "--profiles","stock","hybrid24", *flags])
            with (patch.object(b,"preflight",return_value={}), patch.object(b,"check_idle"),
                  patch.object(b,"execute",side_effect=KeyboardInterrupt),
                  contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt)):
                b.main(args)
            folder=sorted(self.root.glob("*-"+kind))[-1]
            config=json.loads((folder/"plan.json").read_text())
            self.assertEqual(config["ranking"],["cpp","py"])
            self.assertEqual(set(config["references"]),{job[2] for job in config["jobs"]})
            again=r.options(["--resume",str(folder),"--verify-only"])
            self.assertEqual(list(b.jobs(args)),list(b.jobs(again)))
            with (patch.object(b,"preflight",return_value={}), patch.object(b,"execute") as launch,
                  contextlib.redirect_stdout(io.StringIO())):
                b.main(again)
                launch.assert_not_called()
        self.assertEqual(len(list(self.root.glob("*-speed"))),1)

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

    def test_combined_session(self):
        args = r.options(["--output",str(self.root)])
        calls=[]
        def fake(options,folder,job,cfg,tell):
            tag,rep,task,limit,profile=job
            ref=b.reference(task,limit)
            calls.append((profile,task,options.check_logits))
            dump=folder/(tag+"-1.f32")
            if options.check_logits:
                dump.touch()
            return dict(tag=tag,rep=rep,task=task,limit=limit,profile=profile,**cfg,
                        tokens=int(ref["tokens"]),prompt=int(ref["prompt_tokens"]),eos=int(ref["eos"]),
                        tok_s=1.,decode_s=9999 if options.check_logits else 100 if profile=="hybrid24" else 120,
                        output_sha256=ref["output_sha256"],
                        logits_sha256=ref["logits_sha256"] if options.check_logits else "",
                        wait_ms=8,read_gb_tok=12.,wide=10,refilled=1,used=8,unused=2,rss_gb=152.),dump
        # Isolate scheduling and ranking from the native per-phase log format.
        with (patch.object(b,"execute",side_effect=fake), patch.object(b,"preflight",return_value={}),
              patch.object(b,"check_idle"), patch.object(r.cpu,"cpu_report",return_value=[]),
              patch("bench_kimi_k31_r28.draft_report",return_value=[]),
              patch.object(r,"disk_report",return_value=[]),contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(b.main(args),0)
        self.assertEqual(len(calls),36)
        self.assertEqual(calls[-2:],[("hybrid24","cpp",True),("hybrid24","py",True)])
        self.assertEqual(len(set(calls[:-2])),34)
        folder=next(self.root.glob("*-speed"))
        with (folder/"coding.csv").open(newline="") as src:
            table=list(csv.DictReader(src))
        self.assertEqual(len(table),17)
        self.assertEqual(table[0]["profile"],"hybrid24")
        self.assertEqual(float(table[0]["combined_seconds"]),200.)
        self.assertEqual(len(list(folder.glob("verify-*.json"))),2)
        self.assertIn("IoHybrid = 24",(folder/"recommendation.ps1").read_text())
        self.assertIn("C++ profile hybrid24",(folder/"summary.log").read_text())

    def test_recommendation(self):
        rows = []
        for tag,rep,task,limit,profile in self.plan["jobs"]:
            ref = b.reference(task,limit)
            rows.append(dict(tag=tag,rep=rep,task=task,limit=limit,profile=profile,
                             decode_s=(100 if profile=="three" else 115) if task=="cpp" else
                                      (200 if profile=="three" else 80),
                             prompt=int(ref["prompt_tokens"]), tokens=int(ref["tokens"]),
                             eos=int(ref["eos"]), output_sha256=ref["output_sha256"],
                             logits_sha256="", **self.cfg[profile]))
        checks = [dict(x,logits_sha256=b.reference(x["task"],x["limit"])["logits_sha256"])
                  for x in rows if x["profile"]=="three"]
        self.assertEqual(len(checks),2)
        self.assertIsNone(b.rank_profiles(self.plan,rows[:-1],{}))
        self.assertIsNone(b.rank_profiles(self.plan,[x for x in rows if x["task"]=="cpp"],{}))
        self.assertIsNone(b.rank_profiles(dict(self.plan,check_logits=True),rows,{}))
        for check in checks:
            with self.subTest(task=check["task"]), self.assertRaises(b.QualityError):
                b.validate(dict(check,logits_sha256="f"*64),check["task"],check["limit"],[])
        r.coding_report(self.root,self.plan,rows,{})
        with (self.root/"coding.csv").open(newline="") as src:
            table=list(csv.DictReader(src))
        self.assertEqual(table[0]["profile"],"three")
        self.assertEqual(table[0]["rank"],"1")
        self.assertEqual(float(table[0]["cpp_gain_pct"]),15.0)
        self.assertEqual(float(table[0]["py_gain_pct"]),-60.0)
        self.assertLess(float(table[0]["combined_tok_s"]),float(table[1]["combined_tok_s"]))
        self.assertIsNone(b.write_recommendation(self.root,self.plan,rows,{},checks[:-1]))
        self.assertIsNone(b.write_recommendation(self.root,self.plan,rows,{"three":"refused"},checks))
        cmd = b.write_recommendation(self.root,self.plan,rows,{},checks)
        self.assertIn("C++ profile three",cmd)
        self.assertIn("C++ throughput vs stock +15.00%",cmd)
        self.assertIn("C++ and Python",cmd)
        self.assertNotIn("MiniSQL",cmd)
        self.assertNotIn("TypeScript",cmd)
        for flag in ("-Threads 16","-CpuPin 1","-IoSeparate 1","-MirrorRows 16","-IoStats 1",
                     "-DraftCost 1","-IoReaders '4;4;4'","-IoDepth '4;4;4'","-MirrorSplits '1.2;1.2;1.1'"):
            self.assertIn(flag,cmd)
        ps = (self.root/"recommendation.ps1").read_text()
        self.assertIn("ShardDir = 'F:",ps)
        self.assertNotIn("D:",ps)
        tied = [dict(x,decode_s=100) if x["task"]=="cpp" else x for x in rows]
        self.assertEqual(b.rank_profiles(self.plan,tied,{})[0][1],"stock")
        # A failed second language must invalidate the leader and initiate
        # a fresh pair of checks on the next eligible profile.
        calls=[]
        def verify(args,folder,job,cfg,earlier,tell):
            self.assertTrue(args.check_logits)
            _,_,task,limit,profile=job
            calls.append((profile,task))
            if (profile,task)==("three","py"):
                raise b.QualityError("wrong FP32")
            row=next(x for x in rows if x["profile"]==profile and x["task"]==task)
            return dict(row,logits_sha256=b.reference(task,limit)["logits_sha256"])
        rejected={}
        with patch.object(b,"checked_run",side_effect=verify),patch.object(b,"save_report"):
            result=b.verify_winner(self.args,self.root,self.plan,rows,rejected,lambda x: None)
        self.assertEqual(calls,[("three","cpp"),("three","py"),("stock","cpp"),("stock","py")])
        self.assertIn("C++ profile stock",result)
        self.assertIn("three",rejected)


if __name__ == "__main__":
    unittest.main()
