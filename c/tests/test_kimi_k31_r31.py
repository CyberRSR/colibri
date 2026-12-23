"""Model-free coverage for cache replay, confirmation, quality and resume."""
from pathlib import Path
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r31 as r
import bench_kimi_k31_r27 as b
import k31_cache_replay as replay


class Bench31(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.args = r.options(["--profiles","stock","waitHeat"])
        self.profiles = b.profiles(self.args)
        self.plan = dict(profiles=self.profiles, jobs=list(b.jobs(self.args)), splits=self.args.splits,
                         check_logits=False, version=r.VERSION, hashes={}, paired_passes=3)
        self.calls=[]

    def test_schedule(self):
        args=r.options([])
        profiles=b.profiles(args)
        jobs=list(b.jobs(args))
        self.assertEqual(len(jobs),26)
        self.assertEqual(args.output.name,"bench-r31")
        self.assertEqual([x[2] for x in jobs],["cpp"]*13+["py"]*13)
        self.assertEqual(len(set(tuple(sorted(x.items())) for x in profiles.values())),13)
        for cfg in profiles.values():
            self.assertEqual([cfg[k] for k in ("K3_IO_HYBRID","K3_IO_BALANCE","K3_DRAFT_MAX",
                                                "K3_LARGE_PAGES_GB","K3_CACHE_STATS")],["32","1","7","16","1"])
        for x,y in (("stock","noSpare"),("fixed90","fixed90off")):
            self.assertEqual(dict(profiles[x],K3_RA_CACHE="0"),profiles[y])
        self.assertEqual(profiles["fixed90"]["K3_DRAFT_P"],"0.90")
        self.assertEqual(profiles["pool0"]["K3_RA_CACHE"],"0")
        with self.assertRaises(ValueError):
            r.options(["--profiles","wait","reuse"])
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            r.options(["--tasks","sql"])

    def test_trace(self):
        # The second row is rejected. Half its experts were shared with the first.
        log=self.folder/"test.log"
        log.write_text("[K3-DRAFT] at 242: 0 of 1 drafts stood\n")
        path=log.with_suffix(".routes")
        seq=" ".join(f"{e}:{1 if e<8 else 3 if e<16 else 2}" for e in sorted(range(24),key=str))
        data=f"K31U1 896 16 17555456 79 1\nB 242 2\nL 1 79 10 0.02 {seq}\nEND 1\n"
        path.write_text(data)
        row=dict(task="cpp",steps=1,cache_base=79,engine_log=log.name,prompt=242,tokens=2,eos=1,
                 cache_layers=json.dumps([dict(li=1,lookups=24,miss=10,wait_s=0.02)]),
                 **{f"depth_{k}_steps":int(k==1) for k in range(8)},
                 **{f"expert_rows_{k}":{1:16,2:8}.get(k,0) for k in range(1,9)})
        result=replay.analyze(self.folder,row)
        self.assertEqual(len(result),4)
        self.assertTrue(all(x["discarded_only"]==8 and x["misses"]==24 for x in result))
        for old,new in (("242","243"),("L 1","L 2"),("8:3","8:1"),("0:1 ","1:1 "),("END 1","")):
            path.write_text(data.replace(old,new))
            with self.assertRaises(ValueError):
                replay.analyze(self.folder,row)
        for policy in (replay.lru,replay.clock,replay.twoq,replay.heat):
            self.assertEqual(list(policy([([0,1],0,0),([2,0,1],0,0)],2)),[2,1])

    def fake(self,opts,folder,job,cfg,earlier,tell):
        tag,rep,task,limit,name=job
        self.calls.append((name,task,rep,opts.check_logits))
        if task=="context":
            return dict(tag=tag,profile=name,task=task,decode_s=30,prefill_s=120)
        ref=b.reference(task,limit)
        return dict(tag=tag,rep=rep,task=task,limit=limit,profile=name,**cfg,
                    tokens=int(ref["tokens"]),prompt=int(ref["prompt_tokens"]),eos=int(ref["eos"]),
                    decode_s=100 if name=="stock" else 90,prefill_s=30,
                    output_sha256=ref["output_sha256"],
                    logits_sha256=ref["logits_sha256"] if opts.check_logits else "")

    def test_pairs(self):
        rows=[self.fake(self.args,self.folder,j,self.profiles[j[-1]],[],print) for j in self.plan["jobs"]]
        with patch.object(b,"checked_run",side_effect=self.fake):
            result=r.finish(self.args,self.folder,self.plan,rows,{},lambda x:None)
        self.assertIn("profile waitHeat",result)
        self.assertIn("wins for waitHeat 3/3",result)
        self.assertEqual(len(self.calls),16)
        self.assertEqual([n for n,t,rep,q in self.calls if t=="cpp" and not q],
                         ["stock","waitHeat","waitHeat","stock","stock","waitHeat"])
        self.assertEqual([t for n,t,rep,q in self.calls if q],["context","context","cpp","py"])
        ps1=(self.folder/"recommendation.ps1").read_text()
        for flag in ("CachePolicy = 1","CacheBalance = 2","ReadAheadGB = 20","IoHybrid = 32"):
            self.assertIn(flag,ps1)
        with (self.folder/"pairs.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))),12)
        args=r.options(["--profiles","stock","waitHeat"])
        args.verify_only=True
        with (patch.object(b,"saved_result",return_value=None),
              patch.object(b,"execute") as launch,self.assertRaises(FileNotFoundError)):
            r.finish(args,self.folder,self.plan,rows,{},lambda x:None)
        launch.assert_not_called()
        def verify(folder,job,cfg,quality,earlier):
            import types
            return self.fake(types.SimpleNamespace(check_logits=quality),folder,job,cfg,earlier,print)
        with patch.object(b,"saved_result",side_effect=verify):
            r.finish(args,self.folder,self.plan,rows,{},lambda x:None)
            (self.folder/"recommendation.ps1").write_text("wrong")
            with self.assertRaisesRegex(ValueError,"differs"):
                r.finish(args,self.folder,self.plan,rows,{},lambda x:None)
        for x in rows:
            if x["profile"]=="waitHeat":
                x["prefill_s"]=160
        with patch.object(b,"checked_run",side_effect=self.fake):
            result=r.finish(self.args,self.folder,self.plan,rows,{},lambda x:None)
        self.assertIn("profile stock",result)

    def test_context(self):
        row=dict(prompt=3500,prefill_kv_cap=3501,decode_kv_cap=7002,cache_borrowed=236,
                 prefill_lent=0,decode_lent=12,logits_sha256="b"*64,output_sha256="a"*64,
                 cpu_ineligible="",disk_ineligible="",tokens=64,eos=0)
        r.validate_context(row,[row])
        for bad in (dict(prefill_lent=3),dict(decode_lent=0),dict(cache_borrowed=0),
                    dict(logits_sha256="c"*64),dict(output_sha256="d"*64)):
            with self.assertRaises(b.QualityError):
                r.validate_context(dict(row,**bad),[row])

    def test_interrupted(self):
        args=r.options(["--output",str(self.folder)])
        with (patch.object(b,"preflight",return_value={}),patch.object(b,"check_idle"),
              patch.object(b,"execute",side_effect=KeyboardInterrupt),
              contextlib.redirect_stdout(io.StringIO()),self.assertRaises(KeyboardInterrupt)):
            b.main(args)
        folder=next(self.folder.glob("*-speed"))
        again=r.options(["--resume",str(folder),"--verify-only"])
        self.assertEqual(list(b.jobs(args)),list(b.jobs(again)))
        with (patch.object(b,"preflight",return_value={}),patch.object(b,"execute") as launch,
              contextlib.redirect_stdout(io.StringIO())):
            b.main(again)
            launch.assert_not_called()
        self.assertFalse((folder/"recommendation.ps1").exists())
