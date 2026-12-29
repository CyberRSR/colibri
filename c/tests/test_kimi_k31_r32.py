"""Model-free coverage for the r32 matrix, RAM diagnostics and recommendation."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r32 as r
import bench_kimi_k31_r27 as b


class Bench32(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.args=r.options(["--profiles","stock","autoI"])
        self.profiles=b.profiles(self.args)
        self.plan=dict(profiles=self.profiles,jobs=list(b.jobs(self.args)),splits=self.args.splits,
                       check_logits=False,version=r.VERSION,hashes={},paired_passes=3)

    def test_schedule(self):
        args=r.options([])
        profiles=b.profiles(args)
        jobs=list(b.jobs(args))
        self.assertEqual(len(jobs),32)
        self.assertEqual(args.output.name,"bench-r32")
        self.assertEqual([x[2] for x in jobs],["cpp"]*16+["py"]*16)
        self.assertEqual(len(set(tuple(sorted(x.items())) for x in profiles.values())),16)
        for cfg in profiles.values():
            self.assertEqual([cfg[k] for k in ("K3_IO_HYBRID","K3_CACHE_BALANCE","K3_READAHEAD_GB",
                                               "K3_LARGE_PAGES_GB","K3_VRAM_STATS")],["32","2","0","16","1"])
        for n in (16,32,48,64,92):
            self.assertEqual(profiles["sh"+str(n)]["K3_SHARED_LAYERS"],str(n))
        self.assertEqual(profiles["autoDense"]["K3_SHARED_DECODE"],"0")
        with self.assertRaises(ValueError):
            r.options(["--profiles","compact","stock"])
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            r.options(["--tasks","sql"])

    def test_stats(self):
        cfg=b.profiles(r.options([]))["sh32"]
        meta=("[K32-PLAN] auto=0 limit=32 samples=0 failures=0 triples=32 capacity_skips=410 pool=600 filled=600\n"
              "[K32-VRAM] budget=800 reserve=2147483648 used=700 free=2150000000 head=1 exact=1\n"
              "[K32-FREE] decode_end=999000000\n"
              "[K32-STATE] compact=0 partial=0 replayed=0 router=0 calls=0 wide=0\n"
              "[K31-SHARED] run: 256 overlapped layer calls, 25.31 ms on host (submit + finish)\n")
        for family in r.FAMILIES:
            n,on=(276,96) if family=="shared" else (1,1)
            meta+=f"[K32-PLACED] family={family} count={n} gpu={on} bytes=200 resident=100\n"
            meta+=f"[K32-DENSE] family={family} cpu={(n-on)*8} gpu={32 if family=='head' else on*8} cpu_s=0 gpu_s=1 cpu_gb=0 gpu_gb=1\n"
        def parse(log):
            return r.placement_stats(log,cfg,dict(steps=8,kept=24,tokens=32,eos=0))
        data=parse(meta)
        gpu=dict(cfg,K3_VRAM_EXTRA_MB="384")
        request="[K37-VRAM] requested_mb=384 granted_mb=384 initial_free=22000000000\n"
        boosted=meta.replace("reserve=2147483648","reserve=1744830464")
        for text,expected in [(request+boosted,384),(request.replace("granted_mb=384","granted_mb=0")+meta,0)]:
            row=dict(steps=8,kept=24,tokens=32,eos=0)
            r.placement_stats(text,gpu,row)
            self.assertEqual(row["vram_granted_mb"],expected)
        for text in (meta,request+meta,request+request+boosted,
                     request.replace("22000000000","12000000000")+boosted):
            with self.assertRaises(ValueError):
                r.placement_stats(text,gpu,dict(steps=8,kept=24,tokens=32,eos=0))
        self.assertFalse(data["vram_ineligible"])
        self.assertEqual(data["overlap_calls"],256)
        self.assertEqual(data["gpu_dense_gb"],7)
        self.assertEqual(json.loads(data["projections"])["shared"]["placed"],96)
        for before,after in [("256 overlapped","255 overlapped"),("filled=600","filled=500"),
                             ("free=2150000000","free=1000"),("failures=0","failures=1")]:
            row=parse(meta.replace(before,after))
            with self.assertRaises(b.QualityError):
                b.validate(row,"cpp",32,[])
        for before,after in [("head=1","head=0"),("used=700","used=701"),("gpu=768","gpu=767"),
                             ("router=0","router=1"),("cpu_s=0","cpu_s=nan"),("triples=32","triples=33")]:
            with self.assertRaises(ValueError):
                parse(meta.replace(before,after))

    def test_context_reference(self):
        row=dict(prompt=3537,tokens=64,eos=0,
                 output_sha256="bc429177d75ad4529e4ecf4d72144a1dc2b39b64160a839adb28754200fd0fa6",
                 logits_sha256="1c52e3e03d9ef494b7ecbc0173fd4ba83cb4cbdd832d47f3c70dbac795c98b4b")
        r.check_context(row)
        with self.assertRaises(b.QualityError):
            r.check_context(dict(row,logits_sha256="0"*64))

    def test_paired_export(self):
        def run(opts,folder,job,cfg,earlier,tell):
            tag,rep,task,limit,name=job
            if task=="context":
                return dict(tag=tag,profile=name,task=task,decode_s=30,prefill_s=120)
            ref=b.reference(task,limit)
            return dict(tag=tag,rep=rep,task=task,limit=limit,profile=name,**cfg,
                        tokens=int(ref["tokens"]),prompt=int(ref["prompt_tokens"]),eos=int(ref["eos"]),
                        decode_s=100 if name=="stock" else 90,prefill_s=30,
                        startup_s=11,wall_s=145 if name=="stock" else 135,first_token_s=41,
                        output_sha256=ref["output_sha256"],
                        logits_sha256=ref["logits_sha256"] if opts.check_logits else "")
        rows=[run(self.args,self.folder,j,self.profiles[j[-1]],[],print) for j in self.plan["jobs"]]
        with patch.object(b,"checked_run",side_effect=run):
            result=r.finish(self.args,self.folder,self.plan,rows,{},lambda x:None)
        self.assertIn("wins for autoI 3/3",result)
        self.assertIn("stock 870.000s and autoI 810.000s",result)
        ps=(self.folder/"recommendation.ps1").read_text()
        for flag in ("SharedDecode = 1","SharedLayers = 92","VramAuto = 1","VramPack = 1","VramStats = 1",
                     "KdaCompact = 1","RouterBatch = 1","MxKernel = 'I'","CacheBalance = 2","ReadAheadGB = 0"):
            self.assertIn(flag,ps)
        self.args.verify_only=True
        def verify(folder,job,cfg,quality,earlier):
            return run(SimpleNamespace(check_logits=quality),folder,job,cfg,earlier,print)
        with patch.object(b,"saved_result",side_effect=verify):
            r.finish(self.args,self.folder,self.plan,rows,{},lambda x:None)
            (self.folder/"recommendation.ps1").write_text("wrong")
            with self.assertRaisesRegex(ValueError,"differs"):
                r.finish(self.args,self.folder,self.plan,rows,{},lambda x:None)

    def test_resume(self):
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
