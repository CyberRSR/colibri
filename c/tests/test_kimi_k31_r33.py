"""r33 scheduler, telemetry, controls, restart and export without a checkpoint."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r33 as r
import bench_kimi_k31_r27 as b


class Bench33(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.args=r.options(["--profiles","stock","route16"])
        self.profiles=b.profiles(self.args)
        self.plan=dict(profiles=self.profiles,jobs=list(b.jobs(self.args)),splits=self.args.splits,
                       check_logits=False,version=r.VERSION,hashes={},paired_passes=3)

    def test_schedule(self):
        args=r.options([])
        profiles=b.profiles(args)
        self.assertEqual(len(list(b.jobs(args))),22)
        self.assertEqual(args.output.name,"bench-r33")
        self.assertEqual(len(set(tuple(sorted(x.items())) for x in profiles.values())),11)
        for cfg in profiles.values():
            self.assertEqual({k:v for k,v in cfg.items() if k in r.vram.PROFILES["autoI"]},
                             r.vram.PROFILES["autoI"])
        for n in (4,8,16,24,32,48):
            self.assertEqual(profiles["chain"+str(n)]["K3_CHAIN_LAYERS"],str(n))
        self.assertEqual(profiles["stock"]["K3_DSA_MIRROR"],"0")
        with self.assertRaises(ValueError):
            r.options(["--profiles","chain4","stock"])

    def test_stats(self):
        log=("[K33-CHAIN] requested=16 layers=16 route=1 dsa=2 nk=12 nm=4 nr=15 aux=590065664 "
             "kda=192 mla=64 routed=240 partial=24 rows=828 fallback=0 kda_s=0.25 mla_s=0.12 "
             "route_s=0.05 settle_s=0.002 sync_s=0.008\n"
             "[K33-KV] limit=536870912 allocated=88080384 growth=28 picks=1656 uploaded=86544 "
             "reused=1285944 kv_up=14148 kv_reuse=214324 pick_s=0.115922\n")
        row=dict(steps=16, proposed=53, prompt=3537, partial=2, router_calls=2704)
        def parse(s):
            return r.chain_stats(s,self.profiles["route16"],row)
        self.assertFalse(parse(log)["chain_ineligible"])
        for a,z in [("layers=16","layers=15"),("fallback=0","fallback=1"),("picks=1656","picks=0"),
                    ("partial=24","partial=12"),("reused=1285944","reused=0"),("growth=28","growth=24"),
                    ("kv_up=14148","kv_up=0"),("routed=240","routed=239"),("rows=828","rows=820")]:
            with self.subTest(a=a),self.assertRaises(b.QualityError):
                b.validate(parse(log.replace(a,z)),"context",64,[])
        for bad in (log+log,"",log.replace("0.25","nan")):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_planner(self):
        calls=[]
        def run(opts,folder,job,cfg,earlier,tell):
            tag,rep,task,limit,name=job
            calls.append(tag)
            if task=="context":
                self.assertTrue(opts.check_logits)
                self.assertEqual(cfg["K3_KV_GEN"],"1")
                if name in r.INDEXERS:
                    self.assertEqual(cfg["K3_CHAIN_LAYERS"],"0")
                    self.assertEqual(cfg["K3_DSA_MIRROR"],"1" if name=="serial" else "2")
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
        self.assertIn("wins for route16 3/3",result)
        self.assertEqual(calls[-4:],["index-serial","index-batch","verify-cpp-route16","verify-py-route16"])
        with (self.folder/"dsa.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))),4)
        ps=(self.folder/"recommendation.ps1").read_text()
        for flag in ("SharedLayers = 92","VramAuto = 1","VramPack = 1","KdaCompact = 1",
                     "ChainLayers = 16","ChainRoute = 1","ChainMB = 512","DsaMirror = 2","MxKernel = 'I'"):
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
            plan=json.loads((folder/"plan.json").read_text())
            plan["dsa_controls"]["batch"]["K3_DSA_MIRROR"]="1"
            (folder/"plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,"Plan mismatch"):
                b.main(again)
        self.assertFalse((folder/"recommendation.ps1").exists())

    def test_batch_failure_never_selects_chain(self):
        def run(opts,job,cfg,earlier):
            if job[-1]=="batch":
                raise b.QualityError("different output")
            return dict(profile=job[-1],decode_s=30)
        note,ok=r.long_controls(self.args,self.folder,self.plan,[],run,lambda msg:None)
        self.assertFalse(ok)
        self.assertIn("batch",note)

    def test_history(self):
        import types
        args=["--history","16","--output",str(self.folder)]
        def session(a,folder,env,tag,turns):
            self.assertEqual(env["SERVE"],"1")
            self.assertEqual(env["K3_SESSIONS"],"0")
            wire=turns[0][1].encode()
            self.assertTrue(wire.startswith(b"K3CHAT1\nM user "))
            self.assertLess(len(wire),16*1024*1024)
            (folder/(tag+".log")).write_text("[K32-STATE] calls=1 partial=0\n"
                "[K3] prompt of 16395 tokens (0 reused) in 9.0s\n")
            return [dict(tokens=64,prompt=16395,tok_s=1.5,text_sha256="X",tool_sha256="Y")]
        stats=dict(chain_fallback=0,chain_ineligible="")
        with (patch.dict(sys.modules,{"bench_kimi_k31_r28_sessions":types.SimpleNamespace(session=session)}),
              patch.object(b,"preflight",return_value={}),patch.object(b,"check_idle"),
              patch.object(r,"chain_stats",return_value=stats),contextlib.redirect_stdout(io.StringIO())):
            r.history(args)
        folder=next(self.folder.glob("*-history"))
        with (folder/"history.csv").open(newline="") as stream:
            self.assertEqual([x["matched"] for x in csv.DictReader(stream)],["1","1"])
        self.assertFalse((folder/"recommendation.ps1").exists())
