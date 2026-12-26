"""K3.1 r34 layout, copy safety, scheduler and quality gates."""
import contextlib
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r34 as r
import bench_kimi_k31_r27 as b
import k34_pack as pack
import k34_copy


class Bench34(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.root="d"*64

    def options(self,*args):
        with patch.object(pack,"digest",return_value=bytes.fromhex(self.root)):
            return r.options(list(args))

    def test_stats(self):
        cfg=dict(r.profile("K",True),K3_TILE_ROOT=self.root)
        log=(f"[K34-PAGES] large pages before GPU staging\n[K34-INDEX] root={self.root} records=20 staged=0\n"
             "[K34-LAYOUT] native=6 tiled=2 one=4 two=3 many=1 checked=2\n")
        row={"decode_experts":8,**{f"expert_rows_{i}":n for i,n in enumerate([4,3,1,0,0,0,0,0],1)}}
        self.assertEqual(r.layout_stats(log,cfg,row)["layout_pct"],25)
        for a,z in (("tiled=2","tiled=0"),("staged=0","staged=1"),("one=4","one=3"),
                    ("checked=2","checked=21"),(self.root,"a"*64),("K34-PAGES","unused")):
            with self.assertRaises(ValueError):
                r.layout_stats(log.replace(a,z),cfg,row)
        with self.assertRaises(ValueError):
            r.layout_stats(log,r.profile(),row)

    def test_resume(self):
        args=self.options("--ordinary-pages","--output",str(self.folder))
        self.assertEqual(len(list(b.jobs(args))),8)
        with (patch.object(b,"preflight",return_value={}),patch.object(b,"digest",return_value="test"),
              patch.object(b,"check_idle"),
              patch.object(r,"check_tiles"),patch.object(b,"execute",side_effect=KeyboardInterrupt),
              contextlib.redirect_stdout(io.StringIO()),self.assertRaises(KeyboardInterrupt)):
            b.main(args)
        folder=next(self.folder.glob("*-speed"))
        again=self.options("--resume",str(folder),"--verify-only")
        self.assertTrue(again.ordinary)
        with (patch.object(b,"preflight",return_value={}),patch.object(b,"digest",return_value="test"),
              patch.object(r,"check_tiles"),
              patch.object(b,"execute") as launch,contextlib.redirect_stdout(io.StringIO())):
            b.main(again)
            launch.assert_not_called()
            again.tile_root="e"*64
            with self.assertRaisesRegex(ValueError,"Plan mismatch"):
                b.main(again)

    def test_fallback(self):
        calls=[]
        def run(args):
            calls.append({c["K3_LARGE_PAGES_GB"] for c in b.profiles(args).values()})
            if len(calls)==1:
                raise r.PagesUnavailable("1450")
        with patch.object(b,"main",side_effect=run),contextlib.redirect_stdout(io.StringIO()):
            r.main(["--profiles","stock","nativeK"])
        self.assertEqual(calls,[{"16"},{"0"}])

    def test_copy(self):
        source=self.folder/"source"
        target=self.folder/"target"
        source.mkdir()
        target.mkdir()
        for i in range(188):
            (target/f"{i}.safetensors").touch()
        data=b"a"*128
        (source/pack.DATA).write_bytes(data)
        index=pack.HEADER.pack(pack.MAGIC,1,len(data))+pack.ENTRY.pack(1,2,3,4,8)+hashlib.sha256(data).digest()
        (source/pack.INDEX).write_bytes(index)
        with patch.object(pack,"SIZE",len(data)),contextlib.redirect_stdout(io.StringIO()):
            k34_copy.copy(source,[target],True)
            self.assertFalse((target/pack.SUBDIR).exists())
            k34_copy.copy(source,[target])
            k34_copy.copy(source,[target])
            dest=target/pack.SUBDIR/pack.DATA
            dest.write_bytes(b"b"*128)
            with self.assertRaises(ValueError):
                k34_copy.copy(source,[target])
            self.assertEqual(dest.read_bytes(),b"b"*128)
            self.assertEqual(len(list(target.glob("*.safetensors"))),188)

    def test_source_guard(self):
        blob=b"t"*64
        data=pack.HEADER.pack(pack.MAGIC,1,len(blob))+pack.ENTRY.pack(1,2,3,4,8)+hashlib.sha256(blob).digest()
        (self.folder/pack.DATA).write_bytes(blob)
        (self.folder/pack.INDEX).write_bytes(data)
        root=hashlib.sha256(data).hexdigest()
        with (patch.object(pack,"SIZE",len(blob)),patch.object(pack,"records",return_value={(1,2):("weights",9)}),
              patch.object(pack.subprocess,"run") as call):
            with self.assertRaisesRegex(ValueError,"Invalid record"):
                pack.verify_source(self.folder,self.folder,root,"test")
            call.assert_not_called()
            (self.folder/pack.INDEX).write_bytes(b"short")
            with self.assertRaisesRegex(ValueError,"Truncated"):
                pack.validate(self.folder,hashlib.sha256(b"short").hexdigest())

    def test_paired(self):
        args=self.options()
        profiles=b.profiles(args)
        plan=dict(version="r34",check_logits=False,profiles=profiles,jobs=list(b.jobs(args)),
                  paired_passes=3,splits=args.splits)
        calls=[]
        def run(opts,folder,job,cfg,earlier,tell):
            tag,rep,task,limit,name=job
            calls.append(tag)
            if task=="context":
                self.assertTrue(opts.check_logits)
                return dict(tag=tag,profile=name,task=task,decode_s=30,prefill_s=120)
            ref=b.reference(task,limit)
            return dict(tag=tag,rep=rep,task=task,limit=limit,profile=name,**cfg,
                        tokens=int(ref["tokens"]),prompt=int(ref["prompt_tokens"]),eos=int(ref["eos"]),
                        decode_s=90 if name=="tile16K" else 100,prefill_s=30,
                        startup_s=11,wall_s=145,first_token_s=41,output_sha256=ref["output_sha256"],
                        logits_sha256=ref["logits_sha256"] if opts.check_logits else "")
        rows=[run(args,self.folder,j,profiles[j[-1]],[],print) for j in plan["jobs"]]
        with patch.object(b,"checked_run",side_effect=run):
            result=r.finish(args,self.folder,plan,rows,{},lambda x:None)
        self.assertEqual(len(calls),20)
        self.assertEqual(calls[-2:],["verify-cpp-tile16K","verify-py-tile16K"])
        self.assertIn("wins for tile16K 3/3",result)
        ps=(self.folder/"recommendation.ps1").read_text()
        for flag in ("ChainLayers = 48","MxKernel = 'K'","EarlyPages = 1",f"TileRoot = '{self.root}'"):
            self.assertIn(flag,ps)
