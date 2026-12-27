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
import k34_sync
import k34_full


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

    def test_full_bank_preflight(self):
        from pathlib import PureWindowsPath
        drives=[PureWindowsPath(v+":/model") for v in "EFCD"]
        with self.assertRaisesRegex(ValueError,"distinct drives"):
            k34_full.check_dirs(drives[:3]+[drives[0]])
        with patch.object(PureWindowsPath,"glob",create=True,return_value=range(187)):
            with self.assertRaisesRegex(ValueError,"original shards"):
                k34_full.check_dirs(drives)
        with patch.object(PureWindowsPath,"glob",create=True,return_value=range(188)):
            with patch.object(pack,"validate",return_value=82432) as validate:
                k34_full.check_dirs(drives,True)
                self.assertEqual(validate.call_count,4)
                validate.assert_called_with(drives[-1]/k34_full.FOLDER,k34_full.ROOT,True)
            with patch.object(pack,"validate",side_effect=[82432,4096]):
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    k34_full.check_dirs(drives)

    def test_full_bank_profiles(self):
        with patch.object(b,"preflight",return_value={}),patch.object(Path,"read_bytes",
                return_value=b"K3_TILE_FULL k3cu_moe_tile16"):
            for name in (["r34","bias8"] if k34_full.HAS_BIAS else ["r34"]):
                opts,cfg,_=k34_full.configuration(Path("kimi_k3.exe"),name)
                self.assertTrue(opts.full_tiles)
                self.assertEqual(cfg["K3_TILE_FULL"],k34_full.ROOT)
                self.assertFalse(cfg["K3_TILE_ROOT"])
                self.assertEqual(cfg.get("K3_TILE_EXTRA",""),"")
                self.assertEqual(cfg.get("K3_TILE_KERNEL","0"),"1" if name=="bias8" else "0")
                self.assertEqual(cfg.get("K3_DRAFT_CURVE","0"),"1" if name=="bias8" else "0")
                self.assertEqual(cfg["K3_CHAIN_LAYERS"],"48")

    def test_full_bank_rejects_mixed_layout(self):
        cfg=dict(r.profile("I",True),K3_TILE_ROOT="",K3_TILE_FULL=self.root)
        log=(f"[K34-PAGES] large pages before GPU staging\n[K34-INDEX] root={self.root} records=82432 staged=0\n"
             "[K34-LAYOUT] native=0 tiled=8 one=4 two=3 many=1 checked=1000\n")
        row={"decode_experts":8,**{f"expert_rows_{i}":n for i,n in enumerate([4,3,1,0,0,0,0,0],1)}}
        self.assertEqual(r.layout_stats(log,cfg,row)["layout_pct"],100)
        for old,new in (("native=0 tiled=8","native=1 tiled=7"),("82432","4096"),
                        ("staged=0","staged=1"),(self.root,"b"*64)):
            with self.assertRaises(ValueError):
                r.layout_stats(log.replace(old,new),cfg,row)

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

    def sync_fixture(self):
        source = self.folder/"source"/pack.SUBDIR
        target = self.folder/"mirror"
        dest = target/pack.SUBDIR
        for folder in (source, dest):
            folder.mkdir(parents=True)
            for i in range(188):
                (folder.parent/f"{i}.safetensors").touch()
        data = b"d"*128
        index = (pack.HEADER.pack(pack.MAGIC,1,len(data)) + pack.ENTRY.pack(1,2,3,4,8)
                 + hashlib.sha256(data).digest())
        (source/pack.DATA).write_bytes(data)
        (source/pack.INDEX).write_bytes(index)
        (dest/pack.DATA).write_bytes(b"o"*128)
        (dest/"unrelated.bin").write_bytes(b"keep")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(pack,"SIZE",len(data)))
        stack.enter_context(patch.object(k34_sync,"check_idle"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        root = hashlib.sha256(index).hexdigest()
        return source,target,dest,root

    def test_sync_replace_before_copy(self):
        source,target,dest,root = self.sync_fixture()
        (dest/pack.INDEX).write_bytes(b"stale")
        k34_sync.copy(source,[target],True,replace_root=root)
        self.assertEqual((dest/pack.DATA).read_bytes(),b"o"*128)
        install = k34_sync.install
        def guarded(src,path,digest):
            self.assertFalse(path.exists())
            self.assertEqual(path.parent,dest)
            install(src,path,digest)
        with patch.object(k34_sync,"install",side_effect=guarded) as write:
            k34_sync.copy(source,[target],replace_root=root)
            k34_sync.copy(source,[target],replace_root=root)
            self.assertEqual(write.call_count,2)
        self.assertEqual(pack.validate(dest,root,full=True),1)
        self.assertEqual(pack.validate(source,root,full=True),1)
        self.assertEqual((dest/"unrelated.bin").read_bytes(),b"keep")
        self.assertEqual(len(k34_sync.shards(target)),188)

    def test_sync_preflight_rejects_bad_source_alias_and_bad_mirror(self):
        source,target,dest,root = self.sync_fixture()
        for targets,pinned in [([target],"0"*64),([target,source.parent],root),
                               ([target,self.folder/"missing"],root)]:
            with self.assertRaises(ValueError):
                k34_sync.copy(source,targets,replace_root=pinned)
        (source/pack.DATA).write_bytes(b"x"*128)
        with self.assertRaisesRegex(ValueError,"SHA256"):
            k34_sync.copy(source,[target],replace_root=root)
        self.assertEqual((dest/pack.DATA).read_bytes(),b"o"*128)
        self.assertFalse((dest/pack.INDEX).exists())

    def test_sync_no_space_or_hardlink(self):
        source,target,dest,root = self.sync_fixture()
        with patch.object(k34_sync,"RESERVE",2**63), self.assertRaisesRegex(ValueError,"space"):
            k34_sync.copy(source,[target],replace_root=root)
        self.assertEqual((dest/pack.DATA).read_bytes(),b"o"*128)
        (dest/pack.INDEX).hardlink_to(source/pack.INDEX)
        with self.assertRaisesRegex(ValueError,"single regular"):
            k34_sync.copy(source,[target],replace_root=root)
        self.assertEqual((dest/pack.DATA).read_bytes(),b"o"*128)

    def test_sync_failed_copy_can_be_retried(self):
        source,target,dest,root = self.sync_fixture()
        with patch.object(k34_sync.shutil,"copyfileobj",side_effect=OSError("interrupted")), self.assertRaises(OSError):
            k34_sync.copy(source,[target],replace_root=root)
        self.assertFalse((dest/pack.DATA).exists())
        self.assertFalse(list(dest.glob("*.partial")))
        k34_sync.copy(source,[target],replace_root=root)
        self.assertEqual(pack.validate(dest,root,full=True),1)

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
