"""Kimi K3.1 r35. Additional tiles, deterministic routes and paired export."""
import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r35 as r
import bench_kimi_k31_r27 as b
import k35_tiles as t
import k34_sync as sync


class Bench35(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)

    def test_stats(self):
        cfg=r.profile(True,1,1)
        log=(f"[K34-INDEX] root={r.TILE16_ROOT} records=4096 staged=0\n"
             f"[K35-INDEX] root={r.ROOT} records=6993 staged=0\n"
             "[K35-DRAFT] curve=1\n[K34-PAGES] large pages before GPU staging\n"
             "[K35-LAYERS] extra=1 kernel=1 calls=192 tiled=191 rows=256 waves=8 cpu_s=0.1\n"
             "[K34-LAYOUT] native=700 tiled=300 one=800 two=200 many=0 checked=6000\n")
        row={"decode_experts":"1000","steps":1,"proposed":1,"tokens":2,"decode_s":1,
             **{f"expert_rows_{i}":n for i,n in enumerate([800,200]+[0]*6,1)}}
        row.update(r.layer_stats(log,cfg,row))
        self.assertEqual(row["focus_ms_tok"],50)
        self.assertEqual(r.prev.layout_stats(log,cfg,row)["layout_pct"],30)
        for a,z in (("tiled=191","tiled=193"),("6993","6992"),("curve=1","curve=0"),
                    ("staged=0","staged=1"),("rows=256","rows=255"),("0.1","nan"),
                    ("kernel=1","kernel=0"),(r.ROOT,"a"*64)):
            with self.assertRaises(ValueError):
                r.layer_stats(log.replace(a,z),cfg,row)

    def test_fixed_comparison(self):
        row=dict(task="cpp",steps=4,kept=7,proposed=8,focus_calls=89,focus_rows=128,
                 disk_prefill_route="pre",disk_decode_route="dec",tag="curve",**r.profile(curve=1))
        r.check_routes(dict(row,wall_s=42),[row])
        r.check_routes(dict(row,K3_DRAFT_CURVE="2",steps=3),[row])
        with self.assertRaises(b.QualityError):
            r.check_routes(dict(row,disk_decode_route="other"),[row])

    def test_layers(self):
        base={(1,n) for n in range(175)}
        base.update((l,e) for l in range(7,11) for e in range(896))
        base.update((11,n) for n in range(337))
        extra=t.selected(base)
        self.assertEqual(len(extra),6993)
        self.assertFalse(base.intersection(extra))
        union=base.union(extra)
        for l in t.LAYERS:
            self.assertTrue(all((l,e) in union for e in range(896)))
        with self.assertRaises(ValueError):
            t.selected(base-{(1,0)})

    def test_extension_copy(self):
        source=self.folder/"D"/t.SUBDIR
        dest=self.folder/"E"/t.SUBDIR
        source.mkdir(parents=True)
        dest.parent.mkdir()
        data=b"d"*128
        idx=(t.pack.HEADER.pack(t.pack.MAGIC,1,len(data))+t.pack.ENTRY.pack(1,2,3,4,8)
             +hashlib.sha256(data).digest())
        (source/t.pack.DATA).write_bytes(data)
        (source/t.pack.INDEX).write_bytes(idx)
        opts=dict(replace_root=hashlib.sha256(idx).hexdigest(),extension=True)
        with (patch.object(sync,"shards",return_value={}),patch.object(sync,"check_idle"),
              patch.object(t.pack,"SIZE",len(data)),contextlib.redirect_stdout(io.StringIO())):
            sync.copy(source,[dest.parent],True,**opts)
            self.assertFalse(dest.exists())
            sync.copy(source,[dest.parent],**opts)
            self.assertFalse((dest.parent/t.pack.SUBDIR).exists())
            self.assertEqual((dest/t.pack.DATA).read_bytes(),data)
            (dest/t.pack.DATA).write_bytes(b"keep")
            with self.assertRaises(ValueError):
                sync.copy(source,[dest.parent],**opts)
            self.assertEqual((dest/t.pack.DATA).read_bytes(),b"keep")

    def test_resume(self):
        args=r.options(["--ordinary-pages","--output",str(self.folder)])
        self.assertTrue(all(x["K3_LARGE_PAGES_GB"]=="0" for x in b.profiles(args).values()))
        with (patch.object(b,"preflight",return_value={}),patch.object(b,"digest",return_value="test"),
              patch.object(b,"check_idle"),patch.object(r,"check_tiles"),contextlib.redirect_stdout(io.StringIO())):
            with patch.object(b,"execute",side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
                b.main(args)
            folder=next(self.folder.glob("*-speed"))
            again=r.options(["--resume",str(folder),"--verify-only"])
            self.assertTrue(again.ordinary)
            with patch.object(b,"execute") as launch:
                b.main(again)
                launch.assert_not_called()

    def test_selection(self):
        args=r.options(["--profiles","stock","bias8"])
        profiles=b.profiles(args)
        plan=dict(version="r35",check_logits=False,profiles=profiles,jobs=list(b.jobs(args)),
                  paired_passes=3,splits=args.splits)
        def run(opts,folder,job,cfg,earlier,tell):
            tag,rep,task,limit,name=job
            if task=="context":
                return dict(tag=tag,profile=name,task=task,decode_s=30,prefill_s=120)
            ref=b.reference(task,limit)
            return dict(tag=tag,rep=rep,task=task,limit=limit,profile=name,**cfg,
                        tokens=int(ref["tokens"]),prompt=int(ref["prompt_tokens"]),eos=int(ref["eos"]),
                        decode_s=90 if name=="bias8" else 100,prefill_s=30,startup_s=11,
                        wall_s=145,first_token_s=41,output_sha256=ref["output_sha256"],
                        steps=10,focus_tiled=12,focus_calls=13,focus_cpu_s=2,
                        logits_sha256=ref["logits_sha256"] if opts.check_logits else "")
        rows=[run(args,self.folder,j,profiles[j[-1]],[],print) for j in plan["jobs"]]
        with patch.object(b,"checked_run",side_effect=run):
            note=r.finish(args,self.folder,plan,rows,{},lambda x:None)
        self.assertIn("wins for bias8 3/3",note)
        ps=(self.folder/"recommendation.ps1").read_text()
        for flag in ("TileKernel = 1","DraftCurve = 1",f"TileRoot = '{t.TILE16_ROOT}'",
                     f"TileExtra = '{t.ROOT}'","MxKernel = 'I'"):
            self.assertIn(flag,ps)
