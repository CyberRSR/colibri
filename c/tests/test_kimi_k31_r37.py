"""Kimi K3.1 r37 profile, evidence and paired replay controls."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r37 as r
import bench_kimi_k31_r35 as r35


class Bench37(unittest.TestCase):
    def test_control(self):
        _,base=r.settings("r361")
        self.assertEqual(base,r.prev.settings("r361:2:239:128:efc:bpio")[1])
        _,new=r.settings(r.DEFAULT[1])
        self.assertEqual(new,dict(base,K3_TILE_FAST="37",K3_CACHE_POLICY="2",K3_VRAM_EXTRA_MB="384",
                                  RAM_GB="180",K3_MIRROR_SPLITS="1.1;1.1;0.8"))
        self.assertEqual(r.prev.b.reader_team(new),(3,12))
        self.assertEqual(new["K3_TILE_BYPASS"],"1")

    def test_ram180(self):
        _,opts=r.settings("custom:15:2:ram180")
        self.assertEqual(opts["RAM_GB"],"180")
        self.assertEqual(opts["K3_MIRROR_SPLITS"],"1.1;1.1;0.8")
        self.assertEqual(opts["K36_EFC"],"1")
        self.assertEqual(opts["K3_CACHE_POLICY"],"2")
        _,alt=r.settings("other:15:2:balanced")
        self.assertEqual(alt,dict(opts,K3_MIRROR_SPLITS="1.2;1.2;1.1"))

    def test_settings(self):
        for i in range(64):
            name,opts=r.settings(f"fast{i}:{i}:0:1:255")
            self.assertEqual((name,opts["K3_TILE_FAST"]),(f"fast{i}",str(i)))
            self.assertEqual((opts["K3_PREFETCH_TOP"],opts["K3_TILE_MASK"]),("1","255"))
        for spec in ("r361:1:1","R361:1:1","bad:64:1","a:1:3","a:1:0:17",
                     "a:1:0:2:256","a:1","a:1:1:","../:3:0","a:2:-1"):
            with self.assertRaises(ValueError):
                r.settings(spec)

    def test_direct_and_gpu(self):
        _,opts=r.settings("native:53:2:ram180:gpu:off")
        self.assertEqual(opts["K3_VRAM_EXTRA_MB"],"384")
        self.assertEqual(opts["K3_TILE_BYPASS"],"0")
        with tempfile.TemporaryDirectory() as tmp:
            row=dict(engine_log="a.log",tag="case",expert_rows_1=3,expert_rows_2=1,**opts)
            folder=Path(tmp)
            data=("[K3][RAM_GB=180.0] resident\n[K37-PAIR] s1=3 s2=1 input_copy_bytes_saved=20160\n"
                  "[K37-FUSE] rows=2 scratch_copy_bytes_saved=53248\n")
            for bad in ("s1=3","s2=1","20160","53248","K37-FUSE","K37-PAIR"):
                (folder/"a.log").write_text(data.replace(bad,"0"))
                with self.assertRaises(ValueError):
                    r.check_run(folder,row)
            (folder/"a.log").write_text(data)
            r.check_run(folder,row)
            self.assertEqual(row["pair_s1"],3)

    def test_summary(self):
        opts=dict(K3_TILE_FAST="0",K3_CACHE_POLICY="0",RAM_GB="174",K3_PREFETCH="1",
                  bypass_storage="111",shared_layers=58,task="cpp",tokens=320,decode_s=200)
        base=dict(opts,**r.settings("r361")[1],profile="r361")
        alt={**opts,**r.settings("custom:15:2:ram180")[1],"profile":"custom",
             "decode_s":160,"shared_layers":54,"bypass_storage":"110"}
        s=r.comparison([base,alt],False)
        for needle in ("+25.00%","-RamGB 180","-TileFast 15","-CachePolicy 2","GPU shared","paused"):
            self.assertIn(needle,s)
        self.assertNotIn("+25.00%",r.comparison([base,alt],True))
        self.assertIn("paused",r.comparison([base,alt],True))

    def test_ram_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            row=dict(engine_log="a.log",tag="case",RAM_GB="180")
            folder=Path(tmp)
            (folder/"a.log").write_text("[K3][RAM_GB=174.0] resident")
            with self.assertRaises(ValueError):
                r.check_run(folder,row)
            del row["RAM_GB"]
            r.check_run(folder,row)
            self.assertEqual(row["RAM_GB"],"174")

    def test_markers(self):
        cfg=dict(r35.profile(curve=1),K3_TILE_FULL="root",K3_TILE_FAST="15")
        row=dict(decode_experts=300,steps=1,proposed=1,tokens=2,decode_s=1)
        log=("[K34-INDEX] root=root records=82432 staged=0\n[K35-DRAFT] curve=1\n"
             "[K35-LAYERS] extra=0 kernel=0 calls=192 tiled=192 rows=256 waves=8 cpu_s=0.1\n")
        marker="[K37-TILE] fast=15\n"
        r35.layer_stats(log+marker,cfg,row)
        r35.layer_stats(log,dict(cfg,K3_TILE_FAST="0"),row)
        for bad in (log,log+marker+marker,log+marker.replace("15","1")):
            with self.assertRaises(ValueError):
                r35.layer_stats(bad,cfg,row)


if __name__=="__main__":
    unittest.main()
