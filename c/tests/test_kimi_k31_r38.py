"""Lossless compact-bank, resume and measurement checks without a checkpoint."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r38 as b
import k38_pack as k


class IndexTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.rows=[[1,0,1,2,64,0,k.LENGTH[2],2],[92,895,3,4,128,k.LENGTH[2],k.LENGTH[4],4]]
        self.size=sum(k.LENGTH.values())
        with (self.folder/"hot.bin").open("xb") as f:
            f.truncate(self.size)

    def publish(self,rows,source=k.PARENT,version=k.MAGIC):
        data=k.HEAD.pack(version,len(rows),k.ENTRY.size,bytes.fromhex(source))
        data+=b"".join(k.ENTRY.pack(*entry) for entry in rows)+bytes(32)
        (self.folder/"hot.idx").write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_alignment_and_lengths(self):
        self.assertEqual(80+k.COUNT*k.ENTRY.size,3297360)
        self.assertEqual(k.LENGTH[2]+4096,16*2**20)
        self.assertEqual(k.LENGTH[4]%4096,0)
        self.assertEqual(70822*k.LENGTH[2]+11610*k.LENGTH[4],k.TOTAL)
        root=self.publish(self.rows)
        self.assertEqual(k.validate(self.folder,root,sample=True),2)
        with self.assertRaises(ValueError): k.validate(self.folder,root)
        with self.assertRaises(ValueError): k.validate(self.folder,root,sample=True,full=True)
        with self.assertRaises(ValueError): k.validate(self.folder,"f"*64,sample=True)
        with (self.folder/"hot.bin").open("rb+") as f: f.truncate(self.size-1)
        with self.assertRaises(ValueError): k.validate(self.folder,root,sample=True)

    def test_invalid_records_even_with_matching_hash(self):
        for index,value in [(0,93),(1,896),(4,1),(5,0),(5,k.LENGTH[2]+4096),
                            (6,k.LENGTH[2]),(7,3)]:
            with self.subTest(field=index,value=value):
                row=self.rows[1].copy()
                row[index]=value
                root=self.publish([self.rows[0],row])
                with self.assertRaises(ValueError): k.validate(self.folder,root,sample=True)
        for args in [dict(source="0"*64),dict(version=b"K38T16V2")]:
            root=self.publish(self.rows,**args)
            with self.assertRaises(ValueError): k.validate(self.folder,root,sample=True)
        self.rows[1][:2]=self.rows[0][:2]
        with self.assertRaises(ValueError): k.validate(self.folder,self.publish(self.rows),sample=True)

    def test_pinned_ids(self):
        c=Path(__file__).resolve().parents[1]
        for path in (c/"k38_format.h",c/"tools/start_kimi_k31_pro_4090.ps1"):
            self.assertIn(k.ROOT,path.read_text(encoding="utf-8"))
            self.assertIn(k.PARENT,path.read_text(encoding="utf-8"))


class SuiteTests(unittest.TestCase):
    def test_profiles(self):
        legacy,a=b.settings("legacy")
        compact,c=b.settings("compact")
        self.assertFalse(legacy)
        self.assertTrue(compact)
        self.assertEqual(c,dict(a,K3_SCALE_FIXED_CACHE="0",K3_SCALE_BIAS="0",K3_GPU_PIN_GB="0"))
        self.assertEqual(c["K3_MIRROR_SPLITS"],"1.1;1.1;1.0")
        self.assertEqual(b.settings("compact-fixed")[1]["K3_SCALE_FIXED_CACHE"],"1")
        self.assertEqual(b.settings("compact-bias")[1]["K3_SCALE_BIAS"],"1")
        self.assertEqual(b.settings("compact-c3-suffix")[1]["K3_DRAFT_LOOKUP"],"2")
        self.assertEqual(b.settings("compact-eco")[1]["K3_NO_ECO"],"1")
        self.assertEqual(b.settings("legacy-stock")[1]["K3_MIRROR_SPLITS"],"1.1;1.1;0.8")
        for invalid in ("r37","compact-c6","legacy-bias","compact-p9","compact-p0","compact-min100"):
            with self.assertRaises(ValueError): b.settings(invalid)

    def test_schedule(self):
        jobs=list(b.schedule(["a","b"],"speed",2))
        self.assertEqual(len(jobs),8)
        self.assertEqual([x[-1] for x in jobs if x[2]=="cpp"],["a","b","b","a"])
        self.assertEqual([x[-1] for x in jobs if x[2]=="py"],["b","a","a","b"])
        self.assertEqual({j[2] for j in b.schedule(["a"],"quality",1)},{"cpp","py","context"})

    def test_verifier(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)
            lines=(" 0 GiB of the cache's slots pinned\n[RAM_GB=180.0]\n[K37-FUSE] rows=1 scratch_copy_bytes_saved=26624\n"
                   "[K38-SCALE] narrow=3 wide=2 bias=0\n[K38-ACCEPT] rows=7 route=12345678abcdef00\n")
            (path/"run.log").write_text(lines)
            row=dict(b.settings("compact")[1],engine_log="run.log",tag="check",K3_TILE_FULL=k.ROOT,
                     bypass_storage="111",layout_native=0,layout_tiled=5,decode_experts=5,
                     chain_layers=48,chain_fallback=0,overlap_calls=63,steps=1,
                     shared_layers=63,vram_granted_mb=384,read_E_gb=1,read_F_gb=1,read_C_gb=1,
                     decode_peak=1024,decode_stride=16*2**20,decode_live=1024,decode_lent=0,
                     decode_weight_gb=(3*k.LENGTH[2]+2*k.LENGTH[4])/1e9,tokens=7,eos=0,
                     output_sha256="a",logits_sha256="b",prompt=32,disk_prefill_route="c",
                     kept=6,proposed=6,disk_decode_route="d")
            b.check_run(path,row,[])
            self.assertEqual((row["scale2_calls"],row["scale4_calls"]),(3,2))
            for key,wrong in [("decode_weight_gb",1),("decode_live",910),("tokens",6),
                              ("layout_native",1),("chain_fallback",1),("bypass_storage","011")]:
                with self.assertRaises(ValueError): b.check_run(path,dict(row,**{key:wrong}),[])
            other=dict(row,K3_DRAFT_CURVE="4",disk_decode_route="different")
            b.check_run(path,row,[other])
            for key in ("output_sha256","logits_sha256","accepted_route"):
                with self.assertRaises(b.b.QualityError):
                    b.check_run(path,row,[dict(other,**{key:"different"})])
            with self.assertRaises(b.b.QualityError):
                b.check_run(path,row,[dict(other,K3_DRAFT_CURVE="1")])


if __name__=="__main__":
    unittest.main()
