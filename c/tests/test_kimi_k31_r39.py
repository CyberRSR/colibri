"""K3.1 storage diagnostics and release gate, no model required."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r39 as b


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.exe=self.root/"host"
        self.exe.write_bytes(b"[K39-CACHE] [K39-PROMPT]")
        self.args=SimpleNamespace(exe=self.exe,phase="speed")

    def test_settings(self):
        cfg=b.settings("win32-seed-merge-plain-gpu2",self.args)[1]
        self.assertEqual((cfg["K3_ADMIT_SLOTS"],cfg["K3_PROMPT_HEAT"],cfg["K3_IO_PACE"],
                          cfg["K3_PREFETCH"],cfg["K3_PREFETCH_ADAPT"],cfg["K3_PROMPT_ORDER"]),
                         ("32","1","2","0","0","2"))
        self.assertEqual((cfg["K3_GPU_PIN_GB"],cfg["AUTOPIN"],cfg["K3_TILE_BYPASS"]),("0","0","1"))
        for bad in ["trace","win90","read0","seed-gpu3"]:
            with self.assertRaises(ValueError): b.settings(bad,self.args)
        self.exe.write_bytes(b"old")
        with self.assertRaises(ValueError): b.settings("win8",self.args)

    def test_trace(self):
        r=dict(decode_waves=1,decode_experts=3,expert_rows_1=2,expert_rows_2=1,
               decode_work0=3,decode_work1=4,disk_decode_wait_s=.002)
        self.exe.write_text("step,layer,left,ready,s1,s2,readers,outstanding_bytes,completed_bytes,compute_us,wait_us,ccd0,ccd1\n"
                            "2,1,7,3,2,1,12,10000,5000,4500,2000,3,4\n")
        b.waves(self.exe,r)
        self.assertEqual(r["wave_p99_ms"],4.5)
        with self.assertRaises(ValueError): b.waves(self.exe,dict(r,decode_work0=0))
        self.exe.write_bytes(self.exe.read_bytes()+b"\n")
        with self.assertRaises(ValueError): b.waves(self.exe,r)

    def test_activity(self):
        row=dict(b.settings("win32-seed-merge-gpu2",self.args)[1],profile="candidate",engine_log="host",
                 K3_PREFETCH="1",task="cpp",misses=60,tokens=320)
        sample=("[K3-CUDA] experts: 92 steps, 21 experts, 794 rows on the GPU; copying their bytes 4.7s\n"
                "[K39-PROMPT] order=2 jobs=21 rows=794\n"
                "[K39-CACHE] window=32 prompt=1 seeds=12 temporary=1 bytes=16773120 pace=2 deferred=150 merged=40\n")
        self.exe.write_text(sample)
        b.check(self.root,row)
        for key in ["merged=40","window=32","seeds=12","bytes=16773120","jobs=21"]:
            self.exe.write_text(sample.replace(key,key.split("=")[0]+"=0"))
            with self.assertRaises(ValueError): b.check(self.root,row.copy())

    def test_balanced_pairs(self):
        rows=[dict(rep=i,profile=p,task=t,tokens=20,decode_s=100 if p=="r38" else 97,
                   wall_s=150 if p=="r38" else 147)
              for i in [1,2] for t in ["cpp","py"] for p in ["r38","fast"]]
        self.assertTrue(list(b.compare(rows))[0][-1])
        self.assertFalse(list(b.compare(rows[:4])))
        with self.assertRaises(ValueError): list(b.compare(rows[:-1]))
        for change in (dict(wall_s=170),dict(decode_s=102)):
            self.assertFalse(list(b.compare(rows[:-1]+[dict(rows[-1],**change)]))[0][-1])

if __name__=="__main__":
    unittest.main()
