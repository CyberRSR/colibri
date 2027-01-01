"""K3.1 Pro prompt profiles, transfer ownership counters and paired timing."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r40 as bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.exe=self.root/"host"
        self.exe.write_bytes(b"[K39-CACHE] [K39-PROMPT] [K40-PROMPT] [K40-POLICY]")
        (self.root/"coli_cuda_k3.dll").write_bytes(b"k3cu_moe_submit40 k3cu_shared_prompt40 k3cu_trim40")
        self.args=SimpleNamespace(exe=self.exe,phase="speed")

    def test_profiles(self):
        control,release=[bench.settings(p,self.args)[1] for p in bench.DEFAULT]
        self.assertEqual(release,dict(control,K3_PROMPT_CUTOFF="640",K3_PROMPT_SHARED="1"))
        self.assertEqual((release["K3_UPLOAD"],release["K3_GPU_PIN_GB"],release["K3_TILE_BYPASS"]),("0","0","1"))
        for p in ("cpu-mix1","pipe-pieces","slot-min16","packed-order13","stage-mix4"):
            with self.assertRaises(ValueError): bench.settings(p,self.args)
        with self.assertRaises(ValueError): bench.engine("r39",SimpleNamespace(baseline_exe=None))
        (self.root/"coli_cuda_k3.dll").write_bytes(b"old")
        with self.assertRaises(ValueError): bench.settings("pipe",self.args)

    def test_counts(self):
        cfg=bench.settings("slot-pieces",self.args)[1]
        row=dict(cfg,profile="slot-pieces",engine_log="x.log",gpu_jobs=2,gpu_rows=64,prompt=161,disk_prefill_groups=92)
        log=("[K40] upload=4 min_rows=0 tail=0 cpu_only=0\n"
             "[K40-QUEUE] pieces=2 order=0 wake=0 wave=4\n"
             "[K40-PROMPT] skipped=0 tails=0 layers=92 early=1 parts=3\n"
             f"[K40-CUDA] submitted=2 direct=2 bytes={2*bench.old.pack.LENGTH[2]} staged=0 stage_s=0 submit_s=1 wait_s=0\n")
        path=self.root/"x.log"
        with patch.object(bench.prev,"check"):
            path.write_text(log)
            bench.check(self.root,row.copy())
            for bad in ["parts=3","bytes=","submitted=2","direct=2","layers=92","staged=0"]:
                path.write_text(log.replace(bad,bad+"9"))
                with self.assertRaises(ValueError): bench.check(self.root,row.copy())

    def test_paired(self):
        rows=[dict(rep=i,profile=p,task=t,tokens=100,eos=0,prompt=200,accepted_route="a",
                   logits_sha256="",output_sha256="b",disk_prefill_route="c",prefill_s=pre,
                   decode_s=100,first_token_s=pre+10,wall_s=pre+110)
              for i in [1,2] for t in ["cpp","py"] for p,pre in [("r39",50),("candidate",49)]]
        def passes():
            return list(bench.comparison(rows,"speed"))[0][-1]
        self.assertTrue(passes())
        rows[-1]["decode_s"]=106
        self.assertFalse(passes())
        rows[-1]["accepted_route"]="changed"
        with self.assertRaises(ValueError): passes()
        rows.pop()
        with self.assertRaises(ValueError): passes()

if __name__=="__main__":
    unittest.main()
