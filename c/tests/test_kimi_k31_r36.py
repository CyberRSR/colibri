"""Tests for row dispatch, trace replay, Windows I/O and paired validation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import bench_kimi_k31_r36 as r
import bench_kimi_k31_r35 as r35
import k36_replay as replay


class Bench36(unittest.TestCase):
    def test_selected_configuration(self):
        with patch.object(r.b,"preflight",return_value={}),patch.object(Path,"read_bytes",
                return_value=b"K3_TILE_FULL K3_TILE_MASK k3cu_moe_tile16"):
            _,candidate,_=r.full.configuration(Path("kimi_k3.exe"),"r36")
            _,base,_=r.full.configuration(Path("kimi_k3.exe"),"bias8")
            self.assertEqual(candidate,dict(base,**r.settings("r36:2:239:128")[1]))
            self.assertEqual(base["K3_PREFETCH_TOP"],"8")
            self.assertEqual(base["K3_DRAFT_CURVE"],"1")
        with patch.object(Path,"read_bytes",return_value=b"K3_TILE_FULL"):
            with self.assertRaisesRegex(ValueError,"r36 build"):
                r.full.configuration(Path("kimi_k3.exe"),"r36")

    def test_schedules(self):
        names = ["r35","candidate"]
        runs = list(r.jobs(names,"speed",2))
        self.assertEqual([x[-1] for x in runs],names+names[::-1]+names[::-1]+names)
        self.assertEqual(len({x[0] for x in runs}),8)
        self.assertEqual([x[2] for x in r.jobs(names[:1],"quality",1)],["cpp","py","context"])

    def test_profiles(self):
        self.assertEqual(r.settings(r.CONTROL)[1]["K3_TILE_KERNEL"],"1")
        self.assertEqual(r.settings("t:8:tile:128")[1]["K3_TILE_KERNEL"],"0")
        for mask in (0,1,128,239,255):
            _,opts = r.settings(f"m:2:{mask}:64:bpio")
            self.assertEqual(opts,dict(K3_TILE_BYPASS="1",K3_TILE_MASK=str(mask),
                K3_TILE_KERNEL="3",K3_WAVE_ROWS="64",K3_PREFETCH_TOP="2"))
        self.assertEqual(r.settings("off:0:1:128")[1]["K3_PREFETCH"],"0")
        _,three=r.settings("win:2:239:128:efc:bpio")
        self.assertEqual(three["K36_EFC"],"1")
        self.assertEqual(three["K3_MIRROR_SPLITS"],"1.2;1.2;1.1")
        self.assertEqual(r.b.reader_team(three),(3,12))
        self.assertEqual(three["K3_IO_DEPTH"],"4;4;4")
        self.assertEqual(three["K3_TILE_BYPASS"],"1")
        for name in ("r35:8:1:128","r35:8:bias:128:bpio","x:-1:1:128","x:17:1:128",
                     "x:1:-1:128","x:2:256:128","../x:1:1:128","x:1:1:128:bad","x:1:1:12"):
            with self.assertRaises(ValueError):
                r.settings(name)

    def test_layer_evidence(self):
        cfg=dict(r35.profile(curve=1),K3_TILE_FULL="root",K3_TILE_KERNEL="3",
                 K3_TILE_MASK="239",K3_TILE_BYPASS="1")
        log=("[K34-INDEX] root=root records=82432 staged=0\n"
             "[K36-TILE] mask=239\n[K35-DRAFT] curve=1\n"
             "[K35-LAYERS] extra=0 kernel=3 calls=192 tiled=192 rows=256 waves=8 cpu_s=0.1\n")
        for d in range(4):
            log+=(f"[K36-IO] drive={d} unbuffered=1 accepted={int(d!=3)} "
                  f"flags=8 status={int(d==3)} error=0\n")
        row={"decode_experts":"1000","steps":1,"proposed":1,"tokens":2,"decode_s":1}
        r35.layer_stats(log,cfg,row)
        self.assertEqual(row["bypass_drives"],"1110")
        self.assertEqual(row["bypass_storage"],"1110")
        efc=log[:log.index("[K36-IO] drive=3")]
        r35.layer_stats(efc,dict(cfg,K36_EFC="1"),row)
        self.assertEqual(row["bypass_storage"],"111")
        with self.assertRaises(ValueError):
            r35.layer_stats(efc,cfg,row)
        paused=log.replace("accepted=0 flags=8 status=1","accepted=1 flags=1 status=0")
        r35.layer_stats(paused,cfg,row)
        self.assertEqual(row["bypass_drives"],"1111")
        self.assertEqual(row["bypass_flags"],"8/8/8/1")
        self.assertEqual(row["bypass_storage"],"1110")
        for a,b in (("239","255"),("kernel=3","kernel=1"),("tiled=192","tiled=191"),
                    ("drive=2","drive=3"),("status=1","status=0"),("unbuffered=1","unbuffered=0")):
            with self.assertRaises(ValueError):
                r35.layer_stats(log.replace(a,b),cfg,row)
        with self.assertRaises(ValueError):
            r35.layer_stats(log,dict(cfg,K3_TILE_BYPASS="0"),row)

    def test_exact_routes(self):
        row=dict(tag="m",layout_native=0,layout_tiled=200,decode_experts="200",chain_layers=48,
                 chain_fallback=0,decode_live=910,shared_layers=58,overlap_calls=116,steps=2,
                 disk_prefill_route="pre",disk_decode_route="dec",proposed=5,kept=3,
                 output_sha256="text",logits_sha256="fp32",K3_PREFETCH="1")
        r.verify(row,[row])
        for k in ("disk_decode_route","disk_prefill_route","logits_sha256","output_sha256","kept"):
            with self.assertRaises(r.b.QualityError):
                r.verify(dict(row,**{k:"changed"}),[row])
        with self.assertRaises(ValueError):
            r.verify(dict(row,K3_PREFETCH="0",used=1),[])
        for k in ("chain_layers","decode_live","overlap_calls","layout_tiled"):
            with self.assertRaises(ValueError):
                r.verify(dict(row,**{k:0}),[])

    def test_replay(self):
        metrics={(n,v):1 for n in range(1,9) for v in replay.BASE}
        metrics[5,(-1,128)]=1.01
        self.assertEqual(replay.choose(metrics),239)
        rows=[dict(wave=0,batch=1,variant=v,repeat=j,ms=1+j) for v in range(3) for j in range(3)]
        self.assertEqual(replay.summarize(rows,replay.BASE,1,3,[1])[1,(-1,128)],2)
        for bad in (rows[:-1],rows+[rows[-1]],[*rows[:-1],dict(rows[-1],ms="nan")]):
            with self.assertRaises(ValueError):
                replay.summarize(bad,replay.BASE,1,3,[1])

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=("K31U1 896 16 17555456 91\nB 0 1\n"+
                  "".join(f"L {l} 91 0 0.0 0:1\n" for l in range(1,93))+"END 1\n").encode()
            trace=root/"check.routes"
            trace.write_bytes(data)
            row=dict(steps=1,engine_log="check.log",trace_sha256=hashlib.sha256(data).hexdigest())
            (root/"quality-0-cpp-bias8.json").write_text(json.dumps(row))
            self.assertEqual(len(replay.trace(root,"cpp")),92)
            trace.write_bytes(data+b"x")
            with self.assertRaises(ValueError):
                replay.trace(root,"cpp")


if __name__=="__main__":
    unittest.main()
