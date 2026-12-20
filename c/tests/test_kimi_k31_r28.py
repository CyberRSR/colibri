"""Verify r28 scheduling, saved diagnostics, and PowerShell recommendations."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_kimi_k31_r28 as r28
import bench_kimi_k31_r28_sessions as sessions
from bench_kimi_k31_r27 import jobs, profiles, reference, save_report, write_recommendation


class Bench28(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = r28.options([])
        self.plan = dict(profiles=profiles(self.args), jobs=list(jobs(self.args)),
                         splits=self.args.splits, check_logits=False, version="r28", hashes={})

    def test_schedule(self):
        self.assertEqual(len(self.plan["jobs"]), 18)
        fixed = self.plan["profiles"]["fixed"]
        self.assertEqual((fixed["K3_MX_KERNEL"], fixed["K3_I4_ROWS"], fixed["K3_IO_PER_DRIVE"],
                          fixed["K3_DRAFT_P"], fixed["K3_DRAFT_MAX"]), ("D","8","4","0.90","7"))
        for key in ("K3_DRAFT_COST","K3_DRAFT_HEAD","K3_DRAFT_LOOKUP","K3_DRAFT_ADAPT"):
            self.assertEqual(fixed[key], "0")
        for cfg in self.plan["profiles"].values():
            self.assertEqual(cfg["K3_DRAFT_STATS"], "1")
        plan = dict(self.plan, **{k:str(getattr(self.args,k)) for k in ("model","draft","mirrors","cache")})
        (self.root/"plan.json").write_text(json.dumps(plan))
        resumed = r28.options(["--resume",str(self.root)])
        self.assertEqual(list(jobs(resumed)), self.plan["jobs"])
        self.assertEqual(profiles(resumed), self.plan["profiles"])

    def test_recommendation(self):
        rows = []
        for tag,rep,task,limit,profile in self.plan["jobs"]:
            ref = reference(task,limit)
            rows.append(dict(tag=tag,rep=rep,task=task,limit=limit,profile=profile,
                             decode_s=100 if profile=="lookup" else 115,
                             prompt=int(ref["prompt_tokens"]), tokens=int(ref["tokens"]),
                             eos=int(ref["eos"]), output_sha256=ref["output_sha256"],
                             logits_sha256="", **self.plan["profiles"][profile]))
        checks = [dict(r,logits_sha256=reference(r["task"],r["limit"])["logits_sha256"])
                  for r in rows if r["profile"]=="lookup"]
        for runs,quality in ((rows[:-1],checks),(rows,checks[:-1])):
            self.assertIsNone(write_recommendation(self.root,self.plan,runs,{},quality))
        command = write_recommendation(self.root,self.plan,rows,{},checks)
        self.assertIn("-DraftP 0.70",command)
        self.assertIn("-DraftCost 1 -DraftHead 0 -DraftLookup 1",command)
        self.assertIn("MxKernel = 'D'",(self.root/"recommendation.ps1").read_text())

    def test_depths_and_judgments(self):
        cfg = self.plan["profiles"]["fixed"]
        totals = dict(steps=2, kept=1, proposed=3, tokens=4, eos=1, ready=1, joined=0, misses=1)
        sample = "[K31-COST] cost=0 head=0 lookup=0 adapt=0 scored=0 selected=0 searches=0 cold=0\n"
        for k in range(8):
            sample += (f"[K31-DEPTH] k={k} steps={int(k in (0,3))} kept={int(k==3)} "
                       f"rejected={int(k==3)} experts={int(k in (0,3))}\n")
        sample += "[K31-JUDGED] source=dspark 1/1 0/1 0/0 0/0 0/0 0/0 0/0\n"
        sample += "[K31-JUDGED] source=lookup 0/0 0/0 0/0 0/0 0/0 0/0 0/0\n"
        details = r28.draft_stats(sample,cfg,totals)
        row = dict(tag="x",task="py",profile="fixed",rep=1,tok_s=1.,decode_s=4.,wait_ms=2,read_gb_tok=10.,
                   rss_gb=151.,used=3,unused=2,refilled=1,**cfg,**totals,**details)
        save_report(self.root,self.plan,[row],"RUNNING")
        with (self.root/"depths.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data),8)
        self.assertEqual(data[3]["rejected"],"1")
        self.assertIn("1/1  0/1  0/0",(self.root/"summary.log").read_text())
        for broken in ("", sample.replace("k=4","k=5"), sample.replace("0/1","1/1"),
                       sample.replace("cost=0","cost=1")):
            with self.assertRaises(ValueError):
                r28.draft_stats(broken,cfg,totals)

    def test_old_build(self):
        with self.assertRaises(ValueError):
            r28.check_build(b"[K31-DEPTH]",b"k3cu_draft_begin")

    def test_restart_pairs(self):
        args = r28.options(["--profiles", "cost70"])
        def replay(args, folder, env, name, turns):
            self.assertEqual((env["K3_DRAFT_P"], env["K3_DRAFT_COST"]), ("0.70", "1"))
            self.assertNotIn("K3_SESSION_MIN", env)
            path = Path(env["K3_SESSION_DIR"]) / "seed.k3d"
            row = dict(prompt=1177, tokens=24, tool_sha256="tools", text_sha256="same")
            if name == "seed":
                path.write_bytes(b"seed")
                return [row]
            self.assertEqual(path.read_bytes(), b"seed")
            path.write_bytes(b"changed")
            enabled = int(env["K3_DRAFT_RESTORE"])
            (folder/(name+".log")).write_text("[K31-RESTORE] 256 rows in 112.9 ms" if enabled else "")
            return [dict(row, restore=enabled, sync_pos=1177, restored=256*enabled, cold=22*(1-enabled))]

        with patch.object(sessions, "session", replay):
            sessions.restart_pairs(args, self.root/"paired", {})
        with (self.root/"paired"/"pairs.csv").open(newline="") as f:
            results = list(csv.DictReader(f))
        self.assertEqual([r["restore"] for r in results], list("011001"))
        self.assertEqual([r["pair"] for r in results], list("112233"))
        self.assertEqual(results[1]["restore_ms"], "112.9")

        def wrong(*a):
            rows = replay(*a)
            if a[3] != "seed":
                rows[0]["text_sha256"] = "different"
            return rows
        with patch.object(sessions, "session", wrong), self.assertRaisesRegex(ValueError, "Reply mismatch"):
            sessions.restart_pairs(args, self.root/"wrong", {})


if __name__ == "__main__":
    unittest.main()
