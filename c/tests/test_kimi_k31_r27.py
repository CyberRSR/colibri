"""K3.1 speed selection and exact-reference recovery, without loading a model."""
import json
import contextlib
import io
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


B = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/bench_kimi_k31_r27.py"))


class Bench(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = B["options"](["--profiles", "base", "r27", "top6", "--repeat", "2"])
        self.plan = dict(profiles=B["profiles"](self.args), jobs=list(B["jobs"](self.args)),
                         splits=self.args.splits, check_logits=False)
        self.rows = []
        for tag, rep, task, limit, profile in self.plan["jobs"]:
            ref = B["reference"](task, limit)
            self.rows.append(dict(tag=tag, rep=rep, task=task, limit=limit, profile=profile,
                                  decode_s={"base": 100, "r27": 200, "top6": 250}[profile],
                                  prompt=int(ref["prompt_tokens"]), tokens=int(ref["tokens"]),
                                  eos=int(ref["eos"]), output_sha256=ref["output_sha256"],
                                  logits_sha256="", **self.plan["profiles"][profile]))

    def test_quality_gate(self):
        row = next(r.copy() for r in self.rows if r["task"] == "sql")
        for key in ("output_sha256", "logits_sha256"):
            with self.assertRaisesRegex(B["QualityError"], key):
                B["validate"]({**row, key: "f"*64}, "sql", 2048, [])
        self.assertEqual(self.plan["profiles"]["base"]["K3_PREFETCH_ADAPT"], "0")
        self.assertEqual(self.plan["profiles"]["r27"]["K3_PREFETCH_ADAPT"], "1")

    def test_exclude_previous_mismatch_even_after_retry(self):
        row = self.rows[0]
        (self.root / (row["tag"] + "-1.failed.json")).write_text(json.dumps(row))
        bad = B["previous_failures"](self.root, self.plan["jobs"])
        checks = self.quality("r27")
        result = B["write_recommendation"](self.root, self.plan, self.rows, bad, checks)
        self.assertIn("profile r27 ", result)
        self.assertIn("7816 tokens", result)
        self.assertIn("-PrefetchAdapt 1", result)
        self.assertIn("MirrorSplits = '1.2;1.2;1.1;0.5'", (self.root / "recommendation.ps1").read_text())

    def test_incomplete_or_diagnostic_runs_never_win(self):
        for plan, rows in [(self.plan, self.rows[:-1]), (self.plan, self.rows[1:] + self.rows[1:2]),
                           ({**self.plan, "check_logits": True}, self.rows)]:
            self.assertIsNone(B["write_recommendation"](self.root, plan, rows, {}, self.quality("base")))
        self.assertFalse((self.root / "recommendation.ps1").exists())

    def quality(self, name):
        return [{**r, "logits_sha256": B["reference"](r["task"], r["limit"])["logits_sha256"]}
                for r in self.rows if r["rep"] == 1 and r["profile"] == name]

    def test_require_fp32_on_winner_only(self):
        for checks in ([], self.quality("base")[1:], self.quality("top6")):
            self.assertIsNone(B["write_recommendation"](self.root, self.plan, self.rows, {}, checks))
        checks = self.quality("base")
        checks[0]["logits_sha256"] = "0"*64
        with self.assertRaises(B["QualityError"]):
            B["write_recommendation"](self.root, self.plan, self.rows, {}, checks)
        self.assertFalse((self.root / "recommendation.ps1").exists())

    def test_failed_fp32_candidate_cannot_win(self):
        verify = B["verify_winner"]
        def fake(args, folder, job, cfg, earlier, tell):
            self.assertTrue(args.check_logits)
            if job[-1] == "base":
                raise B["QualityError"]("logits mismatch")
            return next(row for row in self.quality(job[-1]) if row["task"] == job[2])
        rejected = {}
        with patch.dict(verify.__globals__, checked_run=fake, save_report=lambda *a: None):
            result = verify(self.args, self.root, self.plan, self.rows, rejected, lambda s: None)
        self.assertIn("profile r27 ", result)
        self.assertIn("base", rejected)
        self.assertFalse(self.args.check_logits)

    def test_kernel_control_and_variants(self):
        args = B["options"](["--exe", str(self.root / "new.exe")])
        profiles = B["profiles"](args)
        self.assertEqual(list(profiles), ["control", *"ABCDEFG"])
        self.assertEqual(profiles["control"]["K3_I4_ROWS"], "4")
        for name in "ABCDEFG":
            self.assertEqual(profiles[name], {**profiles["control"], "K3_MX_KERNEL": name, "K3_I4_ROWS": "8"})

    def test_resume_recreates_reversed_order(self):
        saved = {**self.plan, **{k: str(getattr(self.args, k)) for k in ("model", "draft", "cache", "mirrors")}}
        (self.root / "plan.json").write_text(json.dumps(saved))
        args = B["options"](["--resume", str(self.root), "--verify-only"])
        self.assertEqual(self.plan["jobs"], list(B["jobs"](args)))
        self.assertEqual(self.plan["profiles"], B["profiles"](args))

    def test_matrix_continues_and_does_not_conflate_speed_and_logits(self):
        args = self.args
        args.output = self.root
        def fake(options, folder, job, cfg, tell):
            tag, rep, task, limit, profile = job
            data = next(r.copy() for r in self.rows if r["task"] == task and r["profile"] == profile)
            data.update(tag=tag, rep=rep, tok_s=1., wait_ms=8, read_gb_tok=10., wide=8,
                        refilled=10, rss_gb=157., used=10, unused=20)
            dump = folder / (tag + "-1.f32")
            if options.check_logits:
                data["logits_sha256"] = B["reference"](task, limit)["logits_sha256"]
                data["decode_s"] = 10000.
                dump.touch()
            elif tag == "01-sql-base":
                dump.with_suffix(".out").write_bytes(b"changedTUNE decode: 2048 tokens in 100s")
                data["output_sha256"] = "0"*64
            return data, dump
        main = B["main"]
        with patch.dict(main.__globals__, execute=fake, preflight=lambda args: {}, check_idle=lambda exe: None):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 2)
        folder = next(self.root.glob("*-speed"))
        self.assertTrue((folder / "01-sql-base-1.failed.json").is_file())
        self.assertFalse((folder / "01-sql-base.json").exists())
        self.assertTrue((folder / "02-sql-top6.json").exists())
        self.assertEqual(len(list(folder.glob("verify-*.json"))), 3)
        self.assertEqual(len((folder / "results.csv").read_text().splitlines()), len(self.rows))
        summary = (folder / "summary.log").read_text()
        self.assertIn("FINISHED WITH EXCLUSIONS", summary)
        self.assertIn("profile r27   6.5133 tok/s", summary)
        self.assertIn("Excluded profiles base", summary)

    def test_saved_output_rechecked(self):
        job = self.plan["jobs"][0]
        row = self.rows[0]
        log = self.root / (row["tag"] + "-1.log")
        log.touch()
        log.with_suffix(".out").write_bytes(b"corrupt")
        (self.root / "py.txt").write_bytes(B["R25"]["prompt_text"]("py").encode())
        (self.root / (row["tag"] + ".json")).write_text(json.dumps({**row, "engine_log": log.name}))
        saved = B["saved_result"]
        with patch.dict(saved.__globals__, parse=lambda *args: {"output_sha256": "bad"}):
            with self.assertRaisesRegex(ValueError, "disagrees"):
                saved(self.root, job, self.plan["profiles"]["base"], False, [])


if __name__ == "__main__":
    unittest.main()
