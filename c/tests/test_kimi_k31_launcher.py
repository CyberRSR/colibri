"""Check the real K3.1 PowerShell launcher without loading weights or starting a server."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SHELL = shutil.which("powershell.exe") or shutil.which("pwsh")
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "start_kimi_k31_pro_4090.ps1"


@unittest.skipUnless(SHELL, "requires PowerShell")
class LauncherTests(unittest.TestCase):
    def launch(self, flags="", cpu=False, mirrors=0, edits=None, **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            shutil.copyfile(SCRIPT, root / "tools" / SCRIPT.name)
            (root / "kimi_k3.exe").write_bytes(b"dsa_config K3_CHAIN_LAYERS K3_TILE_ROOT K3_TILE_EXTRA K3_DRAFT_CURVE K3_TILE_MASK")
            (root / "coli_cuda_k3.dll").write_bytes(b"k3cu_dsa_mask k3cu_draft_begin k3cu_chain_ready "
                b"k3cu_chain_kda k3cu_chain_mla k3cu_chain_pick k3cu_chain_route")
            if "TEST_K37" in overrides:
                import hashlib
                for file,markers in (("kimi_k3.exe",b" K3_TILE_FAST [K37-TILE] [K37-PAIR] K3_VRAM_EXTRA_MB K3_TILE_BYPASS K36_EFC K3_TILE_FULL"),
                                     ("coli_cuda_k3.dll",b" k3cu_moe_tile16")):
                    with (root/file).open("ab") as out:
                        out.write(markers)
                # Tiny fixture with the release script's other guards intact.
                stub=root/"tools"/SCRIPT.name
                script=stub.read_text(encoding="utf-8-sig")
                script=script.replace("69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7",
                                      hashlib.sha256(b"idx").hexdigest())
                script=script.replace("1978416","3").replace("1446456066048","4")
                if "TEST_K38" in overrides:
                    with (root/"kimi_k3.exe").open("ab") as out:
                        out.write(b" [K38-BANK] K3_SCALE_BIAS")
                        if "TEST_K39" in overrides:
                            out.write(b" [K39-CACHE] [K39-PROMPT]")
                            if "TEST_K40" in overrides:
                                out.write(b" [K40-POLICY] [K40-TURN]")
                    with (root/"coli_cuda_k3.dll").open("ab") as out:
                        out.write(b" k3cu_moe_scale24")
                        if overrides.get("TEST_K40")=="1":
                            out.write(b" k3cu_shared_prompt40 k3cu_moe_submit40 k3cu_trim40")
                    script=script.replace("e968e1b889b18ad6ecd3d584cf8fd3d07be24d5f4e3f538a5fa619532d25d9b8",
                                          hashlib.sha256(b"scale").hexdigest())
                    script=script.replace("3297360","5").replace("1385637765120","6")
                if edits:
                    header, body = script.split("\n)\n", 1)
                    for old, new in edits.items():
                        self.assertEqual(header.count(old), 1)
                        header = header.replace(old, new)
                    script = header + "\n)\n" + body
                stub.write_text(script,encoding="utf-8-sig")
            (root / "coli_cuda.dll").touch()
            (root / "coli").touch()
            (root / "model").mkdir()
            shards = [f"shard{i}" for i in range(mirrors)]
            for shard in shards:
                (root / shard).mkdir()
            if "TEST_K37" in overrides:
                (root/"origin").mkdir()
                for i in range(188):
                    (root/"origin"/f"{i}.safetensors").touch()
                for d in ["model",*shards,"origin"]:
                    folder=root/d/"r35-full-tile16"
                    folder.mkdir()
                    (folder/"hot.idx").write_bytes(b"idx")
                    (folder/"hot.bin").write_bytes(b"bank")
                    if "TEST_K38" in overrides:
                        new=root/d/"r38-scale24"
                        new.mkdir()
                        bad=overrides["TEST_K38"]==d
                        (new/"hot.idx").write_bytes(b"wrong" if bad else b"scale")
                        (new/"hot.bin").write_bytes(b"packed")
            if "TEST_K34" in overrides:
                for d in ["model",*shards]:
                    folder=root/d/"r34-tile16"
                    folder.mkdir()
                    (folder/"hot.idx").write_bytes(b"test")
                    (folder/"hot.bin").touch()
            (root / "model-DSpark").mkdir()
            for name in ("model/config.json", "model/tokenizer.json",
                         "model-DSpark/config.json", "model-DSpark/model.safetensors"):
                (root / name).touch()

            # Intercept the last command and capture the environment passed to the gateway.
            probe = r"""
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::GetCultureInfo('ru-RU')
if ($env:TEST_FREE_GIB) {
    function Get-CimInstance {
        [pscustomobject]@{ TotalVisibleMemorySize = 192 * 1MB; FreePhysicalMemory = [int]$env:TEST_FREE_GIB * 1MB }
    }
}
function python {
    if ($env:TEST_PREVIEW) { throw 'Preview attempted to start the gateway' }
    if ($env:TEST_PROFILE) {
        @([string]$args[($args.IndexOf('--ram') + 1)], $env:K3_TILE_KERNEL, [string]$env:K3_TILE_MASK,
          $env:K3_TILE_FAST, [string]$env:K3_TILE_BYPASS, $env:K3_CACHE_POLICY,
          $env:K3_MIRROR_SPLITS, $env:K3_IO_READERS, $env:K3_IO_DEPTH) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K37) {
        @($env:K3_DIRS,$env:K3_MIRROR_SPLITS,$env:K3_TILE_FAST,$env:K3_CACHE_POLICY,
          [string]$env:K3_TILE_BYPASS,[string]$env:K36_EFC,$env:K3_PREFETCH_TOP,
          $env:K3_TILE_MASK,$env:K3_FILL,[string]$env:K3_VRAM_EXTRA_MB) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K36) {
        if ($env:K36_EFC -or $env:K3_TILE_BYPASS -or $env:K3_TILE_FAST) { throw 'Inherited stale full-bank settings' }
        @($env:K3_TILE_KERNEL,[string]$env:K3_TILE_MASK) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K35) {
        @($env:K3_TILE_KERNEL,$env:K3_DRAFT_CURVE,[string]$env:K3_TILE_EXTRA) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_NATIVE_LAYOUT) {
        @([string]$env:K3_TILE_FULL,[string]$env:K3_TILE_ROOT,
          [string]$env:K3_TILE_EXTRA,[string]$env:K3_TILE_TEST_DIR) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K34) {
        @($env:K3_TILE_ROOT,$env:K3_TILE_STATS,$env:K3_MX_KERNEL,$env:K3_EARLY_PAGES,
          [string]$env:K3_TILE_TEST_DIR) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K33) {
        @($env:K3_CHAIN_LAYERS,$env:K3_CHAIN_ROUTE,$env:K3_DSA_MIRROR,$env:K3_CHAIN_MB) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K32) {
        @([string]$env:K3_SHARED_DECODE,$env:K3_SHARED_LAYERS,$env:K3_VRAM_AUTO,$env:K3_VRAM_STATS,
          $env:K3_KDA_COMPACT,$env:K3_ROUTER_BATCH,$env:K3_MX_KERNEL,$env:K3_VRAM_PACK) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K31_CACHE) {
        @($env:K3_CACHE_BALANCE,$env:K3_CACHE_POLICY,$env:K3_CACHE_STATS,$env:K3_READAHEAD_GB,$env:K3_RA_CACHE) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K31_IO) {
        @([string]$env:K3_IO_READERS,[string]$env:K3_IO_DEPTH,$env:K3_IO_STATS,$env:K3_IO_BALANCE,
          $env:K3_IO_HYBRID,$env:K3_IO_ALIGN64,$env:K3_READ_MIB,$env:K3_MIRROR_ROWS) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    if ($env:TEST_K31_CPU) {
        @($env:OMP_NUM_THREADS,$env:K3_PREFILL_THREADS,$env:K3_CPU_PIN,$env:K3_IO_SEPARATE,
          $env:K3_WAVE_ROWS,$env:K3_WAVE_MODE,$env:K3_CPU_STATS,$env:K3_LARGE_PAGES_GB) | ConvertTo-Json -Compress
        $global:LASTEXITCODE = 0
        return
    }
    @($env:K3_DRAFT_P, $env:K3_DRAFT_MAX, $env:K3_IO_ADAPT, $env:K3_RA_CACHE,
      [bool]$env:K3_DRAFT, [bool]$env:K3_SHARED_DECODE, [string]$env:K3_DRAFT_ADAPT,
      [string]$env:K3_PREFETCH_ROWS, [string]$env:K3_PREFETCH_TOP, [string]$env:K3_PREFETCH_LIMIT,
      [string]$env:K3_PREFETCH_ADAPT, [string]$env:K3_PREFETCH_STATS,
      $env:K3_MX_KERNEL, $env:K3_I4_ROWS, $env:K3_IO_PER_DRIVE,
      $env:OMP_NUM_THREADS, $env:K3_MIRROR_SPLITS, $env:K3_PREFETCH,
      $env:K3_DRAFT_COST, $env:K3_DRAFT_HEAD, $env:K3_DRAFT_LOOKUP, $env:K3_DRAFT_STATS,
      $env:K3_DRAFT_RESTORE) |
        ConvertTo-Json -Compress
    $global:LASTEXITCODE = 0
}
& ./tools/start_kimi_k31_pro_4090.ps1 -ModelDir ./model -ShardDir '""" + ";".join(shards) + "' -NoFill " + flags
            env = {k: v for k, v in os.environ.items() if not k.startswith("K3_") and k != "COLI_OMP_SPIN"}
            if cpu:
                env["TEST_K31_CPU"] = "1"
            out = subprocess.check_output(
                [SHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", probe],
                cwd=root, env={**env, "COLI_CLIENT_BLOB_DIRS": "none", **overrides}, timeout=30)
            if "TEST_PREVIEW" in overrides:
                return out.decode("ascii", errors="replace").splitlines()
            return json.loads(out.splitlines()[-1])

    def test_coding_defaults(self):
        self.assertEqual(self.launch(), ["0.7", "7", "1", "1", True, False, "0",
                                         "8", "", "64", "1", "1", "D", "8", "4",
                                         "16", "1.2;1.2;1.1;0.5", "1", "1", "0", "0", "1", "1"])

    def test_fixed_and_legacy_adapt(self):
        fixed = self.launch("-DraftCost 0 -DraftRestore 0 -DraftStats 0")
        self.assertEqual((fixed[0], fixed[-5:]), ("0.9", ["0"]*5))
        custom = self.launch("-DraftCost 0 -DraftP 0.92")
        self.assertEqual((custom[0], custom[-5]), ("0.92", "0"))
        for result in (self.launch("-DraftAdapt 1"), self.launch(K3_DRAFT_ADAPT="1")):
            self.assertEqual((result[0], result[6], result[-5]), ("0.9", "1", "0"))
        cost = self.launch("-DraftCost 1", K3_DRAFT_ADAPT="1")
        self.assertEqual((cost[0], cost[6], cost[-5]), ("0.7", "0", "1"))
        self.assertEqual(self.launch("-Sessions 0")[-1], "0")

    def test_r28(self):
        opts = "-DraftCost 1 -DraftHead 1 -DraftLookup 1 -DraftStats 1 -DraftRestore 1 -DraftP 0.70"
        result = self.launch(opts)
        self.assertEqual(result[-5:], ["1"]*5)
        self.assertEqual(result[0], "0.7")

    def test_r29(self):
        opts = ("-Threads 24 -PrefillThreads 16 -CpuPin 1 -IoSeparate 1 "
                "-WaveRows 64 -WaveMode 2 -CpuStats 1 -LargePagesGB 16")
        self.assertEqual(self.launch(opts,cpu=True), ["24","16","1","1","64","2","1","16"])

    def test_r31(self):
        self.assertEqual(self.launch(TEST_K31_CACHE="1",K3_CACHE_POLICY="1"),["0","0","0","20","1"])
        opts = "-CacheBalance 2 -CachePolicy 1 -CacheStats 1 -ReadAheadGB 8.5 -ReadAheadCache 0"
        self.assertEqual(self.launch(opts,TEST_K31_CACHE="1"),["2","1","1","8.5","0"])

    def test_r37_full(self):
        def launch(extra):
            return self.launch("-CheckpointDir origin -ReadAheadGB 0 "+extra,mirrors=2,
                               TEST_K37="1",K3_TILE_FAST="12",K3_TILE_BYPASS="1",K3_CACHE_POLICY="1",K3_VRAM_EXTRA_MB="111")
        dirs="shard0;shard1;origin"
        vram="384" if self.launch(cpu=True)[2]=="1" else ""
        self.assertEqual(launch(""),[dirs,"1.1;1.1;1.0","37","2","1","1","2","239","0",vram])
        self.assertEqual(launch("-TileFast 0 -CachePolicy 0 -TileBypass 0 -VramExtraMB 0 -MirrorSplits '1;2;3'"),
                         [dirs,"1;2;3","0","0","","1","2","239","0",""])
        self.assertEqual(launch("-TileDrives 4 -TileFast 15 -PrefetchTop 3"),
                         [dirs,"1.2;1.2;1.1;0.5","15","2","1","","3","239","0",vram])

        self.assertEqual(launch("-TileFast 53 -VramPack 1 -VramAuto 1 -VramExtraMB 384"),
                         [dirs,"1.1;1.1;1.0","53","2","1","1","2","239","0","384"])

    def test_r39_compact(self):
        opts=self.launch("-CheckpointDir origin -ShowSettings -PromptHeat 2 -IoPace 2 -AdmitSlots 32 -PromptOrder 1",
                         mirrors=2,TEST_PREVIEW="1",TEST_K37="1",TEST_K38="none",TEST_K39="1",TEST_FREE_GIB="180")
        for flag in ["K3_PROMPT_HEAT=2","K3_IO_PACE=2","K3_ADMIT_SLOTS=32","K3_PROMPT_ORDER=1","K3_GPU_PIN_GB=0"]:
            self.assertIn(flag,opts)
        if self.launch(cpu=True)[2]=="1":
            for free,budget in [(169,174),(170,180),(175,180),(176,186)]:
                auto=self.launch("-CheckpointDir origin -ShowSettings",mirrors=2,TEST_PREVIEW="1",
                                 TEST_K37="1",TEST_K38="none",TEST_K39="1",TEST_FREE_GIB=str(free))
                self.assertTrue(any(f"--ram {budget} " in line for line in auto))
                for flag in ["K3_PREFETCH=0","K3_PROMPT_HEAT=1","K3_IO_PACE=2","K3_ADMIT_SLOTS=32",
                             "K3_PROMPT_ORDER=1","K3_TILE_BYPASS=1","K3_PREFETCH_ADAPT=0"]:
                    self.assertIn(flag,auto)

    def test_r40_compact(self):
        opts=dict(mirrors=2, TEST_PREVIEW="1", TEST_K37="1", TEST_K38="none", TEST_K39="1", TEST_FREE_GIB="180")
        flags="-CheckpointDir origin -ShowSettings"
        manual=self.launch(flags+" -PromptCutoff 0 -Upload 4 -PromptWave 8 -PromptShared 0",TEST_K40="1",**opts)
        for flag in ["K3_PROMPT_CUTOFF=0","K3_UPLOAD=4","K3_GPU_CPU_WAVE=8","K3_PROMPT_SHARED=0"]:
            self.assertIn(flag,manual)
        old=self.launch(flags,TEST_K40="old-dll",**opts)
        self.assertNotIn("K3_PROMPT_SHARED=1",old)
        auto=self.launch(flags,TEST_K40="1",**opts)
        for flag in ["K3_PROMPT_SHARED=1","K3_PROMPT_CUTOFF=640","K3_UPLOAD=0","K3_DECODE_JOBS=0",
                     "K3_TILE_BYPASS=1","K3_GPU_PIN_GB=0","K3_MIRROR_SPLITS=1.1;1.1;1.0"]:
            self.assertIn(flag,auto)

    def test_r38_auto_and_fallback(self):
        import hashlib
        def preview(bad,flags=""):
            return self.launch("-CheckpointDir origin -ShowSettings "+flags,mirrors=2,
                               TEST_PREVIEW="1",TEST_K37="1",TEST_K38=bad,TEST_FREE_GIB="180")
        old=hashlib.sha256(b"idx").hexdigest()
        new=hashlib.sha256(b"scale").hexdigest()
        opts=preview("none","-ScaleBias 1 -ScaleFixedCache 1 -NoEco 1 -DraftCurve 5 -DraftLookup 2")
        for flag in ["K3_TILE_FULL="+new,"K3_SCALE_BIAS=1","K3_SCALE_FIXED_CACHE=1",
                     "K3_NO_ECO=1","K3_DRAFT_CURVE=5","K3_DRAFT_LOOKUP=2"]:
            self.assertIn(flag,opts)
        default=preview("none")
        self.assertIn("K3_DRAFT_CURVE=5",default)
        self.assertIn("K3_GPU_PIN_GB=0",default)
        self.assertIn("K3_SCALE_BIAS=1",default)
        self.assertIn("K3_SCALE_BIAS=0",preview("none","-ScaleBias 0"))
        self.assertIn("K3_SCALE_FIXED_CACHE=0",default)
        self.assertIn("K3_DRAFT_CURVE=0",preview("none","-NoDraft"))
        fallback=preview("shard1")
        self.assertIn("K3_DRAFT_CURVE=1",fallback)
        self.assertIn("K3_TILE_FULL="+old,fallback)
        self.assertFalse(any(s.startswith("K3_SCALE_") for s in fallback))
        self.assertIn("K3_TILE_FULL="+old,preview("none","-TileFull "+old))
        self.assertIn("K3_TILE_FULL="+new,preview("none","-TileDrives 4"))

    def test_r37_editable_profile(self):
        edits = {"$RamGB = 186,": "$RamGB = 160,", "$TileKernel = 3,": "$TileKernel = 1,",
                 "$TileFast = 37,": "$TileFast = 5,", "$TileBypass = 1,": "$TileBypass = 0,",
                 "$CachePolicy = 2,": "$CachePolicy = 0,", "$IoPerDrive = 4,": "$IoPerDrive = 3,",
                 "$TileSplits = '1.1;1.1;1.0',": "$TileSplits = '2;2;1',"}
        def run(flags):
            return self.launch("-CheckpointDir origin " + flags, mirrors=2, edits=edits,
                               TEST_K37="1", TEST_PROFILE="1", K3_TILE_MASK="127", K3_TILE_BYPASS="1")
        self.assertEqual(run(""), ["160","1","","5","","0","2;2;1","3;3;3","3;3;3"])
        self.assertEqual(run("-TileKernel 3 -TileMask 0 -RamGB 172 -TileBypass 1 -TileFast 0"),
                         ["172","3","0","0","1","0","2;2;1","3;3;3","3;3;3"])

    def test_r37_preview_and_ram_guard(self):
        def preview(free, flags=""):
            return self.launch("-CheckpointDir origin -ShowSettings " + flags, mirrors=2, TEST_K37="1",
                               TEST_PREVIEW="1", TEST_FREE_GIB=str(free), K3_TILE_BYPASS="1")
        low = preview(169)
        self.assertIn("K3_TILE_BYPASS=1", low)
        self.assertIn("K3_MIRROR_SPLITS=1.1;1.1;1.0", low)
        self.assertTrue(any("--ram 174 " in line for line in low))
        manual = preview(169, "-RamGB 176 -TileBypass 0 -VramExtraMB 0 -IoReaders '4;4;3;2'")
        self.assertIn("K3_MIRROR_SPLITS=1.2;1.2;1.1;0.5", manual)
        self.assertFalse(any(line.startswith(("K3_TILE_BYPASS=", "K3_VRAM_EXTRA_MB=")) for line in manual))
        self.assertTrue(any("--ram 176 " in line for line in manual))
        budget = "180" if self.launch(cpu=True)[2] == "1" else "174"
        self.assertTrue(any(f"--ram {budget} " in line for line in preview(170)))

    def test_r36(self):
        import hashlib
        flags="-TileRoot " + hashlib.sha256(b"test").hexdigest()
        def run(s):
            return self.launch(s,mirrors=3,TEST_K36="1",TEST_K34="1",K3_TILE_MASK="17",
                               K36_EFC="1",K3_TILE_BYPASS="1",K3_TILE_FAST="15")
        for mask in (0,1,127,255):
            self.assertEqual(run(f"{flags} -TileMask {mask}"),["3",str(mask)])
        self.assertEqual(run(flags+" -TileKernel 1"),["1",""])
        self.assertEqual(run(""),["0",""])

    def test_r35(self):
        import hashlib
        root=hashlib.sha256(b"test").hexdigest()
        flags=f"-TileRoot '{root}' -TileKernel 1 -DraftCurve 2 -ReadAheadGB 0"
        self.assertEqual(self.launch(flags,mirrors=3,TEST_K35="1",TEST_K34="1",K3_TILE_EXTRA="stale"),
                         ["1","2",""])
        self.assertEqual(self.launch(mirrors=3,TEST_K35="1",K3_TILE_KERNEL="1",K3_DRAFT_CURVE="2"),
                         ["0","0",""])

    def test_clean_native_layout(self):
        self.assertEqual(self.launch(mirrors=3,TEST_NATIVE_LAYOUT="1",K3_TILE_FULL="stale",
                                     K3_TILE_ROOT="stale",K3_TILE_EXTRA="stale",
                                     K3_TILE_TEST_DIR="stale"),["","","",""])

    def test_r34(self):
        import hashlib
        root=hashlib.sha256(b"test").hexdigest()
        flags=f"-TileRoot '{root}' -MxKernel K -TileStats 1 -EarlyPages 1 -ReadAheadGB 0"
        self.assertEqual(self.launch(flags,mirrors=3,TEST_K34="1",K3_TILE_TEST_DIR="stale"),
                         [root,"1","K","1",""])

    def test_r32(self):
        self.assertEqual(self.launch(TEST_K32="1", mirrors=1), ["","0","0","0","0","0","D","0"])
        flags = "-MxKernel I -SharedLayers 32 -VramPack 1 -VramAuto 1 -VramStats 1 -KdaCompact 1 -RouterBatch 1"
        self.assertEqual(self.launch(flags, TEST_K32="1"), ["1","32","1","1","1","1","I","1"])
        self.assertEqual(self.launch("-SharedDecode 0 -VramAuto 1 -MxKernel H", TEST_K32="1"),
                         ["0","0","1","0","0","0","H","0"])

    def test_r33(self):
        self.assertEqual(self.launch(TEST_K33="1",K3_CHAIN_ROUTE="1",K3_CHAIN_LAYERS="32"),["0","0","0","512"])
        flags="-VramAuto 1 -VramPack 1 -ChainLayers 16 -ChainRoute 1 -ChainMB 768"
        self.assertEqual(self.launch(flags,TEST_K33="1"),["16","1","2","768"])
        self.assertEqual(self.launch("-VramAuto 1 -VramPack 1 -DsaMirror 1",TEST_K33="1"),["0","0","1","512"])

    def test_r331_chain48(self):
        def mode(flags=""):
            return self.launch(flags,mirrors=3,TEST_K33="1")
        off=["0","0","0","512"]
        eligible=self.launch(cpu=True)[2]=="1"
        self.assertEqual(mode(),["48","0","2","512"] if eligible else off)
        for flag in ("-ChainLayers 0","-NoAutoI","-NoMirror","-DsaMirror 0","-Cpu","-NoDraft"):
            self.assertEqual(mode(flag),off)
        if eligible:
            self.assertEqual(mode("-DsaMirror 1"),["0","0","1","512"])
            self.assertEqual(mode("-ChainLayers 16 -ChainRoute 1"),["16","1","2","512"])

    def test_r321_autoI(self):
        def mode(flags="", **env):
            return self.launch(flags, mirrors=3, TEST_K32="1", **env)
        stock = ["","0","0","0","0","0","D","0"]
        winner = ["1","92","1","1","1","1","I","1"]
        eligible = self.launch(cpu=True)[2] == "1"
        self.assertEqual(mode(), winner if eligible else stock)
        self.assertEqual(mode("-VramStats 0"), winner[:3] + ["0"] + winner[4:] if eligible else stock)
        for flag in ("-NoAutoI", "-NoMirror", "-Cpu", "-CpuExperts", "-NoDraft", "-CpuPin 0",
                     "-Threads 28", "-ReadAheadGB 20", "-DenseGB 0", "-ReserveGB 3",
                     "-IoBalance 0", "-CacheBalance 0", "-DraftCost 0", "-MxKernel D"):
            with self.subTest(flag=flag):
                self.assertEqual(mode(flag), stock)
        self.assertEqual(mode(K3_SHARED_DECODE="0"), ["0"] + stock[1:])
        self.assertEqual(mode("-SharedLayers 32 -VramPack 1"), ["1","32","0","0","0","0","D","1"])
        self.assertEqual(mode("-SharedDecode 0 -VramAuto 1"), ["0","0","1","0","0","0","D","0"])
        flags = ("-MxKernel I -SharedDecode 1 -SharedLayers 92 -VramPack 1 -VramAuto 1 "
                 "-VramStats 1 -KdaCompact 1 -RouterBatch 1")
        self.assertEqual(mode(flags), winner)
        self.assertEqual(mode("-NoAutoI " + flags), winner)

    def test_r311_cache_defaults(self):
        def cache(flags="", mirrors=3, **env):
            return self.launch(flags, mirrors=mirrors, TEST_K31_CACHE="1", **env)
        wait0 = ["2", "0", "1", "0", "0"]
        stock = ["0", "0", "0", "20", "1"]
        self.assertEqual(cache(), wait0)
        self.assertEqual(cache("-ReadAheadCache 0", K3_RA_CACHE="1"), wait0)
        self.assertEqual(cache("-CacheStats 0 -CacheBalance 0"), ["0"] * 5)
        for flags in ("-NoMirror", "-IoHybrid 24", "-IoBalance 0", "-IoAdapt 0",
                      "-ReadAheadGB 20", "-ReadAheadCache 1"):
            with self.subTest(flags=flags):
                self.assertEqual(cache(flags), stock)
        self.assertEqual(cache(mirrors=2), stock)
        self.assertEqual(cache(K3_RA_CACHE="1"), stock)
        self.assertEqual(cache("-CpuExperts"), ["0","0","0","0","1"])
        self.assertEqual(cache("-ReadAheadGB 16 -CacheBalance 2 -CacheStats 1"), ["2","0","1","16","1"])
        self.assertEqual(cache("-ReadAheadGB 0 -ReadAheadCache 0 -CacheBalance 2 -CacheStats 1", mirrors=1), wait0)

    def test_r30(self):
        opts = ("-IoReaders '5;5;4;2' -IoDepth '4;4;3;2' -IoStats 1 -IoBalance 2 "
                "-IoHybrid 24 -IoAlign64 4 -ReadMiB 16 -MirrorRows -1")
        self.assertEqual(self.launch(opts, TEST_K31_IO="1"),["5;5;4;2","4;4;3;2","1","2","24","4","16","-1"])
        self.assertEqual(self.launch(TEST_K31_IO="1",K3_IO_READERS="1",K3_IO_HYBRID="8"),
                         ["","","0","0","0","0","0","16"])

    def test_r301_defaults(self):
        def io(flags="", mirrors=3, **env):
            return self.launch(flags, mirrors=mirrors, TEST_K31_IO="1", **env)
        stock = ["","","0","0","0","0","0","16"]
        hybrid = ["","","1","1","32","0","0","16"]
        self.assertEqual(io(), hybrid)
        self.assertEqual(io("-IoAdapt 1", K3_IO_ADAPT="0"), hybrid)
        self.assertEqual(io("-IoBalance 0 -IoHybrid 0 -IoStats 0"), stock)
        self.assertEqual(io("-IoBalance 0"), ["","","1","0","0","0","0","16"])
        self.assertEqual(io("-IoHybrid 24 -IoStats 0"), ["","","0","1","24","0","0","16"])
        self.assertEqual(io("-NoMirror"), stock)
        self.assertEqual(io("-IoAdapt 0"), stock)
        self.assertEqual(io(K3_IO_ADAPT="0"), stock)
        self.assertEqual(io("-MirrorRows -1"), stock[:-1] + ["-1"])
        self.assertEqual(io(mirrors=2), stock)
        self.assertEqual(io("-IoBalance 1 -IoHybrid 32 -IoStats 1", mirrors=2), hybrid)

    def test_r291_defaults(self):
        # A restricted process or a smaller machine must still be able to launch.
        use_lp16 = False
        if os.name == "nt" and os.cpu_count() == 32:
            import ctypes
            mask, system = ctypes.c_size_t(), ctypes.c_size_t()
            self.assertTrue(ctypes.windll.kernel32.GetProcessAffinityMask(
                ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)))
            use_lp16 = mask.value == 0xffffffff
        expected = ["16","0","1","1","128","1","1","16"] if use_lp16 else ["16"] + ["0"]*7
        self.assertEqual(self.launch(cpu=True), expected)
        self.assertEqual(self.launch("-LargePagesGB 0", cpu=True), expected[:-1] + ["0"])
        self.assertEqual(self.launch("-CpuPin 0", cpu=True), ["16"] + ["0"]*7)
        self.assertEqual(self.launch(cpu=True, COLI_OMP_SPIN="0"), ["16"] + ["0"]*7)
        for n in (28, 32):
            self.assertEqual(self.launch(f"-Threads {n}", cpu=True), [str(n)] + ["0"]*7)
        self.assertEqual(self.launch("-PrefillThreads 32", cpu=True), ["16","32"] + ["0"]*6)
        split = "-CpuPin 1 -IoSeparate 1 -WaveMode 0 -WaveRows 0 -LargePagesGB 0 -CpuStats 1"
        self.assertEqual(self.launch(split, cpu=True), ["16","0","1","1","0","0","1","0"])

    def test_r27(self):
        self.assertEqual(self.launch("-MxKernel f -I4Rows 4 -IoPerDrive 3")[12:15], ["F", "4", "3"])
        self.assertEqual(self.launch("-MxKernel A -I4Rows 4")[12:15], ["A", "4", "4"])

    def test_prefetch(self):
        inherited = dict(K3_PREFETCH_ROWS="6", K3_PREFETCH_LIMIT="32", K3_PREFETCH_ADAPT="0")
        self.assertEqual(self.launch(**inherited)[7:12], ["6", "", "32", "0", "1"])
        opts = "-PrefetchRows 8 -PrefetchTop 6 -PrefetchLimit 96 -PrefetchAdapt 1 -PrefetchStats 1"
        self.assertEqual(self.launch(opts, **inherited)[7:12], ["8", "6", "96", "1", "1"])

    def test_inherited_opt_out(self):
        result = self.launch(K3_IO_ADAPT="0", K3_RA_CACHE="0")
        self.assertEqual(result[:4], ["0.7", "7", "0", "0"])

    def test_explicit_r24_settings(self):
        result = self.launch("-DraftP 0.98 -DraftMax 3 -IoAdapt 0 -ReadAheadCache 0",
                             K3_IO_ADAPT="1", K3_RA_CACHE="1")
        self.assertEqual(result[:5], ["0.98", "3", "0", "0", True])

    def test_no_draft(self):
        for flag in ("-Cpu", "-NoDraft"):
            with self.subTest(flag=flag):
                result = self.launch(flag)
                self.assertFalse(result[4])
                self.assertEqual(result[-1], "0")


if __name__ == "__main__":
    unittest.main()
