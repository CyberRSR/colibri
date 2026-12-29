# Kimi K3.1 Pro on the RTX 4090 / 192 GiB RAM / four-NVMe machine (docs/kimi_k3.md, Kimi K3.1).
# Converted installations can use the first three or all four tile banks.
# The fourth root always supplies checkpoint metadata and non-routed weights.
# K3.1 Pro is Kimi K3 post-trained, with a DSA lightning indexer on each of its 24 MLA layers
# (dsa_config): past 2,048 positions a query row attends the 2,048 rows its layer's indexer
# picks. kimi_k3.exe needs to be a build that reads dsa_config (checked below); the rest is K3's
# profile. The checkpoint as tools/download_kimi_k31_pro_4090.ps1 lays it out: the model folder and
# every MoE layer's other parts on up to seven additional drives, read by -IoPerDrive readers --
# or whole copies on every drive, each expert then read from all of them at once (-MirrorSplits;
# the engine copies to the model folder at every start what it lacks, -NoFill). For three or four
# split folders pass them all in -ShardDir and use -NoMirror -NoFill. Selected
# dense matrices go to the GPU (K3_CUDA_DENSE), their host copies released for the
# expert cache. A decode step's routed experts run on the CPU, which reads them in place;
# a prompt step's go to the GPU too as they are read, with its other dense matrices
# (coli_cuda_k3.dll, the CPU's bytes), unless -CpuExperts.
param(
    # The engine's model folder (config, tokenizer, and its share of every layer's experts -- or all of them)
    [string]$ModelDir = 'E:\AI\Kimi-K3.1-Pro',
    # Two additional tile banks on F and C. CheckpointDir supplies the fourth root.
    # An explicit three-entry ShardDir keeps the legacy order, including D.
    # For a split layout on 3-4 drives, list every additional folder and pass -NoMirror -NoFill
    [string]$ShardDir = 'F:\AI\Kimi-K3.1-Pro;C:\AI\Kimi-K3.1-Pro',
    # The model name the API answers to
    [string]$ModelId = 'kimi-k3.1-pro',
    # Whole process ceiling in decimal GB. Full r37 raises it to 180 on an idle 192 GiB host.
    [ValidateRange(16,190)][double]$RamGB = 174,
    # r29.1 lp16 on the 7950X3D. One worker per core, readers on the SMT siblings.
    [ValidateRange(1,32)][int]$Threads = 16,
    [ValidateRange(0,32)][int]$PrefillThreads = 0,
    [ValidateSet(0,1)][int]$CpuPin = 1,
    [ValidateSet(0,1)][int]$IoSeparate = 1,
    [ValidateSet(0,32,64,128,256)][int]$WaveRows = 128,
    [ValidateSet(0,1,2)][int]$WaveMode = 1,
    [ValidateSet(0,1)][int]$CpuStats = 1,
    [ValidateRange(0,1024)][int]$LargePagesGB = 16,
    # Readers per drive; 0: the engine's choice -- 2, or 3 when the files are on both drives (a third
    # reader slowed the cut layout's decode and sped up the copies')
    [ValidateRange(0,8)][int]$IoPerDrive = 4,
    # r30. Detected device order (E,F,C,D on this host). Depth caps
    # concurrent reads, including allocations. Empty lists follow IoPerDrive.
    [ValidatePattern('^([1-8](;[1-8]){0,7})?$')][string]$IoReaders = '',
    [ValidatePattern('^([1-8](;[1-8]){0,7})?$')][string]$IoDepth = '',
    # r30.1 hybrid32 on four adaptive mirrors. Keep uniform reader counts
    # and depth tied to IoPerDrive so a missing replica cannot break startup.
    [ValidateSet(0,1)][int]$IoStats = 1,
    [ValidateSet(0,1,2)][int]$IoBalance = 1,
    [ValidateRange(0,1024)][int]$IoHybrid = 32,
    [ValidateRange(0,8)][int]$IoAlign64 = 0,
    [ValidateSet(0,1)][int]$IoSwapRanges = 0,
    [ValidateSet(0,16)][int]$ReadMiB = 0,
    [ValidateRange(-1,1048576)][int]$MirrorRows = 16,
    # Every model file whole on every drive (the model folder and each -ShardDir folder holding all
    # of them): decode can read a whole expert on a busy step or split it in proportion to
    # -MirrorSplits (the model folder, then each -ShardDir folder in order), and a prompt step's
    # goes whole to the drive whose queue, over its share, is shortest (K3_MIRROR). A copy is used
    # when its size and header are the model folder's file's; the bytes read are the same.
    # -NoMirror: each file from one drive.
    [switch]$NoMirror,
    [ValidateRange(0.05,0.95)][double]$MirrorSplit = 0.5,
    # The drives' shares of a mirrored read, ';'-separated weights (the model folder, then each
    # -ShardDir folder in order). This list is for four drives. The converted
    # E/F/C profile below uses the three weights from TileSplits.
    # Overrules -MirrorSplit (which is the 2-drive shorthand).
    [string]$MirrorSplits = '1.2;1.2;1.1;0.5',
    # At every start the engine copies to -ModelDir each model file of -ShardDir it lacks (K3_FILL:
    # D:'s parts, or a file deleted from C:), while C: keeps -FillKeepGB free (0: the conversations'
    # -SessionDiskGB plus 64); what does not fit is read from D:. -NoFill: nothing is copied
    [switch]$NoFill,
    [ValidateRange(0,100000)][double]$FillKeepGB = 0,
    # Read the next MoE layer's predicted experts ahead (decode)
    [ValidateRange(0,1)][int]$Prefetch = 1,
    # Dense matrices on the GPU, GiB, and the VRAM left free beside them; -DenseGB 21.5
    # -ReserveGB 1 puts 35 more on the GPU (0.78 -> 0.81 tok/s measured) and leaves about
    # 0.6 GiB free: past the free memory Windows pages the GPU's to RAM and every call slows
    [ValidateRange(0,23)][double]$DenseGB = 20,
    [ValidateRange(0.5,8)][double]$ReserveGB = 2,
    # Context, tokens: the MLA caches and K3.1's index keys take 67 KB a token (8.8 GB at 128k).
    # The caches are allocated as the conversation reaches them, so an idle session costs the
    # expert cache 4k positions' worth, not this whole ceiling; a conversation that does run to
    # -Context takes its 8.8 GB out of the expert cache as it goes (K3_KV_GROW=0: all of it up
    # front). RamGB stays the ceiling either way: what the caches grow into is what the experts
    # give back, so a long conversation does not overrun the process' budget.
    [ValidateRange(512,1048576)][int]$Context = 1048576,
    # The most tokens a reply may have when a request does not ask for fewer (reasoning included)
    [ValidateRange(256,1048576)][int]$MaxOutput = 65536,
    # Prompt tokens a prefill step takes at once. A step reads each expert it needs once for all
    # its rows, and a few hundred rows already need most of them (1.4 TB at 4,096 rows), so a
    # prompt costs about one pass over the drives per step: the fewer steps, the better. The
    # steps of a prompt are of one size and none is short: a prompt up to an eighth longer than
    # this is one step (18,432 rows), a longer one equal steps. Past 512 rows a step borrows 1.4
    # MB of RAM a row from the expert cache while it runs and gives it back at its end
    # (K3_LEND), so the size of a step costs decode nothing.
    [ValidateRange(1,16384)][int]$Chunk = 16384,
    # r31.1 wait0 gives the full pool to the expert cache on four hybrid32 mirrors.
    # -ReadAheadGB 20 restores the r30.1 cache defaults for prompt-heavy workloads.
    [ValidateRange(0,64)][double]$ReadAheadGB = 0,
    # Photos of the recurrent state at every prompt's and reply's end (COLI_K3_CKPT, about
    # 434 MB each): a turn whose client sends the history back without its reasoning, or
    # edits a tool result, resumes from the deepest photo its prompt still matches and
    # prefills only the rest, instead of the whole conversation again. One of them is the end
    # of the system prompt (the instructions and tool declarations every conversation of a
    # client begins with), taken inside the first prompt's step and kept: a new conversation
    # starts after it instead of reading it again (K3_ROOT_PHOTO; four are the turns'). 0 = off
    [ValidateRange(0,8)][int]$Photos = 5,
    [ValidateRange(1,65535)][int]$Port = 18080,
    # The quantized dense matrices kept in a file (K3_DENSE_CACHE): the first start writes it
    # (33 GB beside the model, or at this path), the next ones read it instead of reading and
    # quantizing the checkpoint's 115 GB of BF16. The bytes are the same; the file is checked
    # against the checkpoint and written again when either changed. -NoDenseCache: off
    [string]$DenseCache = '',
    [switch]$NoDenseCache,
    # Conversations kept beside the live one (K3_SESSIONS): a request of another conversation --
    # a second chat, an agent's sub-agent, a client's summary request -- puts the live one aside
    # in a file instead of writing over it, and its next turn reads it back in seconds, also
    # after a restart. Nothing of them stays in RAM (the expert cache is whole, so no reply is
    # slower for them); the files go to -SessionDir (beside the model) up to -SessionDiskGB,
    # the longest unused conversation's first. 0 = off
    [ValidateRange(0,64)][int]$Sessions = 16,
    [string]$SessionDir = '',
    [ValidateRange(1,4096)][int]$SessionDiskGB = 256,
    # Half of every layer's expert cache seeded at the start from the experts the history used
    # most (AUTOPIN) and never evicted. Off here: K3's router spreads its use evenly, so the
    # history's favourites are found little more often than any others (5.7% of a prompt's
    # experts against 4.7% at random) while the half of the cache they hold is taken from the
    # one that follows the conversation -- decode 0.78 against 0.85 tok/s measured, and 7 s of
    # reads (68 GB) at every start. -Pins turns it on
    [switch]$Pins,
    # A draft model's folder (K3_DRAFT; Inferact/Kimi-K3.1-Pro-DSpark: config.json and
    # model.safetensors, 5 GB). A decode step then also carries the next tokens the draft model is
    # sure of, and each one the model itself picks costs no step of its own; every token is still
    # the model's own pick, so a reply is the same tokens with it and without. Its 2.5 GB on the
    # GPU come out of -DenseGB's matrices. Default: <ModelDir>-DSpark when that folder holds one;
    # -NoDraft: off. -DraftP: a guess is checked when the draft model gives it this probability or
    # more; -DraftMax: the most guesses a step carries (full snapshots use 0.43 GB each)
    [string]$Draft = '',
    [switch]$NoDraft,
    # r28 cost70 uses this floor before pricing prefixes of up to seven tokens.
    [ValidateRange(0.5,1)][double]$DraftP = 0.70,
    [ValidateRange(1,7)][int]$DraftMax = 7,
    # No GPU: the dense matrices stay on the CPU (a CPU build, or to compare)
    [switch]$Cpu,
    # A prompt step's routed experts and other dense matrices on the CPU alone (K3_GPU_EXPERTS=0)
    [switch]$CpuExperts,
    # Start even when coli_cuda_k3.dll cannot do K3.1's indexer: the picks then run on the CPU,
    # which is correct to the bit but keeps a long prompt's drives and card idle for minutes
    [switch]$AllowCpuIndexer,
    # Predict up to this many candidates per row. Omit for K3_PREFETCH_TOP or the engine default.
    [ValidateRange(1,64)][int]$PrefetchTop,
    # Maximum positions in a step eligible for prediction. Four reproduces r25.
    [ValidateRange(1,8)][int]$PrefetchRows = 8,
    [ValidateRange(1,4096)][int]$PrefetchLimit = 64,
    # K3.1 CPU waves on adaptive mirrors, including deferred predictions.
    [ValidateRange(0,1)][int]$PrefetchAdapt = 1,
    [ValidateRange(0,1)][int]$PrefetchStats = 1,
    # Reuse idle prompt slots for evicted experts. Short sessions can use more of RamGB.
    [ValidateRange(0,1)][int]$ReadAheadCache = 0,
    # Fixed budgets (0), reuse (1), or reuse weighted by SSD waits (2).
    [ValidateRange(0,2)][int]$CacheBalance = 2,
    # Full r37 banks select 2 (decayed row count). Pass 0 for oldest-first replacement.
    [ValidateRange(0,2)][int]$CachePolicy = 0,
    [ValidateRange(0,1)][int]$CacheStats = 1,
    # Skip the r32.1 autoI preset, keeping r31.1 defaults for short replies.
    [switch]$NoAutoI,
    # Prioritize the shared experts in VRAM and run them beside CPU decode waves.
    [ValidateRange(0,1)][int]$SharedDecode,
    # A positive cap enables whole shared triples. Auto ranks
    # measured shapes once at startup. Zero layers with auto alone tests dense only.
    [ValidateRange(0,92)][int]$SharedLayers = 0,
    [ValidateSet(0,1)][int]$VramPack = 0,
    [ValidateSet(0,1)][int]$VramAuto = 0,
    [ValidateSet(0,1)][int]$VramStats = 0,
    [ValidateSet(0,1)][int]$KdaCompact = 0,
    [ValidateSet(0,1)][int]$RouterBatch = 0,
    # r33 opt-in. The host still owns all snapshots between replies.
    [ValidateRange(0,48)][int]$ChainLayers = 0,
    [ValidateSet(0,1)][int]$ChainRoute = 0,
    [ValidateSet(0,1,2)][int]$DsaMirror = 0,
    [ValidateRange(1,8192)][int]$ChainMB = 512,
    # r34. Empty uses original tensors. The benchmark pins the tested index.
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileRoot = '',
    # All routed experts. The last mirror still holds the original checkpoint.
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileFull = '',
    [ValidateSet(0,1)][int]$TileStats = 0,
    [ValidateSet(0,1)][int]$EarlyPages = 0,
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileExtra = '',
    [ValidateRange(0,3)][int]$TileKernel = 0,
    # Bit 0 selects the bias kernel for one row, bit 7 for eight rows.
    [ValidateRange(0,255)][int]$TileMask,
    # Full bank defaults are assigned after engine and checkpoint detection below.
    # BypassIO defaults to 1 with a compatible full bank. Pass 0 to opt out.
    [ValidateSet(0,1)][int]$TileBypass,
    # Bits 1/2/4/8 select vector SiTU, sequential tiles, reuse and prefetch.
    # Add 16 for dedicated S=1/2 projections and 32 for direct prompt output.
    [ValidateRange(0,63)][int]$TileFast,
    [ValidateSet(3,4)][int]$TileDrives = 3,
    [ValidateRange(0,2)][int]$DraftCurve = 0,
    # Adjust the DSpark block size after target verification, up to -DraftMax.
    [ValidateRange(0,1)][int]$DraftAdapt,
    # r28.1 defaults. -DraftCost 0 returns to the fixed 0.90 floor unless -DraftP is explicit.
    [ValidateRange(0,1)][int]$DraftCost = 1,
    [ValidateRange(0,1)][int]$DraftHead = 0,
    [ValidateRange(0,1)][int]$DraftLookup = 0,
    [ValidateRange(0,1)][int]$DraftStats = 1,
    # Save up to 256 DSpark input rows at each disk session boundary.
    [ValidateRange(0,1)][int]$DraftRestore = 1,
    # Tune mirror shares from actual read times and cap queued speculative reads.
    [ValidateRange(0,1)][int]$IoAdapt = 1,
    # D/8 remains the baseline outside the r32.1 coding preset.
    [ValidateSet('A','B','C','D','E','F','G','H','I','J','K')][string]$MxKernel = 'D',
    [ValidateSet(4,8)][int]$I4Rows = 8,
    # Original 188 shards. Three-drive tile reads exclude this directory.
    [string]$CheckpointDir = 'D:\AI\Models\Kimi-K3.1-Pro',
    # r37 three-bank initial weights for E, F, C. Explicit MirrorSplits wins.
    [string]$TileSplits = '1.1;1.1;0.8',
    # Optional additional dense capacity from the 2 GiB reserve, in MiB.
    [ValidateRange(0,384)][int]$VramExtraMB = 0
)
$ErrorActionPreference = 'Stop'
# Keep the tested combination together. Avoid enabling split28 implicitly when
# an older command requests 28 threads. The native engine checks the L3 masks.
$useLp16 = $CpuPin -and $Threads -eq 16 -and $PrefillThreads -in @(0,16) -and
    $env:COLI_OMP_SPIN -ne '0' -and [Environment]::OSVersion.Platform -eq 'Win32NT' -and
    [Environment]::ProcessorCount -eq 32 -and
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64() -eq 4294967295L
if (!$useLp16) {
    if (!$PSBoundParameters.ContainsKey('CpuPin')) { $CpuPin = 0 }
    if (!$PSBoundParameters.ContainsKey('IoSeparate')) { $IoSeparate = 0 }
    if (!$PSBoundParameters.ContainsKey('WaveRows')) { $WaveRows = 0 }
    if (!$PSBoundParameters.ContainsKey('WaveMode')) { $WaveMode = 0 }
    if (!$PSBoundParameters.ContainsKey('CpuStats')) { $CpuStats = 0 }
    if (!$PSBoundParameters.ContainsKey('LargePagesGB')) { $LargePagesGB = 0 }
}
if ($IoSeparate -and (!$CpuPin -or [Math]::Max($Threads,$PrefillThreads) -ge 32)) {
    throw 'IoSeparate needs -CpuPin 1 and fewer than 32 compute threads in each phase.'
}
$EngineDir = Split-Path -Parent $PSScriptRoot
$need = @('kimi_k3.exe', 'coli')
if (!$Cpu) { $need += 'coli_cuda.dll' }
foreach ($file in $need) {
    if (!(Test-Path -LiteralPath (Join-Path $EngineDir $file) -PathType Leaf)) {
        throw "Missing $file in $EngineDir. See docs/kimi_k3.md (Kimi K3.1) for the build commands (or pass -Cpu)."
    }
}
# A kimi_k3.exe older than K3.1 ignores dsa_config and runs every MLA layer dense: the same up
# to 2,048 positions, another model's attention past them
$engineText = [System.IO.File]::ReadAllText((Join-Path $EngineDir 'kimi_k3.exe'), [System.Text.Encoding]::ASCII)
if (!$engineText.Contains('dsa_config')) {
    throw "kimi_k3.exe in $EngineDir predates Kimi K3.1 (it does not read dsa_config): build it from this branch (build-windows.ps1)"
}
$chainEngine = $engineText.Contains('K3_CHAIN_LAYERS')
$tileEngine = $engineText.Contains('K3_TILE_ROOT')
$r35Engine = $engineText.Contains('K3_TILE_EXTRA') -and $engineText.Contains('K3_DRAFT_CURVE')
$maskEngine = $engineText.Contains('K3_TILE_MASK')
$bypassEngine = $engineText.Contains('K3_TILE_BYPASS')
$r37Engine = $engineText.Contains('K3_TILE_FAST') -and $engineText.Contains('[K37-TILE]')
$pairEngine = $engineText.Contains('[K37-PAIR]') -and $engineText.Contains('K3_VRAM_EXTRA_MB')
$threeEngine = $engineText.Contains('K36_EFC')
$fullEngine = $engineText.Contains('K3_TILE_FULL')
Remove-Variable engineText
if (!$Cpu -and !$CpuExperts -and !(Test-Path -LiteralPath (Join-Path $EngineDir 'coli_cuda_k3.dll') -PathType Leaf)) {
    Write-Warning "No coli_cuda_k3.dll in $EngineDir (c\build_k3_cuda.bat): a prompt's experts stay on the CPU"
}
# K3.1's prompt picks need the card's indexer: a coli_cuda_k3.dll older than dsa_config binds
# without a word (k3cu_dsa_mask is an optional export) and the engine then scores every MLA layer
# on the CPU, which is the same to the bit but holds a long prompt for minutes with the drives and
# the card idle. The engine says so once, in a line nobody reads; say it where the user looks.
# -Cpu and -CpuExperts already chose the CPU's arithmetic, so there the banner says it and stops.
$indexerOnGpu = $false
$chainDll = $false
if (!$Cpu -and !$CpuExperts) {
    $dll = Join-Path $EngineDir 'coli_cuda_k3.dll'
    if (Test-Path -LiteralPath $dll -PathType Leaf) {
        $dllText = [System.IO.File]::ReadAllText($dll, [System.Text.Encoding]::ASCII)
        $indexerOnGpu = $dllText.Contains('k3cu_dsa_mask')
        $chainDll = $dllText.Contains('k3cu_chain_ready') -and $dllText.Contains('k3cu_chain_mla') -and
            $dllText.Contains('k3cu_chain_pick') -and $dllText.Contains('k3cu_chain_kda') -and $dllText.Contains('k3cu_chain_route')
        $fullCuda = $dllText.Contains('k3cu_moe_tile16')
        Remove-Variable dllText
    }
    if (!$indexerOnGpu -and !$AllowCpuIndexer) {
        throw "coli_cuda_k3.dll in $EngineDir $(if (Test-Path -LiteralPath $dll) { 'predates Kimi K3.1 (no k3cu_dsa_mask)' } else { 'is missing' }): a prompt's index scores would run on the CPU, minutes for a long prompt with the card idle. Build both binaries with deploy\kimi-k31\build-windows.ps1, or pass -AllowCpuIndexer to run them anyway."
    }
}
foreach ($file in @('config.json', 'tokenizer.json')) {
    if (!(Test-Path -LiteralPath (Join-Path $ModelDir $file) -PathType Leaf)) {
        throw "Missing $file in $ModelDir (tools/download_kimi_k31_pro_4090.ps1 fetches the model and writes tokenizer.json)"
    }
}
# A converted installation keeps the native checkpoint on the last drive.
# Protect it from K3_FILL even if only part of a migration is visible.
$fullDir = Join-Path $ModelDir 'r35-full-tile16'
$fullIndex = '69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7'
$converted = (Test-Path -LiteralPath $fullDir -PathType Container) -and
    !(Test-Path -LiteralPath (Join-Path $ModelDir 'model-00002-of-000096.safetensors'))
if ($converted) {
    $NoFill = $true
    if (!$TileFull -and !$PSBoundParameters.ContainsKey('TileFull')) { $TileFull = $fullIndex }
    if (!$TileFull) { throw 'Use the full bank or point ModelDir at a native checkpoint' }
}
$shardDirs = @($ShardDir -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
# Append the separate checkpoint before selecting the cache and GPU profiles.
# A legacy three-entry ShardDir already includes the checkpoint. Preserve
# explicit native layouts with fewer mirrors and the native four-drive default.
if ($shardDirs.Count -eq 2 -and ($TileFull -or !$PSBoundParameters.ContainsKey('ShardDir'))) {
    if (!$CheckpointDir -or $CheckpointDir.Contains(';') -or $CheckpointDir -in (@($ModelDir) + $shardDirs)) {
        throw 'Use a separate checkpoint directory for the original shards'
    }
    $shardDirs += $CheckpointDir
} elseif ($PSBoundParameters.ContainsKey('CheckpointDir')) {
    throw 'Pass CheckpointDir with the two extra tile directories in ShardDir'
}
foreach ($dir in $shardDirs) {
    if (!(Test-Path -LiteralPath $dir -PathType Container)) { throw "Missing shard directory: $dir" }
}
$layout = Join-Path $ModelDir 'k3_layout.json'
if (Test-Path -LiteralPath $layout -PathType Leaf) {
    $state = Get-Content -LiteralPath $layout -Raw | ConvertFrom-Json
    if (!$state.complete) {
        throw "$ModelDir is not completely downloaded yet (k3_layout.json); rerun tools/download_kimi_k31_pro_4090.ps1"
    }
}
# The draft model: the folder named, or the one beside the model when it is there
$draftDir = ''
if (!$NoDraft -and !$Cpu) {
    $draftDir = $(if ($Draft) { $Draft } else { $ModelDir.TrimEnd('\', '/') + '-DSpark' })
    $draftFiles = @('config.json', 'model.safetensors' | ForEach-Object { Join-Path $draftDir $_ })
    if (@($draftFiles | Where-Object { !(Test-Path -LiteralPath $_ -PathType Leaf) }).Count) {
        if ($Draft) { throw "No draft model in $Draft (config.json and model.safetensors of Inferact/Kimi-K3.1-Pro-DSpark)" }
        $draftDir = ''
    } else {   # its kernels are coli_cuda_k3.dll's: one built before them leaves the engine without it
        $k3dll = Join-Path $EngineDir 'coli_cuda_k3.dll'
        $hasDraft = (Test-Path -LiteralPath $k3dll -PathType Leaf) -and
                    [System.IO.File]::ReadAllText($k3dll, [System.Text.Encoding]::ASCII).Contains('k3cu_draft_begin')
        if (!$hasDraft) {
            if ($Draft) { throw "coli_cuda_k3.dll in $EngineDir has no draft model kernels (k3cu_draft_begin): build it with c\build_k3_cuda.bat" }
            Write-Warning "A draft model is in $draftDir, but coli_cuda_k3.dll in $EngineDir predates it: running without"
            $draftDir = ''
        }
    }
}
$env:K3_DRAFT = $draftDir
if ($PSBoundParameters.ContainsKey('DraftAdapt')) { $env:K3_DRAFT_ADAPT = [string]$DraftAdapt }
if ($env:K3_DRAFT_ADAPT -eq '1' -and !$PSBoundParameters.ContainsKey('DraftCost')) { $DraftCost = 0 }
if (!$DraftCost -and !$PSBoundParameters.ContainsKey('DraftP')) { $DraftP = 0.90 }
if (!$draftDir -or !$Sessions) { $DraftRestore = 0 }
$env:K3_DRAFT_P = $DraftP.ToString([Globalization.CultureInfo]::InvariantCulture)
$env:K3_DRAFT_MAX = [string]$DraftMax
if (($DraftHead -or $DraftLookup) -and !$DraftCost) { throw 'Use -DraftCost 1 with -DraftHead or -DraftLookup' }
if ($DraftCost) { $env:K3_DRAFT_ADAPT = '0' }
$env:K3_DRAFT_COST = [string]$DraftCost
$env:K3_DRAFT_HEAD = [string]$DraftHead
$env:K3_DRAFT_LOOKUP = [string]$DraftLookup
$env:K3_DRAFT_STATS = [string]$DraftStats
$env:K3_DRAFT_RESTORE = [string]$DraftRestore
$env:K3_DIRS = $shardDirs -join ';'
if ($PSBoundParameters.ContainsKey('IoAdapt') -or [string]::IsNullOrEmpty($env:K3_IO_ADAPT)) {
    $env:K3_IO_ADAPT = [string]$IoAdapt
}
# Keep other layouts and explicit whole/split experiments on their old defaults.
$useHybrid32 = !$NoMirror -and $shardDirs.Count -eq 3 -and $env:K3_IO_ADAPT -eq '1' -and $MirrorRows -eq 16
if (!$useHybrid32) {
    if (!$PSBoundParameters.ContainsKey('IoBalance')) { $IoBalance = 0 }
    if (!$PSBoundParameters.ContainsKey('IoStats')) { $IoStats = 0 }
}
if ((!$useHybrid32 -or $IoBalance -ne 1) -and !$PSBoundParameters.ContainsKey('IoHybrid')) {
    $IoHybrid = 0
}
# Keep an explicitly requested spare cache usable with older launch commands.
# A positive pool or a different storage layout retains the r30.1 defaults.
$wantSpare = $(if ($PSBoundParameters.ContainsKey('ReadAheadCache')) { $ReadAheadCache } else { $env:K3_RA_CACHE -eq '1' })
$useWait0 = $useHybrid32 -and $IoHybrid -eq 32 -and $IoBalance -eq 1 -and !$Cpu -and !$CpuExperts -and
    !$ReadAheadGB -and (!$wantSpare -or $PSBoundParameters.ContainsKey('ReadAheadGB'))
if (!$useWait0) {
    if (!$PSBoundParameters.ContainsKey('ReadAheadGB')) { $ReadAheadGB = 20 }
    if (!$PSBoundParameters.ContainsKey('ReadAheadCache') -and $ReadAheadGB -gt 0) { $ReadAheadCache = 1 }
    if (!$PSBoundParameters.ContainsKey('CacheBalance')) { $CacheBalance = 0 }
    if (!$PSBoundParameters.ContainsKey('CacheStats')) { $CacheStats = 0 }
}
# Apply the measured profile as a unit. Explicit r32 experiments keep their
# original meaning, including a fixed layer cap without automatic ranking.
$useAutoI = !$NoAutoI -and $useWait0 -and $useLp16 -and $draftDir -and $indexerOnGpu -and
    $DenseGB -eq 20 -and $ReserveGB -eq 2 -and $CacheBalance -eq 2 -and $CachePolicy -in 0,2 -and
    !$ReadAheadCache -and $DraftCost -and $DraftMax -eq 7 -and $I4Rows -eq 8 -and
    [string]::IsNullOrEmpty($env:K3_SHARED_DECODE)
foreach ($key in @('MxKernel','SharedDecode','SharedLayers','VramPack','VramAuto','KdaCompact','RouterBatch')) {
    if ($PSBoundParameters.ContainsKey($key)) { $useAutoI = $false }
}
if ($useAutoI) {
    $MxKernel = 'I'
    $SharedLayers = 92
    $VramPack = 1
    $VramAuto = 1
    $KdaCompact = 1
    $RouterBatch = 1
    # r33.1 paired coding winner. Keep independent DSA and routing experiments explicit.
    if ($chainEngine -and $chainDll -and !$PSBoundParameters.ContainsKey('ChainLayers') -and
        !$PSBoundParameters.ContainsKey('ChainRoute') -and !$PSBoundParameters.ContainsKey('DsaMirror')) {
        $ChainLayers = 48
        if (!$PSBoundParameters.ContainsKey('NoFill')) { $NoFill = $true }
    }
    if (!$PSBoundParameters.ContainsKey('VramStats')) { $VramStats = 1 }
}
if ($ChainLayers -and !$PSBoundParameters.ContainsKey('DsaMirror')) { $DsaMirror = 2 }
if ($ChainRoute -and !$ChainLayers) { throw 'ChainRoute needs ChainLayers greater than zero' }
if ($ChainLayers -and $DsaMirror -ne 2) { throw 'ChainLayers needs DsaMirror 2' }
if ($DsaMirror) {
    if (!$VramAuto -or !$VramPack -or $Cpu -or $CpuExperts -or $DenseGB -le 0 -or
        !$indexerOnGpu -or !$chainDll -or !$chainEngine) {
        throw 'Use the r33 GPU package with VramAuto 1 and VramPack 1 for the decode chain'
    }
}
Remove-Item -LiteralPath Env:K36_EFC -ErrorAction SilentlyContinue
if (!$TileFull -and $PSBoundParameters.ContainsKey('TileDrives')) { throw 'TileDrives requires the full tile16 layout' }
if ($TileFull) {
    if ($TileFull -ne $fullIndex) { throw 'Unsupported full bank for this Kimi K3.1 Pro build' }
    # A caller that supplies four drive overrides keeps the four-drive layout.
    if (!$PSBoundParameters.ContainsKey('TileDrives')) {
        foreach ($key in 'MirrorSplits','IoReaders','IoDepth') {
            if ($PSBoundParameters.ContainsKey($key) -and ($PSBoundParameters[$key] -split '[;,]').Count -eq 4) {
                $TileDrives = 4
            }
        }
    }
    if ($TileDrives -eq 3) {
        if (!$threeEngine) { throw 'Use the r36 engine or pass -TileDrives 4' }
        $env:K36_EFC = '1'
        if (!$PSBoundParameters.ContainsKey('MirrorSplits')) {
            $MirrorSplits = $TileSplits
            $shares = $MirrorSplits -split '[;,]'
            if ($shares.Count -ne 3 -or @($shares | Where-Object { $_ -notmatch '^[0-9]+(\.[0-9]+)?$' -or [double]$_ -le 0 }).Count) {
                throw 'TileSplits needs three positive weights for E/F/C'
            }
        }
    }
    foreach ($key in 'MirrorSplits','IoReaders','IoDepth') {
        if ($PSBoundParameters[$key] -and ($PSBoundParameters[$key] -split '[;,]').Count -ne $TileDrives) {
            throw "$key requires one value per active tile drive ($TileDrives)"
        }
    }
    if ($IoAlign64 -gt $TileDrives) { throw 'IoAlign64 exceeds active tile drive count' }
    if (!$PSBoundParameters.ContainsKey('EarlyPages') -and $useLp16) { $EarlyPages = 1 }
    if (!$PSBoundParameters.ContainsKey('TileStats')) { $TileStats = 1 }
    if ($r37Engine) {
        # This machine has 192 GiB physical RAM. Preserve the native ceiling on smaller hosts.
        if (!$PSBoundParameters.ContainsKey('RamGB') -and $useLp16) {
            try {
                $memory = Get-CimInstance -ClassName Win32_OperatingSystem -Property TotalVisibleMemorySize,FreePhysicalMemory
                # Win32_OperatingSystem reports KiB. 180 decimal GB leaves room for Windows.
                if ($memory.TotalVisibleMemorySize * 1KB -ge 190GB -and $memory.FreePhysicalMemory * 1KB -ge 170GB) {
                    $RamGB = 180
                }
            } catch {
                Write-Verbose 'Memory query unavailable. Keeping the original RAM ceiling.'
            }
        }
        if (!$PSBoundParameters.ContainsKey('TileFast')) { $TileFast = $(if ($pairEngine) { 37 } else { 5 }) }
        if ($pairEngine -and $useAutoI -and !$PSBoundParameters.ContainsKey('VramExtraMB')) {
            $VramExtraMB = 384
        }
        if (!$PSBoundParameters.ContainsKey('CachePolicy')) { $CachePolicy = 2 }
    }
    if (!$PSBoundParameters.ContainsKey('PrefetchTop')) { $env:K3_PREFETCH_TOP = '2' }
    $standardReaders = (@('4') * $TileDrives) -join ';'
    if (!$PSBoundParameters.ContainsKey('IoReaders') -and $IoPerDrive -eq 4) { $IoReaders = $standardReaders }
    if (!$PSBoundParameters.ContainsKey('IoDepth') -and $IoReaders -eq $standardReaders) { $IoDepth = $standardReaders }
    if (!$NoDenseCache -and !$DenseCache) { $DenseCache = Join-Path $ModelDir 'k3_dense_cache.bin' }
    if (!$PSBoundParameters.ContainsKey('TileKernel')) {
        $TileKernel = 3
        if (!$PSBoundParameters.ContainsKey('TileMask')) { $TileMask = 239 }
    }
    if ($draftDir -and $DraftCost -and !$PSBoundParameters.ContainsKey('DraftCurve')) { $DraftCurve = 1 }
}
$env:K3_TILE_FULL = $TileFull.ToLowerInvariant()
if ($TileFull) {
    $NoFill = $true
    if (!$fullEngine -or $TileRoot -or $TileExtra -or $NoMirror -or $shardDirs.Count -ne 3 -or $ReadAheadGB -or
        $Cpu -or $CpuExperts -or !$indexerOnGpu -or !$fullCuda) {
        throw 'TileFull requires the complete Windows GPU package, no partial banks, four drives and ReadAheadGB 0'
    }
    $tileDirs = (@($ModelDir) + @($shardDirs))[0..($TileDrives-1)]
    foreach ($dir in $tileDirs) {
        $base = Join-Path $dir 'r35-full-tile16'
        $idx = Get-Item -LiteralPath (Join-Path $base 'hot.idx')
        $data = Get-Item -LiteralPath (Join-Path $base 'hot.bin')
        $sha = [Security.Cryptography.SHA256]::Create()
        try {
            $hash = [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($idx.FullName))).Replace('-', '')
        } finally { $sha.Dispose() }
        if ($idx.Length -ne 1978416 -or $data.Length -ne 1446456066048 -or $hash -ne $TileFull) {
            throw "Incomplete or different full tile bank in $dir"
        }
    }
    if (@(Get-ChildItem -LiteralPath $shardDirs[2] -File -Filter '*.safetensors').Count -ne 188) {
        throw 'TileFull needs all original model shards on the fourth drive'
    }
    Write-Host "Full tile16 on $TileDrives drives, 82432 experts. Index SHA256 $TileFull"
}
$env:K3_MIRROR = $(if ($NoMirror) { '0' } else { '1' })
$env:K3_MIRROR_SPLIT = [string]$MirrorSplit
$env:K3_MIRROR_ROWS = [string]$MirrorRows
$env:K3_IO_READERS = $IoReaders
$env:K3_IO_DEPTH = $IoDepth
$env:K3_IO_STATS = [string]$IoStats
$env:K3_IO_BALANCE = [string]$IoBalance
$env:K3_IO_HYBRID = [string]$IoHybrid
$env:K3_IO_ALIGN64 = [string]$IoAlign64
$env:K3_IO_SWAP_RANGES = [string]$IoSwapRanges
$env:K3_READ_MIB = [string]$ReadMiB
if ($MirrorSplits) { $env:K3_MIRROR_SPLITS = $MirrorSplits } else { Remove-Item -LiteralPath Env:K3_MIRROR_SPLITS -ErrorAction SilentlyContinue }
$env:K3_FILL = $(if ($NoFill -or !$shardDirs.Count) { '0' } else { '1' })
$fillKeep = $(if ($FillKeepGB -gt 0) { $FillKeepGB } elseif ($Sessions -gt 0) { $SessionDiskGB + 64 } else { 64 })
$env:K3_FILL_KEEP_GB = [string]$fillKeep
$env:K3_CUDA = '0'                     # no VRAM tier: a decode step's experts on the CPU, read in place
$env:K3_GPU_EXPERTS = $(if ($Cpu -or $CpuExperts) { '0' } else { '1' })
$env:K3_READAHEAD_GB = $(if ($Cpu -or $CpuExperts) { '0' } else { $ReadAheadGB.ToString([Globalization.CultureInfo]::InvariantCulture) })
$env:K3_CACHE_BALANCE = [string]$CacheBalance
if ($CachePolicy -eq 2 -and !$r37Engine) { throw 'CachePolicy 2 requires r37' }
$env:K3_CACHE_POLICY = [string]$CachePolicy
$env:K3_CACHE_STATS = [string]$CacheStats
$env:K3_CUDA_DENSE = $(if ($Cpu -or $DenseGB -le 0) { '0' } else { '1' })
$env:K3_CUDA_DENSE_GB = [string]$DenseGB
$env:K3_CUDA_RESERVE_GB = [string]$ReserveGB
$env:K3_CUDA_RELEASE_HOST = '1'
$env:K3_EXPERT_GB = '1000'             # the cache takes what RamGB leaves (the engine clamps it)
$env:K3_MAXT = [string]$Context
$env:K3_CHUNK = [string]$Chunk
$env:K3_DENSE_CACHE = $(if ($NoDenseCache) { '0' } elseif ($DenseCache) { $DenseCache } else { '1' })
$env:AUTOPIN = $(if ($Pins) { '1' } else { '0' })
$env:K3_DIRECT = '1'
$env:K3_PIPE = '1'
$env:K3_MX_KERNEL = $MxKernel.ToUpperInvariant()
$env:K3_I4_ROWS = [string]$I4Rows
if ($IoPerDrive -gt 0) { $env:K3_IO_PER_DRIVE = [string]$IoPerDrive } else { Remove-Item -LiteralPath Env:K3_IO_PER_DRIVE -ErrorAction SilentlyContinue }
$env:K3_PREFETCH = [string]$Prefetch
if ($PSBoundParameters.ContainsKey('PrefetchTop')) { $env:K3_PREFETCH_TOP = [string]$PrefetchTop }
if ($PSBoundParameters.ContainsKey('PrefetchRows') -or [string]::IsNullOrEmpty($env:K3_PREFETCH_ROWS)) { $env:K3_PREFETCH_ROWS = [string]$PrefetchRows }
if ($PSBoundParameters.ContainsKey('PrefetchLimit') -or [string]::IsNullOrEmpty($env:K3_PREFETCH_LIMIT)) { $env:K3_PREFETCH_LIMIT = [string]$PrefetchLimit }
if ($PSBoundParameters.ContainsKey('PrefetchAdapt') -or [string]::IsNullOrEmpty($env:K3_PREFETCH_ADAPT)) { $env:K3_PREFETCH_ADAPT = [string]$PrefetchAdapt }
if ($PSBoundParameters.ContainsKey('PrefetchStats') -or [string]::IsNullOrEmpty($env:K3_PREFETCH_STATS)) { $env:K3_PREFETCH_STATS = [string]$PrefetchStats }
if ($PSBoundParameters.ContainsKey('ReadAheadCache') -or [string]::IsNullOrEmpty($env:K3_RA_CACHE)) {
    $env:K3_RA_CACHE = [string]$ReadAheadCache
}
if ($PSBoundParameters.ContainsKey('SharedDecode')) { $env:K3_SHARED_DECODE = [string]$SharedDecode }
if ($SharedLayers -gt 0) {
    if ($PSBoundParameters.ContainsKey('SharedDecode') -and !$SharedDecode) { throw 'SharedLayers needs SharedDecode enabled.' }
    $env:K3_SHARED_DECODE = '1'
}
$env:K3_SHARED_LAYERS = [string]$SharedLayers
$env:K3_VRAM_PACK = [string]$VramPack
$env:K3_VRAM_AUTO = [string]$VramAuto
$env:K3_VRAM_STATS = [string]$VramStats
$env:K3_KDA_COMPACT = [string]$KdaCompact
$env:K3_ROUTER_BATCH = [string]$RouterBatch
$env:K3_CHAIN_LAYERS = [string]$ChainLayers
$env:K3_CHAIN_ROUTE = [string]$ChainRoute
$env:K3_DSA_MIRROR = [string]$DsaMirror
$env:K3_CHAIN_MB = [string]$ChainMB
if (($TileRoot -or $EarlyPages -or $MxKernel -in 'J','K') -and !$tileEngine) {
    throw 'Use the r34 Kimi executable for the selected layout and CPU settings'
}
Remove-Item -LiteralPath Env:K3_TILE_TEST_DIR -ErrorAction SilentlyContinue
Remove-Item -LiteralPath Env:K3_TILE_EXTRA -ErrorAction SilentlyContinue
$env:K3_TILE_ROOT = $TileRoot.ToLowerInvariant()
Remove-Item -LiteralPath Env:K3_TILE_MASK -ErrorAction SilentlyContinue
Remove-Item -LiteralPath Env:K3_VRAM_EXTRA_MB -ErrorAction SilentlyContinue
if ($TileFast -ge 16 -and !$pairEngine) { throw 'Use the r37 full-bank S=1/2 build' }
if ($VramExtraMB) {
    if (!$TileFull -or !$pairEngine -or !$VramPack -or !$VramAuto -or $ReserveGB -ne 2 -or $DenseGB -ne 20) {
        throw 'VramExtraMB needs r37 full banks, VramPack 1, VramAuto 1, DenseGB 20 and ReserveGB 2'
    }
    $env:K3_VRAM_EXTRA_MB = [string]$VramExtraMB
    Write-Host "Additional VRAM requested for dense weights $VramExtraMB MiB"
}
Remove-Item -LiteralPath Env:K3_TILE_FAST -ErrorAction SilentlyContinue
if ($TileFast -and (!$TileFull -or !$r37Engine)) { throw 'TileFast requires r37 and TileFull' }
if ($TileFull -and $r37Engine) {
    $env:K3_TILE_FAST = [string]$TileFast
    Write-Host "r37 tile16 fast mode $TileFast"
}
Remove-Item -LiteralPath Env:K3_TILE_BYPASS -ErrorAction SilentlyContinue
if ($TileFull -and $bypassEngine -and !$PSBoundParameters.ContainsKey('TileBypass')) { $TileBypass = 1 }
if ($TileBypass) {
    if (!$TileFull -or !$bypassEngine) { throw 'TileBypass requires r36 and TileFull' }
    $env:K3_TILE_BYPASS = '1'
}
if ($PSBoundParameters.ContainsKey('TileMask') -or ($TileFull -and !$PSBoundParameters.ContainsKey('TileKernel'))) {
    if (!$maskEngine) { throw 'TileMask requires the r36 Kimi executable' }
    if ($PSBoundParameters.ContainsKey('TileKernel') -and $TileKernel -ne 3) { throw 'TileMask requires TileKernel 3' }
    $TileKernel = 3
    $env:K3_TILE_MASK = [string]$TileMask
    Write-Host "r36 tile16 row mask $TileMask"
} elseif ($TileKernel -eq 3) {
    throw 'TileKernel 3 requires TileMask'
}
if (($TileExtra -or $TileKernel -or $DraftCurve) -and !$r35Engine) { throw 'Use the r35 Kimi executable' }
if (($TileExtra -or $TileKernel) -and !$TileRoot -and !$TileFull) { throw 'r35 tile settings require TileRoot' }
if ($DraftCurve -and (!$DraftCost -or !$draftDir)) { throw 'DraftCurve requires DSpark and DraftCost 1' }
$env:K3_TILE_EXTRA = $TileExtra.ToLowerInvariant()
$env:K3_TILE_KERNEL = [string]$TileKernel
$env:K3_DRAFT_CURVE = [string]$DraftCurve
if ($TileFull) { Write-Host "Tile kernel $TileKernel, draft curve $DraftCurve, Windows BypassIO request $TileBypass" }
$env:K3_TILE_STATS = [string]$TileStats
$env:K3_EARLY_PAGES = [string]$EarlyPages
if ($TileRoot) {
    if ($NoMirror -or $ReadAheadGB -or $shardDirs.Count -ne 3) { throw 'TileRoot needs four mirrors and ReadAheadGB 0' }
    foreach ($dir in (@($ModelDir) + @($shardDirs))) {
        $idx = Join-Path $dir 'r34-tile16\hot.idx'
        $sha = [Security.Cryptography.SHA256]::Create()
        try {
            $bytes = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $idx).Path)
            $hash = [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '')
        } finally { $sha.Dispose() }
        if (!(Test-Path -LiteralPath (Join-Path $dir 'r34-tile16\hot.bin')) -or $hash -ne $TileRoot) {
            throw "Incomplete or different r34-tile16 copy in $dir"
        }
        if ($TileExtra) {
            $idx35 = Join-Path $dir 'r35-layers8\hot.idx'
            $data35 = Get-Item -LiteralPath (Join-Path $dir 'r35-layers8\hot.bin')
            $sha = [Security.Cryptography.SHA256]::Create()
            try {
                $bytes = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $idx35).Path)
                $hash35 = [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '')
            } finally { $sha.Dispose() }
            if ($data35.Length -ne 122708017152 -or $hash35 -ne $TileExtra) {
                throw "Incomplete or different r35-layers8 copy in $dir"
            }
        }
    }
    Write-Host "r34 tile16 enabled on four drives. Index SHA256 $TileRoot"
    if ($TileExtra) { Write-Host "r35 eight layers enabled on four drives. Kernel $TileKernel, draft curve $DraftCurve" }
}
$env:COLI_K3_CKPT = [string]$Photos
$sessionPath = $(if ($SessionDir) { $SessionDir } else { Join-Path $ModelDir 'k3_sessions' })
$env:K3_SESSIONS = [string]$Sessions
$env:K3_SESSION_DIR = $(if ($Sessions -gt 0) { $sessionPath } else { '' })
$env:K3_SESSION_DISK_GB = [string]$SessionDiskGB
$env:OMP_NUM_THREADS = [string]$Threads
$env:K3_PREFILL_THREADS = [string]$PrefillThreads
$env:K3_CPU_PIN = [string]$CpuPin
$env:K3_IO_SEPARATE = [string]$IoSeparate
$env:K3_WAVE_ROWS = [string]$WaveRows
$env:K3_WAVE_MODE = [string]$WaveMode
$env:K3_CPU_STATS = [string]$CpuStats
$env:K3_LARGE_PAGES_GB = [string]$LargePagesGB
$env:COLI_NO_OMP_TUNE = '1'
$env:COLI_VULKAN = '0'
$env:COLI_CUDA = '0'                   # the launcher's own GPU tier is for other engines
$env:COLI_GPU = '0'
# Kimi Code can send a screenshot it stored as `blobref:<mime>;<sha256>` (after a restart or an
# undo): the gateway reads such a picture from Kimi Code's sessions folder, by its hash and checked
# against it. Set COLI_CLIENT_BLOB_DIRS yourself to name other folders (';' between them), or
# 'none' to read no client's pictures.
if ($null -eq $env:COLI_CLIENT_BLOB_DIRS) {
    $kimiCodeSessions = Join-Path $env:USERPROFILE '.kimi-code\sessions'
    if (Test-Path -LiteralPath $kimiCodeSessions -PathType Container) { $env:COLI_CLIENT_BLOB_DIRS = $kimiCodeSessions }
}
foreach ($key in @('K3_LAYERS', 'K3_TRACE', 'K3_LOGITS', 'K3_X0', 'K3_MMAP', 'K3_IO_THREADS', 'K3_LOAD_THREADS',
                   'K3_IO_DELAY_US', 'K3_VK', 'COLI_GPU_FAIL_AFTER', 'K3_VAL_LOGITS', 'K3_VALIDATE_LAYER',
                   'COLI_K3_CKPT_DIR', 'K3_SNAP_TEST', 'K3_DRAFT_DUMP', 'K3_DRAFT_ORACLE', 'K3_DRAFT_MINCTX',
                   'K3_MIRROR_ANY')) {
    Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
}
if ($TileFull) {
    Write-Host "Kimi K3.1 Pro tile reads from $($tileDirs -join '; '), checkpoint on $($shardDirs[2])"
} else {
    Write-Host "Kimi K3.1 Pro: $ModelDir$(if ($shardDirs.Count) { '; experts also from ' + ($shardDirs -join '; ') })"
}
if ($shardDirs.Count) {
    Write-Host "Files on the drives: $(if ($NoMirror) { 'each read from one drive (-NoMirror)' } elseif ($MirrorSplits) { "an expert read cut across the drives at initial weights $MirrorSplits" } else { "an expert read $([math]::Round(100 * $MirrorSplit))% from the model folder, the rest from the copy" }); $(if ($NoFill) { 'nothing copied at the start (-NoFill)' } else { "what $ModelDir lacks of them copied there at the start (keeping $fillKeep GB free)" })"
}
Write-Host "Requested adaptive mirror reads (K3_IO_ADAPT) $env:K3_IO_ADAPT, idle read-ahead cache (K3_RA_CACHE) $env:K3_RA_CACHE"
Write-Host "Expert cache balance $CacheBalance, frequency policy $CachePolicy, stats $CacheStats"
Write-Host "VRAM auto $VramAuto, packed $VramPack, shared layer cap $SharedLayers (0 follows SharedDecode), stats $VramStats, compact KDA $KdaCompact, batched router $RouterBatch"
if ($DsaMirror) { Write-Host "r33 decode chain up to $ChainLayers layers, route $ChainRoute, DSA mirror $DsaMirror, KV mirror limit $ChainMB MiB" }
Write-Host "Mirror rows $MirrorRows, hybrid threshold $IoHybrid, balance $IoBalance, 64 KiB start on piece $IoAlign64, ReadFile cap MiB $ReadMiB, stats $IoStats"
if ($IoReaders -or $IoDepth) { Write-Host "Device overrides, readers [$IoReaders], in-flight limits [$IoDepth]" }
Write-Host "Kimi K3.1 requested MXFP4 kernel $env:K3_MX_KERNEL, dense INT4 up to $env:K3_I4_ROWS rows"
Write-Host "CPU prefill $(if ($PrefillThreads) { $PrefillThreads } else { $Threads }), decode $Threads, pin $CpuPin, separate readers $IoSeparate, wave rows $WaveRows, mode $WaveMode, Large Pages limit $LargePagesGB GiB"
Write-Host "Prefetch rows $(if ($env:K3_PREFETCH_ROWS) { $env:K3_PREFETCH_ROWS } else { 4 }), candidates $(if ($env:K3_PREFETCH_TOP) { $env:K3_PREFETCH_TOP } else { 'auto' }), queue limit $(if ($env:K3_PREFETCH_LIMIT) { $env:K3_PREFETCH_LIMIT } else { 64 }), adaptive window $(if ($env:K3_PREFETCH_ADAPT -eq '1') { 'requested' } else { 'off' })"
Write-Host "RAM $RamGB GB, CPU $Threads, readers $(if ($IoPerDrive -gt 0) { $IoPerDrive } else { '2 (3 with the files on both drives)' }) per drive, prefetch $Prefetch, $(if ($env:K3_CUDA_DENSE -eq '1') { "dense matrices on the GPU up to $DenseGB GiB" } else { 'dense matrices on the CPU' })$(if ($env:K3_GPU_EXPERTS -eq '1') { ', a prompt step''s experts on the GPU too' })"
Write-Host "K3.1's index scores and picks: $(if ($indexerOnGpu) { 'on the GPU (k3cu_dsa_mask)' } elseif ($Cpu -or $CpuExperts) { 'on the CPU, as asked' } else { 'ON THE CPU: a long prompt waits here, see coli_cuda_k3.dll' })"
Write-Host "Context $Context tokens, replies up to $MaxOutput tokens, prompt steps of $Chunk (read-ahead $($env:K3_READAHEAD_GB) GB), $Photos photos (the system prompt's end and the turns')"
Write-Host "Dense matrices' quantization: $(if ($NoDenseCache) { 'from the checkpoint at every start (-NoDenseCache)' } else { 'kept in ' + $(if ($DenseCache) { $DenseCache } else { Join-Path $ModelDir 'k3_dense_cache.bin' }) + ' (33 GB, written by the first start)' })"
Write-Host "Conversations kept aside: $(if ($Sessions -gt 0) { "up to $Sessions, in $sessionPath (up to $SessionDiskGB GB), none in RAM" } else { 'off (-Sessions 0)' })"
Write-Host "Draft model: $(if ($draftDir) { "$draftDir -- up to $DraftMax guesses per step, DSpark threshold $DraftP, cost $DraftCost, confidence head $DraftHead, lookup $DraftLookup, session recovery $DraftRestore" } elseif ($NoDraft) { 'off (-NoDraft)' } else { 'none (Inferact/Kimi-K3.1-Pro-DSpark beside the model as <ModelDir>-DSpark turns it on)' })"
Write-Host "API: http://127.0.0.1:$Port/v1, model $ModelId"
& python (Join-Path $EngineDir 'coli') serve --model $ModelDir --ram $RamGB --ctx $Context `
    --ngen $MaxOutput --host 127.0.0.1 --port $Port --model-id $ModelId --kv-slots 1 `
    --queue-timeout 7200 --max-queue 8
exit $LASTEXITCODE
