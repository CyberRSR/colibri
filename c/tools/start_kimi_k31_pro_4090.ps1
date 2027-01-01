# Kimi K3.1 Pro r40 • RTX 4090 • Ryzen 9 7950X3D
# Меняйте значения в param(). Ключи командной строки действуют на один запуск.
# START-KIMI-K31-PRO.cmd -ShowSettings выводит итоговые настройки без загрузки модели.
# Порядок параметров сохранён для запуска из старых скриптов.
param(
    # Модель и API. Каталог D с исходными весами задан в CheckpointDir.
    [string]$ModelDir = 'E:\AI\Kimi-K3.1-Pro',
    [string]$ShardDir = 'F:\AI\Kimi-K3.1-Pro;C:\AI\Kimi-K3.1-Pro',
    [string]$ModelId = 'kimi-k3.1-pro',

    # Лимит процесса в ГБ. При нехватке RAM действует fallbackRamGB из блока ниже.
    [ValidateRange(16,190)][double]$RamGB = 186,
    # При PrefillThreads = 0 используется Threads.
    [ValidateRange(1,32)][int]$Threads = 16,
    [ValidateRange(0,32)][int]$PrefillThreads = 0,
    [ValidateSet(0,1)][int]$CpuPin = 1,
    [ValidateSet(0,1)][int]$IoSeparate = 1,
    [ValidateSet(0,32,64,128,256)][int]$WaveRows = 128,
    [ValidateSet(0,1,2)][int]$WaveMode = 1,
    [ValidateSet(0,1)][int]$CpuStats = 1,
    [ValidateRange(0,1024)][int]$LargePagesGB = 16,

    # SSD. Пустые IoReaders и IoDepth используют IoPerDrive для каждого диска.
    [ValidateRange(0,8)][int]$IoPerDrive = 4,
    [ValidatePattern('^([1-8](;[1-8]){0,7})?$')][string]$IoReaders = '',
    [ValidatePattern('^([1-8](;[1-8]){0,7})?$')][string]$IoDepth = '',
    [ValidateSet(0,1)][int]$IoStats = 1,
    [ValidateSet(0,1,2)][int]$IoBalance = 1,
    [ValidateRange(0,1024)][int]$IoHybrid = 32,
    [ValidateRange(0,8)][int]$IoAlign64 = 0,
    [ValidateSet(0,1)][int]$IoSwapRanges = 0,
    [ValidateSet(0,16)][int]$ReadMiB = 0,
    [ValidateRange(-1,1048576)][int]$MirrorRows = 16,

    # Копии на дисках. Для трёх SSD меняйте TileSplits в разделе tile16 ниже.
    [switch]$NoMirror,
    [ValidateRange(0.05,0.95)][double]$MirrorSplit = 0.5,
    # Веса для четырёх SSD (E/F/C/D). Аргумент -MirrorSplits имеет приоритет и для трёх.
    [string]$MirrorSplits = '1.2;1.2;1.1;0.5',
    [switch]$NoFill,
    [ValidateRange(0,100000)][double]$FillKeepGB = 0,

    # Предвыборка и видеопамять. DenseGB и ReserveGB указаны в ГиБ.
    # Для автоматического размещения на GPU оставьте штатные лимиты.
    [ValidateRange(0,1)][int]$Prefetch = 0,
    [ValidateRange(0,23)][double]$DenseGB = 20,
    [ValidateRange(0.5,8)][double]$ReserveGB = 2,

    # Контекст, API и сохранение сессий на диске. Пустые пути берутся из ModelDir.
    [ValidateRange(512,1048576)][int]$Context = 1048576,
    [ValidateRange(256,1048576)][int]$MaxOutput = 65536,
    [ValidateRange(1,16384)][int]$Chunk = 16384,
    [ValidateRange(0,64)][double]$ReadAheadGB = 0,
    [ValidateRange(0,8)][int]$Photos = 5,
    [ValidateRange(1,65535)][int]$Port = 18080,
    [string]$DenseCache = '',
    [switch]$NoDenseCache,
    [ValidateRange(0,64)][int]$Sessions = 16,
    [string]$SessionDir = '',
    [ValidateRange(1,4096)][int]$SessionDiskGB = 256,
    [switch]$Pins,

    # Черновая модель. Пустой путь включает поиск рядом с ModelDir в папке с суффиксом -DSpark.
    [string]$Draft = '',
    [switch]$NoDraft,
    [ValidateRange(0.5,1)][double]$DraftP = 0.70,
    [ValidateRange(1,7)][int]$DraftMax = 7,

    # Совместимость с запуском на CPU и со старыми библиотеками CUDA.
    [switch]$Cpu,
    [switch]$CpuExperts,
    [switch]$AllowCpuIndexer,

    # Предвыборка экспертов и кэш. Политика 2 учитывает частоту и давность использования.
    [ValidateRange(1,64)][int]$PrefetchTop = 2,
    [ValidateRange(1,8)][int]$PrefetchRows = 8,
    [ValidateRange(1,4096)][int]$PrefetchLimit = 64,
    [ValidateRange(0,1)][int]$PrefetchAdapt = 0,
    [ValidateRange(0,1)][int]$PrefetchStats = 1,
    [ValidateRange(0,1)][int]$ReadAheadCache = 0,
    [ValidateRange(0,2)][int]$CacheBalance = 2,
    [ValidateRange(0,2)][int]$CachePolicy = 2,
    [ValidateRange(0,1)][int]$CacheStats = 1,

    # GPU. -NoAutoI и явный выбор MxKernel или параметров размещения в командной
    # строке переводят профиль в ручной режим. -ShowSettings покажет результат.
    [switch]$NoAutoI,
    # $null выбирает режим по SharedLayers. Явное значение включает ручной режим GPU.
    [ValidateRange(0,1)][Nullable[int]]$SharedDecode = $null,
    [ValidateRange(0,92)][int]$SharedLayers = 92,
    [ValidateSet(0,1)][int]$VramPack = 1,
    [ValidateSet(0,1)][int]$VramAuto = 1,
    [ValidateSet(0,1)][int]$VramStats = 1,
    [ValidateSet(0,1)][int]$KdaCompact = 1,
    [ValidateSet(0,1)][int]$RouterBatch = 1,

    # Обработка слоёв на GPU. ChainMB ограничивает объём зеркала KV в МиБ.
    [ValidateRange(0,48)][int]$ChainLayers = 48,
    [ValidateSet(0,1)][int]$ChainRoute = 0,
    [ValidateSet(0,1,2)][int]$DsaMirror = 2,
    [ValidateRange(1,8192)][int]$ChainMB = 512,

    # Веса tile16. Пустой TileFull включает поиск полного банка. TileRoot и TileExtra для частичных банков.
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileRoot = '',
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileFull = '',
    [ValidateSet(0,1)][int]$TileStats = 1,
    [ValidateSet(0,1)][int]$EarlyPages = 1,
    [ValidatePattern('^([0-9a-f]{64})?$')][string]$TileExtra = '',

    # Ядро 3 использует маску. Биты 0–7 задают bias8 для групп из 1–8 строк.
    [ValidateRange(0,3)][int]$TileKernel = 3,
    [ValidateRange(0,255)][int]$TileMask = 239,
    # Запрос Windows BypassIO для каждого активного SSD. Ноль отключает запрос.
    [ValidateSet(0,1)][int]$TileBypass = 1,
    # Флаги TileFast складываются. 1 — SiTU, 2 — последовательный обход, 4 — повторное использование,
    # 8 — предвыборка, 16 — отдельные ядра S=1/2, 32 — объединённая обработка промпта.
    [ValidateRange(0,63)][int]$TileFast = 37,
    [ValidateSet(3,4)][int]$TileDrives = 3,
    # r38. Кэш поправок VNNI, контрольные 95 слотов и отключение EcoQoS у процесса.
    # Кэш компактных экспертов в памяти Windows. Не направлять чтения SSD в cudaHostAlloc.
    [ValidateSet(0,1)][int]$ScaleBias = 1,
    [ValidateSet(0,1)][int]$ScaleFixedCache = 0,
    [ValidateSet(0,1)][int]$NoEco = 0,

    # DSpark. При DraftAdapt = $null используется K3_DRAFT_ADAPT, если задана.
    # 1 — контроль r37, 3 — новая кривая, 4 — поправка на контекст и промахи, 5 — онлайн-калибровка.
    [ValidateRange(0,5)][int]$DraftCurve = 5,
    [ValidateRange(0,1)][Nullable[int]]$DraftAdapt = $null,
    [ValidateRange(0,1)][int]$DraftCost = 1,
    [ValidateRange(0,1)][int]$DraftHead = 0,
    [ValidateRange(0,2)][int]$DraftLookup = 0,
    [ValidateRange(0,1)][int]$DraftStats = 1,
    [ValidateRange(0,1)][int]$DraftRestore = 1,

    # Адаптивное чтение с SSD и выбор вычислительного ядра MXFP4.
    [ValidateRange(0,1)][int]$IoAdapt = 1,
    [ValidateSet('A','B','C','D','E','F','G','H','I','J','K')][string]$MxKernel = 'I',
    [ValidateSet(4,8)][int]$I4Rows = 8,

    # Пути и веса tile16. D хранит 188 исходных файлов. При TileDrives = 3 эксперты читаются с E/F/C.
    [string]$CheckpointDir = 'D:\AI\Models\Kimi-K3.1-Pro',
    # Начальные веса чтения с трёх SSD в порядке E/F/C.
    [string]$TileSplits = '1.1;1.1;1.0',
    # Дополнительная VRAM для весов в МиБ. Движок проверяет доступную память видеокарты.
    [ValidateRange(0,384)][int]$VramExtraMB = 384,

    # Проверить конфигурацию без запуска сервера.
    [switch]$ShowSettings,

    # r39. Только компактный банк r38. Ноль оставляет прежний режим.
    # IoPace 1 регулирует предвыборку, 2 дополнительно выбирает целые чтения.
    [ValidateRange(0,2)][int]$IoPace = 2,
    # Общие временные слоты входят в лимит RAM. Требуется CachePolicy 2.
    [ValidateRange(0,64)][int]$AdmitSlots = 32,
    # 1 учитывает текущий запрос, 2 также сохраняет часть истории при точном продолжении.
    [ValidateSet(0,1,2)][int]$PromptHeat = 1,
    # При обработке запроса GPU получает крупные задания первым.
    # В режиме 2 CPU также выбирает самые короткие задания.
    [ValidateRange(0,2)][int]$PromptOrder = 1,

    # r40. Порог задаётся в токенах одной порции входа, 0 отключает порог.
    # До порога включительно CPU считает маршрутизируемых экспертов.
    [ValidateRange(0,65536)][int]$PromptCutoff = 640,
    # Веса общих экспертов, уже находящиеся на видеокарте.
    [ValidateSet(0,1)][int]$PromptShared = 1,
    # Эксперименты. 0 сохраняет обычный путь r39 для длинных входов.
    [ValidateRange(0,4)][int]$Upload = 0,
    [ValidateRange(0,12)][int]$UploadRows = 0,
    [ValidateSet(0,1)][int]$UploadTail = 0,
    [ValidateRange(0,2)][int]$PromptBias = 0,
    [ValidateRange(1,16)][int]$PromptWave = 4,
    [ValidateRange(0,2)][int]$DecodeJobs = 0
)

# Ограничения для автоматического выбора. Явный -RamGB задаёт лимит вручную.
$minUsableRam = 190GB
$minFreeRam = 170GB
$minFreeCompactRam = 176GB
$legacyRamGB = 180
$legacyPrefetch = 1
$fallbackRamGB = 174
$fallbackMxKernel = 'D'
$legacyTileFast = 5
$legacyDraftCurve = 1
$legacyReadAheadGB = 20
$fixedDraftP = 0.90
$diskMarginGB = 64

# Служебные параметры сервера и движка.
$listenAddress = '127.0.0.1'
$kvSlots = 1
$queueTimeout = 7200
$maxQueue = 8
$engineOptions = @{
    K3_DIRECT = '1'
    K3_PIPE = '1'
    K3_CUDA_RELEASE_HOST = '1'
    K3_EXPERT_GB = '1000'   # Движок ограничит кэш оставшейся частью бюджета RAM.
    K3_CUDA = '0'           # Эксперты при генерации остаются на CPU.
    COLI_NO_OMP_TUNE = '1'
    COLI_VULKAN = '0'
    COLI_CUDA = '0'
    COLI_GPU = '0'
}

# Конец настроек. Сначала проверяем файлы, затем вычисляем параметры запуска.
$ErrorActionPreference = 'Stop'

# Параметры профиля остаются неизменными. В $run попадают только значения,
# которые зависят от режима запуска. Аргументы командной строки имеют приоритет.
$explicit = $PSBoundParameters
$run = @{}
function Select-ProfileSettings([string[]]$Names, [bool]$Enabled, $Fallback = 0) {
    foreach ($name in $Names) {
        $run[$name] = if ($Enabled -or $explicit.ContainsKey($name)) {
            Get-Variable -Name $name -Scope Script -ValueOnly -ErrorAction Stop
        } else { $Fallback }
    }
}

function Get-TileIndexHash([string]$Path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $Path -ErrorAction Stop).ProviderPath)
        [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '')
    } finally { $sha.Dispose() }
}

# Доступные ядра CPU и возможности движка.
$useLp16 = $CpuPin -and $Threads -eq 16 -and $PrefillThreads -in @(0,16) -and
    $env:COLI_OMP_SPIN -ne '0' -and [Environment]::OSVersion.Platform -eq 'Win32NT' -and
    [Environment]::ProcessorCount -eq 32 -and
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64() -eq 4294967295L
Select-ProfileSettings CpuPin,IoSeparate,WaveRows,WaveMode,CpuStats,LargePagesGB $useLp16
if ($run.IoSeparate -and (!$run.CpuPin -or [Math]::Max($Threads,$PrefillThreads) -ge 32)) {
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
$scaleEngine = $engineText.Contains('[K38-BANK]') -and $engineText.Contains('K3_SCALE_BIAS')
$r39Engine = $engineText.Contains('[K39-CACHE]') -and $engineText.Contains('[K39-PROMPT]')
$r40Engine = $engineText.Contains('[K40-POLICY]') -and $engineText.Contains('[K40-TURN]')
$fullEngine = $engineText.Contains('K3_TILE_FULL')
Remove-Variable engineText

# Библиотека CUDA читается один раз для всех проверок, включая DSpark.
$dll = Join-Path $EngineDir 'coli_cuda_k3.dll'
$dllText = if (!$Cpu -and (Test-Path -LiteralPath $dll -PathType Leaf)) {
    [System.IO.File]::ReadAllText($dll, [System.Text.Encoding]::ASCII)
} else { '' }
$hasDraft = $dllText.Contains('k3cu_draft_begin')
$indexerOnGpu = !$CpuExperts -and $dllText.Contains('k3cu_dsa_mask')
$chainDll = !$CpuExperts -and $dllText.Contains('k3cu_chain_ready') -and $dllText.Contains('k3cu_chain_mla') -and
    $dllText.Contains('k3cu_chain_pick') -and $dllText.Contains('k3cu_chain_kda') -and $dllText.Contains('k3cu_chain_route')
$scaleCuda = $dllText.Contains('k3cu_moe_scale24')
$r40Cuda = $dllText.Contains('k3cu_shared_prompt40') -and $dllText.Contains('k3cu_moe_submit40') -and $dllText.Contains('k3cu_trim40')
$fullCuda = $dllText.Contains('k3cu_moe_tile16')
Remove-Variable dllText
if (!$Cpu -and !$CpuExperts -and !$indexerOnGpu -and !$AllowCpuIndexer) {
    throw "coli_cuda_k3.dll in $EngineDir $(if (Test-Path -LiteralPath $dll) { 'predates Kimi K3.1 (no k3cu_dsa_mask)' } else { 'is missing' }): a prompt's index scores would run on the CPU, minutes for a long prompt with the card idle. Build both binaries with deploy\kimi-k31\build-windows.ps1, or pass -AllowCpuIndexer to run them anyway."
}

# Размещение модели и исходных весов.
foreach ($file in @('config.json', 'tokenizer.json')) {
    if (!(Test-Path -LiteralPath (Join-Path $ModelDir $file) -PathType Leaf)) {
        throw "Missing $file in $ModelDir (tools/download_kimi_k31_pro_4090.ps1 fetches the model and writes tokenizer.json)"
    }
}
$fullDir = Join-Path $ModelDir 'r35-full-tile16'
$fullIndex = '69883fed0bc7d68b455afae5b70085338c0f85c313086ca91de5167d2319fcf7'
$scaleIndex = 'e968e1b889b18ad6ecd3d584cf8fd3d07be24d5f4e3f538a5fa619532d25d9b8'
$scaleDir = Join-Path $ModelDir 'r38-scale24'
$converted = ((Test-Path -LiteralPath $fullDir -PathType Container) -or
              (Test-Path -LiteralPath $scaleDir -PathType Container)) -and
    !(Test-Path -LiteralPath (Join-Path $ModelDir 'model-00002-of-000096.safetensors'))
$bank = if ($converted -and !$TileFull -and !$explicit.ContainsKey('TileFull')) { $fullIndex } else { $TileFull }
if ($converted -and !$bank) { throw 'Use the full bank or point ModelDir at a native checkpoint' }
$shardDirs = @($ShardDir -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($shardDirs.Count -eq 2 -and ($bank -or !$explicit.ContainsKey('ShardDir'))) {
    if (!$CheckpointDir -or $CheckpointDir.Contains(';') -or $CheckpointDir -in (@($ModelDir) + $shardDirs)) {
        throw 'Use a separate checkpoint directory for the original shards'
    }
    $shardDirs += $CheckpointDir
} elseif ($explicit.ContainsKey('CheckpointDir')) {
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

$draftDir = if (!$NoDraft -and !$Cpu) {
    $candidate = if ($Draft) { $Draft } else { $ModelDir.TrimEnd('\', '/') + '-DSpark' }
    if (!(Test-Path -LiteralPath (Join-Path $candidate 'config.json') -PathType Leaf) -or
        !(Test-Path -LiteralPath (Join-Path $candidate 'model.safetensors') -PathType Leaf)) {
        if ($Draft) { throw "No draft model in $Draft (config.json and model.safetensors of Inferact/Kimi-K3.1-Pro-DSpark)" }
    } elseif (!$hasDraft) {
        if ($Draft) { throw "No DSpark kernels (k3cu_draft_begin) in $dll" }
        Write-Warning "DSpark disabled. No draft support in $dll"
    } else { $candidate }
}

# Режимы DSpark и дискового кэша с учётом переменных среды.
$adapt = if ($null -ne $DraftAdapt) { [string]$DraftAdapt } else { $env:K3_DRAFT_ADAPT }
Select-ProfileSettings DraftCost ($adapt -ne '1')
Select-ProfileSettings DraftP ([bool]$run.DraftCost) $fixedDraftP
if (($DraftHead -or $DraftLookup) -and !$run.DraftCost) { throw 'Use -DraftCost 1 with -DraftHead or -DraftLookup' }
$restore = [int]($DraftRestore -and $draftDir -and $Sessions)
$adaptiveIo = if ($explicit.ContainsKey('IoAdapt') -or !$env:K3_IO_ADAPT) { [string]$IoAdapt } else { $env:K3_IO_ADAPT }
$useHybrid32 = !$NoMirror -and $shardDirs.Count -eq 3 -and $adaptiveIo -eq '1' -and $MirrorRows -eq 16
Select-ProfileSettings IoBalance,IoStats $useHybrid32
Select-ProfileSettings IoHybrid ($useHybrid32 -and $run.IoBalance -eq 1)
$inheritSpare = !$explicit.ContainsKey('ReadAheadCache') -and $env:K3_RA_CACHE
$wantSpare = if ($inheritSpare) { $env:K3_RA_CACHE -eq '1' } else { $ReadAheadCache }
$useWait0 = $useHybrid32 -and $run.IoHybrid -eq 32 -and $run.IoBalance -eq 1 -and !$Cpu -and !$CpuExperts -and
    !$ReadAheadGB -and (!$wantSpare -or $explicit.ContainsKey('ReadAheadGB'))
Select-ProfileSettings ReadAheadGB ($useWait0 -or $ReadAheadGB -gt 0) $legacyReadAheadGB
Select-ProfileSettings ReadAheadCache ($useWait0 -or !$run.ReadAheadGB) 1
Select-ProfileSettings CacheBalance,CacheStats $useWait0

# Выбор GPU-профиля и цепочки слоёв.
$full37 = $bank -and $r37Engine
Select-ProfileSettings CachePolicy $full37
$manualGpu = @('MxKernel','SharedLayers','VramPack','VramAuto','KdaCompact','RouterBatch') |
    Where-Object { $explicit.ContainsKey($_) }
$standardGpuBudget = $DenseGB -eq 20 -and $ReserveGB -eq 2
$useAutoI = !$NoAutoI -and !$manualGpu -and $null -eq $SharedDecode -and $useWait0 -and $useLp16 -and $draftDir -and $indexerOnGpu -and
    $standardGpuBudget -and $run.CacheBalance -eq 2 -and $run.CachePolicy -in 0,2 -and
    !$run.ReadAheadCache -and $run.DraftCost -and $DraftMax -eq 7 -and $I4Rows -eq 8 -and !$env:K3_SHARED_DECODE
Select-ProfileSettings MxKernel $useAutoI $fallbackMxKernel
Select-ProfileSettings SharedLayers,VramPack,VramAuto,VramStats,KdaCompact,RouterBatch $useAutoI
$packedGpu = $run.VramPack -and $run.VramAuto
$autoChain = $useAutoI -and $chainEngine -and $chainDll -and $packedGpu -and
    !$explicit.ContainsKey('ChainRoute') -and !$explicit.ContainsKey('DsaMirror') -and !$explicit.ContainsKey('ChainLayers')
Select-ProfileSettings ChainLayers $autoChain
Select-ProfileSettings DsaMirror ($run.ChainLayers -gt 0)
$canExtendVram = $full37 -and $pairEngine -and $packedGpu -and $standardGpuBudget
Select-ProfileSettings VramExtraMB ($canExtendVram -and $useAutoI)
if ($ChainRoute -and !$run.ChainLayers) { throw 'ChainRoute needs ChainLayers greater than zero' }
if ($run.ChainLayers -and $run.DsaMirror -ne 2) { throw 'ChainLayers needs DsaMirror 2' }
if ($run.DsaMirror) {
    if (!$packedGpu -or $Cpu -or $CpuExperts -or $DenseGB -le 0 -or
        !$indexerOnGpu -or !$chainDll -or !$chainEngine) {
        throw 'Use the r33 GPU package with VramAuto 1 and VramPack 1 for the decode chain'
    }
}
if ($run.SharedLayers -and $SharedDecode -eq 0) { throw 'SharedLayers needs SharedDecode enabled.' }
if ($run.CachePolicy -eq 2 -and !$r37Engine) { throw 'CachePolicy 2 requires r37' }
if ($run.VramExtraMB -and !$canExtendVram) {
    throw 'VramExtraMB needs r37 full banks, VramPack 1, VramAuto 1, DenseGB 20 and ReserveGB 2'
}

# Лимит RAM. При нехватке свободной памяти уменьшаем только автоматический лимит.
$roomForProfile = if ($full37 -and $useLp16 -and !$explicit.ContainsKey('RamGB') -and $RamGB -gt $fallbackRamGB) {
    try {
        $memory = Get-CimInstance -ClassName Win32_OperatingSystem -Property TotalVisibleMemorySize,FreePhysicalMemory
        $memory.TotalVisibleMemorySize * 1KB -ge $minUsableRam -and $memory.FreePhysicalMemory * 1KB -ge $minFreeRam
    } catch {
        Write-Verbose 'Memory query unavailable'
        $false
    }
} else { $false }

# Число дисков и веса. Старые команды с четырьмя значениями включают D.
if (!$bank -and $explicit.ContainsKey('TileDrives')) { throw 'TileDrives requires the full tile16 layout' }
$perDriveOptions = 'MirrorSplits','IoReaders','IoDepth'
$fourEntries = $perDriveOptions | Where-Object { $explicit.ContainsKey($_) -and ($explicit[$_] -split '[;,]').Count -eq 4 }
$drives = if ($bank -and !$explicit.ContainsKey('TileDrives') -and $fourEntries) { 4 } else { $TileDrives }
$efc = $bank -and $drives -eq 3
$splits = if ($efc -and !$explicit.ContainsKey('MirrorSplits')) { $TileSplits } else { $MirrorSplits }
$uniform = if ($bank -and $IoPerDrive) { (@([string]$IoPerDrive) * $drives) -join ';' }
$readers = if ($IoReaders -or $explicit.ContainsKey('IoReaders')) { $IoReaders } else { $uniform }
$depth = if ($IoDepth -or $explicit.ContainsKey('IoDepth')) { $IoDepth } elseif ($readers -eq $uniform) { $uniform }
$compact = $false
if ($bank) {
    $tileDirs = (@($ModelDir) + @($shardDirs))[0..($drives-1)]
    # Выбрать общий формат до открытия файлов. Явное указание банка исключает откат.
    if (!$TileFull -and $scaleEngine -and $scaleCuda -and (Test-Path -LiteralPath $scaleDir -PathType Container)) {
        $complete = $true
        foreach ($dir in $tileDirs) {
            $candidateDir = Join-Path $dir 'r38-scale24'
            $candidateIdx = Join-Path $candidateDir 'hot.idx'
            $candidateBin = Join-Path $candidateDir 'hot.bin'
            if (!(Test-Path -LiteralPath $candidateIdx -PathType Leaf) -or
                !(Test-Path -LiteralPath $candidateBin -PathType Leaf) -or
                (Get-Item -LiteralPath $candidateBin).Length -ne 1385637765120 -or
                (Get-TileIndexHash $candidateIdx) -ne $scaleIndex) {
                $complete = $false
                break
            }
        }
        if ($complete) { $bank = $scaleIndex }
        else { Write-Warning 'Incomplete or unknown r38 bank. Checking all legacy copies.' }
    }
    $compact = $bank -eq $scaleIndex
    if ($compact -and (!$scaleEngine -or !$scaleCuda)) { throw 'Compact scales require the r38 host and CUDA DLL' }
    if (!$compact -and $bank -ne $fullIndex) { throw 'Unsupported full bank for this Kimi K3.1 Pro build' }
    if ($efc -and !$threeEngine) { throw 'Use the r36 engine or pass -TileDrives 4' }
    if ($efc -and !$explicit.ContainsKey('MirrorSplits')) {
        $shares = $splits -split '[;,]'
        if ($shares.Count -ne $drives -or @($shares | Where-Object { $_ -notmatch '^[0-9]+(\.[0-9]+)?$' -or [double]$_ -le 0 }).Count) {
            throw 'TileSplits needs three positive weights for E/F/C'
        }
    }
    $lists = @{
        MirrorSplits = $splits
        IoReaders = $readers
        IoDepth = $depth
    }
    foreach ($key in $lists.Keys) {
        if ($lists[$key] -and ($lists[$key] -split '[;,]').Count -ne $drives) {
            throw "$key requires one value per active tile drive ($drives)"
        }
    }
    if ($IoAlign64 -gt $drives) { throw 'IoAlign64 exceeds active tile drive count' }
    if (!$fullEngine -or $TileRoot -or $TileExtra -or $NoMirror -or $shardDirs.Count -ne 3 -or $run.ReadAheadGB -or
        $Cpu -or $CpuExperts -or !$indexerOnGpu -or !$fullCuda) {
        throw 'TileFull requires the complete Windows GPU package, no partial banks, four drives and ReadAheadGB 0'
    }
    $folderName = if ($compact) { 'r38-scale24' } else { 'r35-full-tile16' }
    $indexBytes = if ($compact) { 3297360 } else { 1978416 }
    $bankBytes = if ($compact) { 1385637765120 } else { 1446456066048 }
    foreach ($dir in $tileDirs) {
        $base = Join-Path $dir $folderName
        $idx = Get-Item -LiteralPath (Join-Path $base 'hot.idx')
        $data = Get-Item -LiteralPath (Join-Path $base 'hot.bin')
        $hash = Get-TileIndexHash $idx.FullName
        if ($idx.Length -ne $indexBytes -or $data.Length -ne $bankBytes -or $hash -ne $bank) {
            throw "Incomplete or different full tile bank in $dir"
        }
    }
    if (@(Get-ChildItem -LiteralPath $shardDirs[2] -File -Filter '*.safetensors').Count -ne 188) {
        throw 'TileFull needs all original model shards on the fourth drive'
    }
    Write-Host "Full tile16 on $drives drives, 82432 experts. Index SHA256 $bank"
}

# Режимы полных и частичных банков. Ноль в командной строке сохраняется.
Select-ProfileSettings TileStats ([bool]$bank)
Select-ProfileSettings EarlyPages ($bank -and $useLp16)
Select-ProfileSettings TileBypass ($bank -and $bypassEngine)
Select-ProfileSettings TileFast ($full37 -and $pairEngine) $(if ($full37) { $legacyTileFast } else { 0 })
Select-ProfileSettings ScaleBias,ScaleFixedCache $compact
$useR39 = $compact -and $r39Engine -and $efc -and $useWait0 -and $useLp16
$fullBudget = $useR39 -and $roomForProfile -and ($memory.FreePhysicalMemory * 1KB -ge $minFreeCompactRam)
$safeBudget = if ($roomForProfile) { $legacyRamGB } else { $fallbackRamGB }
Select-ProfileSettings RamGB ($fullBudget -or $RamGB -le $safeBudget) $safeBudget
Select-ProfileSettings Prefetch,PrefetchAdapt $useR39 $legacyPrefetch
Select-ProfileSettings IoPace,PromptOrder $useR39
$useR40 = $useR39 -and $r40Engine -and $r40Cuda -and !$Cpu -and !$CpuExperts
Select-ProfileSettings PromptCutoff,PromptShared,Upload,UploadRows,UploadTail,PromptBias,DecodeJobs $useR40
Select-ProfileSettings PromptWave $useR40 4
if (!$useR40 -and ($run.PromptCutoff -or $run.PromptShared -or $run.Upload -or $run.UploadRows -or
                   $run.UploadTail -or $run.PromptBias -or $run.DecodeJobs -or $explicit.ContainsKey('PromptWave'))) {
    throw 'r40 requires a matching host, CUDA DLL and compact E/F/C profile'
}
if (($run.UploadRows -or $run.UploadTail) -and !$run.PromptOrder) { throw 'UploadRows and UploadTail require PromptOrder 1 or 2' }
Select-ProfileSettings AdmitSlots,PromptHeat ($useR39 -and $run.CachePolicy -eq 2)
if (($run.IoPace -or $run.PromptOrder -or $run.AdmitSlots -or $run.PromptHeat) -and (!$compact -or !$r39Engine)) {
    throw 'Use an r39 build and the compact r38 bank for r39 settings'
}
if (($run.AdmitSlots -or $run.PromptHeat) -and $run.CachePolicy -ne 2) { throw 'AdmitSlots and PromptHeat require CachePolicy 2' }
$useCurve = $bank -and $draftDir -and $run.DraftCost
Select-ProfileSettings DraftCurve ($compact -and $useCurve) $(if ($useCurve) { $legacyDraftCurve } else { 0 })
Select-ProfileSettings TileKernel ($bank -or $explicit.ContainsKey('TileMask'))
$useMask = $explicit.ContainsKey('TileMask') -or ($bank -and !$explicit.ContainsKey('TileKernel') -and $run.TileKernel -eq 3)
if ($useMask -and !$maskEngine) { throw 'TileMask requires the r36 Kimi executable' }
if ($useMask -and $run.TileKernel -ne 3) { throw 'TileMask requires TileKernel 3' }
if (!$useMask -and $run.TileKernel -eq 3) { throw 'TileKernel 3 requires TileMask' }
if ($run.TileFast -ge 16 -and !$pairEngine) { throw 'Use the r37 full-bank S=1/2 build' }
if ($compact -and ($run.TileFast -band 16)) { throw 'TileFast bit 16 requires the original r35 tile16 bank' }
if (($run.ScaleBias -or $run.ScaleFixedCache) -and !$compact) { throw 'ScaleBias and ScaleFixedCache require compact r38 weights' }
if (($NoEco -or $run.DraftCurve -gt 2 -or $DraftLookup -eq 2) -and !$scaleEngine) { throw 'Use the r38 engine' }
if ($run.TileFast -and !$full37) { throw 'TileFast requires r37 and TileFull' }
if ($run.TileBypass -and (!$bank -or !$bypassEngine)) { throw 'TileBypass requires r36 and TileFull' }
if (($TileRoot -or $run.EarlyPages -or $run.MxKernel -in 'J','K') -and !$tileEngine) {
    throw 'Use the r34 Kimi executable for the selected layout and CPU settings'
}
if (($TileExtra -or $run.TileKernel -or $run.DraftCurve) -and !$r35Engine) { throw 'Use the r35 Kimi executable' }
if (($TileExtra -or $run.TileKernel) -and !$TileRoot -and !$bank) { throw 'r35 tile settings require TileRoot' }
if ($run.DraftCurve -and (!$run.DraftCost -or !$draftDir)) { throw 'DraftCurve requires DSpark and DraftCost 1' }
if ($TileRoot) {
    if ($NoMirror -or $run.ReadAheadGB -or $shardDirs.Count -ne 3) { throw 'TileRoot needs four mirrors and ReadAheadGB 0' }
    foreach ($dir in (@($ModelDir) + @($shardDirs))) {
        $idx = Join-Path $dir 'r34-tile16\hot.idx'
        $hash = Get-TileIndexHash $idx
        if (!(Test-Path -LiteralPath (Join-Path $dir 'r34-tile16\hot.bin')) -or $hash -ne $TileRoot) {
            throw "Incomplete or different r34-tile16 copy in $dir"
        }
        if ($TileExtra) {
            $idx35 = Join-Path $dir 'r35-layers8\hot.idx'
            $data35 = Get-Item -LiteralPath (Join-Path $dir 'r35-layers8\hot.bin')
            $hash35 = Get-TileIndexHash $idx35
            if ($data35.Length -ne 122708017152 -or $hash35 -ne $TileExtra) {
                throw "Incomplete or different r35-layers8 copy in $dir"
            }
        }
    }
    Write-Host "r34 tile16 enabled on four drives. Index SHA256 $TileRoot"
    if ($TileExtra) { Write-Host "r35 eight layers enabled on four drives. Kernel $($run.TileKernel), draft curve $($run.DraftCurve)" }
}

# Автозаполнение запрещено для всех полных банков, включая конвертированные.
$skipFill = $bank -or $NoFill -or ($autoChain -and $run.ChainLayers -and !$explicit.ContainsKey('NoFill'))
$fillKeep = if ($FillKeepGB -gt 0) { $FillKeepGB } elseif ($Sessions) { $SessionDiskGB + $diskMarginGB } else { $diskMarginGB }
$sessionPath = if ($SessionDir) { $SessionDir } else { Join-Path $ModelDir 'k3_sessions' }
$densePath = if ($NoDenseCache) { '0' } elseif ($DenseCache) { $DenseCache } elseif ($bank) { Join-Path $ModelDir 'k3_dense_cache.bin' } else { '1' }

# Каждая переменная движка вычисляется один раз. Пустое значение очищает
# унаследованную переменную, в том числе при отключении BypassIO и доп. VRAM.
$engineOptions += @{
    K3_DRAFT = $draftDir
    K3_DRAFT_ADAPT = $(if ($run.DraftCost) { '0' } else { $adapt })
    K3_DRAFT_P = $run.DraftP.ToString([Globalization.CultureInfo]::InvariantCulture)
    K3_DRAFT_MAX = [string]$DraftMax
    K3_DRAFT_COST = [string]$run.DraftCost
    K3_DRAFT_HEAD = [string]$DraftHead
    K3_DRAFT_LOOKUP = [string]$DraftLookup
    K3_DRAFT_STATS = [string]$DraftStats
    K3_DRAFT_RESTORE = [string]$restore
    K3_DIRS = $shardDirs -join ';'
    K3_IO_ADAPT = $adaptiveIo
    K36_EFC = $(if ($efc) { '1' })
    K3_MIRROR = $(if ($NoMirror) { '0' } else { '1' })
    K3_MIRROR_SPLIT = [string]$MirrorSplit
    K3_MIRROR_ROWS = [string]$MirrorRows
    K3_IO_READERS = $readers
    K3_IO_DEPTH = $depth
    K3_IO_STATS = [string]$run.IoStats
    K3_IO_BALANCE = [string]$run.IoBalance
    K3_IO_HYBRID = [string]$run.IoHybrid
    K3_IO_ALIGN64 = [string]$IoAlign64
    K3_IO_SWAP_RANGES = [string]$IoSwapRanges
    K3_READ_MIB = [string]$ReadMiB
    K3_MIRROR_SPLITS = $splits
    K3_FILL = $(if ($skipFill -or !$shardDirs.Count) { '0' } else { '1' })
    K3_FILL_KEEP_GB = [string]$fillKeep
    K3_GPU_EXPERTS = $(if ($Cpu -or $CpuExperts) { '0' } else { '1' })
    K3_READAHEAD_GB = $(if ($Cpu -or $CpuExperts) { '0' } else { $run.ReadAheadGB.ToString([Globalization.CultureInfo]::InvariantCulture) })
    K3_CACHE_BALANCE = [string]$run.CacheBalance
    K3_CACHE_POLICY = [string]$run.CachePolicy
    K3_IO_PACE = $(if ($compact -and $r39Engine) { [string]$run.IoPace })
    K3_ADMIT_SLOTS = $(if ($compact -and $r39Engine) { [string]$run.AdmitSlots })
    K3_PROMPT_HEAT = $(if ($compact -and $r39Engine) { [string]$run.PromptHeat })
    K3_PROMPT_ORDER = $(if ($compact -and $r39Engine) { [string]$run.PromptOrder })
    K3_PROMPT_CUTOFF = $(if ($useR40) { [string]$run.PromptCutoff })
    K3_PROMPT_SHARED = $(if ($useR40) { [string]$run.PromptShared })
    K3_UPLOAD = $(if ($useR40) { [string]$run.Upload })
    K3_UPLOAD_ROWS = $(if ($useR40) { [string]$run.UploadRows })
    K3_UPLOAD_TAIL = $(if ($useR40) { [string]$run.UploadTail })
    K3_PROMPT_BIAS = $(if ($useR40) { [string]$run.PromptBias })
    K3_GPU_CPU_WAVE = $(if ($useR40) { [string]$run.PromptWave })
    K3_DECODE_JOBS = $(if ($useR40) { [string]$run.DecodeJobs })
    # Эти параметры предназначены только для тестов.
    K3_PROMPT_CPU = $null
    K3_UPLOAD_PIECES = $null
    K3_UPLOAD_WAKE = $null
    K3_UPLOAD_ORDER = $null
    K3_CACHE_STATS = [string]$run.CacheStats
    K3_CUDA_DENSE = $(if ($Cpu -or $DenseGB -le 0) { '0' } else { '1' })
    K3_CUDA_DENSE_GB = [string]$DenseGB
    K3_CUDA_RESERVE_GB = [string]$ReserveGB
    K3_MAXT = [string]$Context
    K3_CHUNK = [string]$Chunk
    K3_DENSE_CACHE = $densePath
    AUTOPIN = $(if ($Pins) { '1' } else { '0' })
    K3_MX_KERNEL = $run.MxKernel.ToUpperInvariant()
    K3_I4_ROWS = [string]$I4Rows
    K3_IO_PER_DRIVE = $(if ($IoPerDrive) { [string]$IoPerDrive })
    K3_PREFETCH = [string]$run.Prefetch
    K3_PREFETCH_TOP = $(if ($bank -or $explicit.ContainsKey('PrefetchTop')) { [string]$PrefetchTop } else { $env:K3_PREFETCH_TOP })
    K3_PREFETCH_ROWS = $(if ($explicit.ContainsKey('PrefetchRows') -or !$env:K3_PREFETCH_ROWS) { [string]$PrefetchRows } else { $env:K3_PREFETCH_ROWS })
    K3_PREFETCH_LIMIT = $(if ($explicit.ContainsKey('PrefetchLimit') -or !$env:K3_PREFETCH_LIMIT) { [string]$PrefetchLimit } else { $env:K3_PREFETCH_LIMIT })
    K3_PREFETCH_ADAPT = $(if ($explicit.ContainsKey('PrefetchAdapt') -or !$env:K3_PREFETCH_ADAPT) { [string]$run.PrefetchAdapt } else { $env:K3_PREFETCH_ADAPT })
    K3_PREFETCH_STATS = $(if ($explicit.ContainsKey('PrefetchStats') -or !$env:K3_PREFETCH_STATS) { [string]$PrefetchStats } else { $env:K3_PREFETCH_STATS })
    K3_RA_CACHE = $(if ($inheritSpare) { $env:K3_RA_CACHE } else { [string]$run.ReadAheadCache })
    K3_SHARED_DECODE = $(if ($run.SharedLayers) { '1' } elseif ($null -ne $SharedDecode) { [string]$SharedDecode } else { $env:K3_SHARED_DECODE })
    K3_SHARED_LAYERS = [string]$run.SharedLayers
    K3_VRAM_PACK = [string]$run.VramPack
    K3_VRAM_AUTO = [string]$run.VramAuto
    K3_VRAM_STATS = [string]$run.VramStats
    K3_KDA_COMPACT = [string]$run.KdaCompact
    K3_ROUTER_BATCH = [string]$run.RouterBatch
    K3_CHAIN_LAYERS = [string]$run.ChainLayers
    K3_CHAIN_ROUTE = [string]$ChainRoute
    K3_DSA_MIRROR = [string]$run.DsaMirror
    K3_CHAIN_MB = [string]$ChainMB
    K3_TILE_ROOT = $TileRoot.ToLowerInvariant()
    K3_TILE_FULL = $bank.ToLowerInvariant()
    K3_GPU_PIN_GB = $(if ($compact) { '0' } else { $env:K3_GPU_PIN_GB })
    K3_SCALE_BIAS = $(if ($compact) { [string]$run.ScaleBias })
    K3_SCALE_FIXED_CACHE = $(if ($compact) { [string]$run.ScaleFixedCache })
    K3_NO_ECO = $(if ($NoEco) { '1' })
    K3_TILE_MASK = $(if ($useMask) { [string]$TileMask })
    K3_TILE_FAST = $(if ($full37) { [string]$run.TileFast })
    K3_TILE_BYPASS = $(if ($run.TileBypass) { [string]$run.TileBypass })
    K3_VRAM_EXTRA_MB = $(if ($run.VramExtraMB) { [string]$run.VramExtraMB })
    K3_TILE_EXTRA = $TileExtra.ToLowerInvariant()
    K3_TILE_KERNEL = [string]$run.TileKernel
    K3_DRAFT_CURVE = [string]$run.DraftCurve
    K3_TILE_STATS = [string]$run.TileStats
    K3_EARLY_PAGES = [string]$run.EarlyPages
    COLI_K3_CKPT = [string]$Photos
    K3_SESSIONS = [string]$Sessions
    K3_SESSION_DIR = $(if ($Sessions -gt 0) { $sessionPath } else { '' })
    K3_SESSION_DISK_GB = [string]$SessionDiskGB
    OMP_NUM_THREADS = [string]$Threads
    K3_PREFILL_THREADS = [string]$PrefillThreads
    K3_CPU_PIN = [string]$run.CpuPin
    K3_IO_SEPARATE = [string]$run.IoSeparate
    K3_WAVE_ROWS = [string]$run.WaveRows
    K3_WAVE_MODE = [string]$run.WaveMode
    K3_CPU_STATS = [string]$run.CpuStats
    K3_LARGE_PAGES_GB = [string]$run.LargePagesGB
}

$serveArgs = @('serve', '--model', $ModelDir, '--ram', $run.RamGB, '--ctx', $Context,
    '--ngen', $MaxOutput, '--host', $listenAddress, '--port', $Port, '--model-id', $ModelId,
    '--kv-slots', $kvSlots, '--queue-timeout', $queueTimeout, '--max-queue', $maxQueue)
if ($ShowSettings) {
    Write-Output "Kimi K3.1 Pro / $EngineDir"
    Write-Output "RamGB=$($run.RamGB)  TileFast=$($run.TileFast)  TileKernel=$($run.TileKernel)  TileBypass=$($run.TileBypass)  CachePolicy=$($run.CachePolicy)  VramExtraMB=$($run.VramExtraMB)"
    Write-Output "coli $($serveArgs -join ' ')"
    foreach ($key in ($engineOptions.Keys | Sort-Object)) {
        if (![string]::IsNullOrEmpty($engineOptions[$key])) { Write-Output "$key=$($engineOptions[$key])" }
    }
    exit 0
}

foreach ($key in $engineOptions.Keys) {
    if ([string]::IsNullOrEmpty($engineOptions[$key])) {
        Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
    } else {
        [Environment]::SetEnvironmentVariable($key, $engineOptions[$key], 'Process')
    }
}
# Kimi Code хранит изображения из переписки в папке сессий.
if ($null -eq $env:COLI_CLIENT_BLOB_DIRS) {
    $kimiCodeSessions = Join-Path $env:USERPROFILE '.kimi-code\sessions'
    if (Test-Path -LiteralPath $kimiCodeSessions -PathType Container) { $env:COLI_CLIENT_BLOB_DIRS = $kimiCodeSessions }
}
foreach ($key in @('K3_LAYERS', 'K3_TRACE', 'K3_LOGITS', 'K3_X0', 'K3_MMAP', 'K3_IO_THREADS', 'K3_LOAD_THREADS',
                   'K3_IO_DELAY_US', 'K3_VK', 'COLI_GPU_FAIL_AFTER', 'K3_VAL_LOGITS', 'K3_VALIDATE_LAYER',
                   'COLI_K3_CKPT_DIR', 'K3_SNAP_TEST', 'K3_DRAFT_DUMP', 'K3_DRAFT_ORACLE', 'K3_DRAFT_MINCTX',
                   'K3_MIRROR_ANY', 'K3_DRAFT_PROBE_ROWS', 'K3_ACCEPTED_ROUTES', 'K3_TILE_TEST_DIR')) {
    Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
}

if ($run.VramExtraMB) { Write-Host "Additional VRAM requested for dense weights $($run.VramExtraMB) MiB" }
if ($compact) { Write-Host "r38 compact tile16, bias cache $($run.ScaleBias), fixed capacity $($run.ScaleFixedCache), host cache, no CUDA pinning" }
if ($compact -and $r39Engine) { Write-Host "r39 prompt order $($run.PromptOrder), temporary slots $($run.AdmitSlots), prompt heat $($run.PromptHeat), IO pace $($run.IoPace)" }
if ($useR40) { Write-Host "r40 prompt CPU cutoff $($run.PromptCutoff), resident shared $($run.PromptShared), upload $($run.Upload), decode jobs $($run.DecodeJobs)" }
if ($full37) { Write-Host "tile16 fast mode $($run.TileFast)" }
if ($useMask) { Write-Host "Tile16 row mask $TileMask" }
if ($bank) { Write-Host "Tile kernel $($run.TileKernel), draft curve $($run.DraftCurve), Windows BypassIO request $($run.TileBypass)" }
if ($bank) {
    Write-Host "Kimi K3.1 Pro tile reads from $($tileDirs -join '; '), checkpoint on $($shardDirs[2])"
} else {
    Write-Host "Kimi K3.1 Pro: $ModelDir$(if ($shardDirs.Count) { '; experts also from ' + ($shardDirs -join '; ') })"
}
if ($shardDirs.Count) {
    Write-Host "Files on the drives: $(if ($NoMirror) { 'each read from one drive (-NoMirror)' } elseif ($splits) { "an expert read cut across the drives at initial weights $splits" } else { "an expert read $([math]::Round(100 * $MirrorSplit))% from the model folder, the rest from the copy" }); $(if ($skipFill) { 'nothing copied at the start (-NoFill)' } else { "what $ModelDir lacks of them copied there at the start (keeping $fillKeep GB free)" })"
}
Write-Host "Requested adaptive mirror reads (K3_IO_ADAPT) $env:K3_IO_ADAPT, idle read-ahead cache (K3_RA_CACHE) $env:K3_RA_CACHE"
Write-Host "Expert cache balance $($run.CacheBalance), frequency policy $($run.CachePolicy), stats $($run.CacheStats)"
Write-Host "VRAM auto $($run.VramAuto), packed $($run.VramPack), shared layer cap $($run.SharedLayers) (0 follows SharedDecode), stats $($run.VramStats), compact KDA $($run.KdaCompact), batched router $($run.RouterBatch)"
if ($run.DsaMirror) { Write-Host "GPU decode chain up to $($run.ChainLayers) layers, route $ChainRoute, DSA mirror $($run.DsaMirror), KV mirror limit $ChainMB MiB" }
Write-Host "Mirror rows $MirrorRows, hybrid threshold $($run.IoHybrid), balance $($run.IoBalance), 64 KiB start on piece $IoAlign64, ReadFile cap MiB $ReadMiB, stats $($run.IoStats)"
if ($readers -or $depth) { Write-Host "Device overrides, readers [$readers], in-flight limits [$depth]" }
Write-Host "Kimi K3.1 requested MXFP4 kernel $env:K3_MX_KERNEL, dense INT4 up to $env:K3_I4_ROWS rows"
Write-Host "CPU prefill $(if ($PrefillThreads) { $PrefillThreads } else { $Threads }), decode $Threads, pin $($run.CpuPin), separate readers $($run.IoSeparate), wave rows $($run.WaveRows), mode $($run.WaveMode), Large Pages limit $($run.LargePagesGB) GiB"
Write-Host "Prefetch rows $env:K3_PREFETCH_ROWS, candidates $(if ($env:K3_PREFETCH_TOP) { $env:K3_PREFETCH_TOP } else { 'auto' }), queue limit $env:K3_PREFETCH_LIMIT, adaptive window $(if ($env:K3_PREFETCH_ADAPT -eq '1') { 'requested' } else { 'off' })"
Write-Host "RAM $($run.RamGB) GB, CPU $Threads, readers $(if ($IoPerDrive -gt 0) { $IoPerDrive } else { '2 (3 with the files on both drives)' }) per drive, prefetch $($run.Prefetch), $(if ($env:K3_CUDA_DENSE -eq '1') { "dense matrices on the GPU up to $DenseGB GiB" } else { 'dense matrices on the CPU' })$(if ($env:K3_GPU_EXPERTS -eq '1') { ', a prompt step''s experts on the GPU too' })"
Write-Host "K3.1's index scores and picks: $(if ($indexerOnGpu) { 'on the GPU (k3cu_dsa_mask)' } elseif ($Cpu -or $CpuExperts) { 'on the CPU, as asked' } else { 'ON THE CPU: a long prompt waits here, see coli_cuda_k3.dll' })"
Write-Host "Context $Context tokens, replies up to $MaxOutput tokens, prompt steps of $Chunk (read-ahead $($env:K3_READAHEAD_GB) GB), $Photos photos (the system prompt's end and the turns')"
Write-Host "Dense matrices' quantization: $(if ($NoDenseCache) { 'from the checkpoint at every start (-NoDenseCache)' } else { 'kept in ' + $(if ($DenseCache) { $DenseCache } else { Join-Path $ModelDir 'k3_dense_cache.bin' }) + ' (33 GB, written by the first start)' })"
Write-Host "Conversations kept aside: $(if ($Sessions -gt 0) { "up to $Sessions, in $sessionPath (up to $SessionDiskGB GB), none in RAM" } else { 'off (-Sessions 0)' })"
Write-Host "Draft model: $(if ($draftDir) { "$draftDir -- up to $DraftMax guesses per step, DSpark threshold $($run.DraftP), cost $($run.DraftCost), confidence head $DraftHead, lookup $DraftLookup, session recovery $restore" } elseif ($NoDraft) { 'off (-NoDraft)' } else { 'none (Inferact/Kimi-K3.1-Pro-DSpark beside the model as <ModelDir>-DSpark turns it on)' })"
Write-Host "API: http://$($listenAddress):$Port/v1, model $ModelId"
& python (Join-Path $EngineDir 'coli') @serveArgs
exit $LASTEXITCODE
