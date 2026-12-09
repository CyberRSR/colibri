# Download Kimi K3.1 Pro and split every MoE layer over two to eight drives.
# Each --drive value is a full folder path with an optional =WEIGHT (relative read speed).
# The first folder is the model directory; pass the others to the launcher as -ShardDir.
# Rerun the same command to continue after an interruption. See docs/kimi_k3.md (Kimi K3.1).
# K3.1 Pro gets its own folders: a folder that holds Kimi K3 is refused (k3_layout.json names its repo).
param(
    # The engine's model folder: config, tokenizer, the files read at load, and its share of every layer
    [string]$ModelDir = 'C:\AI\Kimi-K3.1-Pro',
    [double]$ModelWeight = 10.4,
    # Additional shard folders and their relative read speeds; three or four drives are supported
    [string]$ShardDir = 'D:\AI\Models\Kimi-K3.1-Pro',
    [double]$ShardWeight = 6.55,
    # Optional third drive's folder and relative read speed
    [string]$ShardDir3 = '',
    [double]$ShardWeight3 = 1,
    # Optional fourth drive's folder and relative read speed
    [string]$ShardDir4 = '',
    [double]$ShardWeight4 = 1,
    # Files fetched at once
    [ValidateRange(1,16)][int]$Jobs = 3,
    [ValidateSet('auto', 'hf', 'http')][string]$Backend = 'auto',
    # Fetch the small files, print the plan and the space it needs, stop
    [switch]$DryRun,
    # Re-hash every file against the published bytes
    [switch]$Verify,
    # Put the cut shards back together as the published files (for another engine)
    [switch]$Join,
    [switch]$Status,
    # Free space to leave on each drive, GB
    [double]$ReserveGB = 20,
    # The Hugging Face repository and, optionally, a commit/branch/tag of it
    [string]$Repo = 'moonshotai/Kimi-K3.1-Pro',
    [string]$Revision = ''
)
$ErrorActionPreference = 'Stop'
$python = Get-Command python -ErrorAction SilentlyContinue
if (!$python) { $python = Get-Command py -ErrorAction SilentlyContinue }
if (!$python) { throw 'Python 3 is needed (python.org); huggingface_hub with hf_xet makes it faster' }
$tool = Join-Path $PSScriptRoot 'k3_download.py'
$driveArgs = @("--drive=$ModelDir=$ModelWeight", "--drive=$ShardDir=$ShardWeight")
if ($ShardDir3) { $driveArgs += "--drive=$ShardDir3=$ShardWeight3" }
if ($ShardDir4) { $driveArgs += "--drive=$ShardDir4=$ShardWeight4" }
$argv = @('-I', $tool) + $driveArgs + @(
          '--jobs', $Jobs, '--backend', $Backend, '--reserve-gb', $ReserveGB, '--repo', $Repo)
if ($Revision) { $argv += @('--revision', $Revision) }
if ($DryRun) { $argv += '--dry-run' }
if ($Verify) { $argv += '--verify' }
if ($Join) { $argv += '--join' }
if ($Status) { $argv += '--status' }
# Python's warnings go to stderr; Windows PowerShell must not make them errors
$ErrorActionPreference = 'Continue'
& $python.Source @argv
exit $LASTEXITCODE
