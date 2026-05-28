# Launcher for the Phase 2 real ingestion (task 3.11).
#
# Pins HuggingFace + datasets caches to the D drive (Requirement 11.1)
# and invokes the failure-tolerant driver. All output is teed to
# runs/phase2_real_ingest/driver.log so a separate watcher can tail it.

$ErrorActionPreference = 'Stop'

$root = 'D:\Duy\LVCF\DACD\model'
$cache = Join-Path $root 'external\_hf_cache'

$env:HF_HOME = $cache
$env:HF_HUB_CACHE = Join-Path $cache 'hub'
$env:HF_DATASETS_CACHE = Join-Path $cache 'datasets'
$env:HUGGINGFACE_HUB_CACHE = Join-Path $cache 'hub'
$env:XDG_CACHE_HOME = Join-Path $root 'external'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'

$logDir = Join-Path $root 'runs\phase2_real_ingest'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir 'driver.log'

Write-Output "[launcher] HF_HOME=$($env:HF_HOME)"
Write-Output "[launcher] log=$logFile"
Write-Output "[launcher] starting Phase 2 real ingestion at $(Get-Date -Format 'o')"

$python = Join-Path $root '.venv\Scripts\python.exe'
$script = Join-Path $root 'scripts\run_ingest_phase2.py'
$config = Join-Path $root 'configs\runs\phase2_real_ingest.yaml'

& $python -u $script --config $config 2>&1 | Tee-Object -FilePath $logFile
$exit = $LASTEXITCODE
Write-Output "[launcher] driver exited with code $exit at $(Get-Date -Format 'o')"
exit $exit
