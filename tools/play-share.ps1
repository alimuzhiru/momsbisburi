# Portable launcher for this build (Neptune_VI latest + save fix + pad auto-press), with the settings that
# measured best on an i9-12900KF / RTX 5070 12 GB / 32 GB PC: ~11 fps in the first boat mission, no freezes.
# See SHARE.md. You need your OWN copy of the game; nothing of the game is in this repository.
#
#   .\tools\play-share.ps1 -Game 'D:\path\to\game_scarlett_master.exe' -FsrDll 'D:\path\to\amd_fidelityfx_dx12.dll'
#   add -Warm the first time (translates every shader, several minutes)
#   add -FrameGen -OptiScaler 'D:\OptiScaler' for DLSS + frame generation (needs nvngx_dlss.dll in that folder)
#   add -NoAutoA to stop the automatic A/X presses of the first 240 s
param(
  [Parameter(Mandatory)][string]$Game,
  [string]$FsrDll = '',                 # a PC FidelityFX DLL (amd_fidelityfx_dx12.dll or amd_fidelityfx_upscaler_dx12.dll)
  [switch]$Warm,
  [switch]$FrameGen,
  [string]$OptiScaler = '',             # folder of an extracted OptiScaler release
  [switch]$NoAutoA,
  [switch]$Safe,                        # keep the GPU-command (indirect argument) checks: ~16 instead of ~18.5 fps, no hang risk
  [string]$Exe = (Join-Path $PSScriptRoot '..\target\release\victory.exe')
)
if (-not (Test-Path -LiteralPath $Game)) { "Not found: $Game"; exit 1 }
if (-not (Test-Path -LiteralPath $Exe)) { "Not found: $Exe (build it first: cargo build --release -p victory)"; exit 1 }
$Exe = (Resolve-Path $Exe).Path
$dir = Split-Path (Resolve-Path $Game).Path -Parent
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Remove-Item
$set = [ordered]@{
  VICTORY_CARD_WINDOWS_MB = '1024'; VICTORY_CARD_BUFFERS_MB = '1024'   # 12 GB card; on 8 GB try 768 / 768
  VICTORY_BAKE_TEXTURES_MS = '10000'; VICTORY_EARLY_TEXTURES_MS = '40'; VICTORY_WAVE_OWN_LDS_GROUPS = '64,128'
  VICTORY_WIDE_MERGE = '1'; VICTORY_RELAY_OWN_QUEUE = '1'; VICTORY_UNDER_WRITES_WORDS = '1'
  VICTORY_UNDER_WRITES_RUNS = '100000'; VICTORY_UNDER_WRITES_MASKS = '1'; VICTORY_RELAY = '2'
  VICTORY_WIDE_REFRESH = '1'; VICTORY_ASK_ONCE = '1'; VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_CARD_REHASH_RUNS = '1'
  VICTORY_JOIN_COPIES = '1'; VICTORY_D3D12_BACKGROUND = '0'; VICTORY_LATE_WAIT_LISTS = '1024'; VICTORY_WINDOW_TAILS = '1'
  VICTORY_TEXTURE_STAGE_MB = '256'; VICTORY_CARD_BUFFERS_MIN_KB = '64'; VICTORY_ASK_QUIET = '8'; VICTORY_COPY_CHANGED = '1'
  VICTORY_QUIET_BACK = '1'; VICTORY_LIST_POOL_MOST = '1024'; VICTORY_LIST_POOL_MB = '512'; VICTORY_WIDE_THREADS = '12'
  VICTORY_UNDER_WRITES_MASKS_LEAST = '1'; VICTORY_CLAMP_AFTER_WRITER = '1'; VICTORY_CLAMP_BATCH = '1'; VICTORY_THIN = '1'
  VICTORY_WATCH_4K = '1'; VICTORY_INDIRECT_RAW = '3'; VICTORY_TEXTURE_HASH_EVERY = '32'
  VICTORY_LEVELS_ON_DEMAND = '0'        # off: correct textures and faster on this PC
  VICTORY_WINDOW_KB = '1024'; VICTORY_CARD_WINDOW_UPLOAD = '1'; VICTORY_DROP_DXIL = '1'; VICTORY_DESC_DATA = '1'
  VICTORY_VRAM_IDLE_MS = '4000,1000,500'; VICTORY_PIPELINE_WAIT_MS = '2500'; VICTORY_DISCORD = '0'
  VICTORY_OCEAN_READBACK = '1'; VICTORY_GAME_DIR = $dir; VICTORY_DISPLAY_MODE = '1920x1080'
  # pages that hold what was last sent are not sent again; only changed card copies are checked; heap pass early
  VICTORY_WINDOW_SAME = '1'; VICTORY_DIRTY_LIST = '1'; VICTORY_AHEAD_EARLY = '1'
  VICTORY_TRIM_MAPPED = '2'             # the NVIDIA driver's shader-cache files out of the working set (~5 GB less RAM)
  VICTORY_WAVE_PAIRED_FIRST = 'CS_TransmissionVolumetrics_GenerateTiles'   # fixes the dark tiles on the water
  VICTORY_D16_INTEGER_VIEWS = '1'       # facial animation in cutscenes (16-bit integer face data)
  VICTORY_SCATTER_PAGE_LOCK = '1'       # shorter stalls at cutscene cuts
  VICTORY_TEXTURE_DROP_MIPS = '1'       # largest texture level left out: no card-full refusals (boxes/flat water at cuts), faster
  VICTORY_DSTORAGE_RECHECK = '1'        # faster streaming at cuts
}
# Fastest: indirect arguments go to the card unchecked (a garbage record could hang the GPU; none seen).
if ($Safe) { $set['VICTORY_CLAMP_AHEAD'] = '0' } else { $set['VICTORY_INDIRECT_RAW'] = '2' }
if (-not $NoAutoA) { $set['VICTORY_AUTO_A'] = '240' }
foreach ($k in $set.Keys) { Set-Item -Path ("Env:" + $k) -Value $set[$k] }

if ($Warm) {
  $inputs = 'shaders.rpf', 'game_scarlett_master.exe', 'XboxBvhBuilder.dll', 'amd_fidelityfx_upscaler_xbox.dll' |
    ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path $_ }
  & $Exe warm @inputs
}

$console = @()
if ($FrameGen) {
  if (-not $OptiScaler -or -not (Test-Path (Join-Path $OptiScaler 'OptiScaler.dll'))) { '-FrameGen needs -OptiScaler <extracted OptiScaler folder>'; exit 1 }
  $to = Join-Path $PSScriptRoot '..\target\opti'; New-Item -ItemType Directory -Force $to | Out-Null
  Get-ChildItem $OptiScaler -File | Where-Object { $_.Extension -in '.dll', '.ini' } | Copy-Item -Destination $to -Force
  Get-ChildItem $OptiScaler -Directory | Where-Object { $_.Name -ne 'Licenses' } | Copy-Item -Destination $to -Recurse -Force
  Move-Item (Join-Path $to 'OptiScaler.dll') (Join-Path $to 'dxgi.dll') -Force
  $ini = Get-Content (Join-Path $to 'OptiScaler.ini') -Raw
  foreach ($e in @(@('Upscalers','Dx12Upscaler','dlss'), @('FrameGen','Enabled','true'), @('FrameGen','FGInput','upscaler'),
                   @('FrameGen','FGOutput','fsrfg'), @('FSRFG','AllowAsync','true'), @('OptiFG','DisableHUDFix','true'))) {
    $ini = [regex]::Replace($ini, "(?ms)(^\[$($e[0])\][^\[]*?^)$($e[1])=[^\r\n]*", "`${1}$($e[1])=$($e[2])")
  }
  Set-Content (Join-Path $to 'OptiScaler.ini') $ini -NoNewline
  Copy-Item $Exe (Join-Path $to 'victory.exe') -Force
  $Exe = Join-Path $to 'victory.exe'
  $env:VICTORY_FSR_DLL = Join-Path $to 'amd_fidelityfx_dx12.dll'
  $console = @('--console', 'series-s')
} elseif ($FsrDll -and (Test-Path $FsrDll)) {
  $env:VICTORY_FSR_DLL = (Resolve-Path $FsrDll).Path
  $console = @('--console', 'series-s')    # Series S: 1280x720 scene upscaled to 1080p (faster)
} else {
  'No -FsrDll given: starting the slower Series X path.'
}
& $Exe run $Game --execute @console
