# Starts your own copy of the title on foxhound with the settings tested on an RTX 4070 SUPER (Series X profile,
# 2560x1440 output, DLSS Quality when NVIDIA Streamline is set up).
#
#   .\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss off            the title's own upscaling, no DLSS
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss balanced -FrameGen
#   .\scripts\play-foxhound.ps1 -Exe ... -SeriesS             Series S profile (1280x720 inside, faster, softer)
#   .\scripts\play-foxhound.ps1 -Exe ... -Build diag          diagnostics build (slower; captures, timelines)
#   .\scripts\play-foxhound.ps1 -Exe ... -Build prof -More @{VICTORY_PROFILE='120,420,2,C:\x\prof.txt'}
#                                                             release build with the sampling profiler only
#   .\scripts\play-foxhound.ps1 -Exe ... -Build noalloc       release build without mimalloc (copied to target\noalloc from
#                                                             cargo build --release -p victory --no-default-features --target-dir target-noalloc)
#   .\scripts\play-foxhound.ps1 -Exe ... -More @{VICTORY_AMBIENT_SPECULAR='0'}   add or override switches
#   .\scripts\play-foxhound.ps1 -Exe ... -Shaders             translate every shader ahead (once per build, minutes)
#   .\scripts\play-foxhound.ps1 -Exe ... -Warm                compile the pipelines earlier runs drew with (minutes)
#   .\scripts\play-foxhound.ps1 -Exe ... -Warm -All           compile every pipeline earlier runs created (hours)
# -Shaders and -Warm use the same switches as play (same -Dlss / -Res / -SeriesS), which the driver's cache needs.
#
# Build first (README). Run from a normal window, not as administrator. Each run writes a log to
# %LOCALAPPDATA%\victory\logs. Every VICTORY_... switch is described in a comment where the code reads it.
param(
    [Parameter(Mandatory)][string]$Exe,
    [ValidateSet('diag', 'release', 'prof', 'noalloc')][string]$Build = 'release',
    [switch]$SeriesS,
    # 1440: output and scene 2560x1440 (Series X, the image is patched); 1080to1440: scene 1920x1080 upscaled by
    # the title; 4k: the stock Series X output (3840x2160).
    [ValidateSet('1440', '1080to1440', '4k')][string]$Res = '1440',
    # DLSS Super Resolution in place of the title's upscaling; needs NVIDIA Streamline (README).
    [ValidateSet('off', 'dlaa', 'quality', 'balanced', 'performance')][string]$Dlss = 'quality',
    # DLSS Frame Generation (RTX 40 or later, hardware-accelerated GPU scheduling on); needs DLSS.
    [switch]$FrameGen,
    # Frames begin every 1/Fps s whatever the title asks (it asks 1/30); the frame time is the layer's limit.
    [ValidateRange(1, 1000)][int]$Fps = 0,
    [hashtable]$More = @{},
    # Instead of playing: translate every shader of the dump into the shader cache.
    [switch]$Shaders,
    # Instead of playing: compile pipelines ahead (`victory warm --used`; with -All every one in the book).
    [switch]$Warm,
    [switch]$All
)
$repo = Split-Path $PSScriptRoot -Parent
$settings = @{
    # Submission and copy machinery
    VICTORY_THIN = '1'; VICTORY_JOIN_PARTS = '8'; VICTORY_RELAY = '2'; VICTORY_RELAY_COPY = '1'; VICTORY_WIDE_BACK = '1'
    VICTORY_CARD_REHASH_RUNS = '1'; VICTORY_JOIN_COPIES = '1'; VICTORY_CARD_STEPS = '2'; VICTORY_CARD_AWAKE = '1'
    VICTORY_CARD_BUFFERS_MIN_KB = '64'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_INDIRECT_BATCH = '2'
    VICTORY_UPLOAD_AHEAD = '1'; VICTORY_SHOW_AFTER = '1'; VICTORY_MAP_THREADS = '1'
    # Shader writes into big write-combined copies stay on the card (VICTORY_WC_NO_BACK, 1 MB and up): no
    # compare or copy-back for them. Boat scene with the room settings below: 21.1-21.5 -> 23.7 / 23.8 fps median
    # (two runs), p10 14.4 -> 16.3, "preparing" 37 -> 31 ms. It was off for one-frame black character parts,
    # but those show without it too (DLSS-path issue, see PR #6); burst counts were lower with it.
    VICTORY_WC_NO_BACK = '1'; VICTORY_WC_NO_BACK_MIN_KB = '1024'
    # Fetched pieces checked against what their flight ended with, and fetched again when a later flight
    # was still at them (4-5 torn pieces a frame in the boat scene). 23.0 fps median with it against 21.9
    # without (2026-11-27, RTX 5060 Ti). It does not remove the one-frame black or stretched parts of
    # characters in cutscenes: denser screenshot sampling later found them with it, and with VICTORY_RELAY=1.
    VICTORY_FETCH_CHECK = '1'
    # Ranges of title memory up to 1 MB apart asked of the write watch in one kernel call (not 8 MB): GetWriteWatch
    # 4.1 -> 3.5 ms a frame, Series S + DLSS quality 25.7 -> 26.0 fps (256 KB: 25.2).
    VICTORY_AHEAD_GAP_KB = '1024'
    # Room on the card: 2 GB kept for render targets and textures held to 85 % of the budget. Without it the
    # card sat at ~95 % of its 14.7 GB budget on a 16 GB RTX 5060 Ti and "no room for new" textures came up;
    # with it the boat scene's median went 18.8 -> 21.7 / 21.8 fps (two runs) and "preparing" 43 -> 36 ms.
    VICTORY_CARD_ROOM_FOR_TARGETS_MB = '2048'; VICTORY_TEXTURE_ROOM_PERCENT = '85'
    # The title's page-mapping copies kept without Windows views (no cutscene freezes at scene cuts)
    VICTORY_SOFT_VIEWS = 'copies'
    # Textures: pool with no blocks made ahead, 16 ms a pass, no catch-up, levels not on demand (sharp)
    VICTORY_TEXTURE_POOL = '1'; VICTORY_RIPE_BLOCKS = '0'; VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_TEXTURE_CATCHUP = '0'
    VICTORY_TEXTURE_STAGE_MS = '16'; VICTORY_LEVELS_ON_DEMAND = '0'
    VICTORY_PRELUDE_UPLOADS = '1'; VICTORY_SHOW_NEW_LATER = '1'; VICTORY_POOL_SMALL = '0'; VICTORY_TABLED_REREAD = '1'
    VICTORY_QUEUE_HOST_TEXTURES = '0'
    # Descriptor heaps' records
    VICTORY_HEAP_SYNC_FIRST = '1'; VICTORY_SYNC_IN_PLACE = '1'; VICTORY_SPANS_QUICK = '1'; VICTORY_SYNC_FINE = '1'
    VICTORY_HEAP_SYNC_AT_SUBMIT = '1'
    # Light without the title's ray tracing: an estimate of indirect light and of reflections
    # Indirect light as a flat stand-in, not the estimate from the frame (0.8): with the estimate the title's
    # left-over probe light turned foliage purple/magenta on the DLSS path. Boat scene, DLSS performance:
    # 23.8 -> 24.2 fps median, purple pixels 0.22 % -> 0.06 %, dark one-frame cells 6.3 -> 5.1 a burst. 0.7: the
    # user found 0.3 and 0.5 shadows too dark, trees fine (2026-11-28).
    VICTORY_AMBIENT = 'constant:0.7'; VICTORY_AMBIENT_AIR = '1.5'; VICTORY_AMBIENT_SPECULAR = '1'
    # Pixel programs keep the console's early depth test
    VICTORY_EARLY_DEPTH = '1'
    # Left out: the decal heap's defragmentation (5.6 ms of GPU a frame) and the heat-haze pass (smeared blocks)
    VICTORY_LEAVE_OUT = '02384a60fda6f2d0,731a39171b568298'
    # Pipelines the title makes are written down, so `victory warm` can make them ahead
    VICTORY_PIPELINE_BOOK = '1'
    # The driver's shader cache file views kept out of the working set every 2 s (several GB less RAM)
    VICTORY_TRIM_MAPPED = '2'
    # The title's scatter mapping calls on 8 threads: models load in time (no low-poly stand-ins in cutscenes)
    VICTORY_SCATTER_WIDE = '8'
    # Upload and read-back buffers used again instead of made and released (fewer waits for new memory, +fps)
    VICTORY_RECYCLE = '1'
    # Card memory: fill lines 1 GB under the live budget (no eviction), our targets and copies kept resident first,
    # texture blocks whose textures all went idle given back. With VICTORY_CARD_ROOM_FOR_TARGETS_MB=2048 above the
    # texture queue keeps the larger of the two free, not their sum (resource::kept_room): 2 GB while targets are
    # being made, the headroom once they settle. The card copies' and windows' lines take the headroom off theirs
    # (shadow.rs), which the targets' room does not touch.
    VICTORY_VRAM_HEADROOM_MB = '1024'; VICTORY_RESIDENCY_PRIORITY = '1'; VICTORY_POOL_COMPACT = '1'
}
if (-not $SeriesS) {
    # 1440: the interface at the console's proportions too (it is laid out for the 4K output otherwise: 1.5x too big)
    if ($Res -eq '1440') { $settings.VICTORY_NATIVE_1440P = '1'; $settings.VICTORY_UI_FOLLOWS_OUTPUT = '1' }
    elseif ($Res -eq '1080to1440') { $settings.VICTORY_RENDER_1080P = '1' }
}
if ($Dlss -ne 'off') {
    $sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { 'C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64' }
    if (Test-Path (Join-Path $sl 'sl.interposer.dll')) {
        $settings.VICTORY_DLSS = '1'; $settings.VICTORY_DLSS_MODE = $Dlss; $settings.VICTORY_STREAMLINE_DIR = $sl
        if ($FrameGen) { $settings.VICTORY_FRAMEGEN = '1' }
    } else {
        Write-Host "No NVIDIA Streamline in $sl (set VICTORY_STREAMLINE_DIR, see README): running without DLSS."
    }
}
if ($Fps -gt 0) { $settings.VICTORY_FRAME_INTERVAL_MS = ([math]::Round(1000.0 / $Fps, 3)).ToString([Globalization.CultureInfo]::InvariantCulture) }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }
$console = if ($SeriesS) { 'series-s' } else { 'series-x' }

$victory = Join-Path $repo "target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first (README)."; return }
if (-not (Test-Path -LiteralPath $Exe)) { Write-Host "No $Exe."; return }
# Switches left over in this window are cleared; path settings stay (victory.toml gives them otherwise).
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_STREAMLINE_DIR'
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }

if ($Shaders -or $Warm) {
    Push-Location $repo
    try {
        if ($Shaders) {
            $dir = Split-Path (Resolve-Path -LiteralPath $Exe).Path -Parent
            $files = 'shaders.rpf', 'game_scarlett_master.exe', 'XboxBvhBuilder.dll', 'amd_fidelityfx_upscaler_xbox.dll' |
                ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path -LiteralPath $_ }
            & $victory shaders @files
        }
        if ($Warm) { if ($All) { & $victory warm } else { & $victory warm --used } }
    } finally { Pop-Location }
    return
}

$logs = Join-Path $env:LOCALAPPDATA 'victory\logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ('foxhound-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
$writer = [IO.StreamWriter]::new($log, $false, [Text.UTF8Encoding]::new($false)); $writer.AutoFlush = $true
$writer.WriteLine("# console=$console build=$Build switches: " + (($settings.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '))
Write-Host "Log: $log"
Push-Location $repo   # victory.toml is read from here
try { & $victory run $Exe --console $console --execute 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine($line); $line } }
finally { Pop-Location; $writer.Dispose() }
