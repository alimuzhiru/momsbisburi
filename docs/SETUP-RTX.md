# Quick start on an RTX card (tested: RTX 5070; written for an RTX 3060 too)

This branch is foxhound plus these fixes:

- **Pipelines stay compiled between runs.** Static samplers come in one fixed order, before DLSS loads, and `warm` runs one process at a time. Before this, about 1,200 pipelines were compiled live in every run, and the prison flashback ran at 3–4 fps. It now runs at about 27 fps.
- **Water.** The wave64 loop fix (with a per-thread loop limit, so it cannot hang the GPU) removes the dark tiles, slabs and blocks on the water: 0 of 86 water screenshots with patches in testing, against 53 of 85 before.
- **Green foliage.** The indirect-light stand-in takes only the brightness of the title's leftover light, not its colour, so leaves are no longer pink or purple.
- **HUD size.** At the 1440p output the interface keeps the console's proportions (`VICTORY_UI_FOLLOWS_OUTPUT=1`, on by default in the launcher); before it was 1.5x too big.
- **Natural eyes.** Indoors, reflections take the light around them instead of the sky, so eyes and glasses no longer glow lilac.
- **Stats overlay.** fps, 30 s high/low/avg, frame CPU/GPU ms, real GPU busy %, CPU, RAM, VRAM and build in the corner. F10 shows/hides it, F12 saves a screenshot to Pictures/Neptune, `VICTORY_OVERLAY=0` turns it off.
- **Fast pre-compile.** `-Warm` runs one long-lived process that keeps every core busy, about 2x faster than before.
- **No white window.** The game never presents to a console window (Windows Terminal), which left whole runs white.
- **Less RAM.** `VICTORY_TRIM_MAPPED` keeps the driver's shader-cache files out of RAM.
- **Shader translation.** Translation and warm do the biggest jobs first.
- **No low-poly stand-ins in cutscenes.** The title's scatter mapping calls run on 8 threads (`VICTORY_SCATTER_WIDE=8`, on by default in the launcher), so models load in time: the opening montage's people and cars are at full detail (2 of 2 runs, 0 of 5 without it).
- **No 30 fps cap (optional).** `-Fps 60` lets frames start every 16.7 ms instead of the title's 33.3; cutscene timing stays right. Loading screens reach 60, scenes gain 1–2.5 fps.
- **No memory leak.** The title's placed-view descriptions carry leftover stack bytes in their padding; each new value made a new "shape" that was never freed (~85 MB a minute, out of memory after 12–19 min). Padding is now ignored and shapes are stored compactly: memory stays flat (20-minute runs: ~26 GB flat vs climbing to 28 GB and crashing).
- **Buffer recycling (on by default).** Upload and read-back buffers are reused instead of made and released (shared buffers are not: reusing those drew people black in the montage).
- **VRAM under budget (on by default).** Texture, card-copy and window fill lines stay 1 GB under the live budget, and our render targets and copies get high residency priority, so Windows doesn't evict them: card use ~10.0 → ~8.7 GB, ~1.7 GB less RAM, gameplay about +9–10% fps (RTX 5070, same picture). An earlier version darkened the opening indoor scene while the world loaded (the headroom was added on top of the room kept for render targets); it now keeps the larger of the two. `VICTORY_MEMORY_CENSUS=1` prints where card memory goes. `VICTORY_VRAM_HEADROOM_MB=1024`, `VICTORY_RESIDENCY_PRIORITY=1`, `VICTORY_POOL_COMPACT=1`. Texture, card-copy and window fill lines stay 1 GB under the live budget, and our render targets and copies get high residency priority, so Windows doesn't evict them: card use ~10.0 → ~8.7 GB, ~1.7 GB less RAM, gameplay about +9–10% fps (RTX 5070, same picture). `VICTORY_MEMORY_CENSUS=1` prints where card memory goes.

You need your **own** dump of the title (the folder with `game_scarlett_master.exe`). Nothing of the game is in this
repository.

## 1. What you need

- Windows 10/11 x64, **32 GB RAM** (the title uses ~20 GB), an SSD with ~60 GB free for caches.
- An NVIDIA RTX card with a current driver.
  - **RTX 3060:** DLSS Super Resolution works. DLSS **Frame Generation does not**; it needs an RTX 40 or later card, so don't use `-FrameGen`.
  - **8 GB cards:** the 1440p settings may run out of video memory. Try `-Dlss performance` or `-Res 1080to1440` (see step 6).
- [Rust](https://rustup.rs) and the Visual Studio Build Tools with "Desktop development with C++".
- Git.

## 2. Get and build it

```powershell
git clone -b foxhound https://github.com/alimuzhiru/victory-fork.git foxhound
cd foxhound
cargo build --release --locked -p victory
```

Copy `victory.example.toml` to `victory.toml` and set `game_dir` to your dump's folder. Keep the dump **outside** this
folder.

## 3. DLSS (recommended)

1. Download NVIDIA's Streamline SDK `streamline-sdk-v2.14.16.zip` from
   <https://github.com/NVIDIA-RTX/Streamline/releases>. It comes under NVIDIA's licence, which you accept yourself.
2. Unzip it outside the repository, for example to `C:\dev\sdk\streamline-sdk-v2.14.16`.
3. If you unzipped it somewhere else, set the variable once:

   ```powershell
   [Environment]::SetEnvironmentVariable('VICTORY_STREAMLINE_DIR', 'D:\sdk\streamline-sdk-v2.14.16\bin\x64', 'User')
   ```

   Open a new PowerShell window afterwards.

## 4. NVIDIA shader cache: set it to Unlimited

**NVIDIA App → Graphics → Global Settings → Shader Cache Size → Unlimited.** If the app doesn't show it, use the NVIDIA
Control Panel from the Microsoft Store: Manage 3D settings → Shader Cache Size.

Without this, the driver throws compiled pipelines away and you compile them again every run. Do not clear the DirectX
shader cache in Disk Cleanup.

## 5. Pre-compile (do this in order)

Use the **same** `-Dlss` / `-Res` options here as when you play; the driver's cache depends on them. Close the game
while these run.

```powershell
# a) Translate every shader ahead. Once per build of this branch; a few minutes (all CPU cores).
.\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe' -Shaders

# b) Play once (or let it run 10 minutes into the first mission). This first run stutters and may show black
#    screens while pipelines compile. It writes down every pipeline the title makes (the "pipeline book").
.\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'

# c) Compile the pipelines that run drew with. A few minutes.
.\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe' -Warm
```

From now on, play normally. A new area compiles its pipelines once, the first time you reach it. Run `-Warm` again
after a long session to compile what you newly reached.

Optional: `-Warm -All` compiles every pipeline the title ever created (85,000+). From a cold cache expect roughly 35-60 min on a fast CPU (longer on slower ones); after that a full run takes about 13 min. It needs free RAM: close other programs while it runs.
few take 10–80 s each; a faster version is being worked on. Leave it running overnight if you want it.

Redo step a) and c) after you pull a new version of this branch or after an NVIDIA driver update.

## 6. Play

```powershell
.\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'
```

The default is Series X profile, 2560x1440 output and DLSS Quality. It is sharpest on a 1080p or 1440p monitor.

| If it's too slow / out of video memory | Option |
|---|---|
| Smaller scene, DLSS does more | `-Dlss balanced` or `-Dlss performance` |
| Scene 1920x1080, the title upscales | `-Res 1080to1440 -Dlss off` |

Measured on an i9-12900KF + RTX 5070 12 GB: about 20 fps in boat gameplay and about 27 fps in the prison
flashback (once warmed up). The frame rate is limited by the CPU work of the layer, not the GPU, so a 3060 should land
in a similar range if your CPU is comparable.

Each run writes a log to `%LOCALAPPDATA%\victory\logs`. Send that log and a screenshot when something looks wrong.

## Known issues

- The intro and first scene load take about a minute.
- Single-frame hitches at some cutscene cuts.
- Short low-detail stand-ins right after some cuts.
- Black water under the mangroves in one cutscene (not re-checked after the water fix).
- Ray tracing is off: an estimate stands in for indirect light and reflections.
- The title sometimes ends itself through its own thread watchdog (a crash at title+0x2215c35). Start it again.
