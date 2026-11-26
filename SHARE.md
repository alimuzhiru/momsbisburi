# How to run this build

This branch is [Neptune_VI](https://github.com/zm0kiemedia/Neptune_VI) (VIctory Edit by Traffic & zm0kie), latest at
b900c646, plus these local fixes:

- **Saves:** "Couldn't autosave" no longer happens when Windows refuses to remove an old save version.
- **Controller:** the automatic A/✕ presses at the start screens also work with a gamepad plugged in.
- **Speed:** unchanged memory pages are not re-uploaded, only changed GPU copies are checked, and the
  GPU-command checks can be skipped (`-Safe` keeps them).
- **RAM:** the NVIDIA driver's shader-cache files are kept out of the game's memory, about 5 GB less.
- **Water:** the dark tiles and the dashed black band on the water are fixed. A tile list was built wrong by a
  64-wide shader's translation.

It contains **no game files**. You need your own copy of the game (`game_scarlett_master.exe` and its folder).

## Measured

On an i9-12900KF, RTX 5070 12 GB, 32 GB RAM, at 1080p in Series S mode:

- about **18–19 fps** in the first boat mission (about 16 with `-Safe`);
- about 13 GB of RAM used by the game;
- one freeze longer than 1 s in 9 minutes.

## Known issues

- Ray tracing (`VICTORY_BVH_BUILDER=1`) crashes the game, so it is off.
- Light halos around trees with the FSR upscaler. `-FrameGen` with DLSS looks cleaner.

## 1. Build (once)

You need Windows 10/11, an NVIDIA or AMD GPU with shader model 6.6 and mesh shaders, and Rust
(https://rustup.rs) with the MSVC build tools.

```powershell
git clone -b play-nep <this repository's URL> victory
cd victory
cargo build --release -p victory
```

## 2. Get a PC FidelityFX DLL (for the fast Series S mode)

Use `amd_fidelityfx_dx12.dll` or `amd_fidelityfx_upscaler_dx12.dll`. Many PC games ship one, for example
GTA V Enhanced. An extracted [OptiScaler](https://github.com/optiscaler/OptiScaler/releases) release also has one.

## 3. Run

The first time, add `-Warm`. It translates every shader, which takes several minutes.

```powershell
.\tools\play-share.ps1 -Game 'D:\path\to\game_scarlett_master.exe' -FsrDll 'D:\path\to\amd_fidelityfx_dx12.dll' -Warm
```

After that, run it without `-Warm`:

```powershell
.\tools\play-share.ps1 -Game 'D:\path\to\game_scarlett_master.exe' -FsrDll 'D:\path\to\amd_fidelityfx_dx12.dll'
```

### Options

| Option | What it does |
|---|---|
| `-FrameGen -OptiScaler 'D:\OptiScaler'` | DLSS upscaling + frame generation. Copy `nvngx_dlss.dll` (NVIDIA only; many PC games ship it) into the OptiScaler folder first. |
| `-NoAutoA` | No automatic A/✕ presses at the start screens. |
| `-Safe` | Keep the GPU-command checks: a bit slower, no risk of a GPU hang. |
| No `-FsrDll` | The slower Series X path. |

On an 8 GB card, lower `VICTORY_CARD_WINDOWS_MB` and `VICTORY_CARD_BUFFERS_MB` in the script to about 768.

Saves go to `%LOCALAPPDATA%\victory\data`. Shader caches go to `%LOCALAPPDATA%\victory\cache`.
