//! `VICTORY_MEM_GOVERNOR=1`: keeps the PC's commit inside its limit.
//!
//! The game crashed out of memory after 2-6 minutes on a PC whose other
//! programs held ~28 GB of the 63 GB commit limit: the process's ~25 GB plus
//! everything else came to within a few hundred MB of the limit (runs
//! mfx-base-a, mfx-fix-a: 61.7-62.9 GB committed from 150 s on). Once a
//! second (the host's sweep) the governor reads the system's commit and its
//! limit (`GlobalMemoryStatusEx`) and the process's own commit. The limit is
//! taken as far as the page files may grow (their most, from the registry's
//! `PagingFiles`; Windows grows them on demand), else as it stands. While
//! less than `VICTORY_MEM_HEADROOM_GB` (4) of that limit is left it frees,
//! the cheapest first, one more level each second while still short (while
//! only physical memory is short, under `VICTORY_MEM_RAM_FLOOR_GB` (1) free,
//! level 1 alone, before Windows pages hard):
//!
//! 1. what the layer keeps only to save work: buffers kept to be used again
//!    (`VICTORY_RECYCLE`), preludes and idle host lists kept for later,
//!    spare scratch chunks, empty blocks of the texture and staging pools,
//!    and the process heap's free pages;
//! 2. host copies of textures and staging buffers no list and no slot holds
//!    that were not used for 1.5-2 s (made and uploaded again on their next
//!    use), instead of the ten minutes they may stay while the card has room;
//! 3. copies of windows of title memory nothing names that were idle 2 s
//!    (copied again on their next read).
//!
//! Pipelines are not let go: the pipeline library is a mapped file (its
//! pages are the file's, not commit), and the pipelines themselves are
//! small next to the above. Back above the headroom plus 1.5 GB (so that it
//! does not go back and forth), the level falls one step every 10 s. When
//! even level 3 leaves less than half the headroom, a warning says so once
//! every 10 s; nothing is ever refused or stopped by the governor.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const GIB: u64 = 1 << 30;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_MEM_GOVERNOR").is_some_and(|v| v == "1");
        if on {
            tracing::info!(headroom_gb = headroom() as f64 / GIB as f64, "memory governor on (VICTORY_MEM_GOVERNOR)");
        }
        on
    })
}

/// What is kept free of the system's commit limit, in bytes.
fn headroom() -> u64 {
    static H: OnceLock<u64> = OnceLock::new();
    *H.get_or_init(|| {
        let gb = std::env::var("VICTORY_MEM_HEADROOM_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(4.0);
        (gb.max(0.5) * GIB as f64) as u64
    })
}

/// The level in force (0: nothing is freed beyond the layer's own rules).
static LEVEL: AtomicU64 = AtomicU64::new(0);
/// Bytes the levels' trims freed by their own count, since the start; trims.
/// Then what the process's commit fell by while a level was in force.
static TRIMMED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// The process's commit and its budget (its commit plus what is left of
/// the limit past the headroom), in bytes, at the last look.
/// Then the process's commit at the look before.
static SEEN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

struct State {
    /// When the level last changed (ms).
    changed: u64,
    /// When the last warning was given (ms).
    warned: u64,
    /// When the last trim line was logged (ms).
    logged: u64,
    /// When idle lists and the heap were last trimmed (ms): every 10 s at
    /// most, as lists let go are made again and the heap's walk is long.
    heavy: u64,
}
static STATE: Mutex<State> = Mutex::new(State { changed: 0, warned: 0, logged: 0, heavy: 0 });

/// The level in force: what [`idle_ms`] and the pools read.
pub(crate) fn level() -> u64 {
    if on() { LEVEL.load(Ordering::Relaxed) } else { 0 }
}

/// `ms`, or no more than `short` while the level is `at` or higher.
pub(crate) fn idle_ms(at: u64, ms: u64, short: u64) -> u64 {
    if level() >= at { ms.min(short) } else { ms }
}

/// The most the page files may grow to, in bytes, from the registry's
/// `PagingFiles` ("D:\pagefile.sys 10000 65536": initial and most MB); `None`
/// when any is system-managed or unreadable (the limit is then taken as it
/// stands now).
fn page_files_most() -> Option<u64> {
    static MOST: OnceLock<Option<u64>> = OnceLock::new();
    *MOST.get_or_init(|| {
        use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
        let key: Vec<u16> = "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management\0".encode_utf16().collect();
        let name: Vec<u16> = "PagingFiles\0".encode_utf16().collect();
        let mut buf = vec![0u16; 4096];
        let mut bytes = (buf.len() * 2) as u32;
        // SAFETY: zero-terminated names; a buffer of the size given.
        let r = unsafe {
            RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr(), RRF_RT_REG_MULTI_SZ, std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut bytes)
        };
        if r != 0 {
            return None;
        }
        let text = String::from_utf16_lossy(&buf[..(bytes as usize / 2).min(buf.len())]);
        let mut most = 0u64;
        let mut any = false;
        for entry in text.split('\0').map(str::trim).filter(|e| !e.is_empty()) {
            let parts: Vec<&str> = entry.split_whitespace().collect();
            let max = parts.get(2).and_then(|m| m.parse::<u64>().ok())?;
            if max == 0 {
                return None;
            }
            most += max << 20;
            any = true;
        }
        let out = any.then_some(most);
        tracing::info!(page_files_most_mb = out.map(|m| m >> 20), raw = %text.replace('\0', "; "), "memory governor: page files' most");
        out
    })
}

/// Commit limit, commit available (both as far as the page files may
/// grow: Windows grows them on demand), the process's commit and the
/// physical memory free (bytes).
fn commit() -> Option<(u64, u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the calls fill in, sized as they ask.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) == 0 {
            return None;
        }
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let own = if K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) != 0 { c.PrivateUsage as u64 } else { 0 };
        let used = m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile);
        let limit = page_files_most().map_or(m.ullTotalPageFile, |most| m.ullTotalPageFile.max(m.ullTotalPhys + most));
        Some((limit, limit.saturating_sub(used), own, m.ullAvailPhys))
    }
}

/// `VICTORY_MEM_RAM_LIGHT=1` (off): while only physical memory is short (the
/// commit has room), level 1 leaves the idle host lists and preludes alone.
fn ram_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_MEM_RAM_LIGHT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("memory governor: short of physical memory alone, idle host lists and preludes are kept (VICTORY_MEM_RAM_LIGHT)");
        }
        on
    })
}

/// The process heap's free pages back to the system (`HeapCompact`).
fn compact_heap() {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
    // SAFETY: the process heap, which lives as long as the process.
    unsafe {
        HeapCompact(GetProcessHeap(), 0);
    }
}

/// Once a second, from the host's sweep.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let Some((limit, avail, own, phys)) = commit() else { return };
    let room = headroom();
    // Before Windows pages hard: physical memory free under
    // `VICTORY_MEM_RAM_FLOOR_GB` (1) is short too.
    static FLOOR: OnceLock<u64> = OnceLock::new();
    let floor = *FLOOR.get_or_init(|| {
        let gb = std::env::var("VICTORY_MEM_RAM_FLOOR_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(1.0);
        (gb.max(0.0) * GIB as f64) as u64
    });
    // Short of commit: up to level 3. Short of physical memory alone: the
    // cheap level 1 only (what it frees is never made again at once).
    let most = if avail < room { 3 } else if phys < floor { 1 } else { 0 };
    let short = most > 0;
    let clear = avail > room + 3 * GIB / 2 && phys > floor + GIB;
    SEEN[0].store(own, Ordering::Relaxed);
    SEEN[1].store((own + avail).saturating_sub(room), Ordering::Relaxed);
    let now = crate::host::now_ms();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let was = LEVEL.load(Ordering::Relaxed);
    // What the process's commit fell by while the governor works, all
    // levels' trims together (the overlay's "trimmed").
    let before = SEEN[2].swap(own, Ordering::Relaxed);
    if was > 0 && before > own {
        TRIMMED[2].fetch_add(before - own, Ordering::Relaxed);
    }
    let mut level = was;
    if short {
        // Short: one level more each second while still short.
        if level < most && now >= state.changed + 1000 {
            level += 1;
        }
    } else if clear && level > 0 && now >= state.changed + 10_000 {
        level -= 1;
    }
    if level != was {
        LEVEL.store(level, Ordering::Relaxed);
        state.changed = now;
        tracing::info!(
            level,
            was,
            available_commit_mb = avail >> 20,
            commit_limit_mb = limit >> 20,
            process_commit_mb = own >> 20,
            headroom_mb = room >> 20,
            free_ram_mb = phys >> 20,
            "memory governor: level {}",
            if level > was { "up" } else { "down" }
        );
    }
    if level == 0 || !short {
        return;
    }
    // Level 1 every second while short; 2 and 3 work through the sweeps
    // that follow ([`idle_ms`], `crate::pool::room`).
    let mut freed = 0u64;
    let recycled = crate::host::recycle_trim();
    freed += recycled;
    // Short of physical memory alone, with `VICTORY_MEM_RAM_LIGHT=1`: not
    // the idle host lists and preludes. Their memory is the driver's
    // write-combined command memory, mostly committed and not resident
    // (runs memW1, rtmem-gbase-a: 7-9 GB committed, 1.5 GB resident), so
    // letting them go frees commit, not RAM, and each is made again at
    // once (12 % of the submitting thread when too few were kept).
    let light = avail >= room && ram_light();
    let preludes = if light { 0 } else { crate::host::trim_preludes() };
    let chunks = crate::host::trim_spare_chunks_bytes();
    freed += chunks;
    let mut lists = 0;
    if now >= state.heavy + 10_000 {
        state.heavy = now;
        if !light {
            lists = crate::list::trim_idle(128);
        }
        compact_heap();
    }
    TRIMMED[0].fetch_add(freed, Ordering::Relaxed);
    let trims = TRIMMED[1].fetch_add(1, Ordering::Relaxed) + 1;
    if now >= state.logged + 5000 {
        state.logged = now;
        tracing::info!(
            level,
            trims,
            recycled_mb = recycled >> 20,
            preludes,
            idle_lists = lists,
            scratch_mb = chunks >> 20,
            available_commit_mb = avail >> 20,
            process_commit_mb = own >> 20,
            free_ram_mb = phys >> 20,
            freed_by_count_mb = TRIMMED[0].load(Ordering::Relaxed) >> 20,
            commit_fell_mb = TRIMMED[2].load(Ordering::Relaxed) >> 20,
            "memory governor: trimmed (level 2: idle textures and staging after 1.5-2 s; level 3: idle windows after 2 s)"
        );
    }
    if level >= 3 && avail < room / 2 && now >= state.warned + 10_000 {
        state.warned = now;
        tracing::warn!(
            available_commit_mb = avail >> 20,
            commit_limit_mb = limit >> 20,
            process_commit_mb = own >> 20,
            "memory governor: everything it can free is freed and the PC's commit is still within {} MB of its limit; \
             close other programs or let Windows grow the page file",
            avail >> 20
        );
    }
}

/// What the process's commit fell by while a level was in force, in bytes
/// (the overlay's "trimmed"), for the memory line.
pub(crate) fn commit_fell() -> u64 {
    TRIMMED[2].load(Ordering::Relaxed)
}

/// The stats overlay's "Mem / budget" row while the governor is on: the
/// process's commit against what it may use, what the levels trimmed, and
/// the level in force.
pub(crate) fn overlay_text() -> Option<String> {
    if !on() {
        return None;
    }
    let gb = |b: u64| b as f64 / GIB as f64;
    let level = LEVEL.load(Ordering::Relaxed);
    Some(format!(
        "{:.1} / {:.1} GB, trimmed {:.1}{}",
        gb(SEEN[0].load(Ordering::Relaxed)),
        gb(SEEN[1].load(Ordering::Relaxed)),
        gb(TRIMMED[2].load(Ordering::Relaxed)),
        if level > 0 { format!(" (L{level})") } else { String::new() }
    ))
}
